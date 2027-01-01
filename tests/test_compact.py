"""已封段的无损压缩：内容、段名、重建结果都不变，任何一步中断都不丢数据。"""

import errno
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid

import pytest
from helpers import Tape
from test_leftovers import intact, strangers

import kqr.ingest.backup as backup_module
import kqr.ingest.compact as mod
import kqr.ingest.live as live_module
from kqr.build import build
from kqr.core.canonical import sha256
from kqr.ingest.backup import FORMAT, PACKED_FORMAT, backup, restore
from kqr.ingest.compact import compact, compact_segment, main
from kqr.ingest.live import Compactor
from kqr.ingest.segments import MARKER, MARKER_NAME, PACKED_HEAD, SegmentReader, SegmentStore, StoreFailed, load_segment, lock_file, pack, unpack

M = "SYN-M1"
PLAN = {"start_ns": 0, "end_ns": 60 * 10**9, "markets": {M: [[0, 60 * 10**9]]}}


def fill(root, segments=4, objects=True):
    tape = Tape()
    tape.open(0)
    tape.rows[0] |= {"subscription": {"market_tickers": [M]}, "subscription_id": "a"}
    tape.snap(0, 1, M)
    for n in range(2, 60):
        tape.delta(n, n, M)
    with SegmentStore(root, environment="synthetic") as s:
        for i, r in enumerate(tape.rows):
            s.append({k: v for k, v in r.items() if k not in ("ingest_seq", "raw_ref", "raw_sha256", "environment")})
            if i % (len(tape.rows) // segments) == 0:
                blob = {"blob_sha256": s.put_blob(f"对象{i}".encode()), "size_bytes": len(f"对象{i}".encode())} if objects else {}
                s.append({"kind": "note", **blob, "index": [f"k{i}", "v"], "received_at_ns": i})
                s.append({"kind": "note", "raw": '引号"、反斜杠\\、换行\n、"raw_sha256":""}', "received_at_ns": i})
                s.seal()
    return root


@pytest.fixture
def root(tmp_path):
    return fill(tmp_path / "d")


def names(root):
    return sorted(p.name.partition(".")[2] for p in (root / "sealed").iterdir() if not p.name.startswith(MARKER_NAME))


def contents(root):
    return {n: load_segment(root, n) for n in SegmentReader(root).segments}


def test_compaction_changes_nothing_but_the_storage(root, capsys):
    before, report, rows = contents(root), build(root, PLAN), list(SegmentReader(root).records())
    size = sum(p.stat().st_size for p in (root / "sealed").iterdir())
    assert main(["--data-dir", str(root)]) == 0 and f"压缩 {len(before)} 段" in capsys.readouterr().out
    assert set(names(root)) == {"jsonl.xz"} and sum(p.stat().st_size for p in (root / "sealed").iterdir()) < size
    assert contents(root) == before and list(SegmentReader(root).records()) == rows
    assert build(root, PLAN) == report  # 含 evidence_sha256 与 build_sha256
    assert main(["--data-dir", str(root)]) == 0  # 再跑一次无事可做


def test_recorder_continues_on_compacted_directory_and_manifest_rebuilds(root):
    compact(root, set())
    for f in root.glob("manifest.sqlite3*"):
        f.unlink()
    with SegmentStore(root, environment="synthetic") as s:
        assert s.first_indexed("k0") == "v"
        s.append({"kind": "note", "raw": "新", "received_at_ns": 1})
    rows = list(SegmentReader(root).records())
    assert [r["ingest_seq"] for r in rows] == list(range(len(rows))) and names(root).count("jsonl") == 1
    build(root, PLAN)


@pytest.mark.parametrize("step", ["pack", "sync", "chmod", "replace", "_fsync_dir", "unlink"])
def test_interruption_at_any_step_keeps_a_complete_copy(root, monkeypatch, step):
    before, report = contents(root), build(root, PLAN)
    name = next(iter(before))

    def stop(*a, **k):
        raise KeyboardInterrupt

    if step == "unlink":  # 压缩段已发布、原文尚在
        shutil.copy(root / "sealed" / f"{name}.jsonl", root / "keep")
        compact_segment(root, name)
        shutil.copy(root / "keep", root / "sealed" / f"{name}.jsonl")
    else:
        with monkeypatch.context() as m:
            m.setattr(mod.os if step in ("chmod", "replace") else mod, step, stop)
            with pytest.raises(KeyboardInterrupt):
                compact_segment(root, name)
    (root / "sealed" / f"{uuid.uuid4()}.tmp").write_bytes(b"x")  # 被强杀时清理不会执行
    assert contents(root) == before and build(root, PLAN) == report
    with SegmentStore(root, environment="synthetic"):
        assert not list((root / "sealed").glob("*.tmp"))
    assert compact(root, set())[0] == len(before) and set(names(root)) == {"jsonl.xz"} and build(root, PLAN) == report


def test_damaged_originals_are_kept_and_reported_once(root, capsys):
    name = SegmentReader(root).segments[0]
    path, reported = root / "sealed" / f"{name}.jsonl", set()
    path.chmod(0o644)
    path.write_bytes(path.read_bytes().replace(b"SYN", b"SYX", 1))
    for _ in range(2):
        compact(root, reported)
    assert path.exists() and not path.with_name(f"{name}.jsonl.xz").exists() and names(root).count("jsonl") == 1
    assert len(capsys.readouterr().err.splitlines()) == 1


def test_packing_that_does_not_restore_never_deletes_the_original(root, monkeypatch):
    before = contents(root)
    monkeypatch.setattr(mod, "pack", lambda content: pack(content[:-2] + b"\n"))
    assert compact(root, set())[0] == 0 and contents(root) == before and set(names(root)) == {"jsonl"}


def test_corrupt_packed_segment(root):
    name = SegmentReader(root).segments[0]
    plain, packed = (root / "sealed" / f"{name}{s}" for s in (".jsonl", ".jsonl.xz"))
    packed.write_bytes(b"junk")
    compact_segment(root, name)  # 原文还在时，坏的压缩段被重做
    assert load_segment(root, name) and not plain.exists()
    good, content = packed.read_bytes(), load_segment(root, name)
    packed.chmod(0o644)
    for bad in (b"junk", good[:-20], good[:40] + bytes([good[40] ^ 1]) + good[41:], pack(content.replace(b"SYN", b"SYX", 1)), pack(content)[:0]):
        packed.write_bytes(bad)
        with pytest.raises(StoreFailed):
            build(root, PLAN)
    packed.unlink()
    with pytest.raises(StoreFailed):
        build(root, PLAN)


def test_digest_is_only_dropped_where_it_can_be_recomputed():
    raw = "价格 0.4000"
    line = json.dumps({"kind": "x", "raw": raw, "ingest_seq": 1, "raw_sha256": sha256(raw)}, ensure_ascii=False, separators=(",", ":")).encode()
    other = b'{"kind":"y","raw_sha256":"' + b"0" * 64 + b'","z":1}'
    content = line + b"\n" + other + b"\n"
    import lzma

    stored = lzma.decompress(pack(content))
    assert stored.startswith(PACKED_HEAD) and sha256(raw).encode() not in stored and other in stored
    assert unpack(pack(content)) == content


def test_backups_before_during_and_after_compaction(root, tmp_path):
    report = build(root, PLAN)
    old = backup(root, tmp_path / "b")
    some = SegmentReader(root).segments[:2]
    for n in some:
        compact_segment(root, n)
    mixed = backup(root, tmp_path / "b2")  # 新备份盘，两种存放并存
    compact(root, set())
    again = backup(root, tmp_path / "b")  # 旧备份已有原文，不重复复制
    assert set(names(tmp_path / "b")) == {"jsonl"} and names(tmp_path / "b2").count("jsonl.xz") == 2
    full = backup(root, tmp_path / "b3")
    for i, catalog in enumerate((old, mixed, again, full)):
        restore(catalog, target := tmp_path / f"r{i}")
        assert build(target, PLAN) == report
        assert all(p.stat().st_mode & 0o777 == 0o400 for p in (target / "sealed").iterdir())
    assert set(names(tmp_path / "r3")) == {"jsonl.xz"}


def test_reading_and_backing_up_while_compacting(tmp_path):
    root = fill(tmp_path / "d", 20)
    report, failed = build(root, PLAN), []

    def slowly():
        try:
            for n in SegmentReader(root).segments:
                compact_segment(root, n)
                time.sleep(0.005)
        except Exception as e:
            failed.append(e)

    t = threading.Thread(target=slowly)
    t.start()
    rounds = 0
    while t.is_alive():
        assert build(root, PLAN) == report
        backup(root, tmp_path / "b")
        rounds += 1
    t.join()
    assert rounds and not failed and set(names(root)) == {"jsonl.xz"}


def test_background_process_compacts_and_is_restarted(root, capsys, monkeypatch):
    monkeypatch.delenv("PYTHONPATH", raising=False)
    c = Compactor(root)

    def wait(condition):
        end = time.monotonic() + 15
        while not condition():
            assert time.monotonic() < end
            time.sleep(0.02)

    try:
        c.ensure()
        wait(lambda: set(names(root)) == {"jsonl.xz"})
        first = c.process
        c.ensure()
        assert c.process is first
        os.kill(first.pid, signal.SIGKILL)
        first.wait()
        c.ensure()
        assert c.process is not first and "compactor_restarted" in capsys.readouterr().err
    finally:
        c.stop()
    assert c.process.poll() is not None


# ---- G1-46 压缩进程启动失败 ----


@pytest.fixture
def spawner(monkeypatch):
    """可控的时钟与进程启动。"""

    class Spawner:
        now, broken, started = 1000.0, True, []

        def popen(self, *a, **k):
            if self.broken:
                raise BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")
            self.started.append(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]))
            return self.started[-1]

    x = Spawner()
    x.started = []
    monkeypatch.setattr(live_module, "subprocess", type("S", (), {"Popen": staticmethod(x.popen), "DEVNULL": subprocess.DEVNULL, "TimeoutExpired": subprocess.TimeoutExpired}))
    monkeypatch.setattr(live_module, "time", type("T", (), {"monotonic": staticmethod(lambda: x.now), "time_ns": staticmethod(time.time_ns), "time": staticmethod(time.time)}))
    yield x
    for p in x.started:
        p.kill()
        p.wait()


def test_g1_109_07_quick_exits_restart_once_at_once_then_back_off(tmp_path, spawner, capsys):
    """每次都启动成功而随即退出：首次立即重启，此后 60 秒起逐次加倍，至多 600 秒，告警至多每 600 秒一次。稳定运行满 600 秒后重新计。"""

    class Process:
        returncode, alive = 1, False

        def poll(self):
            return None if self.alive else 1

        def terminate(self): ...

        def wait(self, timeout=None): ...

    c, tries, made = Compactor(tmp_path), [], []
    live_module.subprocess.Popen = staticmethod(lambda *a, **k: (tries.append(spawner.now), made.append(Process()))[1] or made[-1])

    def run(seconds):
        for _ in range(seconds):
            c.ensure()
            spawner.now += 1

    run(3000)
    gaps = [b - a for a, b in zip(tries, tries[1:])]
    assert gaps == [1, 61, 121, 241, 481, 601, 601, 601]  # 退出在下一秒才看到，各多一秒
    told = capsys.readouterr().err.splitlines()
    assert 1 < len(told) <= 3000 // 600 and all("compactor_restarted" in x for x in told)
    Process.alive = True
    run(1300)
    before = len(tries)
    Process.alive = False
    run(1)
    assert len(tries) == before + 1 and tries[-1] - tries[-2] > 600  # 稳定之后再退出，又立即重启
    c.stop()


@pytest.mark.parametrize("lasted,waits", [(600, 120), (601, 0)])
def test_g1_109_07_only_more_than_600_seconds_counts_as_stable(tmp_path, scripted_process, lasted, waits):
    """已接连退出两次：恰好运行 600 秒仍算接连失败，接着加倍；超过 600 秒才重新计。"""
    assert scripted_process(tmp_path, [0, 0, lasted, 9999]) == [0, 60, waits]


@pytest.mark.parametrize("script,waits", [([0, None, 9999], [0, 60]), ([None, 0, 9999], [30, 60]), ([None, 0, None, 0, 9999], [30, 60, 120, 240]), ([0, 0, None, 9999], [0, 60, 120])])
def test_g1_109_07_both_failures_share_one_count(tmp_path, scripted_process, script, waits):
    """启动不了（None）与启动后随即退出（0）交替出现，等待接着加倍，不因原因改变而从头开始。"""
    assert scripted_process(tmp_path, script) == waits


@pytest.fixture
def scripted_process(spawner):
    """按 script 逐次给出每次启动后运行多少秒，None 为启动不了。返回每次失败被看到之后，隔多少秒再次启动。"""

    def play(root, script):
        c, left, tries, seen = Compactor(root), list(script), [], []

        def popen(*a, **k):
            tries.append(spawner.now)
            lasts = left.pop(0)
            if lasts is None:
                seen.append(spawner.now)
                raise BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")
            ends = spawner.now + lasts

            def poll():
                if spawner.now < ends:
                    return None
                seen.append(spawner.now)
                return 1

            return type("P", (), {"returncode": 1, "poll": staticmethod(poll)})()

        live_module.subprocess.Popen = staticmethod(popen)
        c.ensure()
        while left:
            spawner.now += 1
            c.ensure()
        return [b - a for a, b in zip(seen, tries[1:])]

    return play


def test_g1_46_failed_start_backs_off_and_recovers_with_one_process(tmp_path, spawner, capsys):
    c, tries = Compactor(tmp_path), []
    popen = live_module.subprocess.Popen
    live_module.subprocess.Popen = staticmethod(lambda *a, **k: tries.append(spawner.now) or popen(*a, **k))
    for _ in range(1000):  # 每秒一次，首次即失败，持续约一刻钟
        c.ensure()
        spawner.now += 1
    gaps = [b - a for a, b in zip(tries, tries[1:])]
    assert gaps == [30, 60, 120, 240, 480] and len(capsys.readouterr().err.splitlines()) == 2  # 告警至多每十分钟一次
    spawner.broken = False
    for _ in range(1200):
        c.ensure()
        spawner.now += 1
    assert len(spawner.started) == 1 and c.process is spawner.started[0]
    spawner.started[0].kill()
    spawner.started[0].wait()
    spawner.broken = True
    for _ in range(300):  # 运行中退出，随后又拉不起来
        c.ensure()
        spawner.now += 1
    assert c.process is None
    spawner.broken = False
    for _ in range(700):
        c.ensure()
        spawner.now += 1
    assert len(spawner.started) == 2 and c.process.poll() is None
    c.stop()


def test_g1_46_stop_is_bounded_even_if_the_process_ignores_it(tmp_path):
    c = Compactor(tmp_path, grace_s=0.3)
    c.process = subprocess.Popen([sys.executable, "-c", "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print(1, flush=True); time.sleep(60)"], stdout=subprocess.PIPE)
    c.process.stdout.readline()
    began = time.monotonic()
    c.stop()
    assert time.monotonic() - began < 3 and c.process.poll() == -signal.SIGKILL
    c.process.stdout.close()


# ---- G1-47 目录保护 ----


@pytest.mark.parametrize("spoil", ["root_link", "sealed_link", "open_missing", "root_wide", "sealed_wide", "lock_link", "lock_hardlink", "lock_directory", "lock_pipe", "not_ours"])
def test_g1_47_wrong_directory_is_refused_before_anything_is_written(root, tmp_path, capsys, spoil):
    target, victim = root, tmp_path / "victim"
    victim.write_bytes(b"precious")
    if spoil == "root_link":
        target = tmp_path / "link"
        target.symlink_to(root)
    elif spoil == "sealed_link":
        (root / "sealed").rename(tmp_path / "elsewhere")
        (root / "sealed").symlink_to(tmp_path / "elsewhere")
    elif spoil == "open_missing":
        (root / "open").rmdir()
    elif spoil in ("root_wide", "sealed_wide"):
        (root if spoil == "root_wide" else root / "sealed").chmod(0o755)
    elif spoil == "lock_link":
        (root / "compact.lock").symlink_to(victim)
    elif spoil == "lock_hardlink":
        os.link(victim, root / "compact.lock")
    elif spoil == "lock_directory":
        (root / "compact.lock").mkdir()
    elif spoil == "lock_pipe":
        os.mkfifo(root / "compact.lock")
        (root / "compact.lock").chmod(0o600)
    else:
        target = tmp_path / "other"
        (target / "sealed").mkdir(parents=True, mode=0o700)
        target.chmod(0o700)
        data = b'{"a":1}\n' * 100
        (target / "sealed" / f"{sha256(data)}.jsonl").write_bytes(data)
    before = {p: p.lstat().st_mode for p in tmp_path.rglob("*")}
    contents_before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert main(["--data-dir", str(target)]) == 1 and "未处理" in capsys.readouterr().err
    assert {p: p.lstat().st_mode for p in tmp_path.rglob("*")} == before
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == contents_before


def test_g1_47_existing_lock_content_is_never_truncated(root):
    (root / "compact.lock").write_bytes(b"keep")
    assert main(["--data-dir", str(root)]) == 0 and (root / "compact.lock").read_bytes() == b"keep"


@pytest.mark.parametrize("kind", ["foreign", "other_format", "no_header", "cut", "link", "wide", "name"])
def test_g1_47_files_that_are_not_our_segments_are_left_alone(root, tmp_path, kind):
    good = contents(root)
    sample = next(iter(good.values()))
    data = {"foreign": b"any text\n" * 500, "other_format": sample.replace(b"raw-segment/1", b"raw-segment/9", 1), "no_header": sample.split(b"\n", 1)[1], "cut": sample[:-1]}.get(kind, sample.replace(b"synthetic", b"synthetix"))
    path = root / "sealed" / (f"{'z' * 64 if kind == 'name' else sha256(data)}.jsonl")
    if kind == "link":
        (tmp_path / "outside").write_bytes(data)
        path.symlink_to(tmp_path / "outside")
    else:
        path.write_bytes(data)
        path.chmod(0o644 if kind == "wide" else 0o400)
    mode, reported = path.lstat().st_mode, set()
    assert compact(root, reported)[0] == len(good) and len(reported) == 1  # 其余照常压缩
    assert path.read_bytes() == data and path.lstat().st_mode == mode and not path.with_name(path.name + ".xz").exists()


def test_g1_47_unregistered_segment_is_still_compacted_and_adopted(root):
    before = contents(root)
    for f in root.glob("manifest.sqlite3*"):
        f.unlink()
    assert main(["--data-dir", str(root)]) == 0 and set(names(root)) == {"jsonl.xz"}
    with SegmentStore(root, environment="synthetic"):
        pass
    assert contents(root) == before and all(p.stat().st_mode & 0o077 == 0 for p in root.rglob("*"))


# ---- G1-48 规模与临时文件 ----


def test_g1_48_members_are_looked_up_without_listing_the_directory(root, tmp_path, monkeypatch):
    """列目录的次数与段数无关，否则备份与恢复的耗时按段数平方增长。"""
    counts, real = [], type(root).glob
    monkeypatch.setattr(type(root), "glob", lambda self, *a, **k: counts.append(1) or real(self, *a, **k))
    seen = []
    for n in (4, 16):
        d = fill(tmp_path / f"n{n}", n)
        compact(d, set())
        counts.clear()
        restore(backup(d, tmp_path / f"b{n}"), tmp_path / f"r{n}")
        seen.append(len(counts))
    assert seen[0] == seen[1]


def test_g1_48_segment_that_does_not_shrink_keeps_its_original(root, monkeypatch):
    before, kept, packs = contents(root), set(), []
    monkeypatch.setattr(mod, "pack", lambda content: packs.append(1) or pack(content) + b"\0" * len(content))
    for _ in range(2):
        assert compact(root, set(), kept) == (0, 0)
    assert kept == set(before) and len(packs) == len(before) and set(names(root)) == {"jsonl"} and contents(root) == before
    assert not (root / "sealed" / f"{MARKER_NAME}.jsonl").exists()  # 没有压缩段就不留标记，早期版本仍可打开


def test_g1_48_reopening_does_not_remove_a_packed_file_being_written(root, monkeypatch):
    """录制端启动时清理自己的 .tmp；压缩进程正在写的临时件用另一后缀，不受影响。"""
    real, name = mod.restores, SegmentReader(root).segments[0]

    def reopened(data, n):
        SegmentStore(root, environment="synthetic").close()
        return real(data, n)

    monkeypatch.setattr(mod, "restores", reopened)
    assert compact_segment(root, name) > 0


@pytest.mark.parametrize("undoing", [[], ["--undo"]], ids=["压缩", "换回"])
def test_g1_47_cleanup_needs_every_lock_and_spares_unknown_files(root, tmp_path, capsys, undoing):
    """锁被占用时什么都不清理；取得全部锁之后只清理本系统的残留，未知文件与链接原样保留。中断后重跑结果相同。"""
    assert main(["--data-dir", str(root)]) == 0
    sealed, kept = root / "sealed", strangers(root / "sealed", tmp_path / "outside", ".packing")
    before = set(sealed.iterdir())
    for n in range(2):  # 第二次模拟再次被强杀
        dead = sealed / f"{uuid.uuid4()}.packing"
        dead.write_bytes(b"half")
        dead.chmod(0o600)
        for lock in ["compact.lock"] + ["writer.lock"] * bool(undoing):
            with lock_file(root / lock):
                assert main(["--data-dir", str(root), *undoing]) == 1
            assert dead.exists() and intact(kept) and (n or set(sealed.iterdir()) == before | {dead})
        assert main(["--data-dir", str(root), *undoing]) == 0
        assert not dead.exists() and intact(kept)
    assert set(names(root)) - {"packing"} == ({"jsonl"} if undoing else {"jsonl.xz"})


def test_g1_47_interrupted_before_removing_the_original_with_strangers_and_a_busy_lock(root, tmp_path, monkeypatch, capsys):
    """压缩段已发布、原文未删时被强杀，目录里另有陌生文件与硬链接，且另一个压缩进程占着锁：重启后陌生文件原样，同一段只计一次。"""
    before, report, name = contents(root), build(root, PLAN), SegmentReader(root).segments[0]
    kept = strangers(root / "sealed", tmp_path / "outside", ".packing")
    real = mod.Path.unlink

    def killed(self, *a, **k):
        if self.name == f"{name}.jsonl":
            raise KeyboardInterrupt
        return real(self, *a, **k)

    with monkeypatch.context() as m:
        m.setattr(mod.Path, "unlink", killed)
        with pytest.raises(KeyboardInterrupt):
            compact_segment(root, name)
    both = [root / "sealed" / f"{name}{s}" for s in (".jsonl", ".jsonl.xz")]
    assert all(p.exists() for p in both)
    with lock_file(root / "compact.lock"):
        assert main(["--data-dir", str(root)]) == 1
    assert all(p.exists() for p in both) and intact(kept)
    with pytest.raises(StoreFailed, match="另有链接"):  # 录制端不接手含链接的目录，也不改动它
        SegmentStore(root, environment="synthetic")
    assert all(p.exists() for p in both) and intact(kept)
    for p in [p for p in kept if p.is_symlink() or p.is_dir() or p.stat().st_nlink > 1 or p.stat().st_mode & 0o077]:
        kept.pop(p)
        p.rmdir() if p.is_dir() else p.rename(tmp_path / p.name)  # 由人移走。权限过宽而名称符合本系统格式的，录制端接手时会收紧，此后即视为自己的
    with SegmentStore(root, environment="synthetic") as s:
        assert s.db.execute("SELECT count(*) FROM raw_segments").fetchone() == (len(before),)
    assert SegmentReader(root).segments.count(name) == 1 and contents(root) == before and build(root, PLAN) == report
    assert main(["--data-dir", str(root)]) == 0 and not both[0].exists() and both[1].exists() and intact(kept)
    assert contents(root) == before and build(root, PLAN) == report


# ---- G1-49 备份与恢复的版本 ----


def old_catalog_check(path):
    """早期恢复器核对目录清单的规则（#7 及以前）：只认 backup/1。"""
    return json.loads(path.read_text())["format"] == "backup/1"


def old_segments(root):
    """早期读取规则：只认 .jsonl，逐个取首条记录的序号，读不出即拒绝。"""
    out = []
    for p in (root / "sealed").glob("*.jsonl"):
        lines = p.read_bytes().split(b"\n")
        out.append(json.loads(lines[1])["ingest_seq"])
    return out


def test_g1_49_catalog_states_what_restoring_it_needs(root, tmp_path):
    report = build(root, PLAN)
    plain = backup(root, tmp_path / "plain")
    compact_segment(root, SegmentReader(root).segments[0])
    mixed = backup(root, tmp_path / "mixed")
    compact(root, set())
    packed = backup(root, tmp_path / "packed")
    onto_old = backup(root, tmp_path / "plain")  # 备份盘上已是原文，仍可由早期版本恢复
    shape = lambda p: (json.loads(p.read_text())["format"], json.loads(p.read_text()).get("encodings"))  # noqa: E731
    assert [shape(p) for p in (plain, mixed, packed, onto_old)] == [(FORMAT, None), (PACKED_FORMAT, ["sealed-xz/1"]), (PACKED_FORMAT, ["sealed-xz/1"]), (FORMAT, None)]
    assert [old_catalog_check(p) for p in (plain, mixed, packed, onto_old)] == [True, False, False, True]
    for i, p in enumerate((plain, mixed, packed, onto_old)):
        restore(p, tmp_path / f"r{i}")
        assert build(tmp_path / f"r{i}", PLAN) == report


@pytest.mark.parametrize("change", [{"encodings": ["sealed-xz/2"]}, {"encodings": []}, {"format": "backup/3"}, {"format": "backup/1"}])
def test_g1_49_unknown_requirements_are_refused(root, tmp_path, change):
    compact(root, set())
    path = backup(root, tmp_path / "b")
    catalog = json.loads(path.read_text()) | change
    catalog.pop("catalog_sha256")
    path.chmod(0o600)
    path.write_text(json.dumps({**catalog, "catalog_sha256": backup_module.digest(catalog)}))
    with pytest.raises(StoreFailed):
        restore(path, tmp_path / "r")
    assert not (tmp_path / "r").exists()


def test_g1_49_old_reader_refuses_a_packed_directory_even_without_its_manifest(root, tmp_path):
    compact(root, set())
    restore(backup(root, tmp_path / "b"), tmp_path / "r")
    for d in (root, tmp_path / "r"):
        for f in d.glob("manifest.sqlite3*"):
            f.unlink()
        assert (d / "sealed" / f"{MARKER_NAME}.jsonl").read_bytes() == MARKER and sha256(MARKER) == MARKER_NAME
        with pytest.raises((ValueError, KeyError)):
            old_segments(d)
        with SegmentStore(d, environment="synthetic") as s, pytest.raises(StoreFailed, match="本版本只读"):
            s._register(MARKER_NAME, MARKER)  # 早期版本重建清单时走的正是这一步


def test_g1_49_undo_returns_to_the_original_storage(root, capsys, monkeypatch):
    before, report = contents(root), build(root, PLAN)
    files = {p.name for p in (root / "sealed").iterdir()}
    main(["--data-dir", str(root)])
    with SegmentStore(root, environment="synthetic"):
        assert main(["--data-dir", str(root), "--undo"]) == 1 and "正在录制" in capsys.readouterr().err
    real, calls = mod._put, []
    with monkeypatch.context() as m:  # 中途中断，重跑完成
        m.setattr(mod, "_put", lambda *a: calls.append(1) or (real(*a) if len(calls) < 3 else (_ for _ in ()).throw(KeyboardInterrupt)))
        with pytest.raises(KeyboardInterrupt):
            main(["--data-dir", str(root), "--undo"])
    assert contents(root) == before
    assert main(["--data-dir", str(root), "--undo"]) == 0
    assert {p.name for p in (root / "sealed").iterdir()} == files and contents(root) == before and build(root, PLAN) == report and old_segments(root)


def test_g1_109_06_an_unlistable_directory_is_reported_instead_of_nothing_to_do(root, monkeypatch, capsys):
    """候选扫描失败一次：报错退出，原文不动；恢复后照常压缩。"""
    from test_writer import unreadable

    before = {p.name: p.read_bytes() for p in (root / "sealed").iterdir()}
    for nth in range(1, 10):
        with monkeypatch.context() as m:
            seen = unreadable(m, root / "sealed", nth)
            code = main(["--data-dir", str(root)])
        if len(seen) < nth:
            break
        assert code == 1 and "无法列出" in capsys.readouterr().err
        assert {p.name: p.read_bytes() for p in (root / "sealed").iterdir()} == before
    assert nth > 2 and code == 0 and "失败 0 段" in capsys.readouterr().out
    assert any(p.name.endswith(".jsonl.xz") for p in (root / "sealed").iterdir())
