"""已封段的无损压缩：内容、段名、重建结果都不变，任何一步中断都不丢数据。"""

import json
import os
import shutil
import signal
import threading
import time

import pytest
from helpers import Tape

import kqr.ingest.compact as mod
from kqr.build import build
from kqr.core.canonical import sha256
from kqr.ingest.backup import backup, restore
from kqr.ingest.compact import compact, compact_segment, main
from kqr.ingest.live import Compactor
from kqr.ingest.segments import PACKED_HEAD, SegmentReader, SegmentStore, StoreFailed, load_segment, pack, unpack

M = "SYN-M1"
PLAN = {"start_ns": 0, "end_ns": 60 * 10**9, "markets": {M: [[0, 60 * 10**9]]}}


def fill(root, segments=4):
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
                blob = s.put_blob(f"对象{i}".encode())
                s.append({"kind": "note", "blob_sha256": blob, "size_bytes": len(f"对象{i}".encode()), "index": [f"k{i}", "v"], "received_at_ns": i})
                s.append({"kind": "note", "raw": '引号"、反斜杠\\、换行\n、"raw_sha256":""}', "received_at_ns": i})
                s.seal()
    return root


@pytest.fixture
def root(tmp_path):
    return fill(tmp_path / "d")


def names(root):
    return sorted(p.name.partition(".")[2] for p in (root / "sealed").iterdir())


def contents(root):
    return {n: load_segment(root, n)[1] for n in SegmentReader(root).segments}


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
    (root / "sealed" / "leftover.tmp").write_bytes(b"x")  # 被强杀时清理不会执行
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
    good, content = packed.read_bytes(), load_segment(root, name)[1]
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
    assert unpack(pack(content))[0] == content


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
    monkeypatch.setenv("PYTHONPATH", str(mod.__file__).split("/kqr/")[0])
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
