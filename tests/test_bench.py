"""基准自身的核对：期望值独立于被测代码，任何一处算错都必须被发现。"""

import asyncio
import copy
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench_pipeline as bench  # noqa: E402
import bench_receive  # noqa: E402

import kqr.ingest.compact as bench_compact  # noqa: E402
from kqr.build import build  # noqa: E402


@pytest.fixture(scope="module")
def day(tmp_path_factory):
    root = tmp_path_factory.mktemp("bench") / "d"
    made = bench.generate(root, 12_000, 4096, check_every=1800, fault_every=300)
    return made, bench.observed(build(root, made["plan"])), root


def test_g1_14_rebuild_matches_the_independent_ledger(day):
    made, actual, _ = day
    assert bench.mismatches(made["expected"], actual) == []
    f = made["faults"]
    assert f["copies_quarantined"] > 0 and f["injected"][0] > f["judgeable"][0] > 0 and f["injected"][1] > f["judgeable"][1] > 0
    e = made["expected"]
    assert set(e["anomalies"]) >= {"", "SYN-OUT", "SYN-W03"} and set(e["batches"].values()) == {"usable", "incomplete"} and list(e["catalog"].values()).count(False) == 1
    assert e["trade_evidence"] > e["trades"] > 0 and e["trade_conflicts"] > 0 and all(sum(v[i] for v in e["rest"].values()) for i in range(3))


def _swap_markets(a):
    a["anomalies"]["SYN-W03"], a["anomalies"]["SYN-OUT"] = a["anomalies"]["SYN-OUT"], a["anomalies"]["SYN-W03"]


def _move_hour(a):
    hours = a["anomalies"]["SYN-W03"]
    hours["0"] = hours.pop(next(iter(hours)))


def _double(a):
    a["trades"] *= 2


@pytest.mark.parametrize("spoil", [
    _swap_markets, _move_hour, _double,
    lambda a: a.update(trades=0, trades_sha256=bench.digest([])),
    lambda a: a["valid"]["SYN-W00"][0].__setitem__(0, a["valid"]["SYN-W00"][0][0] + 1),
    lambda a: a["valid"].pop("SYN-B00-a"),
    lambda a: a["rest"]["SYN-W00"].reverse(),
    lambda a: a["catalog"].update({"SYNA-0": False}),
    lambda a: a["observations"]["KNYC"].__setitem__(1, 288),
])  # fmt: skip
def test_g1_14_any_wrong_output_is_noticed(day, spoil):
    made, actual, _ = day
    actual = copy.deepcopy(actual)
    spoil(actual)
    assert bench.mismatches(made["expected"], actual)


def test_g1_30_out_of_order_stream_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "listings", lambda: iter([(9000, bench._text("/x", {}), []), (25, bench._text("/x", {}), [])]))
    with pytest.raises(AssertionError, match="时间倒退"):
        bench.generate(tmp_path / "d", 3000, 4096, check_every=1800)


def test_g1_29_boundary_check_notices_a_swapped_member(tmp_path):
    root = tmp_path / "d"
    bench.generate(root, 3000, 4096, check_every=1800)
    order = [f"sealed/{x}.jsonl" for x in bench.SegmentReader(root).segments]
    files = bench.boundary(root, dict.fromkeys(order[:200]))
    assert [k for k in files if k.startswith("sealed/")] == order[:200] and bench.mismatches({"f": files}, {"f": files}) == []
    swapped = {**{k: v for k, v in files.items() if k != order[5]}, order[300]: order[300][7:-6]}
    assert len(swapped) == len(files) and bench.mismatches({"f": bench.boundary(root, swapped)}, {"f": swapped})


def test_g1_34_published_segments_and_records_match_the_directory(day):
    """登记清单、关闭时的隐式封段都要计入；空封、漏收与崩溃不得计入。"""
    made, _, root = day
    segments = {p.stem: p.read_bytes().count(b"\n") - 1 for p in (root / "sealed").iterdir()}
    names = [n for n, _ in made["published"]]
    assert sorted(names) == sorted(segments) and all(segments.values())
    w = made["writer"]
    damaged = sum(p.read_bytes().count(b"\n") - 1 for p in (root / "damaged").iterdir())
    assert w["records_written"] == sum(segments.values()) + damaged == made["records"] + damaged == w["alone"]["records"]
    assert w["alone"]["busy_s"] <= w["wall_s"]


def test_g1_35_absent_checks_never_pass(day):
    """没有一次备份成功，或最后一次备份已含全部段，都要得到明确结论。"""
    made, _, root = day
    assert bench.verdict(dict.fromkeys(bench.REQUIRED, True))[1] == 0
    for k in bench.REQUIRED:
        lines, code = bench.verdict({x: True for x in bench.REQUIRED if x != k})
        assert code == 1 and f"MISSING {k}" in lines
    checks, _ = bench.live_copies(root.parent, made["published"], [{"code": 1}, {"code": 1}])
    lines, code = bench.verdict(checks)
    assert code == 1 and checks["边界核对能发现换掉的成员"] and lines[1].startswith("FAIL") and lines[2].startswith("MISSING")


def test_g1_51_only_real_copying_counts_as_overlap(day, monkeypatch):
    """全部命中、或只在写目录清单时封段，重叠为零；真正复制中发布的才计入。"""
    made, _, root = day
    monkeypatch.setattr(bench, "run", lambda *a: {"build_sha256": "x"})
    monkeypatch.setattr(bench, "assemble", lambda *a: None)
    monkeypatch.setattr(bench, "boundary", lambda root, files: dict(files))
    monkeypatch.setattr(bench, "members", lambda path: {})
    base = {"code": 0, "path": "x", "from": 0.0, "to": 10.0}
    cases = [({"copies": [], "reused": 9}, 5.0, False), ({"copies": [(1.0, 2.0)], "reused": 0}, 9.5, False), ({"copies": [(1.0, 2.0), (3.0, 4.0)], "reused": 0}, 2.5, False), ({"copies": [(1.0, 2.0), (3.0, 4.0)], "reused": 0}, 3.5, True)]
    for extra, at, want in cases:
        checks, _ = bench.live_copies(root.parent, [("s", at)], [{**base, **extra}])
        assert checks["边录制边备份：均成功，复制期间有新段封存"] is want


def test_g1_51_backup_reports_what_it_really_copied(day, tmp_path):
    from kqr.ingest.backup import backup

    root, seen = day[2], []
    for _ in range(2):
        backup(root, tmp_path / "b", lambda *a: seen.append(a))
    half = len(seen) // 2
    assert [a[0] for a in seen[:half]] == [a[0] for a in seen[half:]] and all(a[1] for a in seen[:half]) and not any(a[1] for a in seen[half:])
    assert all(a[2] <= a[3] for a in seen)


@pytest.mark.parametrize("form", ["plain", "packed", "mixed", "both"])
@pytest.mark.parametrize("objects", [True, False])
def test_g1_45_backup_metering_and_boundary_for_every_form_of_storage(tmp_path, monkeypatch, form, objects):
    """纯原文、纯压缩、混合、两种并存，有无二进制对象：真正的成员复制都有起止时刻，重复备份记为零次，边界按原文核对，换掉成员必败。"""
    from test_compact import PLAN, fill

    root = tmp_path / "d"
    fill(root, 12, objects=objects)
    order = bench.SegmentReader(root).segments
    keep = {n: (root / "sealed" / f"{n}.jsonl").read_bytes() for n in order}
    for n in order[: {"plain": 0, "mixed": 6}.get(form, len(order))]:
        bench_compact.compact_segment(root, n)
        if form == "both":
            (root / "sealed" / f"{n}.jsonl").write_bytes(keep[n])
    first, second = (bench.metered_backup(tmp_path) for _ in range(2))
    files = bench.members(first["path"])
    assert len(first["copies"]) == len(files) and first["reused"] == 0 and all(first["from"] <= a <= b <= first["to"] for a, b in first["copies"])
    assert second["copies"] == [] and second["reused"] == len(files) and bench.members(second["path"]) == files
    assert bench.boundary(root, files) == files and {k[7:-6] for k in files if k.startswith("sealed/")} == set(order)
    monkeypatch.setattr(bench, "run", lambda *a: {"build_sha256": "x"})
    middle = sum(first["copies"][3]) / 2
    checks, problems = bench.live_copies(tmp_path, [("s", middle)], [{**first, "code": 0}, {**second, "code": 0}])
    assert all(checks.values()) and problems == [] and len(checks) == 4
    assert build(tmp_path / "same_boundary", PLAN) == build(root, PLAN)


def test_g1_45_boundary_reads_packed_segments_independently(tmp_path):
    from test_compact import fill

    from kqr.ingest.segments import pack

    root = fill(tmp_path / "d")
    bench_compact.compact(root, set())
    path = next((root / "sealed").glob("*.xz"))
    good = bench.originals(root)[path.name.partition(".")[0]][1]
    path.chmod(0o600)
    path.write_bytes(pack(good.replace(b"SYN", b"SYX", 1)))
    with pytest.raises(AssertionError):
        bench.originals(root)


def test_receive_bench_reads_every_frame():
    found = bench_receive.measure(3000)
    assert found["frames"] == 3000 and found["segments"] >= 1 and found["received_per_s"] >= found["durable_per_s"] > 0 and 0 <= found["delay_ms"]["p50"] <= found["delay_ms"]["max"]


def test_g1_109_03_a_frame_missing_in_the_middle_is_an_error():
    """末序号不变，只凭它看不出漏帧。"""
    with pytest.raises(RuntimeError, match="序号连续"):
        bench_receive.measure(500, missing=200, timeout_s=60)


def test_g1_109_03_a_failure_before_the_first_frame_ends_in_time(monkeypatch):
    async def refuse(self):
        raise OSError("连不上")

    monkeypatch.setattr(bench_receive.Recorder, "run", refuse)
    with pytest.raises(OSError, match="连不上"):
        bench_receive.measure(10, timeout_s=60)

    async def silent(self):
        await asyncio.sleep(3600)

    monkeypatch.setattr(bench_receive.Recorder, "run", silent)
    with pytest.raises(TimeoutError, match="只收到序号 None"):
        bench_receive.measure(10, timeout_s=3)


def test_g1_109_03_a_slow_disk_at_the_end_shows_in_the_durable_time(monkeypatch):
    import kqr.ingest.segments as segments

    real = segments.sync
    monkeypatch.setattr(segments, "sync", lambda fd: (time.sleep(0.3), real(fd)))
    found = bench_receive.measure(300)
    assert found["durable_s"] >= found["receive_s"] + 0.6


@pytest.mark.parametrize("before", [None, "原来的.pem"])
def test_g1_109_05_a_failed_start_restores_the_trust_setting(monkeypatch, before):
    """推送进程没能启动：报错，信任设置恢复成调用之前的样子。"""
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    if before:
        monkeypatch.setenv("SSL_CERT_FILE", before)
    monkeypatch.setattr("multiprocessing.process.BaseProcess.start", lambda self: (_ for _ in ()).throw(OSError("无法启动")))
    with pytest.raises(OSError, match="无法启动"):
        bench_receive.measure(10)
    assert os.environ.get("SSL_CERT_FILE") == before
