"""逐笔归并在坏记录与受限资源下的回归（PR #10 初审 G1-10-TS、G1-10-FD）。只用合成数据。"""

import gc
import json
import sys
import tracemalloc

import pytest
from helpers import PAIRS, child, trade, trade_records

from kqr.core.canonical import sha256
from kqr.standard.trades import _Sorted, merge_trades

# trade_records() 的固定结果。改动归并实现不得改变它；只有成交事实或证据的格式有意变更时才更新。
BASELINE = {"facts": 294, "facts_sha256": "46190b4dcc5884e90782168ed0fd385aa865c9b84c9fff67304447cce97093d7", "evidence": 600, "evidence_sha256": "4df0f196241c1dfe6d080ae201f409cad7b829a0a86dd97f74c90be13bc62edf", "conflicts": 12}
NOFILE = 64
linux = pytest.mark.skipif(sys.platform != "linux", reason="资源上限按 Linux 语义核对")


def summary(m):
    return list(m.facts()), m.evidence_count, m.evidence_sha256, m.conflicts


@pytest.mark.parametrize("batch", [{"batch": 1}, {}], ids=["batch1", "default"])
@pytest.mark.parametrize("ts_ms", [123.5, 1893509460123.0, True, None, "1893509460123"], ids=["fraction", "integral_float", "bool", "null", "text"])
def test_g1_10_ts_bad_time_rejects_only_that_record(ts_ms, batch):
    rows = []
    for n, (tid, ts) in enumerate([("a", 1893509460123), ("bad", ts_ms), ("c", 1893509460124)]):
        raw = json.dumps(trade(tid, n + 1, ts_ms=ts))
        rows.append({"kind": "ws_frame", "source": "kalshi_ws", "environment": "synthetic", "connection_instance_id": "c1", "received_at_ns": 1,
                     "ingest_seq": n, "raw_ref": f"r:{n}", "raw": raw, "raw_sha256": sha256(raw)})  # fmt: skip
    m, clean = merge_trades(rows, **batch), merge_trades([rows[0], rows[2]], **batch)
    assert [r["raw_ref"] for r in m.rejected] == ["r:1"]
    assert summary(m) == summary(clean) and not clean.rejected and [(k[2], f["trade_time_ms"]) for k, f in m.facts()] == [("a", 1893509460123), ("c", 1893509460124)]


@pytest.mark.parametrize("batch", [1, 2, 7, PAIRS, PAIRS + 1])
def test_conflicts_across_small_batches_match_a_single_batch(batch):
    whole = merge_trades(trade_records)
    assert len(whole.conflicts) == BASELINE["conflicts"] and summary(merge_trades(trade_records, batch=batch)) == summary(whole)


@pytest.fixture
def limited(plain_dir):
    """limited(mode, **上限) 在子进程内运行；临时文件只能进 tmp，且无论成败都不得遗留。"""
    paths = {"tmp": plain_dir / "tmp", "data": plain_dir / "data", "plan": plain_dir / "plan.json", "out": plain_dir / "out" / "report.json"}
    for d in (paths["tmp"], paths["out"].parent):
        d.mkdir()
        d.chmod(0o777)

    def run(mode, **limits):
        r = child("limits_child.py", json.dumps({"mode": mode, **{k: str(v) for k, v in paths.items()}, **limits}))
        assert not list(paths["tmp"].iterdir())
        return r

    run.out = paths["out"]
    return run


@linux
@pytest.mark.parametrize("limits", [{}, {"batch": 1, "nofile": NOFILE}, {"batch": 7, "nofile": NOFILE}], ids=["default", "batch1", "batch7"])
def test_g1_10_fd_merge_matches_the_fixed_baseline(limited, limits):
    r = limited("merge", **limits)
    assert r.returncode == 0, r.stderr[-2000:]
    assert json.loads(r.stdout) == BASELINE


@linux
def test_merge_out_of_space_fails_then_retry_matches_the_baseline(limited):
    r = limited("merge", batch=100, fsize=256)
    assert r.returncode != 0 and "OSError" in r.stderr and not r.stdout
    assert json.loads(limited("merge", batch=100).stdout) == BASELINE


@linux
def test_build_under_limits_publishes_whole_reports_or_nothing(limited):
    assert limited("record").returncode == 0
    assert limited("build").returncode == 0
    want = limited.out.read_bytes()
    limited.out.unlink()

    r = limited("build", batch=100, fsize=256)
    assert r.returncode == 1 and "重建中止：OSError" in r.stderr and not list(limited.out.parent.iterdir())

    r = limited("build", batch=1, nofile=NOFILE)
    assert r.returncode == 0, r.stderr[-2000:]
    assert limited.out.read_bytes() == want and json.loads(want)["counts"]["trade_conflicts"] == BASELINE["conflicts"]


def one_key(n):
    """同一 trade_id 的 n 份不同内容。"""
    for i in range(n):
        raw = json.dumps(trade("same", i + 1, ts_ms=1893509460000 + i))
        yield {"kind": "ws_frame", "source": "kalshi_ws", "environment": "synthetic", "connection_instance_id": "c1", "received_at_ns": 1,
               "ingest_seq": i, "raw_ref": f"r:{i}", "raw": raw, "raw_sha256": sha256(raw)}  # fmt: skip


def test_one_key_with_many_contents_is_isolated_without_holding_them(monkeypatch, tmp_path):
    """单键大量异文：整笔隔离，证据齐全，摘要与批大小无关；读取该键时不把全部内容放进内存；用完即清理。"""
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    whole = merge_trades(lambda: one_key(600))
    assert list(whole.facts()) == [] and len(whole.conflicts) == whole.evidence_count == 600
    for batch in (1, 7, 100):
        with merge_trades(lambda: one_key(600), batch=batch) as m:
            assert summary(m) == summary(whole)
    whole.close()
    assert not list(tmp_path.iterdir())
    with _Sorted(7) as rows:  # 冲突键剩余的内容跳过后，紧接的键仍各输出一次
        for i in range(50):
            rows.add(("b",), {"n": i})
        for key in "ac":
            rows.add((key,), {"n": 0})
        assert [(key, len(contents)) for key, contents in rows.groups()] == [(("a",), 1), (("b",), 2), (("c",), 1)]

    def peak(n):
        """只量读取分组这一步。冲突明细本来就随异常数量增长，不在其内。"""
        with _Sorted(100) as rows:
            for i in range(n):
                rows.add(("same",), {"n": i, "pad": "x" * 200})
            gc.collect()
            tracemalloc.start()
            assert [len(contents) for _, contents in rows.groups()] == [2]
            used = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        return used

    small, large = peak(1550), peak(6350)  # 两者归并的路数相近，内存中各剩半批
    assert large < small * 1.5 + 100_000, (small, large)
