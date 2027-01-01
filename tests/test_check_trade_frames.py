"""逐笔帧实录核对工具：只输出份数与毫秒数，任何不符前提的迹象都不得返回 0。数据全部合成。"""

import importlib.util
import json
from pathlib import Path

import pytest
from test_book import M1, M2, Books, in_order

from kqr.ingest.segments import SegmentStore

spec = importlib.util.spec_from_file_location("check_trade_frames", Path(__file__).parents[1] / "tools/check_trade_frames.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

T0 = 1_893_456_000


def good():
    t = Books().open(T0).open(T0, "c2", sub="b")
    t.snap(T0 + 1, 1)
    for i, at in enumerate((2, 10, 20, 30), 1):
        for conn in ("c1", "c2"):
            t.trade(T0 + at, f"trade-{i}", i, m=M2 if i == 2 else M1, conn=conn, ts_ms=(T0 + at) * 1000 - 40)
    return t


@pytest.fixture
def check(tmp_path, capsys):
    def go(t, *extra, before=lambda root: None):
        rows = in_order(t)
        clock = iter(r["received_at_ns"] for r in [rows[0], *rows, *[rows[-1]] * 50]).__next__
        with SegmentStore(tmp_path / "m", environment="synthetic", clock=clock) as s:
            for r in rows:
                s.append({k: v for k, v in r.items() if k not in ("ingest_seq", "raw_ref", "raw_sha256", "environment")})
        before(tmp_path / "m")
        code = tool.main(["--market-dir", str(tmp_path / "m"), *extra])
        text = capsys.readouterr().out
        return code, json.loads(text) if text else None, text

    return go


def test_consecutive_frames_pass_and_only_counts_are_printed(check):
    code, out, text = check(good())
    assert code == 0 and out["as_assumed"] and (out["trade_frames"], out["lanes"], out["lanes_ever_proven"], out["promises_broken"]) == (8, 2, 2, 0)
    assert out["subscriptions_with_several_markets"] == 2 and out["disorder"] == {"in_order": 8} and all(x > 800_000 for x in out["proven_ppm_of_whole_span"])
    assert not [x for x in (M1, M2, "trade-", "0.41", str(T0)[:8]) if x in text]


def test_any_sign_against_the_premises_is_reported(check):
    t = good()
    t.trade(T0 + 40, "x", 6)
    code, out, _ = check(t)
    assert code == 3 and out["causes"]["sequence_gap"] == 1


def test_a_late_trade_inside_a_promised_span_is_reported(check):
    t = good()
    t.trade(T0 + 31, "x", 5, ts_ms=(T0 + 15) * 1000)
    t.trade(T0 + 32, "y", 6, ts_ms=(T0 + 16) * 1000, is_block_trade=True)
    code, out, _ = check(t)
    assert code == 3 and (out["promises_broken"], out["block_trades"], out["disorder"]["later"], out["worst_disorder_ms"]) == (1, 1, 1, 14_960)


def test_trd_136_05_a_promise_stands_after_its_proof_has_ended(check):
    t = Books().open(T0).open(T0, "c2", sub="b", markets=(M2,))
    event = lambda at, name: t.add(T0 + at, "ws_event", "c1", event=name, channel="trade", reason="x")  # noqa: E731
    t.trade(T0 + 1, "a", 1)
    t.trade(T0 + 20, "b", 2)  # 已承诺 2 至 19 秒
    event(21, "channel_degraded")
    event(22, "channel_recovered")
    t.trade(T0 + 23, "b", 3, ts_ms=(T0 + 20) * 1000)  # 同一笔又送来一次，不是新成交
    t.trade(T0 + 24, "late", 4, ts_ms=(T0 + 15) * 1000)
    t.trade(T0 + 25, "late", 5, ts_ms=(T0 + 15) * 1000)
    t.trade(T0 + 60, "c", 6)
    code, out, _ = check(t)
    assert code == 3 and out["promises_broken"] == 1


@pytest.mark.parametrize("conn", ["c1", "c2"], ids=["同一连接", "另一连接"])
@pytest.mark.parametrize("change, broken", [({}, 0), ({"m": M2}, 1), ({"count": "9.00"}, 1), ({"ts_ms": (T0 + 16) * 1000}, 1)], ids=["原样重发", "另一市场", "数量不同", "时刻不同"])
def test_trd_136_06_the_same_trade_id_counts_as_known_only_when_everything_matches(conn, change, broken):
    """没有依据认定成交编号跨市场、跨订阅唯一，因此只有市场与内容全同才算同一笔。"""
    t = Books().open(T0).open(T0, "c2", sub="b")
    t.trade(T0 + 1, "a", 1)
    t.trade(T0 + 15, "same", 2)
    t.trade(T0 + 30, "b", 3)  # 已承诺 2 至 29 秒
    t.trade(T0 + 31, "same", 4 if conn == "c1" else 1, conn=conn, **{"ts_ms": (T0 + 15) * 1000, **change})
    assert tool.examine(in_order(t))["promises_broken"] == broken


def test_a_promise_is_broken_by_what_another_lane_heard_but_only_for_its_own_markets(check):
    for market, broken in ((M1, 1), (M2, 0)):
        t = Books().open(T0, markets=(M1,)).open(T0, "c2", sub="b")
        t.trade(T0 + 1, "a", 1)
        t.trade(T0 + 20, "b", 2)
        t.trade(T0 + 21, "missed", 1, conn="c2", m=market, ts_ms=(T0 + 15) * 1000)
        out = tool.examine(in_order(t))
        assert out["promises_broken"] == broken


def test_a_degraded_channel_or_a_silent_lane_is_not_a_pass(check):
    t = Books().open(T0)
    t.add(T0 + 1, "ws_event", "c1", event="channel_degraded", channel="trade", reason="x")
    code, out, _ = check(t)
    assert code == 3 and out["causes"] == {"awaiting_trade": 1, "channel_degraded": 1} and out["lanes_ever_proven"] == 0


def test_unusable_input_is_refused(check, tmp_path):
    assert tool.main(["--market-dir", str(tmp_path / "none")]) == 1

    def spoil(root):
        (path,) = (root / "sealed").iterdir()
        path.chmod(0o600)
        path.write_bytes(b"x")

    assert check(good(), before=spoil)[0] == 1
