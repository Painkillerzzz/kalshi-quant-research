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
    assert code == 0 and out["as_assumed"] and (out["trade_frames"], out["lanes"], out["lanes_proven"], out["promises_broken"]) == (8, 2, 2, 0)
    assert out["subscriptions_with_several_markets"] == 2 and out["disorder"] == {"in_order": 8} and out["markets"]["promised_ppm"] == out["lanes_ppm"]["promised_ppm"] == 866_666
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
    assert code == 3 and out["causes"] == {"awaiting_trade": 1, "channel_degraded": 1} and out["lanes_proven"] == 0


def test_unusable_input_is_refused(check, tmp_path):
    assert tool.main(["--market-dir", str(tmp_path / "none")]) == 1

    def spoil(root):
        (path,) = (root / "sealed").iterdir()
        path.chmod(0o600)
        path.write_bytes(b"x")

    assert check(good(), before=spoil)[0] == 1


def shares(t):
    out = tool.examine(in_order(t))
    return [out[k][f"{name}_ppm"] for k in ("lanes_ppm", "markets") for name in ("promised", "standing", "usable")], out


def test_trd_136_08_overlapping_stretches_are_counted_once_inside_the_observed_window():
    """同一路两段先后给出 [2, 19) 与 [2, 21)，观察窗 [1, 22] 共 21 秒：并集 19 秒，不是 36 秒。"""
    event = lambda at, name: t.add(T0 + at, "ws_event", "c1", event=name, channel="trade", reason="x")  # noqa: E731
    t = Books().open(T0 + 1, markets=(M1,))
    t.trade(T0 + 1, "a", 1)
    t.trade(T0 + 20, "b", 2)
    event(20.2, "channel_degraded")
    event(20.4, "channel_recovered")
    t.trade(T0 + 21, "a", 3, ts_ms=(T0 + 1) * 1000)
    t.trade(T0 + 22, "c", 4)
    got, out = shares(t)
    assert got == [19 * 10**6 // 21, 19 * 10**6 // 21, 0] * 2 and out["promises_broken"] == 0


def test_a_short_window_never_exceeds_the_whole():
    t = Books().open(T0, markets=(M1,))
    for i in range(4):  # 1 秒内收到成交时刻相隔很远的四笔
        t.trade(T0 + 0.25 * (i + 1), f"t{i}", i + 1, ts_ms=(T0 - 400 + 100 * i) * 1000)
    got, _ = shares(t)
    assert all(0 <= x <= 10**6 for x in got)


def test_usable_time_needs_a_whole_window_free_of_doubt():
    """200 秒连续证明 [1, 199)。窗口 60 秒：无疑点时可用 [61, 199)；100 秒处有争议时为 [61, 100) 与 [160.001, 199)。"""
    def go(doubt):
        t = Books().open(T0, markets=(M1,))
        for i, at in enumerate((0, 100, 200), 1):
            t.trade(T0 + at, f"t{i}", i)
        if doubt == "争议":
            t.open(T0 + 1, "c2", sub="b", markets=(M1,))
            t.trade(T0 + 101, "t2", 1, conn="c2", ts_ms=(T0 + 100) * 1000, count="9.00")
        elif doubt == "撤回":
            t.trade(T0 + 200, "x", 2)
        elif doubt == "漏收":
            t.open(T0 + 1, "c2", sub="b", markets=(M1,))
            t.trade(T0 + 200, "late", 1, conn="c2", ts_ms=(T0 + 100) * 1000)
        return shares(t)[0][3:]

    assert go(None) == [990_000, 990_000, 690_000]
    for doubt in ("争议", "撤回", "漏收"):
        assert go(doubt) == [990_000, 990_000, (39_000 + 38_999) * 1000 // 200], doubt


def test_a_proof_cut_back_by_late_trades_keeps_only_what_still_stands():
    """先承诺 [1, 19)，随后见到晚 5 秒的一笔，两端都要多让出 5 秒：仍成立的只有 [5.001, 14.999)。"""
    t = Books().open(T0, markets=(M1,))
    for i, (at, made) in enumerate(((0, 0), (20, 20), (21, 15)), 1):
        t.trade(T0 + at, f"t{i}", i, ts_ms=(T0 + made) * 1000)
    got, out = shares(t)
    assert got[3:] == [18_000 * 10**6 // 21_000, (20_000 - 2 * 5001) * 10**6 // 21_000, 0] and out["promises_broken"] == 1


def test_a_market_is_covered_by_any_of_its_lanes_and_time_without_proof_stays_in_the_denominator():
    t = Books().open(T0, markets=(M1,)).open(T0, "c2", sub="b", markets=(M1,))
    t.trade(T0, "a", 1)
    t.trade(T0 + 100, "b", 2)
    t.trade(T0 + 100, "b", 1, conn="c2")
    t.trade(T0 + 200, "c", 2, conn="c2")
    t.add(T0 + 200, "ws_event", "c1", event="channel_degraded", channel="market_lifecycle_v2", reason="x")
    got, _ = shares(t)
    assert got[:2] == [490_000] * 2 and got[3:5] == [980_000] * 2  # [1, 99) 与 [101, 199)


def test_trd_136_09_equal_hashes_do_not_merge_different_trades(monkeypatch):
    class Same(str):
        __hash__ = lambda self: 1  # noqa: E731

    heard = tool.Heard()
    a, b = ({"ticker": Same(x), "trade_time_ms": 5, "yes_price_e4": 1} for x in ("m", "n"))
    assert [heard.fresh(Same("i"), a), heard.fresh(Same("i"), b), heard.fresh(Same("i"), dict(a)), heard.fresh(Same("j"), a)] == [True, True, False, True]


def made(t, *trades, conn="c1", first=1):
    for i, (at, ms) in enumerate(trades, first):
        t.trade(T0 + at, f"{conn}-{i}", i, conn=conn, ts_ms=T0 * 1000 + ms)
    return t


def test_trd_147_01_a_proof_emptied_by_a_late_trade_leaves_nothing_standing(check):
    """先承诺 [1, 199)。201 秒收到成交时刻 0.5 秒的一笔，在承诺之外，但两端要多让出 199.501 秒，整段不再成立。"""
    late = ((0, 0), (200, 200_000), (201, 500))
    code, out, _ = check(made(Books().open(T0, markets=(M1,)), *late))
    assert code == 3 and out["promises_broken"] == 0 and out["causes"] == {"awaiting_trade": 1, "excess_disorder": 1}
    assert out["markets"] == {"count": 1, "observed_ms": 201_000, "promised_ppm": 198 * 10**6 // 201, "standing_ppm": 0, "usable_ppm": 0, "worst_usable_ppm": 0} and out["lanes_proven"] == 0

    got, out = shares(made(Books().open(T0, markets=(M1,)), *late, (600, 600_000)))  # 恢复后只算新的区间 [199.501, 400.499)
    assert got[3:] == [(198_000 + 200_998) * 10**6 // 600_000, 200_998 * 10**6 // 600_000, 140_998 * 10**6 // 600_000] and not out["promises_broken"]


def test_a_normal_end_keeps_the_last_proof_and_a_reconnect_adds_its_own(check):
    def go(reopen):
        t = made(Books().open(T0, markets=(M1,)), (0, 0), (200, 200_000))
        t.add(T0 + 201, "ws_close", "c1", reason="closed")
        return made(t.open(T0 + 202, "c2", markets=(M1,)), (210, 210_000), (400, 400_000), conn="c2") if reopen else t

    assert shares(go(False))[0][3:] == [198_000 * 10**6 // 201_000] * 2 + [138_000 * 10**6 // 201_000]
    assert shares(go(True))[0][3:] == [(198_000 + 188_000) * 10**6 // 400_000] * 2 + [(138_000 + 128_000) * 10**6 // 400_000]
    assert check(go(True))[0] == 0


def test_disorder_beyond_the_allowance_is_not_a_pass_even_if_every_promise_held(check):
    t = made(Books().open(T0, markets=(M1,)), (0, 0), (1.5, 1_500), (1.6, 300), (300, 300_000))
    code, out, _ = check(t)
    assert code == 3 and out["worst_disorder_ms"] == 1200 and out["promises_broken"] == 0 and out["lanes_proven"] == 1
