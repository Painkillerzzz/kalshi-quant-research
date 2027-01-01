"""B4 快照核对，G1-16 坏页，G1-17 多路录制。"""

import asyncio
import json
import time

import pytest
from helpers import Tape, delta, http_server, snapshot
from test_quality import LIVE, M1, M2, PAST, T0, S, b_open, opened, plan, run_rows, seconds
from test_rest import client
from websockets.asyncio.server import serve

from kqr.build import build, main
from kqr.core.canonical import fixed
from kqr.ingest.rest import RequestRefused
from kqr.ingest.segments import SegmentReader, SegmentStore
from kqr.ingest.spot import spot_check
from kqr.ingest.ws import CaptureStopped, Recorder, record_all
from kqr.standard.continuity import Continuity
from kqr.standard.quality import quality_report

LEVEL = (("0.4000", "10.00"),)


def report(tape, end):
    return quality_report(tape.rows, plan(end))


# ---- 流内快照 ----


def test_b4_agreeing_snapshot_proves_a_quiet_market():
    tape = opened(Tape(), 0)
    tape.add(50, "ws_event", event="snapshot_check", markets=[M1, M2], command_id=9)
    tape.snap(51, 3, M1)
    tape.snap(51, 4, M2)
    tape.delta(52, 5, M2)
    r = report(tape, 52)
    assert seconds(r) == [("valid", None, 0, 52)] and r["snapshot_differences"] == []
    assert r["markets"][M1]["snapshot_checks"]["stream"] == {"requested": 1, "agreed": 1, "differed": 0}


def test_b4_difference_is_kept_as_evidence_and_the_doubtful_span_is_a_gap():
    tape = opened(Tape(), 0)
    tape.snap(20, 3, M1)
    tape.delta(30, 4, M1)  # 本地 11.00
    tape.snap(40, 5, M1, yes=(("0.4000", "12.00"),))
    tape.delta(50, 6, M1)
    before = json.dumps(tape.rows)
    r = report(tape, 50)
    assert seconds(r) == [("valid", None, 0, 20), ("gap", "snapshot_mismatch", 20, 40), ("valid", None, 40, 50)]
    (d,) = r["snapshot_differences"]
    assert d["levels"] == [["yes", 4000, 1100, 1200]] and d["source"] == "stream" and d["at_ns"] == 40 * S
    assert seconds(r, M2) == [("valid", None, 0, 50)] and r["total"]["unknown_gap_ns"] == 0
    assert json.dumps(tape.rows) == before


def test_b4_online_and_offline_agree_on_differences():
    tape = opened(Tape(), 0)
    tape.snap(40, 3, M1, yes=(("0.4000", "12.00"),))
    live = Continuity([M1, M2], 0)
    for r in tape.rows:
        live.feed(r)
    assert live.differences and list(live.differences) == report(tape, 41)["snapshot_differences"]


def emptied(sub=None):
    """M1 原有深度，第 20 秒收到空快照。"""
    tape = opened(Tape(), 0, sub=sub)
    tape.snap(20, 3, M1, yes=())
    return tape


LIFE = {"type": "market_lifecycle_v2", "sid": 9, "seq": 1, "msg": {"market_ticker": M1, "event_type": "determined"}}


def test_g1_18_unexplained_empty_book_is_not_kept_valid_by_other_markets():
    """生命周期频道降级时也是这样：只剩 M2 的帧与快照请求本身，都不能证明 M1 仍在订阅中。"""
    tape = emptied()
    tape.add(25, "ws_event", event="channel_degraded", channel="market_lifecycle_v2", reason="ack_timeout")
    tape.add(28, "ws_event", event="snapshot_check", markets=[M1, M2], command_id=9)
    tape.snap(30, 4, M2)
    tape.delta(40, 5, M2)
    r = report(tape, 40)
    assert seconds(r) == [("gap", "empty_unexplained", 0, 40)] and seconds(r, M2) == [("valid", None, 0, 40)]
    assert r["markets"][M1]["expected_ns"] == 40 * S and len(r["snapshot_differences"]) == 1 and r["explained_closes"] == []


def test_g1_18_repeated_empty_snapshots_explain_nothing():
    tape = emptied()
    tape.snap(30, 4, M1, yes=())
    tape.delta(40, 5, M2)
    r = report(tape, 40)
    assert seconds(r) == [("gap", "empty_unexplained", 0, 40)] and r["markets"][M1]["snapshot_checks"]["stream"]["agreed"] == 0


def test_g1_18_late_determination_states_when_it_became_known():
    tape = emptied()
    tape.frame(30, LIFE)
    tape.delta(40, 4, M2)
    r = report(tape, 40)
    assert seconds(r) == [("valid", None, 0, 20), ("gap", "empty_unexplained", 20, 30), ("not_open", "book_closed", 30, 40)]
    assert r["explained_closes"] == [{"market": M1, "emptied_at_ns": 20 * S, "known_at_ns": 30 * S, "evidence_ref": "t:5"}]


def test_g1_18_own_increment_proves_the_market_was_subscribed():
    tape = emptied()
    tape.delta(30, 4, M2)
    tape.delta(40, 5, M1)
    assert seconds(report(tape, 40)) == [("gap", "snapshot_mismatch", 0, 20), ("valid", None, 20, 40)]


def test_g1_18_later_depth_without_increments_is_another_mismatch():
    tape = emptied()
    tape.snap(40, 4, M1)
    tape.delta(50, 5, M1)
    r = report(tape, 50)
    assert seconds(r)[-1] == ("valid", None, 40, 50) and r["markets"][M1]["time_ns"]["valid"] == 10 * S and len(r["snapshot_differences"]) == 2


def test_g1_18_healthy_redundant_subscription_still_covers():
    tape = emptied("a")
    opened(tape, 21, "c2", sub="b")
    tape.delta(40, 3, M1, "c2")
    tape.delta(40, 4, M2)
    assert seconds(report(tape, 40))[-1] == ("valid", None, 21, 40)


def test_g1_18_empty_after_reconnect_needs_an_explanation_only_if_there_was_depth():
    for before, want in (((("0.4000", "10.00"),), "empty_unexplained"), ((), None)):
        tape = Tape()
        for t, conn in ((0, "c1"), (30, "c2")):
            tape.add(t, "ws_open", conn, subscription={"market_tickers": [M1, M2]})
            tape.frame(t, {"type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": 1}}, conn)
            tape.snap(t, 1, M1, conn, yes=before if t == 0 else ())
            tape.snap(t, 2, M2, conn)
            tape.delta(t + 20, 3, M2, conn)
        last = seconds(report(tape, 50))[-1]
        assert last == (("gap", "empty_unexplained", 30, 50) if want else ("valid", None, 30, 50))


def test_g1_18_level_by_level_depletion_is_normal():
    tape = opened(Tape(), 0)
    tape.delta(20, 3, M1, d="-10.00")
    tape.snap(30, 4, M1, yes=())
    tape.delta(40, 5, M2)
    r = report(tape, 40)
    assert seconds(r) == [("valid", None, 0, 40)] and r["markets"][M1]["snapshot_checks"]["stream"]["agreed"] == 1


def test_b4_mismatch_does_not_swallow_a_later_gap():
    tape = emptied()
    tape.delta(30, 4, M2)
    tape.delta(40, 9, M2)  # 断号
    tape.snap(50, 10, M1)
    tape.snap(50, 11, M2)
    tape.delta(60, 12, M2)
    assert seconds(report(tape, 60)) == [
        ("gap", "snapshot_mismatch", 0, 20), ("gap", "empty_unexplained", 20, 40), ("resync", "awaiting_snapshot", 40, 50), ("valid", None, 50, 60),
    ]  # fmt: skip


def rebuilt(last, *, reconnect=False, sub=None):
    """20 秒清空；30 秒 M2 连续；40 秒断号（或断线重连）；50 秒 M1 快照仍为空；60 秒 last 写入 M1 的增量。"""
    tape = emptied(sub)
    tape.delta(30, 4, M2)
    conn, seq = "c1", 10
    if reconnect:
        tape.add(35, "ws_close", reason="x")
        conn, seq = "c2", 1
        b_open(tape, 40, conn, sub=sub)
    else:
        tape.delta(40, 9, M2)
    tape.snap(50, seq, M1, conn, yes=())
    tape.snap(50, seq + 1, M2, conn)
    last(tape, seq + 2, conn)
    return tape


@pytest.mark.parametrize("reconnect", [False, True])
def test_g1_18_increment_after_rebuilding_reaches_back_only_to_its_own_segment(reconnect):
    tape = rebuilt(lambda x, seq, c: x.delta(60, seq, M1, c), reconnect=reconnect)
    rest(tape, 44, 45)  # 空簿，与重建前后的本地簿都相同
    r = report(tape, 60)
    assert seconds(r) == [
        ("gap", "snapshot_mismatch", 0, 20), ("gap", "empty_unexplained", 20, 40), ("resync", "awaiting_snapshot", 40, 50), ("valid", None, 50, 60),
    ]  # fmt: skip
    assert r["markets"][M1]["snapshot_checks"]["rest"] == {"agreed": 0, "differed": 0, "incomparable": 1}
    # G1-26：有效区间引用 50 秒的基准快照；旧引用只解释旧区间；结论到 60 秒才成立
    ref = {(x["received_at_ns"] // S, M1 in x.get("raw", "")): x["raw_ref"] for x in tape.rows if x["kind"] == "ws_frame"}
    assert [s["evidence_ref"] for s in r["markets"][M1]["intervals"]][:2] == [ref[20, True]] * 2
    assert r["markets"][M1]["intervals"][-1]["evidence_ref"] == ref[50, True]
    assert r["explained_resumptions"] == [
        {"market": M1, "emptied_at_ns": 20 * S, "emptied_ref": ref[20, True], "valid_from_ns": 50 * S, "baseline_ref": ref[50, True], "known_at_ns": 60 * S, "evidence_ref": ref[60, True]}
    ]
    early = report(tape, 55)  # 55 秒时还不知道，报告须能看出这一点
    assert seconds(early)[-1] == ("valid", None, 50, 55) and early["explained_resumptions"] == r["explained_resumptions"]


BAD_LEVELS = [("maybe", "0.4000", "1.00"), (None, "0.4000", "1.00"), ([], "0.4000", "1.00"), ("yes", "1.2000", "1.00"), ("yes", "0.0000", "1.00"), ("yes", "1.0000", "1.00"), ("yes", 0.4, "1.00"), ("yes", "0.4000", 1), ("yes", "NaN", "1.00")]


def raw_delta(tape, t, seq, side, price, count, m=M1):
    return tape.frame(t, {"type": "orderbook_delta", "sid": 1, "seq": seq, "msg": {"market_ticker": m, "side": side, "price_dollars": price, "delta_fp": count, "ts_ms": int(t * 1000)}})


def live(tape, end, m=M1):
    """在线状态机走同样的记录，不预先知道冲突名单。"""
    c = Continuity([M1, M2], 0)
    for r in tape.rows:
        c.feed(r)
    return [(s["state"], s["cause"], s["start_ns"] / S, s["end_ns"] / S) for s in c.finish(end * S) if s["market"] == m and s["start_ns"] < s["end_ns"]]


@pytest.mark.parametrize("side,price,count", BAD_LEVELS)
def test_g1_24_malformed_increment_is_no_evidence(side, price, count):
    tape = emptied()
    tape.delta(30, 4, M2)
    raw_delta(tape, 40, 5, side, price, count)
    tape.delta(50, 6, M2)
    tape.snap(60, 7, M1)
    tape.delta(70, 8, M2)
    r = report(tape, 70)
    assert r["markets"][M1]["time_ns"]["valid"] == 10 * S and seconds(r)[-1] == ("valid", None, 60, 70) and r["explained_resumptions"] == []
    assert seconds(r, M2) == [("valid", None, 0, 70)]
    assert live(tape, 70) == seconds(r) and live(tape, 70, M2) == seconds(r, M2)


@pytest.mark.parametrize("side,price,count", BAD_LEVELS)
def test_g1_24_malformed_level_breaks_only_its_market(side, price, count):
    for snapshot_frame in (False, True):
        if snapshot_frame and side != "yes":
            continue
        tape = opened(Tape(), 0)
        tape.delta(10, 3, M1)
        bad = tape.snap(20, 4, M1, yes=[(price, count)]) if snapshot_frame else raw_delta(tape, 20, 4, side, price, count)
        tape.delta(30, 5, M2)
        r = report(tape, 30)
        assert seconds(r) == [("valid", None, 0, 10), ("gap", "inconsistent_book", 10, 20), ("resync", "awaiting_snapshot", 20, 30)]
        assert r["markets"][M1]["intervals"][-1]["evidence_ref"] == bad["raw_ref"] and seconds(r, M2) == [("valid", None, 0, 30)]
        assert live(tape, 30) == seconds(r)


def test_g1_24_valid_no_side_increment_is_evidence():
    tape = emptied()
    tape.delta(30, 4, M2)
    raw_delta(tape, 40, 5, "no", "0.3700", "1.00")
    assert seconds(report(tape, 40)) == live(tape, 40) == [("gap", "snapshot_mismatch", 0, 20), ("valid", None, 20, 40)]


@pytest.mark.parametrize("name", [None, [], 7, "", "  "])
def test_g1_24_unnamed_market_breaks_the_subscription(name):
    tape = opened(Tape(), 0)
    tape.delta(10, 3, M1)
    raw_delta(tape, 20, 4, "yes", "0.4000", "1.00", m=name)
    r = report(tape, 30)
    for m in (M1, M2):
        assert seconds(r, m)[0] == ("valid", None, 0, 10) and r["markets"][m]["time_ns"]["valid"] == 10 * S


def test_g1_24_duplicate_level_in_a_snapshot_is_refused():
    tape = opened(Tape(), 0)
    tape.snap(20, 3, M1, yes=[("0.4000", "1.00"), ("0.4000", "2.00")])
    tape.delta(30, 4, M2)
    assert seconds(report(tape, 30))[-1] == ("resync", "awaiting_snapshot", 20, 30)


# 每侧必须是数组、每档必须是二元数组；键恰好像价量的对象也不行
BAD_SIDES = [False, 0, "", {}, None, {"0.4000": "1.00"}, ["04"], [["0.4000"]], [["0.4000", "1.00", "x"]], [{"0.4000": 1, "10.00": 2}], [["4e-1", "1.00"]], [[" 0.4000", "1.00"]]]


def bad_snap(tape, t, seq, side, value, conn="c1"):
    return tape.frame(t, {"type": "orderbook_snapshot", "sid": 1, "seq": seq, "msg": {"market_ticker": M1, f"{side}_dollars_fp": value}}, conn)


@pytest.mark.parametrize("side", ["yes", "no"])
@pytest.mark.parametrize("value", BAD_SIDES)
@pytest.mark.parametrize("when", ["first", "after_gap", "awaiting_close"])
def test_g1_32_malformed_snapshot_is_never_a_baseline(when, value, side):
    """坏快照在首帧、断号后、已有收盘线索时出现，都不得恢复或确认收盘；同路的 M2 不受影响，其后的合法空簿照常生效。"""
    tape = Tape()
    if when == "first":
        tape.add(0, "ws_open", subscription={"market_tickers": [M1, M2]})
        tape.frame(0, {"type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": 1}})
        tape.snap(0, 1, M2)
        seq = 2
    else:
        opened(tape, 0)
        tape.delta(5, 3, M1)
        seq = 4
        if when == "after_gap":
            tape.snap(10, 6, M2)  # 跳过 4、5
            seq = 7
        else:
            tape.frame(10, LIFE)
    bad = bad_snap(tape, 20, seq, side, value)
    tape.delta(30, seq + 1, M2)
    tape.snap(40, seq + 2, M1, yes=())
    tape.delta(50, seq + 3, M2)
    r = report(tape, 50)
    after = [s for s in seconds(r) if s[3] > 20]
    assert not any(s[0] in ("valid", "not_open") and s[2] < 40 for s in after) and seconds(r) == live(tape, 50)
    assert bad["raw_ref"] in [s["evidence_ref"] for s in r["markets"][M1]["intervals"]]
    assert after[-1][0] == {"first": "valid", "after_gap": "gap", "awaiting_close": "not_open"}[when]  # 断开前有深度、恢复后为空，本就不能直接采信
    assert all(s[0] == "valid" for s in seconds(r, M2) if s[2] >= 10)


@pytest.mark.parametrize("body", [{}, {"yes_dollars_fp": []}, {"yes_dollars_fp": [], "no_dollars_fp": []}, {"no_dollars_fp": [["0.3700", "1.00"]]}])
def test_g1_32_absent_or_empty_side_is_legal(body):
    tape = Tape()
    tape.add(0, "ws_open", subscription={"market_tickers": [M1]})
    tape.frame(0, {"type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": 1}})
    tape.frame(0, {"type": "orderbook_snapshot", "sid": 1, "seq": 1, "msg": {"market_ticker": M1, **body}})
    tape.delta(10, 2, M1)
    assert seconds(quality_report(tape.rows, plan(10, [M1]))) == [("valid", None, 0, 10)]


@pytest.mark.parametrize("value", BAD_SIDES)
def test_g1_32_malformed_rest_book_is_incomparable(value):
    for side in ("yes", "no"):
        tape = opened(Tape(), 0)
        tape.snap(20, 3, M1, yes=())
        tape.delta(21, 4, M1)
        rest(tape, 30, 31, raw=json.dumps({"orderbook_fp": {"yes_dollars": [], "no_dollars": [], f"{side}_dollars": value}}))
        tape.delta(40, 5, M1)
        assert spot(tape, 40)[0] == {"agreed": 0, "differed": 0, "incomparable": 1}


@pytest.mark.parametrize("msg", [
    {**LIFE, "msg": {"market_ticker": [], "event_type": "determined"}}, {**LIFE, "sid": []}, {"type": "error", "msg": {"code": []}}, {"type": ["x"]},
])  # fmt: skip
def test_g1_32_unhashable_fields_do_not_abort_the_rebuild(msg):
    tape = opened(Tape(), 0)
    tape.frame(10, msg)
    tape.delta(20, 3, M1)
    tape.delta(20, 4, M2)
    assert seconds(report(tape, 20)) == live(tape, 20) == [("valid", None, 0, 20)]


@pytest.mark.parametrize("reconnect", [False, True])
def test_g1_26_evidence_times_do_not_depend_on_the_window(reconnect):
    """同一条恢复（20 清空、40 断开、50 新快照、60 证实），整窗、左窗、右窗给出相同的时刻与引用；区间只裁边界。"""
    tape = rebuilt(lambda x, seq, c: x.delta(60, seq, M1, c), reconnect=reconnect)
    tape.delta(70, 13 if not reconnect else 4, M2, "c2" if reconnect else "c1")
    cut = lambda a, b: quality_report(tape.rows, plan(b, start=a))  # noqa: E731
    whole = cut(0, 70)
    (x,) = whole["explained_resumptions"]
    assert [x[k] // S for k in ("emptied_at_ns", "valid_from_ns", "known_at_ns")] == [20, 50, 60]
    for at in (30, 45, 55, 58):
        left, right = cut(0, at), cut(at, 70)
        assert right["explained_resumptions"] == [x] and left["explained_resumptions"] == ([x] if at > 50 else [])
        for m in (M1, M2):
            time = {k: left["markets"][m]["time_ns"][k] + right["markets"][m]["time_ns"][k] for k in left["markets"][m]["time_ns"]}
            assert time == whole["markets"][m]["time_ns"]
    assert seconds(cut(55, 70)) == [("valid", None, 55, 70)]


def test_g1_18_illegal_increment_restores_nothing():
    """M2 先推进时间，M1 随后出现负深度：重建前后两种情形都不得恢复。"""
    tape = emptied()
    tape.delta(30, 4, M2)
    tape.delta(40, 5, M1, d="-1.00")
    tape.delta(50, 6, M2)
    assert report(tape, 50)["markets"][M1]["time_ns"]["valid"] == 0

    def bad(x, seq, c):
        x.delta(55, seq, M2, c)
        x.delta(60, seq + 1, M1, c, d="-1.00")
        x.delta(70, seq + 2, M2, c)

    assert report(rebuilt(bad), 70)["markets"][M1]["time_ns"]["valid"] == 0


def test_g1_18_redundant_line_covers_while_the_other_rebuilds():
    tape = rebuilt(lambda x, seq, c: x.delta(60, seq, M1, c), sub="a")
    other = opened(Tape(), 5, "r", sub="b")
    other.delta(60, 3, M1, "r")
    rows = sorted([*other.rows, *tape.rows], key=lambda x: (x["received_at_ns"], x["connection_instance_id"] == "r", x["ingest_seq"]))
    rows = [{**x, "ingest_seq": n, "raw_ref": f"t:{n}"} for n, x in enumerate(rows)]
    assert quality_report(rows, plan(60))["markets"][M1]["time_ns"]["valid"] == 55 * S


def test_b4_conflated_subscription_is_not_compared():
    tape = opened(Tape(), 0)
    tape.rows[0]["subscription"]["update_interval_ms"] = 100
    tape.snap(20, 3, M1, yes=(("0.4000", "12.00"),))
    tape.delta(40, 4, M1)
    r = report(tape, 40)
    assert r["snapshot_differences"] == [] and r["markets"][M1]["lost_ns"] == {"received_untimed": 40 * S}  # 聚合增量只给最后一次变化的时刻，不能证明及时


# ---- REST 抽检 ----


def rest(tape, asked, at, yes=(), no=(), market=M1, raw=None):
    body = {"orderbook_fp": {"yes_dollars": [list(x) for x in yes], "no_dollars": [list(x) for x in no]}}
    return tape.add(at, "rest_page", None, path=f"/markets/{market}/orderbook", params={}, requested_at_ns=int(asked * S), raw=json.dumps(body) if raw is None else raw)


def spot(tape, end=60):
    r = report(tape, end)
    return r["markets"][M1]["snapshot_checks"]["rest"], [d for d in r["snapshot_differences"] if d["source"] == "rest"], r


def checked(yes, *, asked=30, at=31, frames=((20, "1.00"), (30.5, "1.00"), (40, "1.00"))):
    tape, seq = opened(Tape(), 0), 3
    steps = sorted([*((t, 0, d) for t, d in frames), (at, 1, None)], key=lambda x: x[:2])
    for t, kind, d in steps:
        if kind:
            rest(tape, asked, at, yes)
        else:
            tape.delta(t, seq, M1, d=d)
            seq += 1
    return tape


@pytest.mark.parametrize("count,want", [("10.00", "differed"), ("11.00", "agreed"), ("12.00", "agreed"), ("13.00", "differed")])
def test_b4_rest_matches_any_book_inside_its_window(count, want):
    """窗口内本地簿先后为 11、12。20 秒之前的 10 与 40 秒之后的 13 都在窗外。"""
    tape = checked((("0.4000", count),))
    counts, diffs, r = spot(tape)
    assert counts == {"agreed": 0, "differed": 0, "incomparable": 0} | {want: 1}
    assert len(diffs) == (want == "differed")
    assert r["markets"][M1]["intervals"] == report(checked((("0.4000", "11.00"),)), 60)["markets"][M1]["intervals"]  # 抽检不影响区间


def test_b4_rest_gives_no_verdict_without_proven_continuity():
    silent = checked(LEVEL, frames=((20, "1.00"),))  # 其后再无帧
    tape = opened(Tape(), 0)
    tape.delta(20, 3, M1)
    rest(tape, 30, 31, LEVEL)
    tape.delta(40, 9, M1)  # 事后得知 20 秒起已断
    for t in (silent, tape):
        assert spot(t)[0] == {"agreed": 0, "differed": 0, "incomparable": 1}


@pytest.mark.parametrize("raw", ["", "{}", '{"orderbook_fp":{"yes_dollars":[["x","1.00"]],"no_dollars":[]}}'])
def test_b4_unreadable_rest_book_is_counted_not_fatal(raw):
    tape = opened(Tape(), 0)
    rest(tape, 10, 11, raw=raw)
    tape.delta(40, 3, M1)
    assert spot(tape)[0]["incomparable"] == 1


@pytest.mark.parametrize("unified", [True, False])
def test_b4_rest_no_side_is_converted_only_for_unified_pricing(unified):
    """REST 的 NO 买 0.37；统一轴订阅报为 0.63，默认订阅仍为 0.37。"""
    tape = Tape()
    tape.add(0, "ws_open", subscription={"market_tickers": [M1, M2], "use_yes_price": unified})
    tape.frame(0, {"type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": 1}})
    s = snapshot(1, M1)
    s["msg"]["no_dollars_fp"] = [["0.6300" if unified else "0.3700", "5.00"]]
    tape.frame(0, s)
    tape.snap(0, 2, M2)
    rest(tape, 20, 21, LEVEL, (("0.3700", "5.00"),))
    tape.delta(40, 3, M2)
    assert spot(tape)[0]["agreed"] == 1


def counted(r, m=M1):
    c = r["markets"][m]["snapshot_checks"]
    return sum(c["stream"].values()) + sum(c["rest"].values()) + len(r["snapshot_differences"]) + sum(x["late_frames"] for x in r["late_connections"])


def test_g1_19_events_are_counted_once_and_only_inside_the_window():
    """一次请求、一次一致、一次不一致（另有差异一条）、一次抽检、一条迟到帧。"""
    tape = opened(Tape(), 0)
    tape.add(10, "ws_event", event="snapshot_check", markets=[M1], command_id=9)
    tape.snap(12, 3, M1)
    tape.snap(20, 4, M1, yes=(("0.4000", "12.00"),))
    rest(tape, 24, 25, LEVEL)
    b_open(tape, 30, sub=None)
    tape.delta(35, 5, M1)
    tape.snap(40, 1, M1, "c2")
    total = lambda a, b: counted(quality_report(tape.rows, plan(b, start=a)))  # noqa: E731
    assert total(0, 50) == 6
    for cut in (10, 12, 20, 25, 35, 40):
        assert total(0, cut) + total(cut, 50) == 6
    assert total(50, 60) == 0 and total(12, 20) == 1


def test_g1_19_records_after_the_report_leave_no_trace():
    tape = opened(Tape(), 100)
    tape.add(110, "ws_event", event="snapshot_check", markets=[M1], command_id=9)
    tape.snap(111, 3, M1)
    rest(tape, 112, 113, LEVEL)
    r = report(tape, 10)
    assert counted(r) == 0 and r["total"]["coverage_ppm"] == 0


def revoked(sub=None):
    """10–11 秒抽检一致，15 秒连续帧，20 秒流内快照不一致，追溯撤销 [0,20)。"""
    tape = opened(Tape(), 0, sub=sub)
    rest(tape, 10, 11, LEVEL)
    tape.delta(15, 3, M2)
    tape.snap(20, 4, M1, yes=(("0.4000", "12.00"),))
    tape.delta(40, 5, M1)
    return tape


def test_g1_19_spot_verdict_follows_the_final_intervals():
    assert spot(revoked(), 40)[0] == {"agreed": 0, "differed": 0, "incomparable": 1}


def test_g1_19_an_independently_valid_line_keeps_its_verdict():
    tape = opened(Tape(), 0, "c2", sub="b")
    for x in revoked("a").rows:
        tape.add(x["received_at_ns"] / S, x["kind"], x["connection_instance_id"], **{k: v for k, v in x.items() if k not in ("kind", "connection_instance_id", "received_at_ns", "ingest_seq", "raw_ref")})
    tape.delta(40, 3, M1, "c2")
    assert spot(tape, 40)[0] == {"agreed": 1, "differed": 0, "incomparable": 0}


@pytest.mark.parametrize("damage,want", [((12, 12.5), "incomparable"), ((None, None), "incomparable"), ((20, 21), "agreed")])
def test_g1_19_damage_over_the_tolerance_window_blocks_the_verdict(damage, want):
    tape = opened(Tape(), 0)
    rest(tape, 10, 11, LEVEL)
    for i, t in enumerate((15, 19, 30, 40), 3):
        tape.delta(t, i, M2)
    a, b = (x if x is None else int(x * S) for x in damage)
    r = quality_report(tape.rows, plan(40), [{"name": "d", "start_ns": a, "end_ns": b}])
    assert r["markets"][M1]["snapshot_checks"]["rest"][want] == 1


# ---- 录制侧 ----


async def book_server(ws):
    """每条连接一个盘口订阅。get_snapshot 按序号回复；连接保持安静。"""
    seq = 0
    async for text in ws:
        c = json.loads(text)
        p = c["params"]
        if c["cmd"] == "subscribe":
            await ws.send(json.dumps({"id": c["id"], "type": "subscribed", "msg": {"channel": p["channels"][0], "sid": c["id"]}}))
            if p["channels"] != ["orderbook_delta"]:
                continue
            sid = c["id"]
        for m in p["market_tickers"]:
            seq += 1
            await ws.send(json.dumps(snapshot(seq, m, sid)))


def books_of(recorder):
    """已落盘的 M1 盘口快照，随录制增长。用来按次数等待，而不是按时长。"""
    record, books = recorder._record, []

    def noted(kind, connection, **x):
        record(kind, connection, **x)
        if "orderbook_snapshot" in x.get("raw", "") and M1 in x["raw"]:
            books.append(1)

    recorder._record = noted
    return books


async def run_for(coro, seconds_):
    task = asyncio.ensure_future(coro)
    await asyncio.sleep(seconds_)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


FAST = {"flush_interval_s": 0.02, "base_delay_s": 0.01}


def window(rows):
    times = [r["received_at_ns"] for r in rows]  # REST 响应在线程中计时、稍后才写入，首尾记录未必最早最晚
    return {"start_ns": min(times), "end_ns": max(times) + 1}


def test_b4_recorder_checks_periodically_and_spot_checks_share_the_store(tmp_path):
    book = {"orderbook_fp": {"yes_dollars": [["0.4000", "10.00"]], "no_dollars": []}}

    def respond(path, q, n):
        return (400, {}, {}) if n == 2 else (200, {}, book)

    async def go(store, port):
        async with serve(book_server, "127.0.0.1", 0) as srv:
            r = Recorder(store, [M1, M2], port=srv.sockets[0].getsockname()[1], subscription_id="a", snapshot_interval_s=0.1, **FAST)
            books = books_of(r)
            task = asyncio.ensure_future(r.run())
            await spot_check(store, client(port), [M1, M2], interval_s=0.02, rounds=4)
            async with asyncio.timeout(20):
                while len(books) < 5:  # 首个快照与四次周期核对。按次数等，机器繁忙时只是更久
                    await asyncio.sleep(0.01)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    with http_server(respond) as (port, seen), SegmentStore(tmp_path, environment="synthetic") as s:
        asyncio.run(go(s, port))
    assert [p.split("/")[-2] for _, p, _, _ in seen] == [M1, M2, M1, M2]
    rows = list(SegmentReader(tmp_path).records())
    r = build(tmp_path, {**window(rows), "markets": {m: [list(window(rows).values())] for m in (M1, M2)}})["quality"]
    stream = r["markets"][M1]["snapshot_checks"]["stream"]
    assert stream["agreed"] >= 3 and stream["requested"] - stream["agreed"] in (0, 1) and stream["differed"] == 0
    assert [x["event"] for x in rows if x["kind"] == "rest_event"] == ["spot_check_failed"]
    assert sum(r["markets"][M1]["snapshot_checks"]["rest"].values()) == 2 and r["snapshot_differences"] == []


def test_g1_17_two_tasks_record_disjoint_markets_independently(tmp_path):
    async def go(store):
        async with serve(book_server, "127.0.0.1", 0) as srv:
            jobs = [("btc", [M1]), ("weather", [M2])]
            append, books = store.append, []

            def noted(rec):
                out = append(rec)
                books.extend(m for m in (M1, M2) if "orderbook_snapshot" in rec.get("raw", "") and m in rec["raw"])
                return out

            store.append = noted
            task = asyncio.ensure_future(record_all(store, jobs, port=srv.sockets[0].getsockname()[1], snapshot_interval_s=0.05, **FAST))
            async with asyncio.timeout(60):
                while min(books.count(M1), books.count(M2)) < 12:  # 核对次数够多，首尾未证明的部分才占得少，与机器快慢无关
                    await asyncio.sleep(0.01)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    with SegmentStore(tmp_path, environment="synthetic") as s:
        asyncio.run(go(s))
        assert not s.claims
    rows = list(SegmentReader(tmp_path).records())
    assert {r["subscription_id"] for r in rows if r["kind"] == "ws_open"} == {"btc", "weather"}
    r = quality_report(rows, {**window(rows), "markets": {m: [list(window(rows).values())] for m in (M1, M2)}})
    for m in (M1, M2):
        assert r["markets"][m]["coverage_ppm"] > 600_000 and set(r["markets"][m]["lost_ns"]) <= {"not_connected", "awaiting_snapshot", "connection_closed"}
    assert r["late_connections"] == []


def test_g1_17_duplicate_or_blank_identity_is_refused(tmp_path):
    with SegmentStore(tmp_path, environment="synthetic") as s:
        with pytest.raises(ValueError, match="重复"):
            asyncio.run(record_all(s, [("a", [M1]), ("a", [M2])], port=1))
        for bad in ("", "  ", " a", None, 7):
            with pytest.raises(ValueError):
                Recorder(s, [M1], port=1, subscription_id=bad)
        with pytest.raises(TypeError):
            Recorder(s, [M1], port=1)

        async def bypass():  # 不经入口直接起两个同名录制器
            one, two = (Recorder(s, [m], port=1, subscription_id="a", **FAST) for m in (M1, M2))
            task = asyncio.ensure_future(one.run())
            await asyncio.sleep(0.01)
            with pytest.raises(RequestRefused):
                await two.run(max_connections=1)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await two.run(max_connections=1)  # 前一个结束后，同一任务可沿用标识重启

        asyncio.run(bypass())


def test_g1_17_same_task_switching_markets_still_isolates_late_frames():
    tape = opened(Tape(), 0, sub="btc")
    tape.delta(10, 3, M1)
    opened(tape, 20, "c2", markets=(M2,), sub="btc")
    tape.delta(25, 4, M1)
    tape.delta(40, 2, M2, "c2")
    r = report(tape, 40)
    assert seconds(r) == [("valid", None, 0, 10), ("gap", "recorder_killed", 10, 40)]
    assert seconds(r, M2) == [("valid", None, 0, 10), ("gap", "recorder_killed", 10, 20), ("valid", None, 20, 40)]
    assert [x["reason"] for x in r["late_connections"]] == ["same_subscription"]


# ---- G1-16 坏页贯穿完整命令 ----


@pytest.mark.parametrize("raw,bad", [
    ("{", "JSON"), ('{"markets": {}, "cursor": ""}', "markets"), ('{"markets": [{"status": "open"}], "cursor": ""}', "ticker"),
    ('{"markets": [], "cursor": ""}', None),
])  # fmt: skip
@pytest.mark.parametrize("at,side", [(2, "/markets"), (3, "/historical/markets")])
def test_g1_16_full_rebuild_locates_bad_pages(tmp_path, raw, bad, at, side):
    rows = run_rows(("cut", T0), *LIVE, *PAST, ("cut", T0))
    rows[at]["raw"] = raw
    with SegmentStore(tmp_path / "data", environment="synthetic") as s:
        for r in rows:
            s.append({**{k: v for k, v in r.items() if k != "ingest_seq"}, "received_at_ns": 1})
    (tmp_path / "plan.json").write_text(json.dumps(plan(10)))
    assert main(["--data-dir", str(tmp_path / "data"), "--plan", str(tmp_path / "plan.json"), "--out", str(tmp_path / "out.json")]) == 0
    out = json.loads((tmp_path / "out.json").read_text())
    run = out["catalog_runs"]["r"]
    if bad is None:
        assert run["chain_complete"] and out["rejected_records"] == []
        return
    (rejected,) = out["rejected_records"]
    ref = f"{SegmentReader(tmp_path / 'data').segments[0]}:{at + 1}"
    assert rejected["raw_ref"] == ref and rejected["path"] == side and bad in rejected["reason"]
    assert not run["chain_complete"] and f"incomplete:{side}" in run["problems"]


def test_g1_16_malformed_trade_is_rejected_by_reference(tmp_path):
    with SegmentStore(tmp_path, environment="synthetic") as s:
        s.append({"kind": "rest_page", "source": "kalshi_rest", "path": "/markets/trades", "params": {}, "raw": '{"trades":[{}]}', "received_at_ns": 1})
        s.append({"kind": "ws_frame", "source": "kalshi_ws", "connection_instance_id": "c", "raw": '{"type":"trade","msg":7}', "received_at_ns": 1})
    out = build(tmp_path, plan(10))
    assert [r["raw_ref"].split(":")[1] for r in out["rejected_records"]] == ["1", "2"] and out["counts"]["trades"] == 0




def trade(tid, ticker=M1, **kw):
    return {"type": "trade", "sid": 2, "msg": {"trade_id": tid, "market_ticker": ticker, "yes_price_dollars": "0.4000", "count_fp": "1.00", "taker_outcome_side": "yes", "ts_ms": 1000, **kw}}


def test_g1_21_bad_trade_identity_is_isolated_and_the_good_one_kept(tmp_path):
    msgs = [trade("T1"), trade(["T1"]), trade(""), trade(None), trade(" "), trade({"a": 1}), trade("T1", ticker=None), trade("T1", taker_outcome_side="maybe"), trade("T1")]
    with SegmentStore(tmp_path, environment="synthetic") as s:
        for m in msgs:
            s.append({"kind": "ws_frame", "source": "kalshi_ws", "connection_instance_id": "c", "raw": json.dumps(m), "received_at_ns": 1})
    out = build(tmp_path, plan(10))
    assert out["counts"]["trades"] == 1 and out["counts"]["trade_conflicts"] == 0
    assert [r["raw_ref"].split(":")[1] for r in out["rejected_records"]] == [str(i) for i in range(2, 9)]


def test_g1_14_a_stopped_task_is_reported_while_the_others_keep_running(tmp_path, capsys):
    async def server(ws):
        async for text in ws:
            m = json.loads(text)
            if m["params"].get("market_tickers") == [M1]:
                await ws.send(json.dumps({"id": m["id"], "type": "error", "msg": {"code": 9}}))

    async def go(store, heard, **kw):
        async with serve(server, "127.0.0.1", 0) as srv:
            task = asyncio.ensure_future(record_all(store, [("bad", [M1]), ("good", [M2])], port=srv.sockets[0].getsockname()[1], **kw, **FAST))
            for _ in range(200):
                await asyncio.sleep(0.01)
                if heard():
                    break
            running = not task.done()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            return running

    stops = []
    with SegmentStore(tmp_path / "a", environment="synthetic") as s:
        assert asyncio.run(go(s, lambda: stops, on_stop=lambda name, e: stops.append((name, type(e).__name__))))
    assert stops == [("bad", "CaptureStopped")]  # 其余一路仍在运行；取消不算停采
    lines = []
    with SegmentStore(tmp_path / "b", environment="synthetic") as s:
        assert asyncio.run(go(s, lambda: lines.append(capsys.readouterr().err) or any(lines)))
    alert = json.loads("".join(lines))
    assert alert["alert"] == "capture_stopped" and alert["subscription_id"] == "bad" and "rejected_9" in alert["reason"]


@pytest.mark.parametrize("broken", [False, True])
def test_g1_29_callback_can_neither_stall_recording_nor_hide_the_fault(tmp_path, capsys, broken):
    async def server(ws):
        async for text in ws:
            m = json.loads(text)
            if m["params"].get("market_tickers") == [M1]:
                await ws.send(json.dumps({"id": m["id"], "type": "error", "msg": {"code": 9}}))
            elif m["params"].get("channels") == ["orderbook_delta"]:
                await ws.send(json.dumps({"id": m["id"], "type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": 1}}))
                await ws.send(json.dumps(snapshot(1, M2)))
                for n in range(2, 60):
                    await ws.send(json.dumps(delta(n, M2)))
                    await asyncio.sleep(0.01)
                await ws.close()

    window = []

    def slow(name, error):
        window.append(time.time_ns())
        time.sleep(0.3)
        window.append(time.time_ns())
        if broken:
            raise OSError("告警渠道不可用")

    async def go(store):
        async with serve(server, "127.0.0.1", 0) as srv:
            await record_all(store, [("bad", [M1]), ("good", [M2])], port=srv.sockets[0].getsockname()[1], max_connections=1, on_stop=slow, **FAST)

    with SegmentStore(tmp_path, environment="synthetic") as s, pytest.raises(CaptureStopped, match="rejected_9"):
        asyncio.run(go(s))
    inside = [r for r in SegmentReader(tmp_path).records() if r["kind"] == "ws_frame" and M2 in r["raw"] and window[0] < r["received_at_ns"] < window[1]]
    assert len(inside) > 5  # 回调阻塞期间健康的一路照常落盘
    err = capsys.readouterr().err
    assert ("on_stop_failed" in err and "capture_stopped" in err) if broken else err == ""


# ---- 无法解释的帧 ----


def odd(tape, t, msg):
    return tape.frame(t, {"msg": {"market_ticker": M1}, **msg})


def isolated(tape):
    c = Continuity([M1, M2], 0)
    for r in tape.rows:
        c.feed(r)
    return [(q["reason"], q["raw_ref"]) for q in c.quarantine]


UNREADABLE_TYPES = [["x"], {}, None, 7, True, "", "orderbook_unknown", "market_lifecycle_v2", "trade"]


@pytest.mark.parametrize("kind", UNREADABLE_TYPES)
def test_g1_52_unexplained_frame_on_the_book_subscription_extends_nothing(kind):
    """两市场快照占序号 1、2；第 3 帧读不懂，第 4 帧是另一市场的合法增量。两市场都从上一可信点失效，各自等到快照才恢复。"""
    tape = opened(Tape(), 0)
    bad = odd(tape, 10, {"type": kind, "sid": 1, "seq": 3})
    tape.delta(20, 4, M2)
    tape.snap(30, 5, M2)
    tape.delta(40, 6, M2)
    tape.snap(50, 7, M1)
    tape.delta(60, 8, M2)
    r = report(tape, 60)
    for m, back in ((M1, 50), (M2, 30)):
        assert seconds(r, m) == live(tape, 60, m) == [("gap", "unreadable_frame", 0, 10), ("resync", "awaiting_snapshot", 10, back), ("valid", None, back, 60)]
        assert bad["raw_ref"] in [s["evidence_ref"] for s in r["markets"][m]["intervals"]]
    assert isolated(tape) == [("unreadable_frame", bad["raw_ref"])]


def test_g1_52_unexplained_frame_asks_for_a_snapshot_at_once():
    tape = opened(Tape(), 0)
    odd(tape, 10, {"type": ["x"], "sid": 1, "seq": 3})
    c = Continuity([M1, M2], 0)
    for r in tape.rows:
        c.feed(r)
    assert c.need_snapshot and c.last_seq == 3 and all(m.book is None for m in c.markets.values())


@pytest.mark.parametrize("sid,seq", [(True, 3), (1, True), (True, True), (1, None), (1, "3"), ("1", 3), ([1], 3), (None, 3), (1, [3]), (1, {})])
@pytest.mark.parametrize("kind", ["orderbook_delta", ["x"]])
def test_g1_52_identity_must_be_a_plain_integer(sid, seq, kind):
    """布尔、文本、数组都不是标识。即使它占用的序号恰好接得上，也不得推进可信位置。"""
    tape = opened(Tape(), 0)
    bad = tape.frame(10, {"type": kind, "sid": sid, "seq": seq, "msg": {"market_ticker": M1, "side": "yes", "price_dollars": "0.4000", "delta_fp": "1.00"}})
    tape.delta(20, 4, M2)
    tape.snap(30, 5, M1)
    tape.snap(30, 6, M2)
    tape.delta(40, 7, M2)
    r = report(tape, 40)
    for m in (M1, M2):
        got = seconds(r, m)
        assert got == live(tape, 40, m) and got[-1] == ("valid", None, 30, 40) and not any(s[0] == "valid" and s[2] < 30 and s[3] > 0 for s in got)
    assert bad["raw_ref"] in [ref for _, ref in isolated(tape)]


@pytest.mark.parametrize("msg", [
    {"type": "ok", "id": 7, "sid": 1, "seq": 3, "market_tickers": [M1, M2]}, {"type": "error", "id": 7, "sid": 1, "seq": 3, "msg": {"code": 6, "msg": "already subscribed"}},
    {"type": "trade", "sid": 2, "seq": 3}, {"type": ["x"], "sid": 2, "seq": 3}, {"type": "ticker", "sid": 5, "seq": 1}, {**LIFE, "seq": 3, "msg": {"market_ticker": "X", "event_type": "created"}},
])  # fmt: skip
def test_g1_52_legal_control_and_other_channels_do_not_disturb_the_book(msg):
    tape = opened(Tape(), 0)
    tape.frame(10, msg)
    tape.delta(20, 4 if msg["sid"] == 1 else 3, M2)
    r = report(tape, 20)
    assert seconds(r) == seconds(r, M2) == live(tape, 20) == [("valid", None, 0, 20)]


def test_g1_52_independent_healthy_subscription_still_covers():
    tape = Tape()
    for conn, sub in (("c1", "A"), ("c2", "B")):
        opened(tape, 0, conn, sub=sub)
    odd(tape, 10, {"type": ["x"], "sid": 1, "seq": 3})
    for t in (10, 20):
        tape.delta(t, 3 + t // 20, M1, "c2")
    tape.delta(20, 4, M2)
    assert seconds(report(tape, 20)) == [("valid", None, 0, 20)]


@pytest.mark.parametrize("sid", [True, "1", None, [1]])
def test_g1_52_acknowledgement_without_a_readable_subscription_is_none(sid):
    tape = Tape()
    tape.add(0, "ws_open", subscription={"market_tickers": [M1]})
    tape.frame(0, {"type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": sid}})
    tape.snap(1, 1, M1)
    tape.delta(9, 2, M1)
    assert all(s[0] != "valid" for s in seconds(quality_report(tape.rows, plan(9, [M1]))))


TAIL = "0" * 30 + "1"


@pytest.mark.parametrize("price,count", [("0.4" + TAIL, "1.00"), ("0.4000", "1.00" + TAIL), ("0.4000", "-1.00" + TAIL), ("0.4" + "9" * 40, "1.00"), ("0.4000", "1.001"), ("0.40001", "1.00")])
def test_g1_53_excess_precision_is_never_rounded_away(price, count):
    """超长小数的非零尾数不得在核对之前被舍掉。增量、快照、REST 两侧都不接受。"""
    tape = emptied()
    raw_delta(tape, 30, 4, "yes", price, count)
    tape.delta(40, 5, M2)
    r = report(tape, 40)
    assert r["explained_resumptions"] == [] and not any(s[0] == "valid" and s[3] > 20 for s in seconds(r)) and live(tape, 40) == seconds(r)
    for side in ("yes", "no"):
        tape = opened(Tape(), 0)
        bad_snap(tape, 20, 3, side, [[price, count]])
        tape.delta(30, 4, M2)
        assert not any(s[0] == "valid" and s[3] > 20 for s in seconds(report(tape, 30)))
        tape = opened(Tape(), 0)
        tape.delta(21, 3, M1)
        rest(tape, 30, 31, raw=json.dumps({"orderbook_fp": {"yes_dollars": [], "no_dollars": [], f"{side}_dollars": [[price, count]]}}))
        tape.delta(40, 4, M1)
        assert spot(tape, 40)[0] == {"agreed": 0, "differed": 0, "incomparable": 1}


def test_g1_53_ordinary_and_zero_padded_values_are_unchanged():
    assert [fixed(x, 4) for x in ("0.4", "0.4000", "0.4" + "0" * 60, "1", "-0.0001", "0")] == [4000, 4000, 4000, 10_000, -1, 0]
    assert fixed("12345678901234567890123456789012345.67", 2) == 1234567890123456789012345678901234567
    for bad in (" 0.4", "0.4 ", "4e-1", "0_1", ".4", "4.", "+1", "NaN", "", "٤"):
        with pytest.raises(ValueError):
            fixed(bad, 4)


# ---- 录制端收到坏确认 ----


BAD_REPLIES = [
    lambda i: {"type": "error", "msg": {"code": [9]}}, lambda i: {"id": i, "type": "error", "msg": {"code": {}}}, lambda i: {"id": i, "type": "error", "msg": "text"},
    lambda i: {"id": i, "type": "error", "msg": [1]}, lambda i: {"id": [i], "type": "error", "msg": {"code": 1}}, lambda i: {"id": {}, "type": "error"},
    lambda i: {"id": True, "type": "error", "msg": {"code": True}}, lambda i: {"id": [i], "type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": i}},
    lambda i: {"id": i, "type": "subscribed", "msg": {"channel": ["orderbook_delta"], "sid": i}}, lambda i: {"id": i, "type": "subscribed", "msg": "x"},
    lambda i: {"id": i, "type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": True}},
]  # fmt: skip


@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize("reply", BAD_REPLIES)
def test_g1_54_malformed_reply_is_recorded_and_retried(tmp_path, reply, persistent):
    """坏帧留证；只坏一次则重连后恢复，一直坏则在上限处明确停采并告警。健康的一路全程不断。"""
    seen, sent, stops, shown = [], [], [], []

    async def server(ws):
        first = json.loads(await ws.recv())
        if first["params"]["market_tickers"] == [M1]:
            seen.append(1)
            if persistent or len(seen) == 1:
                sent.append(json.dumps(reply(first["id"])))
                await ws.send(sent[-1])
                return await ws.wait_closed()

        class Rest:
            """首条命令已读出，补在前面交给通常的服务。"""

            send = ws.send

            async def __aiter__(self):
                yield json.dumps(first)
                async for text in ws:
                    yield text

        await book_server(Rest())

    async def go(store):
        append = store.append

        def noted(record):
            out = append(record)
            if record["kind"] == "ws_frame" and '"orderbook_snapshot"' in record["raw"]:
                shown.extend(m for m in (M1, M2) if m in record["raw"])
            return out

        store.append = noted
        async with serve(server, "127.0.0.1", 0) as srv:
            jobs = [("bad", [M1]), ("good", [M2])]
            task = asyncio.ensure_future(record_all(store, jobs, port=srv.sockets[0].getsockname()[1], ack_timeout_s=0.3, max_protocol_failures=3, on_stop=lambda n, e: stops.append((n, type(e).__name__)), snapshot_interval_s=0.05, **FAST))
            for _ in range(1000):
                await asyncio.sleep(0.01)
                if shown.count(M2) > 1 and (stops if persistent else shown.count(M1) > 1):  # 首份快照后的区间，要到下一份核对相符才算有效
                    break
            await asyncio.sleep(0.15)
            running = not task.done()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            return running

    with SegmentStore(tmp_path / "d", environment="synthetic") as s:
        assert asyncio.run(go(s))
    rows = list(SegmentReader(tmp_path / "d").records())
    good = [r["connection_instance_id"] for r in rows if r["kind"] == "ws_open" and r["subscription_id"] == "good"]
    assert len(good) == 1 and [r["reason"] for r in rows if r["kind"] == "ws_close" and r["connection_instance_id"] == good[0]] == ["cancelled"]
    assert set(sent) <= {r["raw"] for r in rows if r["kind"] == "ws_frame"}
    state = quality_report(rows, {**window(rows), "markets": {m: [list(window(rows).values())] for m in (M1, M2)}})["markets"]
    assert (state[M1]["time_ns"]["valid"] > 0) is not persistent and state[M2]["time_ns"]["valid"] > 0
    assert stops == ([("bad", "CaptureStopped")] if persistent else []) and len(seen) == (3 if persistent else 2)


BAD_ACKS = [{"sid": [2]}, {"sid": True}, {"sid": "2"}, {"sid": None}, {}, {"id": [1]}, {"id": True}, {"id": "2"}, {"id": 999}, {"id": None}, {"channel": ["trade"]}, {"sid": 1}]


@pytest.mark.parametrize("later", [False, True], ids=["不补正确确认", "期限内补上"])
@pytest.mark.parametrize("bad", BAD_ACKS)
def test_g1_54_auxiliary_channel_needs_a_wellformed_acknowledgement(tmp_path, monkeypatch, bad, later):
    """成交与生命周期频道收到坏确认：留证，不算确认；到期各记一次降级，期限内补上正确确认则不误报。盘口始终是同一条连接。"""
    sent = []

    async def server(ws):
        async for text in ws:
            c = json.loads(text)
            if c["cmd"] != "subscribe":
                continue
            channel = c["params"]["channels"][0]
            good = {"id": c["id"], "type": "subscribed", "msg": {"channel": channel, "sid": c["id"]}}  # 盘口的标识为 1
            if channel == "orderbook_delta":
                await ws.send(json.dumps(good))
                await ws.send(json.dumps(snapshot(1, M1, c["id"])))
                continue
            sent.append(json.dumps({**good, "id": bad.get("id", c["id"]), "msg": {"channel": channel, "sid": c["id"], **{k: v for k, v in bad.items() if k != "id"}} if bad else {"channel": channel}}))
            await ws.send(sent[-1])
            if later:
                await ws.send(json.dumps({k: v for k, v in good.items() if k != "id"}))  # 命令 ID 可以省略

    async def go(store):
        async with serve(server, "127.0.0.1", 0) as srv:
            loop = asyncio.get_running_loop()
            real, ahead = loop.time, [0]
            monkeypatch.setattr(loop, "time", lambda: real() + ahead[0])
            r = Recorder(store, [M1], port=srv.sockets[0].getsockname()[1], subscription_id="a", ack_timeout_s=10, **FAST)
            record, seen = r._record, []
            r._record = lambda kind, connection, **x: (record(kind, connection, **x), seen.append(x.get("event", kind)))
            task = asyncio.ensure_future(r.run())
            async with asyncio.timeout(60):  # 全部回应都已读到，才把时钟拨过期限：结论与机器快慢无关
                while seen.count("ws_frame") < (6 if later else 4):
                    await asyncio.sleep(0.01)
                ahead[0] = 11
                while not later and seen.count("channel_degraded") < 2:
                    await asyncio.sleep(0.01)
                await asyncio.sleep(0.1)  # 再转几轮，不应另有动作
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    with SegmentStore(tmp_path / "d", environment="synthetic") as s:
        asyncio.run(go(s))
    rows = list(SegmentReader(tmp_path / "d").records())
    assert len([r for r in rows if r["kind"] == "ws_open"]) == 1 and len(sent) == 2 and set(sent) <= {r.get("raw") for r in rows}
    down = [(r["channel"], r["reason"]) for r in rows if r.get("event") == "channel_degraded"]
    assert down == ([] if later else [("trade", "ack_timeout"), ("market_lifecycle_v2", "ack_timeout")])


@pytest.mark.parametrize("ident", ["空值", "省略", "相符"])
@pytest.mark.parametrize("later", [False, True], ids=["不补正确确认", "期限内补上"])
def test_g1_54_book_acknowledgement_with_null_id_is_not_an_answer(tmp_path, ident, later):
    """盘口确认明确带空的命令 ID：留证，不算确认，到期重连；期限内补上则照常。字段完全省略仍可接受。在线与重算结论一致。"""
    shakes, seq = [], [0, 0]

    async def server(ws):
        shakes.append(1)
        async for text in ws:
            c = json.loads(text)
            if c["cmd"] != "subscribe":
                seq[0] += 1
                await ws.send(json.dumps(snapshot(seq[0], M1, seq[1])))
                continue
            channel = c["params"]["channels"][0]
            good = {"id": c["id"], "type": "subscribed", "msg": {"channel": channel, "sid": c["id"]}}
            if channel != "orderbook_delta":
                await ws.send(json.dumps(good))
                continue
            seq[:] = 1, c["id"]
            await ws.send(json.dumps({"空值": {**good, "id": None}, "省略": {k: v for k, v in good.items() if k != "id"}, "相符": good}[ident]))
            if later:
                await ws.send(json.dumps(good))
            if later or ident != "空值":
                await ws.send(json.dumps(snapshot(1, M1, c["id"])))

    async def go(store):
        async with serve(server, "127.0.0.1", 0) as srv:
            r = Recorder(store, [M1], port=srv.sockets[0].getsockname()[1], subscription_id="a", ack_timeout_s=0.1, max_protocol_failures=99, snapshot_interval_s=0.05, **FAST)
            books = books_of(r)
            task = asyncio.ensure_future(r.run())
            refused = ident == "空值" and not later
            for _ in range(1000):
                await asyncio.sleep(0.01)
                if len(shakes) > 1 or not refused and r.state.sid is not None and r.state.markets[M1].book:
                    break
            await asyncio.sleep(0 if refused else 0.2)  # 超过确认期限，仍须是同一条连接
            async with asyncio.timeout(20):
                while not refused and len(books) < 3:  # 有后续核对才证明得了一段有效时间
                    await asyncio.sleep(0.01)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            return refused

    with SegmentStore(tmp_path / "d", environment="synthetic") as s:
        refused = asyncio.run(go(s))
    rows = list(SegmentReader(tmp_path / "d").records())
    assert ("subscribe_ack_timeout" in {r["reason"] for r in rows if r["kind"] == "ws_close"}) == refused and (len(shakes) > 1) == refused
    q = quality_report(rows, {**window(rows), "markets": {M1: [list(window(rows).values())]}})
    assert (q["markets"][M1]["time_ns"]["valid"] == 0) == refused
    replay = Continuity([M1], 0)
    for r in rows:
        replay.feed(r)
    assert ("ack_mismatch" in {q["reason"] for q in replay.quarantine}) == (ident == "空值")
