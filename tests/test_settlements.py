"""结算标签：结果、支付与最终值各按收到时刻可知，更正另立修订，历史回补只作 V3。数据全部合成。"""

import json
import random

import pytest

from kqr.catalog.settlements import SettlementTable
from kqr.core.canonical import sha256, utc_ns

T0, S = utc_ns("2030-01-01T00:00:00Z"), 10**9


def iso(t):
    return f"2030-01-01T00:{t // 60:02}:{t % 60:02}Z"


class Tape:
    def __init__(self):
        self.rows = []

    def _add(self, t, raw, **kw):
        n = len(self.rows)
        self.rows.append({"environment": "synthetic", "received_at_ns": T0 + t * S, "ingest_seq": n, "raw_ref": f"r{n}", "raw": raw, "raw_sha256": sha256(raw), **kw})
        return f"r{n}"

    def page(self, t, *, ticker="SYN-E-1", updated=None, path="/markets", **kw):
        row = {"ticker": ticker, "event_ticker": "SYN-E", "status": "finalized", "updated_time": iso(t if updated is None else updated), "strike_type": "greater", "floor_strike": 50,
               "result": "yes", "settlement_value_dollars": "1.0000", "expiration_value": "51.00", "settlement_ts": iso(30), **kw}  # fmt: skip
        return self._add(t, json.dumps({"markets": [{k: v for k, v in row.items() if v is not None}], "cursor": ""}), kind="rest_page", path=path, params={})

    def frame(self, t, event, seq, *, sent=None, ticker="SYN-E-1", **kw):
        msg = {"type": "market_lifecycle_v2", "sid": 1, "seq": seq, "sending_ts_ms": (T0 // S + (t if sent is None else sent)) * 1000, "msg": {"market_ticker": ticker, "event_type": event, **kw}}
        return self._add(t, json.dumps(msg), kind="ws_frame", connection_instance_id="c1")

    def determined(self, t, seq=1, result="yes", value="1.0000", **kw):
        return self.frame(t, "determined", seq, result=result, settlement_value=value, determination_ts=T0 // S + 20, **kw)


OPEN = {"status": "active", "result": "", "settlement_value_dollars": None, "expiration_value": "", "settlement_ts": None}


def known(tape, t, ticker="SYN-E-1"):
    s = SettlementTable(tape.rows).known_at("synthetic", ticker, T0 + t * S)
    return s and (s.revision, s.reason or s.result, s.yes_value_e4, s.final_value)


def test_result_final_value_and_payment_are_each_known_only_once_received():
    tape = Tape()
    tape.page(10, **OPEN)
    first = tape.determined(21)
    tape.frame(31, "settled", 2, settled_ts=T0 // S + 30)
    last = tape.page(40)
    table = SettlementTable(tape.rows)
    at = lambda t: table.known_at("synthetic", "SYN-E-1", T0 + t * S)  # noqa: E731
    assert at(10) is at(20) is None
    a, b, c = at(21), at(31), at(40)
    assert (a.revision, a.result, a.yes_value_e4, a.final_value, a.determined_at_ns, a.settled_at_ns, a.evidence_id, a.available_at_ns, a.tier) == (
        0, "yes", 10_000, None, T0 + 20 * S, None, first, T0 + 21 * S, "V1")  # fmt: skip
    assert (b.revision, b.settled_at_ns, b.final_value) == (0, T0 + 30 * S, None)
    assert (c.revision, c.final_value, c.determined_at_ns, c.evidence_id, c.event_ticker) == (0, "51.00", T0 + 20 * S, last, "SYN-E")
    assert table.history("synthetic", "SYN-E-1") == (a, b, c) and table.audit == ()


def test_repeated_pages_add_nothing():
    tape = Tape()
    tape.page(40)
    tape.page(50)
    assert len(SettlementTable(tape.rows).history("synthetic", "SYN-E-1")) == 1


def test_a_correction_is_a_new_revision_and_the_earlier_answer_stands():
    tape = Tape()
    tape.page(40)
    tape.page(60, result="no", settlement_value_dollars="0.0000", expiration_value="50.00")
    tape.page(80, result="scalar", settlement_value_dollars="0.4200", expiration_value=None)
    assert [known(tape, t) for t in (40, 59, 60, 80)] == [(0, "yes", 10_000, "51.00"), (0, "yes", 10_000, "51.00"), (1, "no", 0, "50.00"), (2, "scalar", 4200, None)]


def test_a_changed_final_value_alone_is_also_a_correction():
    tape = Tape()
    tape.page(40)
    tape.page(60, expiration_value="52.00")
    assert known(tape, 60) == (1, "yes", 10_000, "52.00")


def test_a_withdrawn_result_is_not_reported_as_still_valid():
    tape = Tape()
    tape.page(40)
    tape.page(60, **OPEN | {"status": "disputed"})
    tape.page(80)
    assert [known(tape, t) for t in (40, 60, 80)] == [(0, "yes", 10_000, "51.00"), (1, "withdrawn", None, None), (2, "yes", 10_000, "51.00")]


def test_a_page_generated_before_the_result_does_not_withdraw_it():
    tape = Tape()
    tape.determined(21)
    tape.page(22, updated=15, **OPEN)
    tape.page(23, updated=None, **OPEN | {"updated_time": None})
    assert known(tape, 30) == (0, "yes", 10_000, None)


def test_same_frame_with_different_content_makes_the_result_unusable_until_a_new_page():
    tape = Tape()
    tape.determined(21, seq=7)
    tape.determined(22, seq=7, sent=21)  # 原样重发
    tape.determined(23, seq=7, result="no", value="0.0000")
    tape.frame(24, "settled", 8, settled_ts=T0 // S + 30)
    tape.page(40)
    assert [known(tape, t)[:2] for t in (22, 23, 24, 40)] == [(0, "yes"), (1, "conflict"), (1, "conflict"), (2, "yes")]


@pytest.mark.parametrize("updated", [20, 23, None], ids=["早于双方", "恰为后一帧", "没有更新时刻"])
@pytest.mark.parametrize("first", [True, False], ids=["先有结果", "争议前无结果"])
def test_only_a_page_proven_newer_than_the_dispute_lifts_it(updated, first):
    tape = Tape()
    tape.frame(21, "determined", 7, **({"result": "yes", "settlement_value": "1.0000"} if first else {"result": "?"}))
    tape.determined(23, seq=7, result="no", value="0.0000")
    before = [known(tape, t) for t in (20, 21, 22, 23)]
    tape.page(30, **{"updated": updated} if updated else {"updated_time": None})
    tape.page(50, updated=45)
    assert [known(tape, t) for t in (20, 21, 22, 23)] == before
    assert (known(tape, 49) or (0, None))[1] == ("conflict" if first else None) and known(tape, 50)[1] == "yes"


def test_a_dispute_already_covered_by_a_newer_page_changes_nothing():
    tape = Tape()
    tape.determined(21, seq=7)
    tape.page(40)
    tape.determined(50, seq=7, sent=23, result="no", value="0.0000")
    assert known(tape, 60) == (0, "yes", 10_000, "51.00")


def reasons(tape):
    return [x["reason"] for x in SettlementTable(tape.rows).audit]


@pytest.mark.parametrize("late", ["帧", "页", "同刻的页"])
def test_a_late_result_older_than_a_page_without_one_never_takes_effect(late):
    tape = Tape()
    tape.page(25, updated=20, **OPEN)
    tape.determined(30, sent=10) if late == "帧" else tape.page(30, updated=10 if late == "页" else 20)
    assert known(tape, 40) is None and reasons(tape) == ["superseded"]
    tape.page(50, updated=45)
    assert [known(tape, t) for t in (30, 49, 50)] == [None, None, (0, "yes", 10_000, "51.00")]


def test_repeated_withdrawals_raise_the_mark_an_older_result_must_pass():
    tape = Tape()
    tape.page(20)
    tape.page(30, **OPEN)
    tape.page(50, **OPEN)
    before = [known(tape, t) for t in range(0, 51, 10)]
    tape.page(55, updated=40)
    tape.determined(56, sent=45)
    tape.page(60)
    tape.page(65)
    assert [known(tape, t) for t in range(0, 51, 10)] == before
    assert [known(tape, t) for t in (29, 30, 56, 60, 65)] == [(0, "yes", 10_000, "51.00"), *[(1, "withdrawn", None, None)] * 2, *[(2, "yes", 10_000, "51.00")] * 2]
    assert len(SettlementTable(tape.rows).history("synthetic", "SYN-E-1")) == 3 and reasons(tape) == ["superseded"] * 2


def times(tape, t):
    s = SettlementTable(tape.rows).known_at("synthetic", "SYN-E-1", T0 + t * S)
    return s.revision, (s.settled_at_ns - T0) / S, s.evidence_id


def test_an_older_settlement_time_never_replaces_a_newer_one():
    tape = Tape()
    new = tape.page(40, updated=38, settlement_ts=iso(35))
    tape.page(50, updated=33, settlement_ts=iso(30))
    tape.frame(51, "settled", 2, sent=32, settled_ts=T0 // S + 31)
    assert times(tape, 40) == times(tape, 60) == (0, 35, new) and reasons(tape) == ["superseded"] * 2


def test_a_newer_settlement_time_is_one_correction():
    tape = Tape()
    old = tape.page(40, settlement_ts=iso(30))
    new = tape.page(50, settlement_ts=iso(35))
    tape.page(60, settlement_ts=iso(35))
    assert [times(tape, t) for t in (49, 50, 60)] == [(0, 30, old), (1, 35, new), (1, 35, new)]


@pytest.mark.parametrize("page_first", [True, False])
def test_seconds_and_fractions_of_the_same_moment_are_not_a_correction(page_first):
    tape = Tape()
    tape.determined(21)
    page, frame = (lambda t: tape.page(t, settlement_ts="2030-01-01T00:00:30.25Z")), (lambda t: tape.frame(t, "settled", 2, settled_ts=T0 // S + 30))
    (page if page_first else frame)(40)
    (frame if page_first else page)(41)
    assert times(tape, 60)[:2] == (0, 30.25) and reasons(tape) == []


def at_second(x):
    return f"2030-01-01T00:00:{x}Z"


def test_two_exact_times_within_one_second_are_a_correction_only_in_source_order():
    tape = Tape()
    old = tape.page(40, settlement_ts=at_second("30.250"))
    new = tape.page(50, settlement_ts=at_second("30.750"))
    tape.page(55, settlement_ts=at_second("30.750"))
    tape.page(60, updated=45, settlement_ts=at_second("30.250"))
    last = tape.page(70, settlement_ts=at_second("30"))  # 页给出的整秒也是精确值
    assert [times(tape, t) for t in (40, 49, 50, 55, 60, 70)] == [(0, 30.25, old)] * 2 + [(1, 30.75, new)] * 3 + [(2, 30, last)]
    assert reasons(tape) == ["superseded"]


def test_a_frame_in_whole_seconds_does_not_shield_a_page_value_from_a_correction():
    tape = Tape()
    tape.page(40, settlement_ts=at_second("30.250"))
    tape.frame(60, "settled", 2, settled_ts=T0 // S + 30)
    new = tape.page(61, updated=50, settlement_ts=at_second("30.750"))
    assert times(tape, 61) == (1, 30.75, new)


def test_a_frame_replaced_by_a_page_value_leaves_no_later_mark_behind():
    tape = Tape()
    tape.determined(21)
    tape.frame(60, "settled", 2, settled_ts=T0 // S + 30)
    tape.page(61, updated=50, settlement_ts=at_second("30.250"))
    new = tape.page(62, updated=55, settlement_ts=at_second("30.750"))
    assert times(tape, 61)[:2] == (0, 30.25) and times(tape, 62) == (1, 30.75, new)


@pytest.mark.parametrize("how", ["更正", "撤回后恢复"])
def test_a_settled_frame_from_before_a_correction_is_not_credited_to_the_new_result(how):
    tape = Tape()
    tape.determined(10)
    if how == "更正":
        tape.determined(40, seq=2, result="no", value="0.0000")
    else:
        tape.page(20, **OPEN)
        tape.determined(40, seq=2)
    before = [known(tape, t) for t in range(9, 42)]
    late = tape.frame(41, "settled", 3, sent=30, settled_ts=T0 // S + 29)
    table = SettlementTable(tape.rows)
    now = table.known_at("synthetic", "SYN-E-1", T0 + 44 * S)
    assert now.settled_at_ns is None and [(x["reason"], x["evidence_ref"]) for x in table.audit] == [("superseded", late)]
    assert [known(tape, t) for t in range(9, 42)] == before
    good = tape.frame(46, "settled", 4, sent=45, settled_ts=T0 // S + 44)
    assert times(tape, 46) == (now.revision, 44, good)


def test_a_missing_field_may_be_filled_by_a_slightly_older_page_but_not_across_a_correction():
    tape = Tape()
    tape.determined(21)
    tape.page(22, updated=20)
    assert known(tape, 22) == (0, "yes", 10_000, "51.00")
    tape.determined(40, seq=3, result="no", value="0.0000")
    tape.page(41, updated=19, result="no", settlement_value_dollars="0.0000", expiration_value="49.00")
    assert known(tape, 41) == (1, "no", 0, None) and reasons(tape) == ["superseded"]


def test_a_settled_frame_does_not_vouch_for_the_result():
    tape = Tape()
    tape.determined(21)
    tape.frame(31, "settled", 2, settled_ts=T0 // S + 30)
    tape.page(40, updated=30, result="no", settlement_value_dollars="0.0000", expiration_value="50.00")
    assert known(tape, 40) == (1, "no", 0, "50.00")


@pytest.mark.parametrize("bad", [
    {"result": "maybe"}, {"settlement_value_dollars": None}, {"settlement_value_dollars": "0.0000"}, {"result": "no"}, {"result": "scalar", "settlement_value_dollars": "1.0001"},
    {"settlement_value_dollars": 1}, {"result": 1}, {"settlement_ts": "soon"}, {"expiration_value": 51},
], ids=str)  # fmt: skip
def test_inconsistent_or_unknown_settlement_is_set_aside(bad):
    tape = Tape()
    ref = tape.page(40, **bad)
    table = SettlementTable(tape.rows)
    assert table.known_at("synthetic", "SYN-E-1", T0 + 99 * S) is None and [(x["evidence_ref"], x["ticker"]) for x in table.audit] == [(ref, "SYN-E-1")]


def test_a_final_value_that_disagrees_with_the_result_is_flagged_but_the_exchange_result_stands():
    tape = Tape()
    tape.page(40, expiration_value="49.00")
    table = SettlementTable(tape.rows)
    assert known(tape, 40) == (0, "yes", 10_000, "49.00") and [x["reason"] for x in table.audit] == ["value_contradicts_result"]


def test_backfill_is_never_known_at_any_time_but_listed_for_exploration():
    tape = Tape()
    ref = tape.page(40, path="/historical/markets")
    table = SettlementTable(tape.rows)
    assert table.known_at("synthetic", "SYN-E-1", T0 + 999 * S) is None and table.history("synthetic", "SYN-E-1") == ()
    (x,) = table.unproven("synthetic", "SYN-E-1")
    assert (x.result, x.final_value, x.tier, x.available_at_ns, x.settled_at_ns, x.evidence_id) == ("yes", "51.00", "V3", None, T0 + 30 * S, ref)


def test_bad_pages_are_set_aside_whole():
    tape = Tape()
    tape._add(5, "oops", kind="rest_page", path="/markets", params={})
    assert [x["reason"] for x in SettlementTable(tape.rows).audit] == ["正文不是合法 JSON"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, 1.0, "1", None], ids=repr)
def test_only_integer_nanoseconds_are_accepted(bad):
    tape = Tape()
    tape.page(40)
    with pytest.raises(ValueError, match="整数纳秒"):
        SettlementTable(tape.rows).known_at("synthetic", "NEVER", bad)
    with pytest.raises(ValueError, match="整数纳秒"):
        SettlementTable([{**tape.rows[0], "received_at_ns": bad}])


def test_future_records_never_change_what_was_known_and_input_order_is_irrelevant():
    rng = random.Random(5)
    for _ in range(30):
        tape = Tape()
        for seq in range(12):
            t = rng.randrange(20, 90)
            result, value = rng.choice((("yes", "1.0000"), ("no", "0.0000"), ("scalar", "0.5000")))
            rng.choice((lambda: tape.determined(t, rng.randrange(6), result, value), lambda: tape.page(t, updated=max(0, t - rng.randrange(9)), result=result, settlement_value_dollars=value),
                        lambda: tape.page(t, **OPEN), lambda: tape.page(t, path="/historical/markets"), lambda: tape.frame(t, "settled", seq + 9, settled_ts=T0 // S + 30)))()  # fmt: skip
        whole = SettlementTable(rng.sample(tape.rows, len(tape.rows)))
        for t in range(15, 95, 7):
            now = T0 + t * S
            past = SettlementTable([r for r in tape.rows if r["received_at_ns"] <= now])
            assert past.known_at("synthetic", "SYN-E-1", now) == whole.known_at("synthetic", "SYN-E-1", now)


def test_unreadable_settlement_after_a_known_one_stops_it():
    tape = Tape()
    tape.page(40)
    tape.page(60, result="maybe")
    tape.page(80)
    assert [known(tape, t)[:2] for t in (59, 60, 80)] == [(0, "yes"), (1, "invalid"), (2, "yes")]


def test_payment_or_conflict_frames_without_a_known_result_only_leave_a_trace():
    tape = Tape()
    tape.frame(10, "settled", 1, settled_ts=T0 // S + 5)
    tape.frame(11, "deactivated", 2)
    tape.determined(12, seq=2)
    table = SettlementTable(tape.rows)
    assert known(tape, 99) is None and [x["reason"] for x in table.audit] == ["no_result_yet", "conflicting_frame"]


NO = {"result": "no", "value": "0.0000"}


def redeliver(tape, i, t, conn=None, seq=None):
    """把第 i 行原样再送一次；给出 conn 时，由另一条连接以自己的序号送来。"""
    raw, name = tape.rows[i]["raw"], conn or tape.rows[i]["connection_instance_id"]
    if seq is not None:
        raw = json.dumps(json.loads(raw) | {"seq": seq})
    return tape._add(t, raw, kind="ws_frame", connection_instance_id=name)


def untimed(tape):
    """去掉最后一帧的发出时刻。"""
    row = tape.rows[-1]
    raw = json.dumps({k: v for k, v in json.loads(row["raw"]).items() if k != "sending_ts_ms"})
    row.update(raw=raw, raw_sha256=sha256(raw))


def same_before_and_after(tape, add):
    before = SettlementTable(tape.rows).history("synthetic", "SYN-E-1")
    add()
    assert SettlementTable(tape.rows).history("synthetic", "SYN-E-1") == before
    return before[-1]


@pytest.mark.parametrize("timed", [True, False], ids=["有发出时刻", "无发出时刻"])
@pytest.mark.parametrize("conn", [None, "c2"], ids=["同一连接", "另一连接"])
def test_redelivering_a_corrected_frame_changes_nothing(timed, conn):
    tape = Tape()
    for seq, kw in ((1, {}), (2, NO)):
        tape.determined(20 + seq, seq, sent=21, **kw)
        timed or untimed(tape)
    if timed or conn is None:
        last = same_before_and_after(tape, lambda: [redeliver(tape, i, 30 + i, conn, conn and 7 + i) for i in (0, 1, 0)])
        assert (last.revision, last.result) == (1, "no")
    else:  # 另一连接送来的旧内容，没有发出时刻就分不清新旧，只能停用
        redeliver(tape, 0, 30, conn, 7)
        assert known(tape, 29)[:2] == (1, "no") and known(tape, 30)[:2] == (2, "conflict")


def test_redelivered_settled_frame_after_a_correction_changes_nothing():
    tape = Tape()
    tape.determined(21, 1)
    tape.frame(21, "settled", 2, settled_ts=T0 // S + 20)
    tape.determined(21, 3, **NO)
    assert same_before_and_after(tape, lambda: [redeliver(tape, 1, 30), redeliver(tape, 1, 31, "c2", 9)]).settled_at_ns is None


@pytest.mark.parametrize("timed", [True, False], ids=["有发出时刻", "无发出时刻"])
def test_redelivering_either_side_of_a_conflict_keeps_it_stopped_and_cannot_undo_a_newer_page(timed):
    tape = Tape()
    for kw in ({}, NO):
        tape.determined(21, 1, **kw)
        timed or untimed(tape)
    again = lambda t: lambda: [redeliver(tape, i, t) for i in (0, 1, 0)]  # noqa: E731
    assert same_before_and_after(tape, again(25)).reason == "conflict"
    tape.page(40)
    assert same_before_and_after(tape, again(50)).result == "yes"


def test_redelivery_without_a_sent_time_cannot_restore_a_withdrawn_result():
    tape = Tape()
    tape.determined(21)
    untimed(tape)
    tape.page(30, **OPEN)
    assert same_before_and_after(tape, lambda: [redeliver(tape, 0, 35), redeliver(tape, 0, 36, "c2", 9)]).reason == "withdrawn"


def test_two_recorders_hearing_the_same_same_instant_correction_agree():
    tape = Tape()
    tape.determined(21, 1)
    redeliver(tape, 0, 21, "c2", 5)
    tape.determined(22, 2, sent=21, **NO)
    redeliver(tape, 2, 23, "c2", 6)
    assert [s.result for s in SettlementTable(tape.rows).history("synthetic", "SYN-E-1")] == ["yes", "no"]
    other = Tape()  # 更正先由后听到原结果的那条连接送来
    other.determined(21, 1)
    redeliver(other, 0, 21, "c2", 5)
    other.determined(22, 6, sent=21, **NO)
    other.rows[-1]["connection_instance_id"] = "c2"
    assert known(other, 22)[:2] == (1, "no")


@pytest.mark.parametrize("second", ["另一连接的帧", "目录页", "同刻两页"])
def test_same_instant_contradictions_without_an_order_stop_until_a_newer_page(second):
    tape = Tape()
    no = {"result": "no", "settlement_value_dollars": "0.0000", "expiration_value": "50.00"}
    if second == "同刻两页":
        tape.page(21)
    else:
        tape.determined(21, 1)
    if second == "另一连接的帧":
        tape.determined(22, 9, sent=21, **NO)
        tape.rows[-1]["connection_instance_id"] = "c2"
    else:
        tape.page(22, updated=21, **no)
    assert known(tape, 22)[:2] == (1, "conflict")
    tape.page(23, updated=21)
    assert known(tape, 23)[:2] == (1, "conflict")
    tape.page(40, **no)
    assert known(tape, 40)[:2] == (2, "no")


def created(tape, t, seq, **kw):
    """同一频道里的事件创建帧。"""
    raw = json.dumps({"type": "event_lifecycle", "sid": 1, "seq": seq, "sending_ts_ms": (T0 // S + t) * 1000, "msg": {"event_ticker": "SYN-F", "series_ticker": "SYN"}} | kw)
    return tape._add(t, raw, kind="ws_frame", connection_instance_id="c1")


def dispute(tape, t):
    d = SettlementTable(tape.rows).disputed_at("synthetic", "SYN-E-1", T0 + t * S)
    return d and (d.evidence_ids, (d.available_at_ns - T0) // S)


@pytest.mark.parametrize("event_first", [True, False], ids=["事件帧在先", "结果帧在先"])
def test_an_event_frame_with_the_same_key_discredits_the_result(event_first):
    tape = Tape()
    steps = [lambda t: created(tape, t, 7), lambda t: tape.determined(t, seq=7)]
    refs = tuple(step(t) for step, t in zip(steps if event_first else steps[::-1], (21, 30), strict=True))
    tape.frame(35, "settled", 8, settled_ts=T0 // S + 33)
    tape.page(40, updated=25)
    tape.page(50, updated=45)
    assert [(known(tape, t) or (0, None))[1] for t in (29, 30, 49, 50)] == [None if event_first else "yes", None if event_first else "conflict", None if event_first else "conflict", "yes"]
    assert [dispute(tape, t) for t in (29, 30, 49, 50)] == [None, (refs, 30), (refs, 30), None]


@pytest.mark.parametrize("other", [{"sid": 2}, {"seq": 8}, {"seq": None}, {"seq": 0}, {"sid": "1"}, {"sid": -1}, {"conn": "c2"}])
def test_event_frames_of_another_subscription_or_without_a_key_discredit_nothing(other):
    tape = Tape()
    tape.determined(21, seq=7)
    conn = {**other}.pop("conn", None)
    created(tape, 30, **{"seq": 7} | {k: v for k, v in other.items() if k != "conn"})
    if conn:
        tape.rows[-1]["connection_instance_id"] = conn
    assert known(tape, 40)[1] == "yes" and dispute(tape, 40) is None


def test_redelivering_an_event_frame_is_not_a_conflict_and_a_third_side_adds_its_evidence():
    tape = Tape()
    a = created(tape, 21, 7)
    redeliver(tape, 0, 22)
    assert SettlementTable(tape.rows).audit == ()
    b = tape.determined(30, seq=7)
    c = tape.determined(31, seq=7, result="no", value="0.0000")
    assert dispute(tape, 30) == ((a, b), 30) and dispute(tape, 31) == ((a, b, c), 30)
    redeliver(tape, 2, 35)
    for t, want in ((30, [(a, 21), (b, 30)]), (40, [(a, 21), (b, 30), (c, 31)])):
        d = SettlementTable(tape.rows).disputed_at("synthetic", "SYN-E-1", T0 + t * S)
        assert [(ref, (at - T0) // S) for ref, at in zip(d.evidence_ids, d.received_at_ns, strict=True)] == want


def test_a_collision_that_says_nothing_about_settlement_is_not_reported_as_one():
    tape = Tape()
    tape.frame(21, "deactivated", 7)
    created(tape, 22, 7)
    assert dispute(tape, 30) is None and known(tape, 30) is None
    tape = Tape()
    a, b = tape.page(10), None
    tape.frame(21, "deactivated", 7, sent=60)
    b = created(tape, 22, 7)
    assert known(tape, 22)[1] == "conflict" and dispute(tape, 22)[0][-1] == b and a not in dispute(tape, 22)[0]


def test_same_instant_settlement_times_without_an_order_stop_too():
    tape = Tape()
    tape.determined(21, 1)
    tape.frame(31, "settled", 2, settled_ts=T0 // S + 30)
    tape.frame(32, "settled", 9, sent=31, settled_ts=T0 // S + 29)
    tape.rows[-1]["connection_instance_id"] = "c2"
    assert known(tape, 32)[:2] == (1, "conflict")


@pytest.mark.parametrize("how", ["首个结果", "撤回之后", "只带结算时刻"])
def test_after_a_page_without_a_result_a_frame_without_a_sent_time_proves_nothing(how):
    tape = Tape()
    if how == "撤回之后":
        tape.determined(10)
    tape.page(25, updated=20, **OPEN)
    if how == "只带结算时刻":
        tape.determined(26, 1)
        late = tape.frame(30, "settled", 9, settled_ts=T0 // S + 15)
        tape.rows[-1]["connection_instance_id"] = "c2"
    else:
        late = tape.determined(30, 5)
    untimed(tape)
    tape.page(50, updated=45, settlement_ts=None)
    table = SettlementTable(tape.rows)
    at = lambda t: table.known_at("synthetic", "SYN-E-1", T0 + t * S)  # noqa: E731
    assert table.audit == ({"environment": "synthetic", "ticker": "SYN-E-1", "reason": "superseded", "evidence_ref": late},)
    if how == "只带结算时刻":
        assert at(49) == at(29) and at(49).settled_at_ns is None
    else:
        assert at(30) == at(49) == at(25) and (at(49) is None or at(49).reason == "withdrawn")
    assert (at(50).result, at(50).final_value) == ("yes", "51.00")


def test_a_frame_without_a_sent_time_still_counts_when_nothing_has_denied_it():
    tape = Tape()
    tape.determined(21)
    untimed(tape)
    assert known(tape, 21)[:2] == (0, "yes")


@pytest.mark.parametrize("bad", [{"strike_type": ["greater"]}, {"strike_type": {"a": 1}}, {"strike_type": 1}, {"floor_strike": [50]}, {"floor_strike": "50"}, {"expiration_value": "NaN"}])
def test_a_field_unfit_for_the_strike_check_only_leaves_a_trace(bad):
    tape = Tape()
    tape.page(40, **bad)
    body = json.loads(tape.rows[0]["raw"])
    body["markets"].append(json.loads(tape.page(40, ticker="SYN-E-2") and tape.rows.pop()["raw"])["markets"][0])
    tape.rows[0]["raw"] = json.dumps(body)
    table = SettlementTable(tape.rows)
    a, b = (table.known_at("synthetic", f"SYN-E-{n}", T0 + 40 * S) for n in (1, 2))
    assert (a.result, a.yes_value_e4, b.result) == ("yes", 10_000, "yes")
    assert [(x["ticker"], x["reason"]) for x in table.audit] == [("SYN-E-1", "value_not_comparable")]


@pytest.mark.parametrize("sent", [["x"], {"a": 1}, "1893456021000", None, True])
def test_an_unreadable_sent_time_counts_as_none(sent):
    tape = Tape()
    tape.determined(21)
    raw = json.dumps(json.loads(tape.rows[0]["raw"]) | {"sending_ts_ms": sent})
    tape.rows[0].update(raw=raw, raw_sha256=sha256(raw))
    assert known(tape, 21)[:2] == (0, "yes")
    tape.page(25, updated=22, **OPEN)
    redeliver(tape, 0, 30, "c2", 5)
    assert known(tape, 30)[:2] == (1, "withdrawn")


@pytest.mark.parametrize("conn, filled", [("c1", True), ("c2", False)], ids=["同一订阅更大序号", "另一连接"])
def test_after_a_correction_a_settled_frame_without_a_sent_time_counts_only_in_order(conn, filled):
    tape = Tape()
    tape.determined(21, 1)
    tape.determined(30, 2, **NO)
    tape.frame(40, "settled", 3, settled_ts=T0 // S + 35)
    untimed(tape)
    tape.rows[-1]["connection_instance_id"] = conn
    table = SettlementTable(tape.rows)
    at = lambda t: table.known_at("synthetic", "SYN-E-1", T0 + t * S)  # noqa: E731
    assert (at(21).result, at(39).result, at(39).settled_at_ns) == ("yes", "no", None)
    assert (at(40).result, at(40).revision, at(40).settled_at_ns) == ("no", 1, T0 + 35 * S if filled else None)
    assert [x["reason"] for x in table.audit] == ([] if filled else ["superseded"])


def coarse(tape):
    return [(s.revision, (s.settled_at_ns - T0) / S, s.settled_at_coarse) for s in SettlementTable(tape.rows).history("synthetic", "SYN-E-1") if s.settled_at_ns]


def half(x):
    return f"2030-01-01T00:00:{x}00Z"


def test_a_settled_frame_is_marked_as_whole_seconds_and_a_page_in_the_same_second_completes_it():
    """只到秒的时刻被同一秒内的精确值补足，不算更正；精确值恰为整秒时，改变的只是标记，也须留下一条。"""
    for exact in (30.5, 30.0):
        tape = Tape()
        tape.determined(21)
        tape.frame(31, "settled", 2, settled_ts=T0 // S + 30)
        tape.page(40, settlement_ts=half(exact), expiration_value=None)
        assert coarse(tape) == [(0, 30.0, True), (0, exact, False)]


def test_a_page_in_exact_whole_seconds_changed_within_that_second_is_a_correction():
    tape = Tape()
    tape.page(40, settlement_ts=half("30.0"))
    tape.page(50, settlement_ts=half("30.5"))
    assert coarse(tape) == [(0, 30.0, False), (1, 30.5, False)]


def test_a_later_settled_frame_does_not_make_an_exact_time_coarse_again():
    tape = Tape()
    tape.page(40, settlement_ts=half("30.0"))
    tape.determined(41)
    tape.frame(42, "settled", 2, settled_ts=T0 // S + 30)
    assert {c for *_, c in coarse(tape)} == {False}


def test_the_mark_follows_the_time_through_other_changes_and_is_absent_without_one():
    """目录页没给时刻时，沿用的仍是只到秒的那个；更正到另一秒的帧仍只到秒；撤回后没有时刻，也就没有标记。"""
    tape = Tape()
    tape.determined(21)
    assert SettlementTable(tape.rows).history("synthetic", "SYN-E-1")[0].settled_at_coarse is False
    tape.frame(31, "settled", 2, settled_ts=T0 // S + 30)
    tape.page(40, settlement_ts=None)
    tape.frame(45, "settled", 3, settled_ts=T0 // S + 33)
    assert coarse(tape) == [(0, 30.0, True), (0, 30.0, True), (1, 33.0, True)]
    tape.page(50, **OPEN)
    last = SettlementTable(tape.rows).history("synthetic", "SYN-E-1")[-1]
    assert (last.reason, last.settled_at_ns, last.settled_at_coarse) == ("withdrawn", None, False)


def test_the_mark_and_revisions_do_not_depend_on_input_order():
    tape = Tape()
    tape.determined(21)
    tape.frame(31, "settled", 2, settled_ts=T0 // S + 30)
    tape.page(40, settlement_ts=half("30.0"))
    tape.page(50, settlement_ts=half("30.5"))
    want = coarse(tape)
    assert want == [(0, 30.0, True), (0, 30.0, False), (1, 30.5, False)]
    for seed in range(5):
        random.Random(seed).shuffle(tape.rows)
        assert coarse(tape) == want


@pytest.mark.parametrize("sid, seq", [(None, 1), ("1", 1), (True, 1), (1, None), (1, "1"), (1, 1.5), (0, 1), (-1, 1), (1, 0), (1, -1), (0, 0), (None, None)])
def test_a_frame_without_an_integer_subscription_and_sequence_is_audited_but_proves_nothing(sid, seq):
    """没有完整的帧键就查不出同一帧给过两份内容。它既不提供结果，也不推翻已有的结果。"""

    def stripped(tape):
        raw = {**json.loads(tape.rows[-1]["raw"]), "sid": sid, "seq": seq}
        tape.rows[-1]["raw"] = raw = json.dumps({k: v for k, v in raw.items() if v is not None})
        tape.rows[-1]["raw_sha256"] = sha256(raw)

    tape = Tape()
    tape.determined(21)
    stripped(tape)
    tape.frame(31, "settled", 2, settled_ts=T0 // S + 30)
    table = SettlementTable(tape.rows)
    assert table.history("synthetic", "SYN-E-1") == () and [a["reason"] for a in table.audit] == ["unsequenced_frame", "no_result_yet"]
    tape.determined(41, seq=3)
    tape.determined(45, seq=4, result="no", value="0.0000")
    stripped(tape)
    assert known(tape, 50) == (0, "yes", 10_000, None)
    tape.determined(55, seq=5, result="no", value="0.0000")  # 独立的合格终态照常修订，且只自收到时起生效
    assert known(tape, 54) == (0, "yes", 10_000, None) and known(tape, 55)[1:3] == ("no", 0)


@pytest.mark.parametrize("source", ["page", "frame"])
@pytest.mark.parametrize("result, value, want", [
    ("yes", "1", 10_000), ("yes", "1.00", 10_000), ("yes", "1.000000", 10_000), ("no", "0", 0), ("no", "0.000000", 0), ("scalar", "0.420000", 4200), ("scalar", "0.5", 5000),
    ("yes", "0.999999", "result_contradicts_value"), ("yes", "1.000001", "unknown_result_or_value"), ("no", "0.000001", "result_contradicts_value"),
    ("scalar", "0.333333", "value_finer_than_stored"), ("scalar", "1.000001", "unknown_result_or_value"),
    ("yes", "1.0000000", "unknown_result_or_value"), ("yes", "1e0", "unknown_result_or_value"), ("yes", "", "unknown_result_or_value"), ("yes", 1, "unknown_result_or_value"), ("no", "-0", "unknown_result_or_value"), ("yes", "１", "unknown_result_or_value"), ("yes", "1\n", "unknown_result_or_value"),
])  # fmt: skip
def test_the_payout_is_read_by_value_up_to_six_places_and_never_rounded(source, result, value, want):
    """响应至多六位小数。等值写法相同；多出的非零位不舍入，YES、NO 即为矛盾，比例结算存不下时不给结果。"""
    tape = Tape()
    tape.page(20, result=result, settlement_value_dollars=value, expiration_value="50.00" if result == "no" else "51.00") if source == "page" else tape.determined(20, result=result, value=value)
    table = SettlementTable(tape.rows)
    if isinstance(want, int):
        assert known(tape, 20)[:3] == (0, result, want) and table.audit == ()
    else:
        assert known(tape, 20) is None and [a["reason"] for a in table.audit] == [want]


def test_another_way_to_write_the_same_payout_is_not_a_revision():
    tape = Tape()
    tape.determined(20, value="1.0000")
    tape.page(40, settlement_value_dollars="1.000000")
    tape.page(50, settlement_value_dollars="1")
    assert known(tape, 60) == (0, "yes", 10_000, "51.00")


def test_keys_equal_only_as_text_are_not_the_same_frame():
    """数字 7 与文本 "7" 不是同一帧：后者不合格，不能使前者变成矛盾。"""
    tape = Tape()
    tape.determined(21, seq=7)
    tape.determined(25, seq=7, result="no", value="0.0000")
    raw = {**json.loads(tape.rows[-1]["raw"]), "seq": "7"}
    tape.rows[-1]["raw"] = raw = json.dumps(raw)
    tape.rows[-1]["raw_sha256"] = sha256(raw)
    assert known(tape, 30) == (0, "yes", 10_000, None)


def refused(tape, t):
    r = SettlementTable(tape.rows).refused_at("synthetic", "SYN-E-1", T0 + t * S)
    return r and (r.reason, r.evidence_id, (r.available_at_ns - T0) // S)


@pytest.mark.parametrize("source", ["page", "frame"])
def test_a_first_result_that_cannot_be_kept_is_told_apart_from_no_result(source):
    """首次公布的支付就存不下或认不出时，known_at 仍为空；它已公布而不可用，不同于尚未公布。能用的结果或更新的空白目录页到达后解除，只自收到时起。"""
    tape = Tape()
    ref = tape.page(20, result="scalar", settlement_value_dollars="0.333333", expiration_value="") if source == "page" else tape.determined(20, result="scalar", value="0.333333")
    table = SettlementTable(tape.rows)
    assert table.history("synthetic", "SYN-E-1") == () and refused(tape, 19) is None and refused(tape, 20) == ("value_finer_than_stored", ref, 20)
    blank, good = Tape(), Tape()
    blank.rows, good.rows = list(tape.rows), list(tape.rows)
    blank.page(40, **OPEN)
    good.page(40, result="scalar", settlement_value_dollars="0.3333", expiration_value="")
    assert refused(blank, 39) == refused(good, 39) == refused(tape, 20) and refused(blank, 40) is refused(good, 40) is None
    assert known(blank, 40) is None and known(good, 40)[:3] == (0, "scalar", 3333)


def test_an_older_page_neither_refuses_nor_clears():
    """迟到的旧内容不推翻更新的说法。"""
    tape = Tape()
    tape.page(20, updated=18, **OPEN)
    tape.page(30, updated=10, result="scalar", settlement_value_dollars="0.333333", expiration_value="")
    assert refused(tape, 30) is None
    ref = tape.page(40, updated=38, result="scalar", settlement_value_dollars="0.333333", expiration_value="")
    tape.page(50, updated=35, **OPEN)
    tape.page(55, updated=36)
    assert refused(tape, 60) == ("value_finer_than_stored", ref, 40) and known(tape, 60) is None


def test_a_result_already_known_keeps_its_own_record_when_a_later_one_is_unusable():
    tape = Tape()
    tape.page(20)
    tape.page(40, result="scalar", settlement_value_dollars="0.333333", expiration_value="")
    assert known(tape, 40)[1] == "invalid" and refused(tape, 39) is None and refused(tape, 40) == ("value_finer_than_stored", "r1", 40)
    tape.page(50)
    assert known(tape, 50)[1] == "yes" and refused(tape, 50) is None


FINE = {"result": "scalar", "settlement_value_dollars": "0.333333", "expiration_value": ""}


def against(tape, t):
    r = SettlementTable(tape.rows).refused_at("synthetic", "SYN-E-1", T0 + t * S)
    return [(ref, (at - T0) // S) for ref, at in r.against]


@pytest.mark.parametrize("other", [OPEN, {}, {"result": "scalar", "settlement_value_dollars": "0.3333", "expiration_value": ""}], ids=["blank", "yes", "scalar"])
@pytest.mark.parametrize("fine_first", [True, False])
def test_two_pages_of_one_source_moment_leave_the_result_unusable(other, fine_first):
    """来源时刻相同就分不清先后，按哪种顺序到达都不可用，双方证据都在；重送不改变首次得知的时刻，更晚 1 纳秒的页才解除。"""
    tape = Tape()
    steps = [lambda t: tape.page(t, updated=18, **FINE), lambda t: tape.page(t, updated=18, **other)]
    first, second = (step(t) for step, t in zip(steps if fine_first else steps[::-1], (20, 30), strict=True))
    (bad, at), side = ((first, 20), (second, 30)) if fine_first else ((second, 30), (first, 20))
    if fine_first or other is OPEN:
        assert refused(tape, 30) == ("value_finer_than_stored", bad, at) and against(tape, 30) == [side] and known(tape, 30) is None
        assert fine_first or refused(tape, 29) is None
        for step, t in zip(steps, (40, 41), strict=True):
            step(t)
        assert refused(tape, 50) == ("value_finer_than_stored", bad, at) and against(tape, 50) == [side]
    else:
        assert known(tape, 30)[1] == "invalid" and refused(tape, 30) == ("value_finer_than_stored", bad, at) and against(tape, 30) == [side]
    for nudge, clears in (("17.999999999", False), ("18", False), ("18.000000001", True)):
        later = Tape()
        later.rows = list(tape.rows)
        later.page(60, **OPEN)
        row = json.loads(later.rows[-1]["raw"])
        row["markets"][0]["updated_time"] = iso(0)[:-3] + nudge + "Z"
        later.rows[-1]["raw"] = raw = json.dumps(row)
        later.rows[-1]["raw_sha256"] = sha256(raw)
        assert (refused(later, 60) is None) == clears
        assert refused(later, 59) == refused(tape, 59)


@pytest.mark.parametrize("swap", [False, True])
def test_one_page_listing_a_market_twice_with_different_results_is_unusable(swap):
    tape, twice = Tape(), []
    for kw in (FINE, OPEN):
        tape.page(20, updated=18, **kw)
        twice += json.loads(tape.rows.pop()["raw"])["markets"]
    tape._add(20, json.dumps({"markets": twice[::-1] if swap else twice, "cursor": ""}), kind="rest_page", path="/markets", params={})
    assert refused(tape, 20) == ("value_finer_than_stored", "r0", 20) and known(tape, 20) is None


@pytest.mark.parametrize("blank_first", [True, False])
def test_a_usable_result_of_the_same_moment_as_a_blank_page_is_not_taken_for_unpublished(blank_first):
    tape = Tape()
    for t, kw in zip((20, 30), (OPEN, {}) if blank_first else ({}, OPEN), strict=True):
        tape.page(t, updated=18, **kw)
    if blank_first:
        assert refused(tape, 30) == ("conflict", "r1", 30) and against(tape, 30) == [("r0", 20)] and known(tape, 30) is None
    else:
        assert known(tape, 30)[1] == "withdrawn"
    tape.page(40, updated=19)
    assert known(tape, 40)[1] == "yes" and refused(tape, 40) is None


def test_a_page_without_a_source_time_proves_nothing_newer():
    """没写时刻的空白页不能解除；没写时刻的不可用结果，以收到时刻为界，只有此后更新的页能解除。"""
    tape = Tape()
    ref = tape.page(20, updated=18, **FINE)
    tape.page(30, updated_time=None, **OPEN)
    tape.page(31, updated_time=None)
    assert refused(tape, 40) == ("value_finer_than_stored", ref, 20) and known(tape, 40) is None
    bare = Tape()
    ref = bare.page(20, updated_time=None, **FINE)
    bare.page(30, updated=20, **OPEN)
    bare.page(31, updated=19)
    assert refused(bare, 40) == ("value_finer_than_stored", ref, 20) and known(bare, 40) is None
    bare.page(50, updated=21)
    assert refused(bare, 49) and refused(bare, 50) is None and known(bare, 50)[1] == "yes"


def timeless(tape):
    """去掉最后一帧的发出时刻。"""
    raw = {k: v for k, v in json.loads(tape.rows[-1]["raw"]).items() if k != "sending_ts_ms"}
    tape.rows[-1]["raw"] = raw = json.dumps(raw)
    tape.rows[-1]["raw_sha256"] = sha256(raw)


@pytest.mark.parametrize("source", ["frame", "page"])
def test_an_unusable_correction_without_a_source_time_stops_the_known_result(source):
    """先后不明的矛盾更正自收到时起停用已知结果，此前所知不变；只有晚于收到时刻的内容才恢复。"""
    tape = Tape()
    tape.determined(21, seq=7, sent=20)
    if source == "frame":
        tape.determined(30, seq=8, result="scalar", value="0.333333")
        timeless(tape)
    else:
        tape.page(30, updated_time=None, **FINE)
    table, at = SettlementTable(tape.rows), T0 + 30 * S
    seen = [table.known_at("synthetic", "SYN-E-1", at + d) for d in (-1, 0, 1)]
    assert [x.reason for x in seen] == [None, "invalid", "invalid"] and seen[0].result == "yes" and seen[1].available_at_ns == at
    assert table.refused_at("synthetic", "SYN-E-1", at - 1) is None and refused(tape, 30) == ("value_finer_than_stored", "r1", 30)
    if source == "frame":
        redeliver(tape, 1, 35)  # 同一帧重送
    tape.page(40, updated=29)
    tape.page(41, updated=30, **OPEN)
    assert SettlementTable(tape.rows).history("synthetic", "SYN-E-1") == table.history("synthetic", "SYN-E-1") and refused(tape, 45) == refused(tape, 30)
    tape.page(50, updated=31)
    assert known(tape, 49)[1] == "invalid" and known(tape, 50)[1] == "yes" and refused(tape, 50) is None


def test_an_unusable_frame_proven_older_changes_nothing():
    """同一条订阅里序号更小的，或发出时刻更早的，可证明更旧。"""
    tape = Tape()
    tape.determined(21, seq=7, sent=20)
    tape.determined(30, seq=6, result="scalar", value="0.333333")
    timeless(tape)
    tape.determined(31, seq=9, sent=19, result="scalar", value="0.333333")
    tape.page(32, updated=19, **FINE)
    assert known(tape, 40) == (0, "yes", 10_000, None) and refused(tape, 40) is None


def test_an_unusable_result_after_a_withdrawal_moves_the_boundary():
    tape = Tape()
    tape.determined(21, seq=7, sent=20)
    tape.page(25, updated=24, **OPEN)
    tape.determined(30, seq=8, result="scalar", value="0.333333")
    timeless(tape)
    tape.page(40, updated=27)
    assert known(tape, 40)[1] == "withdrawn" and refused(tape, 29) is None and refused(tape, 40) == ("value_finer_than_stored", "r2", 30)
    tape.page(50, updated=31)
    assert known(tape, 50)[1] == "yes" and refused(tape, 50) is None


def test_a_contradicting_result_without_a_source_time_stops_the_known_result_too():
    """读得出的矛盾结果同样不能以零代替未知时刻而被当作更旧。"""
    tape = Tape()
    tape.page(20, updated=18)
    tape.page(30, updated_time=None, result="no", settlement_value_dollars="0.0000", expiration_value="49.00")
    assert known(tape, 29)[1] == "yes" and known(tape, 30)[1] == "conflict"
    tape.page(40, updated=30)
    assert known(tape, 40)[1] == "conflict"
    tape.page(50, updated=31)
    assert known(tape, 50)[1] == "yes"


@pytest.mark.parametrize("value", ["0.333333", "0.666667"])
def test_the_boundary_of_a_refusal_keeps_its_own_evidence(value):
    """首次拒绝与当前边界各有证据与收到时刻。来源时刻介于两者之间的空白页不解除，能由边界那一份解释。"""
    tape = Tape()
    tape.page(20, updated=18, **FINE)
    tape.page(30, updated=25, **FINE | {"settlement_value_dollars": value})
    tape.page(40, updated=22, **OPEN)
    look = lambda t: SettlementTable(tape.rows).refused_at("synthetic", "SYN-E-1", T0 + t * S)  # noqa: E731
    first, now = look(29), look(40)
    assert (first.evidence_id, first.bound_evidence_id, first.bound_ns, first.sides) == ("r0", "r0", T0 + 18 * S, (("r0", T0 + 20 * S),))
    assert (now.evidence_id, now.available_at_ns, now.bound_evidence_id, now.bound_received_at_ns, now.bound_ns) == ("r0", T0 + 20 * S, "r1", T0 + 30 * S, T0 + 25 * S)
    assert now.sides == (("r0", T0 + 20 * S), ("r1", T0 + 30 * S))
    tape.page(45, updated=25, **FINE | {"settlement_value_dollars": value})
    tape.page(46, updated=18, **FINE)
    assert look(50) == now and look(29) == first
    tape.page(47, updated=25, **FINE | {"settlement_value_dollars": "0.111111"})  # 同刻、同原因而支付不同，另列
    assert look(50).sides == (("r0", T0 + 20 * S), ("r1", T0 + 30 * S), ("r5", T0 + 47 * S)) and look(46) == now
    tape.page(60, updated=26, **OPEN)
    assert look(59) and look(60) is None


def contested():
    """同一帧键给过两份内容，发出时刻同为 20，分别在 21、22 收到。"""
    tape = Tape()
    tape.determined(21, seq=7, sent=20)
    tape.determined(22, seq=7, sent=20, result="no", value="0.0000")
    return tape


@pytest.mark.parametrize("known_before", [False, True])
@pytest.mark.parametrize("value", ["0.333333", "0.4200"], ids=["存不下", "读得出"])
@pytest.mark.parametrize("source", ["frame", "page"])
def test_an_undated_result_received_during_a_dispute_postpones_its_end(source, value, known_before):
    """矛盾期间收到的结果不能解除矛盾，但没写时刻就不能证明它早于收到时刻，此后的目录页须晚于收到时刻才恢复。"""
    tape = contested()
    if known_before:
        tape.page(10, updated=9)
    if source == "frame":
        tape.determined(30, seq=8, result="scalar", value=value)
        timeless(tape)
    else:
        tape.page(30, updated_time=None, **FINE | {"settlement_value_dollars": value})
    why, ref = "conflict" if value == "0.4200" else "value_finer_than_stored", tape.rows[-1]["raw_ref"]
    assert refused(tape, 29) is None and refused(tape, 30) == (why, ref, 30) and dispute(tape, 30) == dispute(tape, 29) == (("r0", "r1"), 22)
    if source == "frame":
        redeliver(tape, len(tape.rows) - 1, 35)
    tape.page(40, updated=25)
    tape.page(41, updated=30)
    tape.page(42, updated=30, **OPEN)
    tape.page(43, updated_time=None, **OPEN)
    assert refused(tape, 45) == refused(tape, 30) and dispute(tape, 45) == dispute(tape, 29)
    assert (known(tape, 45) or (0, "conflict"))[1] == "conflict"
    tape.page(50, updated=31)
    assert refused(tape, 49) and dispute(tape, 49) and refused(tape, 50) is dispute(tape, 50) is None and known(tape, 50)[1] == "yes"
    whole = SettlementTable(tape.rows)
    for t in range(9, 52):
        cut, at = SettlementTable([r for r in tape.rows if r["received_at_ns"] <= T0 + t * S]), ("synthetic", "SYN-E-1", T0 + t * S)
        assert (cut.known_at(*at), cut.disputed_at(*at), cut.refused_at(*at)) == (whole.known_at(*at), whole.disputed_at(*at), whole.refused_at(*at))


def test_a_result_proven_older_than_the_dispute_does_not_postpone_its_end():
    tape = contested()
    tape.page(30, updated=19, **FINE)
    tape.determined(31, seq=9, sent=18, result="scalar", value="0.333333")
    assert refused(tape, 31) is None
    tape.page(40, updated=21)
    assert known(tape, 40)[1] == "yes" and dispute(tape, 40) is None


def test_an_undated_usable_result_after_a_withdrawal_is_published_but_unusable():
    """撤回之后又来一份没写时刻的结果：先后不明，不恢复；也不能让来源时刻更早的目录页恢复。"""
    tape = Tape()
    tape.page(20, updated=18)
    tape.page(25, updated=24, **OPEN)
    ref = tape.page(30, updated_time=None)
    tape.page(40, updated=27)
    assert known(tape, 40)[1] == "withdrawn" and refused(tape, 40) == ("conflict", ref, 30)
    tape.page(50, updated=31)
    assert known(tape, 50)[1] == "yes" and refused(tape, 50) is None


def test_no_mix_of_stops_lets_earlier_content_bring_a_result_back():
    """撤回、矛盾、异常支付任意叠加：收到没写时刻的异常支付之后，只有来源时刻更晚的目录页或帧才恢复；三种查询逐时刻等于截短重建。"""
    rng, held, back = random.Random(11), 0, 0
    for _ in range(400):
        tape, sure, undated, t = Tape(), [], [], 20
        for seq in range(1, 11):
            t += rng.randrange(1, 4)
            said, pay = max(1, t - rng.randrange(9)), rng.choice((("yes", "1.0000"), ("no", "0.0000"), ("scalar", "0.333333")))
            kind = rng.choice(("page", "page", "blank", "blank?", "frame", "clash", "page?", "frame?"))
            if kind in ("blank", "blank?"):
                tape.page(t, **OPEN, **({"updated": said} if kind == "blank" else {"updated_time": None}))
            elif kind == "page":
                tape.page(t, updated=said, result=pay[0], settlement_value_dollars=pay[1], expiration_value="")
            elif kind == "page?":
                tape.page(t, updated_time=None, **FINE)
            else:
                tape.determined(t, max(1, seq - 1) if kind == "clash" else seq, *(("scalar", "0.333333") if kind == "frame?" else pay), sent=said)
                if kind == "frame?":
                    timeless(tape)
            if kind in ("page", "blank", "frame", "clash"):  # 写明时刻的空白页也可使它回到尚未公布
                sure.append((t, said))
            if kind in ("page?", "frame?"):
                undated.append(t)
        tape.page(t + 5, updated=t + 4)
        whole = SettlementTable(rng.sample(tape.rows, len(tape.rows)))
        for now in range(20, t + 6):
            at, cut = ("synthetic", "SYN-E-1", T0 + now * S), SettlementTable([r for r in tape.rows if r["received_at_ns"] <= T0 + now * S])
            y = whole.known_at(*at)
            assert (cut.known_at(*at), cut.disputed_at(*at), cut.refused_at(*at)) == (y, whole.disputed_at(*at), whole.refused_at(*at))
            bound = max((u for u in undated if u <= now), default=0)
            if bound and not any(bound < said and got <= now for got, said in sure) and now < t + 5:
                held += 1
                assert y is None or y.reason
                assert whole.refused_at(*at) or whole.disputed_at(*at)
        assert whole.known_at(*at).result == "yes" and whole.refused_at(*at) is whole.disputed_at(*at) is None
        back += bool(undated)
    assert held > 500 and back > 200
