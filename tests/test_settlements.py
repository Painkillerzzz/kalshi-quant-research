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
    assert (a.revision, a.result, a.yes_value_e4, a.final_value, a.determined_at_ns, a.paid_at_ns, a.evidence_id, a.available_at_ns, a.tier) == (
        0, "yes", 10_000, None, T0 + 20 * S, None, first, T0 + 21 * S, "V1")  # fmt: skip
    assert (b.revision, b.paid_at_ns, b.final_value) == (0, T0 + 30 * S, None)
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
    assert (x.result, x.final_value, x.tier, x.available_at_ns, x.paid_at_ns, x.evidence_id) == ("yes", "51.00", "V3", None, T0 + 30 * S, ref)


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
