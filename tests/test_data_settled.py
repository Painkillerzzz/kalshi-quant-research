"""结算表接标签库：由目录页与帧重放，到按截止时刻读取。全部为合成数据。"""

import random

import pytest
from test_settlements import OPEN, S, T0, Tape, half

from kqr.catalog.settlements import SettlementTable
from kqr.data.hindsight import history, known_by
from kqr.data.settled import label_rows, standing
from kqr.data.types import Sample, UniverseRow
from kqr.data.vault import Vault, write_labels

M, LATER = "SYN-E-1", 60 * S
NO = {"result": "no", "settlement_value_dollars": "0.0000", "expiration_value": "49.00"}
YES = {"result": "yes", "settlement_value_dollars": "1.0000"}


def convert(tape, tickers=(M,)):
    return label_rows(SettlementTable(tape.rows), tape.rows, "synthetic", tickers, regime="R1", assumed_delay_ns=LATER)


def rows(tape):
    out, left = convert(tape)
    assert left == {}
    return history(out)


def seen(x):
    return x and (x.revision, x.observation, x.result, x.final_value_raw, x.settled_at_ns and (x.settled_at_ns - T0) / S, x.settled_at_coarse)


def at(tape, t, **kw):
    return seen(known_by(rows(tape), T0 + int(t * S), **kw))


def listed():
    """决定之前已在目录页见过合约，帧不带事件代码，归属由这一页证明。"""
    tape = Tape()
    tape.page(1, **OPEN)
    return tape


def test_each_reading_time_sees_only_the_precision_known_then():
    """无时间 → 只到秒 → 同值精确 → 同秒内更正 → 撤回 → 恢复。"""
    tape = listed()
    tape.determined(21)
    tape.frame(31, "settled", 2, settled_ts=T0 // S + 30)
    tape.page(40, settlement_ts=half("30.0"))
    tape.page(50, settlement_ts=half("30.5"))
    tape.page(55, **OPEN)
    tape.page(59, settlement_ts=half("30.5"))
    want = {
        20: None,
        21: (0, 0, "yes", None, None, False),
        30.9: (0, 0, "yes", None, None, False),
        31: (0, 1, "yes", None, 30.0, True),
        39.9: (0, 1, "yes", None, 30.0, True),
        40: (0, 2, "yes", "51.00", 30.0, False),
        50: (1, 0, "yes", "51.00", 30.5, False),
        55: (2, 0, None, None, None, False),
        59: (3, 0, "yes", "51.00", 30.5, False),
    }
    assert {t: at(tape, t) for t in want} == want
    assert [r.reason for r in rows(tape)] == [None, None, None, None, "withdrawn", None]
    before = rows(tape)
    for seed in range(5):
        random.Random(seed).shuffle(tape.rows)
        assert rows(tape) == before


def test_whole_seconds_completed_by_a_fraction_stay_one_revision():
    tape = listed()
    tape.determined(21)
    tape.frame(31, "settled", 2, settled_ts=T0 // S + 30)
    tape.page(40, settlement_ts=half("30.5"))
    assert [seen(r)[:2] + seen(r)[4:] for r in rows(tape)] == [(0, 0, None, False), (0, 1, 30.0, True), (0, 2, 30.5, False)]


def test_the_event_of_a_frame_comes_from_a_page_and_both_are_cited():
    tape = Tape()
    page = tape.page(1, **OPEN)
    frame = tape.determined(21)
    paid = tape.frame(31, "settled", 2, settled_ts=T0 // S + 30)
    first, second = rows(tape)
    assert first.event_ticker == "SYN-E" and first.evidence_ids == (frame, page) and second.evidence_ids == (frame, paid, page)


def test_a_frame_whose_event_is_learned_later_is_known_only_then():
    tape = Tape()
    tape.determined(21)
    tape.page(35, updated=10, **OPEN)  # 早于结果生成、后来才收到的页，只证明归属
    assert at(tape, 34.9) is None and at(tape, 35)[:3] == (0, 0, "yes")


def test_an_event_is_never_guessed_from_the_ticker():
    tape = Tape()
    tape.determined(21)
    assert convert(tape) == ((), {M: "event_unproven"})
    tape.page(80, path="/historical/markets", result="no", settlement_value_dollars="0.0000")
    assert convert(tape) == ((), {M: "event_unproven"})  # 回补的页没有当时可见的证据，不能让帧变得可用


@pytest.mark.parametrize("path", ["/markets", "/historical/markets"])
def test_an_event_conflict_stops_the_label_from_then_on_and_leaves_earlier_readings_alone(path):
    tape = listed()
    tape.determined(21)
    tape.page(40)
    page = tape.page(50, path=path, event_ticker="SYN-F")
    tape.page(60)
    out, left = convert(tape)
    assert left == {M: "event_conflict"} and standing(out, left[M]) == ("event_conflict", "V1")
    assert [seen(known_by(out, T0 + t * S)) and seen(known_by(out, T0 + t * S))[:3] for t in (20, 21, 40, 49, 50, 60)] == [None, (0, 0, "yes"), (0, 1, "yes"), (0, 1, "yes"), (1, 0, None), (1, 0, None)]
    assert (out[-1].event_ticker, out[-1].reason, out[-1].evidence_ids) == ("SYN-E", "event_conflict", (page,))


def test_an_event_conflict_before_any_result_writes_nothing():
    tape = listed()
    tape.page(15, event_ticker="SYN-F", **OPEN)
    tape.determined(21)
    assert convert(tape) == ((), {M: "event_conflict"})
    backfilled = Tape()
    backfilled.page(80, path="/historical/markets")
    backfilled.page(90, path="/historical/markets", event_ticker="SYN-F")
    assert convert(backfilled) == ((), {M: "event_conflict"})


@pytest.mark.parametrize("seed", range(6))
def test_a_rebuild_from_everything_answers_earlier_times_as_a_rebuild_from_what_was_received_by_then(seed):
    """有收到时刻的回答不因后来的更正、回补、归属冲突而变。"""
    rng, tape = random.Random(seed), Tape()
    steps = [
        lambda t: tape.page(t, **OPEN), lambda t: tape.determined(t, seq=t), lambda t: tape.frame(t, "settled", t, settled_ts=T0 // S + 30), lambda t: tape.page(t), lambda t: tape.page(t, settlement_ts=half("30.5")),
        lambda t: tape.page(t, path="/historical/markets"), lambda t: tape.page(t, path="/historical/markets", **NO), lambda t: tape.page(t, event_ticker="SYN-F"),
    ]  # fmt: skip
    for t in range(1, 15):
        rng.choice(steps if t > 7 else steps[:-1])(t)
    whole = convert(tape)[0]
    for t in range(15):
        then = Tape()
        then.rows = [r for r in tape.rows if r["received_at_ns"] <= T0 + t * S]
        assert known_by(whole, T0 + t * S) == known_by(convert(then)[0], T0 + t * S), t


def test_backfill_never_gains_a_time_it_could_have_been_known():
    tape = Tape()
    tape.page(80, path="/historical/markets")
    (r,) = rows(tape)
    assert (r.tier, r.available_at_ns, r.assumed_at_ns) == ("V3", None, T0 + 30 * S + LATER)
    assert at(tape, 10**6) is None and at(tape, 89.9, exploratory=True) is None and at(tape, 90, exploratory=True)[2] == "yes"


def test_backfill_completes_a_forward_result_only_for_exploration():
    tape = listed()
    tape.determined(21)
    tape.page(80, path="/historical/markets")
    assert at(tape, 10**6) == (0, 0, "yes", None, None, False)
    assert at(tape, 10**6, exploratory=True) == (0, 1, "yes", "51.00", 30.0, False)


@pytest.mark.parametrize("other", [{"result": "no", "settlement_value_dollars": "0.0000", "expiration_value": "49.00"}, {"expiration_value": "51.01"}, {"settlement_ts": half("31.0")}])
def test_backfill_that_contradicts_the_forward_record_is_reported_and_left_out(other):
    tape = listed()
    tape.page(40)
    tape.page(80, path="/historical/markets", **other)
    out, left = convert(tape)
    assert [r.tier for r in out] == ["V1"] and left == {M: "backfill_disagrees"}


@pytest.mark.parametrize("forward, past, state", [
    ({**YES, "expiration_value": "", "settlement_ts": None}, NO, ("backfill_disagrees", "V1")),
    ({**NO, "settlement_ts": None}, {**YES, "expiration_value": None}, ("backfill_disagrees", "V1")),
    ({**YES, "settlement_ts": None}, {**NO, "settlement_ts": None}, ("backfill_disagrees", "V1")),  # 双方都没有时刻，方向仍相左
    ({}, {**NO, "settlement_ts": None}, ("backfill_disagrees", "V1")),
    ({"settlement_ts": None}, {"expiration_value": "51.01"}, ("backfill_disagrees", "V1")),
    ({"settlement_ts": None}, {}, ("usable", "V3")),
    ({"settlement_ts": None}, {"settlement_ts": None}, ("not_final", "V1")),
    ({}, {}, ("usable", "V1")),
])  # fmt: skip
def test_what_is_known_is_compared_before_asking_for_a_settlement_time(forward, past, state):
    tape = listed()
    tape.page(40, status="determined", **forward)
    tape.page(80, path="/historical/markets", **past)
    out, left = convert(tape)
    assert standing(out, left.get(M)) == state and (left == {M: "backfill_disagrees"}) == (state[0] == "backfill_disagrees")
    assert [r.tier for r in out if r.tier != "V3"] == ["V1"] and at(tape, 10**6) if not left else len(out) == 1


def test_a_backfill_in_the_same_second_completes_a_whole_second_time():
    tape = listed()
    tape.determined(21)
    tape.frame(31, "settled", 2, settled_ts=T0 // S + 30)
    tape.page(80, path="/historical/markets", settlement_ts=half("30.5"))
    out, left = convert(tape)
    assert left == {} and standing(out, None) == ("usable", "V1") and seen(out[-1])[4:] == (30.5, False)


def test_a_contradiction_is_not_hidden_by_a_later_backfill():
    tape = listed()
    tape.page(40)
    tape.page(80, path="/historical/markets", **NO)
    tape.page(90, path="/historical/markets", settlement_ts=None)
    assert convert(tape)[1] == {M: "backfill_disagrees"}


def test_successive_backfills_that_differ_are_revisions():
    tape = Tape()
    tape.page(80, path="/historical/markets", settlement_ts=half("30.0"))
    tape.page(90, path="/historical/markets", settlement_ts=half("30.5"))
    assert [(r.revision, r.observation) for r in rows(tape)] == [(0, 0), (1, 0)]


def test_an_unsettled_market_has_no_row():
    assert convert(listed(), (M, "SYN-E-2")) == ((), {M: "no_result", "SYN-E-2": "no_result"})


def test_a_backfill_without_a_settlement_time_has_no_assumed_time():
    tape = Tape()
    tape.page(80, path="/historical/markets", settlement_ts=None)
    assert convert(tape) == ((), {M: "no_settlement_time"})


def test_rows_survive_the_vault_and_answer_by_cutoff(tmp_path):
    tape = listed()
    tape.determined(21)
    tape.page(40)
    write_labels(tmp_path / "labels", convert(tape)[0])
    row = UniverseRow(Sample("synthetic", "t", ("slot", "x"), T0, "d/1"), "SYN", ("SYN-E",), (M,), "g", ("book",))
    vault, sid = Vault(tmp_path / "labels", [row]), row.sample.sample_id
    assert vault.labels([sid], T0 + 20 * S) == {sid: ()} and [seen(r)[1] for t in (21, 40) for r in vault.labels([sid], T0 + t * S)[sid]] == [0, 1]
