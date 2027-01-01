"""结算表接标签库：由目录页与帧重放，到按截止时刻读取。全部为合成数据。"""

import random

import pytest
from test_settlements import OPEN, S, T0, Tape, half

from kqr.catalog.settlements import SettlementTable
from kqr.data.hindsight import history, known_by
from kqr.data.settled import label_rows
from kqr.data.types import Sample, UniverseRow
from kqr.data.vault import Vault, write_labels

M, LATER = "SYN-E-1", 60 * S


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


def test_pages_that_disagree_about_the_event_leave_the_market_out():
    tape = listed()
    tape.page(40, event_ticker="SYN-F")
    assert convert(tape) == ((), {M: "event_conflict"})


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
