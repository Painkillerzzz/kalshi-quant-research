"""合约定义的版本与按时点查询。全部为合成数据。"""

import itertools
import json
import random
from dataclasses import fields, replace
from decimal import Decimal
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from test_rules import btc, high

from kqr.catalog import contracts
from kqr.catalog.contracts import ContractTable, as_row
from kqr.catalog.fees import FeeTable
from kqr.catalog.mappings import APPROVALS, Approval
from kqr.catalog.markets import merge_markets
from kqr.catalog.rules import template
from kqr.catalog.settlements import SettlementTable
from kqr.catalog.types import AverageRule, Contract, DailyHighRule, ExploratoryContract, PriceRange
from kqr.core.canonical import DEEPEST, loads, utc_ns
from kqr.core.visibility import Answer

ENV = "synthetic"
T0 = utc_ns("2030-01-01T14:00:00Z")
S = 10**9
TERMS = "https://assets.kalshi.com/contract_terms/SYN.pdf"
GRID = [{"start": "0.0000", "end": "0.1000", "step": "0.0010"}, {"start": "0.1000", "end": "1.0000", "step": "0.0100"}]
AVERAGE = AverageRule("syn-avg", "B1", "BRTI", 60, 2, "unverified", "unverified", "no", "Synthetic Index")
HIGH = DailyHighRule("syn-high", "W3", "CLITST", "KTST", -5 * 3600, "degF", "assumed_local_standard", "inferred", "Synthetic Weather")
BTC = btc()["ticker"]


def common(row, **kw):
    return {**row, "exchange_index": 2, "can_close_early": True, "latest_expiration_time": "2030-01-08T15:00:00Z", "settlement_timer_seconds": 1, "price_ranges": GRID,
            "updated_time": "2030-01-01T13:00:00Z", "status": "active", "volume_fp": "1.00", "result": "", **kw}  # fmt: skip


def series_body(name, source, **kw):
    return {"series": {"ticker": name, "settlement_sources": [{"name": source}], "contract_terms_url": TERMS, **kw}}


class Tape:
    """at 为距 T0 的秒数。"""

    def __init__(self, reference=True):
        self.rows = []
        if reference:
            self.reference(-60)

    def add(self, at, kind, **kw):
        n = len(self.rows)
        self.rows.append({"kind": kind, "environment": ENV, "received_at_ns": T0 + int(at * S), "ingest_seq": n, "raw_ref": f"t:{n:03}", **kw})
        return f"t:{n:03}"

    def page(self, at, path, body, **params):
        return self.add(at, "rest_page", path=path, params=params, raw=json.dumps(body, default=float))

    def reference(self, at, terms="a" * 64):
        self.page(at, "/series/SYNBTC", series_body("SYNBTC", "Synthetic Index"))
        self.page(at, "/series/SYNHIGH", series_body("SYNHIGH", "Synthetic Weather"))
        self.terms(at, terms)
        self.events(at, (btc()["event_ticker"], "SYNBTC"), (high()["event_ticker"], "SYNHIGH"))

    def events(self, at, *rows):
        return self.page(at, "/events", {"events": [{"event_ticker": e, "series_ticker": s} for e, s in rows], "cursor": ""})

    def terms(self, at, sha):
        return self.add(at, "contract_terms", url=TERMS, blob_sha256=sha, size_bytes=1)

    def markets(self, at, *rows, path="/markets", series="SYNBTC"):
        return self.page(at, path, {"markets": list(rows), "cursor": ""}, series_ticker=series)

    def frame(self, at, event, sent=None, seq=1, conn="c1", ticker=BTC, **msg):
        sent = at if sent is None else sent
        body = {"type": "market_lifecycle_v2", "sid": 3, "seq": seq, "sending_ts_ms": (T0 + int(sent * S)) // 10**6, "msg": {"market_ticker": ticker, "event_type": event, **msg}}
        raw = json.dumps(body)
        return self.add(at, "ws_frame", raw=raw, raw_sha256=str(hash(raw)), connection_instance_id=conn)


def approve(fingerprint, rule, status="mapped", series="SYNBTC", env=ENV, terms="a" * 64):
    return Approval(env, series, fingerprint, terms, rule, status, "test")


def approvals(terms="a"):
    syn = [(btc(), "SYNBTC", "Synthetic Index", AVERAGE)] + [(high(kind=k), "SYNHIGH", "Synthetic Weather", HIGH) for k in ("less", "greater", "between")]
    return [approve(template(m, series_body(s, src)["series"]).fingerprint, rule, series=s, terms=x * 64) for m, s, src, rule in syn for x in terms]


def table(rows, **kw):
    return ContractTable(rows, kw.pop("approvals", approvals()), **kw)


def ask(t, at, ticker=BTC, **kw):
    return t.contract_as_of(ENV, ticker, T0 + int(at * S), max_age_ns=kw.pop("max_age_ns", None), **kw)


def strike(a):
    return a.value.definition.floor_strike if a.ok else a.reason


def pending(**kw):
    return common(btc(), **kw)


def known(value="60000.0", **kw):
    return common(btc(strike_type="greater_or_equal", floor_strike=Decimal(value)), **{"updated_time": "2030-01-01T14:45:00.6Z", **kw})


# ---- 按时点 ----


def test_target_price_is_unknown_until_it_was_actually_received():
    t = Tape()
    t.markets(0, pending())
    t.markets(2701, known())
    c = table(t.rows)
    assert [strike(ask(c, at)) for at in (-1, 0, 2700.9, 2701)] == ["not_yet_available", None, None, "60000"]
    before, after = ask(c, 0).value, ask(c, 2701).value
    assert (before.definition.strike_status, before.definition.strike_type, before.comparison) == ("pending", None, "greater_or_equal")
    assert (after.definition.strike_status, after.rule, after.market_day, after.definition.strike_unit) == ("known", AVERAGE, None, "USD")
    assert after.definition.price_ranges[0] == PriceRange(0, 1000, 10) and after.definition.exchange_index == 2


def test_labels_and_volatile_fields_never_reach_the_definition():
    t = Tape()
    t.markets(0, known())
    t.markets(10, known(result="yes", expiration_value="60001.00", settlement_value_dollars="1.0000", status="finalized", volume_fp="999.00", open_interest_fp="5.00"))
    c = table(t.rows)
    assert len(c.definitions) == 1 and ask(c, 0).value == ask(c, 10).value


def test_returning_to_an_earlier_definition_adds_an_observation_not_a_version():
    t = Tape()
    for at, close in ((0, "15:00"), (60, "14:55"), (120, "15:00")):
        t.markets(at, known(close_time=f"2030-01-01T{close}:00Z", updated_time=f"2030-01-01T13:{at // 60:02}:00Z"))
    c = table(t.rows)
    assert [(ask(c, at).value.definition.close_time_ns - T0) // S for at in (0, 60, 120)] == [3600, 3300, 3600]
    assert len(c.definitions) == 2 and len(c.observations) == 3


def test_age_is_measured_from_the_last_market_observation():
    t = Tape()
    t.markets(0, known())
    t.terms(50, "b" * 64)
    c = table(t.rows, approvals=approvals("ab"))
    assert ask(c, 100, max_age_ns=100 * S).ok and ask(c, 101, max_age_ns=100 * S).reason == "stale"  # 条款更新不算看到市场


# ---- D1 ----


def test_d1_market_closed_before_and_settled_after_the_cutoff_appears_once():
    t, row = Tape(), known(status="finalized", result="yes")
    t.markets(0, row, row)  # 分页边界重复
    t.markets(1, row)
    ref = t.markets(2, {**row, "open_interest_fp": "7.00"}, path="/historical/markets")
    c = table(t.rows)
    assert len(c.definitions) == 1
    assert {o["visibility_tier"] for o in c.observations} == {"V1", "V3"} and [o["available_at_ns"] for o in c.observations if o["evidence_ref"] == ref] == [None]


def test_historical_definition_never_answers_a_point_in_time_query():
    t = Tape()
    t.markets(0, known(), path="/historical/markets")
    c = table(t.rows)
    assert ask(c, 9999).reason == "not_yet_available" and len(c.unproven(ENV, BTC)) == 1


# ---- 生命周期帧 ----


def test_metadata_frame_reveals_the_target_before_the_next_page():
    t = Tape()
    t.markets(0, pending())
    ref = t.frame(2700.8, "metadata_updated", strike_type="greater_or_equal", floor_strike=60000.0, yes_sub_title="x")
    t.frame(2701, "metadata_updated", conn="c2", strike_type="greater_or_equal", floor_strike=60000.0)  # 冗余连接
    c = table(t.rows)
    assert [strike(ask(c, at)) for at in (2700.7, 2700.8, 2701)] == [None, "60000", "60000"] and ask(c, 2700.8).evidence_id == ref
    assert len(c.definitions) == 2


def test_a_page_generated_before_the_frame_but_received_after_does_not_undo_it():
    t = Tape()
    t.markets(0, pending())
    t.frame(2700.8, "metadata_updated", strike_type="greater_or_equal", floor_strike=60000)
    t.markets(2701, pending())
    t.markets(2730, known("60000", updated_time="2030-01-01T14:45:01Z"))
    t.markets(2760, known("60010", updated_time="2030-01-01T14:45:30Z"))
    c = table(t.rows)
    assert [strike(ask(c, at)) for at in (2701, 2730, 2760)] == ["60000", "60000", "60010"]


@pytest.mark.parametrize("stale", ["2030-01-01T14:45:10Z", None], ids=["更早", "没有更新时刻"])
def test_a_late_older_page_never_replaces_a_newer_one(stale):
    t = Tape()
    t.markets(2720, known("60000", updated_time=FRESH))
    old = t.markets(2730, known("59000", updated_time=stale))
    c = table(t.rows)
    assert strike(ask(c, 2720)) == strike(ask(c, 2730)) == "60000" and c.rejected == [{"raw_ref": old, "ticker": BTC, "reason": "superseded"}]
    assert ask(c, 2731, max_age_ns=10 * S).reason == "stale"  # 旧页不算重新看到


@pytest.mark.parametrize("stale", ["2030-01-01T14:44:59Z", None], ids=["早于争议", "没有更新时刻"])
def test_after_recovery_neither_an_old_page_nor_an_old_frame_rolls_the_definition_back(stale):
    t = Tape()
    t.markets(0, pending())
    t.frame(2700, "metadata_updated", strike_type="greater_or_equal", floor_strike=60000)
    t.frame(2712, "metadata_updated", strike_type="greater_or_equal", floor_strike=61000)
    t.markets(2725, known("60500", updated_time=FRESH))
    before = [ask(table(t.rows), at) for at in range(2690, 2726)]
    t.markets(2730, known("59000", updated_time=stale))
    t.frame(2731, "metadata_updated", sent=2711, seq=2, strike_type="greater_or_equal", floor_strike=62000)
    t.markets(2732, known("58000", result="yes", status="finalized"), path="/historical/markets")
    c = table(t.rows)
    assert [ask(c, at) for at in range(2690, 2726)] == before
    assert ask(c, 2740) == ask(c, 2725) and strike(ask(c, 2740)) == "60500" and ask(c, 2740, max_age_ns=10 * S).reason == "stale"


def test_two_pages_of_the_same_moment_with_different_definitions_are_isolated_until_a_newer_one():
    t = Tape()
    t.markets(2720, known("60000", updated_time=FRESH))
    a = t.markets(2721, known("60000", updated_time=FRESH, volume_fp="9.00"))  # 只有易变字段不同
    b = t.markets(2730, known("60001", updated_time=FRESH))
    t.markets(2735, known("60000", updated_time=FRESH))
    t.markets(2740, known("60002", updated_time="2030-01-01T14:45:21Z"))
    c = table(t.rows)
    assert [strike(ask(c, at)) for at in (2720, 2721, 2730, 2735, 2740)] == ["60000", "60000", "conflict", "conflict", "60002"]
    x = ask(c, 2735)
    assert (x.evidence_id, x.related_evidence, x.detail) == (b, (a,), "market_page")


def test_close_date_and_grid_frames_update_the_definition_only():
    t = Tape()
    t.markets(0, known())
    t.frame(2800, "close_date_updated", seq=1, close_ts=(T0 + 3300 * S) // S)
    t.frame(2801, "price_level_structure_updated", seq=2, price_ranges=[{"start": "0.0000", "end": "1.0000", "step": "0.0100"}])
    t.frame(2802, "determined", seq=3, result="yes", settlement_value="1.0000")
    c = table(t.rows)
    assert ask(c, 2800).value.definition.close_time_ns == T0 + 3300 * S and ask(c, 2800).value.rule == AVERAGE  # 提前收盘不改变规则含义
    assert ask(c, 2801).value.definition.price_ranges == (PriceRange(0, 10000, 100),)
    assert ask(c, 2802) == ask(c, 2801)


def test_conflicting_frames_block_from_when_the_conflict_is_seen_until_a_new_page():
    t = Tape()
    t.markets(0, pending())
    a = t.frame(2700, "metadata_updated", strike_type="greater_or_equal", floor_strike=60000)
    b = t.frame(2710, "metadata_updated", strike_type="greater_or_equal", floor_strike=61000)  # 同连接、同订阅、同序号
    t.markets(2730, known(updated_time="2030-01-01T14:45:20Z"))
    c = table(t.rows)
    assert strike(ask(c, 2709)) == "60000"
    x = ask(c, 2710)
    assert (x.reason, x.evidence_id, x.related_evidence) == ("conflict", b, (a,))
    assert strike(ask(c, 2730)) == "60000"


def test_a_conflict_names_both_frames_whatever_their_references_and_survives_a_series_update():
    t = Tape()
    t.markets(0, pending())
    t.frame(2700, "metadata_updated", strike_type="greater_or_equal", floor_strike=60000)
    t.rows[-1]["raw_ref"] = "z-first"
    t.frame(2710, "metadata_updated", strike_type="greater_or_equal", floor_strike=61000)
    t.rows[-1]["raw_ref"] = "a-second"
    t.terms(2715, "b" * 64)
    t.frame(2716, "metadata_updated", seq=2, strike_type="greater_or_equal", floor_strike=62000)
    c = table(t.rows)
    x = ask(c, 2710)
    assert (x.reason, x.evidence_id, x.related_evidence) == ("conflict", "a-second", ("z-first",))
    assert {ask(c, at).reason for at in (2715, 2716, 9999)} == {"conflict"}  # 只有新的目录页能解除


FRESH, STALE = "2030-01-01T14:45:20Z", "2030-01-01T14:44:59Z"


@pytest.mark.parametrize("stale", [STALE, "2030-01-01T14:45:10Z", None], ids=["早于两帧", "恰为后一帧", "没有更新时刻"])
@pytest.mark.parametrize("target", [None, "60000", "61000", "62000"])
def test_only_a_page_proven_newer_than_the_dispute_lifts_it(stale, target):
    t = Tape()
    t.markets(0, pending())
    a = t.frame(2700, "metadata_updated", strike_type="greater_or_equal", floor_strike=60000)
    b = t.frame(2710, "metadata_updated", strike_type="greater_or_equal", floor_strike=61000)
    before = [ask(table(t.rows), at) for at in (0, 2699, 2700, 2709, 2710)]
    t.markets(2715, pending(updated_time=stale) if target is None else known(target, updated_time=stale))
    t.reference(2716, "b" * 64)
    t.markets(2730, known("60500", updated_time=FRESH))
    c = table(t.rows, approvals=approvals("ab"))
    assert [ask(c, at) for at in (0, 2699, 2700, 2709, 2710)] == before
    assert [(x.reason, x.evidence_id, x.related_evidence) for x in (ask(c, 2715), ask(c, 2729))] == [("conflict", b, (a,))] * 2
    assert strike(ask(c, 2730)) == "60500"


def test_a_dispute_seen_before_the_first_page_still_blocks_an_older_page():
    t = Tape()
    a = t.frame(2700, "metadata_updated", strike_type="greater_or_equal", floor_strike=60000)
    b = t.frame(2710, "metadata_updated", strike_type="greater_or_equal", floor_strike=61000)
    t.markets(2715, pending(updated_time=STALE))
    t.markets(2730, known(updated_time=FRESH))
    c = table(t.rows)
    x = ask(c, 2715)
    assert (x.reason, x.evidence_id, x.related_evidence, x.available_at_ns) == ("conflict", b, (a,), T0 + 2715 * S)
    assert ask(c, 2710).reason == "not_yet_available" and strike(ask(c, 2730)) == "60000"


def test_a_second_dispute_moves_the_point_a_page_must_pass():
    t = Tape()
    t.markets(0, pending())
    for at, seq, value in ((2700, 1, 1), (2701, 1, 2), (2720, 2, 3), (2721, 2, 4)):
        t.frame(at, "metadata_updated", seq=seq, strike_type="greater_or_equal", floor_strike=value)
    t.markets(2725, known(updated_time="2030-01-01T14:45:10Z"))
    t.markets(2730, known(updated_time="2030-01-01T14:45:22Z"))
    c = table(t.rows)
    assert ask(c, 2725).reason == "conflict" and strike(ask(c, 2730)) == "60000"


def test_a_dispute_already_covered_by_a_newer_page_blocks_nothing():
    t = Tape()
    t.markets(0, pending())
    t.frame(2700, "metadata_updated", strike_type="greater_or_equal", floor_strike=60000)
    t.markets(2730, known(updated_time=FRESH))
    t.frame(2740, "metadata_updated", sent=2710, strike_type="greater_or_equal", floor_strike=61000)
    assert strike(ask(table(t.rows), 2740)) == "60000"


def test_an_undisputed_update_after_the_dispute_applies_once_a_new_page_arrives():
    t = Tape()
    t.markets(0, pending())
    for at, seq, value in ((2700, 1, 1), (2701, 1, 2), (2725, 2, 60007)):
        t.frame(at, "metadata_updated", seq=seq, strike_type="greater_or_equal", floor_strike=value)
    t.markets(2730, known(updated_time=FRESH))
    c = table(t.rows)
    assert ask(c, 2725).reason == "conflict" and strike(ask(c, 2730)) == "60007"


def test_an_identical_redelivered_frame_is_ignored():
    t = Tape()
    t.markets(0, pending())
    for at in (2700, 2710):
        t.frame(at, "metadata_updated", sent=2700, strike_type="greater_or_equal", floor_strike=60000)
    c = table(t.rows)
    assert len(c.observations) == 2 and strike(ask(c, 2710)) == "60000"


def test_frames_for_unknown_or_unreadable_markets_are_kept_for_audit():
    t = Tape()
    t.frame(0, "metadata_updated", floor_strike=1)
    t.add(1, "ws_frame", raw="{", raw_sha256="x", connection_instance_id="c1")
    t.frame(2, "metadata_updated", seq=2, ticker="")
    t.add(3, "ws_frame", raw=json.dumps({"type": "orderbook_delta", "msg": {}}), raw_sha256="y", connection_instance_id="c1")
    c = table(t.rows)
    assert [r["reason"] for r in c.rejected] == ["no_definition_yet", "unreadable_frame"]


# ---- 映射与缺失 ----


def test_changed_rule_needs_mapping_and_other_markets_are_unaffected():
    t = Tape()
    changed = known(updated_time=FRESH, rules_primary=btc()["rules_primary"].replace("BRTI", "OTHER"))
    t.markets(0, known())
    t.markets(10, changed)
    c = table(t.rows)
    a = ask(c, 10)
    assert ask(c, 9).ok and (a.reason, a.value) == ("needs_mapping", None) and len(a.detail) == 64
    status = {r["template_fingerprint"]: r["mapping_status"] for r in c.templates}
    assert sorted(status.values()) == ["mapped", "needs_mapping"] and status[a.detail] == "needs_mapping"


def test_changed_settlement_source_needs_mapping_from_when_it_is_seen():
    t = Tape()
    t.markets(0, known())
    ref = t.page(100, "/series/SYNBTC", series_body("SYNBTC", "Another Agency"))
    c = table(t.rows)
    assert ask(c, 99).ok and ask(c, 100).reason == "needs_mapping" and ask(c, 100).evidence_id == ref


def test_new_terms_need_a_new_review_even_when_the_rule_text_is_unchanged():
    t = Tape()
    t.markets(0, known())
    ref = t.terms(60, "b" * 64)
    c = table(t.rows)
    a = ask(c, 60)
    assert ask(c, 59).ok and (a.reason, a.evidence_id, a.detail) == ("needs_mapping", ref, f"terms:{'b' * 64}")
    assert ask(table(t.rows, approvals=approvals("ab")), 60).ok


def test_proposed_and_blocked_mappings_do_not_unlock_a_contract():
    t = Tape()
    t.markets(0, known())
    (good, *_rest) = approvals()
    for status in ("proposed", "blocked"):
        a = ask(table(t.rows, approvals=[approve(good.template_fingerprint, good.rule, status)]), 0)
        assert a.reason == "needs_mapping"
    for other in (approve(good.template_fingerprint, good.rule, env="prod"), approve(good.template_fingerprint, good.rule, series="SYNHIGH")):
        assert ask(table(t.rows, approvals=[other]), 0).reason == "needs_mapping"  # 不跨环境、不跨系列


def explore(c, at, ticker=None):
    return c.explore_as_of(ENV, ticker or btc()["ticker"], T0 + at * S, max_age_ns=None)


def test_exploration_is_a_separate_question_whose_answer_is_not_a_contract():
    """同一张表，contract_as_of 始终只认获批的；探索另问，得到另一种类型并带映射状态。"""
    t = Tape()
    t.markets(0, known())
    (good, *_rest) = approvals()
    trial, formal = table(t.rows, approvals=[replace(good, status="proposed")]), table(t.rows, approvals=[good])
    got, want = explore(trial, 0), ask(formal, 0).value
    assert ask(trial, 0).reason == "needs_mapping" and ask(formal, 0).ok
    assert type(got.value) is ExploratoryContract and not isinstance(got.value, Contract) and got.value.mapping_status == "proposed"
    assert {f.name: getattr(got.value, f.name) for f in fields(want)} == {f.name: getattr(want, f.name) for f in fields(want)}
    assert explore(formal, 0).value == replace(got.value, mapping_status="mapped")


def test_exploration_keeps_every_other_condition():
    t = Tape()
    t.markets(0, known())
    (good, *_rest) = approvals()
    proposed = replace(good, status="proposed")
    wrong = [replace(proposed, **{n: v}) for n, v in (("environment", "prod"), ("series_ticker", "OTHER"), ("template_fingerprint", "0" * 64), ("terms_sha256", "b" * 64))]
    assert {explore(table(t.rows, approvals=a), 0).reason for a in ([], [replace(good, status="blocked")], *([w] for w in wrong))} == {"needs_mapping"}
    assert explore(table(t.rows, approvals=[replace(proposed, rule=HIGH)]), 0).reason == "unsupported"  # 登记与规则文本不符，不影响默认查询
    assert ask(table(t.rows, approvals=[replace(proposed, rule=HIGH)]), 0).reason == "needs_mapping"


def test_exploration_still_waits_for_the_event_record_and_stops_at_disputes():
    (good, *_rest), t = approvals(), Tape(reference=False)
    t.page(0, "/series/SYNBTC", series_body("SYNBTC", "Synthetic Index"))
    t.terms(0, "a" * 64)
    t.markets(0, known())
    t.events(10, (btc()["event_ticker"], "SYNBTC"))
    t.events(20, (btc()["event_ticker"], "OTHER"))
    c = table(t.rows, approvals=[replace(good, status="proposed")])
    assert [explore(c, at).reason for at in (5, 10, 20)] == ["not_yet_available", None, "conflict"]
    assert [ask(c, at).reason for at in (5, 10, 20)] == ["needs_mapping"] * 3


def test_every_part_of_the_registration_key_must_match():
    rows = [(known(), "SYNBTC")] + [(common(high(kind=k)), "SYNHIGH") for k in ("less", "greater", "between")]
    for (row, series), good in zip(rows, approvals(), strict=True):
        t = Tape()
        t.markets(0, row, series=series)
        assert ask(table(t.rows, approvals=[good]), 0, row["ticker"]).ok
        wrong = [replace(good, **{n: v}) for n, v in (("environment", "prod"), ("series_ticker", "OTHER"), ("template_fingerprint", "0" * 64), ("terms_sha256", "b" * 64))]
        assert {ask(table(t.rows, approvals=[w]), 0, row["ticker"]).reason for w in wrong} == {"needs_mapping"}


def test_the_same_rule_cannot_be_registered_twice():
    (good, *_rest) = approvals()
    with pytest.raises(ValueError, match="重复"):
        table([], approvals=[good, approve(good.template_fingerprint, good.rule, "blocked")])


def test_a_mapping_that_disagrees_with_the_parsed_text_is_refused():
    (good, *_rest) = approvals()
    t = Tape()
    t.markets(0, known())
    with pytest.raises(ValueError):
        table(t.rows, approvals=[approve(good.template_fingerprint, HIGH)])


def test_unapproved_payout_never_becomes_a_contract():
    row = known(settlement_bounds_type="floor")
    f = template(row, series_body("SYNBTC", "Synthetic Index")["series"]).fingerprint
    t = Tape()
    t.markets(0, row)
    with pytest.raises(ValueError):
        table(t.rows, approvals=[approve(f, AVERAGE)])


def test_definition_waits_for_series_and_terms_and_is_available_when_the_last_arrives():
    t = Tape(reference=False)
    t.markets(0, known())
    t.page(10, "/series/SYNBTC", series_body("SYNBTC", "Synthetic Index"))
    t.events(15, (btc()["event_ticker"], "SYNBTC"))
    ref = t.terms(20, "a" * 64)
    c = table(t.rows)
    assert [(ask(c, at).reason, ask(c, at).detail) for at in (0, 10)] == [("not_yet_available", "series"), ("not_yet_available", "terms")]
    a = ask(c, 20)
    assert a.ok and (a.available_at_ns, a.evidence_id) == (T0 + 20 * S, ref)


def test_new_terms_document_makes_a_new_version():
    t = Tape()
    t.markets(0, known())
    t.terms(50, "a" * 64)  # 内容相同，不产生观测
    t.terms(60, "b" * 64)
    c = table(t.rows, approvals=approvals("ab"))
    assert [ask(c, at).value.definition.terms_sha256[0] for at in (59, 60)] == ["a", "b"] and len(c.observations) == 2


@pytest.mark.parametrize("bad", [{"exchange_index": None}, {"exchange_index": True}, {"can_close_early": None}, {"price_ranges": []}, {"latest_expiration_time": "x"}, {"settlement_timer_seconds": "1"},
                                 {"price_ranges": [{"start": "0.00005", "end": "1.0000", "step": "0.0100"}]}, {"price_ranges": [{"start": "0.0000", "end": "1.0000", "step": "0.0000"}]},
                                 {"price_ranges": [{"start": "0.0000", "end": "0.5000", "step": "0.0100"}]}, {"price_ranges": [GRID[1], GRID[0]]}, {"notional_value_dollars": "2.0000"}, {"event_ticker": None}, {"strike_type": "custom"}])  # fmt: skip
def test_missing_or_unknown_required_field_stops_the_contract_from_when_it_is_seen(bad):
    t = Tape()
    t.markets(0, known())
    ref = t.markets(10, known(**bad, updated_time=FRESH))
    c = table(t.rows)
    assert ask(c, 9).ok and (ask(c, 10).reason, ask(c, 10).evidence_id) == ("unsupported", ref)


def test_strike_known_status_needs_exactly_the_strikes_the_comparison_uses():
    t = Tape()
    t.markets(0, common(high(kind="between")), common({**high(kind="less"), "ticker": "L"}), common({**high(kind="less"), "ticker": "BOTH", "floor_strike": 1}), series="SYNHIGH")
    c = table(t.rows)
    a = ask(c, 0, high()["ticker"]).value
    assert (a.definition.floor_strike, a.definition.cap_strike, a.definition.strike_status, a.market_day, a.rule) == ("42", "43", "known", "2030-01-01", HIGH)
    assert (ask(c, 0, "L").value.definition.floor_strike, ask(c, 0, "L").value.comparison) == (None, "less")
    assert ask(c, 0, "BOTH").reason == "unsupported"


def test_bad_pages_are_set_aside_whole():
    t = Tape()
    t.page(0, "/markets", {"markets": [known(), {"ticker": 5}]})
    t.page(1, "/series/SYNBTC", {"series": {"ticker": "OTHER"}})
    c = table(t.rows)
    assert len(c.rejected) == 2 and ask(c, 5).reason == "not_yet_available"


# ---- 合同与不变性 ----


def test_rows_conform_to_the_published_schemas():
    root = Path(__file__).parents[1] / "contracts"
    check = lambda name, row: Draft202012Validator(json.loads((root / f"{name}.schema.json").read_text())).validate(row)  # noqa: E731
    t = Tape()
    t.markets(0, pending())
    t.markets(1, known())
    t.markets(2, known(), path="/historical/markets")
    c = table(t.rows)
    assert len(c.definitions) == 2
    for d in c.definitions.values():
        check("contract_version", as_row(d))
    for o in c.observations:
        check("contract_observation", o)
    for r in c.templates:
        check("rule_template", r)


def test_fee_version_is_taken_as_known_at_the_observation():
    class Fees:
        def fee_as_of(self, env, series, event, traded, decided):
            from kqr.core.visibility import Answer
            assert traded == decided
            return Answer(type("V", (), {"fee_version_id": f"fee@{(decided - T0) // S}"})()) if decided > T0 else Answer(reason="not_yet_available")

    t = Tape()
    t.markets(0, known())
    t.markets(5, known())
    c = table(t.rows, fees=Fees())
    assert [ask(c, at).value.definition.fee_version_id for at in (0, 5)] == ["unresolved:not_yet_available", "fee@5"]


def test_future_records_never_change_a_past_answer_and_order_of_input_is_irrelevant():
    rng, t = random.Random(3), Tape(reference=False)
    for n in range(90):
        at = rng.randrange(0, 60)
        rng.choice([
            lambda: t.markets(at, known(str(rng.randrange(60000, 60003)), updated_time=f"2030-01-01T14:00:{rng.randrange(60):02}Z")),
            lambda: t.markets(at, pending()),
            lambda: t.markets(at, known(result="yes", status="finalized"), path="/historical/markets"),
            lambda: t.frame(at, "metadata_updated", sent=at, seq=rng.randrange(9), strike_type="greater_or_equal", floor_strike=rng.randrange(60000, 60003)),
            lambda: t.page(at, "/series/SYNBTC", series_body("SYNBTC", rng.choice(["Synthetic Index", "Other"]))),
            lambda: t.terms(at, rng.choice("ab") * 64),
            lambda: t.events(at, (btc()["event_ticker"], "SYNBTC")),
        ])()  # fmt: skip
    # 采集序号须随时间递增
    for n, r in enumerate(sorted(t.rows, key=lambda r: r["received_at_ns"])):
        r["ingest_seq"] = n
    whole, shuffled = (table(rows, approvals=approvals("ab")) for rows in (t.rows, rng.sample(t.rows, len(t.rows))))
    reasons = set()
    for at in range(0, 62, 3):
        past = table([r for r in t.rows if r["received_at_ns"] <= T0 + at * S], approvals=approvals("ab"))
        a = ask(whole, at)
        reasons.add(a.reason)
        assert a == ask(past, at) == ask(shuffled, at)
    assert {None, "conflict", "needs_mapping"} <= reasons


def test_the_shipped_register_never_unlocks_anything_until_reviewed():
    assert all(len(a.terms_sha256) == 64 for a in APPROVALS)
    assert {a.status for a in APPROVALS} == {"proposed"} and len({(a.environment, a.series_ticker, a.template_fingerprint) for a in APPROVALS}) == len(APPROVALS)
    assert loads("1.50") == Decimal("1.5")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, 1.0, "1", None], ids=repr)
@pytest.mark.parametrize("kind", ["rest_page", "contract_terms", "ws_frame"])
def test_received_time_must_be_integer_nanoseconds(bad, kind):
    with pytest.raises(ValueError, match="整数纳秒"):
        ContractTable([{"kind": kind, "received_at_ns": bad, "ingest_seq": 0, "raw_ref": "r0"}], [])


# ---- 系列归属 ----


@pytest.mark.parametrize("other_first", [False, True], ids=["正确分页在前", "错误分页在前"])
def test_a_row_listed_under_another_series_never_changes_its_attribution(other_first):
    """同一行、同一更新时刻、同一规则模板，只有请求的系列不同。两个系列都已获批，错归就会悄悄换掉映射与费率。"""
    row, other = known(), replace(AVERAGE, mapping_id="other")
    asked = []

    class Fees:
        def fee_as_of(self, env, series, event, *_):
            asked.append(series)
            return Answer(reason="not_yet_available")

    t = Tape()
    t.page(-60, "/series/SYNETH", series_body("SYNETH", "Synthetic Index"))
    pages = [("SYNBTC", 0), ("SYNETH", 10)]
    refs = {s: t.markets(at, row, series=s) for s, at in (pages if not other_first else [("SYNETH", 0), ("SYNBTC", 10)])}
    wrong = approve(template(btc(), series_body("SYNETH", "Synthetic Index")["series"]).fingerprint, other, series="SYNETH")
    c = table(t.rows, approvals=[*approvals(), wrong], fees=Fees())
    a = ask(c, 20)
    assert (a.value.definition.series_ticker, a.value.rule) == ("SYNBTC", AVERAGE) and set(asked) == {"SYNBTC"}
    assert ask(c, 5).reason == ("not_yet_available" if other_first else None)
    assert c.rejected == [{"raw_ref": refs["SYNETH"], "ticker": BTC, "reason": "series_mismatch"}]
    assert {d.series_ticker for d in c.definitions.values()} == {"SYNBTC"}


def test_a_misplaced_row_isolates_only_itself_and_does_not_count_as_seeing_the_market():
    t = Tape()
    t.markets(0, known())
    t.markets(100, known("61000", updated_time="2030-01-01T14:50:00Z"), high_row := common(high(kind="greater")), series="SYNHIGH")
    c = table(t.rows)
    assert strike(ask(c, 100)) == "60000" and ask(c, 100, max_age_ns=50 * S).reason == "stale"
    assert ask(c, 100, high_row["ticker"]).ok


def test_a_misplaced_historical_row_is_not_listed_even_for_exploration():
    t = Tape()
    t.markets(0, known(), path="/historical/markets", series="SYNHIGH")
    c = table(t.rows)
    assert c.unproven(ENV, BTC) == () and c.definitions == {} and [r["reason"] for r in c.rejected] == ["series_mismatch"]


def test_a_market_moving_from_the_live_to_the_historical_listing_keeps_what_was_known():
    """跨历史分界迁移：两侧可能重复或都暂时没有，已知定义与可知时刻都不变。"""
    t = Tape()
    t.markets(0, known())
    before = ask(table(t.rows), 500)
    t.markets(100)  # 已离开现行目录，尚未出现在历史目录
    t.markets(200, known(), path="/historical/markets")
    t.markets(300, known())  # 分页间重复
    t.markets(400, known(), path="/historical/markets")
    c = table(t.rows)
    assert [ask(c, at).value for at in (0, 150, 250, 500)] == [before.value] * 4
    assert ask(c, 0).available_at_ns == T0 and len(c.definitions) == 1 and len(c.unproven(ENV, BTC)) == 2 and c.rejected == []


@pytest.mark.parametrize("bad", [{"strike_type": ["greater"]}, {"strike_type": {"a": 1}}], ids=["比较方式为数组", "比较方式为对象"])
def test_a_field_of_the_wrong_kind_stops_only_that_market(bad):
    t = Tape()
    t.markets(0, common(btc()), common(high(kind="greater")) | {"ticker": "SYNBTC-OTHER", "event_ticker": "SYNBTC-OTHER"} | bad, known(ticker="SYNBTC-Z-00", event_ticker=btc()["event_ticker"]))
    t.markets(1, known() | bad, path="/historical/markets")
    c = table(t.rows)
    assert ask(c, 1).ok and ask(c, 1, "SYNBTC-Z-00").ok and ask(c, 1, "SYNBTC-OTHER").reason == "unsupported"


def test_a_frame_with_a_comparison_of_the_wrong_kind_stops_the_market():
    t = Tape()
    t.markets(0, pending())
    t.frame(5, "metadata_updated", strike_type=["greater"])
    assert ask(table(t.rows), 5).reason == "unsupported"


@pytest.mark.parametrize("url", [["x"], {"a": 1}, 1, "", None])
def test_a_series_without_a_readable_terms_address_never_unlocks_its_markets(url):
    t = Tape()
    t.markets(0, known())
    t.page(5, "/series/SYNBTC", series_body("SYNBTC", "Synthetic Index", contract_terms_url=url))
    c = table(t.rows)
    assert ask(c, 0).ok and (ask(c, 5).reason, ask(c, 5).detail) == ("not_yet_available", "terms")


@pytest.mark.parametrize("path", ["/markets", "/historical/markets"])
@pytest.mark.parametrize("asked", ["SYNBTC", "SYNETH", None])
@pytest.mark.parametrize("first", [False, True], ids=["正常行在前", "无前缀行在前"])
def test_a_row_without_a_series_prefix_is_not_attributed_by_the_request(path, asked, first):
    seen = []

    class Fees:
        def fee_as_of(self, env, series, event, *_):
            seen.append((series, event))
            return Answer(reason="not_yet_available")

    t = Tape()
    t.page(-60, "/series/SYNETH", series_body("SYNETH", "Synthetic Index"))
    row = known()
    good, bad = (0, 100) if not first else (100, 0)
    ref = t.markets(bad, known(event_ticker=row["event_ticker"].removeprefix("SYNBTC")), known(ticker=f"{asked}-Z", event_ticker=f"{asked}-Z"), path=path, series=asked)
    t.markets(good, row)
    c = table(t.rows, fees=Fees())
    assert [r for r in c.rejected if r["ticker"] == BTC] == [{"raw_ref": ref, "ticker": BTC, "reason": "series_unproven"}]
    assert ask(c, good).value.definition.series_ticker == "SYNBTC" and c.unproven(ENV, BTC) == ()
    assert {(o["ticker"], o["observed_at_ns"]) for o in c.observations if o["ticker"] == BTC} == {(BTC, T0 + good * S)}
    assert {s for s, e in seen if e == row["event_ticker"]} == {"SYNBTC"} and all(e.partition("-")[0] for _, e in seen)
    if first:
        assert ask(c, 50).reason == "not_yet_available"
    else:
        assert ask(c, 100, max_age_ns=50 * S).reason == "stale"
    beside = ask(c, bad, f"{asked}-Z") if path == "/markets" else c.unproven(ENV, f"{asked}-Z")[0]
    assert beside.evidence_id == ref


def test_a_page_with_text_that_cannot_be_encoded_is_set_aside_whole():
    """统一入口 loads 拒绝含孤立代理项的正文，同页其余行也不取用；此前所知不变，龄期不更新。"""
    t = Tape()
    t.markets(0, known())
    ref = t.markets(100, known("61000", updated_time="2030-01-01T14:50:00Z"), common(btc()) | {"ticker": "SYNBTC-Z", "rules_primary": "BRTI \ud800"})
    c = table(t.rows)
    assert strike(ask(c, 100)) == "60000" and ask(c, 100, max_age_ns=50 * S).reason == "stale"
    assert ask(c, 100, "SYNBTC-Z").reason == "not_yet_available" and [r["raw_ref"] for r in c.rejected] == [ref]


def test_a_mapping_unlocks_only_once_an_event_record_names_the_series():
    """前缀只是命名惯例。事件记录里独立的 series_ticker 收到之后才放行，此前不追溯。"""
    t = Tape(reference=False)
    t.page(-60, "/series/SYNBTC", series_body("SYNBTC", "Synthetic Index"))
    t.terms(-60, "a" * 64)
    t.markets(0, known())
    ref = t.events(10, (btc()["event_ticker"], "SYNBTC"))
    t.events(20, (btc()["event_ticker"], "SYNBTC"))
    c = table(t.rows)
    assert (ask(c, 9).reason, ask(c, 9).detail) == ("not_yet_available", "event_series")
    assert strike(ask(c, 10)) == "60000" and ask(c, 10).evidence_id == ref and ask(c, 25) == ask(c, 10)
    assert ask(c, 100, max_age_ns=95 * S).reason == "stale"  # 事件页不算看到市场


def test_an_event_record_naming_another_series_stops_the_market_for_good():
    t = Tape()
    t.markets(0, known())
    ref = t.events(10, (btc()["event_ticker"], "SYNETH"))
    t.events(20, (btc()["event_ticker"], "SYNBTC"))
    t.markets(30, known(updated_time=FRESH))
    c = table(t.rows)
    assert ask(c, 9).ok and [(ask(c, at).reason, ask(c, at).detail) for at in (10, 20, 30)] == [("conflict", "event_series")] * 3
    assert ask(c, 10).evidence_id == ref


def test_an_event_code_without_a_separator_is_not_enough_on_its_name():
    t = Tape()
    row = known(event_ticker="SYNBTC")
    fingerprint = template(row, series_body("SYNBTC", "Synthetic Index")["series"]).fingerprint
    t.markets(0, row)
    c = table(t.rows, approvals=[approve(fingerprint, AVERAGE)])
    assert (ask(c, 0).reason, ask(c, 0).detail) == ("not_yet_available", "event_series")


@pytest.mark.parametrize("bad", [{"events": [{"event_ticker": "SYNBTC-X"}]}, {"events": {}}, {"events": [1]}, {"events": [{"event_ticker": ["x"], "series_ticker": "SYNBTC"}]}])
def test_a_bad_event_page_is_set_aside_whole(bad):
    t = Tape()
    t.markets(0, known())
    bad = {**bad, "events": [{"event_ticker": btc()["event_ticker"], "series_ticker": "SYNETH"}, *bad["events"]] if isinstance(bad["events"], list) else bad["events"]}
    ref = t.page(5, "/events", {**bad, "cursor": ""})
    c = table(t.rows)
    assert ask(c, 5).ok and [r["raw_ref"] for r in c.rejected] == [ref]


@pytest.mark.parametrize("event", [None, "", ["SYNBTC-X"], 1])
@pytest.mark.parametrize("how", ["新页", "过期页", "历史页"])
def test_a_row_without_a_usable_event_code_stops_only_when_it_is_the_newest_live_page(event, how):
    asked = []

    class Fees:
        def fee_as_of(self, env, series, event, *_):
            asked.append((series, event))
            return Answer(reason="not_yet_available")

    t = Tape()
    t.markets(0, known())
    bad = known(event_ticker=event, updated_time=FRESH if how == "新页" else "2030-01-01T13:00:00Z")
    t.markets(10, bad, path="/historical/markets" if how == "历史页" else "/markets", series="SYNETH")
    c = table(t.rows, fees=Fees())
    assert ask(c, 9).ok and ask(c, 10).reason == ("unsupported" if how == "新页" else None)
    assert set(asked) == {("SYNBTC", btc()["event_ticker"])} and len(c.definitions) == 1


def test_the_contract_carries_the_fee_version_known_when_it_was_observed():
    """费率表与合约表接在一起：观测时刻所知的费率随定义留存，缺费率页时写明原因。"""
    t = Tape()
    t.markets(0, known())
    t.page(5, "/series/SYNBTC", series_body("SYNBTC", "Synthetic Index", fee_type="quadratic", fee_multiplier=1))
    t.markets(10, known())
    t.page(15, "/series/SYNBTC", series_body("SYNBTC", "Synthetic Index", fee_type="quadratic", fee_multiplier=2))
    t.markets(20, known())
    # 这几页只有结算源与费率字段，费率表不需要的字段一并给出，不影响它
    fee_rows = [r for r in t.rows if r["path" if "path" in r else "kind"].startswith("/series/SYNBTC") and "fee_type" in r["raw"]]
    fees = FeeTable(fee_rows)
    c = table(t.rows, fees=fees)
    want = [fees.fee_as_of(ENV, "SYNBTC", btc()["event_ticker"], T0 + at * S, T0 + at * S).value for at in (10, 20)]
    assert [w.multiplier for w in want] == ["1", "2"] and want[0].fee_version_id != want[1].fee_version_id
    assert [ask(c, at).value.definition.fee_version_id for at in (0, 10, 20)] == ["unresolved:not_yet_available", *(w.fee_version_id for w in want)]


OTHER, OTHER_EVENT = "SYNBTC-30JAN011015-15", "SYNBTC-30JAN011015"
NEVER = object()


def created(t, at, msg, seq=1, sid=3, conn="c1"):
    body = {"type": "event_lifecycle", **{k: v for k, v in (("sid", sid), ("seq", seq)) if v is not NEVER}, "msg": msg}
    raw = json.dumps(body)
    return t.add(at, "ws_frame", raw=raw, raw_sha256=str(hash(raw)), connection_instance_id=conn)


def names(event, series="SYNBTC"):
    return {"event_ticker": event, "series_ticker": series}


def second(**kw):
    said = known()["rules_primary"].replace("10:00 AM", "10:15 AM").replace("9:45 AM", "10:00 AM")
    return known(ticker=OTHER, event_ticker=OTHER_EVENT, open_time="2030-01-01T15:00:00Z", close_time="2030-01-01T15:15:00Z", rules_primary=said, **{"updated_time": "2030-01-01T13:00:00Z", **kw})


def unproven_events():
    """两个市场与规则都已就绪，只差事件记录。"""
    t = Tape(reference=False)
    t.page(-60, "/series/SYNBTC", series_body("SYNBTC", "Synthetic Index"))
    t.terms(-60, "a" * 64)
    t.markets(0, known(), second())
    return t


def why(t, at, ticker=BTC):
    a = ask(t, at, ticker)
    return "ok" if a.ok else (a.reason, a.detail)


FIRST_EVENT, FORGED, WAITING = btc()["event_ticker"], ("conflict", "event_series"), ("not_yet_available", "event_series")


@pytest.mark.parametrize("swap", [False, True])
def test_one_frame_key_naming_two_events_proves_neither(swap):
    """两个事件各自所称的系列都对，但同一帧键不可能两者皆真。"""
    t = unproven_events()
    one, two = (OTHER_EVENT, FIRST_EVENT) if swap else (FIRST_EVENT, OTHER_EVENT)
    first = created(t, 5, names(one))
    last = created(t, 10, names(two))
    created(t, 15, names(one))  # 再次收到任一份都不恢复
    created(t, 16, names(two))
    c = table(t.rows)
    early, late = (OTHER, BTC) if swap else (BTC, OTHER)
    assert [why(c, 9, early), why(c, 9, late)] == ["ok", WAITING]  # 过去的答案不变
    assert [why(c, at, k) for at in (10, 20) for k in (BTC, OTHER)] == [FORGED] * 4
    assert (ask(c, 10).evidence_id, ask(c, 10).related_evidence) == (last, (first,))


def test_only_a_catalogue_page_proves_the_event_after_its_frame_was_voided():
    t = unproven_events()
    created(t, 5, names(FIRST_EVENT))
    created(t, 10, names(OTHER_EVENT))
    created(t, 12, names(FIRST_EVENT), seq=2)
    t.events(20, (FIRST_EVENT, "SYNBTC"))
    c = table(t.rows)
    assert [why(c, at) for at in (10, 12, 19, 20)] == [FORGED] * 3 + ["ok"] and why(c, 20, OTHER) == FORGED


def test_an_event_already_proven_by_a_page_survives_a_voided_frame():
    t = unproven_events()
    t.events(1, (FIRST_EVENT, "SYNBTC"))
    created(t, 5, names(FIRST_EVENT))
    created(t, 10, names(OTHER_EVENT, "SYNETH"))
    c = table(t.rows)
    assert [why(c, at) for at in (5, 10)] == ["ok"] * 2 and why(c, 10, OTHER) == FORGED


def test_a_voided_claim_no_longer_contradicts_but_a_standing_one_does():
    for standing in (False, True):
        t = unproven_events()
        t.events(1, (FIRST_EVENT, "SYNBTC"))
        created(t, 5, names(FIRST_EVENT, "SYNETH"))
        if standing:
            created(t, 6, names(FIRST_EVENT, "SYNETH"), seq=2)
        created(t, 10, names(FIRST_EVENT))
        c = table(t.rows)
        assert [why(c, at) for at in (4, 5, 10)] == ["ok", FORGED, FORGED if standing else "ok"]


@pytest.mark.parametrize("apart", [{"sid": 4}, {"conn": "c2"}, {"seq": 2}])
def test_the_same_number_on_another_subscription_is_another_frame(apart):
    t = unproven_events()
    created(t, 5, names(FIRST_EVENT))
    created(t, 10, names(OTHER_EVENT), **apart)
    c = table(t.rows)
    assert [why(c, 10, k) for k in (BTC, OTHER)] == ["ok", "ok"]


def test_a_repeated_event_frame_is_not_a_new_observation():
    t = unproven_events()
    created(t, 5, names(FIRST_EVENT))
    before = table(t.rows)
    created(t, 50, names(FIRST_EVENT))
    after = table(t.rows)
    assert ask(after, 60) == ask(before, 60) and ask(after, 60, max_age_ns=55 * S).reason == "stale"


@pytest.mark.parametrize("missing", [{"sid": NEVER}, {"seq": NEVER}, {"seq": None}, {"seq": "1"}, {"sid": True}, {"sid": 0}, {"seq": 0}, {"seq": -1}])
def test_an_event_frame_without_a_sequence_proves_nothing(missing):
    t = unproven_events()
    ref = created(t, 5, names(FIRST_EVENT), **missing)
    c = table(t.rows)
    assert why(c, 5) == WAITING and [r["raw_ref"] for r in c.rejected] == [ref]


@pytest.mark.parametrize("bad", [{"sid": NEVER}, {"seq": NEVER}, {"sid": 0}, {"seq": -1}, {"seq": "1"}, {"sid": True}])
def test_a_rule_change_that_cannot_be_keyed_is_not_applied_and_stops_the_contract(bad):
    """改期的帧没有合格的键：不采用它的内容，也不能当作没有这回事。停用到更晚的目录页为止。"""
    t = Tape()
    t.markets(0, closing("15:00:00", "14:00:00"))
    ref = close_frame(t, 10, "14:50:00")
    raw = {k: v for k, v in {**json.loads(t.rows[-1]["raw"]), **bad}.items() if v is not NEVER}
    t.rows[-1]["raw"] = raw = json.dumps(raw)
    t.rows[-1]["raw_sha256"] = str(hash(raw))
    t.markets(20, closing("15:00:00", "14:00:00"))
    t.markets(30, closing("14:50:00", "14:00:25"))
    c = table(t.rows)
    a = ask(c, 10)
    assert (a.reason, a.detail, a.related_evidence) == ("conflict", "lifecycle_frame", (ref,)) and ask(c, 20).reason == "conflict"
    assert ask(c, 9).value.definition.close_time_ns == C1500 and ask(c, 30).value.definition.close_time_ns == C1450
    assert [r for r in c.rejected if r["raw_ref"] == ref] == [{"raw_ref": ref, "reason": "unsequenced_frame"}]


def test_a_result_that_cannot_be_keyed_leaves_the_contract_as_it_was():
    t = Tape()
    t.markets(0, known())
    t.frame(10, "determined", seq=0, result="yes", settlement_value="1.0000")
    c = table(t.rows)
    assert ask(c, 20).value == ask(c, 5).value and [r["reason"] for r in c.rejected] == ["unsequenced_frame"]


@pytest.mark.parametrize("bad_first", [False, True])
def test_an_unreadable_frame_on_the_same_key_voids_the_readable_one(bad_first):
    t = unproven_events()
    for at, msg in ((5, {"x": 1}), (10, names(FIRST_EVENT)))[:: 1 if bad_first else -1]:
        created(t, 5 if (at == 5) == bad_first else 10, msg)
    c = table(t.rows)
    assert why(c, 10) == FORGED and why(c, 9) == (WAITING if bad_first else "ok")


@pytest.mark.parametrize("market_first", [False, True])
def test_a_market_frame_and_an_event_frame_on_one_key_void_each_other(market_first):
    t = unproven_events()
    t.events(1, (OTHER_EVENT, "SYNBTC"))
    steps = [lambda at: t.frame(at, "metadata_updated", ticker=OTHER), lambda at: created(t, at, names(FIRST_EVENT))]
    for at, step in zip((5, 10), steps if market_first else steps[::-1], strict=True):
        step(at)
    c = table(t.rows)
    assert why(c, 10) == FORGED and why(c, 10, OTHER) == ("conflict", "lifecycle_frame") and why(c, 4, OTHER) == "ok"


def test_an_event_created_frame_proves_the_series_without_waiting_for_the_next_event_page():
    t = unproven_events()
    bad = created(t, 3, {"event_ticker": FIRST_EVENT}, seq=3)
    ref = created(t, 5, {**names(FIRST_EVENT), "title": "x"}, seq=5)
    c = table(t.rows)
    assert not ask(c, 4).ok and ask(c, 5).ok and ask(c, 5).evidence_id == ref and [r["raw_ref"] for r in c.rejected] == [bad]


# ---- 规则变更的时间线 ----


def at_utc(text):
    return utc_ns(f"2030-01-01T{text}Z")


def closing(close, updated, **kw):
    return known(**{"close_time": f"2030-01-01T{close}Z", "updated_time": f"2030-01-01T{updated}Z", **kw})


def line(rows, field="close_time_ns", **kw):
    """某一字段的各段：(值或原因, 下界, 上界, 精度)。"""
    return [(h.reason or h.value, h.after_ns, h.by_ns, h.precision_ns) for h in table(rows, **kw).history(ENV, BTC) if h.field == field]


def close_frame(t, at, close, **kw):
    return t.frame(at, "close_date_updated", close_ts=at_utc(close) // S, **kw)


def strike_frame(t, at, value, **kw):
    return t.frame(at, "metadata_updated", floor_strike=value, strike_type="greater_or_equal", **kw)


MISSING = object()
C1500, C1450, C1455, U13, MS = at_utc("15:00:00"), at_utc("14:50:00"), at_utc("14:55:00"), at_utc("13:00:00"), 10**6


def test_each_change_lies_between_the_last_sight_of_the_old_value_and_the_first_of_the_new():
    t = Tape()
    a = t.markets(0, closing("15:00:00", "13:00:00"))
    t.markets(60, closing("15:00:00", "14:00:30.5"))
    b = close_frame(t, 200, "14:50:00", sent=100)
    t.markets(300, closing("14:50:00", "14:01:45"))
    d = t.markets(400, closing("14:55:00", "14:06:00.123456"))
    assert line(t.rows) == [(C1500, None, U13, S), (C1450, at_utc("14:00:30.5"), T0 + 100 * S, MS), (C1455, at_utc("14:01:45"), at_utc("14:06:00.123456"), 1000)]
    c = table(t.rows)
    assert [(h.evidence_id, h.known_at_ns) for h in c.history(ENV, BTC) if h.field == "close_time_ns"] == [(a, T0), (b, T0 + 200 * S), (d, T0 + 400 * S)]
    assert {h.field for h in c.history(ENV, BTC)} >= {"open_time_ns", "price_ranges", "floor_strike", "rules_primary"} and c.history(ENV, "other") == c.history("prod", BTC) == ()


@pytest.mark.parametrize("swap", [False, True])
def test_fields_changed_by_different_frames_keep_their_own_times_whatever_the_order_received(swap):
    """行权价在 30 秒改，收盘在 40 秒改，倒序收到：不得让收盘改动显得在 30 秒已生效。"""
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    steps = [lambda at: strike_frame(t, at, 60007.0, sent=30, seq=1), lambda at: close_frame(t, at, "14:50:00", sent=40, seq=2)]
    for n, step in enumerate(steps[::-1] if swap else steps):
        step(50 + n)
    assert line(t.rows) == [(C1500, None, U13, S), (C1450, U13, T0 + 40 * S, MS)]
    assert line(t.rows, "floor_strike") == [("60000", None, U13, S), ("60007", U13, T0 + 30 * S, MS)]


@pytest.mark.parametrize("page_first", [False, True])
def test_a_page_older_than_a_frame_speaks_only_for_its_own_fields(page_first):
    """35 秒的目录页改了行权价，仍是旧收盘；40 秒的帧改收盘。目录页把收盘变更的下界推到 35 秒，不为新收盘作证。"""
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    page = lambda at: t.markets(at, closing("15:00:00", "14:00:35", floor_strike=Decimal("60007")))  # noqa: E731
    if page_first:
        page(50)
        close_frame(t, 51, "14:50:00", sent=40)
    else:
        close_frame(t, 50, "14:50:00", sent=40)
        page(51)
    assert line(t.rows) == [(C1500, None, U13, S), (C1450, T0 + 35 * S, T0 + 40 * S, MS)]
    assert line(t.rows, "floor_strike")[1:] == [("60007", U13, T0 + 35 * S, S)]


def test_a_value_overwritten_before_it_was_received_still_has_its_place():
    """迟到而已被更新内容覆盖的帧与目录页，不改变当前定义，但说明交易所一侧曾有这一段。"""
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    t.markets(100, closing("14:55:00", "14:01:00"))
    close_frame(t, 110, "14:50:00", sent=30)
    t.markets(120, closing("14:40:00", "14:00:10"))
    want = [(C1500, None, U13, S), (at_utc("14:40:00"), U13, T0 + 10 * S, S), (C1450, T0 + 10 * S, T0 + 30 * S, MS), (C1455, T0 + 30 * S, T0 + 60 * S, S)]
    assert line(t.rows) == want and ask(table(t.rows), 200).value.definition.close_time_ns == C1455


def test_a_value_that_returns_is_a_new_change():
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    close_frame(t, 20, "14:50:00", seq=1)
    close_frame(t, 40, "15:00:00", seq=2)
    assert line(t.rows)[1:] == [(C1450, U13, T0 + 20 * S, MS), (C1500, T0 + 20 * S, T0 + 40 * S, MS)]


@pytest.mark.parametrize(("second", "clear"), [(20, False), (20.001, True)])
def test_two_values_inside_one_unit_of_precision_cannot_be_ordered(second, clear):
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    close_frame(t, 21, "14:50:00", sent=20, seq=1)
    close_frame(t, 22, "14:55:00", sent=second, seq=2)
    t.markets(60, closing("14:55:00", "14:00:50"))
    got = line(t.rows)[1:]
    assert got == ([(C1450, U13, T0 + 20 * S, MS), (C1455, T0 + 20 * S, T0 + 20_001 * MS, MS)] if clear else [("conflict", U13, None, None), (C1455, None, T0 + 50 * S, S)])


def test_a_page_and_a_frame_inside_one_second_cannot_be_ordered_when_the_page_gives_whole_seconds():
    t = Tape()
    t.markets(0, closing("15:00:00", "14:00:20"))
    close_frame(t, 21, "14:50:00", sent=20.5)
    assert line(t.rows) == [("conflict", None, None, None)]
    t.markets(60, closing("14:50:00", "14:00:50"))
    assert line(t.rows)[1:] == [(C1450, None, T0 + 50 * S, S)]


@pytest.mark.parametrize("how", ["page", "frame"])
def test_a_value_without_a_source_time_is_undated_and_never_borrows_the_received_time(how):
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    if how == "page":
        t.rows.pop()
        t.markets(0, closing("14:50:00", "13:00:00", updated_time=None))
        t.markets(5, closing("15:00:00", "13:00:00"))
    else:
        raw = json.dumps({"type": "market_lifecycle_v2", "sid": 3, "seq": 1, "msg": {"market_ticker": BTC, "event_type": "close_date_updated", "close_ts": C1450 // S}})
        t.add(10, "ws_frame", raw=raw, raw_sha256="x", connection_instance_id="c1")
    assert line(t.rows) == [("undated", None, None, None), (C1500, None, U13, S)]


def test_an_undated_repeat_of_the_only_value_is_no_change():
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    t.markets(5, closing("15:00:00", "13:00:00", updated_time="x"))
    assert line(t.rows) == [(C1500, None, U13, S)]


@pytest.mark.parametrize("swap", [False, True])
def test_a_disputed_frame_leaves_a_gap_until_a_later_undisputed_value(swap):
    """争议双方都不作证，从较早一方起该市场各字段都未知。"""
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    for n, (close, sent) in enumerate([("14:50:00", 20), ("14:40:00", 30)][:: -1 if swap else 1]):
        close_frame(t, 100 + n, close, sent=sent)
    t.markets(110, closing("15:00:00", "14:00:25"))  # 夹在争议之间，不能解除
    t.markets(120, closing("15:00:00", "14:00:50"))
    want = [(C1500, None, U13, S), ("conflict", U13, None, None), (C1500, None, T0 + 50 * S, S)]
    assert line(t.rows) == want and [x[0] for x in line(t.rows, "floor_strike")] == ["60000", "conflict", "60000"]


def test_a_dispute_with_an_undated_side_cannot_be_placed():
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    close_frame(t, 20, "14:50:00")
    raw = json.dumps({"type": "market_lifecycle_v2", "sid": 3, "seq": 1, "msg": {"market_ticker": BTC, "event_type": "close_date_updated", "close_ts": 1}})
    t.add(30, "ws_frame", raw=raw, raw_sha256="x", connection_instance_id="c1")
    assert [x[0] for x in line(t.rows)][0] == "undated" and C1450 not in [x[0] for x in line(t.rows)]


def test_two_pages_of_the_same_moment_with_different_definitions_leave_a_gap():
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    t.markets(10, closing("14:50:00", "14:00:05"))
    t.markets(20, closing("14:55:00", "14:00:05"))
    t.markets(30, closing("14:55:00", "14:00:29"))
    assert line(t.rows)[1:] == [("conflict", U13, None, None), (C1455, None, T0 + 29 * S, S)]


@pytest.mark.parametrize("known_rule", [False, True])
def test_changes_while_the_contract_is_not_usable_are_all_kept(known_rule):
    """条款未到、映射未批时判定不变，市场字段的变更照样逐次列出。"""
    t = Tape(reference=known_rule)
    t.markets(0, closing("15:00:00", "13:00:00"))
    close_frame(t, 20, "14:50:00", seq=1)
    close_frame(t, 40, "14:55:00", seq=2)
    if not known_rule:
        t.reference(60)
    rows, kw = t.rows, {"approvals": []} if known_rule else {}
    assert [ask(table(rows, **kw), at).reason for at in (1, 21, 41)] == ["needs_mapping" if known_rule else "not_yet_available"] * 3
    assert [x[0] for x in line(rows, **kw)] == [C1500, C1450, C1455]


def test_an_unreadable_value_is_unsupported_not_the_old_one():
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    t.markets(10, closing("15:00:00", "14:00:05", price_ranges=None))
    t.frame(20, "close_date_updated", close_ts="x")
    assert [x[0] for x in line(t.rows, "price_ranges")] == [(PriceRange(0, 1000, 10), PriceRange(1000, 10000, 100)), "unsupported"]
    assert line(t.rows)[-1] == ("unsupported", T0 + 5 * S, T0 + 20 * S, MS)


@pytest.mark.parametrize(("field", "bad"), [
    *[(f, b) for f in ("open_time", "close_time", "latest_expiration_time") for b in (None, 1, "", "x", [], MISSING)],
    *[("can_close_early", b) for b in (None, 1, "true", MISSING)], *[("price_ranges", b) for b in (None, [], {}, "x", MISSING)],
    *[(f, b) for f in ("exchange_index", "settlement_timer_seconds") for b in (None, True, "1", -1, 1.5, MISSING)],
    *[("event_ticker", b) for b in (None, "", 1, MISSING)], *[("market_type", b) for b in (None, "", "new", [], MISSING)],
    *[("strike_type", b) for b in ("new", "custom", [], {}, False, 0)], *[(f, b) for f in ("floor_strike", "cap_strike") for b in ("60000", "", True, False, [], {})],
    *[("rules_primary", b) for b in (None, "", {}, 17, MISSING)], *[("rules_secondary", b) for b in (None, {}, 17, [], MISSING)], *[("early_close_condition", b) for b in ([], {}, 0, False)],
])  # fmt: skip
def test_a_value_outside_the_rules_of_its_field_is_unsupported_from_when_the_source_gives_it(field, bad):
    """每个字段逐一列出不合规的取值。读不出的不沿用旧值，也不算空值。"""
    t = Tape()
    row = closing("15:00:00", "14:00:05", **{field: bad})
    if bad is MISSING:
        del row[field]
    t.markets(0, closing("15:00:00", "13:00:00"))
    t.markets(10, row)
    got = [(h.value, h.reason, h.after_ns, h.by_ns) for h in table(t.rows).history(ENV, BTC) if h.field.removesuffix("_ns") == field]
    assert len(got) == 2 and got[0][1] is None and got[1] == (None, "unsupported", U13, T0 + 5 * S)


@pytest.mark.parametrize("field", ["strike_type", "floor_strike", "cap_strike", "early_close_condition"])
def test_fields_the_source_may_omit_read_the_same_whether_missing_or_null(field):
    """官方接口把这几项的空值省去不写，所以缺字段与 null 都是合法空值，且是同一个值。"""
    t = Tape()
    row = closing("15:00:00", "13:00:00", cap_strike=Decimal("70000"), early_close_condition="text")
    t.markets(0, row)
    t.markets(10, {**row, field: None, "updated_time": "2030-01-01T14:00:05Z"})
    t.markets(20, {k: v for k, v in {**row, "updated_time": "2030-01-01T14:00:15Z"}.items() if k != field})
    first, second = [(h.value, h.reason) for h in table(t.rows).history(ENV, BTC) if h.field == field]
    assert first[0] is not None and second == (None, None)


def test_a_rule_text_may_be_empty_only_where_the_source_allows_it():
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00", rules_secondary="", early_close_condition=""))
    got = {h.field: (h.value, h.reason) for h in table(t.rows).history(ENV, BTC)}
    assert got["rules_secondary"] == ("", None) and got["early_close_condition"] == (None, None)


def test_a_number_written_differently_is_the_same_value():
    t = Tape()
    for n, text in enumerate(("60000", "60000.0", "60000.00", "6E4")):
        raw = json.dumps({"markets": [closing("15:00:00", f"13:00:0{n}", floor_strike=-1)], "cursor": ""}).replace('"floor_strike": -1', f'"floor_strike": {text}')
        t.add(n, "rest_page", path="/markets", params={"series_ticker": "SYNBTC"}, raw=raw)
    assert line(t.rows, "floor_strike") == [("60000", None, U13, S)]


def test_a_conflict_names_every_piece_of_evidence():
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    a, b = close_frame(t, 21, "14:50:00", sent=20, seq=1), close_frame(t, 22, "14:55:00", sent=20, seq=2)
    t.markets(25, closing("14:55:00", "14:00:25"))
    c, d = close_frame(t, 31, "14:50:00", sent=30, seq=3), close_frame(t, 32, "14:55:00", sent=30, seq=3)
    got = [(h.evidence_id, set(h.related_evidence)) for h in table(t.rows).history(ENV, BTC) if h.field == "close_time_ns" and h.reason == "conflict"]
    assert got == [(a, {b}), (c, {d})]
    t.rows = [r for r in t.rows if r["received_at_ns"] != T0 + 25 * S]  # 两段争议之间没有可信的值，并成一段
    got = [(h.evidence_id, set(h.related_evidence)) for h in table(t.rows).history(ENV, BTC) if h.field == "close_time_ns" and h.reason == "conflict"]
    assert got == [(a, {b, c, d})]


def reorder(rows, order, first):
    """证据的内容与引用不变，只调换实际收到的次序。"""
    return rows[:first] + [{**rows[first + k], "received_at_ns": T0 + (40 + n) * S, "ingest_seq": first + n} for n, k in enumerate(order)]


def shape(rows):
    """收到次序之外的全部内容：各段的取值、界与所涉证据。"""
    return [(h.field, h.value, h.reason, h.after_ns, h.by_ns, h.precision_ns, {h.evidence_id, *h.related_evidence}) for h in table(rows).history(ENV, BTC)]


def same_moment_pages():
    """A、B 同在 10 秒而收盘不同，C 在 30 秒，价格网格等全都相同。"""
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    first = len(t.rows)
    return t, first, [t.markets(40, closing(c, u)) for c, u in (("14:50:00", "14:00:10"), ("14:55:00", "14:00:10"), ("14:55:00", "14:00:30"))]


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_pages_of_one_moment_void_each_other_whatever_arrives_between_them(order):
    t, first, (a, b, c) = same_moment_pages()
    rows = reorder(t.rows, order, first)
    got = shape(rows)
    assert got == shape(t.rows) and {f for f, *_ in got} == {h.field for h in table(t.rows[:first]).history(ENV, BTC)}
    for field in {f for f, *_ in got}:
        _, gap, back = [x[2:] for x in got if x[0] == field]
        assert gap == ("conflict", U13, None, None, {a, b}) and back == (None, None, T0 + 30 * S, S, {c})


@pytest.mark.parametrize("order", list(itertools.permutations(range(4))))
def test_a_page_sent_again_is_neither_a_contradiction_nor_new_evidence(order):
    """重送的 A 与 A 是同一份，引用一并留下。没有 B 时，重送多少次都不算矛盾。"""
    t, first, (a, b, _) = same_moment_pages()
    again = t.markets(41, closing("14:50:00", "14:00:10"))
    got = shape(reorder(t.rows, order, first))
    assert got == shape(t.rows) and all(x[6] == {a, again, b} for x in got if x[2] == "conflict")
    alone = [r for r in reorder(t.rows, order, first) if r["raw_ref"] != b]
    assert all(x[2] is None for x in shape(alone)) and [x[0] for x in line(alone)] == [C1500, C1450, C1455]


@pytest.mark.parametrize("swap", [False, True])
def test_rows_repeated_inside_one_page_are_each_kept_by_their_source_time(swap):
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    rows = [closing("14:50:00", "14:00:10"), closing("14:55:00", "14:00:30")]
    t.markets(40, *rows[:: -1 if swap else 1])
    assert line(t.rows) == [(C1500, None, U13, S), (C1450, U13, T0 + 10 * S, S), (C1455, T0 + 10 * S, T0 + 30 * S, S)]
    both = t.markets(50, *[closing(c, "14:00:40") for c in ("14:50:00", "14:55:00")][:: -1 if swap else 1])
    assert [x for x in shape(t.rows) if x[0] == "price_ranges"][-1][2:] == ("conflict", T0 + 30 * S, None, None, {both})


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_three_versions_of_one_frame_void_every_market_they_name(order):
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"), closing("15:00:00", "13:00:00", ticker="SYNBTC-OTHER"))
    first = len(t.rows)
    refs = {close_frame(t, 40, c, sent=n, ticker=k) for c, n, k in (("14:50:00", 10, BTC), ("14:55:00", 20, "SYNBTC-OTHER"), ("14:40:00", 30, BTC))}
    c = table(reorder(t.rows, order, first))
    for ticker in (BTC, "SYNBTC-OTHER"):
        got = [(h.reason, h.after_ns, {h.evidence_id, *h.related_evidence}) for h in c.history(ENV, ticker) if h.field == "price_ranges"]
        assert got[1:] == [("conflict", U13, refs)]


@pytest.mark.parametrize("how", ["page", "frame"])
def test_a_flood_of_versions_and_repeats_keeps_one_gap_and_every_reference(how):
    """同一出处 300 份异文，各重送一次：区间、证据集合与当前答复同只有两份时一样。"""
    send = lambda t, n: (  # noqa: E731
        t.markets(40, closing("14:50:00", "14:00:10", custom_strike={"n": [n]})) if how == "page" else close_frame(t, 40, "14:50:00", sent=10, note=n)
    )
    def run(count):  # noqa: E306
        t = Tape()
        t.markets(0, closing("15:00:00", "13:00:00"))
        refs = {send(t, n) for _ in range(2) for n in range(count)}
        c = table(t.rows)
        got = [h for h in c.history(ENV, BTC) if h.reason]
        assert all({h.evidence_id, *h.related_evidence} == refs and len(h.related_evidence) == len(refs) - 1 for h in got)
        assert {(h.field, h.reason) for h in got} == {(h.field, "conflict") for h in table(t.rows[:5]).history(ENV, BTC)} and len(got) == len(contracts.FIELDS)
        return [(h.field, h.reason, h.after_ns, h.by_ns) for h in got], ask(c, 50).reason, ask(c, 39).value

    assert run(300) == run(2) and run(2)[1] == "conflict"


def test_finding_a_version_does_not_compare_it_with_every_other():
    compared = []

    class Text(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            compared.append(1)
            return str.__eq__(self, other)

    source = contracts._Source()
    for n in range(1000):
        source.add({"rules_primary": Text(f"v{n}")}, contracts._Claim(None, None, n, str(n)))
    source.add({"rules_primary": Text("v7")}, contracts._Claim(None, None, 1000, "again"))
    assert len(compared) < 100 and len(source.claims()[0].others) == 1001


def nested(levels):
    """对象与数组交替，共 levels 层。"""
    return "".join('{"a":' if n % 2 else "[" for n in range(levels)) + "1" + "".join("}" if n % 2 else "]" for n in reversed(range(levels)))


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize(("levels", "kept"), [(DEEPEST - 3, True), (DEEPEST - 2, False), (5000, False)])
def test_a_deeply_nested_row_neither_stops_the_build_nor_is_half_used(levels, kept, live):
    """整页、市场数组与该行各占一层。界内照常留证，界外整页拒绝并留下引用。都不得影响当前定义与之后的市场。"""
    t = Tape()
    other = closing("15:00:00", "13:00:00", ticker="SYNBTC-OTHER")
    a = t.markets(0, closing("15:00:00", "13:00:00"))
    for n in range(2):  # 较早的来源时刻，且同一时刻两份只有深处不同
        raw = json.dumps({"markets": [closing("14:50:00", "12:00:00", custom_strike="DEEP")], "cursor": ""}, default=float).replace('"DEEP"', nested(levels).replace("1", str(n)))
        deep = t.add(10 + n, "rest_page", path="/markets" if live else "/historical/markets", params={"series_ticker": "SYNBTC"}, raw=raw)
    t.markets(20, other)
    c = table(t.rows)
    assert ask(c, 30).value.definition.close_time_ns == C1500 and ask(c, 30).evidence_id == a and ask(c, 30, "SYNBTC-OTHER").ok
    assert [x["reason"] for x in c.rejected if x["raw_ref"] == deep] == ((["superseded"] if live else []) if kept else [f"嵌套超过 {DEEPEST} 层"])
    assert [x[0] for x in line(t.rows)] == (["conflict", C1500] if kept and live else [C1500])
    bad = []
    definitions, _ = merge_markets(t.rows, bad)
    assert len(bad) == (0 if kept else 2) and {k[1] for k in definitions} == {BTC, "SYNBTC-OTHER"}


@pytest.mark.parametrize("levels", [DEEPEST - 2, DEEPEST - 1, 5000])
def test_a_deeply_nested_frame_or_reference_page_does_not_stop_the_build(levels):
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    body = {"type": "market_lifecycle_v2", "sid": 3, "seq": 1, "sending_ts_ms": (T0 + 10 * S) // MS, "msg": {"market_ticker": BTC, "event_type": "determined", "x": "DEEP"}}
    for n, kind in enumerate(("market_lifecycle_v2", "event_lifecycle")):
        raw = json.dumps({**body, "type": kind, "seq": n}).replace('"DEEP"', nested(levels))
        t.add(10, "ws_frame", raw=raw, raw_sha256=str(n), connection_instance_id="c1")
    t.add(11, "rest_page", path="/series/SYNBTC", params={}, raw=json.dumps({"series": {**series_body("SYNBTC", "Synthetic Index")["series"], "settlement_sources": "DEEP"}}).replace('"DEEP"', nested(levels)))
    t.markets(20, closing("15:00:00", "13:00:00", ticker="SYNBTC-OTHER"))
    assert table(t.rows)._markets.keys() == {(ENV, BTC), (ENV, "SYNBTC-OTHER")}
    SettlementTable(t.rows)


def test_history_ignores_notation_labels_historical_rows_and_input_order():
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    t.markets(10, closing("15:00:00.000", "13:30:00", status="closed", title="x"))
    t.markets(15, closing("14:30:00", "14:00:12"), path="/historical/markets")
    close_frame(t, 20, "14:50:00", sent=18)
    close_frame(t, 21, "14:50:00", sent=18)  # 重复送达
    want = table(t.rows).history(ENV, BTC)
    assert line(t.rows) == [(C1500, None, U13, S), (C1450, at_utc("13:30:00"), T0 + 18 * S, MS)]
    rows = t.rows[:]
    random.Random(1).shuffle(rows)
    assert table(rows).history(ENV, BTC) == want
