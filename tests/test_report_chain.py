"""回放、撮合、账本、订单管理与研究评估的正式输出直接进看板。数据为合成，金额取自 docs/replay-and-ledger.md 的手算样例 F1。"""

import copy
from dataclasses import replace

import pytest
from oms_fakes import intent as order
from replay_stubs import ENV, MS, visible_books
from test_oms import World, rest
from test_oms_ledger import ACCEPTED, HALTED, RESTS, chain_intent, deliver, ends, market, reopened
from test_oms_ledger import make as make  # 夹具
from test_oms_ledger import run as oms_run
from test_research_flow import D, Fixed, world

from kqr.book.types import Book as Depth
from kqr.core.canonical import sha256
from kqr.ledger.book import Book as Ledger
from kqr.ledger.book import BookFailed
from kqr.ledger.types import CancelRequested, CashMove, Determination, FeeTerms, Fill, FillBooking, Intent, MarketRef, OrderClosed, Reserve, SettlementPaid
from kqr.models.interface import ModelCard
from kqr.oms import engine as oms_engine
from kqr.oms.replay_account import ReplayAccount
from kqr.replay.api import Event, GateResult, Kind, LatencyModel, Report, Submission, Tier, TiePolicy
from kqr.replay.baselines import FixedIntents, NeverTrade
from kqr.replay.engine import ReplayConfig, lines, replay, tie_sensitivity
from kqr.report.__main__ import render
from kqr.report.adapt import OMS_STATES, _Evidence, _oms_alerts, _state, account_section, blind, evaluation, model_section, replay_section
from kqr.report.alerts import declared, from_account
from kqr.report.attribution import attribute
from kqr.report.inputs import ALERT_KINDS, SCENARIOS
from kqr.research import experiment
from kqr.research.experiment import Resampling
from kqr.research.forecast import compare, evaluate, score
from kqr.research.verdict import Verdict
from kqr.sim import evidence
from kqr.sim.evidence import Grade, Interval
from kqr.sim.taker import FillModel, PriceGrid
from kqr.sim.venue import MarketRules, SimVenue

T = "KXSYN-A"
FEE = FeeTerms("fee-1", "0.07", "0", 0, None, "scenario")
CASH = 100_000_000


class Desk:
    """最薄的账户接入：预留即批准。reduce 为真时批准一半，用于核对缩量。"""

    def __init__(self, reduce=False, environment=ENV):
        self.ledger, self.config, self.reduce, self.environment = Ledger(environment, 100, False), {"cash_e6": CASH}, reduce, environment
        self.ledger.apply(CashMove(environment, "deposit", "external_flow", 0, CASH, "synthetic"), 0)

    def view(self, now_ns):
        return None

    def on_intents(self, intents, now_ns):
        ok, no = [], []
        for i in intents:
            if isinstance(i, CancelRequested):
                self.ledger.apply(i, now_ns)
                ok.append(Submission(f"cancel:{i.intent_id}", (ENV, T), i))
                continue
            if self.reduce:
                i = replace(i, count_e2=i.count_e2 // 2)
            r = self.ledger.apply(Reserve(i, (FEE,), False, i.intent_id), now_ns)
            ok.append(Submission(f"request:{i.intent_id}", (ENV, T), i)) if r.status == "applied" else no.append((i.intent_id, r.reason))
        return GateResult(tuple(ok), tuple(no))

    def on_report(self, report, now_ns):
        fact = FillBooking(report.body, FEE) if isinstance(report.body, Fill) else report.body
        if isinstance(fact, (FillBooking, OrderClosed)):
            self.ledger.apply(fact, now_ns)

    def on_account_event(self, event, now_ns):
        self.ledger.apply(event.payload, now_ns)


class Deaf(Desk):
    """收不到终态回报。"""

    def on_report(self, report, now_ns):
        if not isinstance(report.body, OrderClosed):
            super().on_report(report, now_ns)


class Stops(Desk):
    """账户自行撤单：first 起每次核对都撤一次，编号各不相同，至多 times 次。"""

    def __init__(self, first, times, environment=ENV):
        super().__init__(environment=environment)
        self.first, self.times, self.sent = first * MS, times, 0

    def on_clock(self, now_ns):
        if now_ns < self.first or self.sent == self.times or self.ledger.order("i1") is None:
            return GateResult()
        self.sent += 1
        body = CancelRequested(self.environment, "i1", "stop")
        self.ledger.apply(body, now_ns)
        return GateResult((Submission(f"stop:{self.sent}", (ENV, T), body),))


class DropsFills(Desk):
    def on_report(self, report, now_ns):
        if not isinstance(report.body, Fill):
            super().on_report(report, now_ns)


def event(seq, ms, kind, payload=None, stream="book"):
    return Event(stream, seq, kind, (ENV, T), ms * MS, MS, (ms + 50) * MS, Tier.V1, f"{stream}:{seq}", payload)


def depth(*asks, bids=((5000, 1000),)):
    return Depth(bids, asks, 0, 0, None, "snap", "lane")


BOOK = event(1, 100, Kind.BOOK, depth((5400, 200), (5600, 300)))


def outcome(revision, value, ms, pay_ms=None):
    out = [event(2 * revision + 1, ms, Kind.RESULT, Determination(ENV, T, revision, value, ms * MS, f"r{revision}"), "life")]
    return out + ([event(2 * revision + 2, pay_ms, Kind.FUNDS_AVAILABLE, SettlementPaid(ENV, T, revision, pay_ms * MS, f"p{revision}"), "life")] if pay_ms else [])


def intent(name="i1", count=400, limit=5500, side="yes", **patch):
    ref = MarketRef(T, "KXSYN", "KXSYN", 0, 1, "binary_1usd")
    return replace(Intent(ENV, name, "fixed", ref, side, limit, count, "ioc", 1000 * MS, 2000 * MS, ("synthetic",), None), **patch)


def run(events, *intents, later=None, gtc="reject", account=None, policy=TiePolicy.ADVERSE_FIRST, grade=Grade.C, model=FillModel(), jitter=0, seed=1):
    cfg = ReplayConfig(ENV, 1000 * MS, 9000 * MS, 1000 * MS, LatencyModel(10 * MS, 40 * MS, 30 * MS, jitter_ns=jitter * MS), policy, seed, {}, {"book": "0" * 64}, "test")
    strategy = FixedIntents({1000 * MS: intents, **(later or {})}, cfg.decision_times()) if intents else NeverTrade()
    desk = account or Desk()
    rules = MarketRules(PriceGrid(((0, 10_000, 100),)), 1, 0, 5000 * MS)
    venue = SimVenue(data_environment=ENV, rules=lambda *_: rules, grade=lambda *_: grade, gtc=gtc, model=model)
    return replay(cfg, events, {"book": visible_books(events)}, strategy, venue, desk), desk.ledger, venue


def section(events, *intents, quotes=None, extra=None, **kw):
    r, ledger, venue = run(events, *intents, **kw)
    ledger.audit()
    s = account_section(ledger, venue.records(), r.trace, run_id="chain", end_ns=9000 * MS, quotes=quotes, **(extra or {}))
    a = attribute(s)
    assert [c for c in a["checks"] if c["status"] == "fail"] == [] and a["total"]["residual_half"] == 0
    assert a["total"]["net_half"] == 2 * ledger.net_pnl_e6()
    page = render(sections={"account": s})["account.html"]
    e, last = ledger.equity(quotes or {}), s["equity"][-1]
    assert (last["equity_low_e6"], last["equity_high_e6"]) == e
    return s, a, page


# ---- 账户 ----


def test_the_hand_calculated_sample_reconciles_to_the_cent():
    s, a, page = section([BOOK, *outcome(0, 10_000, 6000, 7000)], intent())
    assert a["total"]["net_half"] == 2 * 885_200 and "0.8852" in page
    (o,), (f,) = s["orders"], s["fills"]
    assert (o["state"], o["unfilled_reason"], o["grade"]) == ("canceled", "ioc_remainder", "C")
    assert (o["decision_quote"]["at_ns"], o["arrival_quote"]["yes_ask_e4"]) == (1000 * MS, 5400)
    assert (f["order_id"], f["qty_e2"], f["yes_price_e4"], f["level_yes_price_e4"]) == ("i1", 200, 5400, 5400)
    assert "account_precision_unverified" in s["certification_issues"]


def test_outcome_corrected_twice_ends_on_the_last_version():
    """公布、到账、改判、到账、再改判、到账。每一版都冲销重记，归因只认最后一版。"""
    events = [BOOK, *outcome(0, 10_000, 5500, 6000), *outcome(1, 0, 6500, 7000), *outcome(2, 10_000, 7500, 8000)]
    s, a, _ = section(events, intent())
    assert [e["cause_type"] for e in s["entries"]].count("correction") == 2
    assert [x["supersedes"] for x in s["settlements"]] == [None, f"{T}#0", f"{T}#1"]
    assert a["total"]["net_half"] == 2 * 885_200 and {p["settlement_id"] for p in a["pieces"]} == {f"{T}#2"}


@pytest.mark.parametrize("paid", [(False, True), (True, False)])
def test_correction_with_only_one_version_paid_follows_the_ledger(paid):
    """改判先于首次到账，或改判后尚未到账：以账本已入账的版本为准。"""
    events = [BOOK, *outcome(0, 10_000, 5500, 6000 if paid[0] else None), *outcome(1, 0, 6500, 7000 if paid[1] else None)]
    _, a, _ = section(events, intent())
    assert a["total"]["net_half"] == 2 * (885_200 if paid[0] else -1_114_800)


def test_reports_delivered_out_of_order_give_the_same_input():
    book = event(1, 100, Kind.BOOK, depth((5400, 100), (5500, 100), (5600, 300)))
    events = [book, *outcome(0, 10_000, 6000, 7000)]
    want, orders = section(events, intent())[0], set()
    for seed in range(12):
        s, _, _ = section(events, intent(), jitter=20, seed=seed)
        key = lambda s: sorted((f["yes_price_e4"], f["level_yes_price_e4"], f["qty_e2"], f["trade_fee_e6"], f["rounding_e6"], f["rebate_e6"]) for f in s["fills"])  # noqa: E731
        assert key(s) == key(want) and [o["state"] for o in s["orders"]] == ["canceled"]
        orders.add(tuple(e["cause_id"] for e in s["entries"] if e["cause_type"] == "fill"))
    assert len(orders) > 1  # 确有后一档先送达的情形


def test_worse_price_scenario_is_a_stress_item_not_slippage():
    s, a, _ = section([BOOK, *outcome(0, 10_000, 6000, 7000)], intent(), model=FillModel(adverse_ticks=1), extra={"scenario": "worse_one_tick"})
    assert (s["fills"][0]["level_yes_price_e4"], s["fills"][0]["yes_price_e4"]) == (5400, 5500)
    assert a["total"]["items_half"]["stress"] == -2 * 100 * 200 and a["total"]["items_half"]["slippage"] == 0


def test_closing_by_buying_the_other_side_is_an_early_exit():
    events = [BOOK, event(2, 2500, Kind.BOOK, depth((6200, 300), bids=((6000, 300),)))]
    sell = intent("i2", 200, 5900, "no", decided_at_ns=3000 * MS, valid_until_ns=4000 * MS)
    s, a, _ = section(events, intent(), later={3000 * MS: (sell,)})
    assert s["positions"] == [] and a["total"]["items_half"]["early_exit"] == (6100 - 5200) * 200 * 2


@pytest.mark.parametrize("quoted", [False, True])
def test_open_position_value_is_what_the_ledger_says(quoted):
    quotes = {T: (((5000, 50),), FEE)} if quoted else {}
    s, _, _ = section([BOOK], intent(), quotes=quotes)
    (p,), last = s["positions"], s["equity"][-1]
    cash = last["cash_available_e6"] + last["cash_reserved_e6"]
    assert (cash + p["value_low_e6"], cash + p["value_high_e6"]) == (last["equity_low_e6"], last["equity_high_e6"])
    assert (p["value_low_e6"] > 0) == quoted and p["cost_e6"] == 1_080_000


def test_known_but_unpaid_result_values_the_position_exactly():
    s, _, _ = section([BOOK, *outcome(0, 10_000, 6000)], intent())
    (p,) = s["positions"]
    assert p["value_low_e6"] == p["value_high_e6"] == 2_000_000 and s["settlements"][0]["paid_at_ns"] is None


@pytest.mark.parametrize("last_ms, cancel, reason, source, ended_ms", [
    (9500, True, "user", "venue_record", 3050), (9500, False, "market_closed", "venue_record", 5000), (4900, False, "expired", "venue_record", 4900),
])  # fmt: skip
def test_resting_order_ends_by_cancel_close_or_expiry(last_ms, cancel, reason, source, ended_ms):
    """挂单到期与收盘由回放按时终结，不必等下一条行情，所以完整回放结束时没有仍在挂的单。"""
    later = {3000 * MS: (CancelRequested(ENV, "i1", "user"),)} if cancel else None
    s, _, page = section([BOOK], intent(tif="gtc", valid_until_ns=last_ms * MS), later=later, gtc="rest")
    (o,) = s["orders"]
    assert (o["state"], o["unfilled_reason"], o["unfilled_reason_source"], o["arrived_at_ns"]) == ("canceled", reason, source, 1050 * MS)
    released = max(e["at_ns"] for e in s["entries"] if e["cause_type"] == "release")
    assert ended_ms + 30 <= released / MS <= ended_ms + 31 and s["equity"][-1]["cash_reserved_e6"] == 0
    assert f"{reason}（仅见于撮合记录，未核对）" in page


def test_states_before_the_end_are_live():
    """记录在终结之前截止时的三种在场状态。"""
    r, ledger, venue = run([BOOK], intent(tif="gtc", valid_until_ns=4900 * MS), gtc="rest", account=Deaf())
    resting = replace(venue.record("i1"), closed_reason=None, closed_at_ns=None, cause=None)
    view = ledger.order("i1")
    assert [_state(resting, view, n) for n in (0, 200)] == ["open", "partially_filled"]
    assert _state(resting, replace(view, cancel_requested=True), 200) == "cancel_pending" and _state(venue.record("i1"), view, 200) == "unknown"


def test_missing_reports_are_shown_as_unknown_or_closing_never_as_canceled():
    r, ledger, venue = run([BOOK], intent(), account=Deaf())
    lost = account_section(ledger, venue.records(), r.trace, run_id="x", end_ns=9000 * MS)
    assert lost["orders"][0]["state"] == "unknown" and "未知订单" in render(sections={"account": lost})["account.html"]
    r, ledger, venue = run([BOOK], intent(), account=DropsFills())
    waiting = account_section(ledger, venue.records(), r.trace, run_id="x", end_ns=9000 * MS)
    assert waiting["orders"][0]["state"] == "closing" and waiting["fills"] == [] and attribute(waiting)["opportunities"] == []
    assert waiting["equity"][-1]["cash_reserved_e6"] > 0


def test_fill_that_disagrees_with_the_venue_record_is_refused():
    r, ledger, venue = run([BOOK], intent())
    other = run([event(1, 100, Kind.BOOK, depth((5300, 200)))], intent())[2]
    with pytest.raises(ValueError, match="与撮合记录不符"):
        account_section(ledger, other.records(), r.trace, run_id="x", end_ns=9000 * MS)
    with pytest.raises(ValueError, match="不在回放记录里"):
        account_section(ledger, (), (), run_id="x", end_ns=9000 * MS)
    with pytest.raises(ValueError, match="与撮合记录不符"):
        account_section(ledger, venue.records(), [t for t in r.trace if t["type"] != "report"], run_id="x", end_ns=9000 * MS)


def direct(*facts, position=True):
    """直接向账本送事实，返回账本与回放。"""
    r, ledger, venue = run([BOOK], *([intent()] if position else []))
    for n, f in enumerate(facts):
        ledger.apply(f, (9001 + n) * MS)
    return account_section(ledger, venue.records(), r.trace, run_id="x", end_ns=9500 * MS), ledger


def result(value, revision=0, evidence="r"):
    return Determination(ENV, T, revision, value, 6000 * MS, evidence)


def paid(at=7000, revision=0, evidence="p"):
    return SettlementPaid(ENV, T, revision, at * MS, evidence)


@pytest.mark.parametrize("first, second", [(10_000, 0), (0, 10_000)])
def test_two_values_for_one_revision_follow_the_ledger_and_stay_uncertified(first, second):
    """同修订不同值：账本采信先到的，隔离后到的。报告与它一致，并列出告警。"""
    s, ledger = direct(result(first), result(second, evidence="other"))
    (row,), (p,), last = s["settlements"], s["positions"], s["equity"][-1]
    assert (row["yes_value_e4"], row["paid_at_ns"], row["evidence_id"]) == (first, None, "r")
    assert p["value_low_e6"] == p["value_high_e6"] == 200 * first and last["cash_available_e6"] + last["cash_reserved_e6"] + 200 * first == last["equity_low_e6"] == last["equity_high_e6"]
    assert [a["kind"] for a in s["alerts"]] == ["ledger_incident"] and any("conflicting_repeat" in x for x in s["certification_issues"])
    page = render(sections={"account": s})["account.html"]
    assert "账本隔离事实" in page and "未满足认证条件" in page


def test_payment_the_ledger_did_not_accept_is_not_shown_as_paid():
    s, _ = direct(paid(7000), paid(7500, evidence="other"), result(10_000))
    assert s["settlements"][0]["paid_at_ns"] == 7000 * MS and s["positions"] == [] and s["alerts"][0]["kind"] == "ledger_incident"
    s, _ = direct(paid())  # 只有到账没有结果，不算结算
    assert s["settlements"] == [] and len(s["positions"]) == 1 and any("paid_without_result" in x for x in s["certification_issues"])
    s, _ = direct(result(10_000, 0), paid(revision=1))  # 到账属于另一版
    assert s["settlements"][0]["paid_at_ns"] is None and len(s["positions"]) == 1


def test_facts_of_another_environment_never_reach_the_report():
    with pytest.raises(ValueError, match="环境不符"):
        direct(replace(result(0), environment="replay"))
    r, ledger, venue = run([BOOK], intent())
    foreign = [replace(x, intent=replace(x.intent, environment="paper")) for x in venue.records()]
    with pytest.raises(ValueError, match="不是同一份委托"):
        account_section(ledger, foreign, r.trace, run_id="x", end_ns=9000 * MS)
    with pytest.raises(ValueError, match="账户环境"):
        account_section(Ledger("replay", 100, True), venue.records(), r.trace, run_id="x", end_ns=9000 * MS)


def test_ledger_outcomes_are_only_what_was_accepted():
    _, ledger = direct(paid(revision=1), result(10_000), result(0, evidence="other"), result(0, 1), position=False)
    before = ledger.snapshot()
    known, received = ledger.outcomes()[T]
    assert [(d.revision, d.yes_value_e4) for d in known] == [(0, 10_000), (1, 0)] and [p.revision for p in received] == [1]
    assert ledger.snapshot() == before and list(ledger.outcomes()) == [T] and Ledger(ENV, 100, True).outcomes() == {}
    ledger.failed = "作废"
    with pytest.raises(BookFailed):
        ledger.outcomes()


def test_conflicting_evidence_or_duplicate_fills_are_refused():
    r, ledger, venue = run([BOOK], intent())
    build = lambda trace, records=None: account_section(ledger, records or venue.records(), trace, run_id="x", end_ns=9000 * MS)  # noqa: E731
    fill = next(t for t in r.trace if t["type"] == "report" and t["report"]["kind"] == "fill")
    assert len(build([*r.trace, fill])["fills"]) == 1  # 逐字相同的重复送达只算一笔
    other = copy.deepcopy(fill)
    other["report"]["body"]["evidence_id"] = "elsewhere"
    with pytest.raises(ValueError, match="有两份不同的内容"):
        build([*r.trace, other])
    moved = copy.deepcopy(list(r.trace))
    next(t for t in moved if t["type"] == "arrival")["arrival_quote"]["yes_ask_e4"] = 5700
    with pytest.raises(ValueError, match="两种报价"):
        build(moved)
    (record,) = venue.records()
    with pytest.raises(ValueError, match="两份不同的撮合记录"):
        build(r.trace, [record, replace(record, cause="other")])
    seen = _Evidence()
    seen("a", "book", None, "0" * 64)
    assert seen("a", "book", None, "0" * 64) == "a"
    for kind, detail, sha in (("intent", None, "0" * 64), ("book", "b", "0" * 64), ("book", None, "1" * 64)):
        with pytest.raises(ValueError, match="两份不同的内容"):
            seen("a", kind, detail, sha)


def test_records_of_another_run_are_refused_even_with_the_same_ids():
    r, _, _ = run([BOOK], intent())
    _, ledger, venue = run([BOOK], intent(count=300))
    with pytest.raises(ValueError, match="不是同一份委托"):
        account_section(ledger, venue.records(), r.trace, run_id="x", end_ns=9000 * MS)
    with pytest.raises(ValueError, match="不是同一份委托"):
        replay_section(r, venue.records(), (), run_id="x")
    with pytest.raises(ValueError, match="不是针对这次运行"):
        replay_section(r, run([BOOK], intent())[2].records(), (), run_id="x", ties=tie_sensitivity(lambda p: run([BOOK], intent(count=300), policy=p)[0]))


@pytest.mark.parametrize("change", [
    {"intent_id": "i2"}, {"ticker": "KXSYN-B"}, {"outcome_side": "no"}, {"yes_price_e4": 5300}, {"count_e2": 100}, {"exec_at_ns": 1051 * MS}, {"exec_seq": 9}, {"evidence_id": "elsewhere"},
])  # fmt: skip
def test_same_fill_id_with_other_content_in_the_ledger_is_refused(change):
    """账本是另一份：成交编号相同而内容不同。回放与撮合彼此一致，仍须拒绝。"""
    r, _, venue = run([BOOK], intent())
    ledger = Desk().ledger
    for i in (intent(), intent("i2"), replace(intent("i3"), market=MarketRef("KXSYN-B", "KXSYN", "KXSYN", 0, 1, "binary_1usd"))):
        assert ledger.apply(Reserve(i, (FEE,), False, i.intent_id), 1000 * MS).status == "applied"
    body = next(t["report"]["body"] for t in r.trace if t["type"] == "report" and t["report"]["kind"] == "fill")
    if "ticker" in change:
        change = change | {"intent_id": "i3"}
    ledger_fill = Fill(**body | change)
    if change.get("outcome_side") == "no":  # 账本自己会隔离方向不符的成交，改由反向委托接受它
        ledger = Desk().ledger
        assert ledger.apply(Reserve(intent(side="no", limit=5000), (FEE,), False, "i1"), 1000 * MS).status == "applied"
    assert ledger.apply(FillBooking(ledger_fill, FEE), 1100 * MS).status == "applied"
    with pytest.raises(ValueError, match="内容不同|不是同一份委托"):
        account_section(ledger, venue.records(), r.trace, run_id="x", end_ns=9000 * MS)


@pytest.mark.parametrize("change", [{"limit_yes_e4": 5600}, {"count_e2": 300}, {"strategy_id": "other"}])
def test_venue_order_must_be_the_one_the_ledger_reserved(change):
    r, _, venue = run([event(1, 100, Kind.BOOK, depth())], intent())  # 没有成交，只能靠委托本身识别
    ledger = Desk().ledger
    with pytest.raises(ValueError, match="账本预留"):
        account_section(ledger, venue.records(), r.trace, run_id="x", end_ns=9000 * MS)
    ledger.apply(Reserve(intent(**change), (FEE,), False, "i1"), 1000 * MS)
    with pytest.raises(ValueError, match="账本预留"):
        account_section(ledger, venue.records(), r.trace, run_id="x", end_ns=9000 * MS)


def test_two_orders_with_swapped_reports_are_refused():
    """两张委托的成交互换归属，数量与价格都不变。"""
    r, ledger, venue = run([event(1, 100, Kind.BOOK, depth((5400, 200)))], intent("a", 100), intent("b", 100))
    trace = copy.deepcopy(list(r.trace))
    for t in trace:
        if t["type"] == "report" and t["report"]["kind"] == "fill":
            b = t["report"]["body"]
            b["intent_id"] = {"a": "b", "b": "a"}[b["intent_id"]]
    with pytest.raises(ValueError, match="它答复的请求不同"):
        account_section(ledger, venue.records(), trace, run_id="x", end_ns=9000 * MS)


def test_rebooked_fill_uses_its_latest_posting():
    """较早的一笔后送达，账本冲销后一笔再重记。原文不变，明细换成新的分录。"""
    book = event(1, 100, Kind.BOOK, depth((5400, 33), (5500, 167)))
    for seed in range(12):
        s, _, _ = section([book], intent(count=200), jitter=20, seed=seed)
        undone = {e["reverses"] for e in s["entries"] if e["reverses"]}
        if undone:
            break
    r, ledger, _ = run([book], intent(count=200), jitter=20, seed=seed)
    current = {p.entry_id for _, p in ledger.accepted_fills().values()}
    assert undone and not current & undone and {f["fill_id"] for f in s["fills"]} == set(ledger.accepted_fills()) == set(ledger.postings())


@pytest.mark.parametrize("late", ["settlement", "fill"])
def test_final_state_cannot_be_dated_before_its_last_event(late):
    r, ledger, venue = run([BOOK, *(outcome(0, 10_000, 6000, 7000) if late == "settlement" else [])], intent())
    last = max(ledger.last_at_ns, r.trace[-1]["at_ns"])
    build = lambda at: account_section(ledger, venue.records(), r.trace, run_id="x", end_ns=at)  # noqa: E731
    assert build(last)["equity"][0]["at_ns"] == last
    with pytest.raises(ValueError, match="估值时刻"):
        build(last - 1)
    with pytest.raises(ValueError, match="账本"):
        account_section(ledger, (), (), run_id="x", end_ns=ledger.last_at_ns - 1)


def test_one_sided_or_crossed_quotes_are_not_a_benchmark():
    s, a, _ = section([event(1, 100, Kind.BOOK, depth((5400, 200), bids=())), *outcome(0, 10_000, 6000, 7000)], intent())
    assert s["orders"][0]["decision_quote"] is None and a["total"]["items_half"]["no_benchmark"]


def test_never_trading_has_no_orders_and_no_result():
    s, a, _ = section([BOOK])
    assert s["orders"] == s["fills"] == [] and a["total"]["net_half"] == 0


# ---- 订单管理 ----


def managed(w):
    ledger = Ledger("synthetic", 100, True)
    ledger.apply(CashMove("synthetic", "deposit", "external_flow", 0, CASH, "synthetic"), 0)
    return account_section(ledger, (), (), run_id="oms", end_ns=w.now, oms=w.oms)


@pytest.fixture
def w(tmp_path):
    x = World(tmp_path)
    x.start()
    yield x
    x.oms.close()


def test_every_oms_state_and_alert_kind_has_a_place():
    assert set(OMS_STATES) == set(oms_engine.TRANSITIONS)
    assert len(oms_engine.ALERT_KINDS) >= 20 and set(ALERT_KINDS) >= oms_engine.ALERT_KINDS
    for kind in oms_engine.ALERT_KINDS:
        raw = {"kind": kind, "effect": "no_new_orders", "intent_id": None, "detail": None, "reviewer": None, "note": None, "market": None, "opened_at_ns": 1, "closed_at_ns": None, "evidence_id": "x", "recovery_evidence_id": None}
        assert _oms_alerts({1: raw}, _Evidence())[0]["kind"] == kind


def test_unconfirmed_cancel_is_listed_as_live(w):
    rest(w)
    w.venue.lose_cancel_response = True
    w.oms.request_cancel("i1", "user")
    s = managed(w)
    with pytest.raises(ValueError, match="环境"):
        account_section(Ledger("replay", 100, True), (), (), run_id="oms", end_ns=w.now, oms=w.oms)
    w.oms.halt("演练", "op:1")
    with pytest.raises(ValueError, match="订单管理告警"):
        ledger = Ledger("synthetic", 100, True)
        account_section(ledger, (), (), run_id="oms", end_ns=w.now - 1, oms=w.oms)
    assert w.oms.order("i1").state == "CANCEL_PENDING" and s["orders"][0]["state"] == "cancel_pending"
    assert attribute(s)["opportunities"] == [] and "撤单未确认" in render(sections={"account": s})["account.html"]


def test_unknown_order_alert_appears_once_with_its_recovery(w):
    w.venue.lose_request = True
    w.oms.submit(order())
    s = managed(w)
    page = render(sections={"account": s})["account.html"]
    assert s["orders"][0]["state"] == "unknown" and page.count("禁止新单") == 1 and "禁止换号重发" not in page
    w.oms.halt("演练", "op:1")
    w.oms.clear(max(w.oms.alerts()), "reviewer", "演练结束", "op:2")
    halted = next(a for a in managed(w)["alerts"] if a["kind"] == "manual_halt")
    assert halted["end_ns"] is not None and halted["recovery_evidence_id"] == "op:2" and "复核 reviewer：演练结束" in halted["effect"]


def test_only_the_order_without_an_alert_gets_a_derived_one(w):
    """同一市场两张未知订单，订单管理只告警了其中一张。"""
    w.venue.lose_request = True
    w.oms.submit(order())
    s = managed(w)
    s["orders"].append(s["orders"][0] | {"order_id": "i2"})
    s["alerts"].append(s["alerts"][0] | {"order_id": "i3", "end_ns": s["alerts"][0]["start_ns"]})
    shown = [a for a in declared(s) + from_account(s, attribute(s)) if a["kind"] == "unknown_order" and a["end_ns"] is None]
    assert [a["ref"] for a in shown] == [("evidence", s["alerts"][0]["evidence_id"]), ("order", "i2")]


def test_unregistered_alert_kind_is_still_shown(w):
    w.oms.halt("演练", "op:1")
    (a,) = _oms_alerts({k: v | {"kind": "brand_new"} for k, v in w.oms.alerts().items()}, _Evidence())
    assert a["kind"] == "oms_other" and a["severity"] == "critical" and "brand_new" in a["effect"]


def test_refused_order_keeps_its_size_and_reason(w):
    w.oms.halt("演练", "op:1")
    refused = w.oms.submit(order())
    (o,) = managed(w)["orders"]
    assert refused.count_e2 == 0 and (o["state"], o["qty_e2"], o["grade"]) == ("rejected", refused.intent.count_e2, None) and o["unfilled_reason"]


# ---- 订单管理接正式账本 ----


def shown(account, oms=None, records=(), trace=()):
    oms = oms or account.oms
    s = account_section(oms.account.state, records, trace, run_id="full", end_ns=9000 * MS, oms=oms)
    a = attribute(s)
    assert [c for c in a["checks"] if c["status"] == "fail"] == []
    return s, a, render(sections={"account": s})["account.html"]


@pytest.mark.parametrize("patch,extra,later,state,reason", [
    ({}, [HALTED], {}, "rejected", "rejected"),
    ({"valid_until_ns": 1005 * MS}, [], {}, "canceled", "expired"),
    ({"limit_yes_e4": 5300}, [], {}, "canceled", "ioc_remainder"),
    ({"limit_yes_e4": 5300, "tif": "fok"}, [], {}, "canceled", "fok_unfilled"),
    ({"count_e2": 200}, [], {}, "filled", "filled"),
    ({**RESTS, "valid_until_ns": 4900 * MS}, [], {3000 * MS: (CancelRequested(ENV, "i1", "user"),)}, "canceled", "cancelled"),
], ids=["rejected", "expired", "ioc", "fok", "filled", "cancelled"])  # fmt: skip
def test_terminal_reason_from_the_real_chain_is_the_one_the_ledger_holds(make, patch, extra, later, state, reason):
    """意图经订单管理、正式账本与模拟交易所到看板：终态、原因、依据取自账本采用的一份，预留已释放。"""
    account = make()
    events = sorted([market()[0], *extra], key=lambda e: e.available_at_ns)
    r, venue = oms_run(events, replace(chain_intent(), **patch), later=later, gtc="rest", account=account)
    s, a, page = shown(account, records=venue.records(), trace=r.trace)
    (o,), order = s["orders"], account.oms.order("i1")
    assert (o["state"], o["closure"]["reason"], o["closure"]["evidence_id"]) == (state, reason, order.ledger_evidence_id)
    assert (o["unfilled_reason"], o["unfilled_reason_source"]) == ((None, None) if state == "filled" else (reason, "venue_report"))
    assert s["equity"][-1]["cash_reserved_e6"] == 0 and s["alerts"] == [] and "待人工更正" not in page
    assert [x["reason"] for x in a["opportunities"]] == ([] if state == "filled" else [reason])
    assert f">{reason}</td>" in page.split("已了结订单")[1].split("</section>")[0]


@pytest.mark.parametrize("bodies,booked,claims", [
    ([ends("rejected", evidence="r", kind="rejected"), ACCEPTED, ends("cancelled", evidence="x")], "rejected", [("cancelled", "x")]),
    ([ends("ioc_remainder"), ends("expired", 0, "d")], "ioc_remainder", [("ioc_remainder", "c"), ("expired", "d")]),
], ids=["close_reason", "close_claims"])  # fmt: skip
def test_unaligned_terminal_waits_for_a_human(make, bodies, booked, claims):
    """账本与对方不符，或对方说法不一：不算了结，两边原因与证据都列出；人工更正后才按更正结果计。"""
    account = make()
    deliver(account, *bodies)
    s, a, page = shown(account)
    (o,) = s["orders"]
    assert o["state"] == "disputed" and o["closure"]["reason"] == booked and a["opportunities"] == []
    assert [(c["reason"], c["evidence_id"]) for c in o["closure"]["claims"]][-len(claims):] == claims
    row = page.split("未了结订单")[1].split("</section>")[0]
    assert "终态未对齐，待人工更正" in row and booked in row and all(reason in row for reason, _ in claims)
    assert "已了结订单" not in page
    choice = {"filled_e2": 0, "reason": "expired"} if len(claims) == 2 else {}
    account.oms.correct_close("i1", "reviewer", "checked", "t", **choice)
    s, a, page = shown(account)
    (o,) = s["orders"]
    want = claims[-1][0]
    assert (o["state"], o["closure"]["reason"], o["closure"]["evidence_id"], o["unfilled_reason"]) == ("canceled", want, "t", want)
    assert len(a["opportunities"]) == 1 and "待人工更正" not in page
    account.close()
    with reopened(account) as oms:
        assert shown(account, oms)[0]["orders"] == s["orders"]


@pytest.mark.parametrize("chosen", [300, 400])
def test_one_reason_with_two_quantities_waits_for_a_human(make, chosen):
    """原因相同而成交量不同：列出账本采用的数量与两份说法。裁决为 400 而尾笔未到的，仍不算了结。"""
    account = make()
    book = replace(market()[0], payload=depth((5400, 200), (5600, 100)))
    r, venue = oms_run([book], replace(chain_intent(), count_e2=500, limit_yes_e4=5600), account=account)
    own = {"records": venue.records(), "trace": r.trace}
    before = shown(account, **own)[0]["orders"][0]
    account.on_report(Report("late", "i1", (ENV, T), 1050 * MS, *ends("ioc_remainder", 400, "late")), 8000 * MS)
    s, a, page = shown(account, **own)
    (o,) = s["orders"]
    assert before["state"] == "canceled" and (o["state"], o["closure"]["filled_e2"]) == ("disputed", 300)
    assert [(c["filled_e2"], c["reason"]) for c in o["closure"]["claims"]] == [(300, "ioc_remainder"), (400, "ioc_remainder")]
    row = page.split("未了结订单")[1].split("</section>")[0]
    assert row.count("（成交 3.00）") == 2 and row.count("（成交 4.00）") == 1 and "已了结订单" not in page and a["opportunities"] == []
    account.oms.correct_close("i1", "reviewer", "checked", "t", filled_e2=chosen)
    s, a, page = shown(account, **own)
    (o,) = s["orders"]
    assert (o["state"], o["closure"]["filled_e2"]) == ("canceled" if chosen == 300 else "closing", chosen)
    assert ("已了结订单" in page, len(a["opportunities"])) == ((True, 1) if chosen == 300 else (False, 0))
    account.close()
    with reopened(account) as oms:
        assert shown(account, oms, **own)[0] == s


def test_wrong_ruling_is_shown_and_then_corrected_on_the_same_chain(make):
    """成交与终态都来自同一次回放，只是账户先听到一份错误的终态，尾笔又迟到。误选 300 后尾笔被拒收，再改判 400 才入账。

    每一步都从头生成页面：尾笔入账前告警不被“已了结”掩盖，重开库后内容相同。
    """
    tail = []

    def watch(self, report, now_ns):
        if isinstance(report.body, Fill) and report.body.yes_price_e4 == 5600:
            tail.append(report)
            return
        if isinstance(report.body, OrderClosed):
            ReplayAccount.on_report(self, replace(report, report_id="false", body=replace(report.body, filled_count_e2=300, evidence_id="false")), now_ns)
        ReplayAccount.on_report(self, report, now_ns)

    account = make(watch)
    book = replace(market()[0], payload=depth((5400, 200), (5500, 100), (5600, 100)))
    r, venue = oms_run([book], replace(chain_intent(), count_e2=500, limit_yes_e4=5600), account=account)
    own = {"records": venue.records(), "trace": r.trace}
    assert len(tail) == 1 and [f["yes_price_e4"] for f in shown(account, **own)[0]["fills"]] == [5400, 5500]
    assert shown(account, **own)[0]["orders"][0]["state"] == "disputed"

    account.oms.correct_close("i1", "reviewer", "wrong", "t1", filled_e2=300)
    ReplayAccount.on_report(account, tail[0], 8000 * MS)
    s, _, page = shown(account, **own)
    o = s["orders"][0]
    assert (o["state"], o["closure"]["filled_e2"], len(s["fills"])) == ("canceled", 300, 2)
    held = {a["kind"]: a["end_ns"] for a in s["alerts"]}
    assert held["fill_not_booked"] is None and held["order_mismatch"] is None and held["ledger_incident"] is None
    assert "成交未入账" in page and "未采信、未入账，损益不可认证" in page

    account.close()
    with reopened(account) as oms:
        assert shown(account, oms, **own)[0] == s
        oms.correct_close("i1", "reviewer", "checked", "t2", filled_e2=400)
        s, a, page = shown(account, oms, **own)
        o = s["orders"][0]
        assert (o["state"], o["closure"]["filled_e2"], o["closure"]["evidence_id"]) == ("canceled", 400, "t2")
        assert [f["yes_price_e4"] for f in s["fills"]] == [5400, 5500, 5600] and s["positions"][0]["qty_e2"] == 400
        assert [x["unfilled_e2"] for x in a["opportunities"]] == [100] and s["equity"][-1]["cash_reserved_e6"] == 0
        assert {k for k, end in ((x["kind"], x["end_ns"]) for x in s["alerts"]) if end is None} >= {"fill_not_booked", "order_mismatch"}  # 更正不代替复核
    with reopened(account) as oms:
        assert shown(account, oms, **own)[0] == s


def test_order_that_never_reached_the_venue_is_not_counted_as_its_rejection(w):
    """账本以 rejected 释放预留，但对方从未收到：本方原因单独一列，不与交易所拒单混计。"""
    w.venue.lose_request = True
    w.oms.submit(order())
    w.now += 6_000_000_000
    w.oms.tick()
    w.oms.resolve_absent("i1", "reviewer", "checked", "t")
    s = managed(w)
    (o,) = s["orders"]
    assert (o["state"], o["closure"]["reason"], o["unfilled_reason"], o["unfilled_reason_source"]) == ("rejected", "rejected", "reviewed_absent", "order_management")
    assert "reviewed_absent（订单管理）" in render(sections={"account": s})["account.html"].split("已了结订单")[1]


def test_old_doubt_does_not_outlive_the_final_reason(w):
    """曾因丢失回报转为未知，查明后撤销：原因是终态，不是当时的疑问。"""
    rest(w)
    w.oms.request_cancel("i1", "user")
    (o,) = managed_with(w, w.oms.order("i1"), state="CANCELED", reason="response_lost", ledger_reason="cancelled", ledger_evidence_id="x")
    assert (o["unfilled_reason"], o["unfilled_reason_source"]) == ("cancelled", "order_management")


def managed_with(w, order, **change):
    ledger = Ledger("synthetic", 100, True)
    ledger.apply(CashMove("synthetic", "deposit", "external_flow", 0, CASH, "synthetic"), 0)
    view = type("View", (), {"orders": lambda self: [replace(order, **change)], "alerts": lambda self, only_open=True: {}})()
    return account_section(ledger, (), (), run_id="oms", end_ns=w.now, oms=view)["orders"]


# ---- 回放 ----


def spans():
    good = dict(book="continuous", book_valid=True, trades=True, receive_times=True, rules_known=True, fee_status="verified", bars_and_labels=True, visibility="V1")
    return [Interval(T, 0, 3000 * MS, **good), Interval(T, 3000 * MS, 4000 * MS, **good | {"book_valid": False}), Interval(T, 4000 * MS, 20_000 * MS, **good | {"fee_status": "scenario"})]


def test_replay_page_from_a_real_run():
    events = [BOOK, event(2, 1050, Kind.BOOK, depth((5400, 50), (5600, 300)))]
    r, _, venue = run(events, intent())
    s = replay_section(r, venue.records(), spans(), run_id="r", rerun=run(events, intent())[0], ties=tie_sensitivity(lambda p: run(events, intent(), policy=p)[0]), excluded=[("KXSYN-B", "needs_mapping")])
    assert [(x["start_ns"] // MS, x["end_ns"] // MS, x["grade"], x["state"]) for x in s["spans"]] == [(1000, 3000, "C", "valid"), (3000, 4000, "A", "gap"), (4000, 9000, "B", "valid")]
    assert [c["status"] for c in s["checks"]] == ["pass", "fail", "pass"]  # 同刻深度减少，两种次序成交不同
    assert {(f["stage"], f["reason"]): f["count"] for f in s["funnel"]} == {("decision", None): 8, ("abstained", next(f["reason"] for f in s["funnel"] if f["stage"] == "abstained")): 7, ("intent", None): 1, ("approved", None): 1, ("partially_filled", "ioc_remainder"): 1}
    page = render(sections={"replay": s})["replay.html"]
    assert "只能报告区间" in page and "needs_mapping" in page


def test_checks_that_were_not_run_say_so():
    r, _, venue = run([BOOK])
    assert [c["status"] for c in replay_section(r, venue.records(), (), run_id="r")["checks"]] == ["not_run", "not_run", "pass"]


def test_funnel_counts_reductions_and_refusals_but_not_cancels():
    poor = intent("i2", 40_000)
    later = {2000 * MS: (CancelRequested(ENV, "i1", "user"),)}
    r, _, venue = run([BOOK], intent("i1", 100), poor, later=later)
    got = {(f["stage"], f["reason"]): f["count"] for f in replay_section(r, venue.records(), (), run_id="r")["funnel"]}
    assert got["intent", None] == 2 and got["approved", None] == 1 and got["filled", None] == 1 and [v for (k, _), v in got.items() if k == "rejected"] == [1]
    r, _, venue = run([BOOK], intent(), account=Desk(reduce=True))
    got = {(f["stage"], f["reason"]): f["count"] for f in replay_section(r, venue.records(), (), run_id="r")["funnel"]}
    assert got["reduced", None] == 1 and got["filled", None] == 1


def test_arrived_orders_are_never_counted_as_not_arrived():
    """撮合记录缺一部分、缺全部、多一份或换成别的成交结果，都拒绝生成漏斗，账户页同样拒绝。"""
    r, ledger, venue = run([BOOK], intent("a", 100), intent("b", 100), later={2000 * MS: (CancelRequested(ENV, "a", "user"),)})
    a, b = venue.records()
    ghost = replace(b, intent=replace(b.intent, intent_id="ghost"))
    none = replace(b, result=run([event(1, 100, Kind.BOOK, depth())], intent("b", 100))[2].record("b").result)
    worse = replace(b, result=replace(b.result, takes=(replace(b.result.takes[0], yes_price_e4=5500),)))
    bad = {"不对应": [(), (a,), (a, b, ghost)], "成交回报": [(a, none), (a, worse)], "终态": [(a, replace(b, closed_reason="ioc_remainder")), (a, replace(b, closed_reason=None)), (a, replace(b, closed_at_ns=b.closed_at_ns + 1))], "时刻或盘口证据": [(a, replace(b, book_evidence_id="elsewhere")), (a, replace(b, book_evidence_id=None))], "同一份委托": [(a, replace(b, arrived_at_ns=1))]}
    for why, sets in bad.items():
        for records in sets:
            with pytest.raises(ValueError, match=why):
                replay_section(r, records, (), run_id="r", rerun=r)
            with pytest.raises(ValueError, match=why):
                account_section(ledger, records, r.trace, run_id="x", end_ns=9000 * MS)
    assert funnel(r, (a, b))["filled", None] == 2
    for changed in (replace(r, trace=r.trace[:-1]), replace(r, manifest=r.manifest | {"seed": 2})):
        with pytest.raises(ValueError, match="摘要不符"):
            replay_section(changed, (a, b), (), run_id="r")


def cut(r, trace):
    return replace(r, trace=trace, trace_sha256=sha256(lines(trace)))


def test_same_price_and_size_with_other_time_or_evidence_is_refused():
    """回报一侧被改：价量相同，成交时刻、盘口证据或终态时刻不同。"""
    r, _, venue = run([BOOK], intent())
    for kind, change, why in (("fill", {"exec_at_ns": 1051 * MS}, "时刻或盘口证据"), ("fill", {"evidence_id": "elsewhere"}, "时刻或盘口证据"), ("closed", {}, "终态")):
        trace = copy.deepcopy(list(r.trace))
        report = next(t["report"] for t in trace if t["type"] == "report" and t["report"]["kind"] == kind)
        report["body"] |= change
        report["occurred_at_ns"] += kind == "closed"
        with pytest.raises(ValueError, match=why):
            funnel(cut(r, tuple(trace)), venue.records())


def test_funnel_reason_says_where_it_came_from():
    r, _, venue = run([BOOK], intent())
    (rec,) = venue.records()
    for record, want in ((rec, ("ioc_remainder", "venue_report")), (replace(rec, cause="rewritten"), ("rewritten", "venue_record"))):
        s = replay_section(r, [record], (), run_id="r")
        assert [(f["reason"], f["reason_source"]) for f in s["funnel"] if f["stage"] == "partially_filled"] == [want]
    assert "rewritten（仅见于撮合记录，未核对）" in render(sections={"replay": s})["replay.html"]


def test_funnel_never_merges_one_reason_from_two_sources():
    r, _, venue = run([BOOK], intent("a"), intent("b"))
    a, b = venue.records()
    assert (a.closed_reason, b.closed_reason, b.cause) == ("ioc_remainder", "ioc_remainder", None)
    rows = replay_section(r, [a, replace(b, cause="ioc_remainder")], (), run_id="r")["funnel"]
    assert sorted((f["reason_source"], f["count"]) for f in rows if f["reason"] == "ioc_remainder" and f["stage"] in ("filled", "partially_filled", "unfilled")) == [("venue_record", 1), ("venue_report", 1)]


@pytest.mark.parametrize("order_first", [True, False])
def test_cancels_sent_by_the_account_itself_are_matched_by_request(order_first):
    """账户自行撤单记在 guard 里：同一委托撤两次、撤单先于委托到达都能对上；不算意图，也不因此告警。"""
    r, ledger, venue = run([BOOK], intent(tif="gtc", valid_until_ns=4900 * MS), gtc="rest", account=Stops(2000, 2), **({} if order_first else {"jitter": 1500, "seed": 56}))
    sent = [s["request_id"] for t in r.trace if t["type"] == "guard" for s in t["submissions"]]
    assert sent == ["stop:1", "stop:2"] and set(sent) <= set(arrived := [t["request_id"] for t in r.trace if t["type"] == "arrival"])
    assert (arrived[0] == "request:i1") == order_first
    page = replay_section(r, venue.records(), (), run_id="r")
    got = {(f["stage"], f["reason"]): f["count"] for f in page["funnel"]}
    assert got["intent", None] == got["approved", None] == 1 and page["alerts"] == []
    s = account_section(ledger, venue.records(), r.trace, run_id="x", end_ns=9000 * MS)
    assert [(o["order_id"], o["state"], o["unfilled_reason"]) for o in s["orders"]] == [("i1", "canceled", "user")] and s["alerts"] == []
    with pytest.raises(ValueError, match="没有送出记录"):
        funnel(cut(r, tuple(t for t in r.trace if t["type"] != "guard")), venue.records())
    posing = tuple(t | {"type": "guard"} if t["type"] == "gate" else t for t in r.trace)  # 新单冒充账户自行撤单，会绕过意图与风控的计数
    with pytest.raises(ValueError, match="只能撤单"):
        funnel(cut(r, posing), venue.records())


@pytest.fixture(scope="module")
def two_orders():
    return both_stopped(ENV)


@pytest.fixture(scope="module")
def split_orders():
    """合成行情配 replay 账户：两种环境本来就可以不同。"""
    return both_stopped("replay")


def both_stopped(environment):
    """两张挂单，各由账户自行撤一次；每次请求单独成批，便于改写记录。"""

    class Both(Stops):
        def on_clock(self, now_ns):
            if now_ns < self.first or self.sent == 2:
                return GateResult()
            self.sent += 1
            body = CancelRequested(environment, f"i{self.sent}", "stop")
            self.ledger.apply(body, now_ns)
            return GateResult((Submission(f"stop:{self.sent}", (ENV, T), body),))

    rest = {"tif": "gtc", "valid_until_ns": 4900 * MS, "environment": environment}
    return run([BOOK], intent("i1", **rest), intent("i2", **rest), gtc="rest", account=Both(2000, 2, environment))


def both_pages(two_orders, change):
    """改写回放记录后生成两页。两页须同样接受或同样拒绝；返回拒绝的原因，接受则为空。"""
    r, ledger, venue = two_orders
    trace = copy.deepcopy(list(r.trace))
    change(trace, [t for t in trace if t["type"] == "guard"], next(t for t in trace if t["type"] == "gate" and t["submissions"]))
    forged, out = cut(r, tuple(trace)), []
    for page in (lambda: funnel(forged, venue.records()), lambda: account_section(ledger, venue.records(), forged.trace, run_id="x", end_ns=9000 * MS, market_environment=ENV)):
        try:
            page()
            out.append(None)
        except ValueError as e:
            out.append(str(e))
    assert out[0] == out[1]
    return out[0]


def rename(guard, name):
    guard["submissions"][0]["request_id"] = name


@pytest.mark.parametrize("change", [
    lambda t, g, gate: g[0]["submissions"].append(g[1]["submissions"][0] | {"request_id": "stop:1"}),  # 同批
    lambda t, g, gate: rename(g[1], "stop:1"),  # 跨批
    lambda t, g, gate: rename(g[0], "request:i1"),  # 与风控放行的委托同号
    lambda t, g, gate: gate["submissions"].append(g[0]["submissions"][0] | {"body": g[1]["submissions"][0]["body"]}),  # 风控与账户各撤一张
    lambda t, g, gate: g[0]["submissions"].append(g[0]["submissions"][0] | {"entity": [ENV, "OTHER"]}),
    lambda t, g, gate: g[0]["submissions"].append(g[0]["submissions"][0] | {"body": g[0]["submissions"][0]["body"] | {"evidence_id": "other"}}),
], ids=["batch", "later-batch", "order-and-cancel", "gate-and-guard", "entity", "evidence"])  # fmt: skip
def test_one_request_id_cannot_carry_two_contents(two_orders, change):
    """G4-REPORT-16：后一份不得覆盖前一份。"""
    assert "两份不同的内容" in both_pages(two_orders, change)


@pytest.mark.parametrize("change", [
    lambda t, g, gate: None,
    lambda t, g, gate: g[0]["submissions"].append(copy.deepcopy(g[0]["submissions"][0])),
    lambda t, g, gate: g[1]["submissions"].append(copy.deepcopy(g[0]["submissions"][0])),
    lambda t, g, gate: gate["submissions"].append(copy.deepcopy(g[0]["submissions"][0])),
    lambda t, g, gate: gate["submissions"].append(copy.deepcopy(gate["submissions"][0])),
], ids=["as-is", "batch", "later-batch", "gate-and-guard", "order"])  # fmt: skip
def test_resending_the_same_request_is_idempotent(two_orders, change):
    r, _, venue = two_orders
    assert both_pages(two_orders, change) is None
    trace = copy.deepcopy(list(r.trace))
    change(trace, [t for t in trace if t["type"] == "guard"], next(t for t in trace if t["type"] == "gate" and t["submissions"]))
    assert funnel(cut(r, tuple(trace)), venue.records()) == funnel(r, venue.records())  # 重发不重复计数


@pytest.mark.parametrize("change, why", [
    (lambda t, g, gate: g[0]["submissions"][0].update(body={}), "既不是委托也不是撤单"),
    (lambda t, g, gate: g[0]["submissions"][0].update(body=None), "既不是委托也不是撤单"),
    (lambda t, g, gate: g[0]["submissions"][0]["body"].pop("evidence_id"), "既不是委托也不是撤单"),
    (lambda t, g, gate: g[0]["submissions"][0]["body"].update(intent_id="ghost"), "从未送出"),
    (lambda t, g, gate: t.insert(0, t.pop(t.index(g[0]))), "从未送出"),  # 撤单先于委托送出
    (lambda t, g, gate: g[0]["submissions"][0].update(entity=[ENV, "OTHER"]), "市场或环境"),
    (lambda t, g, gate: g[0]["submissions"][0]["body"].update(environment="prod"), "市场或环境"),
    (lambda t, g, gate: next(a for a in t if a["type"] == "arrival" and a["request_id"] == "stop:1").update(entity=[ENV, "OTHER"]), "市场或环境"),
    (lambda t, g, gate: gate["submissions"].append(gate["submissions"][0] | {"request_id": "again"}), "两个请求编号"),
], ids=["empty", "none", "partial", "ghost", "too-early", "entity", "environment", "arrival", "renumbered"])  # fmt: skip
def test_request_must_be_an_order_or_a_cancel_of_a_sent_one(two_orders, change, why):
    """G4-REPORT-17：编号存在还不够，内容、目标与送出次序都须成立。"""
    assert why in (both_pages(two_orders, change) or "")


def first(trace, kind, request):
    """该请求的第一条到达或回报记录。"""
    return next(t if kind == "arrival" else t["report"] for t in trace if t["type"] == kind and (t if kind == "arrival" else t["report"])["request_id"] == request)


@pytest.mark.parametrize("change", [
    lambda t, g, gate: None,
    lambda t, g, gate: g[1]["submissions"].append(copy.deepcopy(g[0]["submissions"][0])),
    lambda t, g, gate: gate["submissions"].append(copy.deepcopy(gate["submissions"][0])),
], ids=["guard", "cancel-resent", "order-resent"])  # fmt: skip
def test_market_and_account_environments_may_differ(split_orders, change):
    """G4-REPORT-18：合成行情配 replay 账户是合法组合，不得因两者不同而拒绝。"""
    assert both_pages(split_orders, change) is None


@pytest.mark.parametrize("account", ["replay", "paper"])
@pytest.mark.parametrize("seed", [None, 56])
def test_split_environments_with_a_plain_order_or_an_early_cancel(account, seed):
    plain = run([BOOK], intent(environment=account), account=Desk(environment=account))
    early = run([BOOK], intent(tif="gtc", valid_until_ns=4900 * MS, environment=account), gtc="rest", account=Stops(2000, 2, account), jitter=1500, seed=56)
    r, ledger, venue = early if seed else plain
    assert ([t["request_id"] for t in r.trace if t["type"] == "arrival"][0] == "stop:1") == bool(seed)
    assert both_pages((r, ledger, venue), lambda *_: None) is None
    s = account_section(ledger, venue.records(), r.trace, run_id="x", end_ns=9000 * MS)
    assert (s["environment"], s["market_environment"]) == (account, ENV) and "合成数据：只用于验证" in render(sections={"account": s})["account.html"]  # 账户环境不是合成，也须标明输入是合成的


@pytest.mark.parametrize("change", [
    lambda t, g, gate: gate["submissions"][0].update(entity=["prod", T]),
    lambda t, g, gate: gate["submissions"][0].update(entity=[ENV, "OTHER"]),
    lambda t, g, gate: gate["submissions"][0]["body"].update(environment=ENV),
    lambda t, g, gate: gate["submissions"][0]["body"]["market"].update(ticker="OTHER"),
    lambda t, g, gate: g[0]["submissions"][0].update(entity=["prod", T]),
    lambda t, g, gate: g[0]["submissions"][0].update(entity=["replay", T]),
    lambda t, g, gate: g[0]["submissions"][0].update(entity=[ENV, "OTHER"]),
    lambda t, g, gate: g[0]["submissions"][0]["body"].update(environment=ENV),
    lambda t, g, gate: first(t, "arrival", "request:i1").update(entity=["prod", T]),
    lambda t, g, gate: first(t, "report", "request:i1").update(entity=["prod", T]),
    lambda t, g, gate: first(t, "report", "request:i1").update(entity=[ENV, "OTHER"]),
    lambda t, g, gate: next(x["report"] for x in t if x["type"] == "report" and x["report"]["kind"] == "fill")["body"].update(environment=ENV),
    lambda t, g, gate: next(x["report"] for x in t if x["type"] == "report" and x["report"]["kind"] == "fill")["body"].update(ticker="OTHER"),
    lambda t, g, gate: next(x["report"] for x in t if x["type"] == "report" and x["report"]["kind"] == "closed")["body"].update(environment=ENV),
], ids=["order-data", "order-ticker", "order-account", "order-body-ticker", "cancel-data", "cancel-data-as-account", "cancel-ticker", "cancel-account", "arrival-data",
        "report-data", "report-ticker", "fill-account", "fill-ticker", "closed-account"])  # fmt: skip
def test_each_environment_and_market_is_checked_on_its_own(split_orders, change):
    assert "市场或环境" in (both_pages(split_orders, change) or "")


def test_an_order_in_flight_is_checked_against_the_manifest_and_the_ledger():
    """唯一一张委托还在途，没有到达可比：行情环境只能与清单比，账户环境只能与账本比。"""
    r, _, _ = run([BOOK], intent(environment="replay"), account=Desk(environment="replay"))
    desk = Desk(environment="replay")
    desk.on_intents((intent(environment="replay"),), 1000 * MS)
    ledger = desk.ledger
    cut_at = next(n for n, t in enumerate(r.trace) if t["type"] == "gate") + 1
    empty = type("Venue", (), {"records": lambda self: ()})()
    base = (cut(r, r.trace[:cut_at]), ledger, empty)
    assert both_pages(base, lambda *_: None) is None
    assert "行情环境" in both_pages(base, lambda t, g, gate: gate["submissions"][0].update(entity=["prod", T]))
    forged = copy.deepcopy(list(base[0].trace))
    forged[-1]["submissions"][0]["body"]["environment"] = "paper"
    with pytest.raises(ValueError, match="账户环境"):
        account_section(ledger, (), forged, run_id="x", end_ns=9000 * MS)


@pytest.fixture(scope="module")
def late_cancels():
    """两张委托都已了结，再由账户自行各撤一次，都被拒；另有一次由策略提出。"""

    class Late(Stops):
        def on_clock(self, now_ns):
            if now_ns < self.first or self.sent == 2:
                return GateResult()
            self.sent += 1
            return GateResult((Submission(f"stop:{self.sent}", (ENV, T), CancelRequested(ENV, f"i{self.sent}", "stop")),))

    return run([BOOK], intent("i1"), intent("i2"), later={4000 * MS: (CancelRequested(ENV, "i1", "user"),)}, account=Late(2000, 2))


def submission(trace, request):
    return next(s for t in trace if t["type"] in ("gate", "guard") for s in t["submissions"] if s["request_id"] == request)


def drop(trace, kind, request):
    trace.remove(next(t for t in trace if t["type"] == kind and (t if kind == "arrival" else t["report"])["request_id"] == request))


@pytest.mark.parametrize("request_id, other", [("stop:1", "stop:2"), ("cancel:i1", "stop:2")], ids=["guard", "gate"])
@pytest.mark.parametrize("change, why", [
    (lambda t, me, other: None, None),
    (lambda t, me, other: submission(t, me)["body"].update(intent_id="i2"), "与它答复的请求不同"),
    (lambda t, me, other: first(t, "report", me)["body"].update(intent_id="i2"), "与它答复的请求不同"),
    (lambda t, me, other: first(t, "report", me).update(request_id=other), "与它答复的请求不同"),
    (lambda t, me, other: first(t, "report", me).update(request_id="request:i1"), "与它答复的请求不同"),
    (lambda t, me, other: first(t, "report", me).update(request_id="ghost"), "与它答复的请求不同"),
    (lambda t, me, other: first(t, "report", me).update(entity=[ENV, "OTHER"]), "市场或环境"),
    (lambda t, me, other: first(t, "report", me)["body"].update(cause="unknown_order"), "没有对应的到达"),
    (lambda t, me, other: first(t, "report", me).update(occurred_at_ns=first(t, "report", me)["occurred_at_ns"] + 1), "没有对应的到达"),
    (lambda t, me, other: drop(t, "arrival", me), "没有对应的到达"),
    (lambda t, me, other: drop(t, "report", me), None),  # 回报还在途
    (lambda t, me, other: (drop(t, "arrival", me), drop(t, "report", me)), None),  # 请求还在途
    (lambda t, me, other: t.append(copy.deepcopy(next(x for x in t if x["type"] == "report" and x["report"]["request_id"] == me))), None),  # 同一回报再次送达
    (lambda t, me, other: t.append({"type": "report", "at_ns": t[-1]["at_ns"], "report": first(t, "report", me) | {"report_id": "more"}}), "没有对应的到达"),
], ids=["as-is", "target", "reported-target", "other-cancel", "an-order", "ghost", "market", "cause", "time", "no-arrival", "reply-in-flight", "in-flight", "redelivered",
        "one-too-many"])  # fmt: skip
def test_a_refused_cancel_must_answer_the_cancel_that_was_sent(late_cancels, change, why, request_id, other):
    """G4-REPORT-19：拒撤回报带着撤单编号与目标，须与送出、到达一致。"""
    got = both_pages(late_cancels, lambda t, g, gate: change(t, request_id, other))
    assert got is None if why is None else why in (got or ""), got


def test_a_resent_cancel_may_be_refused_once_per_arrival():
    """同一撤单重发，先于委托到达时不认识，之后又因已了结被拒：两次答复不同，各对应一次到达。"""

    class Twice(Desk):
        due = [2000 * MS, 6000 * MS, 10**18]

        def on_clock(self, now_ns):
            if now_ns < self.due[0]:
                return GateResult()
            self.due.pop(0)
            return GateResult((Submission("stop:1", (ENV, T), CancelRequested(ENV, "i1", "stop")),))

    r, ledger, venue = run([BOOK], intent(), account=Twice(), jitter=1500, seed=56)
    causes = [t["report"]["body"]["cause"] for t in r.trace if t["type"] == "report" and t["report"]["kind"] == "cancel_rejected"]
    assert sorted(causes) == ["already_closed", "unknown_order"]
    assert both_pages((r, ledger, venue), lambda *_: None) is None
    assert "没有对应的到达" in both_pages((r, ledger, venue), lambda t, g, gate: drop(t, "arrival", "stop:1"))


def again(trace, kind, request, **change):
    """在同一请求的第一条到达或回报之后，按时刻插入一份改动过的副本。"""
    row = copy.deepcopy(next(t for t in trace if t["type"] == kind and (t if kind == "arrival" else t["report"])["request_id"] == request)) | change
    trace.insert(next((n for n, t in enumerate(trace) if t["at_ns"] > row["at_ns"]), len(trace)), row)


@pytest.mark.parametrize("request_id", ["request:i1", "stop:1"])
@pytest.mark.parametrize("change", [{}, {"at_ns": 2500 * MS}, {"entity": [ENV, "OTHER"]}, {"entity": ["prod", T]}, {"request_id": "ghost"}], ids=["same-time", "later", "ticker", "data", "ghost"])
def test_one_sending_arrives_at_most_once(two_orders, request_id, change):
    """G4-REPORT-104-02：多出的到达不得静默忽略，逐字段相同的也不行，因为每次送出只到达一次。"""
    got = both_pages(two_orders, lambda t, g, gate: again(t, "arrival", request_id, **change))
    assert {"entity": "市场或环境", "request_id": "没有送出记录"}.get(next(iter(change), None), "到达次数多于送出次数") in (got or "")


def test_arrivals_out_of_time_order_are_refused(two_orders):
    """首次到达按记录次序认定，所以次序与时刻须一致。"""

    def late(t, g, gate):
        first(t, "arrival", "request:i1")["at_ns"] = 2500 * MS

    assert "时刻倒退" in (both_pages(two_orders, late) or "")


def test_an_arrival_cannot_precede_its_sending(two_orders):
    def early(t, g, gate):
        row = next(x for x in t if x["type"] == "arrival" and x["request_id"] == "stop:1")
        t.remove(row)
        t.insert(t.index(g[0]), row)

    assert "没有送出记录" in (both_pages(two_orders, early) or "")


@pytest.fixture(scope="module")
def resent():
    """委托首次即连发两份（同刻到达），下一次决策又重发一份：交易所受理第一份，其余答复重复。"""

    class Resends(Desk):
        def on_intents(self, intents, now_ns):
            gate = super().on_intents(intents, now_ns)
            self.first = getattr(self, "first", gate.submissions[0])
            return replace(gate, submissions=(*gate.submissions, self.first))

    return run([BOOK], intent("i1"), later={3000 * MS: (intent("i2", decided_at_ns=3000 * MS, valid_until_ns=4000 * MS),)}, account=Resends())


def duplicates(trace):
    return [t["report"] for t in trace if t["type"] == "report" and t["report"]["kind"] == "duplicate"]


@pytest.mark.parametrize("change, why", [
    (lambda t, g, gate: None, None),
    (lambda t, g, gate: t.remove(next(x for x in t if x["type"] == "report" and x["report"]["kind"] == "duplicate")), None),  # 回报还在途
    (lambda t, g, gate: gate["submissions"].pop(), "到达次数多于送出次数"),
    (lambda t, g, gate: gate["submissions"][1]["body"].update(count_e2=100), "两份不同的内容"),
    (lambda t, g, gate: gate["submissions"][1].update(entity=[ENV, "OTHER"]), "两份不同的内容"),
    (lambda t, g, gate: again(t, "arrival", "request:i1"), "到达次数多于送出次数"),
    (lambda t, g, gate: duplicates(t)[1].update(occurred_at_ns=duplicates(t)[1]["occurred_at_ns"] + 1), "没有对应的到达"),
    (lambda t, g, gate: duplicates(t)[1].update(occurred_at_ns=duplicates(t)[0]["occurred_at_ns"]), "没有对应的到达"),
    (lambda t, g, gate: duplicates(t)[0]["body"].update(cause="content_differs"), "没有对应的到达"),
    (lambda t, g, gate: first(t, "report", "request:i1").update(occurred_at_ns=duplicates(t)[1]["occurred_at_ns"]), "没有对应的到达"),  # 受理只在首次到达时
    (lambda t, g, gate: drop(t, "arrival", "request:i1"), "没有对应的到达"),
], ids=["as-is", "reply-in-flight", "sent-once", "content", "market", "extra", "reply-time", "reply-to-the-other", "reply-cause", "accepted-later", "arrived-once"])  # fmt: skip
def test_a_resent_order_is_accepted_once_and_then_answered_as_a_duplicate(resent, change, why):
    r, _, venue = resent
    at = [t["at_ns"] for t in r.trace if t["type"] == "arrival" and t["request_id"] == "request:i1"]
    assert len(at) == 3 and at[0] == at[1] < at[2] and len(duplicates(r.trace)) == 2
    got = both_pages(resent, change)
    assert got is None if why is None else why in (got or ""), got
    assert funnel(r, venue.records())["approved", None] == 2  # 重发不重复计数


@pytest.mark.parametrize("change", [
    lambda t, g, gate: g[0]["submissions"][0]["body"].update(intent_id="i2"),
    lambda t, g, gate: drop(t, "arrival", "stop:1"),
], ids=["target", "no-arrival"])  # fmt: skip
def test_an_order_closed_by_a_cancel_needs_that_cancel_to_arrive(two_orders, change):
    """撤成的终态用原单编号答复，不能当作撤单的编号；但撤单须在终态那一刻到达，且目标是这张委托。"""
    assert "没有在终结时到达的撤单" in (both_pages(two_orders, change) or "")


@pytest.mark.parametrize("lost_ms", [1010, 2000], ids=["in-flight", "resting"])
def test_halt_on_the_real_account_reaches_the_dashboard(make, lost_ms):
    """亏损超限，正式账户自行撤掉挂单：订单管理、正式账本、回放与看板一致。亏损时委托还在途的，受理后才撤。"""
    account = make(daily_loss_e6=1_000_000)
    lost = Event("cash", 1, Kind.FUNDS_AVAILABLE, (ENV, T), lost_ms * MS, MS, lost_ms * MS, Tier.V1, "cash:1", CashMove(ENV, "a1", "adjustment", 0, -1_000_000, "x"))
    r, _, venue = run([BOOK, lost], intent(tif="gtc", valid_until_ns=4900 * MS), gtc="rest", account=account)
    sent = [s["request_id"] for t in r.trace if t["type"] == "guard" for s in t["submissions"]]
    assert sent == ["i1:cancel:1"]
    s, a, page = shown(account, records=venue.records(), trace=r.trace)
    (o,) = s["orders"]
    assert (o["state"], o["closure"]["reason"], o["closure"]["filled_e2"], sum(f["qty_e2"] for f in s["fills"])) == ("canceled", "cancelled", 200, 200)
    assert s["equity"][-1]["cash_reserved_e6"] == 0 and [x["unfilled_e2"] for x in a["opportunities"]] == [200]
    assert [(x["kind"], x["end_ns"]) for x in s["alerts"]] == [("daily_loss", None)] and "单日亏损超限" in page
    assert replay_section(r, venue.records(), (), run_id="r")["alerts"] == []  # 撤单记录本身不表示停机


def test_reason_seen_only_in_the_venue_record_is_marked_unverified():
    """记录侧改写原因时回报无从反驳，因此页面注明未核对；终态原因在回报里，注明已核对。"""
    r, ledger, venue = run([BOOK], intent())
    show = lambda rec: account_section(ledger, [rec], r.trace, run_id="x", end_ns=9000 * MS)["orders"][0]  # noqa: E731
    (rec,) = venue.records()
    assert (show(rec)["unfilled_reason"], show(rec)["unfilled_reason_source"]) == ("ioc_remainder", "venue_report")
    assert (show(replace(rec, cause="rewritten"))["unfilled_reason"], show(replace(rec, cause="rewritten"))["unfilled_reason_source"]) == ("rewritten", "venue_record")


def funnel(r, records):
    return {(f["stage"], f["reason"]): f["count"] for f in replay_section(r, records, (), run_id="r")["funnel"]}


def test_only_an_order_without_an_arrival_is_not_arrived():
    """记录止于请求送达之前：委托确实未到达。撤单先到、委托后到时，撤单的到达不算委托的到达。"""
    r, _, _ = run([BOOK], intent(), later={2000 * MS: (CancelRequested(ENV, "i1", "user"),)})
    cancel = [t for t in r.trace if t["type"] == "arrival" and t["request_id"] == "cancel:i1"]
    before = [t for t in r.trace if t["at_ns"] <= 1000 * MS]
    assert len(cancel) == 1
    for trace in (before, [t for t in r.trace if t["type"] in ("decision", "gate")] + cancel):
        got = funnel(cut(r, tuple(trace)), ())
        assert got["unfilled", "not_arrived"] == 1 and {f["reason_source"] for f in replay_section(cut(r, tuple(trace)), (), (), run_id="r")["funnel"] if f["stage"] == "unfilled"} == {"replay_trace"} and not {"filled", "partially_filled"} & {k for k, _ in got}
    with pytest.raises(ValueError, match="没有送出记录"):
        funnel(cut(r, tuple(t for t in r.trace if t["type"] != "gate")), ())
    with pytest.raises(ValueError, match="未到达的委托却有回报"):
        funnel(cut(r, tuple(t for t in r.trace if t["type"] != "arrival" and not (t["type"] == "report" and t["report"]["kind"] == "cancel_rejected"))), ())


def test_scenario_names_are_the_same_everywhere():
    assert SCENARIOS == evidence.SCENARIOS == (experiment.BASE, *experiment.SINGLE_STRESS, experiment.JOINT_STRESS)


# ---- 模型 ----


RS = Resampling(0, 1, 1000, 7)


def scored(p):
    return score([(x, Fixed(ModelCard("m", "1", "raw", "f", 0), p).predict(x.request)) for x in world(30 * D, 40)])


def test_model_page_from_real_evaluation():
    model, base = scored(lambda r: float(r.markets[0].floor_strike_raw)), scored(lambda r: 0.5)
    report, versus = evaluate(model, RS, alpha=0.05, attempts=12), compare(model, base, RS, alpha=0.05, attempts=12)
    about = dict(model="m", version="1", series="SYN-HIGH", start_ns=30 * D, end_ns=70 * D)
    one = evaluation(report, **about, role="candidate", split="test", attempts=3, alpha="0.05", baseline="half", comparison=versus)
    two = blind(Verdict("not_rejected", attempts=12), **about, n=10, groups=5)
    s = model_section([one, two], environment="synthetic", run_id="m")
    v = s["evaluations"][0]
    assert (v["n"], v["groups"], v["attempts"], v["corrected_for"]) == (240, 40, 3, 12) and float(v["comparison"]["high"]) < 0
    assert float(v["brier"]) == pytest.approx(report.brier.mean) and v["log_loss"] is not None and sum(b["n"] for b in v["reliability"]) == 240
    page = render(sections={"model": s})["model.html"]
    assert "未被否决" in page and "÷ 12" in page
    with pytest.raises(ValueError, match="盲测"):
        evaluation(report, **about, role="candidate", split="blind", attempts=3, alpha="0.05")
    with pytest.raises(ValueError, match="校正次数"):
        evaluation(report, **about, role="candidate", split="test", attempts=3, alpha="0.05", baseline="half", comparison=compare(model, base, RS, alpha=0.05))


def test_intervals_beyond_the_possible_range_are_cut_back():
    few = scored(lambda r: 0.5)
    report = evaluate(few, RS, alpha=0.05)
    report = replace(report, brier=replace(report.brier, lower=-0.2, upper=1.3))
    one = evaluation(report, model="m", version="1", series="S", role="baseline", split="test", start_ns=0, end_ns=1, attempts=1, alpha="0.05")
    v = model_section([one], environment="synthetic", run_id="m")["evaluations"][0]
    assert (float(v["brier_low"]), float(v["brier_high"])) == (0, 1)
