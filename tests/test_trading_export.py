"""模拟撮合 → 账本 → 交易评估。金额均为手算，费率取零以便核对，另有一例含费用。全部为合成数据。"""

from dataclasses import replace

import pytest

from kqr.book.types import Book as Quotes
from kqr.ledger.book import Book
from kqr.ledger.types import CashMove, Determination, FeeTerms, Fill, FillBooking, Intent, MarketRef, OrderClosed, Reserve, SettlementPaid
from kqr.replay.api import Event, Kind, Submission, Tier
from kqr.research.experiment import Resampling
from kqr.research.export import export_run
from kqr.research.trading import evaluate, metrics
from kqr.sim.evidence import Grade
from kqr.sim.taker import FillModel, PriceGrid
from kqr.sim.venue import MarketRules, SimVenue

ENV, H = "synthetic", 3_600 * 10**9
D, USD = 24 * H, 10**6
FREE = FeeTerms("F0", "0", "0", 0, None, "verified")
FEES = FeeTerms("F7", "0.07", "0.0175", 0, None, "verified")
ASKS = ((5000, 200), (6000, 100))


class World:
    """把撮合回报逐条送入账本，并留下送达的事实。没有延迟。"""

    def __init__(self, fee=FREE, exit_fee=FREE, grade=Grade.C, verified=True, cash=1000 * USD, **venue):
        rules = MarketRules(PriceGrid(((0, 10_000, 100),)), 1, 0, 10 * D)
        self.venue = SimVenue(data_environment=ENV, rules=lambda t, at: rules, grade=lambda t, at: grade, **venue)
        self.book, self.fee, self.facts, self.events, self.n = Book(ENV, 100, verified), fee, [], [], 0
        self.exit_fee = exit_fee
        if cash:
            self.fact(CashMove(ENV, "D0", "external_flow", 0, cash, "ev-dep"), 0)

    def fact(self, fact, at):
        self.facts.append((fact, at))
        return self.book.apply(fact, at)

    def event(self, at, kind, payload=None, ticker="A", seen=None, tier=Tier.V1):
        self.n += 1
        e = Event(f"s-{ticker}", self.n, kind, (ENV, ticker), at, 1, at if seen is None and tier is not Tier.V3 else seen, tier, f"q{self.n}", payload)
        self.events.append(e)
        self.venue.on_event(e, at)

    def show(self, at, asks=ASKS, bids=(), **kw):
        self.event(at, Kind.BOOK, Quotes(bids, asks, self.n, at, at, "snap", "lane"), **kw)

    def order(self, name, at, side="yes", limit=6000, count=100, ticker="A", tif="ioc", deliver=True):
        intent = Intent(ENV, name, "S", MarketRef(ticker, f"EV-{ticker}", "SYN", 0, 1, "binary_1usd"), side, limit, count, tif, at, at + H, ("x",), None)
        got = self.fact(Reserve(intent, (self.fee,), True, f"i-{name}"), at)
        if got.status == "applied":
            sent = replace(intent, count_e2=got.approved_count_e2)
            for r in self.venue.on_submission(Submission(name, (ENV, ticker), sent), at):
                if deliver and isinstance(r.body, Fill):
                    self.fact(FillBooking(r.body, self.fee), at)
                elif deliver and isinstance(r.body, OrderClosed):
                    self.fact(r.body, at)

    def settle(self, at, value, ticker="A", revision=0, pay=True):
        self.fact(Determination(ENV, ticker, revision, value, at, "ev-r"), at)
        if pay:
            self.fact(SettlementPaid(ENV, ticker, revision, at, "ev-p"), at)

    def export(self, days=2, **kw):
        args = dict(start_ns=0, end_ns=days * D, group_of=lambda m: m.event_ticker, events=self.events, records=self.venue.records(),
                    exit_fee=lambda t, at: self.exit_fee, max_quote_age_ns=10 * D)
        return export_run(self.book, self.facts, **(args | kw))


def report(run):
    return evaluate(run, Resampling(0, 1, 1000, 7), alpha=0.05, attempts=1, max_participation="0.5")


def test_one_position_from_order_to_payment():
    w = World()
    w.show(H)
    w.order("a", 2 * H, count=300)  # 200 × 0.50 + 100 × 0.60 = 1.60 美元，得 3 美元
    w.settle(D + H, 10_000)
    run = w.export()
    (p,) = run.positions
    assert (p.market, p.group_id, p.opened_at_ns, p.closed_at_ns, p.cost_e6, p.net_e6) == ("A", "EV-A", 2 * H, D + H, 1_600_000, 1_400_000)
    (o,) = run.orders
    assert (o.requested_e2, o.filled_e2, o.visible, o.book_id, o.unfilled_reason) == (300, 300, ASKS, "q1", None)
    assert run.issues == ()
    r = report(run)
    # 无报价时第一天按下界计亏掉全部成本，第二天到账
    assert r.daily_net_e6 == (-1_600_000, 3_000_000)
    assert r.max_drawdown_e6 == 1_600_000
    assert "net_daily_mean_lower_e6" in metrics(r)


def test_fees_are_inside_cost_and_net():
    w = World(fee=FEES)
    w.show(H)
    w.order("a", 2 * H, count=100)  # 1 × 0.50，费 0.07 × 0.25 = 0.0175
    w.settle(D, 0)
    (p,) = w.export().positions
    assert (p.cost_e6, p.net_e6) == (517_500, -517_500) and w.book.net_pnl_e6() == -517_500


def test_open_position_is_marked_at_liquidation_value():
    w = World()
    w.show(H, bids=((4000, 60),))
    w.order("a", 2 * H, count=100)
    run = w.export()
    (p,) = run.positions
    # 60 按 0.40 卖出得 0.24，余 40 下界为零、上界为 0.40
    assert (p.closed_at_ns, p.net_e6) == (None, 240_000 - 500_000)
    assert report(run).valuation_gap_e6 == 400_000


def test_several_markets_reconcile_including_unpaid_results():
    w = World()
    for t in "ABC":
        w.show(H, ticker=t)
    for t in "ABC":
        w.order(f"o{t}", 2 * H, count=100, ticker=t)
    w.settle(D, 10_000, "A")
    w.settle(D, 10_000, "B", pay=False)
    run = w.export()
    assert {p.market: (p.net_e6, p.closed_at_ns) for p in run.positions} == {"A": (500_000, D), "B": (500_000, None), "C": (-500_000, None)}
    assert "settlement_unpaid: B" in run.issues
    assert report(run).net_total_e6 == 500_000


def test_offsetting_fills_close_without_settlement():
    w = World()
    w.show(H, bids=((4500, 100),))
    w.order("a", 2 * H, count=100)
    w.order("b", 5 * H, side="no", limit=4500, count=100)
    (p,) = w.export().positions
    assert (p.opened_at_ns, p.closed_at_ns, p.cost_e6, p.net_e6) == (2 * H, 5 * H, 500_000, -50_000)


def test_corrected_result_stays_with_its_market():
    w = World()
    w.show(H)
    w.order("a", 2 * H, count=100)
    w.settle(3 * H, 10_000)
    w.settle(D + H, 0, revision=1)
    run = w.export()
    (p,) = run.positions
    assert (p.net_e6, p.closed_at_ns) == (-500_000, D + H)
    assert report(run).daily_net_e6 == (500_000, -1_000_000)


def test_correction_announced_but_not_paid_keeps_the_position_open():
    w = World()
    w.show(H)
    w.order("a", 2 * H, count=100)
    w.settle(3 * H, 10_000)
    w.settle(D + H, 0, revision=1, pay=False)
    (p,) = w.export().positions
    assert (p.net_e6, p.closed_at_ns) == (-500_000, None)


def test_deposits_are_flows_not_profit():
    w = World()
    w.fact(CashMove(ENV, "D1", "external_flow", 0, 50 * USD, "ev-dep"), D + H)
    run = w.export()
    assert [p.external_flow_e6 for p in run.equity][0] == 1000 * USD and run.equity[-1].external_flow_e6 == 1050 * USD
    assert report(run).net_total_e6 == 0


def test_two_intents_share_one_price_level_across_matching_and_evaluation():
    """G5-EVAL-04：两个策略先后各要 150，公开只有 200。"""
    w = World()
    w.show(H, asks=((5000, 200),))
    w.order("a", 2 * H, limit=5000, count=150)
    w.order("b", 2 * H, limit=5000, count=150)
    run = w.export()
    assert [(o.filled_e2, o.available_e2, o.unfilled_reason) for o in run.orders] == [(150, 200, None), (50, 200, "fill_model")]
    r = report(run)
    assert (r.max_participation, r.capacity_e2) == (1.0, 100)


def test_discounted_matching_is_still_measured_against_public_depth():
    w = World(model=FillModel(participation_ppm=250_000))
    w.show(H, asks=((5000, 200),))
    w.order("a", 2 * H, limit=5000, count=100)
    assert report(w.export()).max_participation == 0.25


@pytest.mark.parametrize("act, reason", [
    (lambda w: w.order("a", 2 * H, limit=4900), "insufficient_depth"),
    (lambda w: w.order("a", 2 * H, limit=5050), "invalid_price"),
    (lambda w: (w.event(H, Kind.BOOK_INVALID), w.order("a", 2 * H)), "book_invalid"),
])  # fmt: skip
def test_unfilled_orders_stay_with_their_reason(act, reason):
    w = World()
    w.show(H)
    act(w)
    (o,) = w.export().orders
    assert (o.filled_e2, o.visible, o.unfilled_reason) == (0, (), reason)
    assert w.export().positions == ()


def test_orders_refused_by_the_ledger_count_as_unfilled():
    w = World(cash=0)
    w.show(H)
    w.order("a", 2 * H)
    (o,) = w.export().orders
    assert (o.requested_e2, o.filled_e2, o.unfilled_reason) == (100, 0, "ledger:insufficient_shard_cash")


def test_reduced_orders_keep_the_original_request():
    w = World(cash=USD // 2)
    w.show(H)
    w.order("a", 2 * H, limit=5000)
    (o,) = w.export().orders
    assert o.requested_e2 == 100 and 0 < o.filled_e2 < 100 and o.unfilled_reason == "reduced"


def test_lost_reports_are_an_issue_not_a_missing_order():
    w = World()
    w.show(H)
    w.order("a", 2 * H, deliver=False)
    run = w.export()
    (o,) = run.orders
    assert (o.filled_e2, o.unfilled_reason) == (0, "fill_not_booked")
    assert run.issues == ("order_not_final: a",)


def test_weak_evidence_and_unmodeled_makers_cannot_be_certified():
    w = World(grade=Grade.B, gtc="rest")
    w.show(H)
    w.order("a", 2 * H, limit=4500, tif="gtc")
    w.show(2 * H, asks=((4500, 100),))
    run = w.export()
    assert set(run.issues) == {"evidence_below_c: a", "maker_unmodeled: a", "order_not_final: a"}
    assert run.orders[0].visible is None


def test_ledger_issues_reach_the_verdict_inputs():
    w = World(verified=False)
    w.show(H)
    w.order("a", 2 * H)
    w.settle(D, 0)
    m = metrics(report(w.export()))
    assert "net_daily_mean_lower_e6" not in m and m["net_total_e6"] == "-500000"


def test_facts_must_be_the_ones_behind_the_ledger():
    w = World()
    w.show(H)
    w.order("a", 2 * H)
    w.settle(D, 0)
    whole = w.export()
    w.facts = w.facts[:-1]
    with pytest.raises(ValueError, match="账本"):
        w.export()
    assert whole.ledger_digest


@pytest.mark.parametrize("kw, match", [({"start_ns": D, "end_ns": 2 * D}, "起点"), ({"end_ns": D}, "终点")])
def test_facts_outside_the_period_are_refused(kw, match):
    w = World()
    w.show(H)
    w.order("a", 2 * H)
    w.settle(D + H, 0)
    with pytest.raises(ValueError, match=match):
        w.export(**kw)


def test_adjustments_cannot_be_attributed():
    w = World()
    w.fact(CashMove(ENV, "X", "adjustment", 0, -USD, "ev"), H)
    with pytest.raises(ValueError, match="调整"):
        w.export()


def swap(events, i, asks=None, bids=None):
    """只换某个盘口事件的内容，证据号不变。"""
    p = events[i].payload
    return [*events[:i], replace(events[i], payload=replace(p, asks=asks or p.asks, bids=bids or p.bids)), *events[i + 1:]]


def test_books_must_be_the_ones_the_matching_saw():
    """改动最优档、改动没有吃到的次档、缺失，都不能通过。"""
    w = World()
    w.show(H)
    w.order("a", 2 * H, count=100)
    for events in ([], swap(w.events, 0, ((5000, 300), (6000, 100))), swap(w.events, 0, ((5000, 200), (6000, 900)))):
        with pytest.raises(ValueError, match="盘口"):
            w.export(events=events)


def test_each_booked_fill_must_match_one_consumed_level():
    w = World()
    w.show(H)
    w.order("a", 2 * H, count=300)
    (r,) = w.venue.records()
    first, second = r.result.takes
    wrong = [
        replace(first, count_e2=100), replace(first, yes_price_e4=4900),  # 成交与记录不符
        replace(first, level_public_e2=900), replace(first, level_consumed_before_e2=10),  # 记录与盘口路径不符
    ]  # fmt: skip
    for take in wrong:
        with pytest.raises(ValueError, match="没有对应|盘口路径|合计"):
            w.export(records=[replace(r, result=replace(r.result, takes=(take, second)))])
    with pytest.raises(ValueError, match="没有撮合记录"):
        w.export(records=[])


def test_consumption_is_inherited_across_books_not_reset_by_id():
    """公开量先吃掉 150，收缩到 50 再回到 90：只有新增的 40 可用。记录若当作没有消耗过，须拒绝。"""
    w = World()
    w.show(H, asks=((5000, 200),))
    w.order("a", 2 * H, count=150)
    w.show(3 * H, asks=((5000, 50),))
    w.show(4 * H, asks=((5000, 90),))
    w.order("b", 5 * H, count=100)
    run = w.export()
    assert [o.takes for o in run.orders] == [((5000, 150, 0),), ((5000, 40, 50),)]
    a, b = w.venue.records()
    reset = replace(b, result=replace(b.result, takes=(replace(b.result.takes[0], level_consumed_before_e2=0),)))
    with pytest.raises(ValueError, match="盘口路径"):
        w.export(records=[a, reset])


def test_orders_at_different_limits_are_checked_level_by_level():
    w = World()
    w.show(H, asks=((5000, 100), (5100, 100)))
    for name, limit in (("a", 5000), ("b", 5000), ("c", 5100)):
        w.order(name, 2 * H, limit=limit, count=80)
    run = w.export()
    assert [o.takes for o in run.orders] == [((5000, 80, 0),), ((5000, 20, 80),), ((5100, 80, 0),)]
    assert report(run).max_participation == 1.0


# 估值的证据


def held(**kw):
    w = World(**kw)
    w.show(H, bids=((4000, 500),))
    w.order("a", 2 * H, count=100)
    return w


def last(run):
    return run.valuations[-1]


def test_valuations_carry_their_evidence():
    v = last(held().export())
    assert (v.at_ns, v.basis, v.evidence_id, v.available_at_ns, v.tier, v.fee_version_id, v.low_e6) == (2 * D, "quote", "q1", H, "V1", "F0", 400_000)


def test_a_scenario_exit_fee_blocks_certification():
    """入场已核实，期末持仓只用情景费率估值：账本没有新事实，仍不得给出置信下界。"""
    w = held(exit_fee=replace(FREE, fee_version_id="G", status="scenario"))
    run = w.export()
    assert w.book.certification_issues() == [] and run.issues == ("scenario_exit_fee: G",)
    r = report(run)
    assert not r.certifiable and "net_daily_mean_lower_e6" not in metrics(r) and r.daily_mean.lower is not None
    assert "net_daily_mean_lower_e6" in metrics(report(held().export()))


def test_a_known_fee_version_cannot_carry_other_content():
    with pytest.raises(ValueError, match="费率版本"):
        held(exit_fee=replace(FREE, taker_rate="0.01")).export()


@pytest.mark.parametrize("fee", [None, replace(FREE, effective_to_ns=3 * H)])
def test_without_an_applicable_exit_fee_the_low_bound_is_zero(fee):
    v = last(held(exit_fee=fee).export())
    assert (v.basis, v.low_e6, v.high_e6, v.fee_version_id) == ("exit_fee_unknown", 0, 1_000_000, None)


def test_quotes_count_only_once_visible():
    """2 时发生、9 时才可见的下跌，3 时估值仍用旧报价；没有可用时刻的盘口从不用于估值。"""
    w = held()
    w.show(2 * H, bids=((1000, 500),), seen=9 * H)
    at = {v.at_ns: v.low_e6 for v in w.export(marks=(3 * H, 10 * H)).valuations}
    assert (at[3 * H], at[10 * H]) == (400_000, 100_000)
    w = held()
    w.show(3 * H, bids=((9000, 500),), tier=Tier.V3)
    assert last(w.export()).evidence_id == "q1"


def test_a_late_older_book_does_not_replace_a_newer_one():
    w = held()
    w.show(2 * H, bids=((1000, 500),), seen=9 * H)
    w.show(3 * H, bids=((4500, 500),), seen=4 * H)
    assert last(w.export()).evidence_id == "q3"


@pytest.mark.parametrize("act, kw, basis", [
    (lambda w: w.event(3 * H, Kind.BOOK_INVALID), {}, "book_invalid"),
    (lambda w: w.event(3 * H, Kind.MARKET_HALT), {}, "market_halt"),
    (lambda w: w.show(3 * H, asks=((3000, 1),), bids=((4000, 1),)), {}, "crossed_book"),
    (lambda w: None, {"max_quote_age_ns": H}, "quote_stale"),
])  # fmt: skip
def test_unusable_quotes_fall_back_to_the_low_bound(act, kw, basis):
    w = held()
    act(w)
    v = last(w.export(**kw))
    assert (v.basis, v.low_e6, v.high_e6, v.evidence_id) == (basis, 0, 1_000_000, None)


def test_input_digest_covers_what_the_ledger_digest_does_not():
    w = held()
    w.show(3 * H, bids=((4000, 500), (3000, 100)))
    base = w.export()
    changed = [
        w.export(events=swap(w.events, 1, bids=((4000, 500), (3000, 101)))),  # 只改没有用到的次档
        w.export(marks=(9 * H,)),
        w.export(group_of=lambda m: "other"),
        w.export(exit_fee=lambda t, at: replace(FREE, fee_version_id="G")),
        w.export(max_quote_age_ns=9 * D),
    ]
    assert {r.ledger_digest for r in changed} == {base.ledger_digest}
    assert len({r.input_digest for r in (base, *changed)}) == 6
    assert w.export() == base and report(base).input_digest == base.input_digest


# 时刻边界


def test_a_fill_at_the_first_instant_is_not_hidden_in_the_opening_value():
    w = World(fee=FEES, exit_fee=FEES)
    w.show(0)
    w.order("a", 0, count=100)
    w.settle(D, 0)
    run = w.export()
    assert [(p.at_ns, p.equity_low_e6) for p in run.equity[:2]] == [(0, 1000 * USD), (0, 1000 * USD - 517_500)]
    r = report(run)
    assert (r.net_total_e6, r.daily_net_e6, r.max_drawdown_e6) == (-517_500, (-517_500, 0), 517_500)


def test_facts_at_the_end_and_on_the_day_boundary():
    """日界时刻的到账算次日，终点时刻的到账算最后一天。"""
    for at, daily in ((D - 1, (500_000, 0)), (D, (-500_000, 1_000_000)), (2 * D, (-500_000, 1_000_000))):
        w = World()
        w.show(H)
        w.order("a", 2 * H, count=100)
        w.settle(at, 10_000)
        run = w.export()
        assert report(run).daily_net_e6 == daily and run.positions[0].closed_at_ns == at


def test_a_late_fill_report_is_booked_when_delivered():
    """前一天成交、次日才送达：净值与持仓都从送达时起算，合计一致。"""
    w = World(fee=FEES, exit_fee=FEES)
    w.show(H)
    w.order("a", 2 * H, count=100, deliver=False)
    (r,) = w.venue.records()
    fill = Fill(ENV, "a:2", "a", "A", "yes", 5000, 100, "taker", 2 * H, 1, "q1")
    w.fact(FillBooking(fill, FEES), D + H)
    w.fact(OrderClosed(ENV, "a", 100, "filled", "ev"), D + H)
    run = w.export()
    assert report(run).daily_net_e6 == (0, -517_500) and run.positions[0].opened_at_ns == D + H
    assert run.issues == () and r.filled_e2 == 100


def test_extra_marks_expose_intraday_troughs_and_do_not_change_the_result():
    w = World()
    w.show(H, bids=((4900, 500),))
    w.order("a", 2 * H, count=100)
    w.show(8 * H, bids=((1000, 500),))
    w.show(10 * H, bids=((4900, 500),))
    w.settle(20 * H, 10_000)
    plain, marked = w.export(), w.export(marks=(9 * H,))
    assert (report(plain).max_drawdown_e6, report(marked).max_drawdown_e6) == (10_000, 400_000)
    assert report(plain).net_total_e6 == report(marked).net_total_e6 == 500_000
    assert plain.ledger_digest == marked.ledger_digest and plain.input_digest != marked.input_digest
