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

    def __init__(self, fee=FREE, grade=Grade.C, verified=True, cash=1000 * USD, **venue):
        rules = MarketRules(PriceGrid(((0, 10_000, 100),)), 1, 0, 10 * D)
        self.venue = SimVenue(data_environment=ENV, rules=lambda t, at: rules, grade=lambda t, at: grade, **venue)
        self.book, self.fee, self.facts, self.quotes, self.n = Book(ENV, 100, verified), fee, [], {}, 0
        if cash:
            self.fact(CashMove(ENV, "D0", "external_flow", 0, cash, "ev-dep"), 0)

    def fact(self, fact, at):
        self.facts.append((fact, at))
        return self.book.apply(fact, at)

    def show(self, at, asks=ASKS, bids=((4000, 500),), ticker="A"):
        self.n += 1
        q = self.quotes[f"q{self.n}"] = Quotes(bids, asks, self.n, at, at, "snap", "lane")
        self.venue.on_event(Event("s", self.n, Kind.BOOK, (ENV, ticker), at, 1, at, Tier.V1, f"q{self.n}", q), at)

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
        args = dict(start_ns=0, end_ns=days * D, group_of=lambda m: m.event_ticker, quotes=lambda t, at: None,
                    record=self.venue.record, shown=self.quotes.get)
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
    w.show(H)
    w.order("a", 2 * H, count=100)
    run = w.export(quotes=lambda t, at: (((4000, 60),), FREE))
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
    (lambda w: (w.venue.on_event(Event("s", 9, Kind.BOOK_INVALID, (ENV, "A"), H, 1, H, Tier.V1, "gap"), H), w.order("a", 2 * H)), "book_invalid"),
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


def test_wrong_book_lookup_is_refused():
    w = World()
    w.show(H)
    w.order("a", 2 * H)
    for wrong in (None, Quotes((), ((5100, 200),), 1, 1, 1, "snap", "lane")):
        with pytest.raises(ValueError, match="盘口"):
            w.export(shown=lambda _: wrong)


def test_extra_marks_expose_intraday_troughs_and_do_not_change_the_result():
    w = World()
    w.show(H)
    w.order("a", 2 * H, count=100)
    w.settle(20 * H, 10_000)

    def quotes(t, at):
        return ((1000 if at == 9 * H else 5000, 500),), FREE

    plain, marked = w.export(quotes=quotes), w.export(quotes=quotes, marks=(9 * H,))
    assert report(plain).max_drawdown_e6 == 0 and report(marked).max_drawdown_e6 == 400_000
    assert report(plain).net_total_e6 == report(marked).net_total_e6 == 500_000
    assert plain.ledger_digest == marked.ledger_digest
