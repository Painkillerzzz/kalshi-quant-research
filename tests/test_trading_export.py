"""回放调度器 → 模拟撮合 → 账本 → 交易评估，全程用正式实现。金额均为手算，费率取零以便核对，另有含费用的例子。全部为合成数据。"""

import json
import random
from dataclasses import asdict, replace

import pytest

from kqr.book.types import Book as Quotes
from kqr.catalog.types import FeeVersion
from kqr.core.canonical import digest, sha256
from kqr.core.visibility import Answer
from kqr.ledger.book import Book
from kqr.ledger.fees import ROUNDING_RULE, fee_segments_as_of, terms_from_version
from kqr.ledger.types import CancelRequested, CashMove, Determination, Fill, FillBooking, Intent, MarketRef, OrderClosed, Reserve, SettlementPaid
from kqr.replay.api import Event, GateResult, Kind, LatencyModel, Submission, Tier, TiePolicy
from kqr.replay.baselines import FixedIntents, NeverTrade
from kqr.replay.engine import ReplayConfig, lines, replay
from kqr.replay.timeline import Feed
from kqr.research.experiment import Resampling
from kqr.research.export import Source, export_run
from kqr.research.stress import Stress
from kqr.research.trading import evaluate, metrics
from kqr.sim.evidence import Grade
from kqr.sim.taker import FillModel, PriceGrid
from kqr.sim.venue import MarketRules, SimVenue

ENV, H = "synthetic", 3_600 * 10**9
D, USD = 24 * H, 10**6
RULES = MarketRules(PriceGrid(((0, 10_000, 100),)), 1, -D, 10 * D)
ASKS = ((5000, 200), (6000, 100))


def version(name, taker="0", maker="0", since=-D, until=None, status="verified"):
    return FeeVersion(name, "series", "SYN", "quadratic", "1", taker, maker, "1", since, until, ROUNDING_RULE, None, "https://example.invalid/fees", status, None)


FREE, FEES = version("F0"), version("F7", "0.07", "0.0175")


class Fees:
    """每条为 (费率版本, 公布时刻)，后公布的优先。公布之前查不到。"""

    def __init__(self, *rows, tier="V1"):
        self.rows, self.tier = [r if isinstance(r, tuple) else (r, 0) for r in rows], tier
        self.sha256 = digest([[[asdict(v), known] for v, known in self.rows], tier])

    def fee_as_of(self, environment, series, event, trade_ns, decision_ns):
        for v, known in reversed(self.rows):
            if known <= decision_ns and v.effective_from_ns <= trade_ns and (v.effective_to_ns is None or trade_ns < v.effective_to_ns):
                return Answer(v, None, f"fee-{v.fee_version_id}", known, self.tier)
        return Answer(reason="not_yet_available")


class Account:
    """最薄的接入：预留即批准。留下送入账本的事实与时刻。"""

    def __init__(self, world):
        self.w, self.config, self.facts = world, {"fees_sha256": world.fees.sha256}, []
        self.markets, self.used = {}, []  # 费率依据，与正式账户同一格式
        self.book = Book(ENV, 100, world.verified)
        self.waiting = list(world.moves)

    def apply(self, fact, at):
        self.facts.append((fact, at))
        return self.book.apply(fact, at)

    def keep(self, used_for, ref, intent_id, market, *window):
        self.used += [s.evidence(used_for, ref, intent_id, ENV) for s in fee_segments_as_of(self.w.fees, ENV, market.series_ticker, market.event_ticker, *window, 100)]

    def new(self):
        rows, self.used = tuple(self.used), []
        return rows

    def view(self, now):
        while self.waiting and self.waiting[0][1] <= now:
            self.apply(*self.waiting.pop(0))

    def on_intents(self, intents, now):
        ok, no = [], []
        for i in intents:
            if isinstance(i, CancelRequested):
                self.apply(i, now)
                ok.append(Submission(f"cancel:{i.intent_id}", (ENV, self.markets[i.intent_id].ticker), i))
                continue
            r = self.apply(Reserve(i, self.w.windows or (self.w.terms,), True, f"i-{i.intent_id}"), now)
            self.markets[i.intent_id] = i.market
            self.keep("reserve", f"i-{i.intent_id}", i.intent_id, i.market, i.decided_at_ns, i.valid_until_ns, i.decided_at_ns)
            if r.status == "applied":
                ok.append(Submission(i.intent_id, (ENV, i.market.ticker), replace(i, count_e2=r.approved_count_e2)))
            else:
                no.append((i.intent_id, r.reason))
        return GateResult(tuple(ok), tuple(no), self.new())

    def on_report(self, report, now):
        if self.w.deliver and isinstance(report.body, Fill):
            f = report.body
            if self.apply(FillBooking(f, self.w.terms), now).status == "applied":
                self.keep("fill", f.fill_id, f.intent_id, self.markets[f.intent_id], f.exec_at_ns, f.exec_at_ns, now)
        elif self.w.deliver and isinstance(report.body, OrderClosed):
            self.apply(report.body, now)
        return self.new()

    def on_account_event(self, event, now):
        self.apply(event.payload, now)


class World:
    """写好行情、意图与结算，再整体回放一次。意图须在整点决定；默认没有延迟。"""

    account, windows, stress = Account, None, 0  # windows 为预留所用的分段费率，默认只有一段

    def __init__(self, fee=FREE, fees=None, grade=lambda t, at: Grade.C, verified=True, cash=1000 * USD, latency=(0, 0, 0), policy=TiePolicy.ADVERSE_FIRST, **venue):
        self.terms, self.fees = terms_from_version(fee, 100), fees or Fees(fee)
        self.grade, self.verified, self.policy, self.settings, self.latency = grade, verified, policy, venue, latency
        self.moves = [(CashMove(ENV, "D0", "external_flow", 0, cash, "ev-dep"), 0)] if cash else []
        self.events, self.plan, self.n, self.deliver, self.done = [], {}, 0, True, None

    def venue(self):
        return SimVenue(data_environment=ENV, rules=lambda t, at: RULES, grade=self.grade, **self.settings)

    def event(self, at, kind, payload=None, ticker="A", seen=None, tier=Tier.V1, stream="s", evidence=None):
        self.n += 1
        available = at if seen is None and tier is not Tier.V3 else seen
        self.events.append(Event(f"{stream}-{ticker}", self.n, kind, (ENV, ticker), at, 1, available, tier, evidence or f"q{self.n}", payload))

    def show(self, at, asks=ASKS, bids=(), **kw):
        self.event(at, Kind.BOOK, Quotes(bids, asks, 0, at, at, "snap", "lane"), **kw)

    def order(self, name, at, side="yes", limit=6000, count=100, ticker="A", tif="ioc", until=None):
        intent = Intent(ENV, name, "S", MarketRef(ticker, f"EV-{ticker}", "SYN", 0, 1, "binary_1usd"), side, limit, count, tif, at, until or at + H, ("x",), None)
        self.plan.setdefault(at, []).append(intent)

    def settle(self, at, value, ticker="A", revision=0, pay=True, seen=None):
        self.event(at, Kind.RESULT, Determination(ENV, ticker, revision, value, at, "ev-r"), ticker, seen, stream="life", evidence="ev-r")
        if pay:
            self.event(at, Kind.FUNDS_AVAILABLE, SettlementPaid(ENV, ticker, revision, at, "ev-p"), ticker, seen, stream="life", evidence="ev-p")

    def go(self):
        if self.done is None:
            config = ReplayConfig(ENV, 0, 3 * D, H, LatencyModel(*self.latency, feed_stress_ns=self.stress), self.policy, 1, {}, {}, "test")
            strategy = FixedIntents(self.plan, config.decision_times()) if self.plan else NeverTrade()
            account = self.account(self)
            result = replay(config, self.events, {}, strategy, self.venue(), account)
            self.done = result, config, account.book, account.facts
        return self.done

    def export(self, days=2, facts=None, **kw):
        result, config, book, mine = self.go()
        source = {k: kw.pop(k) for k in ("result", "config", "events", "venue", "grade", "fees") if k in kw}
        base = Source(result, config, tuple(self.events), self.venue(), self.grade, self.fees)
        args = dict(start_ns=0, end_ns=days * D, group_of=lambda m: m.event_ticker, max_quote_age_ns=10 * D)
        return export_run(book, mine if facts is None else facts, replace(base, **source), **(args | kw))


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
    assert (p.cost_e6, p.net_e6) == (517_500, -517_500) and w.go()[2].net_pnl_e6() == -517_500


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
    w.moves.append((CashMove(ENV, "D1", "external_flow", 0, 50 * USD, "ev-dep"), D + H))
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
    w.order("a", 2 * H)
    w.deliver = False
    run = w.export()
    (o,) = run.orders
    assert (o.filled_e2, o.unfilled_reason) == (0, "fill_not_booked")
    assert run.issues == ("order_not_final: a",)


def resting(until):
    w = World(grade=lambda t, at: Grade.B, gtc="rest")
    w.show(H)
    w.order("a", 2 * H, limit=4500, tif="gtc", until=until)
    w.show(3 * H, asks=((4500, 100),))
    return w


def test_weak_evidence_and_unmodeled_makers_cannot_be_certified():
    """挂单没有新行情也按时到期：有效期含末刻，其后一纳秒恰为评估终点，终结仍在时段内。"""
    w = resting(2 * D - 1)
    run = w.export()
    assert [(f.reason, at) for f, at in w.go()[3] if isinstance(f, OrderClosed)] == [("expired", 2 * D)]
    assert set(run.issues) == {"evidence_below_c: a", "maker_unmodeled: a"}
    assert run.orders[0].visible is None


def test_an_order_outliving_the_period_is_refused():
    """到期晚于评估终点一纳秒：该次回放须用更长的时段评估，不得截去终结。"""
    w = resting(2 * D)
    with pytest.raises(ValueError, match="终点之后"):
        w.export()
    assert w.export(days=3).orders[0].filled_e2 == 0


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
    with pytest.raises(ValueError, match="账本"):
        w.export(facts=w.go()[3][:-1])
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
    w.moves.append((CashMove(ENV, "X", "adjustment", 0, -USD, "ev"), H))
    with pytest.raises(ValueError, match="调整"):
        w.export()


def swap(events, i, asks=None, bids=None):
    """只换某个盘口事件的内容，证据号不变。"""
    p = events[i].payload
    return (*events[:i], replace(events[i], payload=replace(p, asks=asks or p.asks, bids=bids or p.bids)), *events[i + 1:])


def forged(w, change=lambda t: None, manifest=None):
    """改动回放记录并重新求摘要，使摘要本身不露破绽。"""
    r = w.go()[0]
    trace = json.loads(json.dumps(r.trace))
    for t in trace:
        change(t)
    m = r.manifest | (manifest or {})
    return replace(r, trace=tuple(trace), trace_sha256=sha256(lines(trace)), manifest=m, manifest_sha256=sha256(lines([m])))


def traded(**kw):
    w = World(**kw)
    w.show(H)
    w.order("a", 2 * H, count=300)
    return w


def relaid(m, how):
    """只改清单里来源一节的写法，事件与轨迹不动；能自圆其说的都重新求和。"""
    streams = json.loads(json.dumps(m["streams"]))
    name = min(streams)
    if how == "empty":
        return {"streams": {}}
    if how == "empty_resummed":
        return {"streams": {}, "events_sha256": digest({}), "event_count": 0, "stream_order": []}
    if how in ("kinds", "sha256"):
        streams[name][how] = {"trade": streams[name]["count"]} if how == "kinds" else "0" * 64
        return {"streams": streams}
    if how in ("kinds_resummed", "sha256_resummed"):
        streams = relaid(m, how.partition("_")[0])["streams"]
        return {"streams": streams, "events_sha256": digest(streams)}
    if how == "split":
        streams[name]["count"] += 1
        return {"streams": streams, "events_sha256": digest(streams), "event_count": m["event_count"] + 1}
    return {"count": {"event_count": m["event_count"] + 1}, "order": {"stream_order": m["stream_order"][::-1]}, "old": {"schema": "replay-manifest/1"},
            "unknown": {"schema": "replay-manifest/3"}, "no_schema": {"schema": None}}[how]  # fmt: skip


@pytest.mark.parametrize("policy", TiePolicy)
@pytest.mark.parametrize("how", ["empty", "empty_resummed", "kinds", "sha256", "kinds_resummed", "sha256_resummed", "split", "count", "order", "old", "unknown", "no_schema"])
def test_a_manifest_that_contradicts_itself_or_the_events_is_refused(policy, how):
    """G4-STREAM-04。外层摘要已重算，事件与轨迹都没有变。"""
    w = traded(policy=policy)
    w.settle(D, 0)
    manifest = w.go()[0].manifest
    assert len(manifest["stream_order"]) == 2 and w.export().orders
    with pytest.raises(ValueError, match="清单"):
        w.export(result=forged(w, manifest=relaid(manifest, how)))


@pytest.mark.parametrize("policy", TiePolicy)
def test_a_streamed_run_exports_like_one_read_at_once(policy):
    w = traded(policy=policy)
    w.settle(D, 0)
    whole, (result, config, _, _) = w.export(), w.go()
    spans = [replace(e, earliest_ns=e.exchange_at_ns, settled_ns=e.exchange_at_ns + 1) for e in w.events if e.stream == "s-A"]
    w.events, w.done = [*spans, *(e for e in w.events if e.stream != "s-A")], None
    at_once = w.export()
    config, account = w.go()[1], w.account(w)
    fed = replay(config, w.events[len(spans):], {}, FixedIntents(w.plan, config.decision_times()), w.venue(), account, feeds=[Feed("s-A", (ENV, "A"), iter(spans))])
    assert w.export(result=fed) == at_once and at_once.orders == whole.orders


def test_inputs_must_be_the_ones_in_the_manifest():
    """改动最优档、没有吃到的次档、缺事件、换撮合设定、换环境，都不能通过。"""
    w = traded()
    other = tuple(replace(e, entity=("demo", "A")) for e in w.events)  # 另一个环境的同名市场
    changes = [
        {"events": ()}, {"events": swap(w.events, 0, ((5000, 300), (6000, 100)))}, {"events": swap(w.events, 0, ((5000, 200), (6000, 900)))},
        {"venue": SimVenue(data_environment=ENV, rules=lambda t, at: RULES, grade=w.grade, model=FillModel(depth_ppm=500_000))},
        {"config": replace(w.go()[1], tie_policy=TiePolicy.ADVERSE_LAST)},
        {"events": (*w.events, *other)},
    ]  # fmt: skip
    for kw in changes:
        with pytest.raises(ValueError, match="清单|环境"):
            w.export(**kw)
    with pytest.raises(ValueError, match="摘要不符"):
        w.export(result=replace(w.go()[0], trace=w.go()[0].trace[:-1]))


def book_at(t, evidence):
    if t["type"] == "report" and t["report"]["kind"] == "fill":
        t["report"]["body"]["evidence_id"] = evidence


@pytest.mark.parametrize("later", [
    lambda w: w.show(3 * H),  # 内容相同、之后才出现的盘口
    lambda w: (w.event(H + 1, Kind.BOOK_INVALID), w.show(3 * H)),  # 断档期间到达，引用断档之后恢复的盘口
])  # fmt: skip
def test_an_order_cannot_be_matched_to_a_book_that_did_not_exist_yet(later):
    w = World()
    w.show(H)
    later(w)
    w.order("a", 2 * H, count=300)
    with pytest.raises(ValueError, match="重跑得到"):
        w.export(result=forged(w, lambda t: t.update(at_ns=t["at_ns"] + 1) if t["type"] == "arrival" else None))
    if w.go()[2].postings():
        with pytest.raises(ValueError, match="不在该时刻送达"):
            w.export(result=forged(w, lambda t: book_at(t, f"q{w.n}")))


@pytest.mark.parametrize("stop, reason", [(Kind.BOOK_INVALID, "book_invalid"), (Kind.MARKET_HALT, "market_halted"), (Kind.MARKET_CLOSE, "market_closed")])
def test_fills_claimed_during_a_gap_or_after_close_are_refused(stop, reason):
    """真实到达时已断档、停牌或收盘；把没有这一事件时的成交记录搬过来，不能通过。"""
    open_, shut = traded(), traded()
    shut.event(H + 5, stop)
    (o,) = shut.export().orders
    assert (o.filled_e2, o.visible, o.unfilled_reason) == (0, (), reason)
    result, _, book, facts = open_.go()
    claimed = replace(result, manifest=shut.go()[0].manifest, manifest_sha256=shut.go()[0].manifest_sha256)
    shut.done = claimed, shut.done[1], book, facts
    with pytest.raises(ValueError, match="重跑得到"):
        shut.export()


@pytest.mark.parametrize("policy, filled", [(TiePolicy.ADVERSE_FIRST, 50), (TiePolicy.ADVERSE_LAST, 200)])
def test_same_instant_order_follows_the_registered_policy(policy, filled):
    """盘口缩减与请求到达同刻：两种规则各自可复算，互换则拒绝。"""
    w, other = (World(policy=p) for p in (policy, next(p for p in TiePolicy if p != policy)))
    for x in (w, other):
        x.show(H, asks=((5000, 200),))
        x.show(2 * H, asks=((5000, 50),))
        x.order("a", 2 * H, limit=5000, count=200)
    assert w.export().orders[0].filled_e2 == filled
    _, _, book, facts = other.go()
    swapped = replace(other.go()[0], manifest=w.go()[0].manifest, manifest_sha256=w.go()[0].manifest_sha256)
    w.done = swapped, w.done[1], book, facts
    with pytest.raises(ValueError, match="重跑得到"):
        w.export()


def rebuilt(w, facts):
    """账本与事实一起改写，彼此相符，回放记录不变。"""
    book = Book(ENV, 100, True)
    for f, t in facts:
        book.apply(f, t)
    w.done = w.done[0], w.done[1], book, facts
    return w.export()


def settled_at(w):
    return [t for f, t in w.go()[3] if isinstance(f, (Determination, SettlementPaid))]


@pytest.mark.parametrize("setup, delivered", [
    (lambda w: (setattr(w, "stress", 20), w.settle(D, 10_000)), [D + 20] * 2),  # 附加延迟
    (lambda w: (w.settle(D, 0, "B", seen=D + 50), w.settle(D, 10_000)), [D + 50] * 2 + [D] * 2),  # 不同流，互不影响
    (lambda w: (w.settle(D, 10_000, seen=D + 50), w.settle(D + 1, 0, revision=1, seen=D + 10)), [D + 50] * 4),  # 同流前一条推迟，修订随之推迟
    (lambda w: w.settle(D + 30, 10_000, seen=D), [D + 30] * 2),  # 交易所时刻晚于可见时刻
])  # fmt: skip
def test_settlements_are_booked_exactly_when_delivered(setup, delivered):
    w = traded()
    setup(w)
    assert sorted(settled_at(w)) == sorted(delivered) and w.export().issues == ()
    facts = w.go()[3]
    first = next(i for i, (f, _) in enumerate(facts) if isinstance(f, Determination))
    for shift in (-1, 1):
        moved = sorted([*facts[:first], (facts[first][0], facts[first][1] + shift), *facts[first + 1:]], key=lambda x: x[1])
        with pytest.raises(ValueError, match="不在该时刻送达"):
            rebuilt(w, moved)
        w.done = w.done[0], w.done[1], None, facts
    assert rebuilt(w, facts).issues == ()


def test_a_forged_delivery_time_in_the_trace_is_refused():
    w = traded()
    w.stress = 20
    w.settle(D, 10_000)
    with pytest.raises(ValueError, match="重跑得到"):
        w.export(result=forged(w, lambda t: t.update(at_ns=D) if t["type"] == "account_event" else None))


def test_a_delivered_settlement_left_out_of_the_ledger_is_an_issue():
    """账户漏记了亏损的结果：持仓仍按报价计值，但不得认证。"""
    w = traded()
    w.settle(D, 0)
    facts = [x for x in w.go()[3] if not isinstance(x[0], (Determination, SettlementPaid))]
    assert "settlement_not_booked: A" in rebuilt(w, facts).issues


def test_later_events_do_not_change_earlier_valuations():
    def world(*later):
        w = held()
        for act in later:
            act(w)
        return [v for v in w.export(marks=(5 * H, 9 * H)).valuations if v.at_ns <= 9 * H]

    assert world() == world(lambda w: w.show(9 * H + 1, bids=((100, 1),)), lambda w: w.show(8 * H, bids=((9000, 9),), seen=9 * H + 1), lambda w: w.settle(D, 0))


def test_feed_stress_also_delays_the_quotes_used_for_valuation():
    w = held()
    w.stress = 2 * H
    w.show(8 * H, bids=((1000, 500),))
    at = {v.at_ns: v.low_e6 for v in w.export(marks=(9 * H, 10 * H)).valuations}
    assert (at[9 * H], at[10 * H]) == (400_000, 100_000)


@pytest.mark.parametrize("stress, limit, at, basis", [
    (15, 20, 119, "quote"),
    (15, 20, 120, "quote"),  # 年龄恰为上限
    (15, 20, 121, "quote_stale"),
    (15, 10, 115, "quote_stale"),  # 延迟大于上限：送达时已过期
    (15, 10, 120, "quote_stale"),
    (15, 15, 115, "quote"),  # 送达的那一刻
    (0, 20, 120, "quote"),
    (0, 20, 121, "quote_stale"),
])
def test_quote_age_counts_the_feed_delay(stress, limit, at, basis):
    """G5-EVAL-12：附加延迟只推迟送达，不让报价变新。时刻为相对 8 时的纳秒，报价在 100 时可见。"""
    w = held()
    w.stress = stress
    w.show(8 * H + 100, bids=((1000, 500),))
    (v,) = [v for v in w.export(marks=(8 * H + at,), max_quote_age_ns=limit).valuations if v.at_ns == 8 * H + at]
    assert (v.basis, v.low_e6) == (basis, 100_000 if basis == "quote" else 0)


def test_a_quote_dated_in_the_future_waits_for_its_own_time():
    """来源时刻晚于可用时刻：到来源时刻加附加延迟才参与估值，年龄仍从可用时刻起算。"""
    w = held()
    w.stress = 5
    w.show(8 * H + 30, bids=((1000, 500),), seen=8 * H)
    at = {v.at_ns - 8 * H: v.low_e6 for v in w.export(marks=(8 * H + 34, 8 * H + 35)).valuations}
    assert (at[34], at[35]) == (400_000, 100_000)
    at = {v.at_ns - 8 * H: v.basis for v in w.export(marks=(8 * H + 35, 8 * H + 36), max_quote_age_ns=35).valuations}
    assert (at[35], at[36]) == ("quote", "quote_stale")


@pytest.mark.parametrize("names", [("z", "a"), ("a", "z")])
@pytest.mark.parametrize("opened, stopped, basis", [
    ({"at": 3 * H}, {"at": 4 * H}, "market_halt"),
    ({"at": 4 * H}, {"at": 3 * H}, "quote"),  # 停市在前，之后确已重开
    ({"at": 3 * H}, {"at": 3 * H}, "market_halt"),  # 同刻，先后不清，按停市
    ({"at": 3 * H, "seen": 6 * H}, {"at": 4 * H}, "market_halt"),  # 较早的开市迟到
    ({"at": 4 * H}, {"at": 3 * H, "seen": 6 * H}, "quote"),  # 较早的停市迟到
    ({"at": 4 * H}, {"at": None, "seen": 6 * H}, "market_halt"),  # 停市没有来源时间，至迟在可见时发生
    ({"at": 7 * H}, {"at": None, "seen": 6 * H}, "quote"),
])
def test_market_status_does_not_depend_on_stream_names(names, opened, stopped, basis):
    """G5-EVAL-13：开市与停市来自两条流，流名互换后估值不变。"""
    w = held()
    for kind, name, when in ((Kind.MARKET_OPEN, names[0], opened), (Kind.MARKET_HALT, names[1], stopped)):
        w.event(when["at"], kind, seen=when.get("seen", when["at"]), stream=name)
    v = last(w.export())
    assert (v.basis, v.low_e6) == (basis, 400_000 if basis == "quote" else 0)


@pytest.mark.parametrize("seed", range(5))
def test_status_across_many_reconnected_streams_ignores_names_and_input_order(seed):
    """G5-EVAL-14：每次重连换一条流，流名与输入次序打乱。第 9 时停市与开市同刻，先后不清，按停市。"""
    rng = random.Random(seed)
    names = [f"{x:02d}" for x in rng.sample(range(100), 7)]
    w = held()
    for name, (at, kind) in zip(names, [(3, "open"), (5, "halt"), (6, "open"), (9, "open"), (9, "halt"), (11, "open"), (13, "close")], strict=True):
        w.event(at * H, Kind(f"market_{kind}"), stream=name)
    rng.shuffle(w.events)
    run = w.export(marks=[h * H + 1 for h in range(2, 15)])
    basis = {v.at_ns // H: v.basis for v in run.valuations if v.at_ns % H == 1}
    assert basis == {h: "market_halt" if h in (5, 9, 10) else "market_close" if h >= 13 else "quote" for h in range(3, 15)} | {2: "quote"}


@pytest.mark.parametrize("names", [("s", "z"), ("z", "s")])
def test_closing_and_expiry_at_the_same_instant_end_an_order_once(names):
    w = World(gtc="rest")
    w.show(H)
    w.order("a", 2 * H, limit=4500, tif="gtc", until=5 * H - 1)
    w.event(5 * H, Kind.MARKET_CLOSE, stream=names[0])
    w.event(5 * H, Kind.MARKET_HALT, stream=names[1])
    w.export()
    assert [at for f, at in w.go()[3] if isinstance(f, OrderClosed)] == [5 * H]
    assert w.go()[2].balance("cash_available") == 1000 * USD


def test_a_status_never_seen_blocks_certification():
    w = held()
    w.event(3 * H, Kind.MARKET_HALT, tier=Tier.V3, stream="z")
    assert "valuation_below_c: A" in w.export().issues


class ByEvent(Fees):
    """只有赛事 EV-A 有公告。"""

    def fee_as_of(self, environment, series, event, trade_ns, decision_ns):
        return super().fee_as_of(environment, series, event, trade_ns, decision_ns) if event == "EV-A" else Answer(reason="not_yet_available")


def test_a_later_refused_order_cannot_rewrite_the_market():
    """后来一条同名市场、不同赛事的委托因资金不足被拒：此前的费率、分组与估值都不变。"""
    def world(extra):
        w = World(fees=ByEvent(FREE))
        w.show(H, bids=((4000, 500),))
        w.order("a", 2 * H, count=100)
        if extra:
            w.order("z", 5 * H, count=10_000_000)
            i = w.plan[5 * H][0]
            w.plan[5 * H] = [replace(i, market=replace(i.market, event_ticker="EV-Z", count_step_e2=10_000_000))]
        return w

    plain, more = world(False).export(marks=(5 * H,)), world(True).export(marks=(5 * H,))
    assert more.orders[1].unfilled_reason == "ledger:insufficient_shard_cash"
    assert (more.positions, more.valuations) == (plain.positions, plain.valuations) and plain.positions[0].group_id == "EV-A"
    assert "fee_unproven: F0" not in more.issues


def test_an_approved_order_with_another_event_for_the_same_market_is_refused():
    w = World()
    w.show(H)
    w.order("a", 2 * H, count=100)
    w.order("b", 3 * H, count=100)
    i = w.plan[3 * H][0]
    w.plan[3 * H] = [replace(i, market=replace(i.market, event_ticker="EV-Z"))]
    with pytest.raises(ValueError, match="前后不一"):
        w.export()


def test_booked_facts_must_come_from_delivered_reports():
    w = traded(latency=(0, 0, 5))
    w.settle(D, 10_000)
    facts = w.go()[3]
    at = next(i for i, (f, _) in enumerate(facts) if isinstance(f, FillBooking))
    fill, when = facts[at]

    cheaper = FillBooking(replace(fill.fill, yes_price_e4=4900), fill.fee)
    for new, match in (
        ([*facts[:at], (cheaper, when), *facts[at + 1:]], "回报"),
        ([*facts[:at], (fill, when - 1), *facts[at + 1:]], "回报"),
        ([(replace(f, yes_value_e4=0) if isinstance(f, Determination) else f, t) for f, t in facts], "不在该时刻送达"),
        ([(replace(f, intent=replace(f.intent, limit_yes_e4=6100)) if isinstance(f, Reserve) else f, t) for f, t in facts], "没有对应的决策"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            rebuilt(w, new)
    assert rebuilt(w, facts).orders[0].filled_e2 == 300


def test_a_used_venue_or_another_grade_source_is_refused():
    w = traded()
    used = w.venue()
    used.on_submission(Submission("x", (ENV, "A"), w.plan[2 * H][0]), 2 * H)
    with pytest.raises(ValueError, match="尚未用过"):
        w.export(venue=used)
    with pytest.raises(ValueError, match="证据等级"):
        w.export(grade=lambda t, at: Grade.B)


def test_consumption_is_inherited_across_books():
    """公开量先吃掉 150，收缩到 50 再回到 90：只有新增的 40 可用。"""
    w = World()
    w.show(H, asks=((5000, 200),))
    w.order("a", 2 * H, count=150)
    w.show(3 * H, asks=((5000, 50),))
    w.show(4 * H, asks=((5000, 90),))
    w.order("b", 5 * H, count=100)
    assert [o.takes for o in w.export().orders] == [((5000, 150, 0),), ((5000, 40, 50),)]


def test_orders_at_different_limits_are_checked_level_by_level():
    w = World()
    w.show(H, asks=((5000, 100), (5100, 100)))
    for name, limit in (("a", 5000), ("b", 5000), ("c", 5100)):
        w.order(name, 2 * H, limit=limit, count=80)
    run = w.export()
    assert [o.takes for o in run.orders] == [((5000, 80, 0),), ((5000, 20, 80),), ((5100, 80, 0),)]
    assert report(run).max_participation == 1.0


def test_cancelled_resting_orders_are_replayed_too():
    w = World(gtc="rest", latency=(1, 2, 3))
    w.show(H, asks=((5000, 50),))
    w.order("a", 2 * H, limit=5000, count=100, tif="gtc", until=D)
    w.plan[4 * H] = [CancelRequested(ENV, "a", "user")]
    (o,) = w.export().orders
    assert (o.filled_e2, o.unfilled_reason) == (50, "user")


class Guarded(Account):
    """第一次核对到 `after` 之后即自行撤单 a，只撤一次。"""

    after, done = 0, False

    def on_clock(self, now):
        if self.done or now < self.after or "a" not in self.markets:
            return GateResult()
        self.done, fact = True, CancelRequested(ENV, "a", "guard")
        self.apply(fact, now)
        return GateResult((Submission("guard:a", (ENV, "A"), fact),))


@pytest.mark.parametrize("after, cause", [(2 * H + 1, "report"), (5 * H, "decision")])
def test_cancels_sent_by_the_account_itself_are_replayed_too(after, cause):
    """#99：停机撤单不在决策的风控结果里，另记为 guard；到达时刻含同样的附加延迟。"""
    w = World(gtc="rest", latency=(1, 2, 3, 1000))
    w.account = lambda world: type("G", (Guarded,), {"after": after})(world)
    w.show(H, asks=((5000, 50),))
    w.order("a", 2 * H, limit=5000, count=100, tif="gtc", until=D)
    (o,) = w.export().orders
    (g,) = [t for t in w.go()[0].trace if t["type"] == "guard"]
    assert (g["cause"], o.filled_e2, o.unfilled_reason) == (cause, 50, "user")
    with pytest.raises(ValueError, match="没有同一时刻"):
        refiled(w, lambda trace: next(t for t in trace if t["type"] == "guard")["submissions"][0]["body"].update(evidence_id="other"))
    with pytest.raises(ValueError, match="不符"):
        refiled(w, lambda trace: [t for t in trace if t["type"] != "guard"])


def guarded(after, latency=(1, 2, 3, 1000)):
    w = World(gtc="rest", latency=latency)
    w.account = lambda world: type("G", (Guarded,), {"after": after})(world)
    w.show(H, asks=((5000, 50),))
    w.order("a", 2 * H, limit=5000, count=100, tif="gtc", until=D)
    return w


@pytest.mark.parametrize("after, causes", [(2 * H + 1, ("decision", "account_event", "timer", None)), (5 * H, ("report", "account_event", "x"))])
def test_a_guard_cancel_must_follow_what_triggered_it(after, causes):
    """G5-EVAL-105-02：触发来源须就是紧邻的那次送达或决策。"""
    for cause in causes:
        with pytest.raises(ValueError, match="触发"):
            refiled(guarded(after), lambda trace, cause=cause: next(t for t in trace if t["type"] == "guard").update(cause=cause))


def test_a_guard_cancel_cannot_change_place():
    """同刻移到决策之后，到达时刻与结果都不变，引擎却从不这样记。"""
    def move(trace):
        i = next(i for i, t in enumerate(trace) if t["type"] == "guard")
        assert trace[i + 1]["type"] == "decision"
        trace[i], trace[i + 1] = trace[i + 1], trace[i]
    with pytest.raises(ValueError, match="触发"):
        refiled(guarded(5 * H), move)


class Again(Guarded):
    """撤单先于委托到达而被拒后补撤，共撤 `times` 次；账本只记第一次。"""

    times, sent = 2, 0

    def on_clock(self, now):
        if "a" not in self.markets or self.sent == self.times or self.sent and now < self.after + self.sent * H:
            return GateResult()
        fact = CancelRequested(ENV, "a", "guard")
        if not self.sent:
            self.apply(fact, now)
        self.sent += 1
        return GateResult((Submission(f"guard:a:{self.sent}", (ENV, "A"), fact),))


@pytest.mark.parametrize("times, limit, ok", [(2, None, True), (3, None, True), (3, 2, False)])
def test_repeated_guard_cancels_are_replayed_within_the_limit(times, limit, ok):
    """补撤没有新的账本事实，但此前须已请求撤单；次数不得超过运行配置的上限。"""
    w = guarded(0)
    w.account = lambda world: type("A", (Again,), {"after": 2 * H, "times": times})(world)
    w.go()
    if ok:
        (o,) = w.export().orders
        assert o.unfilled_reason == "user" and sum(len(t["submissions"]) for t in w.go()[0].trace if t["type"] == "guard") == times
        return
    result, config, *_ = w.go()
    manifest = result.manifest | {"max_guard_cancels": limit}
    with pytest.raises(ValueError, match="上限"):
        w.export(result=replace(result, manifest=manifest, manifest_sha256=sha256(lines([manifest]))), config=replace(config, max_guard_cancels=limit))


def test_a_guard_cannot_cancel_an_order_never_sent_or_in_another_market():
    for change, match in (({"entity": [ENV, "B"]}, "市场"), ({"body": {"environment": ENV, "intent_id": "zzz", "evidence_id": "guard"}}, "没有同一时刻")):
        with pytest.raises(ValueError, match=match):
            refiled(guarded(5 * H), lambda trace, change=change: next(t for t in trace if t["type"] == "guard")["submissions"][0].update(change))


def test_the_account_itself_may_only_cancel():
    """把策略的委托改记成账户自行发出的，拒绝。"""
    w = held()

    def edit(trace):
        gate = next(t for t in trace if t["type"] == "gate" and t["submissions"])
        gate.update(type="guard", cause="decision")
    with pytest.raises(ValueError, match="没有对应的决策与风控结果"):
        refiled(w, edit)

    def copy(trace):
        gate = next(t for t in trace if t["type"] == "gate" and t["submissions"])
        i = next(i for i, t in enumerate(trace) if t["type"] == "report" and t["report"]["kind"] == "closed")
        return [*trace[: i + 1], gate | {"type": "guard", "cause": "report"}, *trace[i + 1 :]]
    with pytest.raises(ValueError, match="获批的预留或撤单"):
        refiled(w, copy)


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
    w = held(fees=Fees((replace(FREE, effective_to_ns=4 * H), 0), version("G", since=4 * H, status="scenario")))
    w.terms = terms_from_version(replace(FREE, effective_to_ns=4 * H), 100)
    run = w.export()
    assert w.go()[2].certification_issues() == [] and run.issues == ("scenario_exit_fee: G",)
    r = report(run)
    assert not r.certifiable and "net_daily_mean_lower_e6" not in metrics(r) and r.daily_mean.lower is not None
    assert "net_daily_mean_lower_e6" in metrics(report(held().export()))


def test_a_known_fee_version_cannot_carry_other_content():
    w = held()
    with pytest.raises(ValueError, match="费率版本"):
        w.export(fees=Fees(FREE, (version("F0", "0.01"), 3 * H)))


def test_an_exit_fee_counts_only_once_announced():
    """费率自 4 时起生效，6 时才公布：5 时估值没有可用费率，7 时才有，且须带证据。"""
    old = replace(FREE, effective_to_ns=4 * H)
    w = held(fees=Fees(old, (version("N", since=4 * H), 6 * H)))
    w.terms = terms_from_version(old, 100)
    at = {v.at_ns: v for v in w.export(marks=(5 * H, 7 * H)).valuations}
    assert (at[5 * H].basis, at[5 * H].low_e6, at[5 * H].high_e6) == ("exit_fee_unknown", 0, 1_000_000)
    assert (at[7 * H].low_e6, at[7 * H].fee_evidence_id, at[7 * H].fee_available_at_ns) == (400_000, "fee-N", 6 * H)


OTHER = {"scope_ticker": "OTHER"}


@pytest.mark.parametrize("change, value", [
    ({"available_at_ns": 10 * D}, {}), ({"available_at_ns": None}, {}), ({"available_at_ns": 1.0}, {}), ({"available_at_ns": True}, {}),
    ({"evidence_id": None}, {}), ({"tier": "V3"}, {}), ({}, OTHER), ({}, OTHER | {"scope": "event"}), ({}, {"effective_from_ns": 9 * D}), ({}, {"status": "ok"}),
])  # fmt: skip
@pytest.mark.parametrize("since", [0, 3 * H])
def test_fee_answers_that_break_the_contract_are_refused(change, value, since):
    """证据、时刻、系列或赛事、生效区间、状态任一不符即拒绝；坏答案只在入场之后的估值中出现也一样。"""

    class Broken(Fees):
        def fee_as_of(self, *a):
            good = super().fee_as_of(*a)
            return replace(good, value=replace(good.value, **value), **change) if a[-1] >= since else good

    w = held()
    w.go()
    with pytest.raises(ValueError, match="不合约定"):
        w.export(fees=Broken(FREE), marks=(4 * H,))


def test_an_entry_fee_nobody_announced_is_an_issue():
    """入账自称已核实，成交送达时却查不到这份公告。"""
    run = held(fees=Fees((FREE, 5 * H))).export()
    assert run.issues == ("fee_unproven: F0", "reserve_fee_unproven: a")


@pytest.mark.parametrize("announced, issues", [(2 * H, ()), (2 * H + 1, ("reserve_fee_unproven: a",))])
def test_reserve_fees_must_be_public_at_the_decision(announced, issues):
    """成交 10 纳秒后才送达，那时公告已出，成交费率可证；预留在 2 时整，晚一纳秒公布就不算。"""
    w = held(latency=(0, 0, 10), fees=Fees((FREE, announced)))
    assert w.export().issues == issues


def test_every_segment_of_the_reserve_window_is_checked():
    """有效期 2 至 3 时，2 时半换费率。后一段决策时尚未公布，或公布的是另一费率、另一状态，都不可认证。"""
    half = 2 * H + H // 2
    first, second = replace(FREE, effective_to_ns=half), version("N", since=half)

    def issues(*rows):
        w = held(fees=Fees(*rows))
        w.windows = tuple(terms_from_version(v, 100) for v in (first, second))
        return w.export().issues
    assert issues(first, second) == ()
    for later in ((second, 2 * H + 1), version("M", "0.01", since=half), replace(second, status="scenario"), version("N", since=half + 1)):
        assert "reserve_fee_unproven: a" in issues(first, later)
    # 同一段历史，决策之后才公布的另一种后续不影响结论
    assert "reserve_fee_unproven: a" not in issues(first, second, (version("M", since=9 * H), 5 * H))


def test_only_approved_orders_of_the_approved_size_may_be_sent():
    """账本只批准一部分，记录却称按原数量发出；或发出未获批准的，或获批却没有发出。限价低于行情，始终没有成交。"""
    w = World(cash=USD // 2)
    w.show(H)
    w.order("a", 2 * H, limit=4900, count=200)
    w.order("b", 2 * H, limit=4900, count=200)
    assert [o.unfilled_reason for o in w.export().orders] == ["insufficient_depth", "ledger:insufficient_shard_cash"]

    class Loose(Account):
        """账本照记，但发送时不理会批准结果。"""

        def on_intents(self, intents, now):
            super().on_intents(intents, now)
            return GateResult(tuple(Submission(i.intent_id, (ENV, "A"), i) for i in intents if i.intent_id in self.w.sends))

    for sends in (("a",), ("a", "b"), ()):
        bad = World(cash=USD // 2)
        bad.account, bad.sends = Loose, sends
        bad.show(H)
        bad.order("a", 2 * H, limit=4900, count=200)
        bad.order("b", 2 * H, limit=4900, count=200)
        with pytest.raises(ValueError, match="批准"):
            bad.export()
    refused = World(cash=0)
    refused.account, refused.sends = Loose, ("a",)
    refused.show(H)
    refused.order("a", 2 * H)
    with pytest.raises(ValueError, match="获批"):
        refused.export()


@pytest.mark.parametrize("bad", [1.0, True])
def test_times_must_be_integers(bad):
    with pytest.raises(ValueError, match="整数"):
        held().export(marks=(bad,))


def test_fee_status_is_judged_at_each_use():
    """同一版本后来公布了终点不算变化；核实状态后来降级则列为问题。"""
    ending, doubtful = replace(FREE, effective_to_ns=9 * D), replace(FREE, status="scenario")
    assert held(fees=Fees(FREE, (ending, 3 * H))).export().issues == ()
    assert held(fees=Fees(FREE, (doubtful, 3 * H))).export().issues == ("scenario_exit_fee: F0",)
    assert set(held(fees=Fees(doubtful)).export().issues) == {"fee_unproven: F0", "reserve_fee_unproven: a", "scenario_exit_fee: F0"}


@pytest.mark.parametrize("low", [Grade.B, Grade.A, Grade.UNUSABLE])
def test_a_weak_final_quote_blocks_certification(low):
    """入场时证据为 C 级，期末估值时行情降级。"""
    run = held(grade=lambda t, at: Grade.C if at < D else low).export()
    assert run.issues == ("valuation_below_c: A",) and "net_daily_mean_lower_e6" not in metrics(report(run))


def test_quotes_count_only_once_visible():
    """2 时发生、9 时才可见的下跌，3 时估值仍用旧报价；没有可用时刻的盘口从不用于估值。"""
    w = held()
    w.show(2 * H, bids=((1000, 500),), seen=9 * H)
    at = {v.at_ns: v.low_e6 for v in w.export(marks=(3 * H, 10 * H)).valuations}
    assert (at[3 * H], at[10 * H]) == (400_000, 100_000)
    w = held()
    w.show(3 * H, bids=((9000, 500),), tier=Tier.V3)
    run = w.export()
    assert last(run).evidence_id == "q1" and run.issues == ("valuation_below_c: A",)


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
    wider = held()
    wider.show(3 * H, bids=((4000, 500), (3000, 101)))
    dearer = held(fees=Fees(FREE, (version("G"), 5 * H)))
    dearer.show(3 * H, bids=((4000, 500), (3000, 100)))
    changed = [
        wider.export(),  # 只有没有用到的次档不同
        w.export(marks=(9 * H,)),
        w.export(group_of=lambda m: "other"),
        dearer.export(),
        w.export(max_quote_age_ns=9 * D),
    ]
    assert {r.ledger_digest for r in changed} == {base.ledger_digest}
    assert len({r.input_digest for r in (base, *changed)}) == 6
    assert w.export() == base and report(base).input_digest == base.input_digest


# 时刻边界


def test_a_fill_at_the_first_instant_is_not_hidden_in_the_opening_value():
    w = World(fee=FEES)
    w.show(-H)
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
    w = World(fee=FEES, latency=(0, 0, 23 * H))
    w.show(H)
    w.order("a", 2 * H, count=100)
    run = w.export()
    assert report(run).daily_net_e6 == (0, -517_500) and run.positions[0].opened_at_ns == D + H
    assert run.issues == ()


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


def refiled(w, edit, **config):
    """改写记录并重算外层摘要。`edit` 收到各条费率依据所在的记录。"""
    result = w.go()[0]
    trace, manifest = json.loads(json.dumps(result.trace)), json.loads(json.dumps(result.manifest))
    trace = [t | {"seq": n} for n, t in enumerate(edit(trace) or trace)]
    manifest["account"]["config"].update(config)
    return w.export(result=replace(result, trace=tuple(trace), trace_sha256=sha256(lines(trace)), manifest=manifest, manifest_sha256=sha256(lines([manifest]))))


def fee_rows(trace):
    return [r for t in trace if t["type"] == "evidence" for r in t["rows"]]


@pytest.mark.parametrize("which", [0, 1])  # 预留、成交
@pytest.mark.parametrize("change", [
    {"evidence_id": "another-notice"}, {"available_at_ns": 1}, {"known_as_of_ns": 3 * H}, {"tier": "V2"}, {"status_reason": "x"}, {"fee_environment": "other"},
    {"fee_version_id": "F1"}, {"taker_rate": "0.01"}, {"ref": "x"}, {"intent_id": "x"}, {"used_for": "x"}, {"note": "x"},
])  # fmt: skip
def test_fee_use_in_the_record_must_match_the_table(which, change):
    """G3-FEE-06：金额与费率都不变，只换公告出处或证据时点，并重算外层摘要，也拒绝。"""
    w = held()
    assert [r["used_for"] for r in fee_rows(w.go()[0].trace)] == ["reserve", "fill"] and refiled(w, lambda t: None) == w.export()
    with pytest.raises(ValueError, match="费率依据"):
        refiled(w, lambda t: fee_rows(t)[which].update(change))


@pytest.mark.parametrize("edit", [
    lambda trace: [t for t in trace if t["type"] != "evidence"],
    lambda trace: [x for t in trace for x in ([t, t] if t["type"] == "evidence" else [t])],
    lambda trace: [*(t for t in trace if t["type"] != "evidence"), *(t for t in trace if t["type"] == "evidence")],
    lambda trace: [t | {"cause": "account_event"} if t["type"] == "evidence" else t for t in trace],
])  # fmt: skip
def test_fee_use_cannot_be_dropped_repeated_or_moved(edit):
    with pytest.raises(ValueError, match="费率依据"):
        refiled(held(), edit)


def regroup(trace, *moves):
    """各条依据记录改放到另一条记录之后，`cause` 随之改写。`moves` 为 (第几条依据, 新的前一条的条件)；条件为空即并入前一条依据。"""
    notes = [t for t in trace if t["type"] == "evidence"]
    for n, where in moves:
        note = notes[n]
        trace.remove(note)
        if where is None:
            notes[n - 1]["rows"] += note["rows"]
            continue
        i = next(i for i, t in enumerate(trace) if where(t))
        trace.insert(i + 1, note | {"cause": trace[i]["type"]})
    return trace


@pytest.mark.parametrize("moves", [
    [(0, lambda t: t["type"] == "decision" and t["intents"])],  # 引擎先记下决策，再由风控产生预留的依据
    [(1, None)],  # 成交的依据并入同刻的预留
    [(1, lambda t: t["type"] == "report" and t["report"]["kind"] == "accepted")],  # 同刻的另一条回报
    [(1, lambda t: t["type"] == "report" and t["report"]["kind"] == "closed")],
    [(0, lambda t: t["type"] == "report" and t["report"]["kind"] == "fill"), (1, None)],  # 预留的依据并入成交
])  # fmt: skip
def test_fee_use_belongs_to_the_callback_that_produced_it(moves):
    """G3-FEE-06：行、金额、时刻与先后都不变，只改挂到同一时刻的别的记录，也拒绝。"""
    w = held()
    kinds = [t["type"] if t["type"] != "report" else t["report"]["kind"] for t in w.go()[0].trace if t["at_ns"] == 2 * H]
    assert kinds == ["decision", "gate", "evidence", "arrival", "accepted", "fill", "evidence", "closed"]
    with pytest.raises(ValueError, match="费率依据|没有紧跟决策"):
        refiled(w, lambda trace: regroup(trace, *moves))


def decided(trace, at):
    return next(t for t in trace if t["type"] == "decision" and t["at_ns"] == at)


@pytest.mark.parametrize("edit", [
    lambda i: {"environment": ENV, "intent_id": "a", "evidence_id": "s"},  # 策略只要求撤单，实际却新开仓
    lambda i: i | {"outcome_side": "no"}, lambda i: i | {"limit_yes_e4": 5900}, lambda i: i | {"count_e2": 200}, lambda i: i | {"count_e2": 50},
    lambda i: i | {"tif": "fok"}, lambda i: i | {"strategy_id": "T"}, lambda i: i | {"subaccount": False}, lambda i: i | {"intent_id": "b"},
])  # fmt: skip
def test_a_reserve_needs_the_very_intent_the_strategy_gave(edit):
    """G3-FEE-06：标识相同不够，类型与原始内容（含缩量前的数量）须与决策逐字相同。"""
    def change(trace):
        t = decided(trace, 2 * H)
        t["intents"] = [edit(i) for i in t["intents"]]
    with pytest.raises(ValueError, match="没有对应的决策与风控结果"):
        refiled(held(), change)


@pytest.mark.parametrize("keep", ["first", "second"])
def test_a_repeated_callback_leaves_the_reserve_without_a_unique_owner(keep):
    """同刻重复的决策与风控结果，不论请求留在哪一份，依据移到后一份即拒绝。"""
    def repeat(trace):
        i = trace.index(decided(trace, 2 * H))
        decision, gate, note = trace[i : i + 3]
        assert (gate["type"], note["type"]) == ("gate", "evidence")
        empty = gate | {"submissions": []}
        pair = (gate, empty) if keep == "first" else (empty, gate)
        return [*trace[:i], decision, pair[0], decision, pair[1], note, *trace[i + 3 :]]
    with pytest.raises(ValueError, match="不止一次"):
        refiled(held(), repeat)


def batch(cash=1000 * USD):
    """同一决策：新单 a、b，并撤掉 a。"""
    w = World(cash=cash, latency=(1, 2, 3), gtc="rest")
    w.show(H)
    w.order("a", 2 * H, limit=4900, tif="gtc", until=D)
    w.plan[2 * H].append(CancelRequested(ENV, "a", "s"))
    w.order("b", 2 * H)
    return w


def test_a_batch_may_hold_orders_and_a_cancel_of_the_same_name():
    w = batch()
    assert [s["request_id"] for s in next(t for t in w.go()[0].trace if t["type"] == "gate")["submissions"]] == ["a", "cancel:a", "b"]
    run = w.export()
    assert [(o.requested_e2, o.filled_e2) for o in run.orders] == [(100, 0), (100, 100)] and run.issues == ()


@pytest.mark.parametrize("edit", [
    lambda i: i[:1] + i[2:],  # 决策里没有撤单
    lambda i: [i[0], i[1] | {"evidence_id": "other"}, i[2]],
    lambda i: [i[0], i[1] | {"intent_id": "b"}, i[2]],
])  # fmt: skip
def test_a_strategy_cancel_needs_the_cancel_the_strategy_gave(edit):
    def change(trace):
        t = decided(trace, 2 * H)
        t["intents"] = edit(t["intents"])
    with pytest.raises(ValueError, match="撤单不在该次决策中"):
        refiled(batch(), change)


def test_an_empty_decision_has_no_gate():
    """G5-EVAL-105-02：账户自行撤单改挂到空决策之后的风控结果，会绕开次数上限。引擎在空决策后从不询问账户。"""
    w = guarded(5 * H, latency=(1, 2, 3))
    w.export()

    def move(trace):
        i = next(i for i, t in enumerate(trace) if t["type"] == "guard")
        assert trace[i + 1]["type"] == "decision" and not trace[i + 1]["intents"]
        gate = {"type": "gate", "at_ns": trace[i]["at_ns"], "submissions": trace[i]["submissions"], "rejections": []}
        return [*trace[:i], trace[i + 1], gate, *trace[i + 2 :]]
    with pytest.raises(ValueError, match="空决策"):
        refiled(w, move)


def test_a_group_of_rows_cannot_be_split_or_reordered():
    """有效期跨两段费率时，预留的两行须在同一条依据里，次序不变。"""
    half = 2 * H + H // 2
    first, second = replace(FREE, effective_to_ns=half), version("N", since=half)
    w = held(fees=Fees(first, second))
    w.windows = tuple(terms_from_version(v, 100) for v in (first, second))
    assert len(next(t for t in w.go()[0].trace if t["type"] == "evidence")["rows"]) == 2 and w.export().issues == ()

    def split(trace):
        i = next(i for i, t in enumerate(trace) if t["type"] == "evidence")
        a, b = trace[i]["rows"]
        return [*trace[:i], trace[i] | {"rows": [a]}, trace[i] | {"rows": [b]}, *trace[i + 1 :]]
    for edit in (split, lambda trace: next(t for t in trace if t["type"] == "evidence")["rows"].reverse()):
        with pytest.raises(ValueError, match="费率依据"):
            refiled(w, edit)


def test_times_in_the_evidence_keep_their_type():
    """整数 0 与布尔 false 相等，却不是同一份内容。"""
    with pytest.raises(ValueError, match="费率依据"):
        refiled(held(), lambda t: fee_rows(t)[0].update(available_at_ns=False))


@pytest.mark.parametrize("bad", ["", "abc", "g" * 64, "A" * 64, "0" * 63, True, 0])
@pytest.mark.parametrize("factor", ["1", "2"])
def test_a_malformed_fee_table_digest_is_not_a_binding(bad, factor):
    """两侧同为空串等无效值不算绑定；放大后也不能变成有效摘要。"""
    def table(sha256):
        made = Fees(FREE)
        made.sha256 = sha256
        return made
    with pytest.raises(ValueError, match="SHA-256"):
        w = held(fees=Stress(fee=factor).fees(table(bad)))
        w.terms = terms_from_version(w.fees.fee_as_of(ENV, "SYN", "E", 0, 0).value, 100)
        w.export()
    with pytest.raises(ValueError, match="SHA-256"):  # 只有账户一侧无效
        refiled(held(), lambda t: None, fees_sha256=bad)


def test_the_fee_table_must_be_the_one_the_account_used():
    """答案逐条相同而内容摘要不同的表也不是同一张；没有摘要可比的不可认证。"""
    with pytest.raises(ValueError, match="费率表"):
        held().export(fees=Fees(FREE, (version("G", since=9 * D), 9 * D)))
    assert refiled(held(), lambda t: None, fees_sha256=None).issues == ("fee_table_unbound",)
    bare = Fees(FREE)
    del bare.sha256
    assert held().export(fees=bare).issues == ("fee_table_unbound",)
    with pytest.raises(ValueError, match="费率依据"):  # 没有摘要时，写下的依据仍须相符
        refiled(held(), lambda t: fee_rows(t)[0].update(evidence_id="x"), fees_sha256=None)
