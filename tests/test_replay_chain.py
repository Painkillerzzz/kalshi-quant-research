"""回放、模拟撮合与账本联调：一条固定意图从决策到资金到账，全程用正式实现。

账户一侧用最薄的接入（预留即批准），风控与订单状态机合入后替换。金额取自 docs/replay-and-ledger.md 的手算样例 F1。
"""

from dataclasses import replace

import pytest
from replay_stubs import ENV, MS, visible_books

from kqr.book.types import Book as Depth
from kqr.ledger.book import Book as Ledger
from kqr.ledger.types import CancelRequested, CashMove, Determination, FeeTerms, Fill, FillBooking, Intent, MarketRef, OrderClosed, Reserve, SettlementPaid
from kqr.replay.api import Event, GateResult, Kind, LatencyModel, Submission, Tier, TiePolicy
from kqr.replay.baselines import FixedIntents, NeverTrade
from kqr.replay.engine import ReplayConfig, replay, tie_sensitivity
from kqr.sim.evidence import Grade
from kqr.sim.taker import PriceGrid
from kqr.sim.venue import MarketRules, SimVenue

TICKER = "KXSYN-A"
REF = MarketRef(TICKER, "KXSYN", "KXSYN", 0, 1, "binary")
FEE = FeeTerms("fee-1", "0.07", "0", 0, None, "scenario")
RULES = MarketRules(PriceGrid(((0, 10_000, 100),)), 1, 0, 5000 * MS)
CASH = 100_000_000


class LedgerAccount:
    def __init__(self):
        self.ledger, self.results = Ledger(ENV, 100, False), []
        self.ledger.views = self.views = {}
        self.ledger.apply(CashMove(ENV, "deposit", "external_flow", 0, CASH, "synthetic"), 0)
        self.config = {"cash_e6": CASH, "precision_e6": 100, "fee": FEE}

    def view(self, now_ns):
        self.views[now_ns] = self.ledger.shard(0).available_e6
        return self.ledger.shard(0), tuple(self.ledger.positions().items())

    def on_intents(self, intents, now_ns):
        ok, no = [], []
        for i in intents:
            if isinstance(i, CancelRequested):
                self.ledger.apply(i, now_ns)
                ok.append(Submission(f"cancel:{i.intent_id}", (ENV, TICKER), i))
                continue
            r = self.ledger.apply(Reserve(i, (FEE,), False, i.intent_id), now_ns)
            ok.append(Submission(i.intent_id, (ENV, i.market.ticker), i)) if r.status == "applied" else no.append((i.intent_id, r.reason))
        return GateResult(tuple(ok), tuple(no))

    def on_report(self, report, now_ns):
        fact = FillBooking(report.body, FEE) if isinstance(report.body, Fill) else report.body
        if isinstance(fact, (FillBooking, OrderClosed)):
            self.results.append(self.ledger.apply(fact, now_ns).status)

    def on_account_event(self, event, now_ns):
        self.results.append(self.ledger.apply(event.payload, now_ns).status)


def event(seq, ms, seen, kind, payload=None, stream="book"):
    return Event(stream, seq, kind, (ENV, TICKER), ms * MS, MS, seen * MS, Tier.V1, f"{stream}:{seq}", payload)


def depth(*asks):
    return Depth(((5000, 1000),), asks, 0, 0, None, "snap", "lane")


F1 = depth((5400, 200), (5600, 300))


def market(*extra):
    return [event(1, 100, 150, Kind.BOOK, F1), *extra,
            event(1, 6000, 6100, Kind.RESULT, Determination(ENV, TICKER, 0, 10_000, 6000 * MS, "r"), "life"),
            event(2, 7000, 7100, Kind.FUNDS_AVAILABLE, SettlementPaid(ENV, TICKER, 0, 7000 * MS, "p"), "life")]  # fmt: skip


def intent(name="i1", count=400, tif="ioc"):
    return Intent(ENV, name, "fixed", REF, "yes", 5500, count, tif, 1000 * MS, 2000 * MS, ("synthetic",), None)


def run(events, *intents, policy=TiePolicy.ADVERSE_FIRST, later=None, gtc="reject", account=None, venue_type=SimVenue, latency=None, seed=1):
    cfg = ReplayConfig(ENV, 1000 * MS, 9000 * MS, 1000 * MS, latency or LatencyModel(10 * MS, 40 * MS, 30 * MS), policy, seed, {}, {"book": "0" * 64}, "test")
    strategy = FixedIntents({1000 * MS: intents, **(later or {})}, cfg.decision_times()) if intents else NeverTrade()
    account = account or LedgerAccount()
    venue = venue_type(data_environment=ENV, rules=lambda *_: RULES, grade=lambda *_: Grade.C, gtc=gtc)
    r = replay(cfg, events, {"book": visible_books(events)}, strategy, venue, account)
    account.ledger.audit()
    return r, account.ledger, venue


def cash(ledger):
    return ledger.shard(0).available_e6, ledger.shard(0).reserved_e6


def test_固定意图从决策到资金到账与手算一致():
    r, ledger, _ = run(market(), intent())
    # 成 2 撤 2，现金变动 −1.114800；结算为 YES，到账 2 美元
    assert cash(ledger) == (CASH - 1_114_800 + 2_000_000, 0)
    assert ledger.positions() == {}
    assert [t["type"] for t in r.trace if t["type"] != "decision"] == ["gate", "arrival", "report", "report", "report", "account_event", "account_event"]


def test_每一笔现金变动都能反查到运行记录中的证据():
    r, ledger, _ = run(market(), intent())
    seen = {t["report"]["report_id"] for t in r.trace if t["type"] == "report"} | {"r", "p", "i1", "synthetic", "book:1"}
    assert {e.evidence_id for e in ledger.entries} <= seen


def test_永不交易的现金不变():
    r, ledger, venue = run(market())
    assert cash(ledger) == (CASH, 0) and venue.records() == () and len(ledger.entries) == 1


def test_重跑得到逐字节相同的记录与分录():
    a, b = run(market(), intent()), run(market(), intent())
    assert (a[0].manifest_sha256, a[0].trace_sha256) == (b[0].manifest_sha256, b[0].trace_sha256)
    assert [e.to_row() for e in a[1].entries] == [e.to_row() for e in b[1].entries]


def test_同一决策的两条意图不能重复消耗同一深度():
    _, ledger, venue = run(market(), intent("a", 200), intent("b", 200))
    assert [r.filled_e2 for r in venue.records()] == [200, 0]


def test_到达同毫秒深度减少时两种规则给出区间():
    shrink = event(2, 1050, 1100, Kind.BOOK, depth((5400, 50), (5600, 300)))
    s = tie_sensitivity(lambda p: run(market(shrink), intent(), policy=p)[0])
    assert not s.identical
    got = {p: sum(t["report"]["body"]["count_e2"] for t in r.trace if t["type"] == "report" and t["report"]["kind"] == "fill") for p, r in s.results.items()}
    assert got == {TiePolicy.ADVERSE_FIRST: 50, TiePolicy.ADVERSE_LAST: 200}


@pytest.mark.parametrize("policy", TiePolicy)
def test_断档期间到达不成交且预留如数释放(policy):
    gap = event(2, 990, 3000, Kind.BOOK_INVALID)
    _, ledger, venue = run(market(gap), intent(), policy=policy)
    assert venue.record("i1").cause == "book_invalid" and cash(ledger) == (CASH, 0)


def test_结果公布到资金到账之间资金不可用():
    _, ledger, _ = run(market(), intent())
    available = {ms: ledger.views[ms * MS] for ms in (1000, 2000, 7000, 8000)}
    assert available == {1000: CASH, 2000: CASH - 1_114_800, 7000: CASH - 1_114_800, 8000: CASH - 1_114_800 + 2_000_000}


def test_挂单余量在撤单确认送达前一直冻结():
    """3000 毫秒请求撤单，3050 到达交易所，3080 送达本方。请求发出不释放预留，确认送达才释放。"""

    class Watch(LedgerAccount):
        def on_report(self, report, now_ns):
            before = self.ledger.shard(0).reserved_e6
            super().on_report(report, now_ns)
            moves.append((now_ns // MS, report.kind, before > 0, self.ledger.shard(0).reserved_e6 > 0))

    moves = []
    later = {3000 * MS: (CancelRequested(ENV, "i1", "user"),)}
    order = replace(intent(tif="gtc"), valid_until_ns=4900 * MS)
    _, ledger, venue = run(market(), order, later=later, gtc="rest", account=Watch())
    assert moves == [(1080, "accepted", True, True), (1080, "fill", True, True), (1080, "rested", True, True), (3080, "closed", True, False)]
    assert venue.record("i1").closed_at_ns == 3050 * MS and ledger.order("i1").cancel_requested
    assert cash(ledger) == (CASH - 1_114_800 + 2_000_000, 0)


def test_撤销已终结的委托不改变资金():
    later = {3000 * MS: (CancelRequested(ENV, "i1", "user"),)}
    r, ledger, _ = run(market(), intent(), later=later)
    assert [t["report"]["kind"] for t in r.trace if t["type"] == "report"][-1] == "cancel_rejected"
    assert cash(ledger) == (CASH - 1_114_800 + 2_000_000, 0)


# G4-RPL-04：预演不改变状态，乱序回报与撤单竞争


class TwiceVenue(SimVenue):
    """每次预演都多做一遍并核对，前后快照必须相同。"""

    previews = 0

    def _state(self):
        return repr(sorted((k, vars(m) | {"consumed": m.consumed._taken}) for k, m in self._markets.items())), repr(self._records), repr(self._report_count)

    def preview(self, submission, events, at_ns):
        before = self._state()
        a, b = super().preview(submission, events, at_ns), super().preview(submission, events, at_ns)
        assert a == b and self._state() == before
        self.previews += 1
        return a


@pytest.mark.parametrize("policy", TiePolicy)
def test_同刻多单反复预演不改变深度与冻结且每笔只记一次(policy):
    ties = event(2, 1050, 1100, Kind.BOOK, depth((5400, 250), (5600, 300)))
    orders = intent("a", 200), intent("b", 200)
    plain_run, twice = run(market(ties), *orders, policy=policy), run(market(ties), *orders, policy=policy, venue_type=TwiceVenue)
    assert twice[2].previews == 2
    assert plain_run[0].trace_sha256 == twice[0].trace_sha256 and plain_run[1].snapshot() == twice[1].snapshot()
    fills = [t["report"]["report_id"] for t in twice[0].trace if t["type"] == "report" and t["report"]["kind"] == "fill"]
    assert len(fills) == len(set(fills)) == len(twice[1].postings())
    assert sum(r.filled_e2 for r in twice[2].records()) <= 250


def jittered(seed, *orders, **kw):
    return run(market(), *orders, latency=LatencyModel(10 * MS, 40 * MS, 30 * MS, jitter_ns=20 * MS), seed=seed, **kw)


def test_回报乱序送达不改变最终账():
    ordered = run(market(), intent())[1].snapshot()
    kinds = set()
    for seed in range(20):
        r, ledger, _ = jittered(seed, intent())
        kinds.add(tuple(t["report"]["kind"] for t in r.trace if t["type"] == "report"))
        assert ledger.snapshot() == ordered
    assert any(k.index("closed") < k.index("fill") for k in kinds)  # 确有终态先于成交送达的情形


def test_撤单与委托竞争时不提前释放预留():
    """同一决策发出委托与撤单，抖动使先后不定。撤单先到则被拒，委托继续挂单并占用预留，直到自身终结。"""
    order = replace(intent(tif="gtc"), valid_until_ns=4900 * MS)
    outcomes = set()
    for seed in range(20):
        r, ledger, venue = jittered(seed, order, CancelRequested(ENV, "i1", "user"), gtc="rest")
        arrived = [t["request_id"] for t in r.trace if t["type"] == "arrival"]
        record = venue.record("i1")
        outcomes.add((arrived[0], record.closed_reason))
        assert record.filled_e2 == 200 and cash(ledger)[0] + cash(ledger)[1] == CASH - 1_114_800 + 2_000_000
        assert (cash(ledger)[1] == 0) == (record.closed_reason is not None)
    assert outcomes == {("i1", "cancelled"), ("cancel:i1", None)}
