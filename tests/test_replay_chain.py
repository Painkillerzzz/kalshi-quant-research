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
REF = MarketRef(TICKER, "KXSYN", "KXSYN", 0, 1, "binary_1usd")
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
    """同一决策发出委托与撤单，抖动使先后不定。撤单先到则被拒，委托继续挂单并占用预留，直到自身到期。"""
    order = replace(intent(tif="gtc"), valid_until_ns=4900 * MS)
    outcomes = set()
    for seed in range(20):
        r, ledger, venue = jittered(seed, order, CancelRequested(ENV, "i1", "user"), gtc="rest")
        arrived = [t["request_id"] for t in r.trace if t["type"] == "arrival"]
        record = venue.record("i1")
        outcomes.add((arrived[0], record.closed_reason))
        assert record.filled_e2 == 200 and cash(ledger) == (CASH - 1_114_800 + 2_000_000, 0)
        freed = [e.at_ns for e in ledger.entries if e.cause_type == "release"][-1]
        assert (freed > 4900 * MS) == (record.closed_reason == "expired")
    assert outcomes == {("i1", "cancelled"), ("cancel:i1", "expired")}


# G4-SIM-06：重复回报、重启重放、撤单在途时成交，资金只变动一次

AFTER_FILL = CASH - 1_114_800


def test_同一成交回报重复送达只扣一次():
    class Repeating(SimVenue):
        def on_submission(self, submission, at_ns):
            out = super().on_submission(submission, at_ns)
            return [r for x in out for r in ([x] * 3 if x.kind == "fill" else [x])]

    r, ledger, _ = run(market(), intent(), venue_type=Repeating)
    once = run(market(), intent())[1]
    assert [t["report"]["kind"] for t in r.trace if t["type"] == "report"].count("fill") == 3
    assert ledger.snapshot() == once.snapshot() and len(ledger.entries) == len(once.entries)


class Recording(LedgerAccount):
    """记下送入账本的每条事实；stop_after 条之后模拟进程中断。"""

    def __init__(self, stop_after=None):
        super().__init__()
        self.facts, inner = [], self.ledger.apply

        def apply(fact, at_ns):
            if len(self.facts) == stop_after:
                raise InterruptedError
            self.facts.append((fact, at_ns))
            return inner(fact, at_ns)

        self.ledger.apply = apply


@pytest.mark.parametrize("stop_after", range(5))
def test_任意位置中断后从头重放与未中断一致(stop_after):
    base_run, base, _ = run(market(), intent())
    with pytest.raises(InterruptedError):
        run(market(), intent(), account=Recording(stop_after))
    again_run, again, _ = run(market(), intent())
    assert again_run.trace_sha256 == base_run.trace_sha256
    assert [e.to_row() for e in again.entries] == [e.to_row() for e in base.entries]


@pytest.mark.parametrize("stop_after", range(1, 5))
def test_中断前已入账的事实在恢复时重送不重复扣款(stop_after):
    """保留中断时的账本，把完整事实序列重新送入：已记的判为重复，其余照记。"""
    full, partial = Recording(), Recording(stop_after)
    _, base, _ = run(market(), intent(), account=full)
    with pytest.raises(InterruptedError):
        run(market(), intent(), account=partial)
    kept = Ledger(ENV, 100, False)
    kept.apply(CashMove(ENV, "deposit", "external_flow", 0, CASH, "synthetic"), 0)
    for fact, at_ns in partial.facts:
        kept.apply(fact, at_ns)
    # 账本时刻不倒退：已记事实的重送发生在中断之后
    statuses = [kept.apply(fact, max(at_ns, kept.last_at_ns)).status for fact, at_ns in full.facts]
    assert statuses == ["duplicate"] * stop_after + ["applied"] * (len(full.facts) - stop_after)
    kept.audit()
    assert kept.snapshot() == base.snapshot() and cash(kept) == (AFTER_FILL + 2_000_000, 0)


def test_撤单在途时成交回报才到_成交记一次且余量随确认释放():
    """回报慢：1050 已成交 2 张，2550 才送达；其间 2000 请求撤单，2050 到达，3550 确认。"""
    moves = []

    class Watch(LedgerAccount):
        def on_report(self, report, now_ns):
            super().on_report(report, now_ns)
            moves.append((now_ns // MS, report.kind, sum(self.ledger.cash_totals().values()), self.ledger.shard(0).reserved_e6 > 0))

    slow = LatencyModel(10 * MS, 40 * MS, 1500 * MS)
    later = {2000 * MS: (CancelRequested(ENV, "i1", "user"),)}
    order = replace(intent(tif="gtc"), valid_until_ns=4900 * MS)
    _, ledger, _ = run(market(), order, later=later, gtc="rest", latency=slow, account=Watch())
    assert moves == [(2550, "accepted", CASH, True), (2550, "fill", AFTER_FILL, True), (2550, "rested", AFTER_FILL, True), (3550, "closed", AFTER_FILL, False)]
    assert len(ledger.postings()) == 1 and cash(ledger) == (AFTER_FILL + 2_000_000, 0)


# G4-SIM-11：终态重复、到期与撤单同刻、部分成交迟到，冻结不为负且只释放一次


def conserved(ledger):
    """逐条分录核对：借贷相抵，冻结与可用从不为负，最后冻结归零。返回释放预留的次数。"""
    held = free = releases = 0
    for e in ledger.entries:
        assert sum(v for _, v in e.legs) == 0
        held += sum(v for a, v in e.legs if a == "cash_reserved")
        free += sum(v for a, v in e.legs if a == "cash_available")
        assert held >= 0 and free >= 0
        releases += e.cause_type == "release"
    assert held == 0 and (free, held) == cash(ledger)
    return releases


class RepeatAll(SimVenue):
    """每条回报都送三遍，抖动使各遍先后送达。"""

    def on_submission(self, submission, at_ns):
        return [r for r in super().on_submission(submission, at_ns) for _ in range(3)]


def test_终态与成交重复且乱序送达_预留只释放一次():
    once = run(market(), intent())[1]
    for seed in range(20):
        r, ledger, _ = jittered(seed, intent(), venue_type=RepeatAll)
        assert [t["report"]["kind"] for t in r.trace if t["type"] == "report"].count("closed") == 3
        assert ledger.snapshot() == once.snapshot() and len(ledger.postings()) == 1
        conserved(ledger)
    repeated = run(market(), intent(), venue_type=RepeatAll)[1]
    assert conserved(repeated) == conserved(once) and len(repeated.entries) == len(once.entries)


@pytest.mark.parametrize("valid_until_ns,reason,kinds", [
    (3050 * MS, "cancelled", ["closed"]),  # 有效期含端点，撤单恰在末刻到达，按撤单终结
    (3050 * MS - 1, "expired", ["closed", "cancel_rejected"]),  # 前一纳秒已到期，撤单被拒
])  # fmt: skip
@pytest.mark.parametrize("venue_type", [SimVenue, RepeatAll])
def test_到期与撤单同刻只有一个终态且只释放一次(valid_until_ns, reason, kinds, venue_type):
    order = replace(intent(tif="gtc"), valid_until_ns=valid_until_ns)
    later = {3000 * MS: (CancelRequested(ENV, "i1", "user"),)}
    r, ledger, venue = run(market(), order, later=later, gtc="rest", venue_type=venue_type)
    ends = [t["report"]["kind"] for t in r.trace if t["type"] == "report" and t["report"]["occurred_at_ns"] == 3050 * MS]
    assert list(dict.fromkeys(ends)) == kinds and venue.record("i1").closed_reason == reason
    freed = [e for e in ledger.entries if e.cause_type == "release" and e.at_ns >= 3000 * MS]
    assert len(freed) == 1 and freed[0].at_ns == 3080 * MS
    conserved(ledger)
    assert cash(ledger) == (AFTER_FILL + 2_000_000, 0)


@pytest.mark.parametrize("venue_type", [SimVenue, RepeatAll])
@pytest.mark.parametrize("delay_ms", [1500, 5100, 6500])
def test_两档部分成交迟到_结果公布后或到账后才送达_最终账不变(delay_ms, venue_type):
    """吃掉 0.54 两张与 0.56 三张，余一张撤销。结果 6100、到账 7100 送达；回报分别在两者之前、之间、之后。"""
    order = replace(intent(count=600), limit_yes_e4=5600)
    prompt = run(market(), order)[1]
    assert sum(p.opened_e2 for p in prompt.postings().values()) == 500
    for seed in range(5):
        _, ledger, _ = run(market(), order, latency=LatencyModel(10 * MS, 40 * MS, delay_ms * MS, jitter_ns=20 * MS), seed=seed, venue_type=venue_type)
        conserved(ledger)
        assert len(ledger.postings()) == 2 and cash(ledger) == cash(prompt)


# G4-CHAIN-02：没有新行情、新请求时，挂单也按时到期或收盘


@pytest.mark.parametrize("policy", TiePolicy)
@pytest.mark.parametrize("valid_until_ns,closed_ns,reason", [
    (2500 * MS, 2500 * MS + 1, "expired"),  # 有效期含末刻
    (5000 * MS - 1, 5000 * MS, "expired"),  # 有效期在收盘前一刻用完，按到期
    (5000 * MS, 5000 * MS, "cancelled"),  # 有效期含收盘时刻，按收盘
    (8000 * MS, 5000 * MS, "cancelled"),  # 收盘早于有效期
])  # fmt: skip
def test_无新行情与新请求时挂单按时终结且只释放一次(policy, valid_until_ns, closed_ns, reason):
    order = replace(intent(tif="gtc"), valid_until_ns=valid_until_ns)
    r, ledger, venue = run([market()[0]], order, gtc="rest", policy=policy)
    record = venue.record("i1")
    assert (record.closed_at_ns, record.closed_reason, record.open_e2) == (closed_ns, reason, 0)
    freed = [e for e in ledger.entries if e.cause_type == "release" and e.at_ns > 1080 * MS]
    assert [e.at_ns for e in freed] == [closed_ns + 30 * MS]
    assert [t["report"]["kind"] for t in r.trace if t["type"] == "report"].count("closed") == 1
    conserved(ledger)
    assert cash(ledger) == (AFTER_FILL, 0)
