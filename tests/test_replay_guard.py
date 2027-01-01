"""账户按时核对：停机撤单与亏损停机由账户发出，不经过策略。全部为合成数据。"""

from dataclasses import dataclass, field, replace

import pytest
from replay_stubs import ENV, MARKET, MS, StubAccount, StubVenue, buy, ev
from test_replay_engine import config, fixed, rows
from test_replay_engine import run as full_run
from test_replay_rules import CASH, F1, RULES, Accounts, cash, gtc, ticker
from test_replay_rules import ev as market_event

from kqr.ledger.book import Book as Ledger
from kqr.ledger.types import CancelRequested, CashMove
from kqr.replay.api import Event, GateResult, Kind, LatencyModel, Report, Submission, Tier
from kqr.replay.baselines import FixedIntents, NeverTrade
from kqr.replay.engine import TooManyGuardCancels
from kqr.sim.evidence import Grade
from kqr.sim.venue import SimVenue


def run(events, strategy=None, cfg=None, venue=None, account=None):
    return full_run(events, strategy or NeverTrade(), cfg, venue, account)[0]


def cancel(request_id="i1:cancel:1", intent_id="i1", entity=MARKET):
    return Submission(request_id, entity, CancelRequested(ENV, intent_id, "stop"))


@dataclass
class Guarded(StubAccount):
    """acts 为（毫秒, 第几次核对）→ 返回值；calls 记下每次核对时账户已处理到哪里。"""

    acts: dict = field(default_factory=dict)
    calls: list = field(default_factory=list)

    def view(self, now_ns):
        self.calls.append((now_ns // MS, "view"))
        return super().view(now_ns)

    def on_clock(self, now_ns):
        self.calls.append((now_ns // MS, "clock", len(self.log)))
        return self.acts.pop(now_ns // MS, GateResult())


class Cancelling(StubVenue):
    def on_submission(self, s, at_ns):
        if isinstance(s.body, CancelRequested):
            self.calls.append((at_ns, s.request_id))
            return (Report(f"{s.request_id}/1", s.request_id, s.entity, at_ns, "cancel_rejected", {"cost_e6": 0}),)
        return super().on_submission(s, at_ns)

    def preview(self, s, events, at_ns):
        return [(0, 0)] * (len(events) + 1)



def test_每次送达之后与每个决策取账户快照之前各核对一次():
    settled = ev(1, 1400, {"result": "yes"}, kind=Kind.RESULT, stream="res", seen=1500)
    account = Guarded()
    r = run([settled], fixed(1000), config(end_ns=2100 * MS), StubVenue(), account)
    reported = rows(r, "report")[0]["at_ns"] // MS
    clocks = [c for c in account.calls if c[1] == "clock"]
    assert {reported, 1500} < {c[0] for c in clocks}
    assert [c[2] for c in clocks if c[0] in (reported, 1500)] == [2, 3]  # 核对时该条已入账
    for n, c in enumerate(account.calls):
        if c[1] == "view":
            assert account.calls[n - 1][:2] == (c[0], "clock")
    assert rows(r, "guard") == []  # 没有请求就不留记录


@pytest.mark.parametrize("at, cause", [(2000, "decision"), (1500, "account_event")])
def test_核对返回的撤单按发单延迟到达_单独成一类并计入结论(at, cause):
    settled = ev(1, 1400, {"result": "yes"}, kind=Kind.RESULT, stream="res", seen=1500)
    go = lambda acts: run([settled], fixed(1000), config(end_ns=2001 * MS, latency=LatencyModel(100 * MS, 200 * MS, 50 * MS)), venue=Cancelling(), account=Guarded(acts=acts))  # noqa: E731
    note = {"fee_version_id": "f1"}
    r = go({at: GateResult((cancel(),), (), (note,))})
    (guard,), (_, arrival) = rows(r, "guard"), rows(r, "arrival")
    assert (guard["at_ns"], guard["cause"]) == (at * MS, cause) and guard["submissions"][0]["request_id"] == "i1:cancel:1"
    assert arrival["at_ns"] == (at + 300) * MS and arrival["request_id"] == "i1:cancel:1"
    after = r.trace[guard["seq"] + 1]
    assert (after["type"], after["cause"], after["rows"]) == ("evidence", "guard", [note])
    if cause == "decision":
        assert r.trace[guard["seq"] + 2]["type"] == "decision"
    assert go({}).outcome_sha256 != r.outcome_sha256 == go({at: GateResult((cancel(),), (), (note,))}).outcome_sha256


def test_回报送达触发的撤单注明来源():
    first = run([], fixed(1000), venue=Cancelling(), account=Guarded())
    at = rows(first, "report")[0]["at_ns"] // MS
    r = run([], fixed(1000), venue=Cancelling(), account=Guarded(acts={at: GateResult((cancel(),))}))
    assert rows(r, "guard")[0]["cause"] == "report" and [a["request_id"] for a in rows(r, "arrival")] == ["i1", "i1:cancel:1"]


@pytest.mark.parametrize(
    "bad",
    [
        GateResult((Submission("i2", MARKET, buy("i2")),)),
        GateResult((cancel(),), (("i1", "loss_limit"),)),
        GateResult((cancel(entity=("prod", MARKET[1])),)),
        GateResult((cancel(entity=(ENV, "KXSYN-B")),)),
        GateResult((cancel(intent_id="never_sent"),)),
        None,
    ],
)
def test_核对只能撤单_新单_拒绝_其他市场或从未送出的委托即终止(bad):
    with pytest.raises((ValueError, TypeError)):
        run([], fixed(1000), config(end_ns=2001 * MS), Cancelling(), Guarded(acts={2000: bad}))


def test_没有实现核对的账户照常运行_与返回空时记录相同():
    plain, guarded = (run([], fixed(1000), account=a) for a in (StubAccount(), Guarded()))
    assert plain.trace == guarded.trace and plain.outcome_sha256 == guarded.outcome_sha256


# 补撤必须有限（G4-CHAIN-05）


@dataclass
class Stubborn(Guarded):
    """每次核对都换一个请求号再撤同一委托，从不等回报。"""

    sent: int = 0

    def on_clock(self, now_ns):
        if not self.log:
            return GateResult()
        self.sent += 1
        return GateResult((cancel(f"i1:cancel:{self.sent}"),))


@pytest.mark.parametrize("latency", [LatencyModel(0, 0, 0), LatencyModel(10 * MS, 40 * MS, 30 * MS, 5 * MS)])
def test_不断换请求号的撤单超过限额即报错_零延迟也不会卡死(latency):
    account, venue = Stubborn(), Cancelling()
    with pytest.raises(TooManyGuardCancels, match="委托 i1 .*第 4 次.*限额 3"):
        run([], fixed(1000), config(latency=latency, max_guard_cancels=3), venue, account)
    assert account.sent == 4 and len(venue.calls) <= 4


@pytest.mark.parametrize("bad", [0, -1, True, 1.0])
def test_撤单限额须为正整数(bad):
    with pytest.raises((ValueError, TypeError)):
        config(max_guard_cancels=bad)


class Stopping(Accounts):
    """收到停机信号后撤 a；被拒而又没有终态时补撤。"""

    def __init__(self, patient=True, orders=ENV, cancels=ENV):
        """orders 为账本与委托的账户环境，cancels 为撤单正文所写的；行情一律取自 synthetic。"""
        super().__init__()
        self.patient, self.sent, self.want, self.orders, self.cancels = patient, 0, False, orders, cancels
        self.ledger = Ledger(orders, 100, False)
        self.ledger.apply(CashMove(orders, "deposit", "external_flow", 0, CASH, "synthetic"), 0)

    def on_account_event(self, event, now_ns):
        self.want = True

    def on_report(self, report, now_ns):
        super().on_report(report, now_ns)
        self.want |= report.kind == "cancel_rejected"

    def on_clock(self, now_ns):
        if not self.want:
            return GateResult()
        self.want, self.sent = not self.patient, self.sent + 1
        body = CancelRequested(self.cancels, "a", "stop")
        if self.cancels == self.orders:
            self.ledger.apply(body, now_ns)
        return GateResult((Submission(f"a:cancel:{self.sent}", (ENV, ticker(0)), body),))


def stopped(seed, patient=True, account=None, stop_ms=1001, **a):
    """两个市场各挂一张；收到停机信号即撤 a，默认在决策后 1 毫秒，撤单可能先于委托到达。乙市场 3 秒到期。"""
    stop = Event("stop", 1, Kind.RESULT, (ENV, ticker(0)), 1000 * MS, MS, stop_ms * MS, Tier.V1, "stop")
    events = [market_event(0, 1, 100, Kind.BOOK, F1), market_event(1, 1, 100, Kind.BOOK, F1), stop]
    cfg = config(end_ns=5000 * MS, latency=LatencyModel(10 * MS, 40 * MS, 30 * MS, 200 * MS), seed=seed)
    account = account or Stopping(patient)
    venue = SimVenue(data_environment=ENV, rules=lambda *_: RULES, grade=lambda *_: Grade.C, gtc="rest")
    plan = FixedIntents({1000 * MS: tuple(replace(i, environment=account.orders) for i in (replace(gtc(0, "a"), **a), gtc(1, "b", until_ms=3000)))}, cfg.decision_times())
    return run(events, plan, cfg, venue, account), account, venue


@pytest.mark.parametrize("orders", [ENV, "replay"])
def test_撤单先到被拒后补撤成功_预留只释放一次_其他市场照常到期(orders):
    """账户环境可以与行情环境不同，只要撤单与原委托相同。"""
    early = [s for s in range(20) if [a["request_id"] for a in rows(stopped(s)[0], "arrival")].index("a:cancel:1") < [a["request_id"] for a in rows(stopped(s)[0], "arrival")].index("a")]
    assert early  # 抖动确实能让撤单先到
    r, account, venue = stopped(early[0], account=Stopping(orders=orders, cancels=orders))
    account.ledger.audit()
    assert 2 <= account.sent <= 10 and len(rows(r, "guard")) == account.sent
    a, b = venue.record("a"), venue.record("b")
    assert (a.cause, b.cause, b.closed_at_ns) == ("user", "expired", 3000 * MS + 1)
    assert account.results == ["applied", "applied"] and cash(account.ledger) == (CASH, 0)
    assert r.trace_sha256 == stopped(early[0], account=Stopping(orders=orders, cancels=orders))[0].trace_sha256


def test_正式撮合下不等回报的撤单同样报错而不是返回结果():
    with pytest.raises(TooManyGuardCancels):
        stopped(1, patient=False)


# 撤单须与原委托同一账户环境（G4-CHAIN-06）


@pytest.mark.parametrize("stop_ms, resting", [(2000, True), (1001, False)])
def test_撤单正文的账户环境与原委托不符即终止_已挂或在途都不送达(stop_ms, resting, monkeypatch):
    reached = []
    plain = SimVenue.on_submission
    monkeypatch.setattr(SimVenue, "on_submission", lambda self, s, at: reached.append(s.request_id) or plain(self, s, at))
    account = Stopping(cancels="paper")
    with pytest.raises(ValueError, match="环境"):
        stopped(1, account=account, stop_ms=stop_ms)
    assert sorted(reached) == (["a", "b"] if resting else [])
    assert account.results == [] and cash(account.ledger)[1] > 0


def test_策略撤在途委托时同样核对账户环境():
    class Mixed(Accounts):
        def on_intents(self, intents, now_ns):
            out = super().on_intents([i for i in intents if not isinstance(i, CancelRequested)], now_ns)
            wrong = tuple(Submission("c", (ENV, ticker(0)), i) for i in intents if isinstance(i, CancelRequested))
            return GateResult(wrong + out.submissions, out.rejections)

    events = [market_event(0, 1, 100, Kind.BOOK, F1)]
    cfg = config()
    plan = FixedIntents({1000 * MS: (CancelRequested("paper", "a", "x"), gtc(0, "a"))}, cfg.decision_times())
    venue = SimVenue(data_environment=ENV, rules=lambda *_: RULES, grade=lambda *_: Grade.C, gtc="rest")
    with pytest.raises(ValueError, match="环境"):
        run(events, plan, cfg, venue, Mixed())


# 从未送出的委托（G4-CHAIN-07）


class Lenient(Accounts):
    """不核对撤单对象，原样放行，用来检验调度器自己的核对。"""

    def on_intents(self, intents, now_ns):
        cancels = tuple(Submission(f"c:{i.intent_id}", (ENV, ticker(0)), i) for i in intents if isinstance(i, CancelRequested))
        out = super().on_intents([i for i in intents if not isinstance(i, CancelRequested)], now_ns)
        return GateResult(out.submissions + cancels, out.rejections)


@pytest.mark.parametrize("environment", [ENV, "paper"])
def test_策略撤从未送出的委托即终止_不等下一决策才发同号原单(environment):
    cfg, account, reached = config(end_ns=3000 * MS), Lenient(), []

    class Seen(SimVenue):
        def on_submission(self, s, at_ns):
            reached.append(s.request_id)
            return super().on_submission(s, at_ns)

    plan = FixedIntents({1000 * MS: (CancelRequested(environment, "a", "x"),), 2000 * MS: (gtc(0, "a", at_ms=2000),)}, cfg.decision_times())
    with pytest.raises(ValueError, match="委托 a 从未送出"):
        run([market_event(0, 1, 100, Kind.BOOK, F1)], plan, cfg, Seen(data_environment=ENV, rules=lambda *_: RULES, grade=lambda *_: Grade.C, gtc="rest"), account)
    assert reached == [] and cash(account.ledger) == (CASH, 0)


@pytest.mark.parametrize("cancel_first", [True, False])
def test_部分成交后撤余量_成交不回滚_剩余冻结只释放一次(cancel_first):
    """限价 5500 买 4 张，对手只有 2 张：成 2 挂 2。撤单先到则被拒后补撤，后到则一次撤成。"""
    buy4 = dict(limit_yes_e4=5500, count_e2=400)
    names = lambda r: [a["request_id"] for a in rows(r, "arrival")]  # noqa: E731
    seed = next(s for s in range(50) if (names(stopped(s, **buy4)[0]).index("a:cancel:1") < names(stopped(s, **buy4)[0]).index("a")) is cancel_first)
    r, account, venue = stopped(seed, **buy4)
    account.ledger.audit()
    a = venue.record("a")
    assert (a.filled_e2, a.cause, account.sent > 1) == (200, "user", cancel_first)
    kinds = [t["report"]["kind"] for t in rows(r, "report") if t["report"]["request_id"].startswith("a")]
    assert kinds.count("fill") == kinds.count("closed") == 1
    assert cash(account.ledger) == (CASH - 1_114_800, 0) and dict(account.ledger.positions())
