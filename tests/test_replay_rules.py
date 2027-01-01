"""规则变更事件与多市场挂单（G4-CHAIN-03）：改期、撤单后的旧定时器、市场之间互不影响。全部为合成数据。"""

from dataclasses import replace

import pytest
from replay_stubs import ENV, MS, visible_books
from test_replay_chain import CASH, F1, REF, RULES, LedgerAccount, cash

from kqr.ledger.types import CancelRequested, Intent
from kqr.replay.api import Event, GateResult, Kind, LatencyModel, Submission, Tier, TiePolicy
from kqr.replay.baselines import FixedIntents
from kqr.replay.engine import ReplayConfig, replay
from kqr.sim.evidence import Grade
from kqr.sim.venue import SimVenue

LATENCY = LatencyModel(10 * MS, 40 * MS, 30 * MS)
CLOSE = RULES.close_ns


class Counting(SimVenue):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.wakes = []

    def on_time(self, at_ns):
        out = super().on_time(at_ns)
        self.wakes.append((at_ns, len(out)))
        return out


class Accounts(LedgerAccount):
    """撤单须送到委托所在的市场。"""

    def on_intents(self, intents, now_ns):
        out = super().on_intents(intents, now_ns)
        market = {i.intent_id: i.market.ticker for i in self.known(intents)}
        fixed = [replace(s, entity=(ENV, market[s.body.intent_id])) if isinstance(s.body, CancelRequested) else s for s in out.submissions]
        return GateResult(tuple(fixed), out.rejections)

    def known(self, intents):
        self.seen = [*getattr(self, "seen", []), *(i for i in intents if isinstance(i, Intent))]
        return self.seen


def ticker(n):
    return f"KXSYN-{n:03d}"


def ev(n, seq, ms, kind, payload=None, stream="book"):
    return Event(f"{stream}:{n}", seq, kind, (ENV, ticker(n)), ms * MS, MS, (ms + 50) * MS, Tier.V1, f"{stream}:{n}:{seq}", payload)


def gtc(n, name, at_ms=1000, until_ms=9000):
    return Intent(ENV, name, "fixed", replace(REF, ticker=ticker(n)), "yes", 5300, 100, "gtc", at_ms * MS, until_ms * MS, ("synthetic",), None)


def run(events, plan, closes, policy=TiePolicy.ADVERSE_FIRST):
    """closes：市场 → [(生效时刻毫秒, 收盘时刻)]，未列出的不变。"""
    def rules(name, at_ns):
        now = [c for since, c in closes.get(name, ()) if at_ns >= since * MS]
        return replace(RULES, close_ns=now[-1]) if now else RULES

    cfg = ReplayConfig(ENV, 1000 * MS, 9000 * MS, 100 * MS, LATENCY, policy, 7, {}, {"book": "0" * 64}, "test")
    account, venue = Accounts(), Counting(data_environment=ENV, rules=rules, grade=lambda *_: Grade.C, gtc="rest")
    r = replay(cfg, events, {"book": visible_books(events)}, FixedIntents(plan, cfg.decision_times()), venue, account)
    account.ledger.audit()
    return r, account, venue


def ends(venue):
    return {r.intent.intent_id: (r.closed_at_ns, r.cause) for r in venue.records()}


@pytest.mark.parametrize("policy", TiePolicy)
@pytest.mark.parametrize("change_ms, new_close, closed_ns", [
    (2000, 3000 * MS, 3000 * MS),  # 提前：其间没有任何行情
    (2000, 1500 * MS, 2001 * MS),  # 新的收盘已过：事件的毫秒结束后立即终结
    (2000, 7000 * MS, 7000 * MS),  # 延后
])
def test_规则变更事件使挂单按新的收盘时刻终结_预留只释放一次(policy, change_ms, new_close, closed_ns):
    events = [ev(0, 1, 100, Kind.BOOK, F1), ev(1, 1, 100, Kind.BOOK, F1), ev(0, 1, change_ms, Kind.MARKET_RULES, stream="rules")]
    r, account, venue = run(events, {1000 * MS: (gtc(0, "a"), gtc(1, "b"))}, {ticker(0): [(change_ms, new_close)]}, policy)
    assert ends(venue) == {"a": (closed_ns, "market_closed"), "b": (CLOSE, "market_closed")}
    assert sorted(t["at_ns"] for t in r.trace if t["type"] == "report" and t["report"]["kind"] == "closed") == sorted([closed_ns + 30 * MS, CLOSE + 30 * MS])
    assert account.results == ["applied", "applied"] and cash(account.ledger) == (CASH, 0)


def test_收盘改期后旧时刻不终结也不重复释放():
    closes = {ticker(0): [(0, 3000 * MS), (1500, 6000 * MS), (2000, 4000 * MS)]}
    events = [ev(0, 1, 100, Kind.BOOK, F1), ev(0, 1, 1500, Kind.MARKET_RULES, stream="rules"), ev(0, 2, 2000, Kind.MARKET_RULES, stream="rules")]
    _, account, venue = run(events, {1000 * MS: (gtc(0, "a"),)}, closes)
    assert ends(venue) == {"a": (4000 * MS, "market_closed")} and account.results == ["applied"]


def test_规则变更事件与请求同毫秒时不改变先后以外的结果():
    """请求恰在 1050 毫秒到达，变更也在这一毫秒：事件须排在某个位置，提前收盘后请求被拒。"""
    events = [ev(0, 1, 100, Kind.BOOK, F1), ev(0, 1, 1050, Kind.MARKET_RULES, stream="rules")]
    for policy in TiePolicy:
        r, account, venue = run(events, {1000 * MS: (gtc(0, "a"),)}, {ticker(0): [(1050, 1050 * MS)]}, policy)
        assert ends(venue) == {"a": (1050 * MS, "market_closed")} and cash(account.ledger) == (CASH, 0)
        assert [t["tie"]["candidates"] for t in r.trace if t["type"] == "arrival"] == [1]


def test_反复挂撤不留下空唤醒():
    """每 100 毫秒挂一张、下一步撤掉，有效期各不相同；旧的到期时刻只允许极少数空唤醒。"""
    plan = {}
    for k in range(40):
        at = 1000 + 200 * k
        plan[at * MS] = (gtc(0, f"i{k}", at, at + 1000 + 7 * k),)
        plan[(at + 100) * MS] = (CancelRequested(ENV, f"i{k}", "x"),)
    _, account, venue = run([ev(0, 1, 100, Kind.BOOK, F1)], plan, {ticker(0): [(0, 20_000 * MS)]})
    assert {c for _, c in ends(venue).values()} == {"user"} and account.results == ["applied"] * 40
    assert venue.wakes == [] and cash(account.ledger) == (CASH, 0)


@pytest.mark.parametrize("policy", TiePolicy)
def test_多市场同时挂单撤单改期_各自终结且两次轨迹一致(policy):
    markets, events, plan, closes, expected = 60, [], {}, {}, {}
    for n in range(markets):
        events += [ev(n, i, 100 + 400 * i + n, Kind.BOOK, F1) for i in range(5)]
        plan.setdefault((1000 + 100 * (n % 5)) * MS, []).append(gtc(n, f"i{n}", 1000 + 100 * (n % 5), 4000 + n if n % 4 == 0 else 9000))
        if n % 4 == 0:  # 到期
            expected[f"i{n}"] = ((4000 + n) * MS + 1, "expired")
        elif n % 4 == 1:  # 撤单
            plan.setdefault(2500 * MS, []).append(CancelRequested(ENV, f"i{n}", "x"))
            expected[f"i{n}"] = (2550 * MS, "user")
        elif n % 4 == 2:  # 改期提前
            closes[ticker(n)] = [(3000, (3500 + n) * MS)]
            events.append(ev(n, 1, 3000, Kind.MARKET_RULES, stream="rules"))
            expected[f"i{n}"] = ((3500 + n) * MS, "market_closed")
        else:
            expected[f"i{n}"] = (CLOSE, "market_closed")
    plan = {t: tuple(v) for t, v in plan.items()}
    (r1, account, venue), (r2, _, _) = (run(events, plan, closes, policy) for _ in range(2))
    assert ends(venue) == expected
    assert account.results == ["applied"] * markets and cash(account.ledger) == (CASH, 0)
    assert (r1.manifest_sha256, r1.trace_sha256) == (r2.manifest_sha256, r2.trace_sha256)
    assert len(venue.wakes) == len({at for at, c in expected.values() if c != "user"}) and all(n for _, n in venue.wakes)
