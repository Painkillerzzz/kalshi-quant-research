"""组合策略接入现有回放入口：目录、建簿、账户、风控、撮合与账本都是正式实现，数据为合成。

只检验链路：意图只能经风控与账户成交，旧策略经模块后行为不变。不代表收益，也不是阶段验收。
"""

from dataclasses import replace

import pytest
from modules_synthetic import registry
from test_book import store  # noqa: F401 夹具
from test_modules_demo import GRAPHS, demo
from test_oms_ledger import CASH, Fixed
from test_replay_account_chain import desk, end  # noqa: F401 夹具
from test_replay_book_chain import quiet_until, recorded_for
from test_replay_full_chain import ENV, MS, TICKER, BuyWhenDiscovered, books, catalog, lifecycle, rules_from, settlement_events  # noqa: F401 夹具

from kqr.models.interface import Feature, MarketTerms, PredictionRequest
from kqr.modules.adapters import StrategyModule
from kqr.modules.entry import READ_ONLY, GraphStrategy, Prepared, replay_graph
from kqr.modules.graph import GraphInput, GraphSpec, Link, NodeSpec, Permissions, compile_graph
from kqr.modules.sealed import SealedModel, tape_key
from kqr.modules.types import Amount, Envelope, Frozen, Halt, Intents, ModuleSpec, Port, Result, StateDef, Subject
from kqr.oms.engine import Conflict
from kqr.replay.api import LatencyModel, TiePolicy
from kqr.replay.baselines import NeverTrade
from kqr.replay.engine import ReplayConfig, replay
from kqr.replay.timeline import book_events
from kqr.sim.contracts import VisibleContracts
from kqr.sim.evidence import Grade
from kqr.sim.venue import SimVenue

LATENCY = LatencyModel(10 * MS, 40 * MS, 30 * MS)
FROZEN = Frozen(0, "test:config")
LOCAL = Permissions(READ_ONLY, order_environment=ENV)
GRANT = {"permissions": Permissions((*READ_ONLY, "external"), {"fixture": ("synthetic",)}, ENV), "limits": Amount(1, 500)}


def prepare(clock, state, params):
    """合成特征偏向 YES。看到合约定义之前没有样本。"""
    found = state.as_of((ENV, "contract", TICKER), max_age_ns=None)
    if found.reason:
        return f"contract:{found.reason}"
    d, t = found.value.definition, clock.now_ns
    terms = MarketTerms(TICKER, "def", "greater", "1", None, "unit", d.close_time_ns, found.evidence_id, "V1", found.available_at_ns)
    features = tuple(Feature(n, 1.0, None, (f"{n}-{t}",), t, "V1") for n in demo.NAMES)
    r = PredictionRequest(ENV, d.series_ticker, d.event_ticker, (terms,), t, "demo/1", features)
    s = Subject.of(r, f"s{t}", (StateDef("yes", (TICKER,)), StateDef("no"), StateDef("abnormal", abnormal=True)))
    return Prepared({"event": s}, {"request": Envelope.given(r, s, evidence_ids=tuple(sorted(r.evidence_ids)), sources=("synthetic",), available_at_ns=t)}, "syn/1")


def strategy(tape=None, budget=10 * MS, *, permissions=LOCAL, **kw):
    """按仓库里的配置编译。替身的作答在 10 毫秒之内返回。"""
    leaves = demo.leaves(0)
    leaves._items["sealed_model", "1"] = lambda params: SealedModel(params, tape or {}, FROZEN)
    return GraphStrategy(demo.load(GRAPHS / "strategy.json", leaves), prepare, run_id="r1", prepare_version="syn/1", compute_budget_ns=budget, permissions=permissions, **kw)


def run(books, strategy, account, *, seen_ms=1500, latency=LATENCY, go=replay_graph, result="yes"):  # noqa: F811
    contracts = catalog(seen_ms)
    events = [*book_events((ENV, TICKER), books.exchange_changes(TICKER, 0, 10_000 * MS)), *settlement_events(lifecycle(result))]
    cfg = ReplayConfig(ENV, 1000 * MS, 9000 * MS, 1000 * MS, latency, TiePolicy.ADVERSE_FIRST, 1, {}, {"book": "0" * 64, "contract": "1" * 64}, "test")
    venue = SimVenue(data_environment=ENV, rules=rules_from(contracts), grade=lambda *_: Grade.C)
    r = go(cfg, events, {"book": books, "contract": VisibleContracts(contracts)}, strategy, venue, account)
    account.ledger.audit()
    return r


@pytest.fixture
def tape(books, desk):  # noqa: F811
    """先关闭外部调用跑一遍，取得各时刻的请求，再据此写定替身的作答。"""
    dry = strategy()
    run(books, dry, desk(Fixed("0.07")))
    requests = [o.run.inputs["request"].payload for o in dry.outcomes]
    return {tape_key("v1", r.digest()): {"probabilities": {"yes": 0.9, "no": 0.1, "abnormal": 0.0}, "tokens": 300, "elapsed_ns": 5 * MS} for r in requests}


def decisions(r):
    return [(t["at_ns"] // MS, t["reason"], len(t["intents"])) for t in r.trace if t["type"] == "decision"]


def test_二层嵌套的混合组合经既有风控与撮合成交_资金与手算一致(books, desk, tape):  # noqa: F811
    results = []
    for _ in range(2):
        account, s = desk(Fixed("0.07")), strategy(tape, **GRANT)
        r = run(books, s, account)
        results.append((r.manifest_sha256, r.trace_sha256, [o.sha256 for o in s.outcomes]))
        first = s.outcomes[0]
        assert {"signal/local/table", "signal/local/sequence", "signal/llm", "signal/mean", "target", "intents"} <= set(first.envelopes)
        assert decisions(r)[:2] == [(1000, "contract:not_yet_available", 0), (2000, None, 1)]
        # 想要四张，盘口 0.54 只有两张：成交两张，付出 1.114800，结果 YES 到账两美元
        orders = [o for o in account.oms.orders() if o.booked_e2]
        assert orders[0].booked_e2 == 200 and orders[0].intent.limit_yes_e4 == 5400
        assert end(account) == (CASH - 1_114_800 + 2_000_000, 0, {})
        assert [d for d in decisions(r) if d[0] >= 5000] == [(t, "closed", 0) for t in (5000, 6000, 7000, 8000)]  # 恰在收盘时刻起不再出意图
        assert {"contract", "book"} <= {row[0][1] for row in first.trace[-1]["reads"]}
    assert results[0] == results[1]
    config = r.manifest["strategy"]["config"]
    assert config["plan_sha256"] == first.plan_sha256 and [g["graph_id"] for g in config["graphs"]] == ["blend", "local_pair", "blend_strategy"]


def test_关闭外部调用后同一策略仍可独立运行(books, desk):  # noqa: F811
    s, account = strategy(), desk(Fixed("0.07"))
    run(books, s, account)
    assert s.outcomes[0].envelopes["signal/llm"].reason == "external_disabled" and s.outcomes[0].output.ok
    assert all(o.used == Amount() for o in s.outcomes) and any(o.booked_e2 for o in account.oms.orders())


def test_计算时限超过回放假定的延迟即拒绝_超时则放弃(books, desk, tape):  # noqa: F811
    with pytest.raises(ValueError, match="计算延迟"):
        run(books, strategy(tape, budget=10 * MS + 1, **GRANT), desk(Fixed("0.07")))
    slow = {k: v | {"elapsed_ns": 50 * MS} for k, v in tape.items()}
    account = desk(Fixed("0.07"))
    r = run(books, strategy(slow, **GRANT), account)
    assert not list(account.oms.orders())
    assert decisions(r)[1] == (2000, "module_expired:deadline_passed", 0)


def test_封存记录缺一次请求即终止回放_不当作放弃(books, desk, tape):  # noqa: F811
    """只删中间一次：须停在那里，不再执行之后的决策，也没有可评估的结果。"""
    whole = strategy(tape, **GRANT)
    run(books, whole, desk(Fixed("0.07")))
    gone = len(whole.outcomes) // 2
    assert 0 < gone < len(whole.outcomes) - 1
    key = tape_key("v1", whole.outcomes[gone].run.inputs["request"].payload.digest())
    s = strategy({k: v for k, v in tape.items() if k != key}, **GRANT)
    with pytest.raises(Halt, match="replay_missing"):
        run(books, s, desk(Fixed("0.07")))
    assert [(o.run.decision_time_ns, o.output.payload) for o in s.outcomes] == [(o.run.decision_time_ns, o.output.payload) for o in whole.outcomes[:gone]]


def test_旧策略的普通异常仍按放弃处理(books, desk):  # noqa: F811
    class Broken(NeverTrade):
        def decide(self, clock, state, account, params):
            raise RuntimeError("x")

    r = run(books, Broken(), desk(Fixed("0.07")), go=replay)
    assert {reason for _, reason, _ in decisions(r)} == {"strategy_error:RuntimeError"}


def test_能力没有授予时在构造时拒绝_不留到回放中变成策略异常():
    with pytest.raises(ValueError, match="能力"):
        strategy(permissions=Permissions())
    with pytest.raises(ValueError, match="委托环境"):
        strategy(permissions=Permissions(READ_ONLY))


def test_冻结时刻未知的旧策略只能用于探索():
    spec = GraphSpec("old", "1", ("event",), (), (NodeSpec("s", NeverTrade.strategy_id, NeverTrade.version, {}, ()),), "s", "strategy")
    r = registry()
    r.add(NeverTrade.strategy_id, NeverTrade.version, lambda params: StrategyModule(NeverTrade(), params))
    kw = {"run_id": "r", "prepare_version": "1", "compute_budget_ns": MS, "permissions": LOCAL}
    with pytest.raises(ValueError, match="冻结"):
        GraphStrategy(compile_graph(spec, r), prepare, **kw)
    GraphStrategy(compile_graph(spec, r), prepare, exploratory=True, **kw)


def test_修改之后的行情与结果不改变此前的决定(books, desk, tape):  # noqa: F811
    out = []
    for result in ("yes", "no"):
        s = strategy(tape, **GRANT)
        r = run(books, s, desk(Fixed("0.07")), result=result)
        out.append(([o.sha256 for o in s.outcomes if o.run.decision_time_ns < 6000 * MS], [d for d in decisions(r) if d[0] < 6000]))
    assert out[0] == out[1] and out[0][0]


class Greedy:
    """每个决策时刻都提交意图，数量与标识由用例给出。"""

    def __init__(self, params, count, name):
        self.spec = ModuleSpec("greedy", "1", params, (Port("request", "features"),), "intents", capabilities=("visible_state", "account_view"))
        self._count, self._name = count, name

    def run(self, inputs, ctx):
        d = BuyWhenDiscovered().decide(ctx.clock, ctx.visible, ctx.account, {})
        return Result.ok(Intents(tuple(replace(i, count_e2=self._count, intent_id=self._name(ctx.subject.decision_time_ns)) for i in d.intents)))


def greedy(count, name):
    spec = GraphSpec("g", "1", ("event",), (GraphInput("request", "features"),), (NodeSpec("x", "greedy", "1", {}, (Link("request", "input:request"),)),), "x", "strategy")
    return GraphStrategy(compile_graph(spec, registry(greedy=lambda p: Greedy(p, count, name))), prepare, run_id="r", prepare_version="1", compute_budget_ns=MS, permissions=LOCAL)


def test_超额意图由既有风控逐笔拒绝(books, desk):  # noqa: F811
    account = desk(Fixed("0.07"))
    r = run(books, greedy(10_000_000, lambda t: f"i{t}"), account)
    rejected = [x for t in r.trace if t["type"] == "gate" for x in t["rejections"]]
    assert rejected and all("order_e6" in x[1] for x in rejected) and not any(o.booked_e2 for o in account.oms.orders())


def test_重用意图标识由既有账户拦截并终止回放(books, desk):  # noqa: F811
    account = desk(Fixed("0.07"))
    with pytest.raises(Conflict):
        run(books, greedy(400, lambda t: "i1"), account)
    assert len(list(account.oms.orders())) == 1


class Asking:
    """只问逐笔是否收全，不交易。"""

    def __init__(self, params, seen):
        self.spec = ModuleSpec("asking", "1", params, (Port("request", "features"),), "intents", capabilities=("visible_state",))
        self._seen = seen

    def run(self, inputs, ctx):
        a = self._seen[ctx.clock.now_ns] = ctx.visible.trade_coverage(TICKER)
        return Result.abstain("no_trade", evidence_ids=tuple(sorted({a.evidence_id, *a.related_evidence} - {None})))


def test_模块经正式盘口库查询逐笔是否收全_与同一时刻直接查询相同(store, desk):  # noqa: F811
    """压力情景的附加行情延迟照样扣除，模块问不到还没送到的证明。"""
    trades = [lambda t, at=at, q=q: t.trade(at, f"t{q}", q, m=TICKER) for q, at in enumerate((0.5, 3.2, 6.5), 1)]
    books, seen = store(recorded_for(TICKER, *trades, lambda t: quiet_until(t, 8, 2, TICKER))), {}
    spec = GraphSpec("g", "1", ("event",), (GraphInput("request", "features"),), (NodeSpec("x", "asking", "1", {}, (Link("request", "input:request"),)),), "x", "strategy")
    s = GraphStrategy(compile_graph(spec, registry(asking=lambda p: Asking(p, seen))), prepare, run_id="r", prepare_version="1", compute_budget_ns=MS, permissions=LOCAL)
    run(books, s, desk(Fixed("0.07")), latency=replace(LATENCY, feed_stress_ns=700 * MS))
    assert seen == {t: books.trade_coverage_as_of(TICKER, t - 700 * MS) for t in seen}
    early, late = seen[7000 * MS], seen[8000 * MS]  # 6.5 秒收到的一笔，7 秒决策时因附加延迟还看不到
    assert early.ok and late.ok and early.value.proved_ns < late.value.proved_ns == books.trade_coverage_as_of(TICKER, 7000 * MS).value.proved_ns
    for o in s.outcomes:
        a = seen[o.run.decision_time_ns]
        assert o.trace[0]["reads"][0][:3] == [["trade_coverage", TICKER], a.evidence_id, a.reason] and o.trace[0]["reads"][0][3]["value"] == a.value
        assert o.output.reason == "no_trade" and "visible:trades" in o.output.sources and {a.evidence_id, *a.related_evidence} - {None} == set(o.output.evidence_ids)


class Counting(Asking):
    """数 [2, 3) 秒的逐笔。没有证明收全就弃权，不当作零。不列依据，由宿主补上。"""

    def run(self, inputs, ctx):
        a = self._seen[ctx.clock.now_ns] = ctx.visible.trade_coverage(TICKER)
        if not a.ok or a.value.since_ns > 2000 * MS or a.value.proved_ns < 3000 * MS:
            return Result.abstain("trades_unproven")
        return Result.abstain(f"trades:{sum(2000 <= t.trade_time_ms < 3000 for t in ctx.visible.trades(TICKER))}")


def test_迟到的争议缩短了收全的时段_读取记录能区分两次答案(store, desk):  # noqa: F811
    """G5-MOD-192-01：两份记录只差 7 秒收到的一条矛盾逐笔。主证据相同、都成功，可证明的起点不同。"""
    def go(disputed):
        seen, steps = {}, [lambda t, at=at, q=q: t.trade(at, f"t{q}", q, m=TICKER) for q, at in enumerate((0.5, 2.5, 6.0), 1)]
        if disputed:
            steps.append(lambda t: t.open(6.5, "c2", sub="b", markets=(TICKER,)).trade(7, "t2", 1, m=TICKER, conn="c2", count="9.00", ts_ms=2500))
        spec = GraphSpec("g", "1", ("event",), (GraphInput("request", "features"),), (NodeSpec("x", "asking", "1", {}, (Link("request", "input:request"),)),), "x", "strategy")
        s = GraphStrategy(compile_graph(spec, registry(asking=lambda p: Counting(p, seen))), prepare, run_id="r", prepare_version="1", compute_budget_ns=MS, permissions=LOCAL)
        run(store(recorded_for(TICKER, *steps, lambda t: quiet_until(t, 8, 2, TICKER))), s, desk(Fixed("0.07")))
        (last,) = [o for o in s.outcomes if o.run.decision_time_ns == 8000 * MS]
        return seen[8000 * MS], last, s.outcomes

    (a, clean, all_clean), (b, late, all_late) = go(False), go(True)
    assert a.ok and b.ok and a.evidence_id == b.evidence_id and a.value.proved_ns == b.value.proved_ns
    assert a.value.since_ns < 2500 * MS < b.value.since_ns and not a.related_evidence and len(b.related_evidence) == 2
    assert clean.trace[0]["reads"][0] != late.trace[0]["reads"][0]  # 只看覆盖这一条读取就能区分
    assert clean.run == late.run and clean.output.input_sha256 != late.output.input_sha256
    assert (clean.output.reason, late.output.reason) == ("trades:1", "trades_unproven")  # 缺失照记一次决策，不是零成交
    assert len(all_clean) == len(all_late) and set(b.related_evidence) < set(late.output.evidence_ids)
    assert go(True)[1].sha256 == late.sha256


@pytest.mark.parametrize("make", [NeverTrade, BuyWhenDiscovered])
def test_旧策略包成模块后回放结果逐项相同(books, desk, make):  # noqa: F811
    def wrapped():
        spec = GraphSpec("old", "1", ("event",), (), (NodeSpec("s", make.strategy_id, make.version, {}, ()),), "s", "strategy")
        r = registry()
        r.add(make.strategy_id, make.version, lambda params: StrategyModule(make(), params, frozen=FROZEN))

        def anything(clock, state, params):
            found = state.as_of((ENV, "contract", TICKER), max_age_ns=None)
            event = "unknown" if found.reason else found.value.definition.event_ticker  # 合约定义可见之前，旧策略本来就不出意图
            return Prepared({"event": Subject(ENV, f"s{clock.now_ns}", event, (TICKER,), "rules", clock.now_ns)}, {}, "syn")

        return GraphStrategy(compile_graph(spec, r), anything, run_id="r", prepare_version="1", compute_budget_ns=MS, permissions=LOCAL)

    a, b = desk(Fixed("0.07")), desk(Fixed("0.07"))
    old, new = run(books, make(), a, go=replay), run(books, wrapped(), b)
    assert old.outcome_sha256 == new.outcome_sha256 and old.trace_sha256 == new.trace_sha256 and end(a) == end(b)
    assert make is NeverTrade or end(a)[0] == CASH - 1_114_800 + 2_000_000
