"""旧接口的适配：概率模型与策略不改一行即可成为模块，输出与直接调用相同。"""

import random
from dataclasses import replace
from datetime import timedelta

import pytest
import weather_synthetic as sky
from modules_synthetic import MS, Mean, T, given, graph, leaf, mean, registry, request, run_spec, subject

from kqr.ledger.types import CancelRequested, Intent, MarketRef
from kqr.models.interface import Abstention, Label, MarketTerms, ModelCard, Prediction, State, TrainingExample
from kqr.models.weather_high import adapter as weather
from kqr.models.weather_high import model as wx
from kqr.modules.adapters import ModelModule, StrategyModule, composite_card, decision_of, prediction_of
from kqr.modules.graph import Registry, bind, compile_graph
from kqr.modules.types import Amount, Context, Envelope, Frozen, Intents, Received, Result, StateDef, Subject, check_payload, digest, inherited
from kqr.replay.api import Clock, Decision
from kqr.replay.baselines import FixedIntents, NeverTrade
from kqr.research.experiment import Resampling
from kqr.research.forecast import evaluate, score


FROZEN = Frozen(T, "commit:1")  # 宿主登记的冻结时刻，晚于训练信息的截止


class Model:
    """与 BTC 模型同形：指数缺失是普通状态，按规则支付 NO。"""

    card = ModelCard("toy", "1", "raw", "f1", fit_time_ns=T - 10)

    def __init__(self, reason=None, states=None):
        self.reason, self.states = reason, states or (State("up", 0.6, ("A-1",)), State("down", 0.3), State("index_unavailable", 0.1), State("odd", 0.0, abnormal=True))

    def predict(self, req):
        if self.reason:
            return Abstention.answer(req, self.reason, ("x-A",))
        return Prediction.answer(req, card=self.card, states=self.states, intervals={"A-1": (0.5, 0.7)}, interval_level="0.9", evidence_ids=("x-A",))


def context(s=None, **kw):
    fields = {"run_id": "r", "node": "n", "subject": s or subject(), "started_at_ns": T, "deadline_ns": T + MS, "snapshot_id": "snap", "seed": 99, "clock": Clock(T, 3, 7), "mode": "offline", "limits": Amount()}
    return Context(**(fields | kw))


def ask(model, s=None, r=None, frozen=FROZEN):
    s, r = s or subject(), r or request()
    return ModelModule(model, frozen=frozen).run({"request": (Received("input:request", s, given(r, s)),)}, context(s))


def wrap(result, s, r=None, t=T, spec=None, **kw):
    """宿主写信封：上游是唯一的请求。"""
    up = (Received("input:request", s, given(r or request(), s)),)
    return Envelope("m", "1", "c", "i", s.sha256, result.status, t, t, t + 5, result.payload, result.reason, result.evidence_ids, **(inherited(s, up, spec or ModelModule(Model(), frozen=FROZEN).spec, result) | kw))


def test_概率模型的输出按支付归并到样本的状态表():
    r = ask(Model())
    check_payload("distribution", r.payload, subject())
    assert r.payload.probabilities == pytest.approx({"yes": 0.6, "no": 0.4, "abnormal": 0.0})
    assert r.payload.intervals == {"A-1": (0.5, 0.7)} and r.payload.interval_level == "0.9" and r.evidence_ids == ("x-A",)


def test_概率模型的弃权不变成数值():
    r = ask(Model("stale"))
    assert (r.status, r.payload, r.reason, r.evidence_ids) == ("abstained", None, "stale", ("x-A",))


def test_模型的状态与状态表错位即报错():
    missing = (State("up", 0.6, ("A-1",)), State("odd", 0.4, abnormal=True))  # 漏列 NO，不代为补零
    with pytest.raises(ValueError, match="状态表"):
        ask(Model(states=missing))
    wider = replace(subject(), tickers=("A-1", "A-2"), states=(StateDef("one", ("A-1",)), StateDef("two", ("A-2",)), StateDef("none"), StateDef("abnormal", abnormal=True)))
    with pytest.raises(ValueError):
        ask(Model(), wider)


def test_模型声明随模型卡与冻结时刻改变():
    a = ModelModule(Model(), frozen=FROZEN).spec
    assert (a.module_id, a.version, a.fit_time_ns, a.frozen, a.capabilities) == ("toy", "1", T - 10, FROZEN, ())
    assert len({x.sha256 for x in (a, ModelModule(Model()).spec, ModelModule(Model(), frozen=Frozen(T - 1, "commit:1")).spec, ModelModule(Model(), frozen=Frozen(T, "commit:2")).spec)}) == 4
    other = Model()
    other.card = replace(Model.card, params_digest="p2", exploratory=True)
    b = ModelModule(other, frozen=FROZEN).spec
    assert b.sha256 != a.sha256 and b.exploratory
    r = Registry()
    r.add("toy", "1", lambda params: ModelModule(Model(), params, frozen=FROZEN))
    assert r.build("toy", "1", {}).spec == a


def test_模块输出可还原为既有预测并通过原有核对():
    s, r = subject(), request()
    p = prediction_of(wrap(ask(Model()), s), s, r, Model.card)
    p.check(r)
    assert p.p_yes("A-1") == pytest.approx(0.6) and p.intervals["A-1"] == (0.5, 0.7)
    a = prediction_of(wrap(Result.abstain("tie"), s), s, r, Model.card)
    a.check(r)
    assert isinstance(a, Abstention) and a.reason == "tie"


@pytest.mark.parametrize("result", [Result.abstain("tie"), None])
def test_答案只能交给它所依据的那个请求(result):
    """规则、决策时刻、特征值、证据任一改变，旧结果都不能重新署名，弃权也一样。"""
    s, r = subject(), request()
    e = wrap(result or ask(Model()), s)
    prediction_of(e, s, r, Model.card)
    later = replace(r, decision_time_ns=T + 1)
    evidence = replace(r, features=(replace(r.features[0], evidence_ids=("y-A",)),))
    for other in (request(definition="v2"), later, request(value=2.0), evidence):
        for about in (s, Subject.of(other, s.sample_id, s.states)):
            with pytest.raises(ValueError, match="请求|样本"):
                prediction_of(e, about, other, Model.card)


def toy_plan(frozen, model=None):
    from kqr.modules.graph import Link, NodeSpec

    r = registry(toy=lambda params: ModelModule(model or Model(), params, frozen=frozen))
    return compile_graph(graph(NodeSpec("m", "toy", "1", {}, (Link("request", "input:request"),))), r)


def test_训练信息的截止不能代替冻结时刻():
    """只用到 T-10 的信息，参数却在 T+1 才冻结，T 时刻还没有这个模型。"""
    bind(toy_plan(Frozen(T, "commit:1")), run_spec())
    for frozen in (Frozen(T + 1, "commit:1"), None):
        with pytest.raises(ValueError, match="冻结"):
            bind(toy_plan(frozen), run_spec())
        bind(toy_plan(frozen), run_spec(exploratory=True))
    with pytest.raises(ValueError, match="冻结"):  # 冻结不得早于所用信息
        ModelModule(Model(), frozen=Frozen(T - 11, "commit:1"))
    future = Model()
    future.card = replace(Model.card, fit_time_ns=T + 1)
    with pytest.raises(ValueError, match="决策之后"):  # 用了未来信息，探索也不行
        bind(toy_plan(Frozen(T + 2, "commit:1"), future), run_spec(exploratory=True))


OTHER_CARDS = [replace(Model.card, **kw) for kw in ({"params_digest": "p2"}, {"calibration_version": "iso"}, {"model_version": "2"}, {"training_digest": "d", "training_samples": 3})]


@pytest.mark.parametrize("card", OTHER_CARDS)
def test_模型返回别的模型卡即报错(card):
    swapped = Model()
    module = ModelModule(swapped, frozen=FROZEN)
    s, r = subject(), request()
    inputs = {"request": (Received("input:request", s, given(r, s)),)}
    swapped.predict = lambda req: replace(Model().predict(req), card=card)
    with pytest.raises(ValueError, match="模型卡"):
        module.run(inputs, context(s))
    del swapped.predict
    swapped.card = card  # 构造之后换了卡，弃权也不能算作原模型的
    swapped.reason = "stale"
    with pytest.raises(ValueError, match="模型卡"):
        module.run(inputs, context(s))


@pytest.mark.parametrize("card", OTHER_CARDS)
@pytest.mark.parametrize("result", [Result.abstain("tie"), None])
def test_还原时不能换署其他模型(card, result):
    s, r = subject(), request()
    e = wrap(result or ask(Model()), s)
    prediction_of(e, s, r, Model.card)
    with pytest.raises(ValueError, match="模型卡"):
        prediction_of(e, s, r, card)


def test_组合输出须用它自己声明的组合卡():
    s, r = subject(), request()
    one, two = (compile_graph(graph(leaf("x", 0.4), leaf("y", p), mean("m", "x", "y")), registry()) for p in (0.6, 0.7))
    a, b = (composite_card(p, feature_version="f1") for p in (one, two))
    assert a.params_digest == one.sha256 and a != b and not a.exploratory
    e = wrap(ask(Model()), s, spec=Mean({}).spec)
    with pytest.raises(ValueError, match="模型卡"):  # 聚合节点自己没有卡，须由宿主按整图写入
        prediction_of(e, s, r, a)
    mine = replace(e, card_sha256=digest(a))
    assert prediction_of(mine, s, r, a).card == a
    with pytest.raises(ValueError, match="模型卡"):
        prediction_of(mine, s, r, b)
    fitted = composite_card(toy_plan(FROZEN), feature_version="f1")
    assert fitted.fit_time_ns == T - 10


def test_依据多个请求的组合不能算作其中一个请求的答案():
    s, r, other = subject(), request(), request(value=2.0)
    e = wrap(ask(Model()), s)
    both = replace(e, requests=tuple(sorted((r.digest(), other.digest()))))
    for bad in (both, replace(e, requests=())):
        for q in (r, other):
            with pytest.raises(ValueError, match="请求"):
                prediction_of(bad, s, q, Model.card)


@pytest.mark.parametrize("result", [Result.abstain("tie"), None])
def test_探索标记不能在还原时丢失(result):
    s, r = subject(), request()
    explore = replace(r, exploratory=True)
    e = wrap(result or ask(Model(), r=explore), s, explore)
    assert e.exploratory and prediction_of(e, s, explore, Model.card).exploratory
    with pytest.raises(ValueError, match="请求"):
        prediction_of(e, s, r, Model.card)
    for bad, q in [(wrap(result or ask(Model()), s, exploratory=True), r), (replace(e, exploratory=False), explore)]:
        with pytest.raises(ValueError, match="探索"):
            prediction_of(bad, s, q, Model.card)


def weather_samples(n=6):
    """合成天气的评估样本：三个时段，其中一部分带日界不确定标记。"""
    rng, made, outcomes, out = random.Random(3), {k: [] for k in sky.SLOTS}, [], []
    for i in range(60 + n):
        day = sky.FIRST + timedelta(days=i)
        run, seen, label, high = sky.world(day, rng)
        start, end = sky.climate_day(sky.NY, day)
        for slot in sky.SLOTS:
            f = wx.features(sky.NY, day, "SYN", start + slot * sky.H, [run], seen)
            if i >= 60:
                f = replace(f, flags=("day_boundary_uncertain",)) if i % 2 else replace(f, flags=())
                rows = []
                for b in sky.ladder(high):
                    kind = "less" if b.lo is None else "greater" if b.hi is None else "between"
                    low, top = (None, str(b.hi + 1)) if b.lo is None else (str(b.lo - 1), None) if b.hi is None else (str(b.lo), str(b.hi))
                    won = (b.lo is None or int(label.value) >= b.lo) and (b.hi is None or int(label.value) <= b.hi)
                    terms = MarketTerms(f"{day}-{b.ticker}", "0" * 64, kind, low, top, "degF", end, f"terms-{b.ticker}", "V1", start - 100 * sky.H)
                    rows.append((terms, Label(terms.ticker, "yes" if won else "no", label.evidence_id, "V1", label.known_at_ns)))
                req = weather.request("synthetic", "SYN", f"E-{day}", tuple(t for t, _ in rows), sky.NY, day, "SYN", wx.UNSPECIFIED, f, f.decision_ns)
                fit = start - 10 * sky.H
                model = weather.Model(wx.ROLLING, sky.PARAMS, sky.NY, "SYN", wx.UNSPECIFIED, fit, made[slot], outcomes)
                out.append((TrainingExample(req, tuple(x for _, x in rows), weather.group_id(sky.NY, day), ()), model))
            made[slot].append(wx.sample(f, seen, label))
        outcomes.append(wx.outcome(sky.NY, label, seen))
    return out


def test_天气模型经模块往返后分层_质量标记与各组评分都不变():
    direct, through = [], []
    for example, model in weather_samples():
        r = example.request
        answer = model.predict(r)
        table = tuple(StateDef(x.name, x.yes_markets, x.abnormal) for x in answer.states)
        s = Subject.of(r, example.group_id, table)
        frozen = Frozen(model.card.fit_time_ns, "syn:fit")
        e = wrap(ask(model, s, r, frozen), s, r, r.decision_time_ns, ModelModule(model, frozen=frozen).spec)
        back = prediction_of(e, s, r, model.card)
        assert (back.strata, back.quality_flags) == (answer.strata, answer.quality_flags)
        direct.append((example, answer))
        through.append((example, back))
    a, b = score(direct), score(through)
    assert a == b
    rs = Resampling(block_days=1, day_offset_ns=0, resamples=1000, seed=1)
    x, y = evaluate(a, rs, alpha=0.1), evaluate(b, rs, alpha=0.1)
    assert x.strata == y.strata and {"flag:day_boundary_uncertain", "phase:before", "phase:during"} <= set(x.strata)


def test_投票结果不能还原为可评分的预测():
    from kqr.modules.types import Choice

    s = subject()
    vote = wrap(Result.ok(Choice(s.table_sha256, "yes", {"yes": 2, "no": 1}, 3)), s)
    with pytest.raises(ValueError, match="distribution"):
        prediction_of(vote, s, request(), Model.card)


def intent(**kw):
    return Intent(**({"environment": "synthetic", "intent_id": "i1", "strategy_id": "fixed_intents", "market": MarketRef("A-1", "A", "SYN", 0, 100, "binary_1usd"), "outcome_side": "yes", "limit_yes_e4": 5000,
                      "count_e2": 100, "tif": "ioc", "decided_at_ns": T, "valid_until_ns": T + 1, "signal_evidence": ("e",), "expected_edge_e6": None} | kw))  # fmt: skip


@pytest.mark.parametrize("strategy", [NeverTrade(), FixedIntents({T: [intent()]}, [T]), FixedIntents({T: [CancelRequested("synthetic", "i0", "e")]}, [T])])
def test_既有策略经模块得到与直接调用相同的决定(strategy):
    result = StrategyModule(strategy).run({}, context())
    assert decision_of(wrap(result, subject()), subject(), "synthetic") == strategy.decide(Clock(T, 3, 7), None, None, {})


def test_既有策略收到原始时钟_可见状态_账户与参数():
    seen = []

    class Spy:
        strategy_id, version, config = "spy", "1", {"k": 1}

        def decide(self, *args):
            seen.append(args)
            return Decision.abstain("no")

    state, account = object(), object()
    module = StrategyModule(Spy(), run_params={"q": 1})
    module.run({}, context(visible=state, account=account))
    assert seen == [(Clock(T, 3, 7), state, account, {"q": 1})]
    assert set(module.spec.capabilities) == {"visible_state", "account_view"} and module.spec.state_version
    assert module.spec.sha256 != StrategyModule(Spy(), run_params={"q": 2}).spec.sha256


def test_运行参数在构造时深度冻结_之后的修改不进入执行():
    seen = []

    class Spy(NeverTrade):
        def decide(self, clock, state, account, params):
            seen.append((params["count"], params["limits"]["max"], list(params["levels"])))
            return Decision.abstain("no")

    params = {"count": 1, "limits": {"max": 5}, "levels": [1, 2]}
    module = StrategyModule(Spy(), run_params=params)
    before = module.spec.sha256
    params["count"], params["limits"]["max"] = 9, 9
    params["levels"].append(3)
    module.run({}, context())
    assert seen == [(1, 5, [1, 2])] and module.spec.sha256 == before
    assert StrategyModule(Spy(), run_params=params).spec.sha256 != before
    assert StrategyModule(Spy(), run_params={"count": 1, "limits": {"max": 6}, "levels": [1, 2]}).spec.sha256 != before


def test_策略配置在构造之后改变即拒绝运行():
    class Loose(NeverTrade):
        config = {"limits": {"max": 5}}

    module = StrategyModule(Loose())
    module.run({}, context())
    Loose.config["limits"]["max"] = 6
    with pytest.raises(ValueError, match="配置"):
        module.run({}, context())


def test_策略没有返回决定即报错():
    class Bad(NeverTrade):
        def decide(self, *args):
            return None

    with pytest.raises(TypeError):
        StrategyModule(Bad()).run({}, context())


@pytest.mark.parametrize("status", ["missing", "error", "expired", "over_budget", "denied"])
def test_失败的顶层结果成为放弃并保留状态与原因(status):
    s = subject()
    e = replace(wrap(Result.abstain("x"), s), status=status, reason="why")
    assert decision_of(e, s, "synthetic") == Decision.abstain(f"module_{status}:why")


def test_目标仓位不能直接当作决定():
    from kqr.modules.types import Target

    s = subject()
    with pytest.raises(ValueError, match="intents"):
        decision_of(wrap(Result.ok(Target((("A-1", 100),))), s), s, "synthetic")


def test_别的时刻或委托环境的意图不能成为本次决定():
    s, later = subject(), subject(at=T + 1)
    for result in (Result.ok(Intents((intent(),))), Result.abstain("no")):
        with pytest.raises(ValueError, match="样本"):
            decision_of(wrap(result, s), later, "synthetic")
    with pytest.raises(ValueError, match="环境"):
        decision_of(wrap(Result.ok(Intents((intent(),))), s), s, "replay")


def test_决定只接受行情环境允许的委托环境():
    """单独调用也挡住：合成样本的意图不得进 paper，即使意图与传入的环境一致。"""
    s = subject()
    e = lambda env: wrap(Result.ok(Intents((replace(intent(), environment=env),))), s)  # noqa: E731
    assert decision_of(e("replay"), s, "replay").intents[0].environment == "replay"
    with pytest.raises(ValueError, match="委托环境"):
        decision_of(e("paper"), s, "paper")
