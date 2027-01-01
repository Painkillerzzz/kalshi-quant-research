"""旧接口的适配：概率模型与策略不改一行即可成为模块，输出与直接调用相同。"""

from dataclasses import replace

import pytest
from modules_synthetic import MS, T, given, request, subject

from kqr.ledger.types import CancelRequested, Intent, MarketRef
from kqr.models.interface import Abstention, ModelCard, Prediction, State
from kqr.modules.adapters import ModelModule, StrategyModule, decision_of, prediction_of
from kqr.modules.graph import Registry
from kqr.modules.types import Amount, Context, Envelope, Received, Result, StateDef, check_payload
from kqr.replay.api import Clock, Decision
from kqr.replay.baselines import FixedIntents, NeverTrade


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


def ask(model, s=None, r=None):
    s, r = s or subject(), r or request()
    return ModelModule(model).run({"request": (Received("input:request", s, given(r, s)),)}, context(s))


def wrap(result, s, available=T + 5):
    return Envelope("m", "1", "c", "i", s.sha256, result.status, T, T, available, result.payload, result.reason, result.evidence_ids)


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


def test_模型声明随模型卡改变_就绪时刻与探索属性取自模型卡():
    a = ModelModule(Model()).spec
    assert (a.module_id, a.version, a.ready_at_ns, a.capabilities) == ("toy", "1", T - 10, ())
    other = Model()
    other.card = replace(Model.card, params_digest="p2", exploratory=True)
    b = ModelModule(other).spec
    assert b.sha256 != a.sha256 and b.exploratory
    r = Registry()
    r.add("toy", "1", lambda params: ModelModule(Model(), params))
    assert r.build("toy", "1", {}).spec == a


def test_模块输出可还原为既有预测并通过原有核对():
    s, r = subject(), request()
    p = prediction_of(wrap(ask(Model()), s), s, r, Model.card)
    p.check(r)
    assert p.p_yes("A-1") == pytest.approx(0.6) and p.intervals["A-1"] == (0.5, 0.7)
    a = prediction_of(wrap(Result.abstain("tie"), s), s, r, Model.card)
    a.check(r)
    assert isinstance(a, Abstention) and a.reason == "tie"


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
    assert decision_of(wrap(result, subject())) == strategy.decide(Clock(T, 3, 7), None, None, {})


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
    assert decision_of(e) == Decision.abstain(f"module_{status}:why")


def test_目标仓位不能直接当作决定():
    from kqr.modules.types import Target

    s = subject()
    with pytest.raises(ValueError, match="intents"):
        decision_of(wrap(Result.ok(Target((("A-1", 100),))), s))
