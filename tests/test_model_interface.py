"""概率模型接口：标签与未来信息在类型上不可达，多分桶输出必须联合一致。"""

import ast
import dataclasses
from pathlib import Path

from dataclasses import asdict

import pytest

from kqr.models import interface
from kqr.core.canonical import digest
from kqr.models.interface import Abstention, Feature, Label, MarketTerms, ModelCard, Prediction, PredictionRequest, State, Target, TrainingExample

T = 1_000
CARD = ModelCard("syn", "1", "raw", "f1", fit_time_ns=500, training_digest=None, exploratory=False)


def market(ticker, kind="greater", floor="1", cap=None):
    return MarketTerms(ticker, "sha-" + ticker, kind, floor, cap, "degF", 2_000, "def-" + ticker, "V1", 900)


def request(*tickers, features=(), exploratory=False):
    return PredictionRequest("synthetic", "SYN-S", "SYN-E", tuple(market(t) for t in tickers), T, "f1", tuple(features), exploratory)


def predict(states, intervals, req=None, **kw):
    fields = {"card": CARD, "states": tuple(states), "intervals": intervals, "interval_level": "0.90", "evidence_ids": ()}
    return Prediction.answer(req or request(*(intervals or ("A",))), **(fields | kw))


SURE = ([State("a", 0.9, ("A",)), State("x", 0.1, abnormal=True)], {"A": (0.8, 1.0)})


def test_bucket_probabilities_come_from_one_distribution():
    """两桶加空隙加异常结算：NO 的概率不含异常结算，三者之和为一。"""
    p = predict(
        [State("a", 0.5, ("A",)), State("b", 0.3, ("B",)), State("gap", 0.05, ()), State("abnormal", 0.15, abnormal=True)],
        {"A": (0.4, 0.6), "B": (0.2, 0.4)},
    )
    assert p.p_yes("A") == 0.5
    assert p.p_no("A") == pytest.approx(0.35)
    assert p.p_abnormal == 0.15
    p.check(request("A", "B"))


def test_nested_thresholds_share_states():
    """“高于 40”包含“高于 50”，同一状态可令多个市场同时为 YES，因此概率天然单调。"""
    p = predict([State("40s", 0.3, ("GT40",)), State("50+", 0.6, ("GT40", "GT50")), State("abnormal", 0.1, abnormal=True)], {"GT40": (0.8, 1.0), "GT50": (0.5, 0.7)})
    assert p.p_yes("GT40") == pytest.approx(0.9)
    assert p.p_yes("GT50") == pytest.approx(0.6)


@pytest.mark.parametrize(
    "states, intervals, message",
    [
        ([State("a", 0.5, ("A",)), State("x", 0.4, abnormal=True)], {"A": (0.4, 0.6)}, "之和"),
        ([State("a", 1.0, ("A",))], {"A": (0.9, 1.0)}, "异常结算"),
        ([State("a", 0.9, ("A",)), State("x", 0.1, abnormal=True)], {"A": (0.1, 0.2)}, "区间"),
        ([State("a", 0.9, ("A",)), State("x", 0.1, abnormal=True)], {}, "区间"),
        ([State("a", 0.5, ("A",)), State("a", 0.4, ()), State("x", 0.1, abnormal=True)], {"A": (0.4, 0.6)}, "状态"),
    ],
)
def test_inconsistent_distributions_are_rejected(states, intervals, message):
    with pytest.raises(ValueError, match=message):
        predict(states, intervals)


@pytest.mark.parametrize("p", [float("nan"), -0.1, 1.1])
def test_state_probability_must_be_a_probability(p):
    with pytest.raises(ValueError):
        State("a", p, ("A",))


def test_abnormal_state_cannot_name_a_yes_market():
    with pytest.raises(ValueError):
        State("x", 0.1, ("A",), abnormal=True)


def test_prediction_must_cover_exactly_the_requested_markets():
    predict(*SURE).check(request("A"))
    with pytest.raises(ValueError, match="全部市场"):
        predict(*SURE, req=request("A", "B")).check(request("A", "B"))


def test_prediction_is_bound_to_the_exact_request():
    """G5-MOD-01：只换特征值、证据、合约定义、时刻或探索标志，旧预测都不能再用。"""
    f = Feature("x", 1.5, evidence_ids=("e1",), available_at_ns=T, tier="V1")
    req = request("A", features=[f])
    p = predict(*SURE, req=req)
    p.check(request("A", features=[f]))
    m = req.markets[0]
    for other in (
        request("A", features=[dataclasses.replace(f, value=1.6)]),
        request("A", features=[dataclasses.replace(f, evidence_ids=("e2",))]),
        dataclasses.replace(req, markets=(dataclasses.replace(m, definition_sha256="other"),)),
        dataclasses.replace(req, decision_time_ns=T + 1),
        dataclasses.replace(req, feature_version="f2"),
        dataclasses.replace(req, exploratory=True),
    ):
        with pytest.raises(ValueError, match="请求"):
            p.check(other)
        with pytest.raises(ValueError, match="请求"):
            Abstention.answer(req, "stale").check(other)
    Abstention.answer(req, "stale").check(req)


def test_exploratory_answer_stays_exploratory_with_a_certified_model_card():
    """模型卡本身不是探索，但请求用了 V3 特征：结果带探索属性，去掉标志也不能冒充认证结果。"""
    v3 = Feature("x", 1.5, evidence_ids=("e1",), available_at_ns=None, tier="V3", assumed_at_ns=T)
    req = request("A", features=[v3], exploratory=True)
    p = predict(*SURE, req=req)
    assert p.exploratory
    with pytest.raises(ValueError, match="请求"):
        dataclasses.replace(p, exploratory=False).check(req)
    with pytest.raises(ValueError, match="请求"):
        p.check(request("A"))


def test_model_fitted_after_the_decision_cannot_answer():
    late = dataclasses.replace(CARD, fit_time_ns=T + 1)
    p = predict(*SURE, card=late)
    with pytest.raises(ValueError, match="拟合"):
        p.check(request("A"))


def test_exploratory_model_cannot_answer_a_certified_request():
    card = dataclasses.replace(CARD, exploratory=True)
    req = request("A", exploratory=True)
    predict(*SURE, req=req, card=card).check(req)
    with pytest.raises(ValueError, match="探索"):
        predict(*SURE, card=card).check(request("A"))


def test_request_rejects_features_from_the_future():
    ok = Feature("x", 1.5, evidence_ids=("e1",), available_at_ns=T, tier="V1")
    assert request("A", features=[ok]).feature("x").value == 1.5
    with pytest.raises(ValueError, match="决策之后"):
        request("A", features=[dataclasses.replace(ok, available_at_ns=T + 1)])


def test_unproven_features_only_enter_exploratory_requests():
    f = Feature("x", 1.5, evidence_ids=("e1",), available_at_ns=None, tier="V3", assumed_at_ns=T)
    assert request("A", features=[f], exploratory=True).feature("x").value == 1.5
    with pytest.raises(ValueError, match="探索"):
        request("A", features=[f])
    with pytest.raises(ValueError, match="决策之后"):
        request("A", features=[dataclasses.replace(f, assumed_at_ns=T + 1)], exploratory=True)


@pytest.mark.parametrize(
    "fields",
    [
        {"value": None},
        {"value": 1.0, "reason": "stale"},
        {"value": float("nan"), "evidence_ids": ("e",), "available_at_ns": 1, "tier": "V1"},
        {"value": 1.0, "evidence_ids": (), "available_at_ns": 1, "tier": "V1"},
        {"value": 1.0, "evidence_ids": ("e",), "available_at_ns": 1, "tier": "V3"},
        {"value": 1.0, "evidence_ids": ("e",), "available_at_ns": None, "tier": "V3"},
    ],
)
def test_feature_is_either_evidenced_or_missing_with_a_reason(fields):
    with pytest.raises(ValueError):
        Feature("x", **fields)


def missing(reason="conflict", **kw):
    return Feature("x", None, reason, **kw)


@pytest.mark.parametrize(
    "fields",
    [
        {"evidence_ids": ("e",), "tier": "V1"},
        {"evidence_ids": ("e",)},
        {"tier": "V1", "available_at_ns": 100},
        {"available_at_ns": 100},
        {"assumed_at_ns": 100},
        {"evidence_ids": ("e",), "tier": "V3"},
        {"evidence_ids": ("e",), "tier": "V3", "available_at_ns": 100},
    ],
)
def test_missing_value_with_partial_evidence_is_rejected(fields):
    """G5-MOD-02：缺失本身也是信号，它所依据的证据须与取值同样受检。"""
    with pytest.raises(ValueError):
        missing(**fields)


def test_evidence_behind_a_missing_value_must_be_visible_at_the_decision():
    at_100 = lambda f, **kw: dataclasses.replace(request("A"), markets=(dataclasses.replace(market("A"), available_at_ns=50),), decision_time_ns=100, features=(f,), **kw)
    seen = missing(evidence_ids=("e",), tier="V1", available_at_ns=100)
    assert at_100(seen).feature("x").reason == "conflict"
    with pytest.raises(ValueError, match="决策之后"):
        at_100(dataclasses.replace(seen, available_at_ns=101))
    v3 = missing(evidence_ids=("e",), tier="V3", assumed_at_ns=100)
    with pytest.raises(ValueError, match="探索"):
        at_100(v3)
    at_100(v3, exploratory=True)


def test_missing_value_without_any_evidence_is_allowed_only_when_the_reason_claims_none():
    assert request("A", features=[missing("not_yet_available")]).feature("x").value is None
    for reason in ("conflict", "stale"):
        with pytest.raises(ValueError, match="证据"):
            missing(reason)


def test_contract_terms_must_be_visible_at_the_decision():
    """行权价可能在开盘时才公布；用回填的最终定义构造请求即为未来信息。"""
    late = dataclasses.replace(market("A"), available_at_ns=T + 1)
    with pytest.raises(ValueError, match="决策之后"):
        dataclasses.replace(request("A"), markets=(late,))
    v3 = dataclasses.replace(market("A"), tier="V3", available_at_ns=None, assumed_at_ns=T)
    with pytest.raises(ValueError, match="探索"):
        dataclasses.replace(request("A"), markets=(v3,))
    dataclasses.replace(request("A"), markets=(v3,), exploratory=True)


def test_answers_can_only_cite_evidence_from_the_request():
    f = Feature("x", 1.5, evidence_ids=("e1",), available_at_ns=T, tier="V1")
    req = request("A", features=[f])
    predict(*SURE, req=req, evidence_ids=("e1", "def-A")).check(req)
    Abstention.answer(req, "stale", ("e1",)).check(req)
    for bad in (predict(*SURE, req=req, evidence_ids=("later",)), Abstention.answer(req, "stale", ("later",))):
        with pytest.raises(ValueError, match="证据"):
            bad.check(req)


def test_example_knows_when_its_last_label_became_known():
    labels = (Label("A", "yes", "e1", "V1", 3_000), Label("B", "no", "e2", "V1", 3_500))
    ex = TrainingExample(request("A", "B"), labels, "g")
    assert ex.known_at_ns() == 3_500
    unproven = dataclasses.replace(ex, labels=(labels[0], Label("B", "no", "e2", "V3", None, assumed_at_ns=4_000)))
    assert unproven.known_at_ns() is None
    assert unproven.known_at_ns(exploratory=True) == 4_000


def test_example_needs_one_label_per_market_known_after_the_decision():
    with pytest.raises(ValueError, match="标签"):
        TrainingExample(request("A", "B"), (Label("A", "yes", "e1", "V1", 3_000),), "g")
    with pytest.raises(ValueError, match="决策"):
        TrainingExample(request("A"), (Label("A", "yes", "e1", "V1", T),), "g")


def test_numeric_targets_delay_when_an_example_may_be_used():
    """标签先公布、复核后的最终值后公布时，样本以较晚者为准。"""
    ex = TrainingExample(request("A"), (Label("A", "yes", "e1", "V1", 3_000),), "g", (Target("final", "47", "e2", "V1", 5_000),))
    assert ex.known_at_ns() == 5_000
    assert dataclasses.replace(ex, targets=(Target("final", "47", "e2", "V3", None, 5_000),)).known_at_ns() is None
    with pytest.raises(ValueError, match="决策"):
        dataclasses.replace(ex, targets=(Target("max_so_far", "40", "e2", "V1", T),))


def test_request_type_has_no_label_fields():
    names = {f.name for t in (PredictionRequest, MarketTerms, Feature) for f in dataclasses.fields(t)}
    assert not names & {"result", "label", "labels", "settlement_value", "expiration_value", "settlement_ts", "volume", "open_interest"}


def test_abstention_requires_a_reason():
    with pytest.raises(ValueError):
        Abstention("", "digest", False)


def test_probability_given_normal_settlement_excludes_the_abnormal_state():
    p = predict([State("a", 0.6, ("A",)), State("b", 0.2, ()), State("x", 0.2, abnormal=True)], {"A": (0.5, 0.7)}, strata={"vol": "high"})
    assert p.p_yes_given_normal("A") == pytest.approx(0.75)
    assert p.strata["vol"] == "high"
    with pytest.raises(TypeError):
        p.strata["vol"] = "low"


def test_request_digest_is_that_of_the_fully_expanded_request():
    """逐字定义：各层展开成字典，特征取值写成浮点的最短表示。"""
    fs = [Feature("a", 1.0, None, ("e1", "e2"), 5, "V1"), Feature("b", None, "missing"), Feature("c", 0.1, None, ("e",), None, "V3", 7)]
    for r in (request("A", "B", features=fs, exploratory=True), request("A")):
        row = asdict(r)
        row["markets"] = list(row["markets"])
        row["features"] = [f | {"value": None if f["value"] is None else repr(float(f["value"])), "evidence_ids": list(f["evidence_ids"])} for f in row["features"]]
        assert r.digest() == digest(row)


@dataclasses.dataclass(frozen=True)
class Versioned(MarketTerms):
    """扩展类型：附加的业务字段放在槽位里，不在实例字典中。"""

    __slots__ = ("edition",)
    _: dataclasses.KW_ONLY
    edition: str

    def __init__(self, base, edition):
        for k, v in vars(base).items():
            object.__setattr__(self, k, v)
        object.__setattr__(self, "edition", edition)


def test_request_digest_covers_declared_fields_and_nothing_else():
    """PM G0-CI-185-01：扩展类型只改附加字段也能区分；对象上挂的非业务缓存不影响摘要。"""
    base = request("A", features=[Feature("a", 1.0, None, ("e",), 5, "V1")])
    one, two = (dataclasses.replace(base, markets=(Versioned(base.markets[0], e),)) for e in ("1", "2"))
    assert "edition" not in vars(one.markets[0]) and len({base.digest(), one.digest(), two.digest()}) == 3
    before = base.digest()
    for x in (base, base.markets[0], base.features[0]):
        object.__setattr__(x, "_kept", "缓存")
    assert base.digest() == before


def test_request_digest_changes_with_any_input():
    f = Feature("x", 1.5, evidence_ids=("e1",), available_at_ns=T, tier="V1")
    base = request("A", features=[f]).digest()
    assert base == request("A", features=[f]).digest()
    others = [request("A", features=[dataclasses.replace(f, value=1.5000000001)]), request("A", features=[dataclasses.replace(f, evidence_ids=("e2",))]), request("B", features=[f])]
    assert base not in {o.digest() for o in others}


def test_models_depend_only_on_core():
    """模型拿不到采集、数据库或网络；反向依赖会让回放与策略绕进研究层。"""
    root = Path(interface.__file__).parent
    for f in root.rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names] if isinstance(node, ast.Import) else []
            for n in names:
                assert not n.startswith("kqr.") or n.startswith(("kqr.core", "kqr.models")), f"{f.name} 引用了 {n}"
                assert n.split(".")[0] not in {"sqlite3", "duckdb", "socket", "urllib", "http", "websockets", "requests"}, f"{f.name} 引用了 {n}"


def test_a_quote_spread_is_not_claimed_as_a_confidence_interval():
    assert predict(*SURE, interval_level=None).interval_level is None
    with pytest.raises(ValueError, match="覆盖率"):
        predict(*SURE, interval_level="1")
