"""G5-MOD-03：时刻、概率与标识在构造时按声明类型严格核对，任何异常值都到不了模型。"""

import dataclasses
import datetime
import math
import typing

import pytest

from kqr.core.strict import strict
from kqr.models import interface
from kqr.models.interface import Feature, Label, MarketTerms, ModelCard, Prediction, PredictionRequest, State, Target, TrainingExample
from kqr.research import experiment

BAD_TIMES = [math.nan, math.inf, -math.inf, True, False, 100.0, "100"]


def feature(**kw):
    return Feature(**({"name": "x", "value": 1.0, "evidence_ids": ("e",), "available_at_ns": 100, "tier": "V1"} | kw))


def terms(**kw):
    return MarketTerms(**(dict(ticker="A", definition_sha256="s", strike_type="greater", floor_strike_raw="1", cap_strike_raw=None, strike_unit="x", close_time_ns=200, evidence_id="d", tier="V1", available_at_ns=100) | kw))


def request(at=100, features=(), exploratory=False, markets=None):
    return PredictionRequest("synthetic", "S", "E", markets or (terms(),), at, "f", tuple(features), exploratory)


@pytest.mark.parametrize("t", BAD_TIMES)
def test_every_visibility_time_must_be_an_integer(t):
    builders = [
        lambda: feature(available_at_ns=t),
        lambda: feature(value=None, reason="conflict", available_at_ns=t),
        lambda: feature(available_at_ns=None, tier="V3", assumed_at_ns=t),
        lambda: terms(available_at_ns=t),
        lambda: terms(available_at_ns=None, tier="V3", assumed_at_ns=t),
        lambda: terms(close_time_ns=t),
        lambda: request(at=t),
        lambda: ModelCard("m", "1", "raw", "f", fit_time_ns=t),
        lambda: Label("A", "yes", "e", "V1", t),
        lambda: Label("A", "yes", "e", "V3", None, t),
        lambda: Target("y", "1", "e", "V1", t),
        lambda: Target("y", "1", "e", "V3", None, t),
    ]
    for build in builders:
        with pytest.raises(ValueError):
            build()


def test_nan_decision_cannot_admit_future_evidence():
    with pytest.raises(ValueError):
        request(at=math.nan, features=[feature(available_at_ns=101)])
    with pytest.raises(ValueError, match="决策之后"):
        request(at=100, features=[feature(available_at_ns=101)])
    assert request(at=100, features=[feature(available_at_ns=100)]).feature("x").value == 1.0


@pytest.mark.parametrize("value", [math.nan, math.inf, True, "1"])
def test_feature_values_must_be_finite_numbers(value):
    with pytest.raises(ValueError):
        feature(value=value)


def test_mutable_or_mistyped_containers_are_rejected():
    for build in (
        lambda: feature(evidence_ids=["e"]),
        lambda: feature(evidence_ids="e"),
        lambda: feature(evidence_ids=(1,)),
        lambda: request(exploratory=1),
        lambda: PredictionRequest("synthetic", "S", "E", ({},), 100, "f", ()),
        lambda: TrainingExample(request(), [Label("A", "yes", "e", "V1", 200)], "g"),
    ):
        with pytest.raises(ValueError):
            build()


@pytest.mark.parametrize("module", [interface, experiment])
def test_no_type_is_left_unchecked(module):
    """新增的类型漏加核对时，这里会失败。"""
    for name, cls in vars(module).items():
        if dataclasses.is_dataclass(cls) and cls.__module__ == module.__name__:
            assert getattr(cls, "__strict__", False), f"{name} 未做类型核对"
            typing.get_type_hints(cls)


def test_unsupported_annotations_fail_loudly():
    @dataclasses.dataclass(frozen=True)
    @strict
    class Odd:
        x: complex

    with pytest.raises(TypeError, match="complex"):
        Odd(1j)


def test_dates_are_accepted_but_datetimes_are_not():
    @dataclasses.dataclass(frozen=True)
    @strict
    class Day:
        d: datetime.date

    Day(datetime.date(2026, 1, 1))
    for bad in (datetime.datetime(2026, 1, 1), "2026-01-01"):
        with pytest.raises(ValueError):
            Day(bad)


@pytest.mark.parametrize("bad", [10**400, -(10**400)])
def test_integers_too_large_for_a_float_are_rejected_with_a_diagnosis(bad):
    """G5-MOD-04：转换溢出须报字段名，而不是抛出 OverflowError。"""
    with pytest.raises(ValueError, match="Feature.value"):
        feature(value=bad)


@pytest.mark.parametrize("bad", [math.nan, math.inf, 10**400, True])
def test_non_finite_numbers_nested_in_intervals_are_rejected(bad):
    states = (State("yes", 0.5, ("A",)), State("no", 0.5), State("x", 0.0, abnormal=True))
    card = ModelCard("m", "1", "raw", "f", fit_time_ns=0)
    for interval in ((bad, 1.0), (0.0, bad)):
        with pytest.raises(ValueError, match="Prediction.intervals"):
            Prediction.answer(request(), card=card, states=states, intervals={"A": interval}, interval_level=None, evidence_ids=())


class Text(str):
    pass


@dataclasses.dataclass(frozen=True)
@strict
class Mixed:
    one: int
    maybe: str | None = None
    many: tuple[int, ...] = ()
    pairs: tuple[tuple[str, int], ...] = ()
    rate: float | None = None


@pytest.mark.parametrize("bad", [
    {"one": True}, {"one": 1.0}, {"one": None}, {"maybe": Text("a")}, {"maybe": 1}, {"many": (1, True)}, {"many": (1, None)}, {"many": [1]}, {"many": None},
    {"pairs": (("a", 1), ("b", True))}, {"pairs": (("a",),)}, {"rate": math.nan}, {"rate": True},
])  # fmt: skip
def test_only_the_declared_types_pass_directly(bad):
    """布尔冒充整数、字符串子类与混入的空值，不论单独出现还是在元组里都拒绝。"""
    Mixed(1, "a", (1, 2), (("a", 1),), 2)
    with pytest.raises(ValueError, match=next(iter(bad))):
        Mixed(**({"one": 1} | bad))
