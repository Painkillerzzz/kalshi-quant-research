"""成本压力：名称唯一确定含义，只能更差，费率放大后按手算收费。"""

from decimal import Decimal

import pytest

from kqr.catalog.types import FeeVersion
from kqr.core.visibility import Answer
from kqr.ledger.fees import ROUNDING_RULE, terms_as_of
from kqr.replay.api import LatencyModel
from kqr.research.experiment import BASE, JOINT_STRESS, SINGLE_STRESS, Costs
from kqr.research.stress import STANDARD, Stress, grid
from kqr.sim.taker import FillModel, standard_scenarios

COSTS = Costs(("F",), 10, 20, 30, "0.5", "0.1", 0)
VERSION = FeeVersion("F", "series", "SYN", "quadratic", "1", "0.07", "0.0175", "1", 0, None, ROUNDING_RULE, None, "https://example.invalid", "verified", None)


class Fees:
    def __init__(self, answer=Answer(VERSION, None, "ev", 0, "V1")):
        self.answer = answer

    def fee_as_of(self, *_):
        return self.answer


def test_registered_scenarios_match_the_matching_engine():
    assert tuple(STANDARD) == (BASE, *SINGLE_STRESS, JOINT_STRESS)
    base = STANDARD[BASE].fill_model(COSTS)
    assert base == FillModel(500_000, 100_000)
    assert {k: v.fill_model(COSTS) for k, v in STANDARD.items()} == standard_scenarios(base)
    assert STANDARD["joint"].latency_model(COSTS) == LatencyModel(20, 40, 60)


def test_every_name_has_one_meaning_and_every_meaning_one_name():
    names = grid(fee=("1", "1.50", "2"), latency=(1, 2), depth=("1", "0.5"), ticks=(0, 1))
    assert len(names) == 24 and set(STANDARD) < set(names) and "fee=1.5,latency=2,depth=0.5,ticks=1" in names
    assert all(Stress.parse(n).name == n for n in names)
    assert grid(fee=("2", "2.0")) == ("fee=2",)


@pytest.mark.parametrize("name", [
    "fee=1.50", "latency=2", "ticks=1,fee=2", "fee=1", "speed=2", "fee", "", "fee=2,fee=2", "latency=+3",  # 不是唯一写法或不认识
    "fee=0.9", "latency=0", "depth=1.5", "depth=0", "ticks=-1", "fee=nan", "latency=1.5",  # 比基准更轻或不合法
])  # fmt: skip
def test_other_names_are_refused(name):
    with pytest.raises(ValueError):
        Stress.parse(name)


def test_scaled_fees_are_exact_and_cannot_pass_as_announced():
    fees = Stress(fee="1.5").fees(Fees())
    (t,) = terms_as_of(fees, "synthetic", "SYN", "E", 5, 6, 5, 100)
    assert (Decimal(t.taker_rate), Decimal(t.maker_rate), t.status, t.fee_version_id) == (Decimal("0.105"), Decimal("0.02625"), "scenario", "F×1.5")
    assert Stress(fee="1.5").fee_version("F") == t.fee_version_id


def test_unknown_fees_stay_unknown_and_the_base_query_is_untouched():
    query = Fees(Answer(reason="not_yet_available"))
    assert Stress(fee="2").fees(query).fee_as_of(*"abcde") is query.answer
    assert Stress(latency=2).fees(query) is query
