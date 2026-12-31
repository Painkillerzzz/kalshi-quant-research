import pytest

from kqr.sim.evidence import SCENARIOS, Claim, ClaimRefused, Grade, Interval, by_grade, require, scenario_band
from kqr.sim.taker import FillModel, standard_scenarios

BASE = dict(market="SYN-A", start_ns=0, end_ns=10, book="continuous", trades=True, receive_times=True, rules_known=True,
            fee_status="verified", bars_and_labels=True, visibility="V1", book_valid=True)


def grade(**kw):
    return Interval(**(BASE | kw)).grade


@pytest.mark.parametrize("kw,expected", [
    ({}, Grade.C),
    ({"visibility": "V2"}, Grade.C),
    ({"receive_times": False}, Grade.B),
    ({"rules_known": False}, Grade.B),
    ({"fee_status": "scenario"}, Grade.B),
    ({"fee_status": "unknown"}, Grade.B),
    ({"book": "snapshot"}, Grade.B),
    ({"trades": False}, Grade.A),
    ({"book": "none"}, Grade.A),
    ({"book": "none", "bars_and_labels": False}, Grade.UNUSABLE),
    ({"book_valid": False}, Grade.A),
    ({"book_valid": False, "bars_and_labels": False}, Grade.UNUSABLE),
    ({"visibility": "V3"}, Grade.UNUSABLE),
])
def test_等级取全部输入的最低档(kw, expected):
    assert grade(**kw) is expected


def test_降级原因逐项列出():
    assert Interval(**(BASE | {"receive_times": False, "fee_status": "scenario"})).reasons == ("no_receive_times", "fee_scenario")


@pytest.mark.parametrize("kw", [{"end_ns": 0}, {"book": "poll"}, {"fee_status": ""}, {"visibility": "V4"}])
def test_畸形区间被拒(kw):
    with pytest.raises(ValueError):
        grade(**kw)


@pytest.mark.parametrize("claim,lowest", [
    (Claim.PROBABILITY, Grade.A), (Claim.NEXT_QUOTE_SCENARIO, Grade.A), (Claim.FILL_SCENARIO_BAND, Grade.B),
    (Claim.FILL_ESTIMATE, Grade.C), (Claim.CAPACITY, Grade.C)])
def test_结论须有对应等级(claim, lowest):
    for g in Grade:
        if g >= lowest:
            require(claim, g)
        else:
            with pytest.raises(ClaimRefused):
                require(claim, g)


@pytest.mark.parametrize("claim", [Claim.REAL_PRIORITY, Claim.NO_IMPACT_FILL])
def test_任何等级都不能声称真实优先级或无冲击成交(claim):
    with pytest.raises(ClaimRefused):
        require(claim, Grade.C)


def test_混合样本分列且坏区间留在分母():
    rows = [Interval(**BASE), Interval(**(BASE | {"start_ns": 10, "end_ns": 40, "book": "snapshot"})),
            Interval(**(BASE | {"start_ns": 40, "end_ns": 100, "visibility": "V3"}))]
    table = by_grade(rows)
    assert {g: r.duration_ns for g, r in table.items()} == {Grade.C: 10, Grade.B: 30, Grade.A: 0, Grade.UNUSABLE: 60}
    assert [r.share_ppm for r in table.values()] == [100_000, 300_000, 0, 600_000]


def test_同一市场的区间重叠时拒绝汇总():
    with pytest.raises(ValueError):
        by_grade([Interval(**BASE), Interval(**(BASE | {"start_ns": 5, "end_ns": 20}))])


def test_情景区间须齐全():
    full = {"base": 10, "latency_x2": 7, "visible_size_half": 6, "worse_one_tick": 8, "joint": -3}
    assert scenario_band(full) == (-3, 10)
    for name in full:
        with pytest.raises(ClaimRefused):
            scenario_band({k: v for k, v in full.items() if k != name})


def test_成交假设的情景与报告要求的情景同名():
    assert tuple(standard_scenarios(FillModel())) == SCENARIOS
