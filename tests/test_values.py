"""数值预测评分：手算误差、pinball、区间覆盖、缺真值与放弃的分母、同样本比较。全部为合成数据。"""

import json

import pytest

from kqr.research.experiment import Resampling
from kqr.research.values import Estimate, Truth, score_values

D = 86_400 * 10**9
RS = Resampling(0, 1, 1000, 7)


def truths(*values, **kw):
    return [Truth(f"s{i}", f"g{i}", i * D, v, None if v is not None else "no_station_value", **kw) for i, v in enumerate(values)]


def score(rows, **answers):
    return score_values(rows, {n: {f"s{i}": x for i, x in enumerate(a)} for n, a in answers.items()}, RS, alpha=0.05)


def test_hand_computed_errors():
    r = score(truths("70.0", "75.5", "80"), model=[Estimate("71"), Estimate("75"), Estimate("77")], naive=[Estimate("70")] * 3)
    m = r["models"]["model"]
    assert m["absolute_error"]["mean"] == pytest.approx((1 + 0.5 + 3) / 3) and m["bias"]["mean"] == pytest.approx((1 - 0.5 - 3) / 3)
    assert r["differences"]["model_minus_naive"]["absolute_error"]["mean"] == pytest.approx((4.5 - 15.5) / 3)


def test_hand_computed_pinball_and_interval_coverage():
    q = Estimate(None, {"0.9": "80", "0.1": "70", "0.5": "74"})
    r = score(truths("76", "82"), model=[q, q])["models"]["model"]
    first = (0.1 * 6 + 0.5 * 2 + 0.1 * 4) / 3
    second = (0.1 * 12 + 0.5 * 8 + 0.9 * 2) / 3
    assert r["pinball"]["mean"] == pytest.approx((first + second) / 2)
    assert r["intervals"] == [{"nominal": "0.8", "observed": 0.5, "mean_width": 10.0}]
    assert "absolute_error" not in r


def test_missing_truth_and_abstention_stay_in_the_denominator():
    e = Estimate("70")
    r = score(truths("70", None, "72", "74"), model=[e, e, "stale_forecast", e], other=[e] * 4)
    assert (r["samples"], r["common_scored"], r["common_coverage"]) == (4, 2, 0.5)
    assert r["without_truth"] == {"no_station_value": 1} and r["models"]["model"]["abstained"] == {"stale_forecast": 1}
    assert r["models"]["other"]["absolute_error"]["mean"] == 2.0  # 与 model 同样只算第 0、3 项


def test_repeated_decisions_of_one_group_count_as_one_day():
    rows = [Truth(f"s{i}", "g", i * D, "70") for i in range(5)]
    r = score(rows, model=[Estimate("71")] * 5)
    assert (r["days"], r["groups"]) == (1, 1) and "insufficient" in r["models"]["model"]["absolute_error"]
    assert json.loads(json.dumps(r, allow_nan=False)) == r


def test_strata_and_different_quantile_levels():
    a, b = Estimate("70", {"0.1": "60", "0.9": "80"}), Estimate("70", {"0.25": "60"})
    r = score(truths("70", "72", strata=("station:SYN",)), model=[a, a], other=[b, b])
    assert r["models"]["model"]["strata"]["station:SYN"]["n"] == 2 and r["models"]["model"]["strata"]["station:SYN"]["absolute_error"] == 1.0
    assert set(r["differences"]["model_minus_other"]) == {"absolute_error"}  # 水平不同，pinball 不可比


def test_no_common_truth_is_insufficient_not_zero():
    r = score(truths(None, None), model=[Estimate("70")] * 2)
    assert r["common_scored"] == 0 and "insufficient" in r["models"]["model"]["absolute_error"]


@pytest.mark.parametrize("make", [
    lambda: Estimate(), lambda: Estimate("nan"), lambda: Estimate("1e3"), lambda: Estimate(None, {"1": "70"}), lambda: Estimate(None, {"0.5": "1", "0.50": "1"}),
    lambda: Estimate(None, {"0.1": "80", "0.9": "70"}), lambda: Truth("s", "g", 0, None), lambda: Truth("s", "g", 0, "70", "why"), lambda: Estimate(70.0),
])  # fmt: skip
def test_malformed_values_are_refused(make):
    with pytest.raises((ValueError, TypeError)):
        make()


@pytest.mark.parametrize("answers, match", [
    ([Estimate("70")], "漏答"), ([Estimate("70")] * 3, "多答"), ([Estimate("70"), Estimate(None, {"0.5": "70"})], "项目不同"), ([Estimate("70"), ""], "原因"),
])  # fmt: skip
def test_incomplete_answers_are_refused(answers, match):
    with pytest.raises(ValueError, match=match):
        score(truths("70", "71"), model=answers)


def test_a_named_day_is_used_for_resampling():
    rows = [Truth(f"s{i}", f"g{i}", i * D, "70", resample_day=f"2030-01-0{i // 2 + 1}") for i in range(6)]
    assert score(rows, model=[Estimate("71")] * 6)["days"] == 3
    with pytest.raises(ValueError, match="全部"):
        score([*rows[:5], Truth("s5", "g5", 5 * D, "70")], model=[Estimate("71")] * 6)
