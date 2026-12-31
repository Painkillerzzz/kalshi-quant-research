"""统计方法用已知答案核对：查表值、理论值，以及在零假设下重复抽样的误判率。"""

import random

import pytest

from kqr.research.stats import holm, mean_interval, required_blocks, t_quantile

FAST = {"resamples": 1000, "alpha": 0.05}


def ar1(rng, n, phi):
    x, out = rng.gauss(0, 1), []
    for _ in range(n):
        x = phi * x + rng.gauss(0, (1 - phi * phi) ** 0.5)
        out.append(x)
    return out


@pytest.mark.parametrize("p, df, want", [(0.975, 10, 2.228139), (0.95, 1, 6.313752), (0.99, 30, 2.457262), (0.9995, 5, 6.868827), (0.05, 10, -1.812461), (0.95, 100_000, 1.644869)])
def test_t_quantile_matches_published_tables(p, df, want):
    assert t_quantile(p, df) == pytest.approx(want, abs=2e-5)


def test_holm_matches_the_worked_example():
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_interval_is_reproducible_and_brackets_the_mean():
    rng = random.Random(1)
    x = [rng.gauss(1, 2) for _ in range(60)]
    a, b = (mean_interval(x, block=1, seed=5, **FAST) for _ in range(2))
    assert a == b and a.lower < a.mean < a.upper
    assert a.mean == pytest.approx(sum(x) / 60)


def test_ratio_of_sums_weights_days_by_their_rows():
    got = mean_interval([10.0, 0.0, 0.0], [10, 1, 1], block=1, seed=1, **FAST)
    assert got.mean == pytest.approx(10 / 12)


def test_false_promotion_rate_is_near_nominal_without_any_edge():
    rng = random.Random(11)
    hits = sum(mean_interval([rng.gauss(0, 1) for _ in range(40)], block=1, seed=i, **FAST).lower > 0 for i in range(500))
    assert 0.02 <= hits / 500 <= 0.07


def test_blocks_are_needed_when_days_are_correlated():
    """相邻日相关 0.6 时，逐日重采样误判率远超名义值；足够长的块把它压回来。"""
    rng = random.Random(12)
    series = [ar1(rng, 160, 0.6) for _ in range(250)]
    rate = {b: sum(mean_interval(s, block=b, seed=i, **FAST).lower > 0 for i, s in enumerate(series)) / 250 for b in (1, 10)}
    assert rate[1] > 0.13
    assert rate[10] < 0.10


def test_effective_sample_size_approaches_the_theoretical_value():
    """AR(1) 的理论值为 n(1−φ)/(1+φ)。"""
    rng = random.Random(13)
    got = [mean_interval(ar1(rng, 1200, 0.5), block=30, seed=i, **FAST).effective for i in range(20)]
    assert sum(got) / 20 == pytest.approx(400, rel=0.2)
    white = mean_interval([rng.gauss(0, 1) for _ in range(500)], block=1, seed=1, **FAST)
    assert 400 < white.effective <= 500


def test_picking_the_best_of_many_null_strategies_needs_the_correction():
    rng = random.Random(14)
    plain = corrected = 0
    for i in range(60):
        best = max(([rng.gauss(0, 1) for _ in range(60)] for _ in range(20)), key=sum)
        plain += mean_interval(best, block=1, seed=i, **FAST).lower > 0
        corrected += mean_interval(best, block=1, seed=i, attempts=20, **FAST).lower > 0
    assert plain / 60 > 0.4
    assert corrected / 60 <= 0.12


def test_required_blocks_delivers_the_planned_power():
    n = required_blocks(1, 4, alpha=0.05, power=0.8)
    assert n == 99
    rng = random.Random(15)
    hits = sum(mean_interval([rng.gauss(1, 4) for _ in range(n)], block=1, seed=i, **FAST).lower > 0 for i in range(250))
    assert 0.71 <= hits / 250 <= 0.88
    assert required_blocks(1, 4, alpha=0.05, power=0.8, attempts=6) == 168


def test_extreme_correction_relies_on_the_t_bound_and_says_so():
    rng = random.Random(16)
    x = [rng.gauss(1, 1) for _ in range(30)]
    got = mean_interval(x, block=1, seed=1, attempts=1_000_000, **FAST)
    assert not got.percentile_resolved and got.lower < mean_interval(x, block=1, seed=1, **FAST).lower


def test_too_few_blocks_are_refused():
    with pytest.raises(ValueError, match="块"):
        mean_interval([1.0] * 5, block=5, seed=1, **FAST)


def test_constant_series_claims_no_effective_sample():
    got = mean_interval([1.0] * 30, block=1, seed=1, **FAST)
    assert got.effective == 0 and got.lower == 1.0
