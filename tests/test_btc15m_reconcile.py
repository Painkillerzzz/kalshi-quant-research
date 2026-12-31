"""用合成指数与合成结算值核对“逐份复算、找出唯一口径”的流程。"""

import random
from dataclasses import replace
from fractions import Fraction

import pytest

from kqr.models.btc15m.reconcile import CANDIDATES, Candidate, Settled, reconcile, sample
from kqr.models.btc15m.settlement import mean_of, round_e2

T0 = 1_800_000_000


def feed(contracts, seed=1, step_ms=200, fine=False):
    """每秒 5 点的合成指数，只含各整刻钟前后。"""
    rng, value, out = random.Random(seed), 6_000_000, []
    for k in range(contracts + 1):
        end = (T0 + 900 * k) * 1000
        for ms in range(end - 62_000, end + 2_000, step_ms):
            value += rng.randint(-40, 40)
            out.append((ms, f"{value / 100:.2f}"))
    return out


def settled(points, contracts, truth):
    table = {ms: text for ms, text in points}
    values = []
    for k in range(contracts + 1):
        chosen = sample(table, T0 + 900 * k, truth.sampling, truth.endpoint)
        values.append(round_e2(mean_of(chosen), truth.rounding))
    out = []
    for k in range(contracts):
        a, b = values[k], values[k + 1]
        out.append(Settled(f"SYN-{k}", T0 + 900 * k, T0 + 900 * (k + 1), f"{a / 100:.2f}", f"{b / 100:.2f}", "yes" if b >= a else "no"))
    return out


@pytest.mark.parametrize("truth", [
    Candidate("on_second", "close_inclusive", "half_up"),
    Candidate("last_in_second", "close_exclusive", "half_even"),
    Candidate("all_points", "close_inclusive", "down"),
])
def test_true_convention_is_the_only_one_without_mismatch(truth):
    points = feed(400)
    report = reconcile(points, settled(points, 400, truth))
    assert report.consistent == (truth,)
    assert report.rows[truth].matched == 400


def test_indistinguishable_conventions_are_all_reported():
    """指数不变时各口径同值，不能据此选出一种。"""
    points = [(ms, "60000.00") for ms, _ in feed(3)]
    truth = Candidate("on_second", "close_inclusive", "half_up")
    assert set(reconcile(points, settled(points, 3, truth)).consistent) == set(CANDIDATES)


def test_missing_and_conflicting_points_are_counted_not_guessed():
    truth = Candidate("on_second", "close_inclusive", "half_up")
    points = feed(3)
    contracts = settled(points, 3, truth)
    end = (T0 + 1800) * 1000
    gap = [p for p in points if p[0] != end - 7000]
    clash = [*points, (end - 7000, "1.00")]
    for data, reason in ((gap, "local_incomplete"), (clash, "local_conflict")):
        row = reconcile(data, contracts).rows[truth]
        assert (row.matched, row.mismatched, dict(row.unresolved)) == (2, 0, {reason: 1})


def test_no_convention_is_consistent_when_one_contract_disagrees():
    truth = Candidate("on_second", "close_inclusive", "half_up")
    points = feed(50)
    contracts = settled(points, 50, truth)
    contracts[7] = replace(contracts[7], expiration_value_raw="1.00")
    report = reconcile(points, contracts)
    assert report.consistent == ()
    assert (report.rows[truth].matched, report.rows[truth].mismatched) == (49, 1)


def test_nothing_resolved_is_not_consistency():
    truth = Candidate("on_second", "close_inclusive", "half_up")
    points = feed(2)
    assert reconcile([], settled(points, 2, truth)).consistent == ()


def test_result_and_target_are_checked_separately_from_the_value():
    """公布值对得上，但目标价不等于开盘窗口均值，或结果与比较符不符，都要单独计数。"""
    truth = Candidate("on_second", "close_inclusive", "half_up")
    points = feed(5)
    contracts = settled(points, 5, truth)
    flipped = {"yes": "no", "no": "yes"}[contracts[0].result]
    contracts[0] = replace(contracts[0], result=flipped)
    contracts[1] = replace(contracts[1], floor_strike_raw="1.00", result="yes")
    row = reconcile(points, contracts).rows[truth]
    assert (row.matched, row.mismatched, row.target_mismatched) == (5, 0, 1)
    assert reconcile(points, contracts).result_mismatched == 1


def test_unusual_settlement_is_excluded_from_matching_but_counted():
    truth = Candidate("on_second", "close_inclusive", "half_up")
    points = feed(2)
    contracts = settled(points, 2, truth)
    contracts[0] = replace(contracts[0], expiration_value_raw="", result="no")
    contracts[1] = replace(contracts[1], expiration_value_raw="60000.123")
    report = reconcile(points, contracts)
    assert (report.contracts, dict(report.unusable)) == (2, {"no_published_value": 1, "unexpected_precision": 1})


def test_sampling_rules_pick_the_documented_points():
    table = {ms: str(ms) for ms in range((T0 - 61) * 1000, (T0 + 2) * 1000, 200)}
    ends = {name: sample(table, T0, name, "close_inclusive") for name in ("on_second", "last_in_second", "all_points")}
    assert (int(ends["on_second"][0]), int(ends["on_second"][-1])) == ((T0 - 59) * 1000, T0 * 1000)
    assert (int(ends["last_in_second"][0]), int(ends["last_in_second"][-1])) == ((T0 - 59) * 1000 + 800, T0 * 1000 + 800)
    assert (int(ends["all_points"][0]), int(ends["all_points"][-1]), len(ends["all_points"])) == ((T0 - 60) * 1000 + 200, T0 * 1000, 300)
    assert mean_of(ends["on_second"]) == Fraction((2 * T0 - 59) * 1000, 2)
