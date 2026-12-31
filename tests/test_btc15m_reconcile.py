"""用合成指数与合成结算值核对“逐份复算、找出唯一口径”的流程。

真值由本文件按毫秒写出的取点表算出，不调用被测的取样函数，否则两边会犯同一个错。
"""

import random
from dataclasses import replace
from decimal import ROUND_DOWN, ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal

import pytest

from kqr.models.btc15m.reconcile import CANDIDATES, Candidate, Settled, index, reconcile, sample

T0 = 1_800_000_000
END = T0 * 1000
MODES = {"half_up": ROUND_HALF_UP, "half_even": ROUND_HALF_EVEN, "down": ROUND_DOWN}
# 相对窗口终点的毫秒偏移，手写边界：左开右闭为 (−60000, 0]，左闭右开为 [−60000, 0)
OFFSETS = {
    ("first", "close_inclusive"): [-59_800 + 1000 * i for i in range(60)],
    ("last", "close_inclusive"): [-59_000 + 1000 * i for i in range(60)],
    ("all", "close_inclusive"): list(range(-59_800, 1, 200)),
    ("first", "close_exclusive"): [-60_000 + 1000 * i for i in range(60)],
    ("last", "close_exclusive"): [-59_200 + 1000 * i for i in range(60)],
    ("all", "close_exclusive"): list(range(-60_000, 0, 200)),
}
TRUTH = Candidate("last", "close_inclusive", "half_up")


def feed(contracts, seed=1):
    """每秒 5 点的合成指数，只含各整刻钟前后，窗口两侧都有多余的点。"""
    rng, value, out = random.Random(seed), 6_000_000, []
    for k in range(contracts + 1):
        end = END + 900_000 * k
        for ms in range(end - 62_000, end + 2_000, 200):
            value += rng.randint(-40, 40)
            out.append((ms, f"{value / 100:.2f}"))
    return out


def settled(points, contracts, truth=TRUTH):
    table, offsets = dict(points), OFFSETS[truth.sampling, truth.endpoint]
    values = []
    for k in range(contracts + 1):
        mean = sum(Decimal(table[END + 900_000 * k + d]) for d in offsets) / len(offsets)
        values.append(mean.quantize(Decimal("0.01"), MODES[truth.rounding]))
    return [Settled(f"SYN-{k}", T0 + 900 * k, T0 + 900 * (k + 1), str(a), str(b), "yes" if b >= a else "no")
            for k, (a, b) in enumerate(zip(values, values[1:]))]


@pytest.mark.parametrize("sampling,endpoint", OFFSETS)
def test_sampling_matches_hand_written_offsets_and_stays_inside_the_window(sampling, endpoint):
    """G5-BTC-05：取到的点与手写边界一致，没有一点晚于窗口终点。"""
    points = index((ms, str(ms)) for ms in range(END - 62_000, END + 2_000, 200))
    got = [int(v) - END for v in sample(points, T0, sampling, endpoint)]
    assert got == OFFSETS[sampling, endpoint]
    assert max(got) <= 0 if endpoint == "close_inclusive" else max(got) < 0


@pytest.mark.parametrize("change", [
    lambda ms, v: [(ms, "1.00")],
    lambda ms, v: [],
    lambda ms, v: [(ms, v), (ms, "1.00")],
])
def test_points_after_the_window_never_change_the_result(change):
    """G5-BTC-05：修改、删除或冲突化每个窗口终点之后的点，整份报告不变，开盘目标的复算也不变。"""
    points = feed(30)
    contracts = settled(points, 30)
    altered = [p for ms, v in points for p in (change(ms, v) if 0 < (ms - END) % 900_000 <= 2_000 else [(ms, v)])]
    assert altered != points
    assert reconcile(altered, contracts) == reconcile(points, contracts)


@pytest.mark.parametrize("truth", [TRUTH, Candidate("last", "close_exclusive", "half_even"), Candidate("all", "close_inclusive", "down"),
                                   Candidate("first", "close_inclusive", "half_up")])
def test_true_convention_is_determined(truth):
    points = feed(200)
    report = reconcile(points, settled(points, 200, truth))
    assert (report.consistent, report.determined) == ((truth,), truth)
    assert report.rows[truth].matched == 200
    assert (report.anomaly_items, report.anomalous_contracts) == (0, 0)


def test_candidates_select_distinct_points():
    """各候选取的点互不相同，没有同一口径的两个名字。整秒取点即左开右闭的 last 与左闭右开的 first。"""
    assert len({tuple(v) for v in OFFSETS.values()}) == len(OFFSETS)
    assert {(c.sampling, c.endpoint) for c in CANDIDATES} == set(OFFSETS)


def test_indistinguishable_conventions_are_all_reported_and_none_is_determined():
    points = [(ms, "60000.00") for ms, _ in feed(3)]
    report = reconcile(points, settled(points, 3))
    assert (set(report.consistent), report.determined) == (set(CANDIDATES), None)


def test_sole_survivor_with_partial_coverage_is_not_determined():
    """G5-BTC-07：唯一没有反例的候选，只要还有合约没能比较，就不算确定。"""
    points = feed(200)
    contracts = settled(points, 200)
    gap = END + 900_000 * 200 - 7_000
    report = reconcile([p for p in points if p[0] != gap], contracts)
    assert (report.consistent, report.determined) == ((TRUTH,), None)
    unusable = [*contracts[:-1], replace(contracts[-1], expiration_value_raw="")]
    report = reconcile(points, unusable)
    assert (report.consistent, report.determined) == ((TRUTH,), None)


@pytest.mark.parametrize("contracts", [0, 2])
def test_nothing_compared_is_neither_consistent_nor_determined(contracts):
    points = feed(2)
    report = reconcile([], settled(points, 2)[:contracts])
    assert (report.consistent, report.determined) == ((), None)


def test_missing_and_conflicting_points_are_counted_not_guessed():
    points = feed(3)
    contracts = settled(points, 3)
    end = END + 1_800_000
    gap = [p for p in points if p[0] != end - 7_000]
    clash = [*points, (end - 7_000, "1.00")]
    extra = [*points, (end - 7_100, "60000.00")]
    for data, reason in ((gap, "local_incomplete"), (clash, "local_conflict"), (extra, "unexpected_frequency")):
        row = reconcile(data, contracts).rows[TRUTH]
        assert (row.matched, row.mismatched, dict(row.unresolved), row.target_unresolved) == (2, 0, {reason: 1}, 1)


def test_no_convention_is_consistent_when_one_contract_disagrees():
    points = feed(50)
    contracts = settled(points, 50)
    contracts[7] = replace(contracts[7], expiration_value_raw="1.00")
    report = reconcile(points, contracts)
    assert (report.consistent, report.determined) == ((), None)
    assert (report.rows[TRUTH].matched, report.rows[TRUTH].mismatched) == (49, 1)


def test_result_and_target_anomalies_are_reported_separately():
    points = feed(5)
    contracts = settled(points, 5)
    contracts[0] = replace(contracts[0], result={"yes": "no", "no": "yes"}[contracts[0].result])
    contracts[1] = replace(contracts[1], floor_strike_raw="1.00", result="yes")
    report = reconcile(points, contracts)
    row = report.rows[TRUTH]
    assert (row.matched, row.mismatched, row.target_mismatched, report.result_mismatched) == (5, 0, 1, 1)


@pytest.mark.parametrize("target_at,distinct", [(1, 1), (2, 2)])
def test_anomaly_items_and_affected_contracts_are_counted_separately(target_at, distinct):
    """G5-BTC-08：同一份两处异常与两份各一处，项数都是 2，份数分别为 1 和 2。"""
    points = feed(200)
    contracts = settled(points, 200)
    contracts[target_at] = replace(contracts[target_at], floor_strike_raw="1.00", result="yes")
    contracts[1] = replace(contracts[1], result={"yes": "no", "no": "yes"}[contracts[1].result])
    report = reconcile(points, contracts)
    assert (report.determined, report.anomaly_items, report.anomalous_contracts) == (TRUTH, 2, distinct)


def test_anomaly_counts_are_empty_until_a_convention_is_determined():
    points = feed(3)
    report = reconcile([], settled(points, 3))
    assert (report.anomaly_items, report.anomalous_contracts) == (None, None)


def test_unusual_settlement_is_excluded_from_matching_but_counted():
    points = feed(2)
    contracts = settled(points, 2)
    contracts[0] = replace(contracts[0], expiration_value_raw="", result="no")
    contracts[1] = replace(contracts[1], expiration_value_raw="60000.123")
    report = reconcile(points, contracts)
    assert (report.contracts, dict(report.unusable)) == (2, {"no_published_value": 1, "unexpected_precision": 1})
