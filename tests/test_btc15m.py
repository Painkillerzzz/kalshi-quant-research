"""KXBTC15M 概率模型：全部为合成路径，只验证数学、规则与防泄漏，不含任何收益结论。"""

import math
import random
import sys
from dataclasses import replace
from decimal import ROUND_DOWN, ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest

from kqr.models.btc15m.baselines import MarketMid, Quote, RandomWalk
from kqr.models.btc15m.inputs import IndexTick, Strike, Window15m
from kqr.models.btc15m.paths import PathSimulation, block_sums
from kqr.models.btc15m.settlement import CONVENTIONS, DEFAULT, Convention, OfficialUnavailable, foreign_sources, settle, threshold, window_seconds
from kqr.models.btc15m.strata import remaining_bucket, volatility_bucket

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

S = 10**9
OPEN = 1_800_000_000
CLOSE = OPEN + 900


def tick(second, value, delay_ns=200_000_000, **kw):
    return IndexTick(**{"index_id": "BRTI", "second": second, "value": Decimal(str(value)),
                        "available_at_ns": second * S + delay_ns, "evidence_id": f"t{second}", **kw})


def market(strike_e2=6_000_000, available_at_ns=OPEN * S + S):
    return Window15m("SYNBTC15M-1", OPEN * S, CLOSE * S, Strike(strike_e2, available_at_ns, "metadata", "k1"))


def walk(start, end, sigma=2e-5, seed=1, s0=60_000.0):
    rng, value, out = random.Random(seed), s0, []
    for second in range(start, end + 1):
        out.append(tick(second, f"{value:.2f}"))
        value *= 1 + rng.gauss(0, sigma)
    return out


def at(second):
    return second * S + 500_000_000


# —— 结算规则 ——

def test_window_endpoints_differ_by_one_second():
    inclusive = window_seconds(CLOSE, "close_inclusive")
    exclusive = window_seconds(CLOSE, "close_exclusive")
    assert (inclusive[0], inclusive[-1], len(inclusive)) == (CLOSE - 59, CLOSE, 60)
    assert (exclusive[0], exclusive[-1], len(exclusive)) == (CLOSE - 60, CLOSE - 1, 60)


def test_tie_settles_yes_and_one_cent_below_settles_no():
    flat = [tick(s, "60000.00") for s in range(CLOSE - 60, CLOSE + 1)]
    assert settle(flat, CLOSE, 6_000_000, DEFAULT).outcome == "yes"
    assert settle(flat, CLOSE, 6_000_001, DEFAULT).outcome == "no"


def test_half_cent_outcome_depends_on_unverified_rounding():
    values = ["60000.00"] * 30 + ["60000.01"] * 30
    ticks = [tick(CLOSE - 59 + i, v) for i, v in enumerate(values)]
    got = {r: settle(ticks, CLOSE, 6_000_001, Convention(r, "close_inclusive")).outcome for r in ("half_up", "half_even", "down")}
    assert got == {"half_up": "yes", "half_even": "no", "down": "no"}


@pytest.mark.parametrize("extra,drop,reason", [
    ([], CLOSE - 7, "local_incomplete"),
    ([tick(CLOSE - 7, "1.00", evidence_id="x")], None, "local_conflict"),
])
def test_local_gap_or_conflict_is_unresolved_not_no(extra, drop, reason):
    """G5-BTC-01：本地少一秒或同秒两个值，只说明我们算不出来；官方仍可能完整且判 YES。"""
    ticks = [tick(s, "70000") for s in range(CLOSE - 60, CLOSE + 1) if s != drop] + extra
    result = settle(ticks, CLOSE, 6_000_000, DEFAULT)
    assert (result.outcome, result.value_e2, result.reason, result.evidence_id) == (None, None, reason, None)


def official(**kw):
    return OfficialUnavailable(**{"ticker": "SYNBTC15M-1", "window_end_s": CLOSE, "source": "CF Benchmarks", "evidence_id": "notice-1", **kw})


def test_only_official_evidence_confirms_no_for_missing_data():
    """G5-BTC-01：有可追溯的官方证据才按条款判 NO，与本地样本是否齐全无关。"""
    full = [tick(s, "70000") for s in range(CLOSE - 60, CLOSE + 1)]
    for ticks in (full, full[:-5]):
        result = settle(ticks, CLOSE, 6_000_000, DEFAULT, ticker="SYNBTC15M-1", official=official())
        assert (result.outcome, result.value_e2, result.reason, result.evidence_id) == ("no", None, "official_data_unavailable", "notice-1")


@pytest.mark.parametrize("wrong", [{"ticker": "SYNBTC15M-2"}, {"window_end_s": OPEN}, {"window_end_s": CLOSE + 900}])
@pytest.mark.parametrize("complete", [True, False])
def test_official_evidence_for_another_market_or_window_cannot_settle(wrong, complete):
    """G5-BTC-03：错市场、错窗口的证据既不能判 NO，也不能被悄悄忽略。开盘窗口缺数影响的是目标价，不是本窗口。"""
    full = [tick(s, "70000") for s in range(CLOSE - 60, CLOSE + 1)]
    result = settle(full if complete else full[:-5], CLOSE, 6_000_000, DEFAULT, ticker="SYNBTC15M-1", official=official(**wrong))
    assert (result.outcome, result.value_e2, result.reason) == (None, None, "official_evidence_mismatch")


@pytest.mark.parametrize("bad", [{"source": "SOME_EXCHANGE"}, {"source": "local_recorder"}, {"evidence_id": " "}, {"ticker": ""}])
def test_official_evidence_must_name_an_official_source(bad):
    with pytest.raises(ValueError):
        official(**bad)


@pytest.mark.parametrize("rounding,mode", [("half_up", ROUND_HALF_UP), ("half_even", ROUND_HALF_EVEN), ("down", ROUND_DOWN)])
def test_threshold_matches_decimal_rounding(rounding, mode):
    for strike in (6_000_000, 6_000_001):
        limit, inclusive = threshold(strike, rounding)
        for offset in range(-12, 13):
            mean = Decimal(strike) / 100 + Decimal(offset) / 1000
            rounded_yes = mean.quantize(Decimal("0.01"), mode) * 100 >= strike
            m = Fraction(mean)
            assert (m > limit or (inclusive and m == limit)) == rounded_yes, (strike, offset)


# —— 滚动波动率随机游走 ——

def test_random_walk_variance_matches_hand_calculation():
    """波动为已知常数时，与逐对协方差求和的手算一致。"""
    up = 60_000.0
    ticks = [tick(OPEN + i, "60000.00" if i % 2 == 0 else "60001.20") for i in range(301)]
    now = OPEN + 300
    p = RandomWalk(vol_window_s=200).predict(market(6_000_500), ticks, at(now))
    r1, r2 = 1.2 / up, 1.2 / 60_001.2
    sigma2 = (r1 * r1 + r2 * r2) / 2
    ahead = [s - now for s in window_seconds(CLOSE, "close_inclusive")]
    var = up**2 * sigma2 * sum(min(a, b) for a in ahead for b in ahead) / 3600
    expected = 0.5 * math.erfc((60_005.00 - 0.005 - up) / math.sqrt(2 * var))
    assert p.probability == pytest.approx(expected, abs=1e-9)
    assert p.low < p.probability < p.high


def test_realised_samples_stay_fixed_in_final_minute():
    """最后 10 秒：前 50 个样本均值远高于目标，剩余样本不可能翻转，即使当前值已跌到目标之下。"""
    ticks = walk(CLOSE - 400, CLOSE - 60)
    ticks += [tick(s, "60100.00") for s in range(CLOSE - 59, CLOSE - 10)] + [tick(CLOSE - 10, "59990.00")]
    p = RandomWalk(vol_window_s=200).predict(market(), ticks, at(CLOSE - 10))
    assert p.probability > 0.99


def test_fully_observed_window_is_deterministic():
    config = RandomWalk(vol_window_s=200, convention=Convention("half_up", "close_exclusive"))
    ticks = walk(CLOSE - 400, CLOSE - 61) + [tick(s, "60000.00") for s in range(CLOSE - 60, CLOSE)]
    p = config.predict(market(), ticks, CLOSE * S - 1)
    assert p.probability == 1.0


@pytest.mark.parametrize("change,reason", [
    (lambda m, t: (m, t, at(OPEN - 5)), "not_open"),
    (lambda m, t: (m, t, CLOSE * S), "closed"),
    (lambda m, t: (replace(m, strike=None), t, at(OPEN + 600)), "strike_not_visible"),
    (lambda m, t: (m, t, OPEN * S + 600_000_000), "strike_not_visible"),
    (lambda m, t: (m, [], at(OPEN + 600)), "index_not_visible"),
    (lambda m, t: (m, t, at(OPEN + 620)), "index_stale"),
    (lambda m, t: (m, t[-50:], at(OPEN + 600)), "insufficient_history"),
    (lambda m, t: (m, [*t, tick(OPEN + 590, "1.00", evidence_id="x")], at(OPEN + 600)), "index_conflict"),
    (lambda m, t: (m, [replace(x, available_at_ns=None) for x in t], at(OPEN + 600)), "index_not_visible"),
    (lambda m, t: (m, [replace(x, value=Decimal(60000)) for x in t], at(OPEN + 600)), "zero_volatility"),
])
def test_missing_inputs_give_reason_instead_of_probability(change, reason):
    m, ticks, t = change(market(), walk(OPEN - 600, OPEN + 600))
    for model in (RandomWalk(vol_window_s=300), PathSimulation(vol_window_s=300, history_s=600, block_s=10, paths=50)):
        p = model.predict(m, ticks, t)
        assert (p.probability, p.low, p.high, p.reason) == (None, None, None, reason)


def test_gap_inside_averaging_window_blocks_prediction():
    ticks = [t for t in walk(CLOSE - 900, CLOSE - 20) if t.second != CLOSE - 30]
    assert RandomWalk(vol_window_s=300).predict(market(), ticks, at(CLOSE - 20)).reason == "index_gap_in_window"


def test_other_spot_source_cannot_stand_in_for_settlement_index():
    ticks = walk(OPEN - 600, OPEN + 600)
    ticks[5] = replace(ticks[5], index_id="SOME_EXCHANGE_SPOT")
    with pytest.raises(ValueError, match="BRTI"):
        RandomWalk(vol_window_s=300).predict(market(), ticks, at(OPEN + 600))


# —— 防泄漏 ——

@pytest.mark.parametrize("model", [RandomWalk(vol_window_s=300), PathSimulation(vol_window_s=300, history_s=600, block_s=10, paths=200)])
def test_future_ticks_do_not_change_past_predictions(model):
    """R1：改动决策后才可见的数据，过去的输出逐字段不变；包括事件时间更早、但迟到的数据。"""
    ticks = walk(OPEN - 600, CLOSE)
    t = at(OPEN + 700)
    before = model.predict(market(), ticks, t)
    disturbed = [replace(x, value=x.value * 2) if x.available_at_ns > t else x for x in ticks]
    late = tick(OPEN + 650, "1.00", available_at_ns=t + 1, evidence_id="late")
    assert before.probability is not None
    assert model.predict(market(), [*disturbed, late], t) == before
    assert model.predict(market(), [x for x in ticks if x.available_at_ns <= t], t) == before


@pytest.mark.parametrize("model", [RandomWalk(vol_window_s=300), PathSimulation(vol_window_s=300, history_s=600, block_s=10, paths=200)])
@pytest.mark.parametrize("available_at_ns", [None, at(OPEN + 700) + 1])
def test_invisible_foreign_source_does_not_change_past_predictions(model, available_at_ns):
    """G5-BTC-02：追加 V3 或未来才可见的异源记录，过去的预测与摘要逐字段不变。"""
    ticks, t = walk(OPEN - 600, OPEN + 700), at(OPEN + 700)
    before = model.predict(market(), ticks, t)
    foreign = tick(OPEN + 690, "1.00", index_id="SOME_EXCHANGE_SPOT", available_at_ns=available_at_ns)
    assert before.probability is not None and before.input_digest
    assert model.predict(market(), [*ticks, foreign], t) == before


def test_batch_audit_reports_foreign_sources_regardless_of_visibility():
    foreign = tick(OPEN, "1.00", index_id="SOME_EXCHANGE_SPOT", available_at_ns=None, evidence_id="bad")
    assert foreign_sources([*walk(OPEN, OPEN + 5), foreign]) == {"SOME_EXCHANGE_SPOT": ("bad",)}


def test_prediction_does_not_depend_on_input_order_and_records_inputs():
    ticks = walk(OPEN - 600, OPEN + 600)
    model = PathSimulation(vol_window_s=300, history_s=600, block_s=10, paths=200)
    a, b = model.predict(market(), ticks, at(OPEN + 600)), model.predict(market(), ticks[::-1], at(OPEN + 600))
    assert a == b
    assert a.evidence_ids == ("k1", f"t{OPEN + 600}")
    changed = [replace(ticks[-1], value=ticks[-1].value + 1) if x is ticks[-1] else x for x in ticks]
    assert model.predict(market(), changed, at(OPEN + 600)).input_digest != a.input_digest


# —— 剩余路径模拟 ——

def test_block_sums_match_exhaustive_enumeration():
    """两步路径、块长 1：四种等可能组合，频率与精确值一致。"""
    draws = block_sums([[1.0, -2.0]], weights=[2, 1], block=1, paths=20_000, rng=random.Random(3))
    exact = sorted(2 * a + b for a, b in product((1.0, -2.0), repeat=2))
    assert sorted(set(draws)) == exact
    for value in exact:
        assert draws.count(value) / len(draws) == pytest.approx(0.25, abs=0.015)


def test_block_sums_keep_order_inside_blocks_and_never_cross_gaps():
    got = set(block_sums([[1.0, 10.0], [100.0, 1000.0]], weights=[3, 1], block=2, paths=200, rng=random.Random(1)))
    assert got == {3 * 1 + 10, 3 * 100 + 1000}


def test_block_sums_constant_stretch_equals_step_by_step():
    """权重恒定段走前缀和，结果须与逐步相加一致。"""
    history = [random.Random(9).gauss(0, 1) for _ in range(50)]
    fast = block_sums([history], weights=[3] * 25 + [2, 1], block=7, paths=30, rng=random.Random(4))
    rng, slow = random.Random(4), []
    for _ in range(30):
        path = []
        while len(path) < 27:
            start = rng.randrange(44)
            path += history[start:start + 7]
        slow.append(sum(w * z for w, z in zip([3] * 25 + [2, 1], path)))
    assert fast == pytest.approx(slow)


def test_path_simulation_agrees_with_closed_form_on_gaussian_paths():
    ticks = walk(OPEN - 3600, OPEN + 870)
    for now in (OPEN + 300, OPEN + 800, OPEN + 870):
        value = next(t.value for t in ticks if t.second == now)
        m = market(int(value * 100) + 500)
        exact = RandomWalk(vol_window_s=600).predict(m, ticks, at(now))
        simulated = PathSimulation(vol_window_s=600, history_s=3600, block_s=10, paths=4000).predict(m, ticks, at(now))
        assert simulated.probability == pytest.approx(exact.probability, abs=0.04), now


def test_simulated_probability_is_never_zero_or_one_while_samples_remain():
    ticks = walk(OPEN - 600, OPEN + 890)
    model = PathSimulation(vol_window_s=300, history_s=600, block_s=10, paths=100)
    assert model.predict(market(1), ticks, at(OPEN + 890)).probability == pytest.approx(101 / 102)


# —— 市场中价 ——

def test_market_mid_uses_visible_two_sided_quote():
    p = MarketMid(max_age_ns=5 * S).predict(market(), Quote(5400, 5600, True, at(OPEN + 9), "q"), at(OPEN + 10))
    assert (p.probability, p.low, p.high) == (0.55, 0.54, 0.56)


@pytest.mark.parametrize("quote,reason", [
    (None, "quote_not_visible"),
    (Quote(5400, 5600, True, at(OPEN + 11), "q"), "quote_not_visible"),
    (Quote(5400, 5600, True, at(OPEN + 1), "q"), "quote_stale"),
    (Quote(5400, 5600, False, at(OPEN + 9), "q"), "invalid_book"),
    (Quote(None, 5600, True, at(OPEN + 9), "q"), "one_sided_book"),
    (Quote(5600, 5600, True, at(OPEN + 9), "q"), "crossed_book"),
])
def test_market_mid_missing_reasons(quote, reason):
    p = MarketMid(max_age_ns=5 * S).predict(market(), quote, at(OPEN + 10))
    assert (p.probability, p.reason) == (None, reason)


# —— 分层与版本 ——

def test_strata_edges():
    assert [remaining_bucket(s) for s in (900, 601, 600, 301, 300, 61, 60, 1)] == [
        "10-15m", "10-15m", "5-10m", "5-10m", "1-5m", "1-5m", "final-60s", "final-60s"]
    assert [volatility_bucket(v, (1.0, 2.0)) for v in (0.5, 1.0, 1.9, 2.0)] == ["v0", "v1", "v1", "v2"]


def test_model_version_changes_with_any_parameter():
    versions = {RandomWalk(vol_window_s=300).version, RandomWalk(vol_window_s=600).version,
                RandomWalk(vol_window_s=300, vol_step_s=5).version,
                *(RandomWalk(vol_window_s=300, convention=c).version for c in CONVENTIONS)}
    assert len(versions) == 3 + len(CONVENTIONS) - 1


@pytest.mark.parametrize("kwargs", [{"vol_window_s": 0}, {"vol_window_s": 100, "vol_step_s": 7}])
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        RandomWalk(**kwargs)


# —— 已知答案的校准 ——

def test_calibrated_on_synthetic_truth_and_point_model_is_not():
    """真值为随机游走时均值模型校准；把终值当成单点的错误模型在最后一分钟明显更差。"""
    from validate_btc15m import run
    rows = {r["remaining_s"]: r for r in run(contracts=200, seed=7)}
    for r in rows.values():
        assert abs(r["z"]) < 3.5, r
    assert rows[30]["log_loss"] < rows[30]["point_log_loss"] - 0.02
