"""KXBTC15M 模型接入统一接口。全部为合成数据。"""

import random
from dataclasses import replace
from decimal import Decimal

import pytest

from kqr.models.btc15m.adapter import FEATURE_VERSION, IndexProbability, MidProbability, index_features, quote_features
from kqr.models.btc15m.baselines import MarketMid, Quote, RandomWalk
from kqr.models.btc15m.inputs import IndexTick, Strike, Window15m
from kqr.models.btc15m.paths import PathSimulation
from kqr.models.btc15m.settlement import Convention
from kqr.models.interface import Abstention, Feature, MarketTerms, PredictionRequest

S = 10**9
OPEN, CLOSE = 1_800_000_000, 1_800_000_900
WALK = RandomWalk(vol_window_s=300)


def ticks(end, start=OPEN - 700):
    rng, value, out = random.Random(2), 60_000.0, []
    for s in range(start, end + 1):
        out.append(IndexTick("BRTI", s, Decimal(f"{value:.2f}"), s * S + S // 5, f"t{s}"))
        value *= 1 + rng.gauss(0, 2e-5)
    return out


def terms(**kw):
    return MarketTerms(**{"ticker": "SYN-1", "definition_sha256": "d" * 64, "strike_type": "greater_or_equal",
                          "floor_strike_raw": "60000.0", "cap_strike_raw": None, "strike_unit": "USD", "close_time_ns": CLOSE * S,
                          "evidence_id": "k1", "tier": "V1", "available_at_ns": OPEN * S + S, **kw})


def request(features, t, *markets, **kw):
    return PredictionRequest("synthetic", "SYNBTC15M", "SYN-EVENT", markets or (terms(),), t, FEATURE_VERSION, tuple(features), **kw)


def at(second):
    return second * S + S // 2


def test_adapter_returns_the_same_numbers_as_the_core_model():
    t, data = at(OPEN + 600), ticks(OPEN + 600)
    req = request(index_features(data, t, WALK.lookback_s, "V1"), t)
    got = IndexProbability(WALK, fit_time_ns=OPEN * S).predict(req)
    got.check(req)
    want = WALK.predict(Window15m("SYN-1", OPEN * S, CLOSE * S, Strike(6_000_000, OPEN * S + S, "metadata", "k1")), data, t)
    assert (got.p_yes("SYN-1"), *got.intervals["SYN-1"]) == pytest.approx((want.probability, want.low, want.high), abs=1e-12)
    assert got.evidence_ids == ("k1", f"t{OPEN + 600}")


def test_path_simulation_answers_repeatably_through_the_interface():
    core = PathSimulation(vol_window_s=300, history_s=600, block_s=10, paths=200)
    t = at(OPEN + 600)
    req = request(index_features(ticks(OPEN + 600), t, core.lookback_s, "V1"), t)
    first = IndexProbability(core, fit_time_ns=0).predict(req)
    first.check(req)
    assert first == IndexProbability(core, fit_time_ns=0).predict(req)


def test_index_outage_is_a_separate_ordinary_state_that_pays_no():
    t = at(OPEN + 600)
    req = request(index_features(ticks(OPEN + 600), t, WALK.lookback_s, "V1"), t)
    clean = IndexProbability(WALK, fit_time_ns=0).predict(req)
    outage = IndexProbability(WALK, fit_time_ns=0, outage_probability="0.02").predict(req)
    states = {s.name: s for s in outage.states}
    assert (states["index_unavailable"].probability, states["index_unavailable"].abnormal) == (0.02, False)
    assert outage.p_yes("SYN-1") == pytest.approx(0.98 * clean.p_yes("SYN-1"))
    assert outage.p_abnormal == 0
    assert outage.p_yes_given_normal("SYN-1") == pytest.approx(outage.p_yes("SYN-1"))


def test_features_keep_index_values_exact_at_the_settlement_boundary():
    """样本全部已实现且均值恰为半分界：经过浮点特征后结论不变。"""
    core = RandomWalk(vol_window_s=300, convention=Convention("half_up", "close_exclusive"))
    data = ticks(CLOSE - 61) + [IndexTick("BRTI", s, Decimal("59999.99" if s % 2 else "60000.00"), s * S, f"t{s}") for s in range(CLOSE - 60, CLOSE)]
    t = CLOSE * S - 1
    model = IndexProbability(core, fit_time_ns=0)
    assert model.predict(request(index_features(data, t, core.lookback_s, "V1"), t)).p_yes("SYN-1") == 1.0


def test_index_features_exclude_invisible_ticks():
    t = at(OPEN + 600)
    data = ticks(OPEN + 700)
    late = replace(data[300], value=Decimal(1), available_at_ns=t + 1, evidence_id="late")
    foreign = replace(late, index_id="SOME_EXCHANGE_SPOT", evidence_id="foreign")
    unproven = replace(foreign, available_at_ns=None)
    assert index_features([*data, late, foreign, unproven], t, 305, "V1") == index_features([x for x in data if x.available_at_ns <= t], t, 305, "V1")


@pytest.mark.parametrize("change,reason", [
    (lambda d: [x for x in d if x.second != OPEN + 850], "index_gap_in_window"),
    (lambda d: [*d, replace(d[-3], value=Decimal(1), evidence_id="x")], "index_conflict"),
    (lambda d: [], "index_not_visible"),
])
def test_missing_index_becomes_abstention(change, reason):
    t = at(OPEN + 880)
    req = request(index_features(change(ticks(OPEN + 880)), t, WALK.lookback_s, "V1"), t)
    got = IndexProbability(WALK, fit_time_ns=0).predict(req)
    got.check(req)
    assert got.reason == reason


def test_conflict_carries_all_evidence_and_the_time_it_became_known():
    data = ticks(OPEN + 600)
    late = replace(data[-3], value=Decimal(1), evidence_id="x", available_at_ns=data[-3].available_at_ns + S)
    f = next(f for f in index_features([*data, late], at(OPEN + 600), 305, "V1") if f.reason)
    assert (f.reason, f.evidence_ids, f.available_at_ns, f.tier) == ("conflict", (f"t{OPEN + 598}", "x"), late.available_at_ns, "V1")


def test_backfilled_definition_only_answers_exploratory_requests():
    t = at(OPEN + 600)
    final = terms(tier="V3", available_at_ns=None, assumed_at_ns=OPEN * S + S)
    features = index_features(ticks(OPEN + 600), t, WALK.lookback_s, "V1")
    with pytest.raises(ValueError):
        request(features, t, final)
    assert IndexProbability(WALK, fit_time_ns=0).predict(request(features, t, final, exploratory=True)).exploratory


@pytest.mark.parametrize("market,reason", [
    (terms(floor_strike_raw=None), "strike_not_visible"),
    (terms(strike_type="greater"), "unsupported_terms"),
    (terms(strike_unit="EUR"), "unsupported_terms"),
    (terms(floor_strike_raw="60000.001"), "unsupported_terms"),
])
def test_unsupported_terms_become_abstention(market, reason):
    t = at(OPEN + 600)
    req = request(index_features(ticks(OPEN + 600), t, WALK.lookback_s, "V1"), t, market)
    got = IndexProbability(WALK, fit_time_ns=0).predict(req)
    assert isinstance(got, Abstention) and got.reason == reason


def test_event_with_two_markets_is_rejected():
    t = at(OPEN + 600)
    req = request(index_features(ticks(OPEN + 600), t, WALK.lookback_s, "V1"), t, terms(), terms(ticker="SYN-2"))
    assert IndexProbability(WALK, fit_time_ns=0).predict(req).reason == "unsupported_terms"


def test_volatility_stratum_uses_frozen_cuts():
    t = at(OPEN + 600)
    req = request(index_features(ticks(OPEN + 600), t, WALK.lookback_s, "V1"), t)
    assert IndexProbability(WALK, fit_time_ns=0, volatility_cuts=(1e-6, 1e-3)).predict(req).strata == {"volatility": "v1"}


def test_mid_interval_has_no_nominal_level():
    t = at(OPEN + 10)
    model = MidProbability(MarketMid(max_age_ns=5 * S), fit_time_ns=0)
    got = model.predict(request(quote_features(Quote(5400, 5600, True, t - S, "q"), t, "V1"), t))
    assert (got.p_yes("SYN-1"), got.intervals["SYN-1"]) == (0.55, (0.54, 0.56))
    assert got.interval_level is None


@pytest.mark.parametrize("quote,reason", [
    (None, "quote_not_visible"),
    (Quote(5400, 5600, False, at(OPEN + 9), "q"), "invalid_book"),
    (Quote(5400, None, True, at(OPEN + 9), "q"), "one_sided_book"),
    (Quote(5400, 5600, True, at(OPEN + 1), "q"), "quote_stale"),
    (Quote(5600, 5400, True, at(OPEN + 9), "q"), "crossed_book"),
])
def test_mid_abstains_with_the_book_reason(quote, reason):
    t = at(OPEN + 10)
    model = MidProbability(MarketMid(max_age_ns=5 * S), fit_time_ns=0)
    req = request(quote_features(quote, t, "V1"), t)
    got = model.predict(req)
    got.check(req)
    assert got.reason == reason


def side(name, price, evidence="q", available_at_ns=at(OPEN + 9), tier="V1"):
    return Feature(name, price, None, (evidence,), available_at_ns, tier)


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("other", [{"evidence": "old", "available_at_ns": at(OPEN + 2)}, {"evidence": "old"}, {"available_at_ns": at(OPEN + 8)}, {"tier": "V2"}])
def test_quote_sides_from_different_snapshots_are_not_combined(other, swap):
    """G5-BTC-06：较新的一侧不能刷新过期的另一侧；证据、时刻、等级任一不同都放弃。"""
    bid, ask = ({}, other) if swap else (other, {})
    t = at(OPEN + 12)
    req = request((side("yes_bid_e4", 5400.0, **bid), side("yes_ask_e4", 5600.0, **ask)), t)
    got = MidProbability(MarketMid(max_age_ns=5 * S), fit_time_ns=0).predict(req)
    got.check(req)
    assert got.reason == "quote_sides_differ"


@pytest.mark.parametrize("bid,ask", [(5400.5, 5600.0), (5400.0, 5600.5), (0.0, 5600.0), (5400.0, 10_000.0)])
def test_prices_off_the_grid_are_not_truncated(bid, ask):
    req = request((side("yes_bid_e4", bid), side("yes_ask_e4", ask)), at(OPEN + 10))
    assert MidProbability(MarketMid(max_age_ns=5 * S), fit_time_ns=0).predict(req).reason == "invalid_quote_price"


def test_quote_age_limit_is_inclusive_to_the_nanosecond():
    model, seen = MidProbability(MarketMid(max_age_ns=5 * S), fit_time_ns=0), at(OPEN + 9)
    features = side("yes_bid_e4", 5400.0), side("yes_ask_e4", 5600.0)
    assert model.predict(request(features, seen + 5 * S)).p_yes("SYN-1") == 0.55
    assert model.predict(request(features, seen + 5 * S + 1)).reason == "quote_stale"


def test_card_identifies_parameters_including_adapter_settings():
    cards = [IndexProbability(WALK, fit_time_ns=0).card, IndexProbability(WALK, fit_time_ns=0, outage_probability="0.01").card,
             IndexProbability(RandomWalk(vol_window_s=600), fit_time_ns=0).card]
    assert len({c.params_digest for c in cards}) == len({c.model_version for c in cards}) == 3
