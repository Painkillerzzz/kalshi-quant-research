"""预测评估：手算 Brier 与对数损失、可靠性、分层、覆盖率分母、成对比较。"""

import math
import random

import pytest

from kqr.models.interface import Abstention, Label, MarketTerms, ModelCard, Prediction, PredictionRequest, State, TrainingExample
from kqr.research.experiment import Resampling
from kqr.research.forecast import CLIP, compare, evaluate, score, score_events

H = 3_600 * 10**9
D = 24 * H
RS = Resampling(0, 1, 1000, 7)
CARD = ModelCard("m", "1", "raw", "f1", fit_time_ns=0)


def case(i, p, result, *, day=0, hour=1, close=10, abnormal=0.0, strata=None, flags=(), reason=None, env="synthetic", tier="V1", exploratory=False):
    event = f"E{i}"
    t = int(day * D + hour * H)
    m = MarketTerms(event + "-A", "sha", "greater", "1", None, "degF", day * D + close * H, "def", "V1", -(10**18))
    req = PredictionRequest(env, "S", event, (m,), t, "f1", (), exploratory)
    ex = TrainingExample(req, (Label(m.ticker, result, "e", tier, None if tier == "V3" else day * D + 20 * H, day * D + 20 * H if tier == "V3" else None),), event)
    if reason:
        return ex, Abstention.answer(req, reason)
    y = p * (1 - abnormal)
    states = (State("yes", y, (m.ticker,)), State("no", 1 - abnormal - y), State("x", abnormal, abnormal=True))
    return ex, Prediction.answer(req, card=CARD, states=states, intervals={m.ticker: (0.0, 1.0)}, interval_level=None, evidence_ids=(), strata=strata or {}, quality_flags=flags)


def run(pairs, **kw):
    return evaluate(score(pairs), RS, alpha=0.05, **kw)


def test_hand_computed_scores():
    r = run([case(1, 0.8, "yes"), case(2, 0.3, "no", day=1), case(3, 0.6, "no", day=2)])
    assert r.brier.mean == pytest.approx((0.04 + 0.09 + 0.36) / 3)
    assert r.log_loss.mean == pytest.approx(-(math.log(0.8) + math.log(0.7) + math.log(0.4)) / 3)
    assert (r.n, r.groups, r.days) == (3, 3, 3)


def test_scores_condition_on_normal_settlement():
    r = run([case(1, 0.8, "yes", abnormal=0.5), case(2, 0.8, "yes", day=1, abnormal=0.5)])
    assert r.brier.mean == pytest.approx(0.04)


def test_abstentions_and_abnormal_settlements_stay_in_the_denominator():
    s = score([case(1, 0.8, "yes"), case(2, 0.8, "yes", day=1), case(3, None, "yes", reason="stale"), case(4, 0.5, "scalar")])
    assert (len(s.rows), s.total, dict(s.skipped)) == (2, 4, {"abstained:stale": 1, "abnormal_settlement": 1})
    assert evaluate(s, RS, alpha=0.05).coverage == 0.5


def test_certain_and_wrong_forecast_is_clipped_and_counted():
    r = run([case(1, 0.0, "yes"), case(2, 0.5, "no", day=1)])
    assert r.clipped == 1 and math.isfinite(r.log_loss.mean)


def test_reliability_recovers_a_known_miscalibration():
    """真实频率恒为预测值减 0.1，各箱的观测频率应当重现这个偏差。"""
    rng = random.Random(3)
    pairs = [case(i, p, "yes" if rng.random() < p - 0.1 else "no", day=i % 50) for i, p in enumerate([0.25, 0.55, 0.85] * 1500)]
    bins = [b for b in run(pairs).reliability if b.n]
    assert [b.n for b in bins] == [1500] * 3
    for b in bins:
        assert b.mean_predicted - b.observed == pytest.approx(0.1, abs=0.04)


def test_probability_one_falls_in_the_last_bin():
    r = run([case(1, 1.0, "yes"), case(2, 0.0, "no", day=1)])
    assert (r.reliability[0].n, r.reliability[-1].n) == (1, 1)


def test_strata_by_remaining_time_and_model_labels():
    pairs = [case(1, 0.9, "yes", hour=9, close=10, strata={"vol": "high"}), case(2, 0.6, "yes", day=1, hour=1, close=10, strata={"vol": "low"})]
    r = run(pairs, remaining_edges_ns=(2 * H, 6 * H))
    assert {k: v.n for k, v in r.strata.items()} == {"remaining:<2h": 1, "remaining:>=6h": 1, "vol:high": 1, "vol:low": 1}
    assert r.strata["remaining:<2h"].brier == pytest.approx(0.01)


def test_decisions_after_close_are_their_own_stratum():
    r = run([case(1, 0.9, "yes", hour=12, close=10), case(2, 0.9, "yes", day=1)], remaining_edges_ns=(2 * H,))
    assert r.strata["remaining:after_close"].n == 1


def test_flagged_samples_are_listed_not_removed():
    r = run([case(1, 0.9, "yes", flags=("day_boundary_uncertain",)), case(2, 0.9, "yes", day=1)])
    assert r.n == 2 and r.strata["flag:day_boundary_uncertain"].n == 1


def test_comparison_uses_common_rows_and_reports_the_rest():
    a = score([case(1, 0.9, "yes"), case(2, 0.8, "yes", day=1), case(3, 0.9, "yes", day=2)])
    b = score([case(1, 0.5, "yes"), case(2, 0.5, "yes", day=1), case(3, None, "yes", day=2, reason="no_quote")])
    c = compare(a, b, RS, alpha=0.05)
    assert (c.n, c.only_model, c.only_baseline) == (2, 1, 0)
    assert c.brier_diff.mean == pytest.approx((0.01 + 0.04) / 2 - 0.25)


def test_a_better_model_is_detected_and_an_equal_one_is_not():
    rng = random.Random(4)
    truth = [rng.choice([0.2, 0.8]) for _ in range(1200)]
    out = ["yes" if rng.random() < q else "no" for q in truth]
    base = score([case(i, 0.5, o, day=i % 60) for i, o in enumerate(out)])
    good = score([case(i, q, o, day=i % 60) for i, (q, o) in enumerate(zip(truth, out))])
    noise = score([case(i, 0.5 + rng.choice([-0.02, 0.02]), o, day=i % 60) for i, o in enumerate(out)])
    assert compare(good, base, RS, alpha=0.05).brier_diff.upper < 0
    assert compare(noise, base, RS, alpha=0.05).brier_diff.upper > 0


def test_correlated_decisions_do_not_shrink_the_interval():
    """同一天同一合约重复一百次决策不增加信息，区间宽度不变。"""
    rng = random.Random(5)
    days = [(0.5, rng.choice(["yes", "no"]), rng.uniform(0.3, 0.7)) for _ in range(40)]
    once = run([case(d, p, o, day=d) for d, (_, o, p) in enumerate(days)])
    many = run([case(d, p, o, day=d, hour=h / 50) for d, (_, o, p) in enumerate(days) for h in range(100)])
    assert many.n == 100 * once.n
    assert many.brier.upper - many.brier.lower == pytest.approx(once.brier.upper - once.brier.lower)


def test_same_decision_scored_twice_is_refused():
    with pytest.raises(ValueError, match="重复"):
        score([case(1, 0.9, "yes"), case(1, 0.9, "yes")])


def test_a_group_is_never_split_across_resampling_days():
    """前一晚与当天对同一气候日的决策同属一块，否则独立样本数会被高估。"""
    pairs = []
    for d in range(1, 11):
        for hour in (-2, 3):
            pairs.append(case(d, 0.7, "yes", day=d, hour=hour))
    assert run(pairs).days == 10


def test_environments_are_never_mixed():
    """G5-EVAL-01：两个环境的 ticker 与时刻可以完全相同，混在一起会互相覆盖。"""
    a, b = [case(1, 0.9, "yes"), case(2, 0.9, "yes", day=1)], [case(1, 0.1, "no", env="demo"), case(2, 0.1, "no", day=1, env="demo")]
    for pairs in (a + b, b + a):
        with pytest.raises(ValueError, match="环境"):
            score(pairs)
    with pytest.raises(ValueError, match="环境"):
        compare(score(a), score(b), RS, alpha=0.05)


def test_input_order_changes_nothing():
    rng = random.Random(6)
    a = [case(i, rng.random(), rng.choice(["yes", "no"]), day=i % 20) for i in range(300)]
    b = [(ex, case(i, 0.37, ex.labels[0].result, day=i % 20)[1]) for i, (ex, _) in enumerate(a)]
    assert compare(score(a), score(b), RS, alpha=0.05) == compare(score(a[::-1]), score(b[::-1]), RS, alpha=0.05)
    assert run(a) == run(a[::-1])


@pytest.mark.parametrize("kw", [{"tier": "V3"}, {"exploratory": True}])
def test_unproven_labels_or_inputs_cannot_enter_a_certified_comparison(kw):
    """G5-EVAL-02：请求是认证的，标签却没有时间证据，分数同样只供探索。"""
    clean = [case(1, 0.9, "yes"), case(2, 0.9, "yes", day=1)]
    mixed = [clean[0], case(2, 0.9, "yes", day=1, **kw)]
    assert score(mixed).exploratory and not score(clean).exploratory
    assert run(mixed).exploratory
    for x, y in ((mixed, mixed), (clean, mixed), (mixed, clean)):
        with pytest.raises(ValueError, match="探索"):
            compare(score(x), score(y), RS, alpha=0.05)
    assert compare(score(mixed), score(mixed), RS, alpha=0.05, exploratory=True).exploratory


def test_unproven_label_counts_even_when_the_model_abstained():
    assert score([case(1, None, "yes", reason="stale", tier="V3")]).exploratory


def buckets(probabilities, yes, *, gap=0.0, abnormal=0.0, results=None):
    """三个温度桶与桶间空隙。`probabilities` 以正常结算为条件。"""
    names = [f"B{i}" for i in range(3)]
    markets = tuple(MarketTerms(n, "sha", "between", "1", "2", "degF", D, "def", "V1", -(10**18)) for n in names)
    req = PredictionRequest("synthetic", "S", "E", markets, H, "f1", ())
    ex = TrainingExample(req, tuple(Label(n, (results or {}).get(n, "yes" if n == yes else "no"), "e", "V1", 2 * D) for n in names), "station-day")
    states = (*(State(n, p * (1 - abnormal), (n,)) for n, p in zip(names, probabilities)), State("gap", gap * (1 - abnormal)), State("x", abnormal, abnormal=True))
    return ex, Prediction.answer(req, card=CARD, states=states, intervals={n: (0.0, 1.0) for n in names}, interval_level=None, evidence_ids=())


def test_hand_computed_event_distribution_scores():
    (r,) = score_events([buckets((0.2, 0.5, 0.2), "B1", gap=0.1, abnormal=0.5)])
    assert r.log_loss == pytest.approx(-math.log(0.5)) and r.brier == pytest.approx(0.04 + 0.25 + 0.04 + 0.01)


def test_falling_between_buckets_is_an_outcome_of_its_own():
    (r,) = score_events([buckets((0.2, 0.5, 0.2), None, gap=0.1)])
    assert r.log_loss == pytest.approx(-math.log(0.1))


def test_an_outcome_the_model_never_listed_has_probability_zero():
    (r,) = score_events([buckets((0.3, 0.3, 0.4), None, results={"B0": "yes", "B1": "yes"})])
    assert r.assigned == 0 and r.log_loss == pytest.approx(-math.log(CLIP)) and r.brier == pytest.approx(0.09 + 0.09 + 0.16 + 1)


def test_events_with_any_abnormal_settlement_or_abstention_are_not_scored():
    ex, _ = buckets((0.3, 0.3, 0.4), "B0")
    assert score_events([buckets((0.3, 0.3, 0.4), "B0", results={"B2": "scalar"})]) == () == score_events([(ex, Abstention.answer(ex.request, "stale"))])
    with pytest.raises(ValueError, match="重复"):
        score_events([buckets((0.3, 0.3, 0.4), "B0")] * 2)
