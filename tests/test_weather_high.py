"""天气日最高温模型。全部输入为合成数据。"""

import itertools
import math
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pytest
import weather_synthetic as syn

from kqr.models import interface as api
from kqr.models.weather_high import adapter
from kqr.models.weather_high import buckets as bk
from kqr.models.weather_high import inputs as inp
from kqr.models.weather_high import model as mdl
from kqr.models.weather_high.day import STATIONS, civil_day, climate_date, climate_day

NY, CHI = STATIONS["KNYC"], STATIONS["KMDW"]
H = 3600 * 10**9


def ns(text):
    return int(datetime.fromisoformat(text).replace(tzinfo=UTC).timestamp()) * 10**9


# ---- 气候日 ----


@pytest.mark.parametrize(
    ("station", "day", "start", "civil_start"),
    [
        (NY, date(2030, 1, 15), "2030-01-15T05:00", "2030-01-15T05:00"),
        (NY, date(2030, 7, 15), "2030-07-15T05:00", "2030-07-15T04:00"),
        (CHI, date(2030, 7, 15), "2030-07-15T06:00", "2030-07-15T05:00"),
    ],
)
def test_climate_day_is_standard_time_all_year(station, day, start, civil_start):
    assert climate_day(station, day) == (ns(start), ns(start) + 24 * H)
    assert civil_day(station, day)[0] == ns(civil_start)


@pytest.mark.parametrize(("day", "hours"), [(date(2030, 3, 10), 23), (date(2030, 11, 3), 25)])
def test_transition_days_keep_24_hours_only_in_standard_time(day, hours):
    start, end = climate_day(NY, day)
    assert end - start == 24 * H
    a, b = civil_day(NY, day)
    assert b - a == hours * H


def test_instant_maps_back_to_its_climate_date():
    start, end = climate_day(NY, date(2030, 7, 15))
    assert climate_date(NY, start) == climate_date(NY, end - 1) == date(2030, 7, 15)
    assert climate_date(NY, start - 1) == date(2030, 7, 14)  # 民用时 00:59 仍属前一气候日
    assert climate_date(NY, end) == date(2030, 7, 16)


# ---- 分桶 ----

SIX = [("T42", "less", None, "42"), ("B42.5", "between", "42", "43"), ("B44.5", "between", "44", "45"),
       ("B46.5", "between", "46", "47"), ("B48.5", "between", "48", "49"), ("T49", "greater", "49", None)]  # fmt: skip


def six():
    return bk.partition([bk.bucket(*x) for x in SIX])


def test_strict_and_inclusive_ends():
    b = {x.ticker: (x.lo, x.hi) for x in six()}
    assert b == {"T42": (None, 41), "B42.5": (42, 43), "B44.5": (44, 45), "B46.5": (46, 47), "B48.5": (48, 49), "T49": (50, None)}


@pytest.mark.parametrize("drop", range(6))
def test_missing_bucket_is_refused(drop):
    with pytest.raises(bk.BucketError):
        bk.partition([bk.bucket(*x) for i, x in enumerate(SIX) if i != drop])


@pytest.mark.parametrize(
    "extra", [("X", "between", "43", "44"), ("X", "less", None, "42"), ("B42.5", "between", "42", "43")]
)
def test_overlap_or_duplicate_is_refused(extra):
    with pytest.raises(bk.BucketError):
        bk.partition([bk.bucket(*x) for x in [*SIX, extra]])


@pytest.mark.parametrize(
    "bad", [("X", "less", "42", None), ("X", "greater", None, None), ("X", "between", "45", "44"), ("X", "custom", "1", "2"), ("X", "less", None, "NaN")]
)
def test_malformed_strike_is_refused(bad):
    with pytest.raises(bk.BucketError):
        bk.bucket(*bad)


# ---- 单位与取整 ----


@pytest.mark.parametrize(("text", "low"), [("22.8", 73), ("23", 72), ("0", 31), ("-0.6", 31), ("-17.8", 0), ("-40.0", -40)])
def test_lower_bound_never_exceeds_what_the_reading_supports(text, low):
    assert inp.floor_f(text) == low


def test_lower_bound_holds_for_every_true_whole_fahrenheit():
    for f in range(-40, 121):
        c = (f - 32) * 5 / 9
        for places in (0, 1):
            low = inp.floor_f(f"{c:.{places}f}")
            assert f - (2 if places == 0 else 1) <= low <= f


@pytest.mark.parametrize(("text", "unit", "f"), [("273.15", "K", 32), ("100", "degC", 212), ("44.6", "degF", 44.6)])
def test_units(text, unit, f):
    assert inp.to_f(text, unit) == pytest.approx(f)


@pytest.mark.parametrize(("text", "unit"), [("1", "R"), ("NaN", "K"), ("1e2", "degC"), ("", "K"), ("-5", "K")])
def test_bad_values_are_refused(text, unit):
    with pytest.raises(ValueError):
        inp.to_f(text, unit)


# ---- 特征与可见性 ----

DAY = date(2030, 1, 15)
START, END = climate_day(NY, DAY)


def run(init, available, temps=None, step=3, hours=36, tier="V1", name=None):
    temps = temps or (lambda t: 40.0)
    points = tuple((init + h * H, temps(init + h * H)) for h in range(0, hours + 1, step))
    return inp.Run(name or str(init), init, available, tier, points, name or str(init))


def obs(at, c="4.4", available=None, tier="V1"):
    return inp.Obs(at, c, at + 60 * 10**9 if available is None else available, tier, f"obs-{at}")


def hourly(start, end, c="4.4"):
    return [obs(t, c) for t in range(start + H // 2, end, H)]


def feats(decision, runs, observations=(), **kw):
    return mdl.features(NY, DAY, "W3", decision, runs, observations, **kw)


def test_d4_forecast_is_invisible_until_received():
    init = ns("2030-01-15T06:00")
    old = run(init - 6 * H, init - 2 * H, lambda t: 40.0, name="old")
    new = run(init, ns("2030-01-15T08:03"), lambda t: 60.0, name="new")
    before = ns("2030-01-15T08:02")
    seen = hourly(START, before)
    assert feats(before, [old, new], seen).run_id == "old"
    assert feats(ns("2030-01-15T08:03"), [old, new], seen).run_id == "new"
    assert feats(before, [new], seen) == mdl.Absent("no_visible_run")


def test_runs_are_never_spliced():
    """新批次够不到日末时记缺失，不拿旧批次补尾部，也不悄悄退回旧批次。"""
    d = START - 2 * H
    old = run(START - 11 * H, START - 7 * H, name="old", hours=48)
    short = run(START - 5 * H, START - 3 * H, name="short", hours=24)
    assert feats(d, [old, short]) == mdl.Absent("run_does_not_cover_day")


def test_hole_inside_a_run_is_refused():
    r = run(START - 5 * H, START - 3 * H)
    holed = replace(r, points=r.points[:4] + r.points[5:])
    assert feats(START - 2 * H, [holed]) == mdl.Absent("run_does_not_cover_day")


def test_stale_run_is_refused():
    r = run(START - 30 * H, START - 26 * H, hours=72)
    assert feats(START - 2 * H, [r]) == mdl.Absent("run_too_old")


def test_only_the_remaining_hours_of_the_forecast_count():
    peak = START + 6 * H
    r = run(START - 5 * H, START - 3 * H, lambda t: 70.0 if t < peak else 50.0 - (t - peak) / H, step=1)
    d = START + 10 * H
    f = feats(d, [r], hourly(START, d))
    assert f.phase == "during" and f.rest_f == pytest.approx(46.0) and f.floor == 40


def test_future_and_other_day_observations_change_nothing():
    d = START + 10 * H
    r, seen = run(START - 5 * H, START - 3 * H), hourly(START, d)
    base = feats(d, [r], seen)
    later = [obs(d + H, "30.0"), obs(d - 2 * H, "30.0", available=d + 1), obs(START - 1, "30.0"), obs(END, "30.0")]
    assert feats(d, [r, run(START, d + 1, lambda t: 90.0)], seen + later) == base


def test_latest_visible_revision_replaces_a_spike():
    d = START + 10 * H
    r, seen = run(START - 5 * H, START - 3 * H), hourly(START, d)
    at = seen[3].observed_at_ns
    spike = [x if x.observed_at_ns != at else obs(at, "30.0") for x in seen]
    fixed = [*spike, obs(at, "4.4", available=d - 1)]
    assert feats(d, [r], spike).floor == 86
    assert feats(d, [r], fixed).floor == 40
    assert feats(d - 2, [r], fixed).floor == 86
    assert feats(d, [r], [*spike, obs(at, "5.0")]) == mdl.Absent("observation_conflict")


def test_observation_gap_is_refused_and_empty_reading_is_a_gap():
    d = START + 10 * H
    r, seen = run(START - 5 * H, START - 3 * H), hourly(START, d)
    assert feats(d, [r], seen[:4] + seen[6:]) == mdl.Absent("observation_gap")
    assert feats(d, [r], seen[:4] + [replace(x, temperature_c=None) for x in seen[4:6]] + seen[6:]) == mdl.Absent("observation_gap")
    assert feats(d, [r], []) == mdl.Absent("observation_gap")


def test_unproven_history_needs_an_explicit_assumption_and_stays_v3():
    r = run(START - 5 * H, None, tier="V3")
    d = START - 1 * H
    assert feats(d, [r]) == mdl.Absent("no_visible_run")
    assert feats(d, [r], assumed_delay_ns=4 * H).tier == "V3"
    assert feats(d, [r], assumed_delay_ns=5 * H) == mdl.Absent("no_visible_run")


def test_after_the_day_no_forecast_is_needed():
    f = feats(END + H // 2, [], hourly(START, END))
    assert (f.phase, f.rest_f, f.run_id, f.floor) == ("after", None, None, 40)


def test_summer_midnight_peak_is_flagged_as_boundary_uncertain():
    day = date(2030, 7, 15)
    start, end = climate_day(NY, day)
    r = run(start - 5 * H, start - 3 * H, lambda t: 80.0 if t > end - H else 70.0, step=1)
    assert mdl.features(NY, day, "W3", start - 2 * H, [r], []).flags == ("day_boundary_uncertain",)
    flat = run(start - 5 * H, start - 3 * H, lambda t: 80.0 if t == start + 12 * H else 70.0, step=1)
    assert mdl.features(NY, day, "W3", start - 2 * H, [flat], []).flags == ()


def test_run_from_contract_record():
    v = [{"valid_time_ns": START + i * H, "value_raw": "280.15", "unit": "K"} for i in (3, 0)]
    rec = {"run_id": "r", "recorder_instance_id": "x", "ingest_seq": 4, "initialized_at_ns": START, "available_at_ns": START + H, "visibility_tier": "V1", "values": v}
    r = inp.run_from_record(rec)
    assert [t for t, _ in r.points] == [START, START + 3 * H] and r.points[0][1] == pytest.approx(44.6) and r.evidence_id == "x:4"
    with pytest.raises(ValueError):
        inp.run_from_record({**rec, "values": [v[0], v[0]]})
    with pytest.raises(ValueError):  # 早于初始化的值不可能出自本批次
        inp.run_from_record({**rec, "initialized_at_ns": START + H})
    with pytest.raises(ValueError):
        inp.run_from_record({**rec, "visibility_tier": "V3"})


# ---- 训练样本 ----


def label(day, value, known=None, regime="W3", scalar=False, tier="V1"):
    return mdl.Label(day, value, scalar, climate_day(NY, day)[1] + 10 * H if known is None else known, regime, tier, f"label-{day}")


def test_before_the_day_the_target_is_the_exchange_value():
    f = feats(START - 2 * H, [run(START - 5 * H, START - 3 * H)])
    s = mdl.sample(f, [], label(DAY, "43"))
    assert s.residual == pytest.approx(3.0) and s.known_at_ns == END + 10 * H


def test_during_the_day_the_target_is_the_remaining_observed_high():
    """交易所全天最高温可能出现在决策之前，不能拿来当剩余时段的目标。"""
    d = START + 15 * H
    f = feats(d, [run(START - 5 * H, START - 3 * H)], hourly(START, d, "20.0"))
    everything = hourly(START, d, "20.0") + hourly(d, END, "5.0")
    s = mdl.sample(f, everything, label(DAY, "68"))
    assert s.residual == pytest.approx(41 - 40)
    assert s.known_at_ns == END + 10 * H  # 是否可用还取决于最终值为整数，因此不早于标签
    assert mdl.sample(f, everything, label(DAY, "68", tier="V3")).tier == "V3"
    assert mdl.sample(f, everything[:-3], label(DAY, "68")) is None


def test_the_reference_model_allows_settlement_below_the_observed_floor():
    """simple 的观测下限是带结算误差的代理，不是硬下限。日终且无预报时，整数分布即下限加一个固定的误差分布。"""
    params = mdl.Params(window_days=30, shrink=10, prior_sd_f=3.0, min_samples=2, regimes=("W3",), confidence=0.9)
    p = mdl.predict(mdl.SIMPLE, params, feats(END + H // 2, [], hourly(START, END)), six(), (), ())
    chance = {d - p.features.floor: q for d, q in p.pmf}
    assert chance == pytest.approx({**dict.fromkeys(range(-3, 7), 0.1 / 3), 0: 1.1 / 3, 1: 1.1 / 3})
    assert sum(q for d, q in chance.items() if d < 0) == pytest.approx(0.1)


@pytest.mark.parametrize("value", [None, "47.5", "46 to 47"])
def test_final_value_that_is_not_whole_yields_no_residual(value):
    f = feats(START - 2 * H, [run(START - 5 * H, START - 3 * H)])
    assert mdl.sample(f, [], label(DAY, value)) is None


@pytest.mark.parametrize(
    ("value", "scalar", "kind"),
    [("47", False, "whole"), ("47.0", False, "whole"), ("47.5", False, "gap"), ("46 to 47", False, "text"), (None, False, "text"), ("47", True, "abnormal")],
)
def test_kinds_of_settlement_are_kept_apart(value, scalar, kind):
    """标量支付才是异常；小数是普通结算但可能落在桶间空隙；区间文本仍是正常结算，只是不能当数值用。"""
    assert mdl.outcome(NY, label(DAY, value, scalar=scalar), []).kind == kind


def test_outcome_excess_compares_exchange_value_with_observed_floor():
    assert mdl.outcome(NY, label(DAY, "42"), hourly(START, END)).excess == 2
    assert mdl.outcome(NY, label(DAY, "42"), hourly(START, END)[:5]).excess is None


# ---- 概率 ----

PARAMS = mdl.Params(window_days=365, shrink=20, prior_sd_f=6.0, min_samples=20, regimes=("W3",))
MODELS = (mdl.EMPIRICAL, mdl.ROLLING, mdl.NOWCAST)


def past(n=60, residual=lambda i: float(i % 5 - 2), error=lambda i: 0.0, excess=lambda i: i % 2, f=None, tier="V1", regime="W3"):
    f = f or feats(START - 2 * H, [run(START - 5 * H, START - 3 * H)])
    days = [DAY - timedelta(days=i + 1) for i in range(n)]
    known = [climate_day(NY, d)[1] + 10 * H for d in days]
    known = [min(k, START - 3 * H) for k in known]
    samples = [mdl.Sample("KNYC", regime, d, f.slot_h, f.lead_h or 29, residual(i), None if f.error_f is None else error(i), k, tier) for i, (d, k) in enumerate(zip(days, known))]
    outcomes = [mdl.Outcome("KNYC", regime, d, excess(i), "whole", k, tier) for i, (d, k) in enumerate(zip(days, known))]
    return samples, outcomes


@pytest.mark.parametrize("kind", MODELS)
@pytest.mark.parametrize("where", ["before", "during", "after"])
def test_joint_probabilities_are_coherent(kind, where):
    d = {"before": START - 2 * H, "during": START + 12 * H, "after": END + H // 2}[where]
    f = feats(d, [run(START - 5 * H, START - 3 * H)], hourly(START, min(d, END)))
    p = mdl.predict(kind, PARAMS, f, six(), *past(f=f))
    assert sum(b.p for b in p.buckets) + p.p_gap + p.p_abnormal == pytest.approx(1, abs=1e-12)
    assert all(0 <= b.low <= b.p <= b.high <= 1 for b in p.buckets) and p.p_abnormal > 0 and p.p_gap > 0
    # 换一种分桶方式，由同一分布积分，合并后必须相等
    two = bk.partition([bk.bucket("a", "less", None, "44"), bk.bucket("b", "greater", "43", None)])
    q = mdl.predict(kind, PARAMS, f, two, *past(f=f))
    assert q.buckets[0].p == pytest.approx(p.buckets[0].p + p.buckets[1].p, abs=1e-12)


@pytest.mark.parametrize("kind", MODELS)
def test_known_high_removes_lower_buckets(kind):
    d = START + 15 * H
    f = feats(d, [run(START - 5 * H, START - 3 * H)], hourly(START, d, "7.8"))  # 46°F
    assert f.floor == 46
    p = mdl.predict(kind, PARAMS, f, six(), *past(f=f))
    low = sum(b.p for b in p.buckets[:3])
    assert 0 < low < 0.02  # 代理观测与交易所最终值可能不一致，所以不为零
    assert p.buckets[3].p > 0.9


@pytest.mark.parametrize("kind", MODELS)
def test_history_not_yet_known_or_foreign_changes_nothing(kind):
    f = feats(START - 2 * H, [run(START - 5 * H, START - 3 * H)])
    s, o = past(f=f)
    base = mdl.predict(kind, PARAMS, f, six(), s, o)
    y = DAY - timedelta(days=90)
    d = f.decision_ns
    wrong = [
        replace(s[0], day=y, known_at_ns=d, residual=50.0),  # 恰在决策时刻公布，仍不算已知
        replace(s[0], day=DAY, residual=50.0),  # 同一站日
        replace(s[0], day=DAY + timedelta(days=1), residual=50.0),
        replace(s[0], day=y, station="KMDW", residual=50.0),
        replace(s[0], day=y, regime="W2", residual=50.0),
        replace(s[0], day=y, slot_h=f.slot_h + 1, residual=50.0),
        replace(s[0], day=y, lead_h=f.lead_h + 6, residual=50.0),
        replace(s[0], day=DAY - timedelta(days=366), residual=50.0),
    ]
    bad = [replace(o[0], day=y, known_at_ns=d, kind="abnormal"), replace(o[0], day=DAY, kind="abnormal"), replace(o[0], day=y, regime="W2", kind="abnormal")]
    assert mdl.predict(kind, PARAMS, f, six(), s + wrong, o + bad) == base
    assert mdl.predict(kind, PARAMS, f, six(), s[::-1], o[::-1]) == base


@pytest.mark.parametrize("kind", MODELS)
def test_refusals(kind):
    f = feats(START - 2 * H, [run(START - 5 * H, START - 3 * H)])
    assert mdl.predict(kind, PARAMS, f, six(), *past(19, f=f)) == mdl.Absent("insufficient_history")
    assert mdl.predict(kind, PARAMS, replace(f, regime="W4"), six(), *past(f=f)) == mdl.Absent("regime_not_registered")
    s, o = past(f=f)
    with pytest.raises(ValueError):
        mdl.predict(kind, PARAMS, f, six(), [*s, replace(s[0], residual=9.0)], o)


@pytest.mark.parametrize("kind", MODELS)
def test_worst_tier_of_inputs_and_history_is_reported(kind):
    f = feats(START - 2 * H, [run(START - 5 * H, START - 3 * H)])
    assert mdl.predict(kind, PARAMS, f, six(), *past(f=f)).tier == "V1"
    assert mdl.predict(kind, PARAMS, f, six(), *past(f=f, tier="V3")).tier == "V3"
    assert mdl.predict(kind, PARAMS, replace(f, tier="V3"), six(), *past(f=f)).tier == "V3"


def test_season_moves_the_estimate_only_as_far_as_its_sample_allows():
    f = feats(START - 2 * H, [run(START - 5 * H, START - 3 * H)])

    def centre(winter_days):
        s, o = past(300, residual=lambda i: 4.0 if i < winter_days else 0.0, f=f)
        dist = mdl.predict(mdl.ROLLING, PARAMS, f, six(), s, o).pmf
        return sum(k * p for k, p in dist)

    pooled = centre(0)
    few, many = centre(10), centre(45)
    assert pooled == pytest.approx(40, abs=0.05) and pooled < few < many < 44


def test_interval_narrows_with_more_history():
    """滚动估计的有效样本数以本季样本加收缩强度为上限，所以收窄得比经验基准慢。"""
    f = feats(START - 2 * H, [run(START - 5 * H, START - 3 * H)])
    for kind, ratio in ((mdl.EMPIRICAL, 0.5), (mdl.ROLLING, 0.65), (mdl.NOWCAST, 0.65)):
        w = [max(b.high - b.low for b in mdl.predict(kind, PARAMS, f, six(), *past(n, f=f)).buckets) for n in (20, 300)]
        assert w[1] < w[0] * ratio


def test_model_id_depends_on_parameters_and_history_on_samples():
    f = feats(START - 2 * H, [run(START - 5 * H, START - 3 * H)])
    a = mdl.predict(mdl.ROLLING, PARAMS, f, six(), *past(f=f))
    b = mdl.predict(mdl.ROLLING, replace(PARAMS, shrink=21), f, six(), *past(f=f))
    c = mdl.predict(mdl.ROLLING, PARAMS, f, six(), *past(61, f=f))
    assert a.model_id != b.model_id and a.model_id == c.model_id and a.history_id != c.history_id


@pytest.mark.parametrize("bad", [{"window_days": 0}, {"shrink": 0}, {"prior_sd_f": 0.0}, {"min_samples": 1}, {"regimes": ()}])
def test_bad_parameters_are_refused(bad):
    with pytest.raises(ValueError):
        replace(PARAMS, **bad)


# ---- 已知答案的合成世界 ----


@pytest.fixture(scope="module")
def scores():
    return syn.evaluate(days=760, seed=7)


def test_rolling_model_approaches_the_oracle_and_beats_the_baseline(scores):
    """世界里有季节偏差。只说明实现能找回已知结构，不说明真实天气有同样的结构。"""
    for slot in syn.SLOTS:
        r = scores[slot]
        assert r["nowcast"] <= r["rolling"] < r["empirical"]
    before = scores[-3]
    assert before["oracle"] <= before["rolling"] + 0.01
    assert before["rolling"] - before["oracle"] < (before["empirical"] - before["oracle"]) / 2


def test_forecast_probabilities_are_calibrated(scores):
    """滚动估计把剩余时段的误差与已观测到的误差当作独立，午后会失准；NOWCAST 用当前误差修正这一点。"""
    for slot in syn.SLOTS:
        for lo, hi, mean_p, freq, n in scores[slot]["reliability"]:
            if n >= 100:
                assert abs(mean_p - freq) < 4 * math.sqrt(max(freq * (1 - freq), 0.01) / n) + 0.02, (slot, lo, hi)


def test_observed_high_adds_information(scores):
    assert scores[15]["nowcast"] < scores[9]["nowcast"] < scores[-3]["nowcast"]


# ---- 当前误差 ----


def test_current_error_compares_recent_readings_with_the_same_run():
    d = START + 10 * H
    r = run(START - 5 * H, START - 3 * H, lambda t: 40.0)
    f = feats(d, [r], hourly(START, d - 3 * H, "4.4") + hourly(d - 3 * H, d, "10.0"))  # 近三小时为 50°F
    assert f.error_f == pytest.approx(10.0)
    assert feats(START - 2 * H, [r]).error_f is None


def test_nowcast_learns_how_much_of_the_current_error_persists():
    d = START + 10 * H
    f = feats(d, [run(START - 5 * H, START - 3 * H)], hourly(START, d))
    f = replace(f, error_f=5.0)
    centre = {}
    for persists in (0.0, 1.0):
        s, o = past(200, residual=lambda i: persists * (i % 7 - 3) + 10, error=lambda i: float(i % 7 - 3), excess=lambda i: -3, f=f)
        centre[persists] = sum(k * p for k, p in mdl.predict(mdl.NOWCAST, PARAMS, f, six(), s, o).pmf)
    assert centre[0.0] == pytest.approx(50, abs=0.5) and 54 < centre[1.0] < 55.5


# ---- 接口适配 ----

UNITS = {"strike_unit": "degF", "close_time_ns": END, "definition_sha256": "0" * 64, "tier": "V1", "available_at_ns": START - 400 * 24 * H}
TERMS = tuple(api.MarketTerms(ticker=t, strike_type=k, floor_strike_raw=a, cap_strike_raw=b, evidence_id=f"terms-{t}", **UNITS) for t, k, a, b in SIX)


def ask(f, terms=TERMS, day=DAY, decision=None, product=mdl.UNSPECIFIED):
    return adapter.request("synthetic", "KXSYNHIGH", "KXSYNHIGH-1", terms, NY, day, "W3", product, f, decision if isinstance(f, mdl.Absent) else f.decision_ns)


@pytest.mark.parametrize("kind", MODELS)
@pytest.mark.parametrize("where", ["before", "during", "after"])
def test_interface_gives_the_same_numbers_as_the_core(kind, where):
    d = {"before": START - 2 * H, "during": START + 12 * H, "after": END + H // 2}[where]
    f = feats(d, [run(START - 5 * H, START - 3 * H)], hourly(START, min(d, END)))
    s, o = past(f=f)
    core = mdl.predict(kind, PARAMS, f, six(), s, o)
    req = ask(f)
    out = adapter.Model(kind, PARAMS, NY, "W3", mdl.UNSPECIFIED, d, s, o).predict(req)
    out.check(req)
    assert {b.ticker: b.p for b in core.buckets} == {t: pytest.approx(out.p_yes(t)) for t in req.tickers}
    assert out.p_abnormal == core.p_abnormal and out.strata["phase"] == where and out.evidence_ids


def test_absence_becomes_an_abstention_with_its_reason():
    s, o = past()
    m = adapter.Model(mdl.ROLLING, PARAMS, NY, "W3", mdl.UNSPECIFIED, START - 2 * H, s, o)
    assert m.predict(ask(mdl.Absent("no_visible_run"), decision=START - 2 * H)) .reason == "no_visible_run"
    f = feats(START - 2 * H, [run(START - 5 * H, START - 3 * H)])
    assert m.predict(ask(f, TERMS[1:])).reason == "buckets_not_a_partition"
    assert m.predict(ask(f, tuple(replace(t, strike_unit="degC") for t in TERMS))).reason == "unit_not_supported"


def test_model_fitted_earlier_uses_only_what_was_known_then():
    f = feats(START - 2 * H, [run(START - 5 * H, START - 3 * H)])
    s, o = past(f=f)
    fit = START - 4 * H
    late = [replace(s[0], day=DAY - timedelta(days=90), known_at_ns=fit, residual=50.0)]
    a, b = (adapter.Model(mdl.ROLLING, PARAMS, NY, "W3", mdl.UNSPECIFIED, fit, x, o) for x in (s, s + late))
    assert a.predict(ask(f)) == b.predict(ask(f)) and a.card == b.card and a.card.fit_time_ns == fit
    early = adapter.Model(mdl.ROLLING, PARAMS, NY, "W3", mdl.UNSPECIFIED, f.decision_ns + 1, s, o)
    with pytest.raises(ValueError):
        early.predict(ask(f))


def test_other_station_or_regime_is_refused():
    s, o = past()
    f = feats(START - 2 * H, [run(START - 5 * H, START - 3 * H)])
    with pytest.raises(ValueError):
        adapter.Model(mdl.ROLLING, PARAMS, CHI, "W3", mdl.UNSPECIFIED, f.decision_ns, s, o).predict(ask(f))


def test_products_are_never_mixed():
    f = feats(START - 2 * H, [run(START - 5 * H, START - 3 * H)])
    s, o = past(f=f)
    hourly_run = replace(f, product="syn:syn:3600")
    with pytest.raises(ValueError):
        ask(hourly_run)  # 特征与声明的产品不符
    with pytest.raises(ValueError):
        adapter.Model(mdl.ROLLING, PARAMS, NY, "W3", mdl.UNSPECIFIED, f.decision_ns, s, o).predict(ask(hourly_run, product=hourly_run.product))
    # 误差样本按产品过滤，结算样本不依赖预报，照用
    assert mdl.predict(mdl.ROLLING, PARAMS, hourly_run, six(), s, o) == mdl.Absent("insufficient_history")
    assert adapter.Model(mdl.ROLLING, PARAMS, NY, "W3", hourly_run.product, f.decision_ns, s, o).card.training_samples == len(o)
    assert mdl.sample(hourly_run, [], label(DAY, "43")).product == hourly_run.product
    with pytest.raises(ValueError):
        adapter.Trainer(NY, "W3", hourly_run.product).fit(lessons(-3)[0], fit_time_ns=START, params=FIT, seed=0)


def test_unproven_inputs_make_request_and_model_exploratory():
    f = feats(START - 1 * H, [run(START - 5 * H, None, tier="V3")], assumed_delay_ns=4 * H)
    assert ask(f).exploratory
    s, o = past(f=f, tier="V3")
    m = adapter.Model(mdl.ROLLING, PARAMS, NY, "W3", mdl.UNSPECIFIED, f.decision_ns, s, o)
    assert m.card.exploratory
    m.predict(ask(f)).check(ask(f))
    proven = feats(START - 1 * H, [run(START - 5 * H, START - 3 * H)])
    assert not ask(proven).exploratory
    with pytest.raises(ValueError):
        m.predict(ask(proven)).check(ask(proven))


def test_unproven_label_makes_the_sample_unproven():
    f = feats(START - 2 * H, [run(START - 5 * H, START - 3 * H)])
    lab = label(DAY, "43", tier="V3")
    assert mdl.sample(f, [], lab).tier == mdl.outcome(NY, lab, []).tier == mdl.outcome(NY, lab, hourly(START, END)).tier == "V3"


FIT = {"kind": "nowcast", "window_days": "365", "shrink": "20", "prior_sd_f": "6", "min_samples": "20", "regimes": "W3", "confidence": "0.9"}


def lessons(slot, n=40, tier="V1"):
    """同一批站日的两种表示：接口的训练样本，与直接由原始事实得到的核心样本。"""
    examples, samples, outcomes = [], [], []
    for i in range(1, n + 1):
        day = DAY - timedelta(days=i)
        start, end = climate_day(NY, day)
        d = start + slot * H
        r = run(start - 5 * H, None if tier == "V3" else start - 3 * H, lambda t, i=i: 40.0 + i % 3, tier=tier)
        noon = start + 12 * H
        seen = hourly(start, noon, "4.4") + hourly(noon, end, "6.1")
        f = mdl.features(NY, day, "W3", d, [r], seen, assumed_delay_ns=2 * H)
        lab = label(day, None if i == 5 else "47.5" if i == 6 else str(43 + i % 2), scalar=i == 5)
        req = ask(f, day=day)
        labels = tuple(api.Label(t, "scalar" if lab.scalar else "no", lab.evidence_id, "V1", lab.known_at_ns) for t in sorted(req.tickers))
        examples.append(api.TrainingExample(req, labels, adapter.group_id(NY, day), adapter.targets(NY, f, seen, lab)))
        samples.append(mdl.sample(f, seen, lab))
        outcomes.append(mdl.outcome(NY, lab, seen))
    return examples, [s for s in samples if s], outcomes


@pytest.mark.parametrize("slot", [-3, 12])
def test_training_through_the_interface_equals_training_from_facts(slot):
    examples, samples, outcomes = lessons(slot)
    d = START + slot * H
    f = feats(d, [run(START - 5 * H, START - 3 * H)], hourly(START, d))
    a = adapter.Trainer(NY, "W3", mdl.UNSPECIFIED).fit(examples, fit_time_ns=d, params=FIT, seed=0)
    b = adapter.Model(mdl.NOWCAST, PARAMS, NY, "W3", mdl.UNSPECIFIED, d, samples, outcomes)
    p, q = a.predict(ask(f)), b.predict(ask(f))
    p.check(ask(f))
    assert [s.probability for s in p.states] == [s.probability for s in q.states] and p.intervals == q.intervals
    assert a.card.fit_time_ns == d and not a.card.exploratory


def test_two_decision_times_of_one_day_count_as_one_outcome():
    early, late = lessons(-3)[0], lessons(12)[0]
    d = START + 12 * H
    f = feats(d, [run(START - 5 * H, START - 3 * H)], hourly(START, d))
    fit = adapter.Trainer(NY, "W3", mdl.UNSPECIFIED).fit
    a, b = (fit(x, fit_time_ns=d, params=FIT, seed=0).predict(ask(f)) for x in (late, early + late))
    assert a.states == b.states


def test_training_refuses_a_day_mixing_normal_and_scalar_results():
    """每次请求都同样混合、同一市场又不自相矛盾时，只看各请求是否含标量支付是发现不了的。全为标量的站日照常学习。"""
    examples = lessons(-3)[0]
    fit = lambda rows: adapter.Trainer(NY, "W3", mdl.UNSPECIFIED).fit(rows, fit_time_ns=START, params=FIT, seed=0)  # noqa: E731
    i = next(i for i, e in enumerate(examples) if e.labels[0].result == "scalar")
    fit(examples)
    first, *rest = examples[i].labels
    examples[i] = replace(examples[i], labels=(replace(first, result="no"), *rest))
    with pytest.raises(ValueError, match="结算情况不一致"):
        fit(examples)


def test_training_refuses_foreign_samples_and_unknown_parameters():
    examples = lessons(-3, n=1)[0]
    with pytest.raises(ValueError):
        adapter.Trainer(CHI, "W3", mdl.UNSPECIFIED).fit(examples, fit_time_ns=START, params=FIT, seed=0)
    for bad in ({**FIT, "extra": "1"}, {k: v for k, v in FIT.items() if k != "shrink"}, {**FIT, "kind": "other"}):
        with pytest.raises(ValueError):
            adapter.Trainer(NY, "W3", mdl.UNSPECIFIED).fit(examples, fit_time_ns=START, params=bad, seed=0)


def test_training_on_unproven_runs_marks_the_model_exploratory():
    m = adapter.Trainer(NY, "W3", mdl.UNSPECIFIED).fit(lessons(-3, tier="V3")[0], fit_time_ns=START - 3 * H, params=FIT, seed=0)
    assert m.card.exploratory


def test_decisions_after_the_day_train_alone_and_together_with_earlier_ones():
    """日后决策时全天观测已在特征里，不能再作为训练目标，但仍是结算差的依据。"""
    late, early = lessons(25)[0], lessons(12)[0]
    assert all(t.name == "final_value" for x in late for t in x.targets)
    d = START + 25 * H
    f = feats(d, [], hourly(START, END))
    fit = adapter.Trainer(NY, "W3", mdl.UNSPECIFIED).fit
    a, b, c = (fit(x, fit_time_ns=d, params=FIT, seed=0).predict(ask(f)) for x in (late, early + late, late + early))
    assert a.states == b.states == c.states


# ---- 审核反例 ----


def test_g5_wx_01_later_targets_do_not_change_an_earlier_fit():
    """标签已知、数值目标晚到：追加晚到目标前后，训练样本、模型摘要与预测都不变；拟合晚于该时刻才生效。"""
    for slot in (-3, 12):
        examples = lessons(slot)[0]
        d = START + slot * H
        f = feats(d, [run(START - 5 * H, START - 3 * H)], hourly(START, d))
        fit = d - 1
        for late in ("final_value", "rest_high_f", "day_floor_f"):
            without = [replace(x, targets=tuple(t for t in x.targets if t.name != late)) if i < 8 else x for i, x in enumerate(examples)]
            delayed = [replace(x, targets=tuple(replace(t, available_at_ns=fit) if t.name == late else t for t in x.targets)) if i < 8 else x for i, x in enumerate(examples)]
            a, b, c = (adapter.Trainer(NY, "W3", mdl.UNSPECIFIED).fit(x, fit_time_ns=t, params=FIT, seed=0) for x, t in ((without, fit), (delayed, fit), (delayed, d)))
            assert a.card == b.card and a.predict(ask(f)) == b.predict(ask(f))
            if any(t.name == late for x in examples[:8] for t in x.targets):
                assert c.card.training_digest != b.card.training_digest


def test_g5_wx_01_sample_waits_for_every_fact_it_depends_on():
    x = lessons(12, n=1)[0][0]
    at = {"final_value": START - 9 * H, "rest_high_f": START - 8 * H, "day_floor_f": START - 7 * H}
    x = replace(x, targets=tuple(replace(t, available_at_ns=at[t.name]) for t in x.targets), labels=tuple(replace(y, available_at_ns=START - 10 * H) for y in x.labels))
    counts = [adapter.Trainer(NY, "W3", mdl.UNSPECIFIED).fit([x], fit_time_ns=START - h * H + 1, params=FIT, seed=0)._outcomes for h in (10, 9, 8, 7)]
    assert [(o[0].kind, o[0].excess is None) for o in counts] == [("text", True), ("whole", True), ("whole", True), ("whole", False)]
    samples = [adapter.Trainer(NY, "W3", mdl.UNSPECIFIED).fit([x], fit_time_ns=START - h * H + 1, params=FIT, seed=0)._samples for h in (10, 9, 8, 7)]
    assert [len(s) for s in samples] == [0, 0, 1, 1]
    assert adapter.Trainer(NY, "W3", mdl.UNSPECIFIED).fit([x], fit_time_ns=START - 10 * H, params=FIT, seed=0).card.training_samples == 0


def test_g5_wx_01_worst_evidence_tier_reaches_the_model():
    for name in ("final_value", "rest_high_f", "day_floor_f"):
        x = lessons(12, n=1)[0][0]
        x = replace(x, targets=tuple(replace(t, tier="V3", assumed_at_ns=t.available_at_ns, available_at_ns=None) if t.name == name else t for t in x.targets))
        assert adapter.Trainer(NY, "W3", mdl.UNSPECIFIED).fit([x], fit_time_ns=START + 11 * H, params=FIT, seed=0).card.exploratory


def test_g5_wx_07_opposite_results_for_one_market_are_refused():
    a, b = lessons(-3, n=1)[0][0], lessons(12, n=1)[0][0]
    c = replace(b, labels=(replace(b.labels[0], result="yes"), *b.labels[1:]))
    fit = adapter.Trainer(NY, "W3", mdl.UNSPECIFIED).fit
    fit([a, b], fit_time_ns=START + 11 * H, params=FIT, seed=0)
    for rows in ([a, c], [c, a]):
        with pytest.raises(ValueError):
            fit(rows, fit_time_ns=START + 11 * H, params=FIT, seed=0)


def test_conflicting_facts_of_one_day_are_refused():
    a, b = lessons(-3, n=1)[0][0], lessons(12, n=1)[0][0]
    for name in ("final_value", "day_floor_f"):
        c = replace(b, targets=tuple(replace(t, value_raw="60") if t.name == name else t for t in b.targets))
        with pytest.raises(ValueError):
            adapter.Trainer(NY, "W3", mdl.UNSPECIFIED).fit([a, c], fit_time_ns=START + 11 * H, params=FIT, seed=0)
    with pytest.raises(ValueError):
        adapter.Trainer(NY, "W3", mdl.UNSPECIFIED).fit([replace(a, group_id="other")], fit_time_ns=START + 11 * H, params=FIT, seed=0)


def test_g5_wx_02_newest_revision_is_chosen_before_judging_conflict():
    d = START + 10 * H
    r, seen = run(START - 5 * H, START - 3 * H), hourly(START, d)
    at = seen[3].observed_at_ns
    others = seen[:3] + seen[4:]
    versions = [obs(at, "10.0", available=d - 100), obs(at, "20.0", available=d - 100), obs(at, "30.0", available=d - 50)]
    for order in itertools.permutations(versions):
        rows = [*order, *others]
        early = [x for x in rows if x.available_at_ns <= d - 75]
        assert mdl.features(NY, DAY, "W3", d - 75, [r], rows) == mdl.Absent("observation_conflict") == mdl.features(NY, DAY, "W3", d - 75, [r], early)
        assert mdl.features(NY, DAY, "W3", d - 50, [r], rows).floor == 86


def test_run_revisions_follow_the_same_rule():
    init = START - 5 * H
    versions = [run(init, START - 3 * H, lambda t: 40.0, name="a"), run(init, START - 3 * H, lambda t: 50.0, name="a"), run(init, START - 2 * H, lambda t: 60.0, name="a")]
    for order in itertools.permutations(versions):
        assert feats(START - 2 * H - 1, order) == mdl.Absent("forecast_conflict")
        assert feats(START - 2 * H, order).rest_f == 60


def test_absence_carries_the_visible_evidence_it_rests_on():
    d = START - 2 * H
    short = run(START - 5 * H, START - 3 * H, hours=24, name="short")
    req = ask(feats(d, [short]), decision=d)
    assert req.features[0].evidence_ids == ("short",) and req.features[0].available_at_ns == START - 3 * H
    s, o = past()
    out = adapter.Model(mdl.ROLLING, PARAMS, NY, "W3", mdl.UNSPECIFIED, d, s, o).predict(req)
    out.check(req)
    assert out.evidence_ids == ("short",)
    assert ask(feats(d, []), decision=d).features[0].evidence_ids == ()


def test_unproven_contract_terms_make_the_request_exploratory():
    f = feats(START - 2 * H, [run(START - 5 * H, START - 3 * H)])
    assert ask(f, tuple(replace(t, tier="V3", available_at_ns=None, assumed_at_ns=START - 5 * H) for t in TERMS)).exploratory


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 1.0, True])
def test_only_integer_nanoseconds_are_accepted(bad):
    """NaN 与任何时刻比较都为假，会绕过“晚于决策时刻”的检查。"""
    r = run(START - 5 * H, START - 3 * H)
    with pytest.raises(ValueError):
        replace(r, available_at_ns=bad)
    with pytest.raises(ValueError):
        obs(START, available=bad)
    with pytest.raises(ValueError):
        label(DAY, "43", known=bad)
    with pytest.raises(ValueError):
        feats(bad, [r])
    s, o = past()
    for x in (s[0], o[0]):
        with pytest.raises(ValueError):
            replace(x, known_at_ns=bad)
    with pytest.raises(ValueError):
        mdl.predict(mdl.ROLLING, PARAMS, feats(START - 2 * H, [r]), six(), s, o, bad)


def test_forecast_values_must_be_finite():
    with pytest.raises(ValueError):
        run(START - 5 * H, START - 3 * H, lambda t: float("nan"))


def test_g5_wx_03_label_before_the_day_ends_never_reads_later_observations():
    """标签早于日终时，标签之后才可见的观测不得进入样本或模型。"""
    d = START + 6 * H
    early = label(DAY, "42", known=START + 20 * H)
    seen = hourly(START, END)
    visible = [o for o in seen if o.available_at_ns <= early.known_at_ns]
    f = feats(d, [run(START - 5 * H, START - 3 * H)], seen)
    assert mdl.outcome(NY, early, seen) == mdl.outcome(NY, early, visible)
    assert mdl.outcome(NY, early, seen).excess is None
    assert mdl.sample(f, seen, early) == mdl.sample(f, visible, early) is None
    assert adapter.targets(NY, f, seen, early) == adapter.targets(NY, f, visible, early)
    fit = early.known_at_ns + 1
    cards = [adapter.Model(mdl.NOWCAST, PARAMS, NY, "W3", mdl.UNSPECIFIED, fit, [], [mdl.outcome(NY, early, o)]).card for o in (seen, visible)]
    assert cards[0] == cards[1]


def test_g5_wx_03_label_at_the_end_of_the_day_uses_only_what_is_visible():
    seen = hourly(START, END)
    late = [*seen[:-1], replace(seen[-1], available_at_ns=END + H)]
    assert mdl.outcome(NY, label(DAY, "42", known=END), seen).excess == 2
    assert mdl.outcome(NY, label(DAY, "42", known=END), late) == mdl.outcome(NY, label(DAY, "42", known=END), late[:-1])
