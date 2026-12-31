"""由可见性查询与合约定义取得模型输入。"""

import inspect
from dataclasses import replace
from datetime import date

import pytest

from kqr.catalog.rules import climate_window
from kqr.catalog.settlements import Settlement
from kqr.catalog.types import AverageRule, Contract, ContractDefinition, DailyHighRule, PriceRange
from kqr.core.visibility import Answer, Fact, FactTable
from kqr.external.types import ForecastRun, ForecastValue, StationObservation, WeatherQuery
from kqr.models.weather_high import facts
from kqr.models.weather_high import model as mdl
from kqr.models.weather_high.day import STATIONS, climate_day

NY, H, DAY = STATIONS["KNYC"], 3600 * 10**9, date(2030, 1, 15)
START, END = climate_day(NY, DAY)


SYN = facts.Product("syn", "syn", "v1", 0, None, ("0", "0"), 3 * H, 36 * H)


def forecast(init, kelvin="280.15", step=3):
    values = tuple(ForecastValue(init + h * H, kelvin, "K") for h in range(0, 37, step))
    return ForecastRun("KNYC", "syn", "syn", str(init), init, "0" * 64, ("0", "0"), values)


def reading(at, c="4.4"):
    return at, Answer(StationObservation("KNYC", at, c, "v"), None, f"o{at}", at + 1, "V1")


class Query:
    def __init__(self, runs, readings):
        self.runs, self.readings, self.asked = tuple(runs), tuple(readings), []

    def forecasts_as_of(self, environment, station, decision_time_ns, *, since_ns=None, min_tier="V2"):
        self.asked.append((environment, station, decision_time_ns, min_tier))
        return self.runs

    def observations_as_of(self, environment, station, start_ns, end_ns, decision_time_ns, *, min_tier="V2"):
        self.asked.append((environment, station, decision_time_ns, min_tier))
        return tuple(r for r in self.readings if start_ns <= r[0] < end_ns)


def test_visible_facts_become_features():
    d, init = START + 10 * H, START - 5 * H
    q = Query([(init, Answer(forecast(init), None, "run-1", init + 2 * H, "V1"))], [reading(t) for t in range(START + H // 2, d, H)])
    f = facts.features(q, "synthetic", NY, DAY, "W3", d, SYN, min_tier="V1")
    assert (f.floor, f.tier) == (40, "V1") and f.rest_f == pytest.approx(44.6)
    assert {s.name: s.evidence_ids for s in f.sources}["rest_f"] == ("run-1",)
    assert set(q.asked) == {("synthetic", "KNYC", d, "V1")}


def test_conflict_in_the_newest_run_does_not_fall_back_to_an_older_one():
    old, new = START - 11 * H, START - 5 * H
    q = Query([(old, Answer(forecast(old), None, "a", old + H, "V1")), (new, Answer(None, "conflict", "b", new + H, "V1", related_evidence=("c",)))], [])
    out = facts.features(q, "synthetic", NY, DAY, "W3", START - H, SYN)
    assert out == mdl.Absent("forecast_conflict") and out.source.evidence_ids == ("b", "c")


def test_conflicting_reading_counts_as_a_gap():
    d, init = START + 10 * H, START - 5 * H
    seen = [reading(t) for t in range(START + H // 2, d, H)]
    seen[4] = (seen[4][0], Answer(None, "conflict", "x", d - 1, "V1"))
    q = Query([(init, Answer(forecast(init), None, "run-1", init + 2 * H, "V1"))], seen)
    assert facts.features(q, "synthetic", NY, DAY, "W3", d, SYN) == mdl.Absent("observation_gap")


RULE = DailyHighRule("m", "W3", "CLINYC", "KNYC", -5 * 3600, "degF", "assumed_local_standard", "inferred", "TWC")


def contract(ticker, kind, floor, cap, **rule):
    d = ContractDefinition(ticker + "0" * 60, "synthetic", ticker, "E-1", "S", 0, "binary", kind, "known", floor, cap, "degF", START, END, True, END, 1,
                           (PriceRange(100, 9900, 100),), 100, "fee", "t", "u", "s")  # fmt: skip
    return Contract(d, kind, "binary_1usd", replace(RULE, **rule), "2030-01-15")


def event(*contracts):
    return facts.event([Answer(c, None, f"seen-{c.definition.ticker}", START - 9 * H, "V1") for c in contracts])


PAIR = (contract("A", "less", None, "44"), contract("B", "greater", "43", None))


def test_contracts_give_station_day_regime_and_terms():
    e = event(*PAIR)
    assert [(m.evidence_id, m.tier, m.available_at_ns) for m in e.markets] == [("seen-A", "V1", START - 9 * H), ("seen-B", "V1", START - 9 * H)]
    assert (e.station, e.day, e.regime, e.series_ticker, e.event_ticker) == (NY, DAY, "W3", "S", "E-1")
    assert [(m.ticker, m.floor_strike_raw, m.cap_strike_raw, m.close_time_ns) for m in e.markets] == [("A", None, "44", END), ("B", "43", None, END)]


@pytest.mark.parametrize(
    "other",
    [
        contract("B", "greater", "43", None, regime="W2"),
        contract("B", "greater", "43", None, station="KMDW"),
        contract("B", "greater", "43", None, standard_utc_offset_s=-6 * 3600),
        contract("B", "greater", "43", None, unit="degC"),
        contract("B", "greater", "43", None, day_boundary="civil"),
        replace(PAIR[1], market_day="2030-01-16"),
        replace(PAIR[1], market_day=None),
        replace(PAIR[1], comparison="greater_or_equal"),
        replace(PAIR[1], definition=replace(PAIR[1].definition, strike_status="pending")),
        replace(PAIR[1], definition=replace(PAIR[1].definition, event_ticker="E-2")),
    ],
)
def test_mapping_the_model_does_not_support_is_refused(other):
    with pytest.raises(facts.Unsupported):
        event(PAIR[0], other)


def test_a_contract_without_an_approved_mapping_blocks_the_event():
    ok = Answer(PAIR[0], None, "a", START, "V1")
    with pytest.raises(facts.Unsupported):
        facts.event([ok, Answer(None, "needs_mapping", "b", START, "V1")])
    with pytest.raises(facts.Unsupported):
        facts.event([])


@pytest.mark.parametrize(
    "run",
    [
        replace(forecast(START - 5 * H), source="other"),
        replace(forecast(START - 5 * H), model="other"),
        forecast(START - 5 * H, step=1),
        forecast(START - 5 * H, step=6),
        replace(forecast(START - 5 * H), values=forecast(START - 5 * H, step=1).values[:4] + forecast(START - 5 * H).values[2:]),  # 前密后疏
        replace(forecast(START - 5 * H), values=forecast(START - 5 * H).values[:1]),  # 只有一点，看不出步长
        replace(forecast(START - 5 * H), grid_point=("0", "0.25")),
        replace(forecast(START - 5 * H), values=forecast(START - 5 * H).values[:-1]),  # 时效覆盖较短
        replace(forecast(START - 5 * H), values=forecast(START - 5 * H).values[1:]),  # 不从初始化时刻开始
    ],
    ids=["source", "model", "finer", "coarser", "mixed", "single", "grid", "shorter", "late_start"],
)
def test_runs_of_another_product_or_step_are_refused(run):
    init = START - 5 * H
    q = Query([(init, Answer(run, None, "run-1", init + 2 * H, "V1"))], [])
    out = facts.features(q, "synthetic", NY, DAY, "W3", START - H, SYN)
    assert out == mdl.Absent("product_mismatch") and out.source.evidence_ids == ("run-1",)


def test_features_carry_the_declared_product_in_every_phase():
    init = START - 5 * H
    q = Query([(init, Answer(forecast(init), None, "run-1", init + 2 * H, "V1"))], [reading(t) for t in range(START + H // 2, END, H)])
    q.observations_as_of = lambda env, st, a, b, t, *, min_tier="V2": tuple(r for r in q.readings if a <= r[0] < min(b, t))
    got = [facts.features(q, "synthetic", NY, DAY, "W3", d, SYN) for d in (START - H, START + 10 * H, END + H)]
    assert [(f.phase, f.product) for f in got] == [(p, SYN.key) for p in ("before", "during", "after")]


def test_g5_wx_09_the_key_tells_registered_versions_apart():
    others = [replace(SYN, version="v2"), replace(SYN, first_init_ns=1), replace(SYN, grid_point=("0", "1")), replace(SYN, step_ns=H), replace(SYN, last_lead_ns=48 * H)]
    assert len({p.key for p in [SYN, *others]}) == 6
    assert replace(SYN, until_init_ns=END).key == SYN.key  # 事后登记停用时刻，不使已有样本失效


def test_g5_wx_09_runs_of_two_versions_are_never_mixed():
    """两版同名、同步长、同网格，只有登记的起止时刻能分开。"""
    change, d = START - 8 * H, START - H
    old, new = replace(SYN, until_init_ns=change), replace(SYN, version="v2", first_init_ns=change)
    rows = [fact(START - 11 * H), fact(START - 5 * H)]
    ask = lambda rows, p: facts.features(Table(rows), "synthetic", NY, DAY, "W3", d, p)  # noqa: E731
    assert ask(rows, new).run_id == str(START - 5 * H)  # 旧版批次不计
    assert ask(rows, old) == mdl.Absent("product_mismatch")  # 旧版已停用，不退回旧版批次
    assert ask(rows[:1], new) == mdl.Absent("no_visible_run") and ask(rows[:1], old).run_id == str(START - 11 * H)


def test_g5_wx_10_a_long_outage_reads_no_more_than_the_outage_needs():
    ancient = [fact(START - h * H) for h in range(24 * 10, 24 * 300, 6)]  # 停了约十天
    q = Table(ancient)
    out = facts.features(q, "synthetic", NY, DAY, "W3", START - H, SYN)
    assert out == mdl.Absent("run_too_old") and out.source.evidence_ids == (ancient[0].evidence_id,)
    assert max(q.read) < 50 and len(q.read) < 8
    none = Table([])
    assert facts.features(none, "synthetic", NY, DAY, "W3", START - H, SYN) == mdl.Absent("no_visible_run") and len(none.read) < 20


SHAPE = (0, None, ("0", "0"))


@pytest.mark.parametrize(
    "bad",
    [("", "m", "v", *SHAPE, H, H), ("a/b", "m", "v", *SHAPE, H, H), ("a", "m:n", "v", *SHAPE, H, H), ("a", "m", "", *SHAPE, H, H), ("a", "m", "v", *SHAPE, 0, H), ("a", "m", "v", *SHAPE, 1.0, H),
     ("a", "m", "v", *SHAPE, 2 * H, 3 * H), ("a", "m", "v", *SHAPE, H, 0), ("a", "m", "v", -1, None, ("0", "0"), H, H), ("a", "m", "v", 5, 5, ("0", "0"), H, H)],
)  # fmt: skip
def test_a_product_needs_a_name_that_cannot_be_confused(bad):
    with pytest.raises((ValueError, TypeError)):
        facts.Product(*bad)


@pytest.mark.parametrize("station", STATIONS.values(), ids=STATIONS)
@pytest.mark.parametrize("day", ["2030-01-15", "2030-03-10", "2030-07-15", "2030-11-03"])
def test_day_bounds_agree_with_the_contract_rule(station, day):
    rule = replace(RULE, station=station.code, standard_utc_offset_s=station.standard_offset_h * 3600)
    assert climate_window(rule, day) == climate_day(station, date.fromisoformat(day))


@pytest.mark.parametrize("name", ["forecasts_as_of", "observations_as_of"])
def test_query_signature_matches_the_upstream_type(name):
    """模型层不能导入上游类型，因此在这里核对签名没有分叉。"""
    assert inspect.signature(getattr(facts.WeatherQuery, name)) == inspect.signature(getattr(WeatherQuery, name))


def test_g5_wx_04_answers_must_match_the_requested_station_and_time():
    d, init = START + 10 * H, START - 5 * H
    run, seen = forecast(init), [reading(t) for t in range(START + H // 2, d, H)]

    def ask(value=run, key=init, readings=seen):
        q = Query([], readings)
        q.runs = ((key, Answer(value, None, "run-1", init + 2 * H, "V1")),)
        return facts.features(q, "synthetic", NY, DAY, "W3", d, SYN)

    def swapped(**kw):
        at, a = seen[4]
        return [*seen[:4], (at, replace(a, value=replace(a.value, **kw))), *seen[5:]]

    assert isinstance(ask(), mdl.Features)
    refused = [
        ask(replace(run, station="KMDW")),
        ask(replace(run, initialized_at_ns=init - 6 * H)),
        ask(key=init + H),
        ask(readings=swapped(station="KMDW")),
        ask(readings=swapped(observed_at_ns=START - H)),
        ask(readings=swapped(observed_at_ns=seen[4][0] + 1)),
    ]
    assert refused == [mdl.Absent("facts_mismatch")] * 6
    assert [x.source.evidence_ids for x in refused] == [("run-1",)] * 3 + [(seen[4][1].evidence_id,)] * 3


def test_g5_wx_04_an_older_mismatched_run_is_not_ignored():
    old, new = START - 11 * H, START - 5 * H
    q = Query([(old, Answer(replace(forecast(old), station="KMDW"), None, "a", old + H, "V1")), (new, Answer(forecast(new), None, "b", new + H, "V1"))], [])
    assert facts.features(q, "synthetic", NY, DAY, "W3", START - H, SYN) == mdl.Absent("facts_mismatch")


def test_g5_wx_04_readings_outside_the_requested_range_are_refused():
    d, init = START + 10 * H, START - 5 * H
    q = Query([(init, Answer(forecast(init), None, "run-1", init + 2 * H, "V1"))], [])
    q.observations_as_of = lambda *a, **k: (reading(START - 5 * H),)
    assert facts.features(q, "synthetic", NY, DAY, "W3", d, SYN) == mdl.Absent("facts_mismatch")


def test_g5_wx_05_other_kinds_of_rule_are_unsupported():
    average = AverageRule("m", "B1", "BRTI", 60, 2, "unverified", "unverified", "no", "CF")
    with pytest.raises(facts.Unsupported):
        event(replace(PAIR[0], rule=average, market_day=None))
    with pytest.raises(facts.Unsupported):
        event(PAIR[0], replace(PAIR[1], rule=average, market_day=None))


class Table:
    """以真实事实表作查询，记下每次读出的批次数。"""

    def __init__(self, rows, readings=()):
        self._t, self.read = FactTable(rows), []
        self.observations_as_of = Query([], readings).observations_as_of

    def forecasts_as_of(self, environment, station, decision_time_ns, *, since_ns=None, min_tier="V2"):
        out = self._t.each_as_of((environment, "forecast", station), decision_time_ns, since=since_ns, min_tier=min_tier)
        self.read.append(len(out))
        return out


def fact(init, run=None, name=None, late=2 * H):
    return Fact(("synthetic", "forecast", "KNYC"), (init, 0), run or forecast(init), name or f"r{init}", init + late, "V1", init)


def test_g5_wx_06_only_recent_runs_are_read_and_nothing_else_changes():
    """长历史与只留有效窗口的短历史，特征、放弃原因与证据都相同。"""
    recent = [fact(START - h * H) for h in (5, 11, 17)]
    ancient = [fact(START - h * H) for h in range(53, 24 * 300, 6)]
    d = START - H
    wrong = replace(forecast(START - 11 * H), station="KMDW")
    clash = [fact(START - 5 * H, forecast(START - 5 * H, "290.15"), "other")]
    for rows, reason in [(recent, None), (recent + clash, "forecast_conflict"), ([recent[0], fact(START - 11 * H, wrong)], "facts_mismatch")]:
        long, short = Table(ancient + rows), Table(rows)
        a, b = (facts.features(q, "synthetic", NY, DAY, "W3", d, SYN) for q in (long, short))
        assert a == b and getattr(a, "reason", None) == reason and long.read == short.read
        assert (a.sources, max(long.read)) == (b.sources, 3) if reason is None else a.source == b.source


def test_g5_wx_06_without_a_recent_run_the_full_history_still_gives_the_reason():
    d = START - H
    old = [fact(START - h * H) for h in (30, 36)]
    out = facts.features(Table(old), "synthetic", NY, DAY, "W3", d, SYN)
    assert out == mdl.Absent("run_too_old") and out.source.evidence_ids == (old[0].evidence_id,)
    clash = fact(START - 30 * H, forecast(START - 30 * H, "290.15"), "other")
    assert facts.features(Table([*old, clash]), "synthetic", NY, DAY, "W3", d, SYN) == mdl.Absent("forecast_conflict")
    wrong = fact(START - 36 * H, replace(forecast(START - 36 * H), station="KMDW"))
    assert facts.features(Table([old[0], wrong]), "synthetic", NY, DAY, "W3", d, SYN) == mdl.Absent("facts_mismatch")
    assert facts.features(Table([]), "synthetic", NY, DAY, "W3", d, SYN) == mdl.Absent("no_visible_run")


def test_g5_wx_06_an_abnormal_run_too_old_to_be_used_does_not_block_forever():
    edge, d = START - 25 * H, START - H  # 恰为 24 小时，仍在窗口内
    bad = lambda init: fact(init, replace(forecast(init), station="KMDW"))  # noqa: E731
    new = fact(START - 5 * H)
    assert facts.features(Table([bad(edge), new]), "synthetic", NY, DAY, "W3", d, SYN) == mdl.Absent("facts_mismatch")
    assert facts.features(Table([bad(edge - 1), new]), "synthetic", NY, DAY, "W3", d, SYN).run_id == str(START - 5 * H)


# ---- 标签 ----

KNOWN = END + 10 * H


def settled(ticker, result, final="43", at=KNOWN, tier="V1", **kw):
    at, settled_at = (None, at) if tier == "V3" else (at, at - H)
    row = Settlement("synthetic", ticker, "E-1", 0, result, {"yes": 10000, "no": 0}.get(result), final, settled_at, settled_at, f"s-{ticker}", at, tier)
    return replace(row, **kw)


def test_label_needs_every_market_and_takes_the_latest_time():
    e = event(*PAIR)
    out = facts.label(e, [settled("A", "yes"), settled("B", "no", at=KNOWN + 5)])
    assert (out.day.day, out.day.value, out.day.kind, out.day.known_at_ns, out.day.tier, out.day.regime) == (DAY, "43", "whole", KNOWN + 5, "V1", "W3")
    assert [(m.ticker, m.result, m.evidence_id, m.available_at_ns) for m in out.markets] == [("A", "yes", "s-A", KNOWN), ("B", "no", "s-B", KNOWN + 5)]


@pytest.mark.parametrize(
    ("rows", "reason"),
    [
        ([settled("A", "yes")], "label_incomplete"),
        ([settled("A", "yes"), None], "label_incomplete"),
        ([settled("A", "yes"), settled("B", None)], "label_incomplete"),
        ([settled("A", "yes"), settled("B", "no", reason="withdrawn")], "label_withdrawn"),
        ([settled("A", "yes"), settled("B", "no", reason="conflict")], "label_conflict"),
        ([settled("A", "yes"), settled("B", "no", final="44")], "label_inconsistent"),
        ([settled("A", "no"), settled("B", "yes")], "label_inconsistent"),  # 43 应令 A 为 YES
        ([settled("A", "yes"), settled("B", "yes", final=None)], "label_inconsistent"),
    ],
)
def test_unusable_labels_are_refused_with_a_reason(rows, reason):
    assert facts.label(event(*PAIR), rows) == mdl.Absent(reason)


def test_foreign_settlements_are_a_programming_error():
    e = event(*PAIR)
    for bad in (settled("C", "no"), settled("B", "no", environment="prod"), settled("B", "no", event_ticker="E-2")):
        with pytest.raises(ValueError):
            facts.label(e, [settled("A", "yes"), bad])


@pytest.mark.parametrize("flip", [False, True])
def test_g5_wx_07_repeated_labels_are_never_overwritten_by_order(flip):
    e, good = event(*PAIR), [settled("A", "yes"), settled("B", "no")]

    def ask(extra):
        rows = [*good, extra]
        return facts.label(e, rows[::-1] if flip else rows)

    assert ask(settled("B", "no")) == facts.label(e, good)  # 完全相同的重复不影响结果
    for other in (
        settled("B", "yes"),
        settled("B", "no", final="44"),
        settled("B", "no", at=KNOWN + 1),
        settled("B", "no", evidence_id="s2"),
        settled("B", "no", revision=1),
        settled("B", None, final=None, reason="withdrawn"),
        settled("B", None, final=None, reason="conflict"),
    ):
        assert ask(other) == mdl.Absent("label_conflict")
    for foreign in (settled("B", "no", environment="prod"), settled("B", "no", event_ticker="E-2"), settled("C", "no")):
        with pytest.raises(ValueError):
            ask(foreign)


@pytest.mark.parametrize("flip", [False, True])
def test_g5_wx_07_the_reason_does_not_depend_on_order(flip):
    rows = [settled("A", None, reason="withdrawn"), settled("B", None, reason="conflict")]
    assert facts.label(event(*PAIR), rows[::-1] if flip else rows) == mdl.Absent("label_withdrawn")


def test_g5_wx_07_a_market_listed_twice_blocks_the_event():
    for twice in (PAIR[1], replace(PAIR[1], definition=replace(PAIR[1].definition, definition_sha256="f" * 64))):
        with pytest.raises(facts.Unsupported):
            event(*PAIR, twice)


def test_scalar_payment_and_missing_final_value_are_kept():
    e = event(*PAIR)
    assert facts.label(e, [settled("A", "scalar", final=None), settled("B", "scalar", final=None)]).day.kind == "abnormal"
    assert facts.label(e, [settled("A", "yes", final=None), settled("B", "no", final=None)]).day.kind == "text"
    assert facts.label(e, [settled("A", "yes", final=None), settled("B", "no")]).day.value == "43"


def test_backfilled_settlement_is_exploratory():
    out = facts.label(event(*PAIR), [settled("A", "yes"), settled("B", "no", tier="V3")])
    assert out.day.tier == "V3" and out.day.known_at_ns == KNOWN
    assert (out.markets[1].available_at_ns, out.markets[1].assumed_at_ns) == (None, KNOWN)
    assert facts.label(event(*PAIR), [settled("A", "yes"), settled("B", "no", tier="V3", settled_at_ns=None)]) == mdl.Absent("label_time_unknown")
