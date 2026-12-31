"""由可见性查询与合约定义取得模型输入。"""

import inspect
from dataclasses import replace
from datetime import date

import pytest

from kqr.catalog.rules import climate_window
from kqr.catalog.types import Contract, ContractDefinition, DailyHighRule, PriceRange
from kqr.core.visibility import Answer
from kqr.external.types import ForecastRun, ForecastValue, StationObservation, WeatherQuery
from kqr.models.weather_high import facts
from kqr.models.weather_high import model as mdl
from kqr.models.weather_high.day import STATIONS, climate_day

NY, H, DAY = STATIONS["KNYC"], 3600 * 10**9, date(2030, 1, 15)
START, END = climate_day(NY, DAY)


def forecast(init, kelvin="280.15"):
    values = tuple(ForecastValue(init + h * H, kelvin, "K") for h in range(0, 37, 3))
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
    f = facts.features(q, "synthetic", NY, DAY, "W3", d, min_tier="V1")
    assert (f.floor, f.tier) == (40, "V1") and f.rest_f == pytest.approx(44.6)
    assert {s.name: s.evidence_ids for s in f.sources}["rest_f"] == ("run-1",)
    assert set(q.asked) == {("synthetic", "KNYC", d, "V1")}


def test_conflict_in_the_newest_run_does_not_fall_back_to_an_older_one():
    old, new = START - 11 * H, START - 5 * H
    q = Query([(old, Answer(forecast(old), None, "a", old + H, "V1")), (new, Answer(None, "conflict", "b", new + H, "V1", related_evidence=("c",)))], [])
    out = facts.features(q, "synthetic", NY, DAY, "W3", START - H)
    assert out == mdl.Absent("forecast_conflict") and out.source.evidence_ids == ("b", "c")


def test_conflicting_reading_counts_as_a_gap():
    d, init = START + 10 * H, START - 5 * H
    seen = [reading(t) for t in range(START + H // 2, d, H)]
    seen[4] = (seen[4][0], Answer(None, "conflict", "x", d - 1, "V1"))
    q = Query([(init, Answer(forecast(init), None, "run-1", init + 2 * H, "V1"))], seen)
    assert facts.features(q, "synthetic", NY, DAY, "W3", d) == mdl.Absent("observation_gap")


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


def test_coarser_runs_can_be_refused_so_that_steps_are_not_mixed():
    init = START - 5 * H
    q = Query([(init, Answer(forecast(init), None, "run-1", init + 2 * H, "V1"))], [])
    assert facts.features(q, "synthetic", NY, DAY, "W3", START - H, max_step_ns=H) == mdl.Absent("run_does_not_cover_day")


@pytest.mark.parametrize("station", STATIONS.values(), ids=STATIONS)
@pytest.mark.parametrize("day", ["2030-01-15", "2030-03-10", "2030-07-15", "2030-11-03"])
def test_day_bounds_agree_with_the_contract_rule(station, day):
    rule = replace(RULE, station=station.code, standard_utc_offset_s=station.standard_offset_h * 3600)
    assert climate_window(rule, day) == climate_day(station, date.fromisoformat(day))


@pytest.mark.parametrize("name", ["forecasts_as_of", "observations_as_of"])
def test_query_signature_matches_the_upstream_type(name):
    """模型层不能导入上游类型，因此在这里核对签名没有分叉。"""
    assert inspect.signature(getattr(facts.WeatherQuery, name)) == inspect.signature(getattr(WeatherQuery, name))
