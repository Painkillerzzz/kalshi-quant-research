"""由可见性查询与合约定义取得模型输入。

models 只依赖 core，所以这里不导入上游类型：合约为 kqr.catalog.types.Contract，天气查询为 kqr.external.types.WeatherQuery，
字段是否相符由测试用真实类型核对。
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Protocol

from kqr.core.visibility import Answer
from kqr.models.interface import MarketTerms
from kqr.models.weather_high import model as core
from kqr.models.weather_high.day import STATIONS, Station, civil_day, climate_day
from kqr.models.weather_high.inputs import Obs, Run, to_f


class WeatherQuery(Protocol):
    def forecasts_as_of(self, environment: str, station: str, decision_time_ns: int, *, since_ns: int | None = None, min_tier: str = "V2") -> tuple[tuple[int, Answer], ...]: ...

    def observations_as_of(self, environment: str, station: str, start_ns: int, end_ns: int, decision_time_ns: int, *, min_tier: str = "V2") -> tuple[tuple[int, Answer], ...]: ...


RULE_FIELDS = ("station", "standard_utc_offset_s", "unit", "day_boundary", "regime")  # 日最高温规则特有的结构


class Unsupported(ValueError):
    """合约映射超出模型的假设。"""


@dataclass(frozen=True)
class Event:
    environment: str
    series_ticker: str
    event_ticker: str
    station: Station
    day: date
    regime: str
    markets: tuple[MarketTerms, ...]


def event(answers: Sequence[Answer]) -> Event:
    """answers 为同一事件全部合约在决策时刻的查询结果。任一项缺失或与模型假设不符即拒绝。"""
    if missing := [a.reason for a in answers if not a.ok]:
        raise Unsupported(f"有合约定义不可用: {missing}")
    contracts = [a.value for a in answers]
    shared = {(c.definition.environment, c.definition.series_ticker, c.definition.event_ticker, c.market_day, c.rule) for c in contracts}
    if len(shared) != 1:
        raise Unsupported("合约为空，或分属不同事件、观测日、规则")
    environment, series, ticker, day, rule = shared.pop()
    if not all(hasattr(rule, name) for name in RULE_FIELDS):
        raise Unsupported(f"{type(rule).__name__} 不是日最高温规则")
    station = STATIONS.get(rule.station)
    if station is None or rule.standard_utc_offset_s != station.standard_offset_h * 3600:
        raise Unsupported(f"站点 {rule.station} 不在首批，或标准时差不符")
    if day is None or rule.unit != "degF" or rule.day_boundary != "assumed_local_standard":
        raise Unsupported("观测日、单位或日界口径不受支持")
    if any(c.definition.strike_status != "known" or c.comparison != c.definition.strike_type for c in contracts):
        raise Unsupported("行权价待定，或比较方式与行权类型不一致")
    terms = tuple(
        MarketTerms(d.ticker, d.definition_sha256, d.strike_type, d.floor_strike, d.cap_strike, d.strike_unit, d.close_time_ns, a.evidence_id, a.tier, a.available_at_ns)
        for a, d in ((a, a.value.definition) for a in answers)
    )
    return Event(environment, series, ticker, station, date.fromisoformat(day), rule.regime, terms)


def features(query: WeatherQuery, environment: str, station: Station, day: date, regime: str, decision_ns: int, *, min_tier: str = "V2", max_step_ns: int = 3 * core.HOUR) -> core.Features | core.Absent:  # fmt: skip
    """max_step_ns 只排除更粗的步长，不能证明批次步长一致。"""
    start, end = climate_day(station, day)
    found = query.forecasts_as_of(environment, station.code, decision_ns, min_tier=min_tier)
    first = min(start, civil_day(station, day)[0])
    seen = query.observations_as_of(environment, station.code, first, end, decision_ns, min_tier=min_tier)
    for key, a, at in [*((k, a, a.value.initialized_at_ns) for k, a in found if a.ok), *((k, a, a.value.observed_at_ns) for k, a in seen if a.ok)]:
        if a.value.station != station.code or at != key:
            return _mismatch(a, decision_ns)
    if outside := next((a for k, a in seen if not first <= k < end), None):
        return _mismatch(outside, decision_ns)
    if found and decision_ns < end and not (newest := max(found, key=lambda x: x[0])[1]).ok:
        return core.Absent("forecast_conflict", core.Source("inputs", (newest.evidence_id, *newest.related_evidence), newest.available_at_ns, newest.tier))  # 不退回旧批次
    runs = [
        Run(a.value.run_id, a.value.initialized_at_ns, a.available_at_ns, a.tier, tuple((v.valid_time_ns, to_f(v.value_raw, v.unit)) for v in a.value.values), a.evidence_id)
        for _, a in found
        if a.ok
    ]
    # 冲突的读数按没有温度处理，由断档规则决定是否放弃
    readings = [Obs(at, a.value.temperature_c if a.ok else None, a.available_at_ns, a.tier, a.evidence_id) for at, a in seen]
    return core.features(station, day, regime, decision_ns, runs, readings, max_step_ns=max_step_ns)


def _mismatch(a: Answer, decision_ns: int) -> core.Absent:
    """答案与所问的站点或时刻不符。整次放弃，不剔除该条后继续，否则等于悄悄换用别的输入。"""
    known = a.available_at_ns is not None and a.available_at_ns <= decision_ns
    return core.Absent("facts_mismatch", core.Source("inputs", (a.evidence_id,), a.available_at_ns, a.tier) if known else None)
