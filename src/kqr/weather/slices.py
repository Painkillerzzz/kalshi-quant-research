"""天气线接入共享数据入口：样本全集的列法与特征构建。读写、逐时点构建与许可核对都用 kqr.data。

入选的样本与 kqr.weather.dataset 的前向层一致，模型输入由同一个函数算出。历史回补的批次不进入这里。
"""

from collections.abc import Iterable
from dataclasses import asdict, dataclass

from kqr.catalog.contracts import ContractTable
from kqr.core.canonical import digest
from kqr.core.visibility import Answer
from kqr.data.manifest import Coverage, License, Manifest, Source
from kqr.data.types import Axis, DecisionView, FeatureSet, FeatureSpec, Sample, Sequence, SequenceSpec, Stamp, Step, UniverseRow, Value, text_sha256
from kqr.data.view import merged, stamp_of
from kqr.external.facts import WeatherFacts
from kqr.models.weather_high import adapter, facts
from kqr.models.weather_high import model as core
from kqr.models.weather_high.day import STATIONS, climate_day
from kqr.models.weather_high.inputs import to_f
from kqr.weather import dataset
from kqr.weather.config import Study
from kqr.weather.output import SHARED, code_sha256
from kqr.weather.sources import H, Sources, event_ticker

TASK, DEFINITION = "weather_high", "weather-station-day/1"
SOURCES = ("contract", "forecast", "observation")
OBSERVED_NS, OBSERVED_STEPS = 26 * H, 400  # 覆盖气候日与民用日中较早的起点；五分钟一次约 312 条
INPUTS = ("floor", "rest_f", "error_f")
# 模型输入的缺失原因 → 共享词表。原来的原因写在 quality_flags
REASONS = {
    "no_visible_run": "not_yet_available", "run_too_old": "stale", "forecast_conflict": "conflict", "observation_conflict": "conflict", "observation_gap": "window_unproven",
    "run_does_not_cover_day": "unsupported", "facts_mismatch": "unsupported", "product_mismatch": "unsupported",
}  # fmt: skip


# ---- 样本全集 ----


def universe(s: Study, src: Sources, samples: Iterable[dataset.Sample]) -> tuple[UniverseRow, ...]:
    """每个应有的决策一行。未挂牌、规则未获批准等合约不可用的写明原因并留在分母；缺预报或观测的照常入选。"""
    out = []
    for x in samples:
        if x.layer != dataset.FORWARD:
            continue
        event = event_ticker(x.place.series, x.day)
        tickers = tuple(sorted(t for t, seen in src.listed[event].items() if seen <= x.decision_ns))
        sample = Sample(s.environment, TASK, ("station_day", x.place.station, x.day.isoformat()), x.decision_ns, DEFINITION)
        gone = {"excluded": x.problem, "excluded_known_at_ns": x.decision_ns} if x.problem else {}
        out.append(UniverseRow(sample, x.place.series, (event,) if tickers else (), tickers, adapter.group_id(x.station, x.day), SOURCES, **gone))
    return tuple(out)


# ---- 数据源 ----


@dataclass(frozen=True)
class _Contracts:
    table: ContractTable

    def as_of(self, entity, decision_time_ns, *, max_age_ns, min_tier="V2") -> Answer:
        return self.table.contract_as_of(entity[0], entity[2], decision_time_ns, max_age_ns=max_age_ns, min_tier=min_tier)


@dataclass(frozen=True)
class _Forecasts:
    table: WeatherFacts

    def each_as_of(self, entity, decision_time_ns, *, since=None, until=None, min_tier="V2"):
        found = self.table.forecasts_as_of(entity[0], entity[2], decision_time_ns, since_ns=since, min_tier=min_tier)
        return tuple(x for x in found if until is None or x[0] < until)


@dataclass(frozen=True)
class _Observations:
    table: WeatherFacts

    def each_as_of(self, entity, decision_time_ns, *, since=None, until=None, min_tier="V2"):
        return self.table.observations_as_of(entity[0], entity[2], since or 0, decision_time_ns + 1 if until is None else until, decision_time_ns, min_tier=min_tier)


def tables(src: Sources) -> dict:
    return {"contract": _Contracts(src.contracts), "forecast": _Forecasts(src.weather), "observation": _Observations(src.weather)}


@dataclass(frozen=True)
class _Query:
    """把决策视图接到模型的取数接口。时刻由视图绑定，传入的决策时刻只作核对。"""

    view: DecisionView

    def _now(self, decision_ns: int) -> None:
        if decision_ns != self.view.now_ns:
            raise ValueError("只能按本次决策时刻查询")

    def forecasts_as_of(self, environment, station, decision_time_ns, *, since_ns=None, min_tier="V2"):
        self._now(decision_time_ns)
        return self.view.each_as_of((environment, "forecast", station), since=since_ns, min_tier=min_tier)

    def observations_as_of(self, environment, station, start_ns, end_ns, decision_time_ns, *, min_tier="V2"):
        self._now(decision_time_ns)
        return self.view.each_as_of((environment, "observation", station), since=start_ns, until=end_ns, min_tier=min_tier)


# ---- 特征 ----


def feature_set(s: Study) -> FeatureSet:
    """预报产品与时效写入版本：任一站点换产品、网格或步长，特征版本随之改变。"""
    products = {p.station: s.product(p).key for p in s.places}
    lead = Axis("lead_h", tuple(str(h) for h in sorted(s.capture.hours)))
    f = FeatureSpec
    whole = "。三项模型输入整组给出，任一依据不可用即都缺失"
    return FeatureSet(
        "weather-high", f"1-{digest(products)[:12]}",
        (
            f("station", "category", "", "站点", ("contract",), categories=tuple(sorted(STATIONS))),
            f("phase", "category", "", "决策相对气候日的位置", ("contract",), categories=("before", "during", "after")),
            f("day_end_in", "fixed", "ns", "气候日结束减决策时刻，结束后为负", ("contract",)),
            f("lead_h", "fixed", "hour", "所用批次初始化至气候日结束的整小时数", ("forecast",), max_age_ns=core.MAX_RUN_AGE),
            f("floor", "fixed", "degF", "当日截至决策时读数允许的最低最高温" + whole, ("observation",)),
            f("rest_f", "float", "degF", "剩余时段的预报最高温" + whole, ("forecast",), max_age_ns=core.MAX_RUN_AGE),
            f("error_f", "float", "degF", "近三小时读数减同一批次预报的平均" + whole, ("observation", "forecast")),
            f("boundary_uncertain", "bool", "", "气候日与民用日会得出不同的最高温", ("observation", "forecast")),
        ),
        (
            SequenceSpec("forecast_runs", "source", core.MAX_RUN_AGE, 8, (f("forecast_f", "float", "degF", "2 米气温", ("forecast",), max_age_ns=core.MAX_RUN_AGE),), axes=(lead,)),
            SequenceSpec("observations", "source", OBSERVED_NS, OBSERVED_STEPS, (f("observed_f", "float", "degF", "站点气温", ("observation",)),)),
        ),
    )  # fmt: skip


class WeatherExtractor:
    def __init__(self, s: Study):
        self._s, self.features = s, feature_set(s)
        self._places = {p.station: p for p in s.places}

    def extract(self, row: UniverseRow, view: DecisionView):
        _, station, day = row.sample.entity
        environment = row.sample.environment
        answers = [view.as_of((environment, "contract", t), max_age_ns=None) for t in row.tickers]
        event = facts.event(answers)
        if (event.station.code, event.day.isoformat()) != (station, day):
            raise ValueError(f"{row.sample.entity} 的合约属于别的站日")
        product = self._s.product(self._places[station])
        x = facts.features(_Query(view), environment, event.station, event.day, event.regime, view.now_ns, product)
        known = merged(stamp_of(a) for a in answers)
        start, end = climate_day(event.station, event.day)
        phase = "before" if view.now_ns < start else "during" if view.now_ns < end else "after"
        values = (Value("station", station, None, known), Value("phase", phase, None, known), Value("day_end_in", end - view.now_ns, None, known), *self._inputs(x, phase, view, environment, station))
        return event.markets, values, (self._runs(view, environment, station), self._readings(view, environment, station))

    def _inputs(self, x: core.Features | core.Absent, phase: str, view: DecisionView, environment: str, station: str) -> tuple[Value, ...]:
        idle = {"before": ("floor", "error_f"), "during": (), "after": ("rest_f", "error_f", "lead_h")}[phase]
        if isinstance(x, core.Absent):
            stamp = x.source and _stamp(x.source)
            why = REASONS[x.reason] if stamp or REASONS[x.reason] in ("unsupported", "not_yet_available") else "not_yet_available"  # 一条读数也没有时没有证据可附
            lost = lambda n: Value(n, None, "not_applicable") if n in idle else Value(n, None, why, stamp, quality_flags=(x.reason,))  # noqa: E731
            return tuple(lost(n) for n in ("lead_h", *INPUTS, "boundary_uncertain"))
        by = {v.name: v for v in x.sources}
        born = None if x.run_id is None else next(a.value.initialized_at_ns for _, a in view.each_as_of((environment, "forecast", station), since=view.now_ns - core.MAX_RUN_AGE) if a.ok and a.value.run_id == x.run_id)
        stamps = {n: _stamp(v, born if n == "rest_f" else None) for n, v in by.items()}
        given = lambda n: Value(n, getattr(x, n), None, stamps[n]) if getattr(x, n) is not None else Value(n, None, "not_applicable")  # noqa: E731
        lead = Value("lead_h", x.lead_h, None, stamps["rest_f"]) if x.lead_h is not None else Value("lead_h", None, "not_applicable")
        return lead, *(given(n) for n in INPUTS), Value("boundary_uncertain", bool(x.flags), None, merged(stamps.values()))

    def _runs(self, view: DecisionView, environment: str, station: str) -> Sequence:
        width, steps = len(self._s.capture.hours), []
        for at, a in view.each_as_of((environment, "forecast", station), since=view.now_ns - core.MAX_RUN_AGE):
            reason = a.reason or (None if self._s.product(self._places[station]).made(a.value) else "unsupported")
            cells = (None,) * width if reason else tuple(to_f(v.value_raw, v.unit) for v in a.value.values)
            steps.append(Step(at, cells, (reason,) * width, stamp_of(a, source_time_ns=at, age_from_ns=at)))
        return Sequence("forecast_runs", tuple(steps), None if steps else "not_yet_available")

    def _readings(self, view: DecisionView, environment: str, station: str) -> Sequence:
        steps = []
        for at, a in view.each_as_of((environment, "observation", station), since=view.now_ns - OBSERVED_NS):
            raw = a.value.temperature_c if a.ok else None
            reason = a.reason or ("unsupported" if raw is None else None)  # 来源的这条读数没有给出可用温度
            steps.append(Step(at, (None if raw is None else to_f(raw, "degC"),), (reason,), stamp_of(a, source_time_ns=at)))
        kept = tuple(steps[-OBSERVED_STEPS:])
        return Sequence("observations", kept, None if kept else "not_yet_available", truncated=len(steps) > len(kept))


def _stamp(v: core.Source, age_from_ns: int | None = None) -> Stamp:
    at = (None, v.at_ns) if v.tier == "V3" else (v.at_ns, None)
    return Stamp(v.evidence_ids, v.tier, *at, age_from_ns=age_from_ns, basis="derived")


# ---- 清单 ----


def manifest(s: Study, src: Sources, rows: tuple[UniverseRow, ...], commit: str, licenses: dict[str, License]) -> Manifest:
    """输入摘要取自最后一次决策及之前收到的全部记录，与其后的结算、补列及采集目录的增长无关。没有登记的许可按未知处理。"""
    times = [r.sample.decision_time_ns for r in rows]
    found = dataset.recorded(s, src)
    usable = [b for b in found["batches"] if b["status"] == "usable"]
    seen = found["observations"]
    actual = {
        "forecast": Coverage(None, bool(usable), True, bool(usable), False, records=len(usable), expected=len(found["batches"])),
        "observation": Coverage(None, any(o["with_temperature"] for o in seen), True, any(o["with_temperature"] for o in seen), False, records=sum(o["with_temperature"] for o in seen), expected=sum(o["slots"] for o in seen)),
        "contract": Coverage(None, any(r.tickers for r in rows), True, any(r.selected for r in rows), False, records=sum(r.selected for r in rows), expected=len(rows), note="以样本计"),
    }  # fmt: skip
    return Manifest(
        s.environment, commit, min(times), max(times) + 1, tuple(Source(n, licenses.get(n, License()), actual[n], tuple(p.series for p in s.places)) for n in SOURCES),
        (*src.digests, ("universe", text_sha256(sorted(text_sha256(asdict(r)) for r in rows)))), src.latest_ns, {"samples": DEFINITION, "rules": src.approvals_sha256}, feature_set(s).feature_version, 0,
        {"study_sha256": digest(s.raw), "code_sha256": code_sha256(SHARED)}, universe_sources=("contract",),
    )  # fmt: skip
