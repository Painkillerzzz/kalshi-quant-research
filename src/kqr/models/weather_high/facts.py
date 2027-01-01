"""由可见性查询与合约定义取得模型输入。

models 只依赖 core，所以这里不导入上游类型：合约为 kqr.catalog.types.Contract，天气查询为 kqr.external.types.WeatherQuery，
字段是否相符由测试用真实类型核对。
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from typing import Protocol

from kqr.core.canonical import digest
from kqr.core.strict import strict
from kqr.core.visibility import Answer
from kqr.models.interface import Label as MarketLabel
from kqr.models.interface import MarketTerms
from kqr.models.weather_high import model as core
from kqr.models.weather_high.buckets import bucket
from kqr.models.weather_high.day import STATIONS, Station, civil_day, climate_day
from kqr.models.weather_high.inputs import Obs, Run, to_f


class WeatherQuery(Protocol):
    def forecasts_as_of(self, environment: str, station: str, decision_time_ns: int, *, since_ns: int | None = None, min_tier: str = "V2") -> tuple[tuple[int, Answer], ...]: ...

    def observations_as_of(self, environment: str, station: str, start_ns: int, end_ns: int, decision_time_ns: int, *, min_tier: str = "V2") -> tuple[tuple[int, Answer], ...]: ...


NAME = re.compile(r"[A-Za-z0-9_.-]+")


@dataclass(frozen=True)
@strict
class Product:
    """一站所用的一种预报产品。误差分布随其中任何一项改变，训练与预测都只在同一产品内进行。

    来源不写明模型版本，所以版本由研究者登记名称与适用的初始化时刻 [first_init_ns, until_init_ns)。
    """

    source: str
    model: str
    version: str
    first_init_ns: int
    until_init_ns: int | None  # 尚未停用时为空
    grid_point: tuple[str, str]
    step_ns: int
    last_lead_ns: int  # 时效从 0 起，到此为止

    def __post_init__(self):
        if not all(NAME.fullmatch(x) for x in (self.source, self.model, self.version)):
            raise ValueError("产品名称不合法")
        if self.first_init_ns < 0 or (self.until_init_ns is not None and self.until_init_ns <= self.first_init_ns):
            raise ValueError("适用时段不合法")
        if self.step_ns < 1 or self.last_lead_ns < self.step_ns or self.last_lead_ns % self.step_ns:
            raise ValueError("时效步长或范围不合法")

    @property
    def key(self) -> str:
        """不含停用时刻: 它在事后才登记，不应使已有样本失效。"""
        full = digest({k: v for k, v in asdict(self).items() if k != "until_init_ns"})
        return f"{self.source}:{self.model}:{self.version}:{full[:16]}"

    def made(self, run) -> bool:
        """批次的来源、网格、适用时段与全部时效都须与声明一致。"""
        init = run.initialized_at_ns
        leads = tuple(v.valid_time_ns - init for v in run.values)
        return (
            (run.source, run.model, run.grid_point) == (self.source, self.model, self.grid_point)
            and self.first_init_ns <= init
            and (self.until_init_ns is None or init < self.until_init_ns)
            and leads == tuple(range(0, self.last_lead_ns + 1, self.step_ns))
        )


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
    if len({c.definition.ticker for c in contracts}) != len(contracts):
        raise Unsupported("同一市场列出多次")
    if any(c.definition.strike_status != "known" or c.comparison != c.definition.strike_type for c in contracts):
        raise Unsupported("行权价待定，或比较方式与行权类型不一致")
    terms = tuple(
        MarketTerms(d.ticker, d.definition_sha256, d.strike_type, d.floor_strike, d.cap_strike, d.strike_unit, d.close_time_ns, a.evidence_id, a.tier, a.available_at_ns)
        for a, d in ((a, a.value.definition) for a in answers)
    )
    return Event(environment, series, ticker, station, date.fromisoformat(day), rule.regime, terms)


def features(query: WeatherQuery, environment: str, station: Station, day: date, regime: str, decision_ns: int, product: Product, *, min_tier: str = "V2", assumed_delay_ns: int | None = None) -> core.Features | core.Absent:  # fmt: skip
    """读到的批次有一个不属于 product 即放弃，不挑选。

    只读仍可使用的批次，逐时回放因此不随历史变长而变慢。窗口内一个也没有时逐次加倍回看，找到为止，以便如实给出原因。
    声明的版本启用之前的批次属于别的版本，不读。
    assumed_delay_ns 只供探索，此时 query 可另外给出没有可见时间的 V3 批次，见 core.features。
    """
    start, end = climate_day(station, day)
    found, back = (), core.MAX_RUN_AGE
    while not found:
        since = max(decision_ns - back, product.first_init_ns)
        found = query.forecasts_as_of(environment, station.code, decision_ns, since_ns=since, min_tier=min_tier)
        if since == product.first_init_ns:
            break
        back *= 2
    first = min(start, civil_day(station, day)[0])
    seen = query.observations_as_of(environment, station.code, first, end, decision_ns, min_tier=min_tier)
    for key, a, at in [*((k, a, a.value.initialized_at_ns) for k, a in found if a.ok), *((k, a, a.value.observed_at_ns) for k, a in seen if a.ok)]:
        if a.value.station != station.code or at != key:
            return _mismatch(a, decision_ns)
    if outside := next((a for k, a in seen if not first <= k < end), None):
        return _mismatch(outside, decision_ns)
    if other := next((a for _, a in found if a.ok and not product.made(a.value)), None):
        return _mismatch(other, decision_ns, "product_mismatch")
    if found and decision_ns < end and not (newest := max(found, key=lambda x: x[0])[1]).ok:
        return core.Absent("forecast_conflict", core.Source("inputs", (newest.evidence_id, *newest.related_evidence), newest.available_at_ns, newest.tier))  # 不退回旧批次
    runs = [
        Run(a.value.run_id, a.value.initialized_at_ns, a.available_at_ns, a.tier, tuple((v.valid_time_ns, to_f(v.value_raw, v.unit)) for v in a.value.values), a.evidence_id)
        for _, a in found
        if a.ok
    ]
    # 冲突的读数按没有温度处理，由断档规则决定是否放弃
    readings = [Obs(at, a.value.temperature_c if a.ok else None, a.available_at_ns, a.tier, a.evidence_id) for at, a in seen]
    return core.features(station, day, regime, decision_ns, runs, readings, max_step_ns=product.step_ns, assumed_delay_ns=assumed_delay_ns, product=product.key)


def _mismatch(a: Answer, decision_ns: int, reason: str = "facts_mismatch") -> core.Absent:
    """答案与所问的站点、时刻或产品不符。整次放弃，不剔除该条后继续，否则等于悄悄换用别的输入。"""
    known = a.available_at_ns is not None and a.available_at_ns <= decision_ns
    return core.Absent(reason, core.Source("inputs", (a.evidence_id,), a.available_at_ns, a.tier) if known else None)


# ---- 标签 ----


@dataclass(frozen=True)
class Labels:
    day: core.Label
    markets: tuple[MarketLabel, ...]


def label(e: Event, settlements: Sequence) -> Labels | core.Absent:
    """settlements 为 kqr.catalog.settlements.Settlement，同一事件每个市场在同一时刻所知的一条。

    任一市场未知或不可用即不给标签。只用于训练与评估，不得进入特征。历史回补以结算时刻为假定的可知时刻。
    """
    given, names = [s for s in settlements if s is not None], {m.ticker for m in e.markets}
    if any(s.ticker not in names or s.environment != e.environment or s.event_ticker not in (None, e.event_ticker) for s in given):
        raise ValueError("结算记录不属于该事件")
    rows = {s.ticker: s for s in given}
    if any(s != rows[s.ticker] for s in given):
        return core.Absent("label_conflict")  # 同一市场有两份不同的记录；不按先后取舍
    if bad := next((rows[m.ticker].reason for m in e.markets if m.ticker in rows and rows[m.ticker].reason), None):
        return core.Absent(f"label_{bad}")
    if len(rows) != len(e.markets) or any(s.result is None for s in rows.values()):
        return core.Absent("label_incomplete")
    known = {t: s.settled_at_ns if s.tier == "V3" else s.available_at_ns for t, s in rows.items()}
    if None in known.values():
        return core.Absent("label_time_unknown")
    ordered = [rows[m.ticker] for m in e.markets]
    if clash(e, ordered):
        return core.Absent("label_inconsistent")
    finals = {s.final_value for s in ordered if s.final_value}
    last = max(ordered, key=lambda s: (known[s.ticker], s.ticker))
    day = core.Label(e.day, next(iter(finals), None), any(s.result == "scalar" for s in ordered), known[last.ticker], e.regime, max(s.tier for s in ordered), last.evidence_id)
    markets = tuple(
        MarketLabel(s.ticker, s.result, s.evidence_id, s.tier, *((None, known[s.ticker]) if s.tier == "V3" else (known[s.ticker], None))) for s in ordered
    )
    return Labels(day, markets)


def clash(e: Event, settlements: Iterable) -> bool:
    """已有结果的市场是否互相矛盾。不要求每个市场都有结果，因此能与尚未齐备区分开。

    最终值只能有一种，整数最终值须恰好解释每个已知结果；没有整数最终值时，至多一个市场为 YES。正常与标量支付不得并存，全为标量支付时不以最终值核对。
    """
    rows = [s for s in settlements if s.result is not None]
    finals = {s.final_value for s in rows if s.final_value}
    if len(finals) > 1:
        return True
    if "scalar" in (kinds := {s.result for s in rows}):
        return len(kinds) > 1
    yes, whole = {s.ticker for s in rows if s.result == "yes"}, core.whole(next(iter(finals), None))
    if whole is None:
        return len(yes) > 1
    known = {s.ticker for s in rows}
    ranges = [bucket(m.ticker, m.strike_type, m.floor_strike_raw, m.cap_strike_raw) for m in e.markets if m.ticker in known]
    return yes != {b.ticker for b in ranges if (b.lo is None or whole >= b.lo) and (b.hi is None or whole <= b.hi)}
