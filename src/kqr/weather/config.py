"""研究配置。未知字段与缺项都报错，避免拼写错误悄悄改变样本范围。"""

from dataclasses import dataclass, fields
from datetime import date, timedelta

from kqr.core.canonical import utc_ns
from kqr.external.schedule import HOUR, WeatherConfig
from kqr.models.weather_high import facts
from kqr.models.weather_high.day import STATIONS

VERSION = "weather-study/1"
KINDS = ("simple", "empirical", "rolling", "nowcast")


@dataclass(frozen=True)
class Place:
    station: str
    series: str
    climate_location: str
    grid_point: tuple[str, str]


@dataclass(frozen=True)
class Study:
    schema_version: str
    environment: str
    first_day: date
    last_day: date
    data_until_ns: int  # 只用此刻之前收到的记录，因此采集目录继续增长也不改变结果
    decision_hours: tuple[int, ...]  # 相对气候日开始
    capture: WeatherConfig  # 采集所用的同一份配置，决定应有多少批次与轮询
    forecast_version: str
    forecast_first_init_ns: int
    forecast_until_init_ns: int | None
    places: tuple[Place, ...]
    regime: str  # 尚无已批准规则时，用它标注特征
    models: tuple[str, ...]
    params: dict[str, str]  # 模型参数，不含 kind
    assumed_delay_ns: int | None  # 为空则不做 V3 探索
    raw: dict

    @property
    def days(self) -> list[date]:
        return [self.first_day + timedelta(i) for i in range((self.last_day - self.first_day).days + 1)]

    def product(self, place: Place) -> facts.Product:
        hours = sorted(self.capture.hours)
        return facts.Product(
            "noaa_gfs", "gfs_0p25", self.forecast_version, self.forecast_first_init_ns, self.forecast_until_init_ns, place.grid_point, (hours[1] - hours[0]) * HOUR, hours[-1] * HOUR,
        )  # fmt: skip


RAW = (
    "schema_version environment first_day last_day data_until decision_hours capture forecast_version forecast_first_init forecast_until_init stations regime models params assumed_delay_s"
).split()


def parse(d: dict) -> Study:
    if not isinstance(d, dict) or set(d) != set(RAW) or d["schema_version"] != VERSION:
        raise ValueError(f"配置的字段或版本不符: {sorted(set(d) ^ set(RAW)) if isinstance(d, dict) else type(d).__name__}")
    try:
        if any(set(p) != {f.name for f in fields(Place)} for p in d["stations"]):
            raise ValueError("站点配置的字段不符")
        until = d["forecast_until_init"]
        s = Study(
            VERSION, d["environment"], date.fromisoformat(d["first_day"]), date.fromisoformat(d["last_day"]), utc_ns(d["data_until"]), tuple(d["decision_hours"]),
            WeatherConfig.from_dict(d["capture"]), d["forecast_version"], utc_ns(d["forecast_first_init"]), None if until is None else utc_ns(until),
            tuple(Place(p["station"], p["series"], p["climate_location"], tuple(p["grid_point"])) for p in d["stations"]), d["regime"], tuple(d["models"]), dict(d["params"]),
            None if d["assumed_delay_s"] is None else d["assumed_delay_s"] * 10**9, d,
        )  # fmt: skip
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"配置不合法: {type(e).__name__}: {e}") from None
    hours = sorted(s.capture.hours)
    checks = {
        "环境": s.environment in ("prod", "demo", "synthetic"),
        "起止日期": s.first_day <= s.last_day,
        "决策时刻": bool(s.decision_hours) and all(type(h) is int and -24 <= h <= 24 for h in s.decision_hours) and len(set(s.decision_hours)) == len(s.decision_hours),
        "预报时效": len(hours) > 1 and hours == list(range(0, hours[-1] + 1, hours[1])),
        "站点": bool(s.places) and len({p.station for p in s.places}) == len(s.places) and all(p.station in STATIONS and p.station in s.capture.stations for p in s.places),
        "模型": bool(s.models) and set(s.models) <= set(KINDS) and len(set(s.models)) == len(s.models) and "kind" not in s.params,
        "假定延迟": s.assumed_delay_ns is None or type(s.assumed_delay_ns) is int and s.assumed_delay_ns >= 0,
    }
    if bad := [k for k, ok in checks.items() if not ok]:
        raise ValueError(f"配置不合法: {bad}")
    for p in s.places:
        s.product(p)
    return s
