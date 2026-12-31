"""天气事实的类型。查询的实现另行提交。

预报与观测的实体分别为 (环境, "forecast", 站点) 与 (环境, "observation", 站点)，order 首项为批次初始化时刻或观测时刻。
"""

from dataclasses import dataclass
from typing import Protocol

from kqr.core.visibility import Answer


@dataclass(frozen=True)
class ForecastValue:
    valid_time_ns: int
    value_raw: str
    unit: str


@dataclass(frozen=True)
class ForecastRun:
    """单个批次在一个站点的全部时效。不同批次从不拼接。"""

    station: str
    source: str
    model: str
    run_id: str
    initialized_at_ns: int
    plan_id: str
    grid_point: tuple[str, str]  # 实际取值格点的纬度、经度
    values: tuple[ForecastValue, ...]  # 按有效时刻升序


@dataclass(frozen=True)
class StationObservation:
    station: str
    observed_at_ns: int
    temperature_c: str | None  # 十进制文本。来源尚未给出合格温度时为空，仍占一条，可据此判断断档
    version: str  # 来源全部字段的摘要，补值或修订后会变


class WeatherQuery(Protocol):
    """各返回 (初始化或观测时刻, Answer)，按时刻升序。各取当时可见的最新修订；不可见的不列出，冲突的列出原因。"""

    def forecasts_as_of(self, environment: str, station: str, decision_time_ns: int, *, since_ns: int | None = None, min_tier: str = "V2") -> tuple[tuple[int, Answer], ...]: ...

    def observations_as_of(self, environment: str, station: str, start_ns: int, end_ns: int, decision_time_ns: int, *, min_tier: str = "V2") -> tuple[tuple[int, Answer], ...]: ...
