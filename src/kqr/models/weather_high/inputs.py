"""模型的输入类型与单位换算。"""

import math
import re
from dataclasses import dataclass
from decimal import Decimal

from kqr.core.strict import strict

NUMBER = re.compile(r"-?\d+(?:\.(\d+))?")


@dataclass(frozen=True)
@strict
class Run:
    """单个预报批次。由构造保证所有点来自同一批次，不接受按固定提前量拼接的序列。"""

    run_id: str
    initialized_at_ns: int
    available_at_ns: int | None  # V3 没有可见时间
    tier: str
    points: tuple[tuple[int, float], ...]  # (有效时刻, 华氏度)，按时刻递增
    evidence_id: str

    def __post_init__(self):
        times = [t for t, _ in self.points]
        if not times or times != sorted(set(times)) or times[0] < self.initialized_at_ns:
            raise ValueError("批次为空、有效时刻重复或乱序，或早于初始化时刻")
        _check_tier(self.tier, self.available_at_ns)


@dataclass(frozen=True)
@strict
class Obs:
    observed_at_ns: int
    temperature_c: str | None  # 十进制原文；空表示来源未给出温度
    available_at_ns: int | None
    tier: str
    evidence_id: str

    def __post_init__(self):
        _check_tier(self.tier, self.available_at_ns)


def _check_tier(tier: str, available: int | None) -> None:
    if tier not in ("V1", "V2", "V3") or (available is None) != (tier == "V3"):
        raise ValueError("可见档位与可见时间不符")


def _number(text: str) -> tuple[Decimal, int]:
    m = NUMBER.fullmatch(text)
    if not m:
        raise ValueError(f"{text!r} 不是十进制文本")
    return Decimal(text), len(m[1] or "")


def to_f(text: str, unit: str) -> float:
    value, _ = _number(text)
    if unit == "K":
        if value < 0:
            raise ValueError("开尔文温度为负")
        value, unit = value - Decimal("273.15"), "degC"
    if unit == "degC":
        value, unit = value * 9 / 5 + 32, "degF"
    if unit != "degF":
        raise ValueError(f"单位 {unit!r} 未知")
    return float(value)


def floor_f(celsius: str) -> int:
    """读数所能支持的最低整数华氏度。

    读数按其写出的位数视为舍入值，取可能的最低真值再舍入到整数，恰为一半时取低。原文写作整数时，来源可能
    只精确到整摄氏度，因此按整度处理。宁可少算，不把舍入误差当作已达到的高温。
    """
    value, places = _number(celsius)
    lowest = value - Decimal(1).scaleb(-places) / 2
    return math.ceil(lowest * 9 / 5 + 32 - Decimal("0.5"))


def run_from_record(rec: dict) -> Run:
    """由 forecast_run 合同记录构造。"""
    points = tuple(sorted((v["valid_time_ns"], to_f(v["value_raw"], v["unit"])) for v in rec["values"]))
    return Run(rec["run_id"], rec["initialized_at_ns"], rec["available_at_ns"], rec["visibility_tier"], points, f"{rec['recorder_instance_id']}:{rec['ingest_seq']}")
