"""成本压力。每个情景由名称唯一确定，写进登记与尝试后含义不再变化。

四个维度都只能比登记的成本更差：费率倍数、延迟倍数、可见量折扣、成交价恶化档数。
登记要求的五个情景沿用固定名称，其余写作 `fee=1.5,latency=2,depth=0.5,ticks=1`，只列出与基准不同的维度。
"""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from decimal import Decimal
from fractions import Fraction
from itertools import product

from kqr.catalog.types import FeeQuery
from kqr.core.canonical import digest, is_sha256
from kqr.replay.api import LatencyModel
from kqr.research.experiment import BASE, JOINT_STRESS, SINGLE_STRESS, Costs, number
from kqr.sim.taker import PPM, FillModel


def _short(text: str) -> str:
    out = format(number(text), "f")
    return out.rstrip("0").rstrip(".") if "." in out else out


@dataclass(frozen=True)
class Stress:
    fee: str = "1"  # 费率倍数。放大后的费率没有公告，状态为 scenario，因此这类情景不给置信下界
    latency: int = 1  # 决策、发单、回报延迟的倍数。行情接收延迟已在可用时刻中，不再放大
    depth: str = "1"  # 在登记的深度折扣之上再打的折扣
    ticks: int = 0  # 每笔成交恶化的档数

    def __post_init__(self):
        for name in ("fee", "depth"):
            object.__setattr__(self, name, _short(getattr(self, name)))
        if Decimal(self.fee) < 1 or not 0 < Decimal(self.depth) <= 1:
            raise ValueError("压力不得轻于基准：费率倍数至少为 1，深度折扣须大于 0 且不超过 1")
        if type(self.latency) is not int or type(self.ticks) is not int or self.latency < 1 or self.ticks < 0:
            raise ValueError("延迟倍数须为正整数，恶化档数须为非负整数")

    @property
    def name(self) -> str:
        fixed = next((k for k, v in STANDARD.items() if v == self), None)
        return fixed or ",".join(f"{k}={getattr(self, k)}" for k in AXES if getattr(self, k) != getattr(STANDARD[BASE], k))

    @classmethod
    def parse(cls, name: str) -> "Stress":
        """只接受 `name` 给出的写法，同一情景不能有两个名字。"""
        if name in STANDARD:
            return STANDARD[name]
        try:
            out = cls(**{k: int(v) if k in ("latency", "ticks") else v for k, v in (part.split("=") for part in name.split(","))})
        except (TypeError, ValueError) as e:
            raise ValueError(f"情景 {name!r} 不认识: {e}") from None
        if out.name != name:
            raise ValueError(f"情景 {name!r} 应写作 {out.name!r}")
        return out

    # 应用到登记的成本

    def latency_model(self, costs: Costs) -> LatencyModel:
        return LatencyModel(*(self.latency * x for x in (costs.decision_latency_ns, costs.order_latency_ns, costs.report_latency_ns)))

    def fill_model(self, costs: Costs) -> FillModel:
        """参与率上限同时用于撮合，成交因此不会超过登记的上限。"""
        depth = int(PPM * Fraction(costs.depth_discount) * Fraction(self.depth))
        return FillModel(depth, int(PPM * Fraction(costs.max_participation)), self.ticks, self.latency)

    def fees(self, query: FeeQuery) -> FeeQuery:
        return query if self.fee == "1" else _ScaledFees(query, self.fee)

    def fee_version(self, version_id: str) -> str:
        return version_id if self.fee == "1" else f"{version_id}×{self.fee}"


AXES = ("fee", "latency", "depth", "ticks")
STANDARD = dict(zip((BASE, *SINGLE_STRESS, JOINT_STRESS), (Stress(), Stress(latency=2), Stress(depth="0.5"), Stress(ticks=1), Stress(latency=2, depth="0.5", ticks=1)), strict=True))


def grid(*, fee: Iterable[str] = ("1",), latency: Iterable[int] = (1,), depth: Iterable[str] = ("1",), ticks: Iterable[int] = (0,)) -> tuple[str, ...]:
    """各维度取值的全部组合，返回情景名。"""
    return tuple(dict.fromkeys(Stress(*row).name for row in product(fee, latency, depth, ticks)))


def fee_table_sha256(query: FeeQuery) -> str | None:
    """费率表自带的内容摘要。没有则为空；有而不是 SHA-256 即报错，不能拿来证明用的是同一张表。"""
    if (value := getattr(query, "sha256", None)) is not None and not is_sha256(value):
        raise ValueError(f"费率表的摘要不是 SHA-256: {value!r}")
    return value


class _ScaledFees:
    """把当时已公布的费率放大。公告证据与可见时刻不变，但内容已不是公告所写，所以改用另一个版本号并标为情景费率。"""

    def __init__(self, query: FeeQuery, factor: str):
        self._query, self._factor = query, factor
        inner = fee_table_sha256(query)  # 先核对再派生，否则无效摘要放大后看似有效
        self.sha256 = None if inner is None else digest([inner, "scaled", factor])

    def fee_as_of(self, environment, series_ticker, event_ticker, trade_time_ns, decision_time_ns):
        answer = self._query.fee_as_of(environment, series_ticker, event_ticker, trade_time_ns, decision_time_ns)
        if (v := answer.value) is None:
            return answer
        scaled = lambda text: None if text is None else _short(format(Decimal(text) * Decimal(self._factor), "f"))  # noqa: E731
        return replace(answer, value=replace(
            v, fee_version_id=f"{v.fee_version_id}×{self._factor}", multiplier=scaled(v.multiplier), maker_multiplier=scaled(v.maker_multiplier),
            status="scenario", status_reason=f"费率压力 ×{self._factor}",
        ))  # fmt: skip
