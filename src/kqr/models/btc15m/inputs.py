"""模型的输入与输出类型。

这里没有任何标签字段：结算结果只由 settlement.settle 从完整样本算出，模型拿不到。
Estimate 是本包内部的数值结果；对外的概率模型接口由单独的适配层提供。
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from decimal import Decimal

SECOND = 10**9
SETTLEMENT_INDEX = "BRTI"


@dataclass(frozen=True)
class IndexTick:
    """结算指数在某一整秒的值。available_at_ns 为空即 V3，对模型不可见。"""
    index_id: str
    second: int
    value: Decimal
    available_at_ns: int | None
    evidence_id: str


@dataclass(frozen=True)
class Strike:
    """目标价。source 为 metadata（交易所公布）或 self_computed（自录指数算得），两者不可混称。"""
    value_e2: int
    available_at_ns: int
    source: str
    evidence_id: str

    def __post_init__(self):
        if self.source not in ("metadata", "self_computed"):
            raise ValueError(f"未知的目标价来源 {self.source!r}")


@dataclass(frozen=True)
class Window15m:
    ticker: str
    open_ns: int
    close_ns: int
    strike: Strike | None

    def __post_init__(self):
        if self.open_ns % SECOND or self.close_ns % SECOND or self.close_ns <= self.open_ns:
            raise ValueError("开收盘须为整秒且先开后收")


@dataclass(frozen=True)
class Estimate:
    """probability 以“样本完整、按规则正常判定”为条件；缺失时三个数值全空并给出原因。"""
    ticker: str
    decision_ns: int
    model: str
    version: str
    probability: float | None = None
    low: float | None = None
    high: float | None = None
    reason: str | None = None
    sigma_per_sqrt_s: float | None = None
    evidence_ids: tuple[str, ...] = ()
    input_digest: str | None = None


def config_version(model) -> str:
    text = json.dumps([type(model).__name__, asdict(model)], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]
