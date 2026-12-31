"""KXBTC15M 的判定：60 个逐秒样本的均值四舍五入到 2 位小数，大于等于目标价为 YES。

规则没有写明舍入方式与窗口端点（见 research/rule-mapping-btc15m.md），所以口径是参数，不是常识。
在用结算指数复算核对之前，任何口径都是“待验”。均值用分数计算，不经过浮点。
"""

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from itertools import product

from kqr.models.btc15m.inputs import SETTLEMENT_INDEX, IndexTick

SAMPLES = 60


@dataclass(frozen=True)
class Convention:
    rounding: str  # half_up | half_even | down
    endpoint: str  # close_inclusive: (收盘−60, 收盘]；close_exclusive: [收盘−60, 收盘)

    def __post_init__(self):
        if self.rounding not in ("half_up", "half_even", "down") or self.endpoint not in ("close_inclusive", "close_exclusive"):
            raise ValueError(f"未知口径 {self.rounding}/{self.endpoint}")


CONVENTIONS = tuple(Convention(r, e) for r, e in product(("half_up", "half_even", "down"), ("close_inclusive", "close_exclusive")))
# 端点取频道文档的定义，舍入取常见写法；两者都未核实
DEFAULT = Convention("half_up", "close_inclusive")


@dataclass(frozen=True)
class Settlement:
    outcome: str
    value_e2: int | None
    reason: str | None = None


def window_seconds(close_s: int, endpoint: str) -> range:
    shift = 1 if endpoint == "close_inclusive" else 0
    return range(close_s - SAMPLES + shift, close_s + shift)


def threshold(strike_e2: int, rounding: str) -> tuple[Fraction, bool]:
    """舍入前的均值须达到的界，以及恰好等于界时是否算达到。"""
    if rounding == "down":
        return Fraction(strike_e2, 100), True
    return Fraction(2 * strike_e2 - 1, 200), rounding == "half_up" or strike_e2 % 2 == 0


def round_e2(mean: Fraction, rounding: str) -> int:
    cents = mean * 100
    if rounding == "half_even":
        return round(cents)
    return (cents + (Fraction(1, 2) if rounding == "half_up" else 0)).__floor__()


def require_settlement_index(ticks) -> None:
    for t in ticks:
        if t.index_id != SETTLEMENT_INDEX:
            raise ValueError(f"{t.index_id!r} 不是结算指数 {SETTLEMENT_INDEX}，只能作特征")


def mean_of(values: list[Decimal]) -> Fraction:
    return sum(map(Fraction, values), Fraction(0)) / len(values)


def settle(ticks: list[IndexTick], close_s: int, strike_e2: int, convention: Convention) -> Settlement:
    """事后判定。样本缺失或同秒冲突时按条款判 NO，并注明原因，不与正常的 NO 混淆。"""
    require_settlement_index(ticks)
    seen = {}
    for t in ticks:
        seen.setdefault(t.second, set()).add(t.value)
    needed = [seen.get(s, set()) for s in window_seconds(close_s, convention.endpoint)]
    if any(len(v) != 1 for v in needed):
        return Settlement("no", None, "data_incomplete" if any(not v for v in needed) else "data_conflict")
    value = round_e2(mean_of([next(iter(v)) for v in needed]), convention.rounding)
    return Settlement("yes" if value >= strike_e2 else "no", value)
