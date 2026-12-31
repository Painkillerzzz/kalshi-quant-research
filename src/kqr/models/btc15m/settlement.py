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
    """outcome 为空表示本地不可复算：保留原因，计入覆盖分母，不得当作标签。"""
    outcome: str | None  # yes、no 或空
    value_e2: int | None
    reason: str | None = None
    evidence_id: str | None = None  # 官方确认数据不可得或不完整的证据


# 有权说明结算源缺数的一方：指数编制方，或据此判定的交易所。本地采集与其他现货都不算
OFFICIAL_SOURCES = ("CF Benchmarks", "Kalshi")


@dataclass(frozen=True)
class OfficialUnavailable:
    """官方确认某一合约的某一均值窗口数据不可得或不完整。"""
    ticker: str
    window_end_s: int
    source: str
    evidence_id: str

    def __post_init__(self):
        if self.source not in OFFICIAL_SOURCES or not self.ticker.strip() or not self.evidence_id.strip():
            raise ValueError("官方缺数须写明合约、官方来源与可追溯的证据标识")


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


def foreign_sources(ticks) -> dict[str, tuple[str, ...]]:
    """整批质量检查：非结算指数的来源及其证据，不论何时可见。只供数据核查，不参与任何时点的推断。"""
    out = {}
    for t in ticks:
        if t.index_id != SETTLEMENT_INDEX:
            out.setdefault(t.index_id, []).append(t.evidence_id)
    return {k: tuple(sorted(v)) for k, v in out.items()}


def require_settlement_index(ticks) -> None:
    """时点推断只能传入当时已可见的记录，否则后来的数据会改变过去的结果。"""
    if bad := foreign_sources(ticks):
        raise ValueError(f"{sorted(bad)} 不是结算指数 {SETTLEMENT_INDEX}，只能作特征")


def mean_of(values: list[Decimal]) -> Fraction:
    return sum(map(Fraction, values), Fraction(0)) / len(values)


def settle(ticks: list[IndexTick], close_s: int, strike_e2: int, convention: Convention, *,
           ticker: str | None = None, official: OfficialUnavailable | None = None) -> Settlement:
    """事后复算。

    条款规定的“数据不可得或不完整则判 NO”说的是结算源，不是本地采集。本地缺秒或同秒冲突只说明这里算不出来，
    官方仍可能完整且判 YES。只有官方证据指向同一合约、同一收盘窗口，才按该条款判 NO；对不上时不作结论。
    """
    if official is not None:
        if (official.ticker, official.window_end_s) != (ticker, close_s):
            return Settlement(None, None, "official_evidence_mismatch")
        return Settlement("no", None, "official_data_unavailable", official.evidence_id)
    require_settlement_index(ticks)
    seen = {}
    for t in ticks:
        seen.setdefault(t.second, set()).add(t.value)
    needed = [seen.get(s, set()) for s in window_seconds(close_s, convention.endpoint)]
    if any(not v for v in needed):
        return Settlement(None, None, "local_incomplete")
    if any(len(v) > 1 for v in needed):
        return Settlement(None, None, "local_conflict")
    value = round_e2(mean_of([next(iter(v)) for v in needed]), convention.rounding)
    return Settlement("yes" if value >= strike_e2 else "no", value)
