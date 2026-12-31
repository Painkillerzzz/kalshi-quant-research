"""逐档取深度，以及单条腿的费用。

逐笔费用以账户内核为准，fill_fees 是它合入前的替身，用公开算例核对；任意拆单的上界 fee_bound 属于本模块。价格 e4、数量 e2、金额 e6，均为自己这一边的价格。
"""

from dataclasses import dataclass
from fractions import Fraction

ONE_E4 = 10_000
Level = tuple[int, int]


def _model(price: int, count: int, rate: Fraction) -> Fraction:
    return rate * count * price * (ONE_E4 - price) / ONE_E4


def _ceil(x: Fraction) -> int:
    return -(-x.numerator // x.denominator)


def fill_fees(fills: list[Level], rate: str, precision: int, *, sell: bool = False) -> int:
    """一张订单逐笔成交后的净费合计，舍入差额按订单累积。"""
    k, acc, total = Fraction(rate), 0, 0
    for price, count in fills:
        revenue = price * count if sell else -price * count
        fee = _ceil(_model(price, count, k))
        rounding = (revenue - fee) % precision
        acc += rounding
        rebate = min(acc, fee + rounding) // precision * precision
        acc -= rebate
        total += fee + rounding - rebate
    return total


def fee_bound(fills: list[Level], rate: str, precision: int, step_e2: int) -> int:
    """同样的价位与数量无论被拆成多少笔，净费都不超过此值。

    每笔 trade_fee 向上取整至多多出 1，笔数至多为最小步数。若最小一步的本金总落在账户精度上，每笔返还前的净费
    都是精度的正整数倍，返还不会被“净费非负”挡住，累积器始终小于一个精度单位；否则按每笔多付一个精度单位计。
    """
    if not fills:
        return 0
    k = Fraction(rate)
    model = _ceil(sum((_model(p, c, k) for p, c in fills), Fraction(0)))
    steps = sum(-(-c // step_e2) for _, c in fills)
    aligned = k > 0 and all(p * step_e2 % precision == 0 and c % step_e2 == 0 for p, c in fills)
    return model + steps + (precision if aligned else steps * precision)


def take(levels: list[Level], count: int) -> list[Level] | None:
    """按价优逐档取足数量；深度不足返回 None。"""
    out = []
    for price, available in levels:
        if count <= 0:
            break
        part = min(available, count)
        out.append((price, part))
        count -= part
    return None if count > 0 else out


@dataclass(frozen=True)
class Cost:
    gross: int
    fee: int  # 每档一笔成交时的净费
    fee_upper: int  # 任意拆分下的上界

    @property
    def level(self) -> int:
        return self.gross + self.fee

    @property
    def upper(self) -> int:
        return self.gross + self.fee_upper


def buy_cost(fills: list[Level], rate: str, precisions: tuple[int, ...], step_e2: int) -> Cost:
    """账户精度未确认时传入全部候选，取较贵者。"""
    fee = max(fill_fees(fills, rate, q) for q in precisions)
    return Cost(sum(p * c for p, c in fills), fee, max(fee, *(fee_bound(fills, rate, q, step_e2) for q in precisions)))


def sale_proceeds(fills: list[Level], rate: str, precisions: tuple[int, ...]) -> int:
    return sum(p * c for p, c in fills) - max(fill_fees(fills, rate, q, sell=True) for q in precisions)
