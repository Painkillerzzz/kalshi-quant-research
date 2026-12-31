"""逐档取深度，以及单条腿的费用。

逐笔费用由账户内核计算；任意拆单的上界 fee_bound 属于本模块。价格 e4、数量 e2、金额 e6，均为自己这一边的价格。
"""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil

from kqr.ledger.fees import charge, model_fee, rate
from kqr.ledger.types import FeeTerms

Level = tuple[int, int]


def order_fee(fills: list[Level], terms: FeeTerms, precision: int, *, sell: bool = False) -> int:
    """一张 taker 订单逐笔成交后的净费合计，由账户内核计费，舍入差额按订单结转。"""
    carried, total = 0, 0
    for price, count in fills:
        # 费用公式对两边价格对称，自己这一边的价格可直接代入
        c = charge(terms, "taker", price, count, price * count if sell else -price * count, carried, precision)
        carried, total = c.accumulator_e6, total + c.net_fee_e6
    return total


def fee_bound(fills: list[Level], terms: FeeTerms, precision: int, step_e2: int) -> int:
    """同样的价位与数量无论被拆成多少笔，净费都不超过此值。

    每笔 trade_fee 向上取整至多多出 1，笔数至多为最小步数。若最小一步的本金总落在账户精度上，每笔返还前的净费
    都是精度的正整数倍，返还不会被“净费非负”挡住，累积器始终小于一个精度单位；否则按每笔多付一个精度单位计。
    """
    if not fills:
        return 0
    k = rate(terms, "taker")
    model = ceil(sum((model_fee(k, p, c) for p, c in fills), Fraction(0)))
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


def buy_cost(fills: list[Level], terms: FeeTerms, precisions: tuple[int, ...], step_e2: int) -> Cost:
    """账户精度未确认时传入全部候选，取较贵者。"""
    fee = max(order_fee(fills, terms, q) for q in precisions)
    return Cost(sum(p * c for p, c in fills), fee, max(fee, *(fee_bound(fills, terms, q, step_e2) for q in precisions)))


def sale_proceeds(fills: list[Level], terms: FeeTerms, precisions: tuple[int, ...]) -> int:
    return sum(p * c for p, c in fills) - max(order_fee(fills, terms, q, sell=True) for q in precisions)
