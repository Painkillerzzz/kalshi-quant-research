"""结算状态矩阵：把最终值的整条数轴切成有限个状态，再加上规则允许的异常结算。

数轴在每个行权价处切开，行权点与相邻开区间各成一态，因此等号归属、空隙与重叠都由比较符直接算出，不靠市场标题推断。
"""

from dataclasses import dataclass
from fractions import Fraction

ONE_E4 = 10_000

# 规则没有排除、因而必须计入的情形。off_grid 是数值状态，其余是结算方式。依据见 research/structure-scan.md。
SETTLEMENT_KINDS = ("off_grid", "no_data", "split", "refund")
EXECUTION_KIND = "non_atomic"

_TESTS = {
    "less": lambda x, lo, hi: x < hi,
    "less_or_equal": lambda x, lo, hi: x <= hi,
    "greater": lambda x, lo, hi: x > lo,
    "greater_or_equal": lambda x, lo, hi: x >= lo,
    "between": lambda x, lo, hi: lo <= x <= hi,
}


@dataclass(frozen=True)
class State:
    label: str
    kind: str  # grid 或 off_grid：区间内是否存在来源通常报告的数值
    yes: tuple[int, ...]  # 各合约 YES 是否兑付


@dataclass(frozen=True)
class Evidence:
    """排除某种情形的依据，只对注明的环境与条款原文有效。"""

    environment: str
    terms_sha256: str
    ref: str


def strikes(contract: dict) -> tuple[Fraction | None, Fraction | None]:
    return tuple(None if contract[k] is None else Fraction(contract[k]) for k in ("floor_strike_raw", "cap_strike_raw"))


def state_matrix(contracts: list[dict], value_step: Fraction = Fraction(1)) -> list[State]:
    """value_step 是来源通常报告的最小刻度。条款按来源完整精度判定，所以刻度之外的值单列为 off_grid，不删除。"""
    bounds = [strikes(c) for c in contracts]
    cuts = sorted({x for pair in bounds for x in pair if x is not None})

    def state(label, x, on_grid):
        yes = tuple(int(_TESTS[c["strike_type"]](x, *b)) for c, b in zip(contracts, bounds, strict=True))
        return State(label, "grid" if on_grid else "off_grid", yes)

    out = [state(f"(-inf, {cuts[0]})", cuts[0] - 1, True)]
    for i, low in enumerate(cuts):
        out.append(state(str(low), low, (low / value_step).denominator == 1))
        if i + 1 == len(cuts):
            out.append(state(f"({low}, +inf)", low + 1, True))
        else:
            high = cuts[i + 1]
            next_on_grid = (low // value_step + 1) * value_step
            out.append(state(f"({low}, {high})", (low + high) / 2, next_on_grid < high))
    return out


def leg_payouts(states: list[State], legs: list[tuple[int, str]]) -> dict[str, list[tuple[int, ...]]]:
    """各数值状态下每条腿每张的兑付（e4），按 kind 分组并去重。"""
    out = {"grid": [], "off_grid": []}
    for s in states:
        row = tuple(ONE_E4 * (s.yes[i] if side == "yes" else 1 - s.yes[i]) for i, side in legs)
        if row not in out[s.kind]:
            out[s.kind].append(row)
    return out


def worst_payout(kind: str, payouts: dict, counts: list[int], principals: list[int], value_kinds: tuple[str, ...]) -> int:
    """某类情形下组合的最低兑付（e6）。

    no_data   各合约按交易所酌情认定的最后公允价结算，彼此没有约束，各腿下界为零。
    split     各合约依据不同的最终值判定，各腿分别取自己最差的数值状态。
    refund    任意若干腿退回本金、其余正常结算，费用不退。
    """
    if kind in ("grid", "off_grid"):
        return min((sum(p * c for p, c in zip(row, counts, strict=True)) for row in payouts[kind]), default=None)
    rows = [row for k in value_kinds for row in payouts[k]]
    if kind == "no_data":
        return 0
    if kind == "split":
        return sum(min(row[i] for row in rows) * c for i, c in enumerate(counts))
    if kind == "refund":
        return min(sum(min(p * c, own) for p, c, own in zip(row, counts, principals, strict=True)) for row in rows)
    raise ValueError(f"未知情形: {kind}")
