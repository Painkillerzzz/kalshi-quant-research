"""结算状态矩阵：把最终值的整条数轴切成有限个状态，再加上规则允许的异常结算。

数轴在每个行权价处切开，行权点与相邻开区间各成一态，因此等号归属、空隙与重叠都由比较符直接算出，不靠市场标题推断。
"""

from dataclasses import dataclass
from fractions import Fraction
from math import sumprod

from kqr.catalog.types import Contract
from kqr.core.strict import strict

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


def blank(ref) -> bool:
    """出处是否等于没有写。所有出处与证据标识共用此规则。"""
    return not isinstance(ref, str) or not ref.strip()


@dataclass(frozen=True)
@strict
class Evidence:
    """排除某一种情形的依据。只证明 claim 这一项，只对注明的环境、条款原文与时段有效。

    历史频数不是依据：没见过小数最终值，不等于规则不允许。
    """

    claim: str
    environment: str
    terms_sha256: str
    ref: str  # 文件或公告
    locator: str  # 具体条款。同一条款不能证明两件事
    valid_from_ns: int
    valid_to_ns: int
    status: str  # verified 须由他人独立核验；assumed 只用于条件情景，不升级结论
    verified_by: str | None = None
    verified_at_ns: int | None = None
    value_step: str | None = None  # off_grid 必填：规则写明的结算精度或取整刻度
    endpoints_verified: bool = False  # off_grid 必须为真：取整后的端点归属已逐一核对
    mechanism: str | None = None  # non_atomic 必填：保证多腿同时成交的执行机制

    def problem(self, kind: str, environment: str, terms_sha256: str, value_step: Fraction) -> str | None:
        """依据本身能否证明 kind。时效另见 timing。"""
        if self.claim != kind:
            return f"依据证明的是 {self.claim}"
        if (self.environment, self.terms_sha256) != (environment, terms_sha256):
            return "环境或条款版本不符"
        if blank(self.ref) or blank(self.locator):
            return "没有指明出处"
        if self.valid_to_ns <= self.valid_from_ns:
            return "有效时段为空"
        if self.status not in ("verified", "assumed"):
            return "核验状态未知"
        if self.status == "verified" and (blank(self.verified_by) or self.verified_at_ns is None):
            return "没有核验人或核验时间"
        if kind == "off_grid" and (self.value_step is None or Fraction(self.value_step) != value_step or self.endpoints_verified is not True):
            return "没有证明结算精度与端点归属"
        if kind == EXECUTION_KIND and blank(self.mechanism):
            return "没有给出执行机制"
        return None

    def timing(self, decision_ns: int) -> str | None:
        if decision_ns < self.valid_from_ns:
            return "not_yet_effective"
        if decision_ns >= self.valid_to_ns:
            return "expired"
        if self.status == "verified" and self.verified_at_ns > decision_ns:
            return "verified_after_decision"
        return None


def strikes(contract: Contract) -> tuple[Fraction | None, Fraction | None]:
    d = contract.definition
    return tuple(None if x is None else Fraction(x) for x in (d.floor_strike, d.cap_strike))


def state_matrix(contracts: list[Contract], value_step: Fraction = Fraction(1)) -> list[State]:
    """value_step 是来源通常报告的最小刻度。条款按来源完整精度判定，所以刻度之外的值单列为 off_grid，不删除。"""
    bounds = [strikes(c) for c in contracts]
    cuts = sorted({x for pair in bounds for x in pair if x is not None})

    def state(label, x, on_grid):
        yes = tuple(int(_TESTS[c.comparison](x, *b)) for c, b in zip(contracts, bounds, strict=True))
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
        return min([sumprod(row, counts) for row in payouts[kind]], default=None)
    rows = [row for k in value_kinds for row in payouts[k]]
    if kind == "no_data":
        return 0
    if kind == "split":
        return sumprod(map(min, *rows), counts) if len(rows) > 1 else sumprod(rows[0], counts)
    if kind == "refund":
        return min([sum([min(p * c, own) for p, c, own in zip(row, counts, principals, strict=True)]) for row in rows])
    raise ValueError(f"未知情形: {kind}")
