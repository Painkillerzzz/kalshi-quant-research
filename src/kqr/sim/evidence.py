"""证据等级：每个市场区间能支持哪些结论。

等级取该区间全部输入的最低档。坏区间不删除，留在分母里单列；不同等级的样本不合并成一个数字。
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import IntEnum, StrEnum

from kqr.sim.taker import PPM


class Grade(IntEnum):
    UNUSABLE = 0
    A = 1
    B = 2
    C = 3


class Claim(StrEnum):
    PROBABILITY = "probability"
    NEXT_QUOTE_SCENARIO = "next_quote_scenario"
    FILL_SCENARIO_BAND = "fill_scenario_band"
    """延迟与深度折扣下的成交与损益区间。"""
    FILL_ESTIMATE = "fill_estimate"
    """可复现的撮合估计。"""
    CAPACITY = "capacity"
    REAL_PRIORITY = "real_priority"
    NO_IMPACT_FILL = "no_impact_fill"


LOWEST: dict[Claim, Grade | None] = {
    Claim.PROBABILITY: Grade.A,
    Claim.NEXT_QUOTE_SCENARIO: Grade.A,
    Claim.FILL_SCENARIO_BAND: Grade.B,
    Claim.FILL_ESTIMATE: Grade.C,
    Claim.CAPACITY: Grade.C,
    Claim.REAL_PRIORITY: None,
    Claim.NO_IMPACT_FILL: None,
}
SCENARIOS = ("base", "latency_x2", "visible_size_half", "worse_one_tick", "joint")


class ClaimRefused(ValueError):
    pass


def require(claim: Claim, grade: Grade) -> None:
    """报告写出结论前调用，等级不足即拒绝。"""
    lowest = LOWEST[claim]
    if lowest is None:
        raise ClaimRefused(f"历史数据不能证明 {claim}")
    if grade < lowest:
        raise ClaimRefused(f"{claim} 需要 {lowest.name} 级，现有 {grade.name}")


@dataclass(frozen=True)
class Interval:
    """一个市场在 [start_ns, end_ns) 内具备的输入。"""

    market: str
    start_ns: int
    end_ns: int
    book: str  # continuous 快照加增量；snapshot 离散快照；none
    book_valid: bool
    trades: bool
    receive_times: bool
    rules_known: bool
    fee_status: str  # verified / scenario / unknown
    bars_and_labels: bool
    visibility: str  # V1 / V2 / V3

    def __post_init__(self):
        if self.end_ns <= self.start_ns or self.book not in ("continuous", "snapshot", "none") \
                or self.fee_status not in ("verified", "scenario", "unknown") or self.visibility not in ("V1", "V2", "V3"):
            raise ValueError(f"证据区间不合法: {self}")

    @property
    def duration_ns(self) -> int:
        return self.end_ns - self.start_ns

    @property
    def reasons(self) -> tuple[str, ...]:
        """达不到 C 级的全部原因。"""
        checks = (
            (self.visibility == "V3", "visibility_unknown"),
            (self.book == "none", "no_depth"),
            (self.book == "snapshot", "snapshots_only"),
            (not self.book_valid, "book_invalid"),
            (not self.trades, "no_trades"),
            (not self.receive_times, "no_receive_times"),
            (not self.rules_known, "rules_unknown"),
            (self.fee_status != "verified", f"fee_{self.fee_status}"),
        )
        return tuple(name for failed, name in checks if failed)

    @property
    def grade(self) -> Grade:
        if self.visibility == "V3":
            return Grade.UNUSABLE
        if not self.reasons:
            return Grade.C
        if self.book != "none" and self.book_valid and self.trades:
            return Grade.B
        return Grade.A if self.bars_and_labels else Grade.UNUSABLE


@dataclass(frozen=True)
class GradeShare:
    intervals: tuple[Interval, ...]
    duration_ns: int
    share_ppm: int


def by_grade(intervals: Iterable[Interval]) -> dict[Grade, GradeShare]:
    """按等级分列时长与占比，分母为全部区间。同一市场的区间不得重叠，否则时长会被重复计入。"""
    rows = sorted(intervals, key=lambda r: (r.market, r.start_ns))
    for a, b in zip(rows, rows[1:]):
        if a.market == b.market and b.start_ns < a.end_ns:
            raise ValueError(f"{a.market} 的证据区间重叠")
    total = sum(r.duration_ns for r in rows)
    out = {}
    for grade in sorted(Grade, reverse=True):
        mine = tuple(r for r in rows if r.grade is grade)
        duration = sum(r.duration_ns for r in mine)
        out[grade] = GradeShare(mine, duration, duration * PPM // total if total else 0)
    return out


def scenario_band(values: Mapping[str, int]) -> tuple[int, int]:
    """B 级只能报告区间，且标准情景缺一不可，避免只挑好看的。"""
    if missing := [name for name in SCENARIOS if name not in values]:
        raise ClaimRefused(f"缺少压力情景: {missing}")
    return min(values.values()), max(values.values())
