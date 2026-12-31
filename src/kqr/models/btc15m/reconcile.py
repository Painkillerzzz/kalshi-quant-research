"""逐份复算结算值，确定舍入方式、窗口端点与每秒取点。只产出份数，不输出任何真实数值。

判据：某一种口径与交易所公布值逐份全部一致，且至少复算出一份，才算相符。多种口径同时相符时全部列出，
说明现有样本分不开它们，不能任选一种。本地缺点或冲突的合约记为未能复算，留在分母里。
"""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import product

from kqr.core.canonical import fixed
from kqr.models.btc15m.settlement import SAMPLES, mean_of, round_e2, window_seconds

SAMPLINGS = ("on_second", "last_in_second", "all_points")
POINTS_PER_SECOND = 5  # 历史接口的频率；all_points 据此判断是否齐全
STEP_MS = 1000 // POINTS_PER_SECOND


@dataclass(frozen=True)
class Candidate:
    """on_second 取整秒点；last_in_second 取该秒内最后一点；all_points 取窗口内全部点。"""
    sampling: str
    endpoint: str
    rounding: str


CANDIDATES = tuple(Candidate(*c) for c in product(SAMPLINGS, ("close_inclusive", "close_exclusive"), ("half_up", "half_even", "down")))


@dataclass(frozen=True)
class Settled:
    """交易所公布的结果，保留原文。"""
    ticker: str
    open_s: int
    close_s: int
    floor_strike_raw: str
    expiration_value_raw: str
    result: str


@dataclass
class Row:
    matched: int = 0
    mismatched: int = 0
    target_mismatched: int = 0  # 目标价与开盘前窗口的复算值不符，不影响是否相符的判定
    unresolved: Counter = field(default_factory=Counter)


@dataclass(frozen=True)
class Report:
    contracts: int
    unusable: Counter  # 公布值缺失或格式出乎意料，无法比较
    result_mismatched: int  # 公布的结果与“公布值 ≥ 目标价”不符
    rows: Mapping[Candidate, Row]

    @property
    def consistent(self) -> tuple[Candidate, ...]:
        return tuple(c for c, r in self.rows.items() if r.matched and not r.mismatched)


class Unresolved(Exception):
    pass


def sample(table: Mapping[int, str | None], end_s: int, sampling: str, endpoint: str) -> list[Decimal]:
    """table 为源毫秒 → 数值原文，同一毫秒有冲突时为空值。"""
    if sampling == "all_points":
        shift = STEP_MS if endpoint == "close_inclusive" else 0
        start = (end_s - SAMPLES) * 1000 + shift
        keys = range(start, start + SAMPLES * 1000, STEP_MS)
    else:
        offset = 1000 - STEP_MS if sampling == "last_in_second" else 0
        keys = [s * 1000 + offset for s in window_seconds(end_s, endpoint)]
    if any(k not in table for k in keys):
        raise Unresolved("local_incomplete")
    if any(table[k] is None for k in keys):
        raise Unresolved("local_conflict")
    return [Decimal(table[k]) for k in keys]


def _published(raw: str) -> int:
    if not raw:
        raise Unresolved("no_published_value")
    try:
        return fixed(raw, 2)
    except ValueError:
        raise Unresolved("unexpected_precision") from None


def reconcile(points: Iterable[tuple[int, str]], contracts: list[Settled]) -> Report:
    table = {}
    for ms, text in points:
        table[ms] = text if table.setdefault(ms, text) == text else None
    means, rows, unusable, wrong = {}, {c: Row() for c in CANDIDATES}, Counter(), 0

    def value(c: Candidate, end_s: int) -> int:
        """相邻合约共用窗口，三种舍入共用均值，只算一次。"""
        key = end_s, c.sampling, c.endpoint
        if key not in means:
            try:
                means[key] = mean_of(sample(table, *key))
            except Unresolved as e:
                means[key] = e
        if isinstance(means[key], Unresolved):
            raise means[key]
        return round_e2(means[key], c.rounding)

    for m in contracts:
        try:
            target, final = _published(m.floor_strike_raw), _published(m.expiration_value_raw)
        except Unresolved as e:
            unusable[str(e)] += 1
            continue
        wrong += m.result != ("yes" if final >= target else "no")
        for c, row in rows.items():
            try:
                if value(c, m.close_s) == final:
                    row.matched += 1
                else:
                    row.mismatched += 1
            except Unresolved as e:
                row.unresolved[str(e)] += 1
            try:
                row.target_mismatched += value(c, m.open_s) != target
            except Unresolved:
                pass
    return Report(len(contracts), unusable, wrong, rows)
