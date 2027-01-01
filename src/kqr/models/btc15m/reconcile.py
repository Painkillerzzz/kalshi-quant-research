"""逐份复算结算值，确定舍入方式、窗口端点与每秒取点。只产出份数，不输出任何真实数值。

两层结论不可混用：
- consistent  诊断用。至少相符一份且没有反例的口径，可能只是样本太少或覆盖不全。
- determined  全部合约、全部口径都可比较，且唯一一种与每一份都一致。否则为空，不任选。
本地缺点或冲突的合约记为未能复算，留在分母里。结果与目标价的异常另计，未解释之前即使口径确定也不得认证。

取点先按源时间定出毫秒窗口，再在窗口内按秒分桶。窗口之外的点不影响该窗口的任何结果。
"""

from bisect import bisect_left
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import product

from kqr.core.canonical import fixed
from kqr.models.btc15m.settlement import SAMPLES, mean_of, round_e2

SAMPLINGS = ("first", "last", "all")
POINTS_PER_SECOND = 5  # 历史接口的频率。每桶恰好这么多点才算齐全，否则无法断定哪一点是该秒的首末点


@dataclass(frozen=True)
class Candidate:
    """窗口内每秒取首点、末点或全部点。

    左开右闭时每桶为 (s−1, s]，末点即整秒点；左闭右开时每桶为 [s, s+1)，首点即整秒点。所以“整秒取点”不另列。
    """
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
    target_unresolved: int = 0
    target_anomalies: set[int] = field(default_factory=set)  # 合约在输入中的序号，只供去重，不写进报告


@dataclass(frozen=True)
class Report:
    contracts: int
    unusable: Counter  # 公布值缺失或格式出乎意料，无法比较
    result_mismatched: int  # 公布的结果与“公布值 ≥ 目标价”不符
    rows: Mapping[Candidate, Row]
    result_anomalies: frozenset[int]

    @property
    def consistent(self) -> tuple[Candidate, ...]:
        return tuple(c for c, r in self.rows.items() if r.matched and not r.mismatched)

    @property
    def determined(self) -> Candidate | None:
        complete = self.contracts and not self.unusable and not any(r.unresolved for r in self.rows.values())
        return self.consistent[0] if complete and len(self.consistent) == 1 else None

    @property
    def anomaly_items(self) -> int | None:
        """口径确定后仍待解释的项数：结果与公布值不符，或目标价与开盘前窗口不符、无法核对。一份合约可有两项。"""
        if self.determined is None:
            return None
        row = self.rows[self.determined]
        return self.result_mismatched + row.target_mismatched + row.target_unresolved

    @property
    def anomalous_contracts(self) -> int | None:
        """至少有一项异常的合约份数，已去重，可作异常比例的分子。"""
        return None if self.determined is None else len(self.result_anomalies | self.rows[self.determined].target_anomalies)


class Unresolved(Exception):
    pass


Points = tuple[list[int], list[str | None]]


def index(points: Iterable[tuple[int, str]]) -> Points:
    """按源毫秒升序的时刻与数值原文。同一毫秒出现不同原文时，数值记为空。"""
    table = {}
    for ms, text in points:
        table[ms] = text if table.setdefault(ms, text) == text else None
    keys = sorted(table)
    return keys, [table[k] for k in keys]


def buckets(points: Points, end_s: int, endpoint: str) -> list[list[str]]:
    """窗口内逐秒的点，按源时间升序。"""
    keys, values = points
    start = (end_s - SAMPLES) * 1000 + (1 if endpoint == "close_inclusive" else 0)  # 毫秒为整数，(a, b] 即 [a+1, b+1)
    out = [[] for _ in range(SAMPLES)]
    for i in range(bisect_left(keys, start), bisect_left(keys, start + SAMPLES * 1000)):
        out[(keys[i] - start) // 1000].append(values[i])
    if any(v is None for b in out for v in b):
        raise Unresolved("local_conflict")
    if any(len(b) < POINTS_PER_SECOND for b in out):
        raise Unresolved("local_incomplete")
    if any(len(b) > POINTS_PER_SECOND for b in out):
        raise Unresolved("unexpected_frequency")
    return out


def sample(points: Points, end_s: int, sampling: str, endpoint: str) -> list[Decimal]:
    pick = {"first": slice(0, 1), "last": slice(-1, None), "all": slice(None)}[sampling]
    return [Decimal(v) for b in buckets(points, end_s, endpoint) for v in b[pick]]


def _published(raw: str) -> int:
    if not raw:
        raise Unresolved("no_published_value")
    try:
        return fixed(raw, 2)
    except ValueError:
        raise Unresolved("unexpected_precision") from None


@dataclass(frozen=True)
class Readiness:
    unusable: Counter
    comparable: int
    target_comparable: int


def readiness(points: Iterable[tuple[int, str]], contracts: list[Settled], c: Candidate) -> Readiness:
    """样本外比对之前只查数据：冻结的口径下，有几份的结算值与目标价可以比。

    只看公布值的格式与窗口内的点是否齐全，不求均值，也不与公布值比较，所以结果与相符与否无关。口径必须给定，不得由数据选出。
    """
    table, unusable, gaps = index(points), Counter(), {}

    def usable(end_s: int) -> bool:
        if end_s not in gaps:
            try:
                gaps[end_s] = bool(sample(table, end_s, c.sampling, c.endpoint))
            except Unresolved:
                gaps[end_s] = False
        return gaps[end_s]

    closing = opening = 0
    for m in contracts:
        try:
            _published(m.floor_strike_raw), _published(m.expiration_value_raw)
        except Unresolved as e:
            unusable[str(e)] += 1
            continue
        closing += usable(m.close_s)
        opening += usable(m.open_s)
    return Readiness(unusable, closing, opening)


def reconcile(points: Iterable[tuple[int, str]], contracts: list[Settled]) -> Report:
    table = index(points)
    means, rows, unusable, wrong = {}, {c: Row() for c in CANDIDATES}, Counter(), set()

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

    for i, m in enumerate(contracts):
        try:
            target, final = _published(m.floor_strike_raw), _published(m.expiration_value_raw)
        except Unresolved as e:
            unusable[str(e)] += 1
            continue
        if m.result != ("yes" if final >= target else "no"):
            wrong.add(i)
        for c, row in rows.items():
            try:
                if value(c, m.close_s) == final:
                    row.matched += 1
                else:
                    row.mismatched += 1
            except Unresolved as e:
                row.unresolved[str(e)] += 1
            try:
                if value(c, m.open_s) == target:
                    continue
                row.target_mismatched += 1
            except Unresolved:
                row.target_unresolved += 1
            row.target_anomalies.add(i)
    return Report(len(contracts), unusable, len(wrong), rows, frozenset(wrong))
