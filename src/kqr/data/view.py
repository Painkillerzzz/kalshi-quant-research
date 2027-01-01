"""绑定决策时刻的只读视图，以及用它构建切片。

批量构建与逐时点查询走同一个函数 build_slice，所以同样的可见输入必定得到同样的切片。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import replace
from multiprocessing import get_context
from typing import Protocol

from kqr.core.visibility import Answer, Fact, FactTable
from kqr.data.types import DecisionView, Extractor, Slice, Stamp, UniverseRow


class Facts(Protocol):
    """一类实体的数据源。kqr.core.visibility.FactTable 即满足；盘口另有 trades_as_of，没有 each_as_of。"""

    def as_of(self, entity: tuple[str, ...], decision_time_ns: int, *, max_age_ns: int | None, min_tier: str = "V2") -> Answer: ...


def bind(sources: Mapping[str, Facts], environment: str, now_ns: int) -> DecisionView:
    """sources 的键为实体的第二项，例如 book、contract、index、forecast。

    环境与时刻留在闭包里，视图上没有可改写的属性，也没有接受时刻的入口；这防误用，不防有意绕过。
    """
    if type(now_ns) is not int:
        raise ValueError("决策时刻须为整数纳秒")

    def source(entity: tuple[str, ...]) -> Facts:
        if entity[0] != environment:
            raise ValueError("不得查询其他环境")
        if entity[1] not in sources:
            raise KeyError(f"没有接入这类数据: {entity[1]}")
        return sources[entity[1]]

    class View:
        __slots__ = ()

        @property
        def now_ns(self) -> int:
            return now_ns

        def as_of(self, entity, *, max_age_ns, min_tier="V2"):
            return source(entity).as_of(entity, now_ns, max_age_ns=max_age_ns, min_tier=min_tier)

        def each_as_of(self, entity, *, since=None, until=None, min_tier="V2"):
            return source(entity).each_as_of(entity, now_ns, since=since, until=until, min_tier=min_tier)

        def trades(self, market, *, since_ns=None):
            return source((environment, "book", market)).trades_as_of(market, now_ns, since_ns=since_ns)

        def book_at(self, market, at_ns, *, max_age_ns):
            if type(at_ns) is not int or at_ns > now_ns:
                raise ValueError("只能查询决策时刻及以前的盘口")
            entity = environment, "book", market
            return source(entity).as_of(entity, at_ns, max_age_ns=max_age_ns)

    return View()


def build_slice(row: UniverseRow, extractor: Extractor, sources: Mapping[str, Facts], snapshot_id: str, *, exploratory: bool = False) -> Slice:
    s = row.sample
    if not row.selected:
        raise ValueError(f"样本已放弃: {row.excluded}")
    terms, values, sequences = extractor.extract(row, bind(sources, s.environment, s.decision_time_ns))
    piece = Slice(s, snapshot_id, extractor.features.feature_version, row.group_id, terms, values, sequences, exploratory)
    extractor.features.check(piece)
    return piece


def in_order(rows: Iterable[UniverseRow]) -> list[UniverseRow]:
    out = sorted(rows, key=lambda r: (r.sample.decision_time_ns, r.sample.sample_id))
    if len({r.sample.sample_id for r in out}) != len(out):
        raise ValueError("样本全集有重复的样本键")
    return out


Opened = tuple[Extractor, Mapping[str, Facts]]


def build(rows: Iterable[UniverseRow], open_inputs: Callable[[], Opened], snapshot_id: str, *, exploratory: bool = False, jobs: int = 1, chunk: int = 64) -> Iterator[Slice]:
    """按 (决策时刻, sample_id) 的次序逐个给出入选样本的切片，结果与进程数无关。

    open_inputs 打开特征构建与数据源，每个进程各调用一次，多进程时须为可导入的函数或其 functools.partial。
    """
    if type(jobs) is not int or jobs < 1 or chunk < 1:
        raise ValueError("进程数与分块须为正整数")
    picked = [r for r in in_order(rows) if r.selected]
    if jobs == 1:
        extractor, sources = open_inputs()
        yield from (build_slice(r, extractor, sources, snapshot_id, exploratory=exploratory) for r in picked)
        return
    with get_context("spawn").Pool(jobs, _start, (open_inputs, snapshot_id, exploratory)) as pool:
        yield from pool.imap(_one, picked, chunk)


_inputs: tuple = ()


def _start(open_inputs, snapshot_id, exploratory) -> None:
    global _inputs
    _inputs = (*open_inputs(), snapshot_id, exploratory)


def _one(row: UniverseRow) -> Slice:
    return build_slice(row, *_inputs[:3], exploratory=_inputs[3])


# ---- 由查询答案得到证据标记 ----


def stamp_of(answer: Answer, **times) -> Stamp | None:
    """答案的证据与可见时刻。没有任何可见证据时为空。times 为来源时刻、修订等 Stamp 的其余字段。

    龄期起点取答案自带的；盘口答案把它写在簿里，即最后被证明连续的时刻。
    """
    if answer.evidence_id is None:
        return None
    at = (None, answer.available_at_ns) if answer.tier == "V3" else (answer.available_at_ns, None)
    age = answer.age_from_ns if answer.age_from_ns is not None else getattr(answer.value, "proved_at_ns", None)
    return Stamp((answer.evidence_id, *answer.related_evidence), answer.tier, *at, **({"age_from_ns": age, "basis": "query"} | times))


def merged(stamps: Iterable[Stamp], *, age_from_ns: int | None = None) -> Stamp:
    """由多项证据推导的量：可见时刻取最晚，档位取最低。来源时刻取最晚的一项，收到与齐套时刻不再适用。

    各项的限龄可以不同，所以龄期起点由调用方指明，限龄的特征不指明就通不过清单核对。
    """
    rows = list(stamps)
    tier, at = max(s.tier for s in rows), max(s.visible_at_ns for s in rows)
    ids = tuple(dict.fromkeys(e for s in rows for e in s.evidence_ids))
    times = [s.source_time_ns for s in rows if s.source_time_ns is not None]
    return Stamp(ids, tier, *((None, at) if tier == "V3" else (at, None)), source_time_ns=max(times, default=None), age_from_ns=age_from_ns, basis="derived")


class Assumed:
    """把没有可见时间证据的事实按假定延迟排入时间线，只供探索。答案一律标为 V3，因此只能进入探索切片。

    visible_from(fact) 给出该事实的假定可见时刻，口径须写进清单的 config。查询须明写 min_tier="V3"。
    """

    def __init__(self, facts: Iterable[Fact], visible_from: Callable[[Fact], int]):
        self._table = FactTable(replace(f, tier="V2", available_at_ns=visible_from(f)) for f in facts)

    @staticmethod
    def _marked(a: Answer) -> Answer:
        return a if a.tier is None else replace(a, tier="V3")

    @staticmethod
    def _require(min_tier: str) -> None:
        if min_tier != "V3":
            raise ValueError('假定时刻的数据须以 min_tier="V3" 查询')

    def as_of(self, entity, decision_time_ns, *, max_age_ns, min_tier="V2") -> Answer:
        self._require(min_tier)
        return self._marked(self._table.as_of(entity, decision_time_ns, max_age_ns=max_age_ns))

    def each_as_of(self, entity, decision_time_ns, *, since=None, until=None, min_tier="V2"):
        self._require(min_tier)
        return tuple((slot, self._marked(a)) for slot, a in self._table.each_as_of(entity, decision_time_ns, since=since, until=until))
