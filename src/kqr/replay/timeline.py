"""交易所线：把各来源的事件排成一条可执行的顺序，并为每条保留先后不确定的范围。

来源时间只到毫秒，有的消息没有来源时间，因此事件的真实时刻只知道落在 [earliest, settled) 内。事件在 settled
才无条件生效；在此之前到达的请求与它先后未知，由调度器按规则取舍。这样取舍只发生在请求到达的那一刻，不需要回滚。
"""

import heapq
from collections import Counter, deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass

from kqr.core.bounds import Seen, bounds
from kqr.replay.api import ACCOUNT_ONLY, Entity, Event, Kind, Tier
from kqr.replay.record import Tally


@dataclass(slots=True)
class Placed:
    event: Event
    earliest_ns: int
    settled_ns: int
    rank: int  # 来源的约定次序，只用于同刻排列，不声称真实先后
    applied: bool = False


@dataclass(frozen=True)
class Feed:
    """一个来源在一个市场上的事件，边读边回放，不全部读入内存。

    rows 按 source_seq 递增，每条都须带按全序列推出的时刻范围：流式读取时看不到后文，无法自行推断。只能迭代一次。
    """

    stream: str
    entity: Entity
    rows: Iterable[Event]


def by_stream(events: Iterable[Event]) -> dict[str, list[Event]]:
    streams: dict[str, list[Event]] = {}
    for e in events:
        streams.setdefault(e.stream, []).append(e)
    for name, rows in streams.items():
        rows.sort(key=lambda e: e.source_seq)
        if len({e.source_seq for e in rows}) != len(rows):
            raise ValueError(f"{name} 的源序号重复，先后不清")
    return dict(sorted(streams.items()))


class _Stream:
    """一个来源尚未生效的事件。只读到能判断当前时刻为止。"""

    def __init__(self, name: str, rank: int, rows: Iterable[tuple[Event, int, int]], stats: Counter, limit: int | None):
        self.name, self.rank, self.rows, self.stats, self.limit = name, rank, iter(rows), stats, limit
        self.peak = 0  # 同时留在内存里的最多条数
        self.buffer: deque[Placed] = deque()
        self.last = None

    def pull(self) -> bool:
        if (row := next(self.rows, None)) is None:
            return False
        if self.limit is not None and len(self.buffer) >= self.limit:
            raise TooManyUndecided(f"{self.name} 同时有超过 {self.limit} 条事件先后未决")
        e, earliest, settled = row
        if self.last and (earliest < self.last[0] or settled < self.last[1]):
            raise ValueError(f"{self.name} 给出的时刻范围与次序矛盾")
        self.last = earliest, settled
        if e.exchange_at_ns is None:
            self.stats["untimed_events"] += 1
        else:
            if e.exchange_at_ns < earliest:  # 与次序矛盾，已顺延
                self.stats["time_regressions"] += 1
            if e.available_at_ns is not None and e.available_at_ns < e.exchange_at_ns:
                self.stats["available_before_source_time"] += 1
        self.buffer.append(Placed(e, earliest, settled, self.rank))
        self.peak = max(self.peak, len(self.buffer))
        return True

    def head(self) -> tuple | None:
        if not self.buffer and not self.pull():
            return None
        p = self.buffer[0]
        return p.settled_ns, self.rank, p.event.source_seq, self

    def undecided(self, entity: Entity, at_ns: int) -> Iterator[Placed]:
        while (not self.buffer or self.buffer[-1].earliest_ns <= at_ns) and self.pull():
            pass
        for p in self.buffer:
            if p.earliest_ns > at_ns:
                break
            if not p.applied and p.event.entity == entity:
                yield p


def _order(p: Placed) -> tuple:
    return p.settled_ns, p.rank, p.event.source_seq


class TooManyUndecided(RuntimeError):
    """一个来源先后未决的事件超过限额。不能截断候选：少看一条，最差位置就可能取错。"""


class ExchangeLine:
    """交易所线：各来源按生效时刻归并。同一来源的时刻范围不随次序减小，所以每个来源只需看最前一条。"""

    def __init__(self, streams: Mapping[str, list[Event]], feeds: Sequence[Feed], digests: dict, reverse: bool, stats: Counter, limit: int | None = None):
        by_name = {f.stream: f for f in feeds}
        if len(by_name) != len(feeds) or by_name.keys() & streams.keys():
            raise ValueError("来源重复")
        self.heads: list[tuple] = []
        self.streams: list[_Stream] = []
        self.of: dict[Entity, list[_Stream]] = {}
        for rank, name in enumerate(sorted([*streams, *by_name], reverse=reverse)):
            if feed := by_name.get(name):
                entities, rows = {feed.entity}, _fed(feed, digests)
            else:
                market = [e for e in streams[name] if e.kind not in ACCOUNT_ONLY]
                entities, rows = {e.entity for e in market}, _spans(name, market)
            stream = _Stream(name, rank, rows, stats, limit)
            self.streams.append(stream)
            for entity in entities:
                self.of.setdefault(entity, []).append(stream)
            self._requeue(stream)

    def _requeue(self, stream: _Stream) -> None:
        if (head := stream.head()) is not None:
            heapq.heappush(self.heads, head)  # 名次各不相同，比较不会到达来源对象

    @property
    def peak(self) -> int:
        """单个来源的最大缓存条数。"""
        return max((s.peak for s in self.streams), default=0)

    def next_ns(self) -> int | None:
        return self.heads[0][0] if self.heads else None

    def settle(self, at_ns: int) -> Iterator[Placed]:
        """依次取出到 at_ns 已确定发生而尚未生效的事件。"""
        while self.heads and self.heads[0][0] <= at_ns:
            stream = heapq.heappop(self.heads)[3]
            p = stream.buffer.popleft()
            self._requeue(stream)
            if not p.applied:
                yield p

    def undecided(self, entity: Entity, at_ns: int) -> list[Placed]:
        """与 at_ns 到达的请求先后未知的事件，按约定次序。"""
        return sorted((p for s in self.of.get(entity, ()) for p in s.undecided(entity, at_ns)), key=_order)


def exchange_line(streams: Mapping[str, list[Event]], reverse: bool, stats: Counter) -> list[Placed]:
    """整条交易所线，供核对与小规模分析。"""
    line, out = ExchangeLine(streams, (), {}, reverse, stats), []
    while (at := line.next_ns()) is not None:
        out += line.settle(at)
    return out


def _spans(name: str, rows: list[Event]) -> Iterator[tuple[Event, int, int]]:
    given = {e.earliest_ns is not None for e in rows}
    if len(given) > 1:
        raise ValueError(f"{name} 只有部分事件给出时刻范围")
    if True in given:
        return ((e, e.earliest_ns, e.settled_ns) for e in rows)
    effect = {Kind.BOOK: "book", Kind.BOOK_INVALID: "invalid"}
    spans = bounds(Seen(e.exchange_at_ns, e.exchange_precision_ns, e.available_at_ns, effect.get(e.kind)) for e in rows)
    return ((e, *span) for e, span in zip(rows, spans, strict=True))


def _fed(feed: Feed, digests: dict) -> Iterator[tuple[Event, int, int]]:
    seq, tally = None, digests.setdefault(feed.stream, Tally())
    for e in feed.rows:
        if (e.stream, e.entity) != (feed.stream, feed.entity) or e.kind in ACCOUNT_ONLY or e.earliest_ns is None:
            raise ValueError(f"{feed.stream} 混入别的来源、市场或账户事件，或没有给出时刻范围")
        if seq is not None and e.source_seq <= seq:
            raise ValueError(f"{feed.stream} 的源序号没有递增")
        seq = e.source_seq
        tally.add(e)
        yield e, e.earliest_ns, e.settled_ns


def account_line(streams: dict[str, list[Event]], feed_stress_ns: int, reverse: bool, stats: Counter) -> list[tuple[int, Event]]:
    """结算类事件按本方可见时刻送达账户。没有可见证据的不投递：不能替它编一个时刻。"""
    out = []
    for rank, (_, rows) in enumerate(sorted(streams.items(), reverse=reverse)):
        last = None
        for e in rows:
            if e.kind not in ACCOUNT_ONLY:
                continue
            if e.available_at_ns is None:
                stats["undelivered_account_events"] += 1
                continue
            at = max(e.available_at_ns, e.exchange_at_ns or e.available_at_ns) + feed_stress_ns
            last = at if last is None else max(last, at)
            out.append((last, rank, e.source_seq, e))
    return [(at, e) for at, _, _, e in sorted(out, key=lambda x: x[:3])]


def book_events(entity: Entity, changes: Iterable) -> Iterator[Event]:
    """盘口模块 exchange_changes 的逐条转换。它只来自前向录制，所以档位恒为 V1。"""
    for c in changes:
        kind, payload = (Kind.BOOK, c.book) if c.book is not None else (Kind.BOOK_INVALID, {"cause": c.cause})
        yield Event(f"book:{entity[1]}", c.seq, kind, entity, c.exchange_at_ns, c.exchange_precision_ns, c.available_at_ns, Tier.V1, c.evidence_id, payload, c.earliest_ns, c.settled_ns)


def book_feed(entity: Entity, changes: Iterable) -> Feed:
    return Feed(f"book:{entity[1]}", entity, book_events(entity, changes))
