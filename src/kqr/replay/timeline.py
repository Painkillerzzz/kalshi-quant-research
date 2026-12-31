"""交易所线：把各来源的事件排成一条可执行的顺序，并为每条保留先后不确定的范围。

来源时间只到毫秒，有的消息没有来源时间，因此事件的真实时刻只知道落在 [earliest, settled) 内。事件在 settled
才无条件生效；在此之前到达的请求与它先后未知，由调度器按规则取舍。这样取舍只发生在请求到达的那一刻，不需要回滚。
"""

from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from kqr.replay.api import ACCOUNT_ONLY, Entity, Event, Kind, Tier


@dataclass(frozen=True, slots=True)
class Placed:
    event: Event
    earliest_ns: int
    settled_ns: int
    rank: int  # 来源的约定次序，只用于同刻排列，不声称真实先后


def by_stream(events: Iterable[Event]) -> dict[str, list[Event]]:
    streams: dict[str, list[Event]] = {}
    for e in events:
        streams.setdefault(e.stream, []).append(e)
    for name, rows in streams.items():
        rows.sort(key=lambda e: e.source_seq)
        if len({e.source_seq for e in rows}) != len(rows):
            raise ValueError(f"{name} 的源序号重复，先后不清")
    return dict(sorted(streams.items()))


def exchange_line(streams: dict[str, list[Event]], reverse: bool, stats: Counter) -> list[Placed]:
    out = []
    names = list(streams)[::-1] if reverse else list(streams)
    for rank, name in enumerate(names):
        rows = [e for e in streams[name] if e.kind not in ACCOUNT_ONLY]
        spans, latest = [], None
        for e in reversed(rows):  # 后一条的上界也是前一条的上界
            at, width = (e.available_at_ns, 1) if e.exchange_at_ns is None else (e.exchange_at_ns, e.exchange_precision_ns)
            latest = (at, at + width) if latest is None else (min(latest[0], at), min(latest[1], at + width))
            spans.append(latest)
        floor, blind, broken = None, True, None  # blind：此前没有盘口，或已断档；broken：该次断档
        for e, (known, until) in zip(rows, reversed(spans), strict=True):
            if e.exchange_at_ns is None:
                stats["untimed_events"] += 1
                # 断档期间不成交：恢复用的快照只在有证据存在时才算有，不能借“先后未知”提前到缺口之内
                earliest = known if blind else floor
                # 其后的来源时间早于发现断档，与次序矛盾，不能证明缺口内已恢复，只认快照自己收到的时刻
                if blind and broken and (broken.available_at_ns is None or known < broken.available_at_ns):
                    earliest = e.available_at_ns
            else:
                earliest = e.exchange_at_ns
                if blind and broken and earliest + e.exchange_precision_ns <= floor:  # 早于失效起点，同样与次序矛盾
                    stats["time_regressions"] += 1
                    earliest = floor if e.available_at_ns is None else max(floor, e.available_at_ns)
                if e.available_at_ns is not None and e.available_at_ns < earliest:
                    stats["available_before_source_time"] += 1
            if floor is not None and earliest < floor:
                stats["time_regressions"] += 1
                earliest = floor
            if e.earliest_ns is not None:
                earliest = e.earliest_ns if floor is None else max(floor, e.earliest_ns)
            floor = earliest
            if e.kind is Kind.BOOK_INVALID:
                blind, broken = True, e
            elif e.kind is Kind.BOOK:
                blind = False
            # 序号与来源时间矛盾时，以序号为准顺延
            settled = max(until, earliest + 1, out[-1].settled_ns if out and out[-1].event.stream == name else until)
            out.append(Placed(e, earliest, settled, rank))
    out.sort(key=lambda p: (p.settled_ns, p.rank, p.event.source_seq))
    return out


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


class EntityQueue:
    """某一市场尚未生效的事件。"""

    def __init__(self, rows: list[Placed]):
        self.rows, self.done = rows, 0
        self.width = max((p.settled_ns - p.earliest_ns for p in rows), default=0)

    def undecided(self, at_ns: int, applied: set[int]) -> list[Placed]:
        """与 at_ns 到达的请求先后未知的事件，按约定次序。"""
        while self.done < len(self.rows) and id(self.rows[self.done]) in applied:
            self.done += 1
        out = []
        for i in range(self.done, len(self.rows)):
            p = self.rows[i]
            if p.settled_ns - self.width > at_ns:
                break
            if p.earliest_ns <= at_ns and id(p) not in applied:
                out.append(p)
        return out


def book_events(entity: Entity, changes: Iterable) -> Iterator[Event]:
    """盘口模块 exchange_changes 的逐条转换。它只来自前向录制，所以档位恒为 V1。"""
    for c in changes:
        kind, payload = (Kind.BOOK, c.book) if c.book is not None else (Kind.BOOK_INVALID, {"cause": c.cause})
        yield Event(f"book:{entity[1]}", c.seq, kind, entity, c.exchange_at_ns, c.exchange_precision_ns, c.available_at_ns, Tier.V1, c.evidence_id, payload, c.earliest_ns)
