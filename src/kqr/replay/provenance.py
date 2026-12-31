"""回放所用盘口的来源。

Event 与 sources 都可以由任何人构造：时刻范围成对且单调不等于有据，清单里的输入摘要也只是调用方的声明。
- replay_from_books  可信入口。自己打开标准层并核对摘要，撮合事件与策略所见的盘口都由它从同一份标准层给出。
                     只有它能给出“决策与撮合同源”的记录。
- verify_book_events 事后只核对撮合事件。策略当时实际读了什么，事后无从得知，因此记录明确写为未核验。
没有同源记录的运行只能作合成诊断，不得用于真实评估。记录本身不是签名，需要时以相同输入经入口重跑核对。
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from kqr.book.store import BookStore
from kqr.book.types import BookWindow
from kqr.core.canonical import digest, sha256
from kqr.replay.api import Account, AsOf, Event, Kind, Strategy, Venue
from kqr.replay.engine import ReplayConfig, ReplayResult, lines, plain, replay
from kqr.replay.timeline import book_events


class Unverified(RuntimeError):
    pass


def _covered(w: BookWindow, start_ns: int, end_ns: int, latency) -> None:
    """窗口须盖住从首次决策到最后一次请求到达。挂单持续更久的，由调用方把窗口取到挂单结束。"""
    if w.start_ns > start_ns or w.end_ns <= end_ns - 1 + latency["compute_ns"] + latency["send_ns"] + latency["jitter_ns"]:
        raise Unverified(f"{w.market} 的窗口没有盖住从首次决策到最后一次请求到达")


def _record(**fields) -> dict:
    record = {"schema": "book-provenance/1", **fields}
    return record | {"record_sha256": digest(record)}


def replay_from_books(
    config: ReplayConfig, root: Path, books_sha256: str, markets: Iterable[str], until_ns: int, events: Iterable[Event],
    sources: Mapping[str, AsOf], strategy: Strategy, venue: Venue, account: Account,
) -> tuple[ReplayResult, dict]:  # fmt: skip
    """由登记的标准层运行一次回放。events 与 sources 只给盘口以外的部分；盘口窗口为 [首次决策, until_ns)。

    config.inputs["book"] 可以不给，给了就须与实物相符。
    """
    books = BookStore(root)  # 自己打开，不接受调用方已打开、可能被替换过内容的对象
    actual = books.manifest["books_sha256"]
    if actual != books_sha256 or config.inputs.get("book", actual) != actual:
        raise Unverified("声明的标准层摘要与实物不符")
    if config.environment != books.environment:
        raise Unverified("回放与标准层的环境不同")
    if "book" in sources:
        raise Unverified("策略所见的盘口只能由本入口给出")
    markets = sorted(markets)
    if len(set(markets)) != len(markets):
        raise ValueError("市场重复")
    others = list(events)
    if bad := sorted({e.stream for e in others if e.kind in (Kind.BOOK, Kind.BOOK_INVALID) or e.stream.startswith("book:")}):
        raise Unverified(f"盘口事件只能由本入口给出：{', '.join(bad)}")
    windows, inputs = [], list(others)
    for m in markets:
        w, changes = books.window(m, config.start_ns, until_ns)
        _covered(w, config.start_ns, config.end_ns, plain(config.latency))
        windows.append(w)
        inputs += book_events((books.environment, m), changes)
    result = replay(replace(config, inputs={**config.inputs, "book": actual}), inputs, {**sources, "book": books}, strategy, venue, account)
    return result, _record(
        policy_book="same_store", books_sha256=actual, windows=[plain(w) for w in windows], replay_manifest_sha256=result.manifest_sha256,
        trace_sha256=result.trace_sha256, unverified_streams=sorted({e.stream for e in others}), unverified_sources=sorted(sources),
    )  # fmt: skip


def verify_book_events(manifest: Mapping, events: Iterable[Event], books: BookStore, windows: Sequence[BookWindow]) -> dict:
    """事后核对撮合事件出自该标准层。manifest 为回放清单，events 为该次回放的全部输入。任何一处不符即抛出 Unverified。

    由标准层按裁窗清单重取一遍，逐条比较，不相信事件与清单自带的内容。清单声明的策略盘口摘要须一致，但声明不能证明实际读取的内容。
    """
    events = sorted(events, key=lambda e: (e.stream, e.source_seq))
    if sha256(lines(plain(e) for e in events)) != manifest["events_sha256"]:
        raise Unverified("事件与回放清单的输入摘要不符")
    if manifest["environment"] != books.environment:
        raise Unverified("回放与标准层的环境不同")
    if manifest["inputs"].get("book") != books.manifest["books_sha256"]:
        raise Unverified("清单声明的策略盘口不是这份标准层")
    expected = []
    for w in windows:
        if w.books_sha256 != books.manifest["books_sha256"]:
            raise Unverified(f"{w.market} 的裁窗清单出自另一份标准层")
        again, changes = books.window(w.market, w.start_ns, w.end_ns)
        if again != w:
            raise Unverified(f"{w.market} 的裁窗清单与标准层重算的结果不符")
        _covered(w, manifest["start_ns"], manifest["end_ns"], manifest["latency"])
        expected += book_events((books.environment, w.market), changes)
    streams = {f"book:{w.market}" for w in windows}
    if len(streams) != len(windows):
        raise Unverified("同一市场给出了多份裁窗清单")
    actual = [e for e in events if e.kind in (Kind.BOOK, Kind.BOOK_INVALID) or e.stream in streams]
    if actual != sorted(expected, key=lambda e: (e.stream, e.source_seq)):
        raise Unverified("盘口事件与标准层按裁窗清单重算的结果不符")
    return _record(
        policy_book="unverified", books_sha256=books.manifest["books_sha256"], windows=[plain(w) for w in sorted(windows, key=lambda w: w.market)],
        replay_manifest_sha256=sha256(lines([manifest])), unverified_streams=sorted({e.stream for e in events} - streams), unverified_sources=sorted(manifest["inputs"]),
    )  # fmt: skip
