"""核验回放用的盘口事件确实出自某份标准层。

Event 可以由任何人构造，时刻范围成对且单调不等于有据。这里不相信事件自带的任何内容：由打开时已核对摘要的
标准层按裁窗清单重新取一遍，逐条相等才算核验通过。没有核验记录的运行只能作合成诊断，不得用于真实评估。
"""

from collections.abc import Iterable, Mapping, Sequence

from kqr.book.store import BookStore
from kqr.book.types import BookWindow
from kqr.core.canonical import digest, sha256
from kqr.replay.api import Event, Kind
from kqr.replay.engine import lines, plain
from kqr.replay.timeline import book_events


class Unverified(RuntimeError):
    pass


def verify_book_inputs(manifest: Mapping, events: Iterable[Event], books: BookStore, windows: Sequence[BookWindow]) -> dict:
    """manifest 为回放清单，events 为该次回放的全部输入。任何一处不符即抛出 Unverified，通过则返回可存档的核验记录。"""
    events = sorted(events, key=lambda e: (e.stream, e.source_seq))
    if sha256(lines(plain(e) for e in events)) != manifest["events_sha256"]:
        raise Unverified("事件与回放清单的输入摘要不符")
    if manifest["environment"] != books.environment:
        raise Unverified("回放与标准层的环境不同")
    if manifest["inputs"].get("book") != books.manifest["books_sha256"]:
        raise Unverified("策略所见的盘口不是这份标准层")
    latency = manifest["latency"]
    last_arrival = manifest["end_ns"] - 1 + latency["compute_ns"] + latency["send_ns"] + latency["jitter_ns"]
    expected = []
    for w in windows:
        if w.books_sha256 != books.manifest["books_sha256"]:
            raise Unverified(f"{w.market} 的裁窗清单出自另一份标准层")
        again, changes = books.window(w.market, w.start_ns, w.end_ns)
        if again != w:
            raise Unverified(f"{w.market} 的裁窗清单与标准层重算的结果不符")
        if w.start_ns > manifest["start_ns"] or w.end_ns <= last_arrival:
            raise Unverified(f"{w.market} 的窗口没有盖住从首次决策到最后一次请求到达")
        expected += book_events((books.environment, w.market), changes)
    streams = {f"book:{w.market}" for w in windows}
    if len(streams) != len(windows):
        raise Unverified("同一市场给出了多份裁窗清单")
    actual = [e for e in events if e.kind in (Kind.BOOK, Kind.BOOK_INVALID) or e.stream in streams]
    if actual != sorted(expected, key=lambda e: (e.stream, e.source_seq)):
        raise Unverified("盘口事件与标准层按裁窗清单重算的结果不符")
    record = {
        "schema": "book-provenance/1", "events_sha256": manifest["events_sha256"], "replay_manifest_sha256": sha256(lines([manifest])),
        "books_sha256": books.manifest["books_sha256"], "windows": [plain(w) for w in sorted(windows, key=lambda w: w.market)],
        "unverified_streams": sorted({e.stream for e in events} - streams),
    }  # fmt: skip
    return record | {"record_sha256": digest(record)}
