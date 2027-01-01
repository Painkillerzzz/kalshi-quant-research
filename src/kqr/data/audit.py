"""盘口的事后质量认证：重走一遍特征构建，核对它实际查过的每个时刻，结果写成 AuditRow。

认证用到决策之后才知道的事，例如录制时钟回拨、收到偏晚，因此只供评估分层与报告：
不改写切片，不作特征，也不用来增减样本。只供离线使用，禁用范围与 hindsight 相同。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from typing import Protocol

from kqr.core.visibility import Answer
from kqr.data.hindsight import AuditRow
from kqr.data.types import UniverseRow
from kqr.data.view import Facts, Opened, build_slice, in_order

UNPROVEN = ("outside_records", "unproven_tail", "received_untimed")


class CertifiedBooks(Facts, Protocol):
    """kqr.book.store.BookStore 即满足。"""

    def lane_doubt(self, market: str, lane: str, at_ns: int) -> str | None: ...


class _Watched:
    """原样转交查询，另记下问过的市场与时刻，以及得到的是哪一路的簿，或没有得到的原因。"""

    def __init__(self, books: CertifiedBooks):
        self._books, self.asked, self.trades = books, {}, False

    def as_of(self, entity, decision_time_ns, **kw):
        a = self._books.as_of(entity, decision_time_ns, **kw)
        why = None if a.ok or a.detail == "book_closed" else a.detail or a.reason  # 已证明收盘，不是漏收
        self.asked[entity[2], decision_time_ns, a.value.lane if a.ok else None, why] = None
        return a

    def trades_as_of(self, market, decision_time_ns, *, since_ns=None):
        self.trades = True
        return self._books.trades_as_of(market, decision_time_ns, since_ns=since_ns)


def _judge(books: CertifiedBooks, market: str, at: int, lane: str | None, why: str | None) -> str | None:
    """不能认证的原因。须是在当时的龄期上限下实际读到的那一路有效，不以事后有效的另一路代替。"""
    return why if lane is None else (books.lane_doubt(market, lane, at) or "").removeprefix("invalid_book:") or None


def audit(rows: Iterable[UniverseRow], open_inputs: Callable[[], Opened], snapshot_id: str, method: str, *, source: str = "book", exploratory: bool = False) -> Iterator[AuditRow]:
    """逐个入选样本给出 source 的认证。查过逐笔的另给一行 “source.trades”：盘口连续不能证明逐笔没有漏收。

    method 写明认证口径与标准层版本。没有查过盘口的样本不给出行，汇总时计为未认证。
    """
    extractor, sources = open_inputs()
    books = sources[source]
    for r in in_order(rows):
        if not r.selected:
            continue
        seen = _Watched(books)
        build_slice(r, extractor, {**sources, source: seen}, snapshot_id, exploratory=exploratory)
        causes = [c for q in sorted(seen.asked, key=lambda q: q[1]) if (c := _judge(books, *q))]
        if seen.asked:
            cause = next((c for c in causes if c not in UNPROVEN), causes[0] if causes else None)
            state = "valid" if cause is None else "unproven" if cause in UNPROVEN else "gap"
            yield AuditRow(r.sample.sample_id, snapshot_id, source, state, cause, method)
        if seen.trades:
            yield AuditRow(r.sample.sample_id, snapshot_id, f"{source}.trades", "unproven", "trades_not_certified", method)


def audited(rows: Iterable[UniverseRow], audits: Iterable[AuditRow], source: str, *, snapshot_id: str, method: str) -> dict:
    """一份快照按一种认证方法、对一个来源的汇总。分母是样本全集；放弃的、没有认证的都单列，不从分母减去。

    该来源的行里混有别的快照或方法即报错：它们的有效结论不能补上本批缺的认证。
    """
    found: dict[str, AuditRow] = {}
    for a in audits:
        if a.source == source:
            if (a.snapshot_id, a.method) != (snapshot_id, method):
                raise ValueError(f"认证的快照或认证方法与所要的不同: {a}")
            if a.sample_id in found:
                raise ValueError("同一样本的认证重复")
            found[a.sample_id] = a
    rows = in_order(rows)
    picked = [found.get(r.sample.sample_id) for r in rows if r.selected]
    bad = Counter(f"{a.state}:{a.cause}" for a in picked if a and a.state != "valid")
    return {"snapshot_id": snapshot_id, "method": method, "samples": len(rows), "excluded": len(rows) - len(picked), "valid": sum(a is not None and a.state == "valid" for a in picked), "not_valid": dict(sorted(bad.items())), "unaudited": picked.count(None)}
