"""盘口标准层的只读查询，实现 types.BookView。

每个答案由决策时刻之前的行折叠而来，之后的行只被读入，不参与任何结论。
"""

import hashlib
import json
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import fields, replace
from itertools import islice
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from kqr.book.rules import BUILDER_SHA256
from kqr.book.tables import SCHEMA_VERSION, SCHEMAS
from kqr.book.types import WINDOW_SCHEMA, Book, BookChange, BookWindow, PublicTrade, TradeCoverage
from kqr.core.bounds import Seen, bounds
from kqr.core.canonical import ListDigest, digest
from kqr.core.visibility import Answer, _instant


class StoreInvalid(RuntimeError):
    pass


class _Series:
    """按可见时刻排列的行。"""

    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.times = [r["available_at_ns"] for r in rows]

    def upto(self, at: int) -> int:
        return bisect_right(self.times, at)


class _Folded:
    """折叠到的位置与结果。向后查询时接着折叠，结果与从快照重算相同。"""

    def __init__(self):
        self.done, self.levels = 0, {}


class _LaneBook:
    """一路订阅中的一个市场。"""

    def __init__(self, lane: str, states: list[dict], snapshots: list[dict], deltas: list[dict], depth: list[dict], certified: list[dict], proofs: list[int]):
        self.lane, self.states, self.proofs = lane, _Series(states), proofs
        self.events = _Series(sorted(snapshots + deltas, key=lambda r: r["ingest_seq"]))
        self.bases = [i for i, r in enumerate(self.events.rows) if "levels" in r]
        self.depth = depth  # 交易所当时的深度可知的时段，只供交易所线
        self.certified = certified  # 再扣除本机没有及时收到的，供认证
        self._starts = [s["start_ns"] for s in certified]
        self._asked = _Folded()

    def state(self, at: int) -> dict | None:
        n = self.states.upto(at)
        return self.states.rows[n - 1] if n else None

    def certificate(self, at: int) -> dict | None:
        n = bisect_right(self._starts, at)
        return self.certified[n - 1] if n and at < self.certified[n - 1]["end_ns"] else None

    def book(self, at: int) -> tuple[Book, str]:
        return self.fold(self.events.upto(at), at, self._asked)

    def fold(self, n: int, at: int, last: "_Folded") -> tuple[Book, str]:
        """前 n 条快照与增量之后的簿，自最近一份快照起算。last 为调用方自己的进度，交易所线与时点查询不得共用：前者总是超前，共用时后者每次都要从快照重折。"""
        base = self.bases[bisect_left(self.bases, n) - 1]
        start = last.done if base < last.done <= n else base
        levels = last.levels if start != base else {}
        for r in self.events.rows[start:n]:
            if "levels" in r:
                levels = {(x["book_side"], x["yes_price_e4"]): x["count_e2"] for x in r["levels"]}
            else:
                key = r["book_side"], r["yes_price_e4"]
                levels[key] = levels.get(key, 0) + r["count_e2"]
                if not levels[key]:
                    del levels[key]
        last.done, last.levels = n, levels
        row = self.events.rows[n - 1]
        side = lambda name: ((p, c) for (s, p), c in levels.items() if s == name)  # noqa: E731
        book = Book(tuple(sorted(side("bid"), reverse=True)), tuple(sorted(side("ask"))), row["available_at_ns"],
                    self.proofs[bisect_right(self.proofs, at) - 1], row["event_time_ns"], self.events.rows[base]["raw_ref"], self.lane)  # fmt: skip
        return book, row["raw_ref"]

    def proven_ns(self) -> int:
        return sum(s["end_ns"] - s["start_ns"] for s in self.depth if s["state"] == "valid")

    def changes(self, closed: dict | None) -> Iterator[BookChange]:
        """交易所线：只含深度事后可知的时段，时段之间记一次失效。收到得晚而序号连续的变化照常列出，各带得知时刻。closed 为任一路最早得知收盘的区间，自此终止。"""
        seq, standing, last = 0, False, _Folded()  # standing：上一条给出了簿
        spans = self.depth
        if closed:
            until = closed["start_ns"]
            spans = [{**s, "end_ns": min(s["end_ns"], until)} for s in spans if s["start_ns"] < until] + [{**closed, "end_ns": until}]
        for s in spans:
            if s["state"] == "valid":
                for i in range(bisect_left(self.events.times, s["start_ns"]), bisect_left(self.events.times, s["end_ns"])):
                    book, ref = self.fold(i + 1, self.events.times[i], last)
                    if not (ok := not crossed(book)) and not standing:
                        continue
                    at = book.event_time_ns
                    yield BookChange(seq, book if ok else None, None if ok else "crossed_book", at, 1 if at is None else 10**6, book.changed_at_ns, ref)
                    seq, standing = seq + 1, ok
            elif standing:
                yield self._broken(seq, s)
                seq, standing = seq + 1, False

    def _broken(self, seq: int, s: dict) -> BookChange:
        """失效从最后可证明的一刻起，得知则在当时的状态改变之时；直到被后来的快照推翻才知道的，以那份快照为准。"""
        start, known = s["start_ns"], s["end_ns"]
        for i in range(bisect_left(self.states.times, start), len(self.states.rows)):
            if self.states.rows[i]["state"] != "valid":
                known = min(known, self.states.times[i])
                break
        n = self.events.upto(start)
        last = self.events.rows[n - 1] if n else None
        if last and last["available_at_ns"] == start and last["event_time_ns"] is not None:
            return BookChange(seq, None, s["cause"], min(last["event_time_ns"], start), 10**6, known, s["evidence_ref"])
        return BookChange(seq, None, s["cause"], start, 1, known, s["evidence_ref"])


def crossed(book: Book) -> bool:
    return bool(book.bids and book.asks and book.bids[0][0] >= book.asks[0][0])


def _disputed(rows: list[dict]) -> bool:
    """同一编号内容不同。"""
    return len({(r["market"], r["yes_price_e4"], r["count_e2"], r["taker_outcome_side"], r["is_block_trade"], r["trade_time_ms"]) for r in rows}) > 1


def _window(start_ns: int, end_ns: int) -> None:
    _instant(start_ns, "窗口起点")
    _instant(end_ns, "窗口终点")


class BookStore:
    def __init__(self, root: Path):
        """打开时核对清单与每个文件的摘要，以及构建规则与当前代码一致。之后每次读盘再核对一次。"""
        self.root = Path(root)
        try:
            self.manifest = json.loads((self.root / "manifest.json").read_text())
            stated = {k: v for k, v in self.manifest.items() if k != "books_sha256"}
            if self.manifest["schema_version"] != SCHEMA_VERSION or digest(stated) != self.manifest["books_sha256"]:
                raise StoreInvalid(f"清单的版本或摘要不符。版本须为 {SCHEMA_VERSION}，旧版须由原始段重建")
            if self.manifest.get("builder_sha256") != BUILDER_SHA256:  # 旧逻辑生成的库，版本与摘要都可以自洽
                raise StoreInvalid("构建这份库的规则与当前代码不同，须由原始段重建")
            for name, sha in self.manifest["files"].items():
                with open(self.root / name, "rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                        raise StoreInvalid(f"{name} 与清单不符")
        except (OSError, ValueError, KeyError) as e:
            raise StoreInvalid(f"标准层缺失或不可读：{type(e).__name__}: {e}") from None
        self.environment = self.manifest["environment"]
        self._books, self._proofs, self._trades, self._spans, self._tapes, self._disputes = {}, {}, {}, {}, {}, None

    # ---- 查询 ----

    def as_of(self, entity: tuple[str, ...], decision_time_ns: int, *, max_age_ns: int | None, min_tier: str = "V2") -> Answer:
        if entity[0] != self.environment:
            raise ValueError(f"本库为 {self.environment}，不回答 {entity[0]}")
        if min_tier not in ("V1", "V2"):
            raise ValueError("没有可见时间证据的事实不能按时点查询")
        _instant(decision_time_ns, "决策时刻")
        if max_age_ns is not None:
            _instant(max_age_ns, "龄期上限")
            if max_age_ns < 0:
                raise ValueError("龄期上限不能为负")
        if len(entity) != 3 or entity[1] != "book":
            return Answer(reason="unsupported")
        return self._answer(entity[2], decision_time_ns, max_age_ns, False)

    def certified_as_of(self, market: str, at_ns: int) -> Answer:
        _instant(at_ns, "查询时刻")
        return self._answer(market, at_ns, None, True)

    def lane_doubt(self, market: str, lane: str, at_ns: int) -> str | None:
        """该时刻可见的簿取自 lane 时，这一路事后不获认证的原因。获认证为 None。别的路是否获认证不影响它。"""
        _instant(at_ns, "查询时刻")
        c = next(b for b in self._lanes(market) if b.lane == lane).certificate(at_ns)
        return None if c and c["state"] == "valid" else f"invalid_book:{c['cause'] if c else 'outside_records'}"

    def exchange_changes(self, market: str, start_ns: int, end_ns: int) -> Iterator[BookChange]:
        _window(start_ns, end_ns)  # 不写成生成器，使不合法的窗口在调用时即被拒绝
        first, stop = (bisect_left(self._bounds(market), t, key=lambda x: x[0]) for t in (start_ns, end_ns))
        return self._dated(market, first, stop)

    def window(self, market: str, start_ns: int, end_ns: int) -> tuple[BookWindow, Iterator[BookChange]]:
        """供独立回放的一段：自带预热，对 [start_ns, end_ns) 内到达的请求，结果与全段回放相同。

        连同可核验的裁窗清单给出。清单先算好，变化逐条产出、只能遍历一次，不把整段留在内存里。
        """
        _window(start_ns, end_ns)
        if end_ns <= start_ns:
            raise ValueError("窗口终点须晚于起点")
        spans = self._bounds(market)
        first = max(bisect_right(spans, start_ns, key=lambda x: x[1]) - 1, 0)  # 上界不减，更早的都已确定被它取代
        stop = bisect_left(spans, end_ns, key=lambda x: x[0])
        line, inside, since, usable = ListDigest(), ListDigest(), None, []  # since 为当前一串连续的簿确定生效的时刻
        for c in self._line(market):
            row = (c.seq, c.cause, c.exchange_at_ns, c.exchange_precision_ns, c.available_at_ns, c.evidence_id, *spans[c.seq])
            line.add(row)
            if first <= c.seq < stop:
                if c.book:
                    since = max(spans[c.seq][1], start_ns) if since is None else since
                else:
                    if since is not None and since < spans[c.seq][0]:
                        usable.append((since, spans[c.seq][0]))
                    since = None
                inside.add((*row, c.book and [getattr(c.book, f.name) for f in fields(c.book)]))
        if since is not None and since < end_ns:
            usable.append((since, end_ns))
        w = BookWindow(WINDOW_SCHEMA, self.manifest["books_sha256"], market, start_ns, end_ns, first, inside.count, line.count, line.hexdigest(), digest([WINDOW_SCHEMA, inside.hexdigest()]), tuple(usable))
        return w, self._dated(market, first, stop)

    def _bounds(self, market: str) -> list[tuple[int, int]]:
        if market not in self._spans:
            self._spans[market] = bounds(Seen(c.exchange_at_ns, c.exchange_precision_ns, c.available_at_ns, "book" if c.book else "invalid") for c in self._line(market))
        return self._spans[market]

    def _dated(self, market: str, first: int, stop: int) -> Iterator[BookChange]:
        for c in islice(self._line(market), first, stop):
            earliest, settled = self._bounds(market)[c.seq]
            yield replace(c, earliest_ns=earliest, settled_ns=settled)

    def _line(self, market: str) -> Iterator[BookChange]:
        if lanes := self._lanes(market):
            closed = min((s for b in lanes for s in b.depth if s["state"] == "not_open"), key=lambda s: s["start_ns"], default=None)
            yield from min(lanes, key=lambda b: (-b.proven_ns(), b.lane)).changes(closed)

    def update_times(self, market: str, start_ns: int, end_ns: int) -> tuple[int, ...]:
        _window(start_ns, end_ns)
        times = set()
        for b in self._lanes(market):
            times.update(b.states.times, b.events.times, b._starts)
        return tuple(sorted(t for t in times if start_ns <= t < end_ns))

    def trades_as_of(self, market: str, decision_time_ns: int, *, since_ns: int | None = None) -> tuple[PublicTrade, ...]:
        _instant(decision_time_ns, "决策时刻")
        if since_ns is not None:
            _instant(since_ns, "窗口起点")
        out = []
        for rows in self._trades_known(market, decision_time_ns):
            if _disputed(rows):
                continue
            r = rows[0]
            if r["market"] != market:
                continue
            if since_ns is None or r["available_at_ns"] >= since_ns:
                out.append(PublicTrade(r["trade_id"], market, r["yes_price_e4"], r["count_e2"], r["taker_outcome_side"], r["is_block_trade"], r["trade_time_ms"], r["available_at_ns"], r["raw_ref"]))
        return tuple(out)

    def trade_coverage_as_of(self, market: str, decision_time_ns: int) -> Answer:
        every = self.trade_coverages_as_of(market, decision_time_ns)
        if not every:
            return Answer(reason="not_yet_available")
        return min(every.values(), key=lambda a: (not a.ok, -a.value.proved_ns if a.ok else 0))  # 同样晚的取名称在前的一路

    def trade_coverages_as_of(self, market: str, decision_time_ns: int) -> dict[str, Answer]:
        _instant(decision_time_ns, "决策时刻")
        out, doubts = {}, None
        for b in self._lanes(market):
            series = self._tape_proofs(b.lane)
            if not (n := series.upto(decision_time_ns)):
                continue
            r = series.rows[n - 1]
            about = {"evidence_id": r["evidence_ref"], "available_at_ns": r["available_at_ns"], "tier": "V1"}
            if r["cause"] is not None:
                out[b.lane] = Answer(reason="not_yet_available", detail=r["cause"], **about)
                continue
            if doubts is None:
                doubts = self._trade_doubts(market, decision_time_ns)
            since, known, refs = r["since_ms"], r["available_at_ns"], ()
            if inside := [d for d in doubts if since <= d[0] < r["proved_ms"]]:  # 从最晚的一笔之后起算；同一毫秒有几笔的，以最早得知的为准
                ms, known, refs = max(inside, key=lambda d: (d[0], -d[1]))
                since, known = ms + 1, max(known, r["available_at_ns"])
            about |= {"available_at_ns": known, "related_evidence": refs}
            if since < r["proved_ms"]:
                out[b.lane] = Answer(TradeCoverage(since * 10**6, r["proved_ms"] * 10**6, b.lane), **about)
            else:
                out[b.lane] = Answer(reason="not_yet_available", detail="disputed_trade", **about)
        return out

    def table(self, name: str) -> Iterator[dict]:
        """逐行读出一张表，供审计。"""
        for part in sorted(f for f in self.manifest["files"] if f.startswith(f"{name}/")):
            yield from self._part(part, name)

    # ---- 内部 ----

    def _answer(self, market: str, at: int, max_age: int | None, certified: bool) -> Answer:
        """各路按名称的固定次序取第一路可用的，不随到达快慢切换。任一路证明收盘，该市场即已收盘。"""
        known = [(b, s) for b in self._lanes(market) if (s := b.state(at))]
        if not known:
            return Answer(reason="not_yet_available")
        blocked = lambda s, detail, reason="invalid_book": Answer(reason=reason, detail=detail, evidence_id=s["evidence_ref"], available_at_ns=s["available_at_ns"], tier="V1")  # noqa: E731
        if closed := [s for _, s in known if s["state"] == "not_open"]:
            return blocked(min(closed, key=lambda s: s["ingest_seq"]), "book_closed")
        refused = []
        for b, s in known:
            if s["state"] != "valid":
                continue
            if certified and ((c := b.certificate(at)) is None or c["state"] != "valid"):
                refused.append(blocked(s, c["cause"] if c else "outside_records"))
                continue
            book, ref = b.book(at)
            if max_age is not None and at - book.proved_at_ns > max_age:
                refused.append(Answer(reason="stale", evidence_id=ref, available_at_ns=book.changed_at_ns, tier="V1"))
            elif crossed(book):
                refused.append(Answer(reason="invalid_book", detail="crossed_book", evidence_id=ref, available_at_ns=book.changed_at_ns, tier="V1"))
            else:
                return Answer(book, None, ref, book.changed_at_ns, "V1")
        if refused:
            return refused[0]
        last = max((s for _, s in known), key=lambda s: s["ingest_seq"])
        return blocked(last, last["cause"])

    def _read(self, table: str, column: str, value: str) -> list[dict]:
        parts = [p for p in self.manifest[f"{column}s"].get(value, []) if p.startswith(f"{table}/")]
        return [r for p in parts for r in self._part(f"{p}/part-0.parquet", table, (column, value))]

    def _part(self, name: str, table: str, only: tuple[str, str] | None = None) -> list[dict]:
        """读入整个文件，核对摘要后就从这一份字节解析。打开时核对过，不能证明之后读到的还是那一份。"""
        try:
            data = (self.root / name).read_bytes()
        except OSError as e:
            raise StoreInvalid(f"{name} 在打开之后不可读：{type(e).__name__}") from None
        if hashlib.sha256(data).hexdigest() != self.manifest["files"][name]:
            raise StoreInvalid(f"{name} 在打开之后变了，与清单不符")
        # 只在本线程解析。read_table 会让 Arrow 的线程持有这份字节，进程退出时才释放便等不到解释器，卡住不退出
        out = []
        with pq.ParquetFile(pa.BufferReader(data), pre_buffer=False) as f:
            for i in range(f.num_row_groups):
                rows = f.read_row_group(i, use_threads=False)
                out += (rows if only is None else rows.filter(pc.equal(rows[only[0]], only[1]))).to_pylist()
        return out

    def _lanes(self, market: str) -> list[_LaneBook]:
        if market not in self._books:
            by_lane = {}
            for i, table in enumerate(("book_states", "book_snapshots", "book_deltas", "depth_intervals", "certified_intervals")):
                for r in self._read(table, "market", market):
                    by_lane.setdefault(r["lane"], ([], [], [], [], []))[i].append(r)
            self._books[market] = [_LaneBook(lane, *rows, self._lane_proofs(lane)) for lane, rows in sorted(by_lane.items())]
        return self._books[market]

    def _lane_proofs(self, lane: str) -> list[int]:
        if lane not in self._proofs:
            self._proofs[lane] = [r["available_at_ns"] for r in self._read("book_proofs", "lane", lane)]
        return self._proofs[lane]

    def _tape_proofs(self, lane: str) -> _Series:
        if lane not in self._tapes:
            self._tapes[lane] = _Series(self._read("trade_proofs", "lane", lane))
        return self._tapes[lane]

    def _trades_known(self, market: str, at: int) -> Iterable[list[dict]]:
        """截至某时刻的逐笔证据，按编号归拢，已含同一编号出现在其他市场的。"""
        seen, series = {}, self._trade_series(market)
        for r in series.rows[: series.upto(at)]:
            if r["withdrawn_at_ns"] is None or r["withdrawn_at_ns"] > at:
                seen.setdefault(r["trade_id"], []).append(r)
        return seen.values()

    def _trade_doubts(self, market: str, at: int) -> list[tuple[int, int, tuple[str, ...]]]:
        """截至某时刻不能当作收全的成交：(成交时刻毫秒, 得知之时, 依据)。有争议的不在 trades_as_of 之内，所在的帧已撤回的不可信。

        一经得知便不再解除，即使之后另有一份没有争议的证据，因此标注的得知时刻总能重现同一答案。
        """
        groups, out, series = {}, [], self._trade_series(market)
        for r in series.rows[: series.upto(at)]:
            groups.setdefault(r["trade_id"], []).append(r)
        for rows in groups.values():
            other = next((r for r in rows[1:] if _disputed([rows[0], r])), None)
            for r in rows:
                if r["market"] != market:
                    continue
                if other:
                    out.append((r["trade_time_ms"], max(r["available_at_ns"], other["available_at_ns"]), tuple(dict.fromkeys((rows[0]["raw_ref"], other["raw_ref"], r["raw_ref"])))))
                if r["withdrawn_at_ns"] is not None and r["withdrawn_at_ns"] <= at:
                    out.append((r["trade_time_ms"], r["withdrawn_at_ns"], (r["raw_ref"],)))
        return out

    def _trade_series(self, market: str) -> _Series:
        if market not in self._trades:
            own = self._read("trade_evidence", "market", market)
            ids = {r["trade_id"] for r in own}
            if self._disputes is None:
                self._disputes = list(self.table("trade_disputes"))
            own += [r for r in self._disputes if r["trade_id"] in ids and r["market"] != market]
            self._trades[market] = _Series(sorted((r for r in own if r["available_at_ns"] is not None), key=lambda r: r["ingest_seq"]))
        return self._trades[market]
