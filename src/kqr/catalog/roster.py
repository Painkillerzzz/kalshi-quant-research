"""某系列有哪些市场、这份名单当时是否完整。

成员只进不出：见过的市场一律留下，映射未批准、有争议、读不出的也在内，由使用方按原因处理。
完整与否只看一次目录查询是否从首页接到末页，不由成员推断。
"""

from bisect import bisect_right

from kqr.catalog.types import CatalogEvent, ListingFailure, ListingGap
from kqr.core.canonical import digest
from kqr.core.visibility import Fact, FactTable

NS = 10**9
RECEIPTS = ("discovery_checked", "discovery_failed", "discovery_skipped")  # 录制器对目录查询的留痕
SHAPE = ("ticker", "event_ticker", "status", "open_time", "close_time")


class Claims:
    """各市场某一项（收盘时刻，或所属的系列与事件）的说法，与可交易的定义分开。

    每条说法有来源时刻的范围；来源没写时刻的，只知道不晚于收到。能证明更早的说法作废，其余须一致，否则为未知。
    """

    def __init__(self):
        self._said: dict[tuple, dict[tuple, tuple[int, tuple[str, ...]]]] = {}  # (环境, 合约) → (下界, 内容, 是否作废) → (上界, 使上界成立的证据)

    def say(self, rec: dict, ticker: str, span: tuple[int, int] | None, value, *, refs: tuple[str, ...] = (), voided: bool = False) -> None:
        said = self._said.setdefault((rec["environment"], ticker), {})
        lo, hi = span or (-1, rec["received_at_ns"])
        key = lo, value, voided
        if key not in said or hi > said[key][0]:
            said[key] = hi, (*refs, rec["raw_ref"])  # 重送使先后更难证明时，所列证据随之更换，凭它能重得同一结论
        latest = max(k[0] for k in said)
        self._said[rec["environment"], ticker] = {k: v for k, v in said.items() if v[0] > latest}

    def void(self, rec: dict, ticker: str, sides: list[tuple[tuple[int, int] | None, str]]) -> None:
        """同一出处内容矛盾，各方都不作证：在各方时刻的范围内为未知。sides 为各方的（范围, 证据）。"""
        known = [s or (-1, rec["received_at_ns"]) for s, _ in sides]
        self.say(rec, ticker, (min(s[0] for s in known), max(s[1] for s in known)), None, refs=tuple(ref for _, ref in sides), voided=True)

    def now(self, environment: str, ticker: str) -> tuple[object, tuple[str, ...], tuple]:
        """(内容, 所据或相争的证据, 各方的内容)。"""
        said = self._said.get((environment, ticker), {})
        values = tuple(dict.fromkeys(k[1] for k in said))
        return values[0] if len(values) == 1 else None, tuple(dict.fromkeys(ref for _, refs in said.values() for ref in refs)), values


class Sightings:
    """按收到次序喂入。各处时刻都是收到时刻。"""

    def __init__(self):
        self._members: dict[tuple, dict[str, list]] = {}  # (环境, 系列) → 合约 → [首次见到, 证据, 归属可证的时刻, 归属不可证的原因]
        self._events: dict[tuple, dict[str, tuple[int, str]]] = {}  # (环境, 系列) → 事件 → (首次见到, 证据)
        self._ended: dict[tuple, dict[tuple, int]] = {}  # (环境, 合约) → 判定或结算帧的帧键 → 收到时刻
        self._voided: dict[tuple, int] = {}  # 帧键 → 发现内容矛盾的时刻
        self._open: dict[tuple, list[dict]] = {}  # 尚未走完的翻页，逐页
        self._tried: dict[tuple, int] = {}
        self._failures: dict[tuple, list[ListingFailure]] = {}
        self._blurred: dict[tuple, list[int]] = {}  # 事件内嵌的市场读不出的时刻
        self._listings: list[Fact] = []
        self._kept: dict[tuple, tuple[tuple, frozenset, str | None]] = {}  # (环境, 系列, 录制实例, 各页的采集序号) → (各页证据, 合约, 市场集合的摘要)。采集序号只在一个实例内唯一
        self._gaps: dict[tuple, list[dict]] = {}  # 录制器跳过目录的时段，按开始的次序

    def market(self, rec: dict, series: str, ticker: str, doubt: str | None = None) -> None:
        now = rec["received_at_ns"]
        m = self._members.setdefault((rec["environment"], series), {}).setdefault(ticker, [now, rec["raw_ref"], None, doubt])
        if doubt is None and m[2] is None:
            m[2] = now

    def event(self, rec: dict, series: str, event: str) -> None:
        self._events.setdefault((rec["environment"], series), {}).setdefault(event, (rec["received_at_ns"], rec["raw_ref"]))

    def blurred(self, rec: dict, series: str) -> None:
        self._blurred.setdefault((rec["environment"], series), []).append(rec["received_at_ns"])

    def ended(self, rec: dict, ticker: str, frame: tuple) -> None:
        """判定与结算只发生在收盘之后，足以证明已收盘，不必知道收盘时刻。"""
        self._ended.setdefault((rec["environment"], ticker), {})[frame] = rec["received_at_ns"]

    def voided(self, rec: dict, frame: tuple) -> None:
        self._voided.setdefault(frame, rec["received_at_ns"])

    def unreadable(self, rec: dict) -> None:
        """读不出的页也可能是某次查询的一环。同一次采集中未走完的翻页一律作废，不得跨过它接续。"""
        series = rec["params"].get("series_ticker")
        if isinstance(series, str) and series:
            entity = (rec["environment"], series)
            for key in [k for k in self._open if k[:3] == (*entity, rec.get("run_id"))]:
                del self._open[key]
            self._tried.setdefault(entity, rec["received_at_ns"])
            self._fail(rec, entity, "unreadable_page")

    def page(self, rec: dict, rows: list[dict], following) -> None:
        """只有按系列、至多以收盘时刻为下限的查询能列全。带其他条件的页只提供成员。"""
        tickers, params = [r["ticker"] for r in rows], {k: v for k, v in rec["params"].items() if v is not None}
        cursor, series, floor, now = params.pop("cursor", None) or None, params.get("series_ticker"), params.get("min_close_ts"), rec["received_at_ns"]
        if not isinstance(series, str) or not series or set(params) - {"series_ticker", "limit", "min_close_ts"} or type(floor) not in (int, type(None)):
            return
        entity, run, asked = (rec["environment"], series), rec.get("run_id"), rec.get("requested_at_ns")
        self._tried.setdefault(entity, now)
        key = (*entity, run, floor, params.get("limit"), rec.get("recorder_instance_id") if run is None else None)  # 有采集标识的可以跨进程续传
        chain = [] if cursor is None else self._open.get(key, [])
        self._open.pop(key, None)
        if run is not None and (again := next((i for i, p in enumerate(chain) if p["cursor"] == cursor), None)):
            anchor, chain = chain[again]["tickers"][:1], chain[:again]  # 同一次采集续传时重取某页，丢弃其后的旧分支
            if anchor and anchor[0] not in tickers:
                return self._fail(rec, entity, "resume_mismatch")  # 与采集器 paginate 同一条件：重取的页须仍含当时的首条
        seen = {k for p in chain for k in p["tickers"]}
        if cursor is not None:
            if not chain or chain[-1]["next"] != cursor:
                return self._fail(rec, entity, "cursor_unmatched")
            if asked is not None and asked < chain[-1]["received"]:
                return self._fail(rec, entity, "overlapping_requests")  # 上一页还没收到就已发出，不是接着它问的
            if (first := next((p["tickers"][0] for p in chain if p["tickers"]), None)) in tickers:
                return self._fail(rec, entity, "cursor_ignored")  # 游标失效时服务端又给首页
            if tickers and seen.issuperset(tickers):
                return self._fail(rec, entity, "no_progress")
        if not isinstance(following, str):
            return self._fail(rec, entity, "no_end_evidence")
        if following and following in {cursor, *(p["cursor"] for p in chain)}:
            return self._fail(rec, entity, "cursor_repeated")
        start = now if asked is None else min(asked, now)
        chain = [*chain, {"cursor": cursor, "next": following, "ref": rec["raw_ref"], "seq": rec["ingest_seq"], "by": rec.get("recorder_instance_id"), "rows": [[r.get(k) for k in SHAPE] for r in rows], "tickers": tickers, "received": now, "at": start}]
        at = chain[0]["at"]
        if following:
            self._open[key] = chain
        elif floor is not None and floor * NS > at:
            self._fail(rec, entity, "floor_after_request")
        else:
            refs, listed = tuple(p["ref"] for p in chain), frozenset(seen.union(tickers))
            if len({p["by"] for p in chain}) == 1:  # 采集序号只在一个进程内有意义；由两个进程接续走完的，不为任何一方的留痕作凭据
                self._kept[*entity, chain[0]["by"], tuple(p["seq"] for p in chain)] = refs, listed, _shape([r for p in chain for r in p["rows"]])
            self._whole(rec, entity, at, floor, len(chain), refs, listed)

    def event_record(self, rec: dict) -> None:
        """录制器的目录留痕。没有变化时不另存原页，只记所沿用的原页与市场集合的摘要；两者都对得上，才等于又走完一次。"""
        what, series = rec.get("event"), rec.get("series")
        if not isinstance(series, str) or not series:
            return
        entity, now, instance = (rec["environment"], series), rec["received_at_ns"], rec.get("recorder_instance_id")
        own = [g for g in self._gaps.get(entity, []) if g["instance"] == instance]
        mine = own[-1] if own and own[-1]["closed"] is None else None  # 只认最近一段。录制器先结束一段才会再开始，更早没闭合的是缺了记录，不再补闭合
        if what == "discovery_skipped" and rec.get("state") == "started":
            since = rec.get("since_ns")
            self._gaps.setdefault(entity, []).append({"since": since if type(since) is int and 0 <= since <= now else None, "at": now, "ref": rec["raw_ref"], "instance": instance, "checked": False, "closed": None, "replaced": None})
        elif what == "discovery_skipped" and rec.get("state") == "ended" and mine and mine["checked"]:
            mine["closed"] = now  # 须先有一次本段内发起、对得上原页的完整查询，紧接着结束记录，缺一不可
            for g in own[:-1]:
                if g["closed"] is None and g["replaced"] is None:
                    g["replaced"] = now  # 本进程已重新走完目录：名单有了依据，更早那段仍没有闭合
        if mine and what in ("discovery_failed", "discovery_checked"):
            mine["checked"] = False  # 先前的成功不留给其后的失败
        if what == "discovery_failed" or what == "discovery_skipped" and rec.get("state") == "started":
            self._tried.setdefault(entity, now)
            self._fail(rec, entity, what)
        elif what == "discovery_checked":
            self._tried.setdefault(entity, now)
            at, floor, pages, seqs = (rec.get(k) for k in ("requested_at_ns", "min_close_ts", "pages", "kept_ingest_seqs"))
            if not all(type(x) is int for x in (at, floor, pages)) or not isinstance(seqs, list) or not all(type(x) is int for x in seqs) or not 0 < pages or not floor * NS <= at <= now:
                return self._fail(rec, entity, "receipt_unreadable")
            refs, listed, shape = self._kept.get((*entity, instance, tuple(seqs)), ((), frozenset(), None))
            if shape is None or pages != len(seqs) or shape != rec.get("markets_sha256"):
                return self._fail(rec, entity, "receipt_unmatched")
            if mine:
                mine["checked"] = at >= mine["at"]
            self._whole(rec, entity, at, floor, pages, (*refs, rec["raw_ref"]), listed)

    def _whole(self, rec: dict, entity: tuple, at: int, floor: int | None, pages: int, refs: tuple, listed: frozenset) -> None:
        now, value = rec["received_at_ns"], (None if floor is None else floor * NS, pages, refs, listed)
        for g in self._gaps.get(entity, []):
            if g["replaced"] is None and g["closed"] is None and g["instance"] != rec.get("recorder_instance_id") and at >= g["at"]:
                g["replaced"] = now  # 另一进程重新走完目录：此后的名单有了依据，原来的时段仍没有闭合
        self._listings.append(Fact((entity[0], "listing", entity[1]), (at, now, rec["ingest_seq"], rec["raw_ref"]), value, rec["raw_ref"], now, "V1", at))

    def _fail(self, rec: dict, entity: tuple, reason: str) -> None:
        self._failures.setdefault(entity, []).append(ListingFailure(rec["received_at_ns"], reason, rec["raw_ref"]))

    def close(self) -> None:
        """成员按首次见到排序，早期时刻的查询不必翻看其后的成员。"""
        self._table = FactTable(self._listings)
        self._members = {k: sorted(((at, ticker, ref, proven, doubt) for ticker, (at, ref, proven, doubt) in v.items()), key=lambda m: m[:2]) for k, v in self._members.items()}
        self._events = {k: sorted((at, event, ref) for event, (at, ref) in v.items()) for k, v in self._events.items()}

    def members(self, environment: str, series: str, t: int) -> list[tuple[str, int, str, str | None]]:
        """（合约, 首次见到, 证据, 归属不可证的原因）。"""
        return sorted((ticker, at, ref, None if proven is not None and proven <= t else doubt) for at, ticker, ref, proven, doubt in _until(self._members.get((environment, series), []), t))

    def events(self, environment: str, series: str, t: int) -> list[CatalogEvent]:
        return [CatalogEvent(e, at, ref) for e, at, ref in sorted((e, at, ref) for at, e, ref in _until(self._events.get((environment, series), []), t))]

    def over(self, environment: str, ticker: str, t: int) -> bool:
        """到 t 为止，有没有收到未作废的判定或结算帧。"""
        return any(at <= t < self._voided.get(frame, t + 1) for frame, at in self._ended.get((environment, ticker), {}).items())

    def gaps(self, environment: str, series: str, t: int) -> tuple[tuple[ListingGap, ...], bool]:
        """(到 t 为止没有闭合的跳过时段, 其中有没有还使名单不可证的)。"""
        found = [g for g in self._gaps.get((environment, series), []) if g["at"] <= t and not (g["closed"] is not None and g["closed"] <= t)]
        return tuple(ListingGap(g["since"], g["at"], g["ref"]) for g in found), any(g["replaced"] is None or g["replaced"] > t for g in found)

    def listing(self, environment: str, series: str, t: int, max_age_ns: int | None):
        """(答复, 内容, 是否查过, 其后最近一次失败, 其后有无读不出的内嵌市场)。答复是最近一次走完的目录；过期时内容照给。"""
        entity = (environment, "listing", series)
        a = self._table.as_of(entity, t, max_age_ns=max_age_ns)
        since = t if a.age_from_ns is None else a.age_from_ns
        failures = self._failures.get((environment, series), [])
        last = failures[n - 1] if (n := bisect_right(failures, t, key=lambda f: f.at_ns)) else None
        if last and a.age_from_ns is not None and last.at_ns <= since:
            last = None
        vague = self._blurred.get((environment, series), [])
        blurred = a.age_from_ns is not None and bisect_right(vague, since) < bisect_right(vague, t)
        return a, self._table.as_of(entity, t, max_age_ns=None).value, self._tried.get((environment, series), t + 1) <= t, last, blurred


def _shape(rows: list[list]) -> str | None:
    """市场集合、分组、状态与时间的摘要，与录制器 live.py 的 discovery_checked 同一算法。字段不全则为空，任何留痕都对不上。"""
    if not all(type(x) is str for r in rows for i, x in enumerate(r) if SHAPE[i] != "status"):
        return None
    return digest(sorted([a, b, str(c), d, e] for a, b, c, d, e in rows))


def _until(rows: list[tuple], t: int) -> list[tuple]:
    return rows[: bisect_right(rows, t, key=lambda r: r[0])]
