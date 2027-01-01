"""费率版本：由留存的公开页与事件费率推送帧重放出每个时刻所知的费率陈述，再按成交时刻取生效的一段。

一条陈述是“自某刻起，费率为某值”，来自已排期的变更，或系列页、事件页、推送帧给出的现状。费用计算不在此处。
"""

import re
from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass, replace
from decimal import Decimal

from kqr.catalog.types import ROUNDING_RULE, FeeVersion
from kqr.core.canonical import digest, loads, sha256, utc_ns
from kqr.core.visibility import Answer, _instant
from kqr.standard.relay import frame_key

SERIES_PAGE = re.compile(r"/series/(?!fee_changes$)([A-Za-z0-9_.-]+)")
SERIES_CHANGES, EVENT_CHANGES, EVENTS = "/series/fee_changes", "/events/fee_changes", "/events"
FEE_FRAME = "event_fee_update"
CHANNEL = {FEE_FRAME, "market_lifecycle_v2", "event_lifecycle", "event_finalized", "milestone_updated"}  # 同一频道的全部帧，共用序号
CLOCK_GRACE_NS = 120 * 10**9  # 本机与服务端时钟之差。临近生效时从待生效列表消失，按已生效处理。这是建模假设，尚无实测


@dataclass(frozen=True)
class FeeSchedule:
    """官方费表。早于 effective_from 的没有原文可证，沿用同一系数但只算情景。"""

    effective_from_ns: int
    evidence_url: str
    taker_coefficient: str
    maker_coefficient: str
    confirmed_series: frozenset[str]  # 已核对不在费表的特殊品种之列


# 费表日期只到日，没有生效钟点，因此从次日东部时间零点起才算有据。
CURRENT = FeeSchedule(utc_ns("2026-07-08T00:00:00-04:00"), "https://kalshi.com/docs/kalshi-fee-schedule.pdf", "0.07", "0.0175",
                      frozenset({"KXBTC15M", "KXHIGHNY", "KXHIGHCHI"}))  # fmt: skip

# 费率类型 → maker 乘数。None 为尚无原文可证，不是免费。不在表中的类型不支持，包括 flat。
MAKER_MULTIPLIER = {"quadratic": "0", "quadratic_with_maker_fees": None, "quadratic_with_combo_maker_fees": None}


class _BadPage(ValueError):
    pass


@dataclass(frozen=True)
class _Statement:
    since_ns: int
    fee: tuple[str | None, str | None]  # (类型, 乘数)。事件层的空值表示回落到系列
    known_at_ns: int
    evidence_id: str


@dataclass(frozen=True)
class _Pushed:
    """一份推送的变更。"""

    sent_ns: int | None
    subscription: tuple  # (连接, 订阅)
    seq: int
    statement: _Statement

    def after(self, other: "_Pushed") -> bool | None:
        """是否晚于另一份；分不清为空。同一订阅按序号，否则按发出时刻。"""
        if self.subscription == other.subscription:
            return self.seq > other.seq
        if None in (self.sent_ns, other.sent_ns) or self.sent_ns == other.sent_ns:
            return None
        return self.sent_ns > other.sent_ns


@dataclass(frozen=True)
class _Glimpse:
    """一份证据所示的取值，及它属于哪段时间：页面在请求与收到之间，推送在发出时刻，没有写的按延迟假设。"""

    fee: tuple[str | None, str | None]
    since_ns: int
    until_ns: int
    evidence_id: str
    stream: tuple | None = None  # 推送的 (连接, 订阅)，页面为空

    def before(self, other: "_Glimpse", strict: bool = False) -> bool:
        """能否证明更早。同一订阅的推送按序号收录，晚到的旧帧不会进来。收到的同一刻才请求的页算作更晚，strict 时不算。"""
        if self.stream and self.stream == other.stream:
            return True
        return self.until_ns < other.since_ns or (not strict and self.until_ns == other.since_ns and other.stream is None)


@dataclass(frozen=True)
class _Halt:
    """事件费率从 since 起未知。与费率陈述分开记，其间到期的排期不能使它恢复。"""

    since_ns: int
    last_ns: int  # 最近一份不可信证据或更晚的推送的收到时刻。此后才发起的事件页方能恢复
    sources: tuple[_Statement, ...]
    to_ns: int | None = None  # 恢复的时刻
    freed_by: _Statement | None = None  # 恢复它的事件页
    pending: tuple | None = None  # (到期时刻, 费率)：推送与这条未到期的排期相同，可能只是预告，到期即止。排期一经撤回或改动即永久置空，改等事件页

    @property
    def end_ns(self) -> int | None:
        return self.to_ns if self.to_ns is not None else self.pending and self.pending[0]

    def covers(self, t: int) -> bool:
        return self.since_ns <= t and (self.end_ns is None or t < self.end_ns)


@dataclass(frozen=True)
class _State:
    """某时刻所知的全部。"""

    statements: tuple[_Statement, ...] = ()
    halts: tuple[_Halt, ...] = ()


@dataclass(frozen=True)
class _Segment:
    scope: str
    fee: tuple[str, str] | None  # 为空即冲突
    sources: tuple[_Statement, ...]


class FeeTable:
    """records 为任意次序的留存记录，只读其中的公开费率页与生命周期频道的帧。rejected 列出整页隔离的坏页与不可信的推送。"""

    def __init__(self, records: Iterable[dict], schedule: FeeSchedule = CURRENT, *, max_poll_age_ns: int = 3600 * 10**9):
        _instant(schedule.effective_from_ns, "effective_from_ns")
        _instant(max_poll_age_ns, "max_poll_age_ns")
        if max_poll_age_ns < 0:
            raise ValueError("轮询时长上限不能为负")
        self.schedule, self.max_poll_age_ns = schedule, max_poll_age_ns
        self.rejected: list[dict] = []
        self._polled: dict[tuple, list[int]] = {}  # (环境, 种类, 对象) → 成功轮询的时刻
        self._history: dict[tuple, tuple[list[int], list[_State]]] = {}  # (环境, 层, 对象) → 各时刻所知
        self._changes: dict[tuple, dict[str, _Statement]] = {}  # (环境, 层, 对象) → 变更编号 → 陈述
        self._seen: dict[tuple, list[_Statement]] = {}  # (环境, 层, 对象) → 现状页给出的陈述
        self._chain: dict[str, tuple[str, set, int]] = {}  # 环境 → 未走完的事件变更轮询：(下一游标, 已见编号, 首页的请求时刻)
        self._listed: dict[tuple, int] = {}  # (环境, 层, 对象, 变更编号) → 最近一次列出它的收到时刻
        self._frames: dict[tuple, dict[str, tuple[str | None, int, str]]] = {}  # 帧键 → 原文摘要 → (所改费率的事件，其他帧为空, 收到时刻, 证据)
        self._pushed: dict[tuple, _Pushed] = {}  # (环境, 事件) → 最晚的一份推送
        self._arrived: dict[tuple, _Pushed] = {}  # (环境, 事件) → 最近收到、不能证明为旧的一份推送，先后可能不明，只用来判断在途的页
        self._paged: dict[tuple, tuple[int, str, tuple]] = {}  # (环境, 层, 事件) → 最近一次事件页的（收到时刻, 证据, 取值）
        self._overtaken: dict[tuple, _Pushed] = {}  # (环境, 事件) → 最近一份因较早而没有采用的推送
        self._applied: set[str] = set()  # 已采用的推送
        self._latest: dict[tuple, list[_Glimpse]] = {}  # (环境, 事件) → 不能证明已被取代的全部证据。彼此先后不明
        self._pages: dict[tuple, list[tuple[int | None, _Statement]]] = {}  # (环境, 层, 系列) → 各系列页的（请求时刻, 内容）
        self._halts: dict[tuple, list[_Halt]] = {}  # (环境, 层, 对象) → 各次停用
        self._asked: dict[tuple, int] = {}  # (环境, 事件) → 最近一次事件页的请求时刻
        rows, frames = [], {}
        for r in records:  # 其余记录不留在内存里
            if r["kind"] == "ws_frame":
                if (msg := _frame(r["raw"])) is not None:
                    rows.append(r)
                    frames[id(r)] = msg
            elif r["kind"] == "rest_page" and (r["path"] in (SERIES_CHANGES, EVENT_CHANGES, EVENTS) or SERIES_PAGE.fullmatch(r["path"])):
                rows.append(r)
        for r in rows:
            _instant(r["received_at_ns"], "received_at_ns")
            if r.get("requested_at_ns") is not None:
                _instant(r["requested_at_ns"], "requested_at_ns")
        rows.sort(key=lambda r: (r["received_at_ns"], r["ingest_seq"], r["raw_ref"]))
        # 除代码版本外（回放清单另记源码摘要），决定全部答案的输入：所读各页与各帧（与给出次序无关）及其请求、收到时刻、官方费表与轮询时长上限
        self.sha256 = digest([[[r["environment"], *([r["connection_instance_id"]] if id(r) in frames else [r["path"], r["params"]]), r["received_at_ns"], r.get("requested_at_ns"), r["ingest_seq"], r["raw_ref"], sha256(r["raw"])] for r in rows],
                              {**vars(schedule), "confirmed_series": sorted(schedule.confirmed_series)}, max_poll_age_ns])  # fmt: skip
        for rec in rows:
            try:
                self._push(rec, frames[id(rec)]) if id(rec) in frames else self._apply(rec)
            except _BadPage as e:
                self.rejected.append({"raw_ref": rec["raw_ref"], "path": rec.get("path", FEE_FRAME), "reason": str(e)})

    # ---- 重放 ----

    def _apply(self, rec: dict) -> None:
        """整页先解析完再改变状态，坏页不留下任何影响。"""
        env, path, params, now, ref = rec["environment"], rec["path"], rec["params"], rec["received_at_ns"], rec["raw_ref"]
        body, asked = _body(rec["raw"]), rec.get("requested_at_ns")
        if asked is not None and asked > now:
            raise _BadPage("请求时刻晚于收到时刻")
        begun = now - CLOCK_GRACE_NS if asked is None else asked  # 排期列表用
        if path == SERIES_CHANGES:
            items = [_change(r, "series_ticker", "fee_type", "fee_multiplier", now, ref, nullable=False) for r in _rows(body, "series_fee_change_arr")]
            whole = set(params) <= {"show_historical"}
            self._announce(env, "series", items, {i for _, i, _ in items} if whole else None, now, begun)
            if whole:
                self._mark(env, "series_changes", None, now)
        elif path == EVENT_CHANGES:
            items = [_change(r, "event_ticker", "fee_type_override", "fee_multiplier_override", now, ref, nullable=True) for r in _rows(body, "event_fee_changes")]
            following = _cursor(body)
            seen, begun = self._join(env, params, following, {i for _, i, _ in items}, begun)
            self._announce(env, "event", items, seen, now, begun)
            if seen is not None:
                self._mark(env, "event_changes", None, now)
        elif path == EVENTS:
            _cursor(body)
            found = [(_text(r, "event_ticker"), _fee(r, "fee_type_override", "fee_multiplier_override", nullable=True)) for r in _rows(body, "events")]
            for ticker, fee in found:
                self._state(env, ticker, fee, now, ref, asked)
                self._agree(env, ticker, now, _Glimpse(fee, asked or 0, now, ref))  # 没有请求时刻，证明不了晚于任何证据
                self._mark(env, "event_page", ticker, now)
                self._paged[env, "event", ticker] = now, ref, fee
                if asked is not None:
                    self._asked[env, ticker] = max(asked, self._asked.get((env, ticker), asked))
        else:
            series, ticker = body.get("series"), SERIES_PAGE.fullmatch(path)[1]
            if not isinstance(series, dict) or _text(series, "ticker") != ticker:
                raise _BadPage("系列页与所请求的系列不符")
            fee = _fee(series, "fee_type", "fee_multiplier", nullable=False)
            key, page = (env, "series", ticker), _Statement(now, fee, now, ref)
            pages = self._pages.setdefault(key, [])
            if self._shows_new(key, asked, page, pages[-1][1].since_ns if pages else None):
                self._seen.setdefault(key, []).append(page)
                self._record(*key, now)
            pages.append((asked, page))
            self._mark(env, "series_page", ticker, now)

    def _push(self, rec: dict, msg: dict) -> None:
        """推送从收到时起算。同一帧键有过两份内容、没有合格的帧键、读不出或分不清先后的，都不采用，该事件停到之后的事件页为止。"""
        env, now, ref, sha = rec["environment"], rec["received_at_ns"], rec["raw_ref"], sha256(rec["raw"])
        body = msg.get("msg")
        event = body.get("event_ticker") if msg["type"] == FEE_FRAME and isinstance(body, dict) else None
        event = event if isinstance(event, str) and event else None
        (sid, seq), subscription = frame_key(msg), rec["connection_instance_id"]
        if sid is not None:
            sides = self._frames.setdefault((env, subscription, sid, seq), {})
            if sha in sides:
                return
            sides[sha] = event, now, ref
            if len(sides) > 1:
                for name in sorted({e for e, at, _ in sides.values() if e and at >= self._asked.get((env, e), at)}):  # 之后另有事件页的，不再靠这份推送
                    self._distrust(env, name, now, [r for _, _, r in sides.values()])
                return
        if msg["type"] != FEE_FRAME:
            return
        try:
            if event is None:
                raise _BadPage("缺少 event_ticker")
            if sid is None:
                raise _BadPage("sid 或 seq 不是不小于 1 的整数")
            if not {"fee_type_override", "fee_multiplier_override"} <= set(body):
                raise _BadPage("缺少费率字段")  # 清除写作 null，缺字段不是清除
            fee = _fee(body, "fee_type_override", "fee_multiplier_override", nullable=True)
        except _BadPage:
            if event is not None:
                self._distrust(env, event, now, [ref])
            raise
        key, sent = (env, event), msg.get("sending_ts_ms")
        new = _Pushed(sent * 10**6 if type(sent) is int else None, (subscription, sid), seq, _Statement(now, fee, now, ref))
        last = self._pushed.get(key)
        later = True if last is None else new.after(last)
        if later is False or (later is None and new.sent_ns is not None and new.sent_ns == last.sent_ns and fee == last.statement.fee):
            return self._passed_over(key, new)  # 更早的，或另一条连接送来的同一份
        prior = self._arrived.get(key)
        if prior and new.after(prior) is False:
            return self._passed_over(key, new)  # 比收到过的另一份更早
        self._arrived[key] = new
        if later:
            self._pushed[key] = new
        self._adopt(env, event, new, last, prior, later)
        sent_ns = now - CLOCK_GRACE_NS if new.sent_ns is None else new.sent_ns
        self._agree(env, event, now, _Glimpse(fee, sent_ns, now if new.sent_ns is None else max(sent_ns, min(sent_ns + 999_999, now)), ref, new.subscription))

    def _passed_over(self, key: tuple, old: _Pushed) -> None:
        """较早的推送晚到，不采用。但若更晚的那份可能只是预告，它就证明不了这份已被取代。"""
        self._overtaken[key] = old
        full = (key[0], "event", key[1])
        if not self._halted(full, now := old.statement.known_at_ns):
            self._maybe_announced(full, now)

    def _adopt(self, env: str, event: str, new: _Pushed, last: _Pushed | None, prior: _Pushed | None, later: bool | None) -> None:
        now, fee, ref = new.statement.known_at_ns, new.statement.fee, new.statement.evidence_id
        key = (env, event)
        known, halt = self._current((env, "event", event)), self._halted((env, "event", event), now)
        if halt:  # 只有此后发起的事件页能恢复，在途的页未必含这次变更。与所预告的不同，则不再以到期为止
            return self._distrust(env, event, now, [ref], halt.pending if halt.pending and halt.pending[1] == fee else None)
        if _at(known, now)[0] == fee:
            return
        if not later:
            return self._distrust(env, event, now, [last.statement.evidence_id, ref])
        if prior and new.after(prior) is None and prior.statement.fee != fee and now - prior.statement.known_at_ns <= CLOCK_GRACE_NS:
            return self._distrust(env, event, now, [prior.statement.evidence_id, ref])  # 刚到过一份先后不明的，可能比这份更晚
        # 与已见的事件页、已到期的排期比先后。页面内容取自请求与收到之间，其间发出的推送分不清；排期在到期那一刻生效
        bounds, page = [], self._paged.get((env, "event", event))
        if page:
            bounds.append((self._asked.get(key), *page[:2]))
        bounds += [(s.since_ns, s.since_ns, s.evidence_id) for s in _at(known, now)[1] if s in self._scheduled((env, "event", event))]
        unsure = []
        for begun, ended, source in bounds:
            if new.sent_ns is None:  # 没有写发出时刻，可能早于刚见的这份
                clash = now - ended <= CLOCK_GRACE_NS
            elif begun is not None and new.sent_ns < begun - CLOCK_GRACE_NS:
                return  # 早已被它取代
            else:
                clash = new.sent_ns <= ended
            if clash:
                unsure.append(source)
        if unsure:
            return self._distrust(env, event, now, [*unsure, ref])
        if due := next((s for s in known if s.fee == fee and s.since_ns > now), None):  # 也可能只是预告已排期的变更，协议没有说明
            return self._distrust(env, event, now, [due.evidence_id, ref], (due.since_ns, fee))
        self._seen.setdefault((env, "event", event), []).append(new.statement)
        self._applied.add(ref)
        self._record(env, "event", event, now)

    def _agree(self, env: str, event: str, now: int, new: _Glimpse | None = None) -> None:
        """每收一份证据后的最后一道核对：要给出费率，凡不能证明已被取代的证据都须与它一致，否则停用。各条规则先行判断，它们漏掉的次序由这里拦下。

        已到期的排期也是证据，所属时间即到期时刻，与何时收到无关。new 为空即刚收到排期。"""
        key = (env, "event", event)
        halts, seen = self._halts.get(key, []), self._seen.get(key, [])
        freed = bool(halts) and halts[-1].to_ns == now
        rest = self._latest.get((env, event), [])
        if new:
            rest = [g for g in rest if not g.before(new, strict=freed)]
            if not any(new.before(g) for g in rest if g.stream != new.stream or new.stream is None):
                rest.append(new)
            self._latest[env, event] = rest
        past = [s for s in self._scheduled(key) if s.since_ns <= now]
        due = max((s.since_ns for s in past), default=-1)
        valid = [(g.fee, g.evidence_id) for g in rest if g.until_ns >= due]
        if all(g.since_ns <= due for g in rest):
            valid += [(s.fee, s.evidence_id) for s in past if s.since_ns == due]
        if halt := self._halted(key, now):
            if len({fee for fee, _ in valid}) > 1:  # 停用期间又见到互相矛盾的，都留作依据，恢复须在它们之后
                self._distrust(env, event, now, [ref for _, ref in valid], halt.pending)
            return
        fee, sources = _at(self._current(key), now)
        if (sources and fee is None) or all(f == (fee or (None, None)) for f, _ in valid):
            if new is None:
                self._maybe_announced(key, now)
            return
        if freed:  # 刚凭这份证据恢复的，不算恢复
            halts[-1] = replace(halts[-1], to_ns=None, freed_by=None)
        if new and seen and seen[-1].evidence_id == new.evidence_id:
            seen.pop()
        self._distrust(env, event, now, [ref for _, ref in valid] + [s.evidence_id for s in sources] + ([new.evidence_id] if new else []))

    def _maybe_announced(self, key: tuple, now: int) -> None:
        """现值只凭推送，又知道有同值的排期尚未到期：那份推送可能只是预告，与先收到排期时一样停用到到期。其后有事件页见过该值的不算。"""
        env, _, event = key
        fee, sources = _at(known := self._current(key), now)
        fee = fee or (None, None)
        due = next((s for s in known if s.since_ns > now and s.fee == fee), None)
        if due is None or len(sources) > 1:
            return
        seen_at, _, shown = self._paged.get(key, (-1, "", None))
        last, old = self._arrived.get((env, event)), self._overtaken.get((env, event))
        if sources and sources[0].evidence_id in self._applied and not (shown == fee and seen_at >= sources[0].since_ns):
            return self._distrust(env, event, now, [sources[0].evidence_id, due.evidence_id], (due.since_ns, fee))
        if old and old.statement.fee != fee and last.statement.fee == fee:  # 与现值相同的推送可能是预告，那么晚到的较早一份未必已被取代
            sent = old.statement.known_at_ns if old.sent_ns is None else old.sent_ns
            replaced = any(s.since_ns >= sent for s in self._scheduled(key) if s in sources) or (shown == fee and self._asked.get((env, event), -1) > sent)
            if not replaced:
                self._distrust(env, event, now, [old.statement.evidence_id, last.statement.evidence_id, due.evidence_id], (due.since_ns, fee))

    def _distrust(self, env: str, event: str, now: int, refs: list[str], pending: tuple | None = None) -> None:
        key, sources = (env, "event", event), tuple(_Statement(now, (None, None), now, r) for r in dict.fromkeys(refs))
        halts = self._halts.setdefault(key, [])
        if halt := self._halted(key, now):
            told = {s.evidence_id for s in halt.sources}
            halts[-1] = replace(halt, last_ns=now, sources=halt.sources + tuple(s for s in sources if s.evidence_id not in told), pending=pending)
        else:
            halts.append(_Halt(now, now, sources, pending=pending))
        self._record(*key, now)

    def _halted(self, key: tuple, now: int) -> _Halt | None:
        halts = self._halts.get(key)
        return halts[-1] if halts and halts[-1].covers(now) else None

    def _join(self, env: str, params: dict, following: str, ids: set, begun: int) -> tuple[set | None, int]:
        """事件变更分页。只有从首页接到末页的完整一轮，才返回其中全部编号；另返回首页的请求时刻。"""
        cursor = params.get("cursor")
        waiting = self._chain.pop(env, None)
        if set(params) - {"limit", "cursor"} or (cursor and (waiting is None or waiting[0] != cursor)):
            return None, begun
        if cursor:
            ids, begun = ids | waiting[1], waiting[2]
        if following:
            self._chain[env] = (following, ids, begun)
            return None, begun
        return ids, begun

    def _announce(self, env: str, scope: str, items: list, listed: set | None, now: int, begun: int) -> None:
        """begun 为这份列表的请求时刻。与最近一次列出某项变更的列表请求重叠的，不能证明它已撤回，等下一轮。"""
        touched = set()
        for ticker, number, new in items:
            known = self._changes.setdefault((env, scope, ticker), {})
            old = known.get(number)
            self._listed[env, scope, ticker, number] = now
            if old and (old.since_ns, old.fee) == (new.since_ns, new.fee):
                continue
            if old and old.since_ns <= now:  # 已生效的不因同一编号再次出现而抹去
                known[f"{number}@{old.since_ns}:{old.evidence_id}"] = old
            known[number] = new
            touched.add(ticker)
        if listed is not None:
            for (e, s, ticker), known in self._changes.items():
                if (e, s) == (env, scope) and (gone := [n for n, c in known.items() if n not in listed and c.since_ns > now + CLOCK_GRACE_NS and self._listed[env, scope, ticker, n] <= begun]):
                    for n in gone:
                        del known[n]
                    touched.add(ticker)
        for ticker in touched:
            key = (env, scope, ticker)
            if (halt := self._halted(key, now)) and halt.pending and halt.pending not in {(s.since_ns, s.fee) for s in self._current(key)}:
                self._halts[key][-1] = replace(halt, pending=None)  # 此后再公告同样的排期，也不恢复以到期为止
            if scope == "event":
                self._agree(env, ticker, now)
            else:
                self._replay(key)
            self._record(env, scope, ticker, now)

    def _replay(self, key: tuple) -> None:
        """系列排期一有变动，就从头重放全部系列页，结果只取决于收到了什么，与排期先到后到无关。"""
        self._seen[key] = seen = []
        pages = self._pages.get(key, [])
        for n, (asked, page) in enumerate(pages):
            if self._shows_new(key, asked, page, pages[n - 1][1].since_ns if n else None):
                seen.append(page)

    def _shows_new(self, key: tuple, asked: int | None, page: _Statement, last: int | None) -> bool:
        """系列页是否证明了新的取值。分不清先后的不采用，等下一轮。last 为前一页的收到时刻。没有请求时刻的按最早可能算，与前一页则按收到次序。"""
        known, now = self._current(key), page.since_ns
        if known and _at(known, now)[0] == page.fee:
            return False
        if last is not None and asked is not None and asked < last:  # 两次请求重叠
            return False
        begun = now - CLOCK_GRACE_NS if asked is None else asked
        if any(begun - CLOCK_GRACE_NS <= s.since_ns <= now and _at(known, s.since_ns - 1)[0] == page.fee for s in known):  # 变更刚生效，页面仍是旧值。按请求时刻，返回得慢不影响
            return False
        return not any(begun <= s.since_ns <= now for s in self._scheduled(key))  # 在途期间有排期到期

    def _state(self, env: str, event: str, fee: tuple, now: int, ref: str, asked: int | None) -> None:
        """事件页与已知陈述一致时不新增陈述，否则从看到时起算。停用之后才发起的页解除停用，分不清先后的停用。"""
        key = (env, "event", event)
        known, halt = self._current(key), self._halted(key, now)
        freed = halt is not None and asked is not None and asked > halt.last_ns
        ended = replace(halt, to_ns=now, freed_by=_Statement(now, fee, now, ref)) if freed else None
        if known and _at(known, now)[0] == fee:
            if freed:
                self._halts[key][-1] = ended
                self._record(*key, now)
            return
        begun, against = asked or 0, []  # 没有请求时刻，不能排除在任何证据之前
        push = self._arrived.get((env, event))
        if push and begun <= push.statement.known_at_ns:  # 请求在途时到了推送：页面可能是推送之前的，也可能已是更晚的
            against = [push.statement.evidence_id]
        elif stale := [s.evidence_id for s in known if (now if asked is None else asked) - CLOCK_GRACE_NS <= s.since_ns <= now and (_at(known, s.since_ns - 1)[0] or (None, None)) == fee]:
            against = stale  # 刚得知新值或排期刚到期，随后请求的页却是之前的值：页面滞后，或又改了回去。按请求时刻，返回得慢不影响
        else:  # 在途期间有排期到期，页面是其前还是其后
            against = [s.evidence_id for s in self._scheduled(key) if begun <= s.since_ns <= now]
        if against:
            return None if halt else self._distrust(env, event, now, [*against, ref])
        self._seen.setdefault(key, []).append(_Statement(now, fee, now, ref))
        if freed:
            self._halts[key][-1] = ended
        self._record(*key, now)

    def _current(self, key: tuple) -> tuple[_Statement, ...]:
        rows = [*self._changes.get(key, {}).values(), *self._seen.get(key, [])]
        return tuple(sorted(rows, key=lambda s: (s.since_ns, s.known_at_ns, s.evidence_id, _null_first(s.fee))))

    def _scheduled(self, key: tuple) -> list[_Statement]:
        return list(self._changes.get(key, {}).values())

    def _record(self, env: str, scope: str, ticker: str, now: int) -> None:
        key = (env, scope, ticker)
        times, states = self._history.setdefault(key, ([], []))
        if times and times[-1] == now:
            states.pop()
        else:
            times.append(now)
        states.append(_State(self._current(key), tuple(self._halts.get(key, ()))))

    def _mark(self, env: str, kind: str, name: str | None, now: int) -> None:
        self._polled.setdefault((env, kind, name), []).append(now)

    # ---- 查询 ----

    def fee_as_of(self, environment: str, series_ticker: str, event_ticker: str, trade_time_ns: int, decision_time_ns: int) -> Answer:
        """trade_time 可以晚于 decision_time：按决策时已公布的排期作答。"""
        _instant(trade_time_ns, "trade_time_ns")
        _instant(decision_time_ns, "decision_time_ns")
        series = self._known(environment, "series", series_ticker, decision_time_ns)
        event = self._known(environment, "event", event_ticker, decision_time_ns)
        here = _resolve(series, event, trade_time_ns)
        if here is None:
            return Answer(reason="not_yet_available")
        # 停用过的，此后的答案都以恢复它的页为前提；又在停用中的，只凭使它停用的证据
        freed = [] if any(h.covers(trade_time_ns) for h in event.halts) else [h.freed_by for h in event.halts if h.freed_by and h.to_ns <= trade_time_ns][-1:]
        basis = (*here.sources, *freed)
        latest = max(basis, key=lambda s: (s.known_at_ns, s.evidence_id))  # 最晚得知的一份为准，其余所依据的另列
        related = tuple(sorted({s.evidence_id for s in basis} - {latest.evidence_id}))
        about = {"evidence_id": latest.evidence_id, "available_at_ns": latest.known_at_ns, "tier": "V1"}
        if here.fee is None:
            return Answer(None, "conflict", related_evidence=related, **about)
        kind, multiplier = here.fee
        if kind not in MAKER_MULTIPLIER:
            return Answer(None, "unsupported", detail=kind, **about)
        # 相邻而内容相同的段合并，轮询次数不影响区间
        same = lambda t: (s := _resolve(series, event, t)) is not None and (s.scope, s.fee) == (here.scope, here.fee)  # noqa: E731
        since = {s.since_ns for s in (*series.statements, *event.statements)} | {t for h in event.halts for t in (h.since_ns, h.end_ns) if t is not None}
        start = None
        for t in sorted((t for t in since if t <= trade_time_ns), reverse=True):
            if not same(t):
                break
            start = t
        end = next((t for t in sorted(since) if t > trade_time_ns and not same(t)), None)
        reasons = self._doubts(environment, series_ticker, event_ticker, kind, trade_time_ns, decision_time_ns)
        s = self.schedule
        content = {
            "scope": here.scope, "scope_ticker": series_ticker if here.scope == "series" else event_ticker, "fee_type": kind, "multiplier": multiplier,
            "taker_coefficient": s.taker_coefficient, "maker_coefficient": s.maker_coefficient, "maker_multiplier": MAKER_MULTIPLIER[kind],
            "rounding_rule": ROUNDING_RULE, "evidence_url": s.evidence_url,
        }  # fmt: skip
        version = FeeVersion(digest(content), **content, effective_from_ns=start, effective_to_ns=end, account_precision_e6=None,
                             status="scenario" if reasons else "verified", status_reason=",".join(reasons) or None)  # fmt: skip
        return Answer(version, related_evidence=related, **about)

    def _known(self, env: str, scope: str, ticker: str, decided: int) -> _State:
        times, states = self._history.get((env, scope, ticker), ((), ()))
        at = bisect_right(times, decided)
        return states[at - 1] if at else _State()

    def _doubts(self, env: str, series: str, event: str, kind: str, traded: int, decided: int) -> list[str]:
        def stale(what, name):
            times = self._polled.get((env, what, name), ())
            at = bisect_right(times, decided)
            return at == 0 or decided - times[at - 1] > self.max_poll_age_ns

        checks = (
            ("before_fee_schedule", traded < self.schedule.effective_from_ns),
            ("series_not_confirmed", series not in self.schedule.confirmed_series),
            ("maker_multiplier_unverified", MAKER_MULTIPLIER[kind] is None),
            ("series_page_stale", stale("series_page", series)),
            ("series_changes_stale", stale("series_changes", None)),
            ("event_page_stale", stale("event_page", event)),  # 待生效列表不含已生效的覆盖，只有事件页能证明现状
            ("event_changes_stale", stale("event_changes", None)),
        )
        return [name for name, doubtful in checks if doubtful]


def _null_first(fee: tuple) -> tuple:
    return tuple((v is not None, v or "") for v in fee)


def _at(statements: tuple[_Statement, ...], t: int) -> tuple[tuple | None, tuple[_Statement, ...]]:
    """t 时生效的陈述。同一时刻起效而内容不同时，费率为空，双方都列出。没有则为 (None, ())。"""
    past = [s for s in statements if s.since_ns <= t]
    last = [s for s in past if s.since_ns == past[-1].since_ns]
    if len({s.fee for s in last}) > 1:
        return None, tuple(last)
    return (last[0].fee, (last[0],)) if last else (None, ())


def _resolve(series: _State, event: _State, t: int) -> _Segment | None:
    """事件覆盖优先，类型与乘数各自独立回落到系列。"""
    if halt := next((h for h in event.halts if h.covers(t)), None):
        return _Segment("event", None, halt.sources)
    override, sources = _at(event.statements, t)
    if sources and override is None:
        return _Segment("event", None, sources)
    kind, multiplier = override or (None, None)
    scope = "series" if kind is None and multiplier is None else "event"
    if kind is None or multiplier is None:
        base, beneath = _at(series.statements, t)
        if not beneath:
            return None
        if base is None:
            return _Segment("series", None, beneath)
        kind, multiplier = kind or base[0], base[1] if multiplier is None else multiplier
        cleared = scope == "event" or any(s.since_ns <= t and s.fee != (None, None) for s in event.statements)
        sources = sources + beneath if cleared else beneath  # 从未有过覆盖的，只凭系列；有过而清除的，也凭那次清除
    return _Segment(scope, (kind, multiplier), sources)


# ---- 解析 ----


def _frame(raw: str) -> dict | None:
    try:
        msg = loads(raw)
    except ValueError:
        return None  # 无法辨认的帧由质量报告统计
    return msg if isinstance(msg, dict) and isinstance(msg.get("type"), str) and msg["type"] in CHANNEL else None


def _body(raw: str) -> dict:
    try:
        body = loads(raw)
    except ValueError:
        raise _BadPage("正文不是合法 JSON") from None
    if not isinstance(body, dict):
        raise _BadPage("正文不是对象")
    return body


def _rows(body: dict, name: str) -> list[dict]:
    rows = body.get(name)
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise _BadPage(f"缺少 {name}，或其中有非对象")
    return rows


def _cursor(body: dict) -> str:
    if not isinstance(body.get("cursor"), str):
        raise _BadPage("没有合法的 cursor")
    return body["cursor"]


def _text(row: dict, name: str) -> str:
    if not isinstance(row.get(name), str) or not row[name]:
        raise _BadPage(f"缺少 {name}")
    return row[name]


def _fee(row: dict, kind: str, multiplier: str, *, nullable: bool) -> tuple[str | None, str | None]:
    k, m = row.get(kind), row.get(multiplier)
    if not (nullable and k is None):
        k = _text(row, kind)
    if nullable and m is None:
        return k, None
    if isinstance(m, bool) or not isinstance(m, (int, Decimal)) or not 0 <= m <= 1000 or Decimal(m).as_tuple().exponent < -12:
        raise _BadPage(f"{multiplier} 不是合理的数值")
    text = format(Decimal(m), "f")
    return k, (text.rstrip("0").rstrip(".") if "." in text else text)


def _change(row: dict, ticker: str, kind: str, multiplier: str, now: int, ref: str, *, nullable: bool) -> tuple[str, str, _Statement]:
    try:
        at = utc_ns(_text(row, "scheduled_ts"))
    except (ValueError, OverflowError):
        raise _BadPage("scheduled_ts 不合法") from None
    return _text(row, ticker), _text(row, "id"), _Statement(at, _fee(row, kind, multiplier, nullable=nullable), now, ref)
