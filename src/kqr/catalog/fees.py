"""费率版本：由留存的公开页重放出每个时刻所知的费率陈述，再按成交时刻取生效的一段。

一条陈述是“自某刻起，费率为某值”，来自已排期的变更，或系列页、事件页给出的现状。费用计算不在此处。
"""

import re
from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal

from kqr.catalog.types import ROUNDING_RULE, FeeVersion
from kqr.core.canonical import digest, loads, sha256, utc_ns
from kqr.core.visibility import Answer, _instant

SERIES_PAGE = re.compile(r"/series/(?!fee_changes$)([A-Za-z0-9_.-]+)")
SERIES_CHANGES, EVENT_CHANGES, EVENTS = "/series/fee_changes", "/events/fee_changes", "/events"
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
class _Segment:
    scope: str
    fee: tuple[str, str] | None  # 为空即冲突
    sources: tuple[_Statement, ...]


class FeeTable:
    """records 为任意次序的留存记录，只读其中的公开费率页。rejected 列出整页隔离的坏页。"""

    def __init__(self, records: Iterable[dict], schedule: FeeSchedule = CURRENT, *, max_poll_age_ns: int = 3600 * 10**9):
        _instant(schedule.effective_from_ns, "effective_from_ns")
        _instant(max_poll_age_ns, "max_poll_age_ns")
        if max_poll_age_ns < 0:
            raise ValueError("轮询时长上限不能为负")
        self.schedule, self.max_poll_age_ns = schedule, max_poll_age_ns
        self.rejected: list[dict] = []
        self._polled: dict[tuple, list[int]] = {}  # (环境, 种类, 对象) → 成功轮询的时刻
        self._history: dict[tuple, tuple[list[int], list[tuple[_Statement, ...]]]] = {}  # (环境, 层, 对象) → 各时刻所知的陈述
        self._changes: dict[tuple, dict[str, _Statement]] = {}  # (环境, 层, 对象) → 变更编号 → 陈述
        self._seen: dict[tuple, list[_Statement]] = {}  # (环境, 层, 对象) → 现状页给出的陈述
        self._chain: dict[str, tuple[str, set]] = {}  # 环境 → 未走完的事件变更轮询：(下一游标, 已见编号)
        rows = [r for r in records if r["kind"] == "rest_page" and (r["path"] in (SERIES_CHANGES, EVENT_CHANGES, EVENTS) or SERIES_PAGE.fullmatch(r["path"]))]
        for r in rows:
            _instant(r["received_at_ns"], "received_at_ns")
        rows.sort(key=lambda r: (r["received_at_ns"], r["ingest_seq"], r["raw_ref"]))
        # 除代码版本外（回放清单另记源码摘要），决定全部答案的输入：所读各页（与给出次序无关）、官方费表与轮询时长上限
        self.sha256 = digest([[[r["environment"], r["path"], r["params"], r["received_at_ns"], r["ingest_seq"], r["raw_ref"], sha256(r["raw"])] for r in rows],
                              {**vars(schedule), "confirmed_series": sorted(schedule.confirmed_series)}, max_poll_age_ns])  # fmt: skip
        for rec in rows:
            try:
                self._apply(rec)
            except _BadPage as e:
                self.rejected.append({"raw_ref": rec["raw_ref"], "path": rec["path"], "reason": str(e)})

    # ---- 重放 ----

    def _apply(self, rec: dict) -> None:
        """整页先解析完再改变状态，坏页不留下任何影响。"""
        env, path, params, now, ref = rec["environment"], rec["path"], rec["params"], rec["received_at_ns"], rec["raw_ref"]
        body = _body(rec["raw"])
        if path == SERIES_CHANGES:
            items = [_change(r, "series_ticker", "fee_type", "fee_multiplier", now, ref, nullable=False) for r in _rows(body, "series_fee_change_arr")]
            whole = set(params) <= {"show_historical"}
            self._announce(env, "series", items, {i for _, i, _ in items} if whole else None, now)
            if whole:
                self._mark(env, "series_changes", None, now)
        elif path == EVENT_CHANGES:
            items = [_change(r, "event_ticker", "fee_type_override", "fee_multiplier_override", now, ref, nullable=True) for r in _rows(body, "event_fee_changes")]
            following = _cursor(body)
            seen = self._join(env, params, following, {i for _, i, _ in items})
            self._announce(env, "event", items, seen, now)
            if seen is not None:
                self._mark(env, "event_changes", None, now)
        elif path == EVENTS:
            _cursor(body)
            found = [(_text(r, "event_ticker"), _fee(r, "fee_type_override", "fee_multiplier_override", nullable=True)) for r in _rows(body, "events")]
            for ticker, fee in found:
                self._state(env, "event", ticker, fee, now, ref)
                self._mark(env, "event_page", ticker, now)
        else:
            series, ticker = body.get("series"), SERIES_PAGE.fullmatch(path)[1]
            if not isinstance(series, dict) or _text(series, "ticker") != ticker:
                raise _BadPage("系列页与所请求的系列不符")
            self._state(env, "series", ticker, _fee(series, "fee_type", "fee_multiplier", nullable=False), now, ref)
            self._mark(env, "series_page", ticker, now)

    def _join(self, env: str, params: dict, following: str, ids: set) -> set | None:
        """事件变更分页。只有从首页接到末页的完整一轮，才返回其中全部编号。"""
        cursor = params.get("cursor")
        waiting = self._chain.pop(env, None)
        if set(params) - {"limit", "cursor"} or (cursor and (waiting is None or waiting[0] != cursor)):
            return None
        ids = ids | waiting[1] if cursor else ids
        if following:
            self._chain[env] = (following, ids)
            return None
        return ids

    def _announce(self, env: str, scope: str, items: list, listed: set | None, now: int) -> None:
        touched = set()
        for ticker, number, new in items:
            known = self._changes.setdefault((env, scope, ticker), {})
            old = known.get(number)
            if old and (old.since_ns, old.fee) == (new.since_ns, new.fee):
                continue
            if old and old.since_ns <= now:  # 已生效的不因同一编号再次出现而抹去
                known[f"{number}@{old.since_ns}:{old.evidence_id}"] = old
            known[number] = new
            touched.add(ticker)
        if listed is not None:
            for (e, s, ticker), known in self._changes.items():
                if (e, s) == (env, scope) and (gone := [n for n, c in known.items() if n not in listed and c.since_ns > now + CLOCK_GRACE_NS]):
                    for n in gone:
                        del known[n]
                    touched.add(ticker)
        for ticker in touched:
            self._record(env, scope, ticker, now)

    def _state(self, env: str, scope: str, ticker: str, fee: tuple, now: int, ref: str) -> None:
        """现状页与已知陈述一致时不新增陈述，否则从看到时起算。"""
        key = (env, scope, ticker)
        known = self._current(key)
        if known and _at(known, now)[0] == fee:
            return
        recent = [s.since_ns for s in known if now - CLOCK_GRACE_NS < s.since_ns <= now]
        if recent and _at(known, min(recent) - 1)[0] == fee:
            return  # 变更刚生效，页面仍是旧值，等下一轮
        self._seen.setdefault(key, []).append(_Statement(now, fee, now, ref))
        self._record(env, scope, ticker, now)

    def _current(self, key: tuple) -> tuple[_Statement, ...]:
        rows = [*self._changes.get(key, {}).values(), *self._seen.get(key, [])]
        return tuple(sorted(rows, key=lambda s: (s.since_ns, s.known_at_ns, s.evidence_id, _null_first(s.fee))))

    def _record(self, env: str, scope: str, ticker: str, now: int) -> None:
        key = (env, scope, ticker)
        times, states = self._history.setdefault(key, ([], []))
        if times and times[-1] == now:
            states[-1] = self._current(key)
        else:
            times.append(now)
            states.append(self._current(key))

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
        latest = max(here.sources, key=lambda s: (s.known_at_ns, s.evidence_id))
        about = {"evidence_id": latest.evidence_id, "available_at_ns": latest.known_at_ns, "tier": "V1"}
        if here.fee is None:
            return Answer(None, "conflict", related_evidence=tuple(sorted({s.evidence_id for s in here.sources} - {latest.evidence_id})), **about)
        kind, multiplier = here.fee
        if kind not in MAKER_MULTIPLIER:
            return Answer(None, "unsupported", detail=kind, **about)
        # 相邻而内容相同的段合并，轮询次数不影响区间
        same = lambda t: (s := _resolve(series, event, t)) is not None and (s.scope, s.fee) == (here.scope, here.fee)  # noqa: E731
        since = {s.since_ns for s in (*series, *event)}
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
        return Answer(version, **about)

    def _known(self, env: str, scope: str, ticker: str, decided: int) -> tuple[_Statement, ...]:
        times, states = self._history.get((env, scope, ticker), ((), ()))
        at = bisect_right(times, decided)
        return states[at - 1] if at else ()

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


def _resolve(series: tuple[_Statement, ...], event: tuple[_Statement, ...], t: int) -> _Segment | None:
    """事件覆盖优先，类型与乘数各自独立回落到系列。"""
    override, sources = _at(event, t)
    if sources and override is None:
        return _Segment("event", None, sources)
    kind, multiplier = override or (None, None)
    scope = "series" if kind is None and multiplier is None else "event"
    if kind is None or multiplier is None:
        base, beneath = _at(series, t)
        if not beneath:
            return None
        if base is None:
            return _Segment("series", None, beneath)
        kind, multiplier = kind or base[0], base[1] if multiplier is None else multiplier
        sources = beneath if scope == "series" else sources + beneath
    return _Segment(scope, (kind, multiplier), sources)


# ---- 解析 ----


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
