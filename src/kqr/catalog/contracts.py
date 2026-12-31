"""带版本的合约定义：由留存的目录页、系列页、条款与生命周期帧重放，按决策时刻查询。

定义在全部必需输入都收到之后才可见。历史接口只给最终定义，恒为 V3。
未知或缺失的必需字段从看到的时刻起停用该合约，不沿用旧定义。
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, fields, replace
from datetime import UTC, datetime

from kqr.catalog.mappings import APPROVALS, Approval
from kqr.catalog.markets import PageError, market_rows, source_definition
from kqr.catalog.rules import DefinitionInvalid, Template, plain, template
from kqr.catalog.types import AverageRule, Contract, ContractChange, ContractDefinition, FeeQuery, PriceRange
from kqr.core.canonical import digest, fixed, loads, utc_ns
from kqr.core.visibility import Answer, Fact, FactTable, _instant

SERIES_PAGE = re.compile(r"/series/(?!fee_changes$)([A-Za-z0-9_.-]+)")
STRIKES = {"greater": (True, False), "greater_or_equal": (True, False), "less": (False, True), "less_or_equal": (False, True), "between": (True, True)}
TIMES = {"open_time", "close_time", "latest_expiration_time"}
COUNT_STEP_E2 = 1  # 协议数量精度为 0.01 张，来源没有逐市场字段


@dataclass(frozen=True)
class _Seen:
    """一次观测的结论：可用的合约，或停用原因。"""

    contract: Contract | None
    reason: str | None = None
    detail: str | None = None
    against: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Dispute:
    """同一帧键，或同一更新时刻的目录页，出现不同内容。只有来源时刻晚于双方的目录页才能证明已覆盖争议，解除停用。"""

    seen: _Seen
    evidence_id: str
    until_ns: int  # 争议双方发出时刻的较晚者


@dataclass
class _Content:
    """市场字段目前的内容及其来源时刻。"""

    sha256: str
    source: tuple[int, int] | None  # (时刻, 精度)
    after_ns: int | None
    confirmed_ns: int | None  # 来源最近一次给出同样内容的时刻


@dataclass
class _Market:
    """某个合约目前已知的来源字段。patches 为尚未被目录页追上的帧：(发出时刻, 字段)。"""

    row: dict
    updated_ns: int
    seen_ns: int
    patches: list[tuple[int, dict]]
    page: tuple[str, dict]  # 目录页的引用与来源定义

    @property
    def current(self) -> dict:
        out = dict(self.row)
        for _, p in sorted(self.patches, key=lambda p: p[0]):
            out |= p
        return out


class ContractTable:
    """records 顺序不限。definitions、observations、templates 是标准层各表的内容；rejected 为整条隔离的原始记录。"""

    def __init__(self, records: Iterable[dict], approvals: Iterable[Approval] = APPROVALS, *, fees: FeeQuery | None = None):
        approvals = tuple(approvals)
        self._fees, self._approved = fees, {(a.environment, a.series_ticker, a.template_fingerprint, a.terms_sha256): a for a in approvals}
        if len(self._approved) != len(approvals):
            raise ValueError("映射登记重复")
        self._reviewed = {k[:3] for k, a in self._approved.items() if a.status == "mapped"}  # 至少有一份条款下获批的指纹
        self.definitions: dict[str, ContractDefinition] = {}
        self.observations: list[dict] = []
        self.rejected: list[dict] = []
        self._templates: dict[tuple, dict] = {}
        self._series: dict[tuple, dict] = {}  # (环境, 系列) → 结算源与条款地址
        self._terms: dict[tuple, str] = {}  # (环境, 地址) → 摘要
        self._belongs: dict[tuple, dict[str, dict]] = {}  # (环境, 事件) → 所称系列 → 出处（帧键，目录页为 None）→ 首个证据
        self._forged: dict[tuple, str] = {}  # (环境, 事件) → 帧键矛盾而作废的首个证据；此后只认目录页
        self._markets: dict[tuple, _Market] = {}
        self._frames: dict[tuple, tuple[str, str, str, str | None, int]] = {}  # 帧键 → (摘要, 引用, 消息类型, 合约或事件, 发出时刻)
        self._disputes: dict[tuple, _Dispute] = {}
        self._contents: dict[tuple, _Content] = {}
        self._changes: dict[tuple, list[ContractChange]] = {}
        self._listed: dict[tuple, tuple[_Seen, str | None]] = {}  # 最近一版的结论与市场字段摘要
        self._facts: list[Fact] = []
        kept = [r for r in records if r["kind"] in ("rest_page", "contract_terms", "ws_frame")]
        for r in kept:
            _instant(r["received_at_ns"], "received_at_ns")
        for rec in sorted(kept, key=lambda r: (r["received_at_ns"], r["ingest_seq"], r["raw_ref"])):
            try:
                self._apply(rec)
            except (PageError, _Unreadable) as e:
                self.rejected.append({"raw_ref": rec["raw_ref"], "reason": str(e)})
        self._table = FactTable(self._facts)

    # ---- 查询 ----

    def contract_as_of(self, environment: str, ticker: str, decision_time_ns: int, *, max_age_ns: int | None, min_tier: str = "V2") -> Answer:
        """龄期从最后一次看到该市场起算。规则模板未经批准时原因为 needs_mapping，detail 为其指纹；指纹已批准而条款文件变了时，detail 为 terms: 加新摘要。"""
        a = self._table.as_of((environment, "contract", ticker), decision_time_ns, max_age_ns=max_age_ns, min_tier=min_tier)
        if not a.ok:
            return a
        if a.value.reason:
            return replace(a, value=None, reason=a.value.reason, detail=a.value.detail, related_evidence=a.value.against)
        return replace(a, value=a.value.contract)

    def history(self, environment: str, ticker: str) -> tuple[ContractChange, ...]:
        """按收到次序列出现行来源的各版，内容未变的合并，保留最早一次。迟到的旧帧若描述更早的变更，来源时刻会小于前一版；被丢弃的旧内容不列。含事后信息，不得用于决策。"""
        return tuple(self._changes.get((environment, ticker), ()))

    def unproven(self, environment: str, ticker: str) -> tuple[Fact, ...]:
        """历史接口给出的最终定义，仅供审计与探索。"""
        return self._table.unproven((environment, "contract", ticker))

    @property
    def templates(self) -> list[dict]:
        return [self._templates[k] for k in sorted(self._templates)]

    # ---- 重放 ----

    def _apply(self, rec: dict) -> None:
        env = rec["environment"]
        if rec["kind"] == "contract_terms":
            key = (env, rec["url"])
            if self._terms.get(key) != rec["blob_sha256"]:
                self._terms[key] = rec["blob_sha256"]
                self._refresh(rec, lambda row, s: s["contract_terms_url"] == rec["url"])
        elif rec["kind"] == "ws_frame":
            self._frame(rec)
        elif m := SERIES_PAGE.fullmatch(rec["path"]):
            self._series_page(rec, m[1])
        elif rec["path"] == "/events":
            self._belong(rec, _loads(rec["raw"]).get("events"))
        elif rec["path"] in ("/markets", "/historical/markets"):
            rows, _ = market_rows(rec["raw"])
            asked = rec["params"].get("series_ticker")
            for row in rows:
                # 归属以行内事件代码为准，不靠请求补齐。证明不了归属的行不用，也不算看到市场
                event = row.get("event_ticker")
                if not isinstance(event, str) or not event:
                    self._page_row(rec, row, str(asked or ""))  # 缺必需字段：停用该市场，不会产生定义
                elif not (series := event.partition("-")[0]) or asked and series != asked:
                    self.rejected.append({"raw_ref": rec["raw_ref"], "ticker": row["ticker"], "reason": "series_mismatch" if series else "series_unproven"})
                else:
                    self._page_row(rec, row, series)

    def _series_page(self, rec: dict, name: str) -> None:
        body = _loads(rec["raw"])
        row = body.get("series")
        if not isinstance(row, dict) or row.get("ticker") != name:
            raise _Unreadable("series_mismatch")
        kept = {k: row.get(k) for k in ("settlement_sources", "contract_terms_url")}
        key = (rec["environment"], name)
        if self._series.get(key) != kept:
            self._series[key] = kept
            self._refresh(rec, lambda row, s: s is kept)

    def _belong(self, rec: dict, rows, frame: tuple | None = None) -> None:
        """事件目录页与事件创建帧独立给出所属系列。市场页的事件代码前缀只是命名惯例，不足以放行。"""
        if not isinstance(rows, list) or not all(isinstance(r, dict) and all(isinstance(r.get(k), str) and r[k] for k in ("event_ticker", "series_ticker")) for r in rows):
            raise _Unreadable("unreadable_events")
        changed = set()
        for row in rows:
            said = self._belongs.setdefault((rec["environment"], row["event_ticker"]), {}).setdefault(row["series_ticker"], {})
            if frame not in said:
                if not said or frame is None:
                    changed.add(row["event_ticker"])
                said[frame] = rec["raw_ref"]
        if changed:
            self._refresh(rec, lambda row, s: row.get("event_ticker") in changed)

    def _forge(self, rec: dict, frame: tuple, event: str, first_ref: str) -> None:
        """同一帧键内容不同，双方都不能证明事件所属。该帧作废，此后须有目录页；其他出处所称的矛盾照旧。"""
        key = (rec["environment"], event)
        said = {name: {k: ref for k, ref in sources.items() if k != frame} for name, sources in self._belongs.get(key, {}).items()}
        self._belongs[key] = {name: sources for name, sources in said.items() if sources}
        self._forged.setdefault(key, first_ref)
        self._refresh(rec, lambda row, s: row.get("event_ticker") == event)

    def _refresh(self, rec: dict, touched) -> None:
        """系列、条款或事件归属变化后，重新判定受影响的已知合约。不算看到市场，龄期不更新。"""
        for (env, ticker), m in self._markets.items():
            series = self._series.get((env, m.row["_series"]))
            if env == rec["environment"] and series is not None and touched(m.row, series):
                self._emit(rec, env, ticker, m)

    def _page_row(self, rec: dict, row: dict, series: str) -> None:
        env, ticker, now = rec["environment"], row["ticker"], rec["received_at_ns"]
        row = {**row, "_series": series}
        if rec["path"] == "/historical/markets":
            seen, definition = self._judge(env, row, rec["received_at_ns"])
            if definition:
                self._observe(rec, definition, "V3")
            self._facts.append(Fact((env, "contract", ticker), _order(rec), seen, rec["raw_ref"], None, "V3", now))
            return
        try:
            updated = utc_ns(row["updated_time"])
        except (KeyError, TypeError, ValueError):
            updated = 0  # 不能证明这一页晚于某帧，帧的内容继续保留
        m = self._markets.get((env, ticker))
        if m and updated < m.updated_ns:
            self.rejected.append({"raw_ref": rec["raw_ref"], "ticker": ticker, "reason": "superseded"})
            return
        page = (rec["raw_ref"], source_definition({k: v for k, v in row.items() if k != "_series"}))
        if m and updated == m.updated_ns and page[1] != m.page[1]:
            # 同一更新时刻内容不同，无从判断哪份在后
            self._dispute(rec, env, ticker, "market_page", m.page[0], updated)
            return
        patches = [p for p in m.patches if p[0] > updated] if m else []
        self._markets[env, ticker] = m = _Market(row, updated, now, patches, page)
        if (d := self._disputes.get((env, ticker))) and updated > d.until_ns:
            del self._disputes[env, ticker]
        self._content(env, ticker, m, (updated, _precision(row["updated_time"])) if updated else None)
        self._emit(rec, env, ticker, m)

    def _frame(self, rec: dict) -> None:
        try:
            msg = _loads(rec["raw"])
        except _Unreadable:
            return  # 无法辨认的帧由质量报告统计；它不属于任何合约
        kind, body = msg.get("type"), msg.get("msg")
        if kind not in ("market_lifecycle_v2", "event_lifecycle"):
            return
        name = body.get("market_ticker" if kind == "market_lifecycle_v2" else "event_ticker") if isinstance(body, dict) else None
        name = name if isinstance(name, str) and name else None
        if kind == "event_lifecycle" and not all(type(msg.get(k)) is int for k in ("sid", "seq")):
            raise _Unreadable("unsequenced_frame")  # 没有帧键就查不出矛盾，不能作证
        env, key = rec["environment"], (rec["environment"], rec["connection_instance_id"], str(msg.get("sid")), str(msg.get("seq")))
        sent = msg.get("sending_ts_ms")
        source = (sent * 10**6, 10**6) if type(sent) is int else None
        sent = source[0] if source else rec["received_at_ns"]
        if first := self._frames.get(key):
            sha, first_ref, first_kind, first_name, first_sent = first
            if sha != rec["raw_sha256"]:
                for k, n in sorted({(first_kind, first_name), (kind, name)} - {(first_kind, None), (kind, None)}):
                    if k == "event_lifecycle":
                        self._forge(rec, key, n, first_ref)
                    else:
                        self._distrust(rec, env, n, first_ref, max(sent, first_sent))
            return
        self._frames[key] = (rec["raw_sha256"], rec["raw_ref"], kind, name, sent)
        if name is None:
            raise _Unreadable("unreadable_frame")
        if kind == "event_lifecycle":
            return self._belong(rec, [body], key)
        patch = _patch(body)
        m = self._markets.get((env, name))
        if patch is not None and m is None:
            self.rejected.append({"raw_ref": rec["raw_ref"], "reason": "no_definition_yet"})
        if patch is not None and m is not None and sent > m.updated_ns:  # 迟到的旧帧不能覆盖更新的目录页
            m.patches.append((sent, patch))
            m.seen_ns = rec["received_at_ns"]
            self._content(env, name, m, source)
            self._emit(rec, env, name, m)

    def _distrust(self, rec: dict, env: str, ticker: str, first_ref: str, until: int) -> None:
        """双方都不能作证。从看到矛盾起停用；尚无目录页时先记下，免得随后到达的旧页被当真。"""
        m = self._markets.get((env, ticker))
        if m and m.updated_ns > until:
            return  # 已有晚于双方的目录页
        if d := self._disputes.get((env, ticker)):
            self._disputes[env, ticker] = replace(d, until_ns=max(d.until_ns, until))
            return
        self._dispute(rec, env, ticker, "lifecycle_frame", first_ref, until)

    def _dispute(self, rec: dict, env: str, ticker: str, what: str, first_ref: str, until: int) -> None:
        self._disputes.setdefault((env, ticker), _Dispute(_Seen(None, "conflict", what, (first_ref,)), rec["raw_ref"], until))
        if m := self._markets.get((env, ticker)):
            self._emit(rec, env, ticker, m)

    def _content(self, env: str, ticker: str, m: _Market, source: tuple[int, int] | None) -> None:
        """来源刚给出一次市场字段。内容变了则另起一段，否则只推后“仍为此内容”的时刻。"""
        key, at = (env, ticker), source[0] if source else None
        row = {k: _same_instant(v) if k in TIMES else v for k, v in source_definition(m.current).items()}
        sha, old = digest(row), self._contents.get(key)
        if old is None or old.sha256 != sha:
            before = old.confirmed_ns if old else None
            self._contents[key] = _Content(sha, source, before if None not in (before, at) and before < at else None, at)
        elif at is not None:
            old.confirmed_ns = max(at, old.confirmed_ns or at)

    def _list(self, rec: dict, env: str, ticker: str, seen: _Seen, evidence_id: str) -> None:
        key = (env, ticker)
        c = self._contents.get(key)
        last, sha = self._listed.get(key), c.sha256 if c else None
        self._listed[key] = (seen, sha)
        if last and last[0] == seen:
            return
        source, precision = c.source if c and c.source else (None, None)
        self._changes.setdefault(key, []).append(ContractChange(
            seen.contract, seen.reason, seen.detail, "market" if c and (last is None or last[1] != sha) else "evidence", source, precision, c.after_ns if c else None, rec["received_at_ns"], evidence_id,
        ))  # fmt: skip

    def _emit(self, rec: dict, env: str, ticker: str, m: _Market) -> None:
        now = rec["received_at_ns"]
        if d := self._disputes.get((env, ticker)):
            self._facts.append(Fact((env, "contract", ticker), _order(rec), d.seen, d.evidence_id, now, "V1", m.seen_ns))
            self._contents.pop((env, ticker), None)  # 争议各方都不能作证，既不给来源时刻，也不作下界
            self._list(rec, env, ticker, d.seen, d.evidence_id)
            return
        seen, definition = self._judge(env, m.current, now)
        if definition:
            self._observe(rec, definition, "V1")
        self._facts.append(Fact((env, "contract", ticker), _order(rec), seen, rec["raw_ref"], now, "V1", m.seen_ns))
        self._list(rec, env, ticker, seen, rec["raw_ref"])

    def _judge(self, env: str, row: dict, now: int) -> tuple[_Seen, ContractDefinition | None]:
        if not isinstance(row.get("event_ticker"), str) or not row["event_ticker"]:
            return _Seen(None, "unsupported", "缺少 event_ticker，或类型不符"), None
        series = self._series.get((env, row["_series"]))
        if series is None:
            return _Seen(None, "not_yet_available", "series"), None
        url = series["contract_terms_url"]
        terms = self._terms.get((env, url)) if isinstance(url, str) else None
        if terms is None:
            return _Seen(None, "not_yet_available", "terms"), None
        try:
            t = template(row, series)
            d = self._define(env, row, t, url, terms, now)
        except DefinitionInvalid as e:
            return _Seen(None, "unsupported", str(e)), None
        a = self._approved.get((env, d.series_ticker, t.fingerprint, terms))
        mapped = a is not None and a.status == "mapped"
        if mapped:
            _agree(a, t)
        self._templates[env, d.series_ticker, t.fingerprint] = {
            "environment": env, "series_ticker": d.series_ticker, "template_fingerprint": t.fingerprint, **{k: list(v) if isinstance(v, tuple) else v for k, v in t.meaning.items()},
            "mapping_status": a.status if a and a.status != "proposed" else "needs_mapping",
        }  # fmt: skip
        if not mapped:
            return _Seen(None, "needs_mapping", f"terms:{terms}" if (env, d.series_ticker, t.fingerprint) in self._reviewed else t.fingerprint), d
        said = self._belongs.get((env, d.event_ticker), {})
        if others := [next(iter(sources.values())) for name, sources in said.items() if name != d.series_ticker]:
            return _Seen(None, "conflict", "event_series", tuple(others)), d
        if (forged := self._forged.get((env, d.event_ticker))) and None not in said.get(d.series_ticker, ()):
            return _Seen(None, "conflict", "event_series", (forged,)), d
        if not said:
            return _Seen(None, "not_yet_available", "event_series"), d
        return _Seen(Contract(d, t.comparison, t.payout_model, a.rule, t.market_day)), d

    def _define(self, env: str, row: dict, t: Template, url: str, terms: str, now: int) -> ContractDefinition:
        def typed(name, kind):
            if type(row.get(name)) is not kind or row[name] == "":
                raise DefinitionInvalid(f"缺少 {name}，或类型不符")
            return row[name]

        def instant(name):
            try:
                return utc_ns(typed(name, str))
            except ValueError:
                raise DefinitionInvalid(f"{name} 不是带时区的时间") from None

        kind, lo, hi = row.get("strike_type") or None, plain(row.get("floor_strike")), plain(row.get("cap_strike"))
        if kind is not None and kind not in STRIKES:
            raise DefinitionInvalid("行权方式未知")
        known = lo is not None or hi is not None
        if known and (kind is None or STRIKES[kind] != (lo is not None, hi is not None)):
            raise DefinitionInvalid("行权价与行权方式不符")
        event = typed("event_ticker", str)
        d = ContractDefinition(
            "", env, row["ticker"], event, row["_series"], typed("exchange_index", int), typed("market_type", str), kind, "known" if known else "pending", lo, hi, t.strike_unit,
            instant("open_time"), instant("close_time"), typed("can_close_early", bool), instant("latest_expiration_time"), typed("settlement_timer_seconds", int),
            _grid(row.get("price_ranges")), COUNT_STEP_E2, self._fee(env, row["_series"], event, now), t.fingerprint, url, terms,
        )  # fmt: skip
        return replace(d, definition_sha256=digest({k: v for k, v in as_row(d).items() if k != "definition_sha256"}))

    def _fee(self, env: str, series: str, event: str, now: int) -> str:
        if self._fees is None:
            return "unresolved:not_provided"
        a = self._fees.fee_as_of(env, series, event, now, now)
        return a.value.fee_version_id if a.ok else f"unresolved:{a.reason}"

    def _observe(self, rec: dict, d: ContractDefinition, tier: str) -> None:
        self.definitions.setdefault(d.definition_sha256, d)
        now = rec["received_at_ns"]
        self.observations.append({
            "environment": d.environment, "ticker": d.ticker, "definition_sha256": d.definition_sha256, "observed_at_ns": now, "available_at_ns": now if tier == "V1" else None,
            "visibility_tier": tier, "ingest_seq": rec["ingest_seq"], "evidence_ref": rec["raw_ref"],
        })  # fmt: skip


class _Unreadable(ValueError):
    pass


def _loads(raw: str) -> dict:
    try:
        body = loads(raw)
    except ValueError:
        raise _Unreadable("invalid_json") from None
    if not isinstance(body, dict):
        raise _Unreadable("not_an_object")
    return body


def _same_instant(text):
    """同一时刻的不同写法算同一内容；不是时间的原样保留。"""
    try:
        return utc_ns(text)
    except (TypeError, ValueError):
        return text


def _precision(text: str) -> int:
    """时间原文的精度，纳秒。text 已能解析。"""
    m = re.search(r"\.(\d+)", text)
    return 10 ** (9 - len(m[1])) if m else 10**9


def _order(rec: dict) -> tuple:
    return (rec["received_at_ns"], rec["ingest_seq"], rec["raw_ref"])


def _patch(body: dict) -> dict | None:
    """只取会改变定义的帧。created 缺少必需字段，等目录页；判定与结算属于标签。"""
    event = body.get("event_type")
    if event == "metadata_updated":
        return {k: body[k] for k in ("strike_type", "floor_strike", "cap_strike") if k in body}
    if event == "close_date_updated":
        at = body.get("close_ts")
        return {"close_time": _iso(at * 10**9) if type(at) is int and 0 < at < 2**33 else None}
    if event == "price_level_structure_updated":
        return {"price_ranges": body.get("price_ranges")}
    return None


def _grid(ranges) -> tuple[PriceRange, ...]:
    """须从 0 到 1 首尾相接，各段恰为整数档。"""
    try:
        out = tuple(PriceRange(*(fixed(r[k], 4) for k in ("start", "end", "step"))) for r in ranges)
    except (TypeError, KeyError, ValueError):
        raise DefinitionInvalid("价格网格不合法") from None
    edges = [0, *(r.end_e4 for r in out)]
    if not out or edges[-1] != 10_000 or any(r.start_e4 != a or r.step_e4 <= 0 or r.end_e4 <= a or (r.end_e4 - a) % r.step_e4 for r, a in zip(out, edges)):
        raise DefinitionInvalid("价格网格不连续或不整除")
    return out


def _agree(a: Approval, t: Template) -> None:
    """登记的映射须与文本解析结果一致，防止登记时张冠李戴。"""
    average = isinstance(a.rule, AverageRule)
    want = (a.rule.index, "USD") if average else (a.rule.climate_code, a.rule.unit)
    windowed = t.observation_window.startswith(f"{a.rule.window_s}s average") if average else t.observation_window == "market_day" and t.market_day is not None
    if want != (t.station_or_index, t.strike_unit) or not windowed or a.rule.settlement_source != t.settlement_sources[0] or t.payout_model != "binary_1usd" or t.comparison not in STRIKES:
        raise ValueError(f"{a.series_ticker} 的映射 {a.rule.mapping_id} 与规则文本不符")


def _iso(ns: int) -> str:
    seconds, rest = divmod(ns, 10**9)
    return f"{datetime.fromtimestamp(seconds, UTC):%Y-%m-%dT%H:%M:%S}{f'.{rest:09}'.rstrip('0') if rest else ''}Z"


def as_row(d: ContractDefinition) -> dict:
    """标准层的一行，见 contracts/contract_version.schema.json。时间统一为 UTC 文本，价格保留四位小数。"""
    e4 = lambda v: f"{v // 10_000}.{v % 10_000:04}"  # noqa: E731
    out = {f.name: getattr(d, f.name) for f in fields(d)}
    for name in ("open_time", "close_time", "latest_expiration_time"):
        out[name] = _iso(out.pop(f"{name}_ns"))
    for name in ("floor_strike", "cap_strike"):
        out[f"{name}_raw"] = out.pop(name)
    out["price_ranges"] = [{"start": e4(r.start_e4), "end": e4(r.end_e4), "step": e4(r.step_e4)} for r in d.price_ranges]
    return out
