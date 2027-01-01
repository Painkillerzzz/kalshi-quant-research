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
from kqr.catalog.roster import RECEIPTS, Claims, Sightings
from kqr.catalog.rules import DefinitionInvalid, Template, plain, template
from kqr.catalog.types import AverageRule, CatalogMember, CatalogRoster, Contract, ContractDefinition, ExploratoryContract, FeeQuery, PriceRange, RuleChange
from kqr.core.canonical import digest, fixed, loads, utc_ns
from kqr.core.visibility import Answer, Fact, FactTable, _instant
from kqr.standard.relay import frame_key

SERIES_PAGE = re.compile(r"/series/(?!fee_changes$)([A-Za-z0-9_.-]+)")
STRIKES = {"greater": (True, False), "greater_or_equal": (True, False), "less": (False, True), "less_or_equal": (False, True), "between": (True, True)}
TIMES = ("open_time", "close_time", "latest_expiration_time")
COUNT_STEP_E2 = 1  # 协议数量精度为 0.01 张，来源没有逐市场字段


@dataclass(frozen=True)
class _Seen:
    """一次观测的结论：可用的合约，或停用原因。"""

    contract: Contract | None
    reason: str | None = None
    detail: str | None = None
    against: tuple[str, ...] = ()
    trial: "_Seen | None" = None  # 映射尚为 proposed 时，假如获批会得到的结论。只供 explore_as_of


@dataclass(frozen=True)
class _Dispute:
    """同一帧键，或同一更新时刻的目录页，出现不同内容。只有来源时刻晚于双方的目录页才能证明已覆盖争议，解除停用。"""

    seen: _Seen
    evidence_id: str
    until_ns: int  # 争议双方发出时刻的较晚者


@dataclass(frozen=True)
class _Claim:
    """来源在某一时刻给出的字段。fields 为空即争议：该时段内各字段都未知。"""

    span: tuple[int, int] | None  # 来源时刻的可能范围，半开。没有来源时刻则为空
    fields: dict | None
    known_at_ns: int
    evidence_id: str
    others: tuple[str, ...] = ()  # 同一内容的重送，与争议的其余各方


def _frozen(value):
    """可作键的同一内容：两值相等当且仅当所得相等，数字的不同写法仍相等。"""
    if isinstance(value, dict):
        return dict, frozenset((k, _frozen(v)) for k, v in value.items())
    return (list, tuple(map(_frozen, value))) if isinstance(value, list) else value


class _Source:
    """同一出处给出的各份不同内容：同一帧键的帧，或同一市场同一更新时刻的目录页。多于一份即自相矛盾，与收到次序及其间收到什么无关。"""

    def __init__(self):
        self.versions: dict[object, list] = {}  # 内容 → [所称, 各次收到的引用]，按首次收到的次序

    def add(self, content, claim: _Claim) -> None:
        v = self.versions.setdefault(_frozen(content), [claim, []])
        v[1].append(claim.evidence_id)
        if claim.span and v[0].span and claim.span[1] < v[0].span[1]:
            v[0] = claim  # 同一时刻写得更精确

    def sides(self) -> list[tuple[tuple[int, int] | None, str]]:
        return [(c.span, c.evidence_id) for c, _ in self.versions.values()]

    def claims(self, timed: bool = True) -> list[_Claim]:
        """各方都不作证，改记一段各字段都未知的争议。timed 为假表示这些内容没有共同的来源时刻，彼此不算矛盾。"""
        if not timed or len(self.versions) < 2:
            return [replace(c, others=tuple(refs)) for c, refs in self.versions.values()]
        sides = [c for c, _ in self.versions.values()]
        span = None if any(c.span is None for c in sides) else (min(c.span[0] for c in sides), max(c.span[1] for c in sides))
        return [_Claim(span, None, sides[0].known_at_ns, sides[0].evidence_id, tuple(r for _, refs in self.versions.values() for r in refs))]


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
        self._frames: dict[tuple, tuple[str, str, str, str | None, int, _Source]] = {}  # 帧键 → (摘要, 引用, 消息类型, 合约或事件, 发出时刻, 该键的全部内容)
        self._disputes: dict[tuple, _Dispute] = {}
        self._sources: dict[tuple, dict[object, _Source]] = {}  # (环境, 合约) → 帧键，或目录页的更新时刻（无从得知为 0）→ 所称。只供 history
        self._facts: list[Fact] = []
        self._sightings, self._closes, self._owners, self._told = Sightings(), Claims(), Claims(), {}  # _owners：所属的（系列, 事件）。_told：(环境, 合约) → 已记下的（归属, 收盘）
        self._touched: set[str] = set()  # 当前记录说到的合约
        kept = [r for r in records if r["kind"] in ("rest_page", "contract_terms", "ws_frame") or r.get("event") in RECEIPTS]
        for r in kept:
            _instant(r["received_at_ns"], "received_at_ns")
        for rec in sorted(kept, key=lambda r: (r["received_at_ns"], r["ingest_seq"], r["raw_ref"])):
            try:
                self._apply(rec)
            except (PageError, _Unreadable) as e:
                self.rejected.append({"raw_ref": rec["raw_ref"], "reason": str(e)})
            self._tell(rec)
        self._table = FactTable(self._facts)
        self._sightings.close()

    # ---- 查询 ----

    def contract_as_of(self, environment: str, ticker: str, decision_time_ns: int, *, max_age_ns: int | None, min_tier: str = "V2") -> Answer:
        """龄期从最后一次看到该市场起算。规则模板未经批准时原因为 needs_mapping，detail 为其指纹；指纹已批准而条款文件变了时，detail 为 terms: 加新摘要。"""
        a = self._table.as_of((environment, "contract", ticker), decision_time_ns, max_age_ns=max_age_ns, min_tier=min_tier)
        if not a.ok:
            return a
        if a.value.reason:
            return replace(a, value=None, reason=a.value.reason, detail=a.value.detail, related_evidence=a.value.against)
        return replace(a, value=a.value.contract)

    def explore_as_of(self, environment: str, ticker: str, decision_time_ns: int, *, max_age_ns: int | None, min_tier: str = "V2") -> Answer:
        """映射尚为 proposed 的也给出，其余条件与 contract_as_of 相同：登记的键、事件归属、争议照常核对，blocked 与没有登记的不给。"""
        a = self._table.as_of((environment, "contract", ticker), decision_time_ns, max_age_ns=max_age_ns, min_tier=min_tier)
        if not a.ok:
            return a
        seen = a.value.trial or a.value
        if seen.reason:
            return replace(a, value=None, reason=seen.reason, detail=seen.detail, related_evidence=seen.against)
        c = seen.contract
        return replace(a, value=ExploratoryContract(c.definition, c.comparison, c.payout_model, c.rule, c.market_day, "proposed" if a.value.trial else "mapped"))

    def roster_as_of(self, environment: str, series: str, decision_time_ns: int, *, max_listing_age_ns: int | None) -> CatalogRoster:
        """只用当时已收到的现行目录页、帧与事件记录。历史目录只列已结算的市场，不在此列。"""
        t, out, claimed = decision_time_ns, [], set()  # claimed：有市场称属其下的事件，归属相争的各方都算
        listed, whole, tried, failure, blurred = self._sightings.listing(environment, series, t, max_listing_age_ns)
        for ticker, at, ref, doubt in self._sightings.members(environment, series, t):
            if doubt:
                out.append(CatalogMember(ticker, None, None, at, ref, "unsupported", doubt))
                continue
            a = self.contract_as_of(environment, ticker, t, max_age_ns=None)
            (owner, owned_by, sides), (close, said, _) = self._table.as_of((environment, "member", ticker), t, max_age_ns=None).value or ((None, (), ()), (None, (), ()))
            claimed.update(event for _, event in sides)
            reason, detail, related = a.reason, a.detail, a.related_evidence
            if reason is None and owner != (series, a.value.definition.event_ticker):
                reason, detail, related = "conflict", "event_ticker", tuple(dict.fromkeys((a.evidence_id, *owned_by)))
            out.append(CatalogMember(ticker, owner and owner[1], close, at, ref, reason, detail, related, said, owned_by))
        floor, pages, refs, tickers = whole or (None, 0, (), frozenset())
        absent = [m for m in out if whole and m.first_seen_ns < listed.age_from_ns and m.ticker not in tickers and not self._sightings.over(environment, m.ticker, t)]
        missing = tuple(m.ticker for m in absent if m.close_time_ns is not None and m.close_time_ns >= t)
        unresolved = tuple(m.ticker for m in absent if m.close_time_ns is None)
        reason, detail = listed.reason, ("listing_incomplete" if tried else "never_listed") if listed.reason == "not_yet_available" else None
        if reason is None and absent and (missing or unresolved):
            reason, detail = "conflict", "missing_known_markets" if missing else "unresolved_known_markets"
        elif reason is None and blurred:
            reason, detail = "unsupported", "unreadable_nested_markets"
        gaps, gapped = self._sightings.gaps(environment, series, t)
        if reason is None and gapped:
            reason, detail = "unsupported", "discovery_gap_open"
        return CatalogRoster(environment, series, t, tuple(out), tuple(e for e in self._sightings.events(environment, series, t) if e.event_ticker not in claimed), reason is None, reason, detail, listed.age_from_ns, floor, pages, missing, unresolved, failure, refs, gaps)

    def history(self, environment: str, ticker: str) -> tuple[RuleChange, ...]:
        """逐字段的时间线：由现行目录页与帧的全部证据按来源时刻重建，包括迟到而未用于当前定义的。含事后信息，不得用于决策。"""
        claims = tuple(c for at, source in self._sources.get((environment, ticker), {}).items() for c in source.claims(at != 0))
        return tuple(change for name in FIELDS for change in _timeline(name, claims))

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
        elif rec["kind"] != "rest_page":
            self._sightings.event_record(rec)
        elif m := SERIES_PAGE.fullmatch(rec["path"]):
            self._series_page(rec, m[1])
        elif rec["path"] == "/events":
            self._belong(rec, _loads(rec["raw"]).get("events"))
        elif rec["path"] in ("/markets", "/historical/markets"):
            asked, live = rec["params"].get("series_ticker"), rec["path"] == "/markets"
            try:
                rows, body = market_rows(rec["raw"])
            except PageError:
                if live:
                    self._sightings.unreadable(rec)
                raise
            if live:
                self._sightings.page(rec, rows, body.get("cursor"))
            for row in rows:
                # 归属以行内事件代码为准，不靠请求补齐。证明不了归属的行不用，也不算看到市场
                event = row.get("event_ticker")
                if not isinstance(event, str) or not event:
                    if live and asked:
                        self._sightings.market(rec, asked, row["ticker"])
                    self._page_row(rec, row, str(asked or ""))  # 缺必需字段：停用该市场，不会产生定义
                elif not (series := event.partition("-")[0]) or asked and series != asked:
                    self.rejected.append({"raw_ref": rec["raw_ref"], "ticker": row["ticker"], "reason": (doubt := "series_mismatch" if series else "series_unproven")})
                    if live and asked:
                        self._sightings.market(rec, asked, row["ticker"], doubt)
                else:
                    if live:
                        self._sightings.market(rec, series, row["ticker"])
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
            self._salvage(rec, rows)
            raise _Unreadable("unreadable_events")
        changed = set()
        for row in rows:
            self._sightings.event(rec, row["series_ticker"], row["event_ticker"])
            self._nested(rec, row)
            said = self._belongs.setdefault((rec["environment"], row["event_ticker"]), {}).setdefault(row["series_ticker"], {})
            if frame not in said:
                if not said or frame is None:
                    changed.add(row["event_ticker"])
                said[frame] = rec["raw_ref"]
        if changed:
            self._refresh(rec, lambda row, s: row.get("event_ticker") in changed)

    def _salvage(self, rec: dict, rows) -> None:
        """整页不能证明归属，但其中可辨认的事件与市场仍是成员线索；辨认不出的记在它所称或所查的系列下。"""
        if rec["kind"] != "rest_page" or not isinstance(rows, list):
            return
        for row in rows:
            event, series = (row.get(k) if isinstance(row, dict) else None for k in ("event_ticker", "series_ticker"))
            series = series if isinstance(series, str) and series else rec["params"].get("series_ticker")
            if not isinstance(series, str) or not series:
                continue
            if isinstance(event, str) and event and row.get("series_ticker") == series:
                self._sightings.event(rec, series, event)
                self._nested(rec, row)
            else:
                self._sightings.blurred(rec, series)

    def _nested(self, rec: dict, event: dict) -> None:
        """事件内嵌的市场只作为成员线索，不产生定义，也不证明目录走完。逐项取用，读不出的一项不连累其余。"""
        rows, name = event.get("markets"), event["event_ticker"]
        if rows is None and (rec["kind"] != "rest_page" or str(rec["params"].get("with_nested_markets")).lower() != "true"):
            return  # 没有要求内嵌；要求了却不给，不能当作没有市场
        if not isinstance(rows, list):
            return self._sightings.blurred(rec, event["series_ticker"])
        for row in rows:
            ticker = row.get("ticker") if isinstance(row, dict) else None
            if not isinstance(ticker, str) or not ticker:
                self._sightings.blurred(rec, event["series_ticker"])
                continue
            doubt = None if row.get("event_ticker") in (None, name) else "event_mismatch"
            self._sightings.market(rec, event["series_ticker"], ticker, doubt)
            if doubt is None:
                self._claim(rec, ticker, _updated(row)[1], row, event["series_ticker"], name)

    def _claim(self, rec: dict, ticker: str, span: tuple[int, int] | None, row: dict, series: str, event) -> None:
        self._closes.say(rec, ticker, span, _value("close_time", row.get("close_time"))[0])
        if isinstance(event, str) and event:
            self._owners.say(rec, ticker, span, (series, event))
        self._touched.add(ticker)

    def _tell(self, rec: dict) -> None:
        """一条记录处理完后，记下其中各市场当时所知的归属与收盘时刻，不论合约是否可用。同一条记录只记一次，否则分不清先后。"""
        env = rec["environment"]
        for ticker in sorted(self._touched):
            said = self._owners.now(env, ticker), self._closes.now(env, ticker)
            if self._told.get((env, ticker)) == said:
                continue
            self._told[env, ticker] = said
            self._facts.append(Fact((env, "member", ticker), _order(rec), said, rec["raw_ref"], rec["received_at_ns"], "V1", rec["received_at_ns"]))
        self._touched.clear()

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
        updated, span = _updated(row)
        self._claim(rec, ticker, span, row, series, row.get("event_ticker"))
        m = self._markets.get((env, ticker))
        page = (rec["raw_ref"], source_definition({k: v for k, v in row.items() if k != "_series"}))
        source = self._sources.setdefault((env, ticker), {}).setdefault(updated, _Source())
        source.add(page[1], _Claim(span, {k: row.get(k) for k in FIELDS}, now, rec["raw_ref"]))
        if m and updated < m.updated_ns:
            self.rejected.append({"raw_ref": rec["raw_ref"], "ticker": ticker, "reason": "superseded"})
            return
        if m and updated == m.updated_ns and page[1] != m.page[1]:
            # 同一更新时刻内容不同，无从判断哪份在后
            self._closes.void(rec, ticker, source.sides())
            self._dispute(rec, env, ticker, "market_page", m.page[0], updated)
            return
        patches = [p for p in m.patches if p[0] > updated] if m else []
        self._markets[env, ticker] = m = _Market(row, updated, now, patches, page)
        if (d := self._disputes.get((env, ticker))) and updated > d.until_ns:
            del self._disputes[env, ticker]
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
        sid, seq = frame_key(msg)
        env, key = rec["environment"], (rec["environment"], rec["connection_instance_id"], sid, seq)
        sent = msg.get("sending_ts_ms")
        span = (sent * 10**6, (sent + 1) * 10**6) if type(sent) is int else None
        sent = span[0] if span else rec["received_at_ns"]
        patch = _patch(body) if kind == "market_lifecycle_v2" and name else None
        if kind == "market_lifecycle_v2" and name:
            self._sightings.market(rec, name.partition("-")[0], name)  # 帧不给出系列，按代码前缀归入
        if sid is None:  # 没有合格的帧键就查不出矛盾，不能作证。所称的变更不采用，但合约可能确实变了，停到更晚的目录页为止
            if patch is not None:
                if "close_time" in patch:
                    self._closes.void(rec, name, [(span, rec["raw_ref"])])
                    self._touched.add(name)
                self._distrust(rec, env, name, rec["raw_ref"], sent)
            raise _Unreadable("unsequenced_frame")
        claim = _Claim(span, patch or {}, rec["received_at_ns"], rec["raw_ref"])
        if first := self._frames.get(key):
            sha, first_ref, first_kind, first_name, first_sent, source = first
            source.add(rec["raw_sha256"], claim)
            if sha != rec["raw_sha256"]:
                self._sightings.voided(rec, key)
                for k, n in sorted({(first_kind, first_name), (kind, name)} - {(first_kind, None), (kind, None)}):
                    if k == "event_lifecycle":
                        self._forge(rec, key, n, first_ref)
                    else:
                        self._sources.setdefault((env, n), {})[key] = source
                        self._closes.void(rec, n, source.sides())
                        self._touched.add(n)
                        self._distrust(rec, env, n, first_ref, max(sent, first_sent))
            return
        self._frames[key] = (rec["raw_sha256"], rec["raw_ref"], kind, name, sent, source := _Source())
        source.add(rec["raw_sha256"], claim)
        if name is None:
            raise _Unreadable("unreadable_frame")
        if kind == "event_lifecycle":
            return self._belong(rec, [body], key)
        if body.get("event_type") in ("determined", "settled"):
            self._sightings.ended(rec, name, key)
        m = self._markets.get((env, name))
        if patch is not None:
            self._sources.setdefault((env, name), {})[key] = source
            if "close_time" in patch:
                self._closes.say(rec, name, span, _value("close_time", patch["close_time"])[0])
                self._touched.add(name)
        if patch is not None and m is None:
            self.rejected.append({"raw_ref": rec["raw_ref"], "reason": "no_definition_yet"})
        if patch is not None and m is not None and sent > m.updated_ns:  # 迟到的旧帧不能覆盖更新的目录页
            m.patches.append((sent, patch))
            m.seen_ns = rec["received_at_ns"]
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

    def _emit(self, rec: dict, env: str, ticker: str, m: _Market) -> None:
        now, d = rec["received_at_ns"], self._disputes.get((env, ticker))
        row = m.current
        if d:
            self._facts.append(Fact((env, "contract", ticker), _order(rec), d.seen, d.evidence_id, now, "V1", m.seen_ns))
            return
        seen, definition = self._judge(env, row, now)
        if definition:
            self._observe(rec, definition, "V1")
        self._facts.append(Fact((env, "contract", ticker), _order(rec), seen, rec["raw_ref"], now, "V1", m.seen_ns))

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
        if mapped:
            return self._owned(env, a, t, d), d
        trial = None
        if a is not None and a.status == "proposed":
            try:
                _agree(a, t)
                trial = self._owned(env, a, t, d)
            except ValueError as e:
                trial = _Seen(None, "unsupported", str(e))
        return _Seen(None, "needs_mapping", f"terms:{terms}" if (env, d.series_ticker, t.fingerprint) in self._reviewed else t.fingerprint, trial=trial), d

    def _owned(self, env: str, a: Approval, t: Template, d: ContractDefinition) -> _Seen:
        """映射可用之后，还须有独立记录证明事件所属的系列。"""
        said = self._belongs.get((env, d.event_ticker), {})
        if others := [next(iter(sources.values())) for name, sources in said.items() if name != d.series_ticker]:
            return _Seen(None, "conflict", "event_series", tuple(others))
        if (forged := self._forged.get((env, d.event_ticker))) and None not in said.get(d.series_ticker, ()):
            return _Seen(None, "conflict", "event_series", (forged,))
        if not said:
            return _Seen(None, "not_yet_available", "event_series")
        return _Seen(Contract(d, t.comparison, t.payout_model, a.rule, t.market_day))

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


def _updated(row: dict) -> tuple[int, tuple[int, int] | None]:
    """一页所写的更新时刻及其精度范围。读不出时为 0 与空：不能证明这一页晚于某帧，帧的内容继续保留。"""
    try:
        at = utc_ns(row["updated_time"])
    except (KeyError, TypeError, ValueError):
        return 0, None
    return at, (at, at + _precision(row["updated_time"])) if at else None


def _precision(text: str) -> int:
    """时间原文的精度，纳秒。text 已能解析。"""
    m = re.search(r"\.(\d+)", text)
    return 10 ** (9 - len(m[1])) if m else 10**9


def _timeline(name: str, claims: tuple[_Claim, ...]) -> list[RuleChange]:
    """先把时刻范围相交的证据并成一组：组内取值不一则先后不可证，记为争议。再把相邻同值的组并成一段。"""
    said = sorted(((c, _value(name, c.fields[name]) if c.fields is not None else (None, "conflict")) for c in claims if c.fields is None or name in c.fields),
                  key=lambda x: (x[0].span or (0, 0), x[0].known_at_ns, x[0].evidence_id))  # fmt: skip
    groups: list[list] = []  # [范围终点, 最晚起点, 取值, 首个证据, 全部证据]
    for c, value in said:
        if c.span is None:
            continue
        if groups and c.span[0] < groups[-1][0]:
            g = groups[-1]
            g[4] += [*c.others, c.evidence_id]
            g[:3] = max(g[0], c.span[1]), c.span[0], value if _same(value, g[2]) else (None, "conflict")
        else:
            groups.append([c.span[1], c.span[0], value, c, [*c.others, c.evidence_id]])
    out, last, label = [], None, f"{name}_ns" if name in TIMES else name  # 与 ContractDefinition 同名
    undated = [(c, v) for c, v in said if c.span is None]
    if odd := [c for c, v in undated if v[1] == "conflict" or not all(_same(v, g[2]) for g in groups) or not groups]:
        out.append(RuleChange(label, None, "undated", None, None, None, odd[0].known_at_ns, odd[0].evidence_id, _others(odd[0], [r for c in odd for r in (*c.others, c.evidence_id)])))
    for g in groups:
        (value, reason), first = g[2], g[3]
        if last is None or not _same(g[2], last[2]):
            after = last[1] if last and last[2][1] != "conflict" else None
            placed = reason != "conflict"
            out.append(RuleChange(label, value, reason, after, first.span[0] if placed else None, first.span[1] - first.span[0] if placed else None, first.known_at_ns, first.evidence_id, () if placed else _others(first, g[4])))
        elif reason == "conflict":
            out[-1] = replace(out[-1], related_evidence=tuple(r for r in dict.fromkeys((*out[-1].related_evidence, *g[4])) if r != out[-1].evidence_id))
        last = g
    return out


def _others(first: _Claim, refs: list[str]) -> tuple[str, ...]:
    return tuple(r for r in dict.fromkeys(refs) if r != first.evidence_id)


def _same(a: tuple, b: tuple) -> bool:
    """1 与 True 在 Python 中相等，字段类型不同则不算同一取值。"""
    return a == b and type(a[0]) is type(b[0])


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


def _need(ok):
    """必需字段：缺失、为 null 或不合规都读不出。"""

    def read(raw):
        if not ok(raw):
            raise DefinitionInvalid("取值不合规")
        return raw

    return read


def _may_omit(read):
    """官方接口把空值省去不写（x-omitempty）的字段：缺失与 null 都是合法空值。"""
    return lambda raw: None if raw is None else read(raw)


def _optional_text(raw) -> str | None:
    return _need(lambda v: type(v) is str)(raw) or None


_COUNT = _need(lambda v: type(v) is int and v >= 0)
# 列入时间线的来源字段 → 读法。写法不同而含义相同的得到同一个值；不合规的报错，由调用方记为 unsupported
FIELDS = {
    **dict.fromkeys(TIMES, utc_ns),
    "price_ranges": _grid,
    "can_close_early": _need(lambda v: type(v) is bool),
    "strike_type": _may_omit(lambda v: _need(lambda x: x is None or x in STRIKES)(_optional_text(v))),
    "floor_strike": plain,
    "cap_strike": plain,
    "event_ticker": _need(lambda v: type(v) is str and v != ""),
    "market_type": _need(lambda v: type(v) is str and v in ("binary", "scalar")),
    "exchange_index": _COUNT,
    "settlement_timer_seconds": _COUNT,
    "rules_primary": _need(lambda v: type(v) is str and v != ""),
    "rules_secondary": _need(lambda v: type(v) is str),
    "early_close_condition": _may_omit(_optional_text),
}


def _value(name: str, raw) -> tuple[object, str | None]:
    """（规范化的值, 原因）。读不出的不沿用旧值，也不冒充空值。"""
    try:
        return FIELDS[name](raw), None
    except (DefinitionInvalid, TypeError, ValueError):
        return None, "unsupported"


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
