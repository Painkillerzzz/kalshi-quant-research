"""结算标签表：结果、支付、最终值与结算时刻，各自从收到时起可知。

只供记账、训练与评估使用，不经 as_of，不得进入策略特征。更正与撤回另立修订，不改写此前所知。
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation

from kqr.catalog.markets import PageError, market_rows
from kqr.catalog.rules import DefinitionInvalid, plain, settles_yes
from kqr.core.canonical import fixed, loads, utc_ns
from kqr.core.visibility import _instant
from kqr.standard.relay import frame_key

NS = 10**9
TIMES = ("determined_at_ns", "settled_at_ns")
FILLED = ("event_ticker", "final_value", *TIMES)
VALUE = re.compile(r"[01](?:\.[0-9]{1,6})?")


@dataclass(frozen=True)
class Settlement:
    """某一刻所知的结算。reason 不为空即不可用：withdrawn 结果被撤回，conflict 帧自相矛盾，invalid 内容无法辨认。"""

    environment: str
    ticker: str
    event_ticker: str | None  # 只有目录页给出
    revision: int  # 任一项被改变时加一；仅补全缺项或补足精度时不变
    result: str | None  # yes、no、scalar
    yes_value_e4: int | None  # YES 每张所得，万分之一美元
    final_value: str | None  # 来源原文，尚未公布时为空
    determined_at_ns: int | None
    settled_at_ns: int | None  # 市场结算时刻，不能证明某个账户已到账
    evidence_id: str
    available_at_ns: int | None
    tier: str
    reason: str | None = None
    settled_at_coarse: bool = False  # settled_at_ns 只到秒，出自结算帧；目录页给的恰为整秒也算精确。determined_at_ns 只出自帧，一律只到秒


@dataclass(frozen=True)
class Dispute:
    """来源自相矛盾，双方都不能作为结果的证据。"""

    evidence_ids: tuple[str, ...]  # 各方的证据，按收到先后
    received_at_ns: tuple[int, ...]  # 与上一项逐个对应，各份证据收到的时刻
    available_at_ns: int  # 首次看到矛盾的时刻，其后再来的证据不改变它


@dataclass(frozen=True)
class Refusal:
    """来源已公布结果，但不能采用：内容认不出，支付存不下而不肯舍入，或与别的说法分不清先后（conflict）。

    首次与当前边界分开记：边界是其中最晚的一份，只有可证明比 bound_ns 更晚的内容才能解除。
    """

    reason: str
    evidence_id: str  # 首次使结果不可用的那一份，与 available_at_ns 对应，其后不变
    available_at_ns: int
    bound_ns: int  # 当前边界的来源时刻；来源没写的，以收到时刻为界
    bound_reason: str
    bound_evidence_id: str
    bound_received_at_ns: int
    against: tuple[tuple[str, int], ...] = ()  # 与某一份不可用的结果出自同一来源时刻的其他说法：（证据, 收到时刻）

    @property
    def sides(self) -> tuple[tuple[str, int], ...]:
        """首次、边界与各份对方证据，连同收到时刻，按先后列出，不重复。"""
        found = dict(self.against) | {self.evidence_id: self.available_at_ns, self.bound_evidence_id: self.bound_received_at_ns}
        return tuple(sorted(found.items(), key=lambda x: (x[1], x[0])))


class _Bad(ValueError):
    pass


@dataclass(frozen=True)
class _Source:
    """一项内容出自何时。timed 为假时，said 只是收到时刻，不能与别处比先后。"""

    said: int
    timed: bool = True
    places: tuple[tuple[tuple, int], ...] = ()  # 各条订阅中说过它的最大序号
    repeat: bool = False  # 同一发出时刻的同一内容已听过

    def against(self, old: "_Source") -> int:
        """1 较新，-1 较旧，0 分不清。"""
        if self.timed and old.timed and self.said != old.said:
            return 1 if self.said > old.said else -1
        theirs = dict(old.places)
        return next((1 if seq > theirs[place] else -1 for place, seq in self.places if place in theirs and seq != theirs[place]), 0)

    def merged(self, old: "_Source | None") -> "_Source":
        """两处说了同样的内容。"""
        if old is None or self.timed and old.timed and self.said > old.said:
            return self
        if self.timed and old.timed and self.said < old.said:
            return old
        places = dict(old.places)
        for place, seq in self.places:
            places[place] = max(seq, places.get(place, seq))
        return replace(max(self, old, key=lambda s: s.said), places=tuple(places.items()))


class SettlementTable:
    """records 顺序不限。audit 含事后信息，只供审计。"""

    def __init__(self, records: Iterable[dict]):
        self._known: dict[tuple, list[Settlement]] = {}
        self._backfilled: dict[tuple, list[Settlement]] = {}
        self._said: dict[tuple, _Source] = {}  # 当前结果的来源，更早的内容不能推翻它
        self._denied: dict[tuple, int] = {}  # 不迟于此刻的内容已被否定：之后有过撤回、更正、矛盾，或目录页显示尚无结果
        self._filled: dict[tuple, dict[str, tuple[_Source, bool]]] = {}  # 各补充字段的（来源, 是否精确）。帧的时刻只到秒，不精确
        self._since: dict[tuple, _Source] = {}  # 当前结果若由更正或恢复而来，其来源；不能证明更晚的结算帧说的是旧结果
        self._frames: dict[tuple, tuple[str | None, int, set[str], tuple[str, int], bool]] = {}  # 帧键 → (合约, 发出时刻, 见过的摘要, (证据, 收到时刻), 是否说到结算)。事件帧没有合约
        self._heard: dict[tuple, set[tuple]] = {}  # 各合约已处理过的（发出时刻, 内容）
        self._disputes: dict[tuple, int] = {}  # 来源自相矛盾的合约 → 双方来源时刻的较晚者。只有更晚的目录页能解除
        self._contested: dict[tuple, list[tuple[int, Dispute | None]]] = {}  # 涉及结算的矛盾，按（得知时刻, 内容）记录，空为已解除
        self._refused: dict[tuple, list[tuple[int, Refusal | None]]] = {}  # 收到的不可用结果，按（得知时刻, 内容）记录，空为已解除
        self._moment: dict[tuple, tuple[int, dict]] = {}  # 各合约最晚的来源时刻，及其中各种说法的（证据, 收到时刻）
        self._paged: dict[tuple, int] = {}  # 目录页的最晚更新时刻
        self._audit: list[dict] = []
        kept = [r for r in records if r["kind"] == "ws_frame" or (r["kind"] == "rest_page" and r["path"] in ("/markets", "/historical/markets"))]
        for r in kept:
            _instant(r["received_at_ns"], "received_at_ns")
        for r in sorted(kept, key=lambda r: (r["received_at_ns"], r["ingest_seq"], r["raw_ref"])):
            self._frame(r) if r["kind"] == "ws_frame" else self._page(r)

    @property
    def audit(self) -> tuple[dict, ...]:
        return tuple(self._audit)

    def known_at(self, environment: str, ticker: str, time_ns: int) -> Settlement | None:
        """到该时刻为止收到的最后一条。reason 不为空时不得当作结果使用。"""
        _instant(time_ns, "time_ns")
        return next((s for s in reversed(self.history(environment, ticker)) if s.available_at_ns <= time_ns), None)

    def disputed_at(self, environment: str, ticker: str, time_ns: int) -> Dispute | None:
        """到该时刻为止尚未解除、涉及结算的矛盾。known_at 在矛盾之前没有结果时仍为空，单凭它分不清未公布与不可信。"""
        _instant(time_ns, "time_ns")
        return next((d for at, d in reversed(self._contested.get((environment, ticker), ())) if at <= time_ns), None)

    def refused_at(self, environment: str, ticker: str, time_ns: int) -> Refusal | None:
        """到该时刻为止，已公布而不可用、也没有更新说法的结果。从未有过可用结果时 known_at 为空，单凭它分不清尚未公布与不可用。只有来源时刻可证明更晚的结果或空白页才能解除。"""
        _instant(time_ns, "time_ns")
        return next((r for at, r in reversed(self._refused.get((environment, ticker), ())) if at <= time_ns), None)

    def moments(self, environment: str, ticker: str) -> tuple[int, ...]:
        """三种查询的答案可能改变的全部时刻，由早到晚。"""
        key = environment, ticker
        times = {s.available_at_ns for s in self.history(*key)} | {at for log in (self._contested, self._refused) for at, _ in log.get(key, ())}
        return tuple(sorted(times))

    def history(self, environment: str, ticker: str) -> tuple[Settlement, ...]:
        return tuple(self._known.get((environment, ticker), ()))

    def unproven(self, environment: str, ticker: str) -> tuple[Settlement, ...]:
        """历史接口回补，没有当时可知的证据，仅供探索。"""
        return tuple(self._backfilled.get((environment, ticker), ()))

    def _note(self, rec: dict, ticker: str | None, reason: str) -> None:
        self._audit.append({"environment": rec["environment"], "ticker": ticker, "reason": reason, "evidence_ref": rec["raw_ref"]})

    # ---- 目录页 ----

    def _page(self, rec: dict) -> None:
        try:
            rows, _ = market_rows(rec["raw"])
        except PageError as e:
            return self._note(rec, None, str(e))
        for row in rows:
            key, updated = (rec["environment"], row["ticker"]), _time(row.get("updated_time"))
            said = updated or 0
            source = _Source(rec["received_at_ns"] if updated is None else updated, updated is not None)
            live = rec["path"] == "/markets"
            if live:
                self._paged[key] = max(self._paged.get(key, 0), said)
                if key in self._disputes and (updated is None or said <= self._boundary(key)):
                    if row.get("result") not in (None, ""):
                        self._contest(key, source, rec, row["result"], row.get("settlement_value_dollars"))
                    elif updated is not None:
                        self._hear(key, source, None, rec)
                    continue
                if self._disputes.pop(key, None) is not None and key in self._contested:
                    self._contested[key].append((rec["received_at_ns"], None))
            try:
                new = _from_page(rec, row, live)
            except _Bad as e:
                self._note(rec, row["ticker"], str(e))
                if live:
                    self._refuse(key, source, rec, str(e), _stated(row.get("result"), row.get("settlement_value_dollars")))
                continue
            if new is None:
                if live:
                    self._blank(key, source, rec)
            elif live:
                self._offer(key, source, rec, new, exact=True)
            elif not any(replace(new, evidence_id=s.evidence_id) == s for s in self._backfilled.get(key, ())):
                self._backfilled.setdefault(key, []).append(new)
            if new is not None and (why := _disagrees(row, new)):
                self._note(rec, row["ticker"], why)

    # ---- 生命周期帧 ----

    def _frame(self, rec: dict) -> None:
        try:
            msg = loads(rec["raw"])
        except ValueError:
            return  # 无法辨认的帧由质量报告统计
        kind, body = (msg.get("type"), msg.get("msg")) if isinstance(msg, dict) else (None, None)
        if kind not in ("market_lifecycle_v2", "event_lifecycle") or not isinstance(body, dict):
            return
        # 事件帧与市场帧同在一个频道，共用帧键。它不给出结果，但能与结果帧撞号，因此也要登记
        ticker = body.get("market_ticker") if kind == "market_lifecycle_v2" else None
        sid, seq = frame_key(msg)
        if ticker is None and sid is None or not isinstance(ticker, str | None):
            return
        if sid is None:
            return self._note(rec, ticker, "unsequenced_frame")  # 没有合格的帧键就查不出矛盾，不能作证
        env, now = rec["environment"], rec["received_at_ns"]
        sent = msg.get("sending_ts_ms")
        said = sent * 10**6 if type(sent) is int else now
        frame = (env, rec["connection_instance_id"], sid, seq)
        settles = ticker is not None and body.get("event_type") in ("determined", "settled")
        first, first_said, shas, first_side, first_settles = self._frames.setdefault(frame, (ticker, said, set(), (rec["raw_ref"], now), settles))
        if (sha := rec["raw_sha256"]) in shas:
            return self._note(rec, ticker, "redelivered_frame") if ticker else None  # 同一帧只算一次
        shas.add(sha)
        if len(shas) > 1:
            self._note(rec, ticker or first, "conflicting_frame")
            for name in {first, ticker} - {None}:
                self._dispute((env, name), max(said, first_said), (first_side, (rec["raw_ref"], now)), now, settles or first_settles)
            return
        if ticker is None:
            return
        key = (env, ticker)
        source = _Source(said, type(sent) is int, ((frame[:3], seq),))
        if key in self._disputes:  # 帧不能解除矛盾，但它说的结果仍推迟解除所需的时刻
            if body.get("event_type") == "determined":
                self._contest(key, source, rec, body.get("result"), body.get("settlement_value"))
            return
        last = self._last(key)
        content, heard = (said, repr(sorted(body.items()))), self._heard.setdefault(key, set())
        source = replace(source, repeat=source.timed and content in heard)
        if body.get("event_type") == "determined":
            heard.add(content)
            try:
                result, value = _result(body.get("result"), body.get("settlement_value"))
            except _Bad as e:
                self._note(rec, ticker, str(e))
                return self._refuse(key, source, rec, str(e), _stated(body.get("result"), body.get("settlement_value")))
            self._offer(key, source, rec, Settlement(env, ticker, None, 0, result, value, None, _seconds(body.get("determination_ts")), None, rec["raw_ref"], now, "V1"))
        elif body.get("event_type") == "settled":
            if last is None or last.reason:
                return self._note(rec, ticker, "no_result_yet")
            heard.add(content)
            self._accept(key, replace(last, determined_at_ns=None, final_value=None, settled_at_ns=_seconds(body.get("settled_ts")), evidence_id=rec["raw_ref"], available_at_ns=now), source, restates=False)

    # ---- 归并 ----

    def _last(self, key: tuple) -> Settlement | None:
        return self._known[key][-1] if key in self._known else None

    def _offer(self, key: tuple, source: _Source, rec: dict, new: Settlement, *, exact: bool = False) -> None:
        """一份可读的结果。没有可用结果，而它既不能证明更晚、也不能证明更早时，同样算已公布而不可用。"""
        denied, stated = self._denied.get(key, 0), (new.result, new.yes_value_e4)
        self._hear(key, source, stated, rec)
        self._accept(key, new, source, exact=exact)
        if not self._usable(key) and key not in self._disputes and (not source.timed or source.said == denied):
            self._refuse(key, source, rec, "conflict", stated)

    def _contest(self, key: tuple, source: _Source, rec: dict, result, value) -> None:
        """矛盾尚未解除时又来一份结果，读得出与否都不采用。"""
        try:
            why, stated = "conflict", _result(result, value)
        except _Bad as e:
            why, stated = str(e), _stated(result, value)
            self._note(rec, key[1], why)
        self._refuse(key, source, rec, why, stated)

    def _boundary(self, key: tuple) -> int:
        """目录页须晚于此刻才能解除矛盾。"""
        log = self._refused.get(key)
        return max(self._disputes[key], log[-1][1].bound_ns if log and log[-1][1] else 0)

    def _refuse(self, key: tuple, source: _Source, rec: dict, why: str, stated) -> None:
        """一份不能采用的结果。可证明早于当前结果或已知边界的不算；来源没写时刻的，只知道它不晚于收到时刻。"""
        ref, now, said = rec["raw_ref"], rec["received_at_ns"], source.said
        if self._older(key, source) or said < self._denied.get(key, 0):
            return
        self._hear(key, source, stated, rec)
        log = self._refused.setdefault(key, [])
        before = log[-1][1] if log else None
        others = [x for x in self._moment[key][1].values() if x[0] != ref] if source.timed else []
        if before is None:
            log.append((now, Refusal(why, ref, now, said, why, ref, now, tuple(others))))
        elif said > before.bound_ns:
            log.append((now, replace(before, bound_ns=said, bound_reason=why, bound_evidence_id=ref, bound_received_at_ns=now, against=tuple(dict.fromkeys((*before.against, *others))))))
        self._stop(key, "invalid", said, ref, now)

    def _blank(self, key: tuple, source: _Source, rec: dict) -> None:
        """现行目录页显示尚无结果。没写时刻的空白页可能生成在结果之前，它不是另一种结果，因此既不解除什么，也不撤回已知结果。"""
        if not source.timed:
            if not self._usable(key):
                self._denied.setdefault(key, 0)
            return
        self._hear(key, source, None, rec)
        if self._older(key, source):
            return
        log = self._refused.get(key)
        if log and log[-1][1] and source.said > log[-1][1].bound_ns:
            self._allow(key, rec["received_at_ns"])
        self._stop(key, "withdrawn", source.said, rec["raw_ref"], rec["received_at_ns"])

    def _usable(self, key: tuple) -> bool:
        return (last := self._last(key)) is not None and not last.reason

    def _older(self, key: tuple, source: _Source) -> bool:
        """可证明早于最近一次采用的结果。它若已停用，停用它的内容只会更晚。分不清的不算。"""
        return key in self._said and source.against(self._said[key]) < 0

    def _hear(self, key: tuple, source: _Source, stated, rec: dict) -> None:
        """记下最晚来源时刻的各种说法。与不可用的结果同刻而内容不同的，列为它的对方证据。"""
        said, (latest, heard) = source.said, self._moment.setdefault(key, (-1, {}))
        if not source.timed or said < latest or said == latest and stated in heard:
            return
        if said > latest:
            heard = {}
            self._moment[key] = said, heard
        heard[stated] = mine = rec["raw_ref"], rec["received_at_ns"]
        log = self._refused.get(key)
        if log and (now := log[-1][1]) and said == now.bound_ns:
            log.append((mine[1], replace(now, against=(*now.against, mine))))

    def _allow(self, key: tuple, now: int) -> None:
        if (log := self._refused.get(key)) and log[-1][1]:
            log.append((now, None))

    def _accept(self, key: tuple, new: Settlement, source: _Source, *, exact: bool = False, restates: bool = True) -> None:
        """restates 为假时，new 只带来补充字段，其结果抄自现有内容，不能作为结果的新证据。"""
        old, said = self._last(key), source.said
        if said <= self._denied.get(key, 0) and (said or key in self._denied) or not restates and key in self._since and source.against(self._since[key]) <= 0:
            return self._superseded(new)
        fresh = old is None or old.reason is not None  # 之前没有可用的结果
        changed = not fresh and ((old.result, old.yes_value_e4) != (new.result, new.yes_value_e4) or None not in (old.final_value, new.final_value) and old.final_value != new.final_value)
        if changed and (order := source.against(self._said[key])) <= 0:
            return self._superseded(new) if order else self._clash(key, new, source, self._said[key])
        if not source.timed and key in self._denied and not changed and (fresh or source.against(self._said[key]) <= 0):
            return self._superseded(new)  # 有过否定，又没有发出时刻或序号证明自己更晚
        filled = {} if fresh or changed else dict(self._filled[key])
        restart, corrected = changed or fresh and old is not None, False
        for name in FILLED:
            now = getattr(new, name)
            if name not in filled:
                if now is not None:
                    filled[name] = source, exact
                continue
            was, (when, sure) = getattr(old, name), filled[name]
            rough = name in TIMES and now is not None and now // NS == was // NS and exact != sure  # 同一秒内，一方只到秒
            if now is None or rough and sure:
                new = replace(new, **{name: was})
            elif rough:
                filled[name] = source, True
            elif now == was:
                filled[name] = source.merged(when), exact or sure
            elif (order := source.against(when)) <= 0:
                return self._superseded(new) if order else self._clash(key, new, source, when)
            else:
                filled[name], corrected = (source, exact), True
        if restart or corrected:
            self._denied[key] = max(self._denied.get(key, 0), min(self._said[key].said, said - 1))
        if restart:
            self._since[key] = source
        if restates:
            self._said[key] = source if restart else source.merged(self._said.get(key))
        self._filled[key] = filled
        coarse = "settled_at_ns" in filled and not filled["settled_at_ns"][1]
        new = replace(new, revision=0 if old is None else old.revision + (restart or corrected), settled_at_coarse=coarse)
        if old is None or replace(new, evidence_id=old.evidence_id, available_at_ns=old.available_at_ns) != old:
            self._known.setdefault(key, []).append(new)
            self._allow(key, new.available_at_ns)

    def _superseded(self, s: Settlement) -> None:
        self._audit.append({"environment": s.environment, "ticker": s.ticker, "reason": "superseded", "evidence_ref": s.evidence_id})

    def _clash(self, key: tuple, new: Settlement, source: _Source, old: _Source) -> None:
        """两处内容不同又分不清先后。听过的旧内容不算新证据，其余一律停用，等更晚的目录页。"""
        if source.repeat:
            return self._superseded(new)
        self._audit.append({"environment": new.environment, "ticker": new.ticker, "reason": "unordered_contradiction", "evidence_ref": new.evidence_id})
        was = self._last(key)
        self._dispute(key, max(source.said, old.said), ((was.evidence_id, was.available_at_ns), (new.evidence_id, new.available_at_ns)), new.available_at_ns, True)

    def _dispute(self, key: tuple, until: int, sides: tuple[tuple[str, int], ...], now: int, settles: bool) -> None:
        """settles：双方至少有一份说到结算。与结算无关的矛盾，只在推翻了已知结果时才记为涉及结算。"""
        if self._paged.get(key, 0) <= until:
            self._disputes[key] = max(self._disputes.get(key, 0), until)
            if settles or (last := self._last(key)) is not None and not last.reason:
                log = self._contested.setdefault(key, [])
                before = log[-1][1] if log else None
                seen = dict(zip(before.evidence_ids, before.received_at_ns, strict=True)) if before else {}
                for ref, at in sides:
                    seen.setdefault(ref, at)
                log.append((now, Dispute(tuple(seen), tuple(seen.values()), before.available_at_ns if before else now)))
            self._stop(key, "conflict", until, sides[-1][0], now)

    def _stop(self, key: tuple, reason: str, said: int, ref: str, now: int) -> None:
        """已知的结果不再可信，先后由调用方判断。尚无结果时也记下时刻，免得迟到的旧结果被当真。"""
        old = self._last(key)
        self._denied[key] = max(self._denied.get(key, 0), said)
        if old is None or old.reason:
            return
        self._denied[key] = max(self._denied[key], self._said[key].said)
        self._known[key].append(
            Settlement(*key, old.event_ticker, old.revision + 1, None, None, None, None, None, ref, now, "V1", reason))  # fmt: skip


def payout_e6(raw) -> int | None:
    """每份支付的原文，以百万分之一美元计，不舍入。接口的响应是至多六位小数的定点字符串；其他类型、写法或超出 0 至 1 美元的为空。"""
    e6 = fixed(raw, 6) if isinstance(raw, str) and VALUE.fullmatch(raw) else None
    return e6 if e6 is not None and e6 <= 10**6 else None


def _result(result, value) -> tuple[str, int]:
    if result not in ("yes", "no", "scalar") or (e6 := payout_e6(value)) is None:
        raise _Bad("unknown_result_or_value")
    if result != "scalar" and e6 != (10**6 if result == "yes" else 0):
        raise _Bad("result_contradicts_value")
    if e6 % 100:
        raise _Bad("value_finer_than_stored")  # 只会是比例结算。标签存到万分之一美元，存不下的不舍入，不给结果
    return result, e6 // 100


def _stated(result, value) -> str:
    """认不出的内容按原样区分。"""
    return repr((result, value))


def _from_page(rec: dict, row: dict, live: bool) -> Settlement | None:
    if row.get("result") in (None, ""):
        return None
    result, value = _result(row["result"], row.get("settlement_value_dollars"))
    final, paid, event = row.get("expiration_value") or None, row.get("settlement_ts") or None, row.get("event_ticker")
    if not isinstance(event, str) or not event or not (final is None or isinstance(final, str)) or (paid is not None and _time(paid) is None):
        raise _Bad("unreadable_settlement")
    return Settlement(rec["environment"], row["ticker"], event, 0, result, value, final, None, _time(paid), rec["raw_ref"], rec["received_at_ns"] if live else None, "V1" if live else "V3")


def _disagrees(row: dict, s: Settlement) -> str | None:
    """最终值与结果是否相符。以交易所结果为准，这里只作提示。"""
    if s.final_value is None or s.result == "scalar":
        return None
    if not isinstance(row.get("strike_type"), str):
        return "value_not_comparable"
    try:
        yes = settles_yes(row["strike_type"], plain(row.get("floor_strike")), plain(row.get("cap_strike")), Decimal(s.final_value))
    except (InvalidOperation, ValueError, DefinitionInvalid):
        return "value_not_comparable"
    return None if yes == (s.result == "yes") else "value_contradicts_result"


def _time(text) -> int | None:
    try:
        return utc_ns(text) if isinstance(text, str) else None
    except (ValueError, OverflowError):
        return None


def _seconds(value) -> int | None:
    return value * 10**9 if type(value) is int and 0 < value < 2**33 else None
