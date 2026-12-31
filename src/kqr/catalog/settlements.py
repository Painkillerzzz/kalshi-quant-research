"""结算标签表：结果、支付、最终值与到账时刻，各自从收到时起可知。

只供记账、训练与评估使用，不经 as_of，不得进入策略特征。更正与撤回另立修订，不改写此前所知。
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation

from kqr.catalog.markets import PageError, market_rows
from kqr.catalog.rules import DefinitionInvalid, plain, settles_yes
from kqr.core.canonical import loads, utc_ns
from kqr.core.visibility import _instant

VALUE = re.compile(r"[01]\.\d{4}")


@dataclass(frozen=True)
class Settlement:
    """某一刻所知的结算。reason 不为空即不可用：withdrawn 结果被撤回，conflict 帧自相矛盾，invalid 内容无法辨认。"""

    environment: str
    ticker: str
    event_ticker: str | None  # 只有目录页给出
    revision: int  # 结果、支付或最终值被改变时加一；仅补全缺项时不变
    result: str | None  # yes、no、scalar
    yes_value_e4: int | None  # YES 每张所得，万分之一美元
    final_value: str | None  # 来源原文，尚未公布时为空
    determined_at_ns: int | None
    paid_at_ns: int | None
    evidence_id: str
    available_at_ns: int | None
    tier: str
    reason: str | None = None


class _Bad(ValueError):
    pass


class SettlementTable:
    """records 顺序不限。audit 含事后信息，只供审计。"""

    def __init__(self, records: Iterable[dict]):
        self._known: dict[tuple, list[Settlement]] = {}
        self._backfilled: dict[tuple, list[Settlement]] = {}
        self._said: dict[tuple, int] = {}  # 已采纳内容的来源时刻，迟到的旧内容不能推翻它
        self._frames: dict[tuple, tuple[str, str, int]] = {}  # 帧键 → (摘要, 合约, 发出时刻)
        self._disputes: dict[tuple, int] = {}  # 帧自相矛盾的合约 → 双方发出时刻的较晚者。只有更晚的目录页能解除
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
            key, said = (rec["environment"], row["ticker"]), _time(row.get("updated_time")) or 0
            live = rec["path"] == "/markets"
            if live:
                self._paged[key] = max(self._paged.get(key, 0), said)
                if said <= self._disputes.get(key, -1):
                    continue
                self._disputes.pop(key, None)
            try:
                new = _from_page(rec, row, live)
            except _Bad as e:
                self._note(rec, row["ticker"], str(e))
                if live:
                    self._stop(key, rec, "invalid", said)
                continue
            if new is None:
                if live:
                    self._stop(key, rec, "withdrawn", said)
            elif live:
                self._accept(key, new, said)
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
        body = msg.get("msg") if isinstance(msg, dict) and msg.get("type") == "market_lifecycle_v2" else None
        if not isinstance(body, dict) or not isinstance(ticker := body.get("market_ticker"), str):
            return
        env, now = rec["environment"], rec["received_at_ns"]
        sent = msg.get("sending_ts_ms")
        said = sent * 10**6 if type(sent) is int else now
        frame = (env, rec["connection_instance_id"], str(msg.get("sid")), str(msg.get("seq")))
        sha, first, first_said = self._frames.setdefault(frame, (rec["raw_sha256"], ticker, said))
        if sha != rec["raw_sha256"]:
            self._note(rec, ticker, "conflicting_frame")
            until = max(said, first_said)
            for key in {(env, first), (env, ticker)}:
                if self._paged.get(key, 0) <= until:
                    self._disputes[key] = max(self._disputes.get(key, 0), until)
                    self._stop(key, rec, "conflict", until)
            return
        key = (env, ticker)
        if key in self._disputes:
            return
        last = self._last(key)
        if body.get("event_type") == "determined":
            try:
                result, value = _result(body.get("result"), body.get("settlement_value"))
            except _Bad as e:
                self._note(rec, ticker, str(e))
                return self._stop(key, rec, "invalid", said)
            self._accept(key, Settlement(env, ticker, None, 0, result, value, None, _seconds(body.get("determination_ts")), None, rec["raw_ref"], now, "V1"), said)
        elif body.get("event_type") == "settled":
            if last is None or last.reason:
                return self._note(rec, ticker, "no_result_yet")
            self._accept(key, replace(last, determined_at_ns=None, final_value=None, paid_at_ns=_seconds(body.get("settled_ts")), evidence_id=rec["raw_ref"], available_at_ns=now), said)

    # ---- 归并 ----

    def _last(self, key: tuple) -> Settlement | None:
        return self._known[key][-1] if key in self._known else None

    def _accept(self, key: tuple, new: Settlement, said: int) -> None:
        old = self._last(key)
        if old is not None:
            same = not old.reason and (old.result, old.yes_value_e4) == (new.result, new.yes_value_e4) and (None in (old.final_value, new.final_value) or old.final_value == new.final_value)
            if not same and said < self._said[key]:
                return
            if same:
                new = replace(new, **{n: getattr(old, n) for n in ("event_ticker", "final_value", "determined_at_ns", "paid_at_ns") if getattr(new, n) is None})
            new = replace(new, revision=old.revision + (not same))
            if replace(new, evidence_id=old.evidence_id, available_at_ns=old.available_at_ns) == old:
                self._said[key] = max(self._said[key], said)
                return
        self._said[key] = max(self._said.get(key, 0), said)
        self._known.setdefault(key, []).append(new)

    def _stop(self, key: tuple, rec: dict, reason: str, said: int) -> None:
        """已知的结果不再可信。从未有过结果的无须记录。"""
        old = self._last(key)
        if old is None or old.reason or (reason != "conflict" and said < self._said[key]):
            return
        self._said[key] = max(self._said[key], said)
        self._known[key].append(
            Settlement(*key, old.event_ticker, old.revision + 1, None, None, None, None, None, rec["raw_ref"], rec["received_at_ns"], "V1", reason))  # fmt: skip


def _result(result, value) -> tuple[str, int]:
    if result not in ("yes", "no", "scalar") or not isinstance(value, str) or not VALUE.fullmatch(value) or (e4 := int(value.replace(".", ""))) > 10_000:
        raise _Bad("unknown_result_or_value")
    if result != "scalar" and e4 != (10_000 if result == "yes" else 0):
        raise _Bad("result_contradicts_value")
    return result, e4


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
    try:
        yes = settles_yes(row.get("strike_type"), plain(row.get("floor_strike")), plain(row.get("cap_strike")), Decimal(s.final_value))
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
