"""把正式账本接到 OMS 的账户接口上。记账规则全在账本，这里只做转换。"""

import json
import sqlite3
from collections.abc import Callable

from kqr.catalog.types import FeeQuery
from kqr.core.visibility import Answer
from kqr.ledger.book import BookFailed
from kqr.ledger.fees import FeeSegment, FeeUnknown, fee_segments_as_of
from kqr.ledger.store import LedgerStore
from kqr.ledger.types import CancelRequested, CloseCorrected, Fill, FillBooking, Intent, MarketRef, OrderClosed, Reserve
from kqr.oms.ports import AccountFailed


class _Checked:
    """核对费率表的每个答案。没有证据、当时尚不可知、不属于该市场或不覆盖该时刻的，一律当作未知。"""

    def __init__(self, query: FeeQuery):
        self._query = query

    def fee_as_of(self, environment: str, series: str, event: str, trade_ns: int, known_ns: int) -> Answer:
        a = self._query.fee_as_of(environment, series, event, trade_ns, known_ns)
        if a.reason:
            return a
        v = a.value
        sound = (
            bool(a.evidence_id) and a.available_at_ns is not None and a.available_at_ns <= known_ns
            and v.scope_ticker == {"series": series, "event": event}.get(v.scope)
            and v.effective_from_ns <= trade_ns and (v.effective_to_ns is None or trade_ns < v.effective_to_ns)
        )
        return a if sound else Answer(reason="conflict")


class LedgerAccount:
    """`fees` 为费率表，`fee_environment` 为其公告所属环境。OMS 回滚后须重新构造。

    预留用决策时刻已知的费率；成交用成交时刻生效、送达时已知的费率。所用公告与预留、成交写在同一事务。
    """

    def __init__(self, db: sqlite3.Connection, environment: str, fees: FeeQuery, *, fee_environment: str, precision_e6: int, precision_verified: bool):
        self.environment, self.fee_environment, self._db, self._precision = environment, fee_environment, db, precision_e6
        self._query, self._last = _Checked(fees), None
        self.ledger = LedgerStore(db, environment, precision_e6, precision_verified)
        self.state = self.ledger.book
        db.execute(
            "CREATE TABLE IF NOT EXISTS oms_fee_evidence (seq INTEGER PRIMARY KEY, used_for TEXT NOT NULL, ref TEXT NOT NULL, "
            "intent_id TEXT NOT NULL, body TEXT NOT NULL) STRICT"
        )

    def _apply(self, fact, at_ns: int):
        try:
            return self.ledger.apply(fact, max(at_ns, self.state.last_at_ns))  # 时钟回拨时沿用已记的最晚时刻
        except BookFailed as e:
            raise AccountFailed(str(e)) from e

    def _read(self, query: Callable, *args):
        try:
            return query(*args)
        except BookFailed as e:
            raise AccountFailed(str(e)) from e

    def _segments(self, market: MarketRef, start_ns: int, end_ns: int, known_ns: int) -> tuple[FeeSegment, ...]:
        """报价与随后的预留用同一次查询的结果，证据与所用费率不会不一致。"""
        key = (market.series_ticker, market.event_ticker, start_ns, end_ns, known_ns)
        if self._last is None or self._last[0] != key or not self._last[1]:
            self._last = key, fee_segments_as_of(self._query, self.fee_environment, *key, self._precision)
        return self._last[1]

    def _planned(self, intent: Intent) -> tuple[FeeSegment, ...]:
        return self._segments(intent.market, intent.decided_at_ns, intent.valid_until_ns, intent.decided_at_ns)

    def _keep(self, used_for: str, ref: str, intent_id: str, segments: tuple[FeeSegment, ...]) -> None:
        for s in segments:
            body = {
                "fee_version_id": s.terms.fee_version_id, "taker_rate": s.terms.taker_rate, "maker_rate": s.terms.maker_rate,
                "effective_from_ns": s.terms.effective_from_ns, "effective_to_ns": s.terms.effective_to_ns, "status": s.terms.status,
                "status_reason": s.status_reason, "evidence_id": s.evidence_id, "available_at_ns": s.available_at_ns, "known_as_of_ns": s.decided_at_ns,
            }
            row = used_for, ref, intent_id, json.dumps(body, sort_keys=True)
            self._db.execute("INSERT INTO oms_fee_evidence(used_for, ref, intent_id, body) VALUES (?,?,?,?)", row)

    def fee_evidence(self) -> list[dict]:
        """每次预留与每笔成交实际所用的费率及公告，按发生次序。"""
        rows = self._db.execute("SELECT used_for, ref, intent_id, body FROM oms_fee_evidence ORDER BY seq")
        return [{"used_for": u, "ref": r, "intent_id": i, **json.loads(b)} for u, r, i, b in rows]

    def quote_e6(self, intent: Intent) -> int | None:
        try:
            return max(self._read(self.state.quote, intent, tuple(s.terms for s in self._planned(intent))), 0)
        except FeeUnknown:
            return None

    def reserve(self, intent: Intent, allow_reduce: bool, evidence_id: str, at_ns: int) -> tuple[int, str]:
        segments = self._planned(intent)
        self._keep("reserve", evidence_id, intent.intent_id, segments)
        result = self._apply(Reserve(intent, tuple(s.terms for s in segments), allow_reduce, evidence_id), at_ns)
        if result.status != "applied":  # OMS 对每条意图只申请一次，重复说明标识撞了
            return 0, result.reason or result.status
        return result.approved_count_e2, result.reason or "ok"

    def cancel_requested(self, intent_id: str, evidence_id: str, at_ns: int) -> None:
        self._apply(CancelRequested(self.environment, intent_id, evidence_id), at_ns)

    def book(self, fill: Fill, market: MarketRef, at_ns: int) -> str | None:
        segments = self._segments(market, fill.exec_at_ns, fill.exec_at_ns, max(at_ns, self.state.last_at_ns))
        result = self._apply(FillBooking(fill, segments[0].terms if segments else None), at_ns)
        if result.status != "applied":
            return result.reason or result.status
        self._keep("fill", fill.fill_id, fill.intent_id, segments)
        return None

    def close(self, intent_id: str, filled_count_e2: int, reason: str, evidence_id: str, at_ns: int) -> str | None:
        problem = self.record(OrderClosed(self.environment, intent_id, filled_count_e2, reason, evidence_id), at_ns)
        order = self._read(self.state.order, intent_id)
        return problem or (None if order and order.final_e2 == filled_count_e2 else "not_final")  # 以账本实际终态为准

    def correct_close(self, intent_id: str, revision: int, filled_count_e2: int, note: str, evidence_id: str, at_ns: int) -> str | None:
        return self.record(CloseCorrected(self.environment, intent_id, revision, filled_count_e2, note, evidence_id), at_ns)

    def record(self, fact, at_ns: int) -> str | None:
        result = self._apply(fact, at_ns)
        return None if result.status in ("applied", "duplicate") and not result.reason else result.reason or result.status

    def reserved_e6(self, intent_id: str) -> int:
        order = self._read(self.state.order, intent_id)
        return order.reserved_e6 if order else 0

    def positions(self) -> dict[str, int]:
        return self._read(self.state.positions)

    def position_costs_e6(self) -> dict[str, int]:
        return self._read(self.state.max_loss)

    def cash_e6(self) -> dict[int, int]:
        return self._read(self.state.cash_totals)
