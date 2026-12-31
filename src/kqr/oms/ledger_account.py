"""把正式账本接到 OMS 的账户接口上。记账规则全在账本，这里只做转换。"""

import sqlite3
from collections.abc import Callable

from kqr.ledger.book import BookFailed
from kqr.ledger.fees import FeeUnknown, terms_over
from kqr.ledger.store import LedgerStore
from kqr.ledger.types import CancelRequested, CloseCorrected, FeeTerms, Fill, FillBooking, Intent, OrderClosed, Reserve
from kqr.oms.ports import AccountFailed


class LedgerAccount:
    """`fee_at(ticker, 时刻)` 给出该时刻的费率，未知时为 None。OMS 回滚后须重新构造。"""

    def __init__(self, db: sqlite3.Connection, environment: str, fee_at: Callable[[str, int], FeeTerms | None], *,
                 precision_e6: int, precision_verified: bool):
        self.environment, self.fee_at = environment, fee_at
        self.ledger = LedgerStore(db, environment, precision_e6, precision_verified)
        self.state = self.ledger.book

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

    def _fees(self, intent: Intent) -> tuple[FeeTerms, ...]:
        return terms_over(lambda at: self.fee_at(intent.market.ticker, at), intent.decided_at_ns, intent.valid_until_ns)

    def quote_e6(self, intent: Intent) -> int | None:
        try:
            return max(self._read(self.state.quote, intent, self._fees(intent)), 0)
        except FeeUnknown:
            return None

    def reserve(self, intent: Intent, allow_reduce: bool, evidence_id: str, at_ns: int) -> tuple[int, str]:
        result = self._apply(Reserve(intent, self._fees(intent), allow_reduce, evidence_id), at_ns)
        if result.status != "applied":  # OMS 对每条意图只申请一次，重复说明标识撞了
            return 0, result.reason or result.status
        return result.approved_count_e2, result.reason or "ok"

    def cancel_requested(self, intent_id: str, evidence_id: str, at_ns: int) -> None:
        self._apply(CancelRequested(self.environment, intent_id, evidence_id), at_ns)

    def book(self, fill: Fill, at_ns: int) -> str | None:
        result = self._apply(FillBooking(fill, self.fee_at(fill.ticker, fill.exec_at_ns)), at_ns)
        return None if result.status == "applied" else result.reason or result.status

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
