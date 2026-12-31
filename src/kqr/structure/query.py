"""按决策时刻取齐一次扫描所需的三类答案。龄期与环境在这里核对，内容由扫描核对。"""

from collections.abc import Iterable

from kqr.catalog.types import ContractQuery, FeeQuery
from kqr.core.visibility import Answer, _instant


def answers(contracts: ContractQuery, books, fees: FeeQuery, *, environment: str, tickers: Iterable[str], decision_ns: int, max_contract_age_ns: int, max_book_age_ns: int) -> dict:
    """返回 scan 的前三个参数。费率按合约所属的系列与事件查，合约不可用时没有可问的费率。

    books 为盘口标准层。它的 certified_as_of 不核对环境与龄期，由此处补上；龄期从最后一次证明连续起算。
    费率的轮询龄期由费率表自己核对。
    """
    for name, limit in (("max_contract_age_ns", max_contract_age_ns), ("max_book_age_ns", max_book_age_ns)):
        _instant(limit, name)
        if limit < 0:
            raise ValueError(f"{name} 不能为负")
    if books.environment != environment:
        raise ValueError(f"盘口库为 {books.environment}，不回答 {environment}")
    out = {"contracts": {}, "books": {}, "fees": {}}
    for t in tickers:
        contract = out["contracts"][t] = contracts.contract_as_of(environment, t, decision_ns, max_age_ns=max_contract_age_ns)
        book = books.certified_as_of(t, decision_ns)
        if book.ok and decision_ns - book.value.proved_at_ns > max_book_age_ns:
            book = Answer(reason="stale", evidence_id=book.evidence_id, available_at_ns=book.available_at_ns, tier=book.tier)
        out["books"][t] = book
        if contract.ok:
            d = contract.value.definition
            out["fees"][t] = fees.fee_as_of(environment, d.series_ticker, d.event_ticker, decision_ns, decision_ns)
    return out
