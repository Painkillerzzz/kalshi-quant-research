"""扫描的查询口径。

answers 只用决策时刻可见的内容取齐三类答案，并核对龄期与环境；内容由扫描核对。
hindsight 用整段留存记录事后评价那次扫描用到的盘口。它只作标注，结果不能成为扫描、策略或样本选择的输入。
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from kqr.catalog.types import ContractQuery, FeeQuery
from kqr.core.visibility import _instant


@dataclass(frozen=True)
class Query:
    """写入报告的查询口径。费率的轮询龄期由费率表自己核对。"""

    book_mode: Literal["visible"]  # 只有一种：决策时刻可见。事后认证不是可选的口径
    max_contract_age_ns: int
    max_book_age_ns: int

    def __post_init__(self):
        if self.book_mode != "visible":
            raise ValueError("扫描只接受决策时刻可见的盘口")
        for name in ("max_contract_age_ns", "max_book_age_ns"):
            _instant(getattr(self, name), name)
            if getattr(self, name) < 0:
                raise ValueError(f"{name} 不能为负")


def answers(contracts: ContractQuery, books, fees: FeeQuery, *, environment: str, tickers: Iterable[str], decision_ns: int, max_contract_age_ns: int, max_book_age_ns: int) -> dict:
    """返回 scan 的参数。费率按合约所属的系列与事件查，合约不可用时没有可问的费率。"""
    query = Query("visible", max_contract_age_ns, max_book_age_ns)
    out = {"contracts": {}, "books": {}, "fees": {}, "decision_ns": decision_ns, "query": query}
    for t in tickers:
        contract = out["contracts"][t] = contracts.contract_as_of(environment, t, decision_ns, max_age_ns=max_contract_age_ns)
        out["books"][t] = books.as_of((environment, "book", t), decision_ns, max_age_ns=max_book_age_ns)
        if contract.ok:
            d = contract.value.definition
            out["fees"][t] = fees.fee_as_of(environment, d.series_ticker, d.event_ticker, decision_ns, decision_ns)
    return out


def hindsight(report: dict, books) -> dict:
    """逐市场标注扫描所用的那一路盘口事后是否仍有效。不改动报告，未通过的组合照样列出。"""
    if report["query"] is None:
        raise ValueError("报告没有查询口径，无法重现所用的盘口")
    used = {x["ticker"]: x["book_evidence_id"] for b in report["baskets"] for x in b["legs"]}
    at, markets = report["decision_ns"], {}
    intervals = [r for r in books.table("certified_intervals") if r["market"] in used]
    for t, evidence in sorted(used.items()):
        seen = books.as_of((report["environment"], "book", t), at, max_age_ns=report["query"]["max_book_age_ns"])
        if not seen.ok or seen.evidence_id != evidence:
            raise ValueError(f"{t}: 与扫描所用的盘口不是同一份")
        lane = [r for r in intervals if (r["market"], r["lane"]) == (t, seen.value.lane)]
        now = next((r for r in lane if r["start_ns"] <= at < r["end_ns"]), None)
        markets[t] = {
            "certified": now is not None and now["state"] == "valid", "lane": seen.value.lane,
            **{k: now and now[k] for k in ("state", "cause", "start_ns", "end_ns", "evidence_ref")},
            "evidence_through_ns": max((r["start_ns"] for r in lane), default=None),  # 这一路最后一次判定变化，无后续证据时即最后一条记录
        }  # fmt: skip
    baskets = [{"legs": [{k: x[k] for k in ("ticker", "side")} for x in b["legs"]], "certified": all(markets[x["ticker"]]["certified"] for x in b["legs"])} for b in report["baskets"]]
    return {
        "decision_input": False, "decision_ns": at, "query": report["query"], "books_sha256": books.manifest["books_sha256"], "markets": markets, "baskets": baskets,
        "coverage": {name: [sum(r["certified"] for r in rows), len(rows)] for name, rows in (("markets", markets.values()), ("baskets", baskets))},
    }  # fmt: skip
