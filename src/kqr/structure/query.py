"""扫描的查询口径。

scan_visible 自己取齐决策时刻可见的三类答案再扫描，查询与扫描各核对一遍龄期与环境。
hindsight 用整段留存记录事后评价那次扫描用到的盘口。它只作标注，结果不能成为扫描、策略或样本选择的输入。
"""

from collections.abc import Iterable
from fractions import Fraction

from kqr.book.store import BookStore
from kqr.catalog.contracts import ContractTable
from kqr.catalog.fees import FeeTable
from kqr.core.canonical import digest
from kqr.structure.scan import Query, _scan


def scan_visible(contracts: ContractTable, books: BookStore, fees: FeeTable, *, environment: str, tickers: Iterable[str], decision_ns: int, max_contract_age_ns: int, max_book_age_ns: int,
                 precisions_e6=(100, 10_000), exclusions=None, value_step=Fraction(1)) -> dict:  # fmt: skip
    """唯一可以得到认证结论的入口：自己从留存记录的三张表取答案，再交给扫描。

    只接受这三个类型本身。子类或替代品可以改写查询，把事后结果冒充当时可见的，须改用 scan 作诊断。
    """
    for table, kind in ((contracts, ContractTable), (books, BookStore), (fees, FeeTable)):
        if type(table) is not kind:
            raise ValueError(f"只接受 {kind.__name__}，得到 {type(table).__name__}")
    query = Query("visible", environment, max_contract_age_ns, max_book_age_ns, fees.max_poll_age_ns)
    given = _answers(contracts, books, fees, environment=environment, tickers=tickers, decision_ns=decision_ns, max_contract_age_ns=max_contract_age_ns, max_book_age_ns=max_book_age_ns)
    return _scan(**given, query=query, precisions_e6=precisions_e6, exclusions=exclusions, value_step=value_step)


def _answers(contracts, books, fees, *, environment, tickers, decision_ns, max_contract_age_ns, max_book_age_ns) -> dict:
    """费率按合约所属的系列与事件查，合约不可用时没有可问的费率。"""
    out = {"contracts": {}, "books": {}, "fees": {}, "decision_ns": decision_ns}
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
        raise ValueError("直接传入数据的扫描没有查询口径，无从标注")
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
        }  # fmt: skip
    baskets = [{"legs": [{k: x[k] for k in ("ticker", "side")} for x in b["legs"]], "certified": all(markets[x["ticker"]]["certified"] for x in b["legs"])} for b in report["baskets"]]
    return {
        "decision_input": False, "decision_ns": at, "report_sha256": digest(report), "query": report["query"], "books_sha256": books.manifest["books_sha256"],
        "records_through_ns": books.manifest["records_through_ns"], "damaged_segments": len(books.manifest["damaged"]), "markets": markets, "baskets": baskets,
        "coverage": {name: [sum(r["certified"] for r in rows), len(rows)] for name, rows in (("markets", markets.values()), ("baskets", baskets))},
    }  # fmt: skip
