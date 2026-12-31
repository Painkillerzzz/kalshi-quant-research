"""读入自足的合成样例，得到 scan 的全部输入。真实运行时三类答案来自各自的时点查询，不经过这里。"""

from kqr.book.types import Book
from kqr.catalog.types import Contract, ContractDefinition, DailyHighRule, FeeVersion, PriceRange
from kqr.core.canonical import fixed, utc_ns
from kqr.core.visibility import Answer

TIMES = ("open_time", "close_time", "latest_expiration_time")


def definition(row: dict) -> ContractDefinition:
    """kqr.catalog.contracts.as_row 的逆运算。"""
    out = {k: v for k, v in row.items() if k not in TIMES and not k.endswith("_strike_raw")}
    out |= {f"{k}_ns": utc_ns(row[k]) for k in TIMES} | {k: row[f"{k}_raw"] for k in ("floor_strike", "cap_strike")}
    out["price_ranges"] = tuple(PriceRange(*(fixed(r[k], 4) for k in ("start", "end", "step"))) for r in row["price_ranges"])
    return ContractDefinition(**out)


def load(doc: dict) -> dict:
    if {doc["environment"], *(c["environment"] for c in doc["contracts"])} != {"synthetic"}:
        raise ValueError("只接受 synthetic 环境")
    rule, fee = DailyHighRule(**doc["rule"]), dict(doc["fee"])
    seen = utc_ns(doc["observed_at"])
    version = FeeVersion(**{k: v for k, v in fee.items() if k != "effective_from"}, effective_from_ns=utc_ns(fee["effective_from"]), effective_to_ns=None)

    def levels(rows):
        return tuple((fixed(price, 4), fixed(count, 2)) for price, count in rows)

    contracts, fees, books = {}, {}, {}
    for row in doc["contracts"]:
        d, t = definition(row), row["ticker"]
        contracts[t] = Answer(Contract(d, d.strike_type, "binary_1usd", rule, doc["market_day"]), None, f"synthetic:contract:{t}", seen, "V1")
        fees[t] = Answer(version, None, "synthetic:fee-page", seen, "V1")
    for t, b in doc["books"].items():
        book = Book(levels(b["bids"]), levels(b["asks"]), seen, seen, None, f"synthetic:snapshot:{t}", "synthetic")
        books[t] = Answer(book, None, f"synthetic:book:{t}", seen, "V1")
    return {"contracts": contracts, "books": books, "fees": fees, "decision_ns": utc_ns(doc["decision_at"])}
