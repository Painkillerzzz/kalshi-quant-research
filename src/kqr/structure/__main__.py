"""python -m kqr.structure 盘口.json --contracts 合约.json --templates 模板.json

只接受合成环境的输入，结果写标准输出。
"""

import argparse
import json
from pathlib import Path

from kqr.core.canonical import fixed, utc_ns
from kqr.structure.local import Answer, Book, FeeTerms
from kqr.structure.scan import scan


def main() -> None:
    p = argparse.ArgumentParser(prog="kqr.structure")
    p.add_argument("books", type=Path)
    p.add_argument("--contracts", type=Path, required=True)
    p.add_argument("--templates", type=Path, required=True)
    a = p.parse_args()
    doc, contracts, templates = (json.loads(f.read_text(encoding="utf-8")) for f in (a.books, a.contracts, a.templates))
    contracts = [c for c in contracts if c["event_ticker"] == doc["event_ticker"]]
    if {doc["environment"], *(c["environment"] for c in contracts)} != {"synthetic"}:
        p.error("只接受 synthetic 环境")

    def levels(rows):
        return tuple((fixed(price, 4), fixed(count, 2)) for price, count in rows)

    books = {t: Answer(Book(levels(b["bids"]), levels(b["asks"])), None, b["evidence_id"], utc_ns(b["available_at"])) for t, b in doc["books"].items()}
    fee = doc["fee"]
    terms = FeeTerms(fee["fee_version_id"], fee["taker_rate"], utc_ns(fee["effective_from"]), None, fee["status"], fee["evidence_url"])
    report = scan(contracts, books, templates=templates, fees={terms.fee_version_id: terms}, decision_ns=utc_ns(doc["decision_at"]))
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
