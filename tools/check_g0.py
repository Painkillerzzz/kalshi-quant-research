"""G0 自检：合同、合成样例、手算费用、文档链接、反例编号与敏感内容。

仅离线运行，不访问网络。用法：python tools/check_g0.py
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "research/examples"
errors: list[str] = []


def check(ok: bool, msg: str) -> None:
    if not ok:
        errors.append(msg)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def schemas() -> None:
    pairs = {
        "contracts": "contract_version",
        "forecast_runs": "forecast_run",
        "envelopes": "envelope",
        "quality_intervals": "quality_interval",
        "ledger_entries": "ledger_entry",
    }
    for example, schema in pairs.items():
        s = load(ROOT / f"contracts/{schema}.schema.json")
        Draft202012Validator.check_schema(s)
        for i, row in enumerate(load(EX / f"{example}.synthetic.json")):
            for e in Draft202012Validator(s).iter_errors(row):
                errors.append(f"{example}[{i}] {e.json_path}: {e.message}")


def visibility() -> None:
    """D4：08:02 不可见，08:03 可见首版；修订只影响 09:02 之后。"""
    runs = load(EX / "forecast_runs.synthetic.json")
    base = runs[0]["initialized_at_ns"] - 6 * 3600 * 10**9

    def as_of(h: int, m: int):
        t = base + (h * 60 + m) * 60 * 10**9
        seen = [r for r in runs if r["available_at_ns"] is not None and r["available_at_ns"] <= t]
        return max(seen, key=lambda r: r["revision"])["revision"] if seen else None

    check([as_of(8, 2), as_of(8, 3), as_of(9, 1), as_of(9, 2)] == [None, 0, 0, 1], "D4 可见性样例不符")
    for r in runs:
        check(r["available_at_ns"] == max(r["published_at_ns"], r["received_at_ns"], r["processed_at_ns"]), "available_at 不等于最大值")


def buckets() -> None:
    """天气六桶在整数上互斥完备，在小数上存在空隙。"""
    def yes(c, x: Fraction) -> bool:
        lo, hi = (Fraction(c[k]) if c[k] else None for k in ("floor_strike_raw", "cap_strike_raw"))
        return {"less": lambda: x < hi, "greater": lambda: x > lo, "between": lambda: lo <= x <= hi}[c["strike_type"]]()

    wx = [c for c in load(EX / "contracts.synthetic.json") if c["event_ticker"] == "SYN-HIGH"]
    check(len(wx) == 6, "天气样例应为六桶")
    for t in range(-60, 141):
        check(sum(yes(c, Fraction(t)) for c in wx) == 1, f"整数 {t} 未恰好落入一桶")
    check(sum(yes(c, Fraction("47.5")) for c in wx) == 0, "47.5 应落在空隙")


def fees() -> None:
    doc = load(EX / "fees.synthetic.json")
    for case in doc["cases"]:
        k = Fraction(case["coefficient"]) * Fraction(case["multiplier"])
        q, acc = case["precision_e6"], 0
        for i, (fill, want) in enumerate(zip(case["fills"], case["expected"], strict=True)):
            p, c = fill["price_e4"], fill["count_e2"]
            revenue = p * c * (-1 if fill["side"] == "buy" else 1)
            model = k * c * p * (10_000 - p) / 10_000
            fee = -((-model.numerator) // model.denominator)
            aligned = (revenue - fee) // q * q
            rounding = revenue - fee - aligned
            acc += rounding
            rebate = min(acc, fee + rounding) // q * q
            acc -= rebate
            got = {"trade_fee_e6": fee, "rounding_e6": rounding, "rebate_e6": rebate, "cash_e6": aligned + rebate}
            check(got == want, f"费用 {case['id']}[{i}]: {got} != {want}")


def ledger() -> None:
    cash = 0
    for e in load(EX / "ledger_entries.synthetic.json"):
        check(sum(l["debit_e6"] - l["credit_e6"] for l in e["legs"]) == 0, f"{e['entry_id']} 借贷不平")
        cash += sum(l["debit_e6"] - l["credit_e6"] for l in e["legs"] if l["account"].startswith("cash_"))
        check(cash >= 0, f"{e['entry_id']} 后现金为负")
    check(cash == 100_885_200, f"期末现金 {cash}")


def coverage() -> None:
    rows = load(EX / "quality_intervals.synthetic.json")
    for a, b in zip(rows, rows[1:]):
        check(a["end_ns"] == b["start_ns"], "质量区间不连续")
    span = {s: sum(r["end_ns"] - r["start_ns"] for r in rows if r["state"] == s) for s in ("valid", "gap", "resync")}
    check(sum(span.values()) == 900 * 10**9, "质量区间合计不等于计划时段")


def docs() -> None:
    files = tracked()
    for f in (p for p in files if p.suffix == ".md"):
        text = f.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)]+)\)", text):
            if not target.startswith(("http", "#", "mailto:")):
                check((f.parent / target.split("#")[0]).exists(), f"{f.relative_to(ROOT)} 链接失效: {target}")
    plan = (ROOT / "docs/g1-acceptance.md").read_text(encoding="utf-8")
    for cid in "D1 D2 D3 D4 D5 F1 F2 F3 F4 O1 O2 R1".split():
        check(f"| {cid} |" in plan, f"反例 {cid} 未映射到阶段")
    ids = re.findall(r"^\| (R-\d+) ", (ROOT / "RISKS.md").read_text(encoding="utf-8"), re.M)
    check(len(ids) == len(set(ids)) > 0, "风险编号缺失或重复")


def tracked() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True)
    return [ROOT / p for p in out.stdout.split("\n") if p and (ROOT / p).is_file()]


def secrets() -> None:
    patterns = {
        "私钥": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
        "签名头取值": r"KALSHI-ACCESS-(KEY|SIGNATURE)['\"]?\s*[:=]\s*['\"]?[A-Za-z0-9+/=-]{16,}",
        "邮箱": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.(com|net|org|io)\b",
        "真实市场代码": r"\bKX[A-Z0-9]+-\d{2}[A-Z]{3}\d{2}",
    }
    for f in tracked():
        if f == Path(__file__).resolve():
            continue
        text = f.read_text(encoding="utf-8")
        for name, pat in patterns.items():
            check(not re.search(pat, text), f"{f.relative_to(ROOT)} 命中敏感模式: {name}")
        check(f.stat().st_size < 200_000, f"{f.relative_to(ROOT)} 超过 200 KB")


def read_only() -> None:
    """G6 前源码中不得出现下单路径或非 GET 调用。"""
    for f in (ROOT / "src").rglob("*.py") if (ROOT / "src").exists() else []:
        text = f.read_text(encoding="utf-8")
        check(not re.search(r"portfolio/(events/)?orders|\.(post|put|delete|patch)\(", text), f"{f.name} 含写操作")


CHECKS = [schemas, visibility, buckets, fees, ledger, coverage, docs, secrets, read_only]

if __name__ == "__main__":
    for fn in CHECKS:
        before = len(errors)
        fn()
        print(f"{'PASS' if len(errors) == before else 'FAIL'}  {fn.__name__}")
    print("\n".join(errors))
    sys.exit(bool(errors))
