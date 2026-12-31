"""G0 自检：合同、合成样例、手算费用、文档链接、反例编号与敏感内容。

仅离线运行，不访问网络。用法：python tools/check_g0.py
"""
from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from jsonschema import Draft202012Validator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kqr.core.canonical import digest as canonical_digest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "research/examples"
errors: list[str] = []
skipped: dict[str, str] = {}

DEFINITION_FIELDS = (
    "environment ticker event_ticker series_ticker exchange_index market_type strike_type strike_status "
    "floor_strike_raw cap_strike_raw strike_unit open_time close_time can_close_early latest_expiration_time "
    "settlement_timer_seconds price_ranges count_step_e2 fee_version_id template_fingerprint terms_url terms_sha256"
).split()
TEMPLATE_FIELDS = "normalized_rule settlement_sources station_or_index observation_window comparison payout_model".split()


def digest(row: dict, fields: list[str]) -> str:
    """与产品代码同一套规范化，避免两处算出不同摘要。"""
    return canonical_digest({k: row[k] for k in fields})


def check(ok: bool, msg: str) -> None:
    if not ok:
        errors.append(msg)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def validator(schema: str) -> Draft202012Validator:
    s = load(ROOT / f"contracts/{schema}.schema.json")
    Draft202012Validator.check_schema(s)
    return Draft202012Validator(s)


def example(name: str):
    return load(EX / f"{name}.synthetic.json")


def schemas() -> None:
    pairs = {
        "contract_versions": "contract_version",
        "rule_templates": "rule_template",
        "contract_observations": "contract_observation",
        "forecast_runs": "forecast_run",
        "envelopes": "envelope",
        "batch_plans": "batch_plan",
        "trade_evidence": "trade_evidence",
        "quality_intervals": "quality_interval",
        "ledger_entries": "ledger_entry",
    }
    for name, schema in pairs.items():
        v = validator(schema)
        for i, row in enumerate(example(name)):
            for e in v.iter_errors(row):
                errors.append(f"{name}[{i}] {e.json_path}: {e.message}")


def expected_available(r: dict):
    if r["visibility_tier"] == "V3":
        return None
    if r["visibility_tier"] == "V2":
        return r["complete_at_ns"] + r["publication_evidence"]["conservative_delay_ns"]
    return max(x for x in (r["complete_at_ns"], r["received_at_ns"], r["processed_at_ns"]) if x is not None)


def visibility() -> None:
    """D4、N10：按档位各用各的公式；仅有 Last-Modified 的批次永不可见。"""
    runs, rows = example("forecast_runs"), example("envelopes")
    envelopes = {(e["recorder_instance_id"], e["ingest_seq"]): e for e in rows}
    check(len(envelopes) == len(rows), "观测标识重复")
    plans = {b["plan_id"]: b for b in example("batch_plans")}
    for b in plans.values():
        check(b["plan_id"] == digest(b, [k for k in b if k != "plan_id"]), "清单摘要不符")
        check(len({(i["path"], str(i["byte_range"])) for i in b["inputs"]}) == len(b["inputs"]), "清单内对象位置重复")
    day = runs[0]["initialized_at_ns"] - 6 * 3600 * 10**9

    def as_of(run_id: str, h: int, m: int):
        t = day + (h * 60 + m) * 60 * 10**9
        seen = [r["revision"] for r in runs if r["run_id"] == run_id and r["available_at_ns"] is not None and r["available_at_ns"] <= t]
        return max(seen, default=None)

    check([as_of("FORWARD", *t) for t in ((8, 2), (8, 3), (9, 1), (9, 2))] == [None, 0, 0, 1], "D4 不符")
    check([as_of("BACKFILL-PROVED", *t) for t in ((8, 3), (8, 6), (8, 7))] == [None, None, 0], "N10 可证批次不符")
    check(as_of("BACKFILL-LASTMOD-ONLY", 23, 59) is None, "N10 仅 Last-Modified 的批次不应可见")
    for r in runs:
        ready = [i["readable_at_ns"] for i in r["required_inputs"]]
        check(r["complete_at_ns"] == (max(ready) if all(ready) else None), f"{r['run_id']} complete_at 不是最后必需输入")
        names = [i["name"] for i in r["required_inputs"]]
        plan = plans.get(r["plan_id"], {})
        check(sorted(names) == sorted(i["name"] for i in plan.get("inputs", [])), f"{r['run_id']} 未按清单齐套")
        check(all(plan.get(k) == r[k] for k in ("environment", "source", "model", "run_id")), f"{r['run_id']} 与清单身份不符")
        e = envelopes.get((r["recorder_instance_id"], r["ingest_seq"]))
        check(e is not None and e["raw_sha256"] == r["envelope_raw_sha256"], f"{r['run_id']} 原文摘要不符")
        shared = "environment source entity_key retrieval_mode complete_at_ns publication_evidence received_at_ns backfilled_at_ns processed_at_ns available_at_ns visibility_tier".split()
        check(e is not None and all(e[k] == r[k] for k in shared), f"{r['run_id']} 与信封不一致")
    for r in [*runs, *envelopes.values()]:
        check(r["available_at_ns"] == expected_available(r), "available_at 与档位公式不符")

    # G1-01：同字节的前向与回补是两次观测，回补不改变前向结论
    twins = [r for r in runs if r["envelope_raw_sha256"] == runs[0]["envelope_raw_sha256"]]
    check([t["visibility_tier"] for t in twins] == ["V1", "V3"] and len({(t["recorder_instance_id"], t["ingest_seq"]) for t in twins}) == 2, "同字节双观测不符")

    # 反向用例：模式必须拒绝这些改写
    v, by_id = validator("forecast_run"), {r["run_id"]: r for r in reversed(runs)}  # 同批次取首条
    bad = {
        "V3 带可用时间": ("BACKFILL-LASTMOD-ONLY", {"available_at_ns": 1}),
        "V2 无证据": ("BACKFILL-PROVED", {"publication_evidence": None}),
        "V2 零延迟": ("BACKFILL-PROVED", {"publication_evidence": {"kind": "source_publication_log", "ref": "x", "conservative_delay_ns": 0}}),
        "V2 以 Last-Modified 为证据": ("BACKFILL-PROVED", {"publication_evidence": {"kind": "object_last_modified", "ref": "x", "conservative_delay_ns": 1}}),
        "V1 批次缺完整时刻": ("FORWARD", {"complete_at_ns": None}),
        "回补冒充 V1": ("BACKFILL-PROVED", {"visibility_tier": "V1"}),
    }
    for name, (rid, patch) in bad.items():
        check(not v.is_valid({**copy.deepcopy(by_id[rid]), **patch}), f"模式未拒绝：{name}")


def contract_versions() -> None:
    """N11、N12：定义、模板、观测三者分离。"""
    versions, templates, obs = example("contract_versions"), example("rule_templates"), example("contract_observations")
    by_sha = {v["definition_sha256"]: v for v in versions}
    check(len(by_sha) == len(versions), "定义版本重复")
    for v in versions:
        check(v["definition_sha256"] == digest(v, DEFINITION_FIELDS), f"{v['ticker']} 定义摘要不符")
    status = {}
    for t in templates:
        check(t["template_fingerprint"] == digest(t, TEMPLATE_FIELDS), "模板指纹不符")
        status[t["environment"], t["series_ticker"], t["template_fingerprint"]] = t["mapping_status"]
    for v in versions:
        check(status.get((v["environment"], v["series_ticker"], v["template_fingerprint"])) == "mapped", f"{v['ticker']} 应沿用已审批模板")
    check(list(status.values()).count("needs_mapping") == 1, "仅结算源改变的模板应待审批")

    def as_of(offset_s: int):
        t = obs[0]["available_at_ns"] + offset_s * 10**9
        seen = [o for o in obs if o["available_at_ns"] <= t]
        if not seen:
            return None
        v = by_sha[max(seen, key=lambda o: (o["available_at_ns"], o["ingest_seq"]))["definition_sha256"]]
        return v["floor_strike_raw"], v["close_time"][11:16]

    got = [as_of(s) for s in (-1, 0, 2700, 2701, 3000, 3120)]
    want = [None, (None, "15:00"), (None, "15:00"), ("60000.00", "15:00"), ("60000.00", "14:55"), ("60000.00", "15:00")]
    check(got == want, f"N11 按时点查询不符: {got}")
    check(obs[1]["definition_sha256"] == obs[3]["definition_sha256"], "恢复原定义时应复用版本")


def namespaces() -> None:
    """N13、D3：同 sid 同 seq 不互删；同一成交两条证据只计一次。"""
    ws = [e for e in example("envelopes") if e["connection_instance_id"]]
    keys = {(e["source"], e["environment"], e["connection_instance_id"], e["sid"], e["source_seq"]) for e in ws}
    check(len({(e["sid"], e["source_seq"]) for e in ws}) == 1 and len(keys) == len(ws) == 3, "N13 连接命名空间不符")
    trades = example("trade_evidence")
    facts: dict = {}
    for t in trades:
        body = tuple(t[k] for k in ("market_ticker", "yes_price_e4", "count_e2", "taker_outcome_side", "is_block_trade", "trade_time_ms"))
        key = (t["venue"], t["environment"], t["trade_id"])
        check(facts.setdefault(key, body) == body, "同一成交内容冲突")
    check((len(trades), len(facts)) == (3, 2), "D3 应为三条证据、两笔成交")


def buckets() -> None:
    """天气六桶在整数上互斥完备，在小数上存在空隙。"""
    def yes(c, x: Fraction) -> bool:
        lo, hi = (Fraction(c[k]) if c[k] else None for k in ("floor_strike_raw", "cap_strike_raw"))
        return {"less": lambda: x < hi, "greater": lambda: x > lo, "between": lambda: lo <= x <= hi}[c["strike_type"]]()

    wx = [c for c in example("contract_versions") if c["event_ticker"] == "SYN-HIGH"]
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
    """A2c：两市场共享断点，各凭自己的快照恢复，失效秒数留在分母。"""
    rows, got = example("quality_intervals"), {}
    for m in sorted({r["market"] for r in rows}):
        mine = [r for r in rows if r["market"] == m]
        check(all(a["end_ns"] == b["start_ns"] for a, b in zip(mine, mine[1:])), f"{m} 区间不连续")
        got[m] = {s: sum(r["end_ns"] - r["start_ns"] for r in mine if r["state"] == s) // 10**9 for s in ("valid", "gap", "resync")}
        check(mine[-1]["evidence_ref"].endswith(m), f"{m} 须凭自己的快照恢复")
    check(got == {"SYN-M1": {"valid": 860, "gap": 20, "resync": 20}, "SYN-M2": {"valid": 840, "gap": 20, "resync": 40}}, f"停机反例不符: {got}")


def docs() -> None:
    files = tracked()
    for f in (p for p in files if p.suffix == ".md"):
        text = f.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)]+)\)", text):
            if not target.startswith(("http", "#", "mailto:")):
                check((f.parent / target.split("#")[0]).exists(), f"{f.relative_to(ROOT)} 链接失效: {target}")
    plan = (ROOT / "docs/g1-acceptance.md").read_text(encoding="utf-8")
    for cid in "D1 D2 D3 D4 D5 F1 F2 F3 F4 O1 O2 R1".split() + [f"N{i}" for i in range(1, 17)]:
        check(f"| {cid} |" in plan, f"反例 {cid} 未映射到阶段")
    ids = re.findall(r"^\| (R-\d+) ", (ROOT / "RISKS.md").read_text(encoding="utf-8"), re.M)
    check(len(ids) == len(set(ids)) > 0, "风险编号缺失或重复")


def plan(text: str | None = None) -> None:
    """阶段编号齐全，依赖只指向更早的阶段（因此无环），两张表的验收前置一致，G7 须单独批准。批准是否真实由人工核对。"""
    text = (ROOT / "PLAN.md").read_text(encoding="utf-8") if text is None else text
    lines = [line for line in text.splitlines() if re.match(r"\s*\|?\s*G\d+\b.*\|", line)]
    rows = [[c.strip() for c in line.strip().removeprefix("|").removesuffix("|").split("|")] for line in lines]  # 只去首尾各一根竖线，空列照算
    widths = [5] * 8 + [4] * 8
    if bad := [line for line in lines if not re.fullmatch(r"\| G\d .*\|", line)] or [r[0] for r, w in zip(rows, widths) if len(r) != w]:
        return check(False, f"PLAN.md 阶段表有不合格的行（多余的空格、缺列或多列）：{bad[0]}")
    if len(rows) != 16:
        return check(False, f"PLAN.md 两张表应各有 G0 至 G7 八行，实有 {len(rows)} 行")
    stages, first, second = [f"G{n}" for n in range(8)], rows[:8], rows[8:]
    for name, table in (("阶段表", first), ("合入与验收表", second)):
        check([r[0].split()[0] for r in table] == stages, f"PLAN.md {name} 的阶段编号不是 G0 至 G7 各一行")
    if odd := [t for r in rows for t in re.findall(r"G\d+", " ".join(r)) if t not in stages]:
        return check(False, f"PLAN.md 出现不存在的阶段编号 {odd[0]}")
    needs = lambda cell: {int(n) for n in re.findall(r"G(\d+)", cell)}  # noqa: E731  按完整编号，G10 不是 G1
    for a, b in zip(first, second):
        stage = a[0].split()[0]
        check(all(d < int(stage[1:]) for d in needs(a[2])), f"PLAN.md {stage} 依赖了自身或更晚的阶段")
        check(needs(a[2]) == needs(b[3]), f"PLAN.md {stage} 的验收前置与依赖不一致")
    # 整格核对，不找子串：否定或含糊的说法都不算
    check(rows[7][1:3] == ["单独批准", "G5 晋级且 G6 通过"], "PLAN.md 阶段表的 G7 须为单独批准，且依赖 G5、G6")
    check(rows[15][1:4] == ["不准备", "不合入", "G5、G6，且须负责人单独批准"], "PLAN.md 合入与验收表的 G7 须依赖 G5、G6，且须负责人单独批准")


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
    """辅助扫描，不能单独证明只读。运行时约束见 architecture.md 第 7 节。"""
    if not (ROOT / "src").exists():
        skipped["read_only"] = "尚无 src/，未检查任何代码"
        return
    for f in (ROOT / "src").rglob("*.py"):
        text = f.read_text(encoding="utf-8")
        check(not re.search(r"portfolio/(events/)?orders|\.(post|put|delete|patch)\(", text), f"{f.name} 含写操作")


CHECKS = [schemas, visibility, contract_versions, namespaces, buckets, fees, ledger, coverage, docs, plan, secrets, read_only]

if __name__ == "__main__":
    for fn in CHECKS:
        before = len(errors)
        fn()
        state = "FAIL" if len(errors) > before else "SKIP" if fn.__name__ in skipped else "PASS"
        print(f"{state}  {fn.__name__}  {skipped.get(fn.__name__, '')}".rstrip())
    print("\n".join(errors))
    sys.exit(bool(errors))
