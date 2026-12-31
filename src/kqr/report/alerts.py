"""由输入推出告警。每条都带影响市场、起止时间、降级结果与恢复证据；没有恢复证据就写未恢复，不推测。"""

from collections import Counter

from kqr.standard.quality import KNOWN_CAUSES

LOST = ("gap", "resync")


def alert(kind, severity, markets, start, end, effect, recovery, ref) -> dict:
    return {"kind": kind, "severity": severity, "markets": sorted(markets), "start_ns": start, "end_ns": end, "effect": effect, "recovery": recovery, "ref": ref}


def from_quality(build: dict) -> list[dict]:
    q, grouped = build["quality"], {}
    start, end = q["start_ns"], q["end_ns"]
    for m, r in q["markets"].items():
        spans, i = r["intervals"], 0
        while i < len(spans):
            if spans[i]["state"] not in LOST:
                i += 1
                continue
            j = i
            while j < len(spans) and spans[j]["state"] in LOST:  # 断线与随后的等待快照是同一次事件
                j += 1
            after = spans[j] if j < len(spans) else None
            resumed = after is not None and after["state"] == "valid"
            causes = tuple(dict.fromkeys(s["cause"] for s in spans[i:j]))
            # 结束不等于恢复：其后不是有效区间的，写明状态，不给恢复证据；到报告结束仍未恢复的没有结束时刻
            key = spans[i]["start_ns"], spans[j - 1]["end_ns"], causes, "valid" if resumed else after and after["state"]
            grouped.setdefault(key, []).append((m, after["evidence_ref"] if resumed else None))
            i = j
    out = []
    for (a, b, causes, then), rows in grouped.items():
        unknown = not KNOWN_CAUSES.issuperset(causes)
        recovery = "；".join(sorted({r for _, r in rows if r})) or None
        effect = f"盘口失效，期间不可用于回放成交；原因 {'、'.join(c or 'unknown' for c in causes)}"
        if then not in ("valid", None):
            effect += f"；其后状态为 {then}，没有恢复"
        out.append(alert("damaged_segment" if "damaged_segment" in causes else "gap", "critical" if unknown else "serious", [m for m, _ in rows], a, b if then else None, effect, recovery, ("market", rows[0][0])))
    listed = {f"damaged:{d['name']}" for d in build["damaged"]}
    shown = {s["evidence_ref"] for r in q["markets"].values() for s in r["intervals"]}
    for d in build["damaged"]:
        if f"damaged:{d['name']}" in listed - shown:  # 没有落在任何计划市场上的损坏段也要列出
            out.append(alert("damaged_segment", "serious", [], d["start_ns"] if d["start_ns"] is not None else start, None, "整段移出，不参与重建", None, ("build", "damaged")))
    for d in q["snapshot_differences"]:
        out.append(alert("snapshot_mismatch", "serious", [d["market"]], d["at_ns"], d["at_ns"], "上一份快照以来的盘口不可信" if d.get("source") != "rest" else "抽检与本地簿不同，区间不改判，需人工核对", None, ("build", "snapshot_differences")))
    for c in q["late_connections"]:
        out.append(alert("late_connection", "warning", [], start, end, f"旧连接 {c['connection']} 有 {c['late_frames']} 帧迟到，仅留证", None, ("build", "late_connections")))
    if build["rejected_records"]:
        out.append(alert("rejected_record", "warning", [], start, end, f"{len(build['rejected_records'])} 条记录结构不合法，已隔离", None, ("build", "rejected_records")))
    x = build["external"]
    for b in x.get("batches", []):
        if b["status"] != "usable":
            out.append(alert("external_missing", "warning", ["/".join(map(str, b["batch"]))], start, None, f"预报批次状态 {b['status']}，不可用于特征", None, ("build", "external")))
    for o in x.get("observations", []):
        if o["timely"] < o["slots"]:
            missing = o["slots"] - o["timely"]
            out.append(alert("external_missing", "warning", [o["station"]], min(o["unanswered_from_ns"] + o["untimely_from_ns"], default=start), None, f"{missing}/{o['slots']} 个观测时段没有合格数据", None, ("build", "external")))
    for c in x.get("climate", []):
        lacking = [p for p in c["products"] if p["status"] != "received"]
        if c["usable"] < c["slots"] or lacking:
            out.append(alert("external_missing", "warning", [c["location"]], start, None, f"日报列表 {c['usable']}/{c['slots']} 个时段可用，{len(lacking)} 份日报缺正文", None, ("build", "external")))
    return out


def declared(section: dict) -> list[dict]:
    return [{**{k: a[k] for k in ("kind", "severity", "markets", "start_ns", "end_ns", "effect")}, "recovery": a["recovery_evidence_id"], "recovery_ref": a["recovery_evidence_id"] and ("evidence", a["recovery_evidence_id"]), "ref": ("evidence", a["evidence_id"])} for a in section["alerts"]]


def from_replay(replay: dict) -> list[dict]:
    m = replay["manifest"]
    return [alert("check_failed", "critical", [], m["start_ns"], None, f"{c['name']}：{c['detail']}；该次运行的收益不可采用", None, ("evidence", c["evidence_id"])) for c in replay["checks"] if c["status"] == "fail"]


def from_account(account: dict, result: dict) -> list[dict]:
    out, told = [], Counter(m for a in account["alerts"] if a["kind"] == "unknown_order" and a["end_ns"] is None for m in a["markets"])
    unknown = Counter(o["market"] for o in account["orders"] if o["state"] == "unknown")
    for o in account["orders"]:
        if o["state"] == "unknown" and told[o["market"]] < unknown[o["market"]]:  # 订单管理已逐张告警的不重复列出
            out.append(alert("unknown_order", "critical", [o["market"]], o["arrived_at_ns"] or o["decided_at_ns"], None, "状态未核实，预留不释放，禁止换号重发", None, ("order", o["order_id"])))
        if o["maker_unmodeled"]:
            out.append(alert("maker_unmodeled", "serious", [o["market"]], o["arrived_at_ns"] or o["decided_at_ns"], None, "挂单期间可能已成交而未计，本次损益不可认证", None, ("order", o["order_id"])))
    at = {("entry", e["entry_id"]): (e["at_ns"], None) for e in account["entries"]}
    at |= {("fill", f["fill_id"]): (f["at_ns"], f["market"]) for f in account["fills"]}
    at |= {("settlement", s["settlement_id"]): (s["announced_at_ns"], s["market"]) for s in account["settlements"]}
    at |= {("position", p["market"]): (p["at_ns"], p["market"]) for p in account["positions"]}
    at |= {("equity", str(r["at_ns"])): (r["at_ns"], None) for r in account["equity"]}
    market = {f["fill_id"]: f["market"] for f in account["fills"]} | {s["settlement_id"]: s["market"] for s in account["settlements"]}
    by_entry = {e["entry_id"]: market.get(e["cause_id"]) for e in account["entries"]}
    for c in result["checks"]:
        if c["status"] == "fail":
            rows = [(at[r], by_entry.get(r[1]) if r[0] == "entry" else at[r][1], r) for r in c["refs"]]
            first = min(rows, key=lambda x: x[0][0])
            out.append(alert("ledger_mismatch", "critical", {m for _, m, _ in rows if m}, first[0][0], None, f"{c['name']}：{c['detail']}；禁止加仓，收益不可采用", None, first[2]))
    return out
