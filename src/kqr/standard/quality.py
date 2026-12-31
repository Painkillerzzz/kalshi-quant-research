"""质量报告。每个市场的计划时段被切成互斥且完备的区间，纳秒数严格守恒。"""

from kqr.core.canonical import digest
from kqr.standard.continuity import ordered, rebuild

STATES = ("valid", "gap", "resync", "maintenance", "not_open")
# 能说明原因的失效。不在此列的一律计为未知缺口。
KNOWN_CAUSES = {
    "not_connected", "never_subscribed", "recorder_killed", "connection_closed", "sequence_gap", "sequence_conflict", "missing_seq",
    "unreadable_frame", "resubscribed", "server_error_10", "server_error_25", "unsubscribed", "ack_conflict", "inconsistent_book",
    "close_unproven", "awaiting_snapshot", "damaged_segment", "unproven_tail",
}  # fmt: skip
# 已证明收盘是市场自身的事实，对所有订阅成立，因此先于任一订阅的空簿
RANK = {"not_open": 0, "valid": 1, "resync": 2, "gap": 3}


def _span(start: int, end: int, state: str, cause: str | None, ref: str) -> dict:
    return {"start_ns": start, "end_ns": end, "state": state, "cause": cause, "evidence_ref": ref}


def _overlay(spans: list[dict], start: int, end: int, change) -> list[dict]:
    """在 [start, end) 内用 change(span) 的结果替换，其余不变。总长度不变。"""
    out = []
    for s in spans:
        a, b = max(s["start_ns"], start), min(s["end_ns"], end)
        if a >= b:
            out.append(s)
            continue
        if s["start_ns"] < a:
            out.append({**s, "end_ns": a})
        out.append({**s, **change(s), "start_ns": a, "end_ns": b})
        if b < s["end_ns"]:
            out.append({**s, "start_ns": b})
    return out


def _best(layers: list[list[dict]], start: int, end: int) -> list[dict]:
    """同一市场先后或同时属于多个订阅时，任一订阅能独立证明有效即为有效。"""
    edges = sorted({start, end, *(s[k] for layer in layers for s in layer for k in ("start_ns", "end_ns"))})
    at, out = [0] * len(layers), []
    for a, b in zip(edges, edges[1:]):
        options = []
        for i, layer in enumerate(layers):
            while layer[at[i]]["end_ns"] <= a:
                at[i] += 1
            options.append(layer[at[i]])
        pick = min(options, key=lambda s: (RANK[s["state"]], s["cause"] == "not_connected"))
        out.append({**pick, "start_ns": a, "end_ns": b})
    return out


def _joined(spans: list[dict]) -> list[dict]:
    out = []
    for s in spans:
        if out and all(out[-1][k] == s[k] for k in ("state", "cause", "evidence_ref")):
            out[-1] = {**out[-1], "end_ns": s["end_ns"]}
        else:
            out.append(s)
    return out


def _lanes(source) -> list[tuple[tuple, set]]:
    """把连接归入逻辑订阅：(市场集合, 先后使用它的连接)。

    新连接打开时，同一市场集合中若有已结束的连接（有关闭记录，或此后再无任何记录），视为它的下一代，沿用其状态；
    若都仍在产出，则是并行订阅，另开一路，各自独立建簿。
    """
    ends, opened = {}, []
    for rec in source():
        c = rec.get("connection_instance_id")
        if rec["kind"] == "ws_open":
            opened.append((rec["ingest_seq"], c, tuple(sorted(rec["subscription"]["market_tickers"]))))
            ends[c] = [rec["ingest_seq"], False]
        elif c in ends and not ends[c][1]:
            ends[c] = [rec["ingest_seq"], rec["kind"] == "ws_close"]  # 关闭之后的迟到帧不延长寿命
    lanes = []
    for seq, c, markets in opened:
        free = [lane for lane in lanes if lane["markets"] == markets and lane["end"] < seq]
        if free:
            lane = max(free, key=lambda x: x["end"])
        else:
            lanes.append(lane := {"markets": markets, "connections": set()})
        lane["connections"].add(c)
        lane["end"] = ends[c][0]
    return [(lane["markets"], lane["connections"]) for lane in lanes]


def _damage_window(damage: dict, source, start: int, end: int) -> tuple[int, int]:
    """损坏段之后、下一条已封记录之前的时段同样没有证据，一并算入。范围未知时取整个报告时段。"""
    if damage["start_ns"] is None:
        return start, end
    after = (r["received_at_ns"] for r in source() if (r.get("received_at_ns") or 0) > damage["end_ns"])
    return damage["start_ns"], min(after, default=end)


def quality_report(records, plan: dict, damages: list[dict] = ()) -> dict:
    """plan: {"start_ns", "end_ns", "markets": {名称: [[开始, 结束], …]}, "maintenance": [[开始, 结束], …]}。

    计划开盘时段来自目录与日历，不从收到的数据推断；从未订阅的计划市场全程记为缺口。
    """
    source, start, end = ordered(records), plan["start_ns"], plan["end_ns"]
    if not start < end:
        raise ValueError("报告时段为空")
    layers = {m: [] for m in plan["markets"]}
    for markets, connections in _lanes(source):
        wanted = [m for m in markets if m in layers]
        if not wanted:
            continue
        spans, _ = rebuild(lambda c=connections: (r for r in source() if r.get("connection_instance_id") in c), list(markets), start, end)
        for m in wanted:
            layers[m].append([{k: s[k] for k in ("start_ns", "end_ns", "state", "cause", "evidence_ref")} for s in spans if s["market"] == m and s["start_ns"] < s["end_ns"]])
    windows = [(d["name"], *_damage_window(d, source, start, end)) for d in damages]

    result, totals = {}, dict.fromkeys(STATES, 0)
    for m, opened in sorted(plan["markets"].items()):
        spans = _best(layers[m], start, end) if layers[m] else [_span(start, end, "gap", "never_subscribed", "plan")]
        for name, a, b in windows:
            spans = _overlay(spans, a, b, lambda s, n=name: {} if s["state"] == "not_open" else {"state": "gap", "cause": "damaged_segment", "evidence_ref": f"damaged:{n}"})
        for a, b in plan.get("maintenance", []):
            spans = _overlay(spans, a, b, lambda s: {"state": "maintenance", "cause": "scheduled", "evidence_ref": "plan"})
        at = start
        opened = sorted((max(a, start), min(b, end)) for a, b in opened if a < end and b > start)  # 早于或晚于报告时段的部分不计
        for a, b in [*opened, (end, end)]:
            if a < at:
                raise ValueError(f"{m} 的开盘时段相互重叠")
            spans = _overlay(spans, at, a, lambda s: {"state": "not_open", "cause": "outside_schedule", "evidence_ref": "plan"})
            at = max(at, b)
        spans = _joined(spans)
        time = dict.fromkeys(STATES, 0)
        lost = {}
        for s in spans:
            length = s["end_ns"] - s["start_ns"]
            time[s["state"]] += length
            if s["state"] in ("gap", "resync"):
                cause = s["cause"] if s["cause"] in KNOWN_CAUSES else "unknown"
                lost[cause] = lost.get(cause, 0) + length
        if sum(time.values()) != end - start or any(a["end_ns"] != b["start_ns"] for a, b in zip(spans, spans[1:])):
            raise AssertionError(f"{m} 的区间不守恒")
        for k in STATES:
            totals[k] += time[k]
        result[m] = {**_summary(time, lost), "intervals": spans}
    lost = {}
    for r in result.values():
        for k, v in r["lost_ns"].items():
            lost[k] = lost.get(k, 0) + v
    report = {"start_ns": start, "end_ns": end, "total": _summary(totals, lost), "markets": result}
    return {**report, "report_sha256": digest(report)}


def _summary(time: dict, lost: dict) -> dict:
    expected = time["valid"] + time["gap"] + time["resync"]
    return {
        "time_ns": time,
        "lost_ns": dict(sorted(lost.items())),
        "expected_ns": expected,
        "unknown_gap_ns": lost.get("unknown", 0),
        "unproven_tail_ns": lost.get("unproven_tail", 0),
        "coverage_ppm": time["valid"] * 1_000_000 // expected if expected else None,  # 向下取整，不高估
    }
