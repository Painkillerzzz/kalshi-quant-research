"""质量报告。每个市场的计划时段被切成互斥且完备的区间，纳秒数严格守恒。"""

from kqr.core.canonical import digest
from kqr.standard.continuity import ordered, rebuild
from kqr.standard.spot import SpotProbe, spot_checks

STATES = ("valid", "gap", "resync", "maintenance", "not_open")
# 能说明原因的失效。不在此列的一律计为未知缺口。
KNOWN_CAUSES = {
    "not_connected", "never_subscribed", "recorder_killed", "connection_closed", "sequence_gap", "sequence_conflict", "missing_seq",
    "unreadable_frame", "resubscribed", "server_error_10", "server_error_25", "unsubscribed", "ack_conflict", "inconsistent_book",
    "close_unproven", "awaiting_snapshot", "damaged_segment", "unproven_tail", "snapshot_mismatch", "empty_unexplained",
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


def _same_subscription(a: dict, b: dict) -> bool:
    """后开的连接是否取代先开的。都声明了 subscription_id 时以它为准；有一方未声明则无法判定，市场有交集就按取代处理。"""
    if a["id"] is not None and b["id"] is not None:
        return a["id"] == b["id"]
    return not a["markets"].isdisjoint(b["markets"])


def _connections(source, start: int, end: int) -> list[dict]:
    """按打开顺序列出连接、其声明的逻辑订阅，以及被取代之后仍在报告时段内到达的帧数。"""
    opened = {}
    for rec in source():
        c = rec.get("connection_instance_id")
        if rec["kind"] == "ws_open":
            new = {"connection": c, "id": rec.get("subscription_id"), "markets": frozenset(rec["subscription"]["market_tickers"]), "superseded_by": None, "late_frames": 0}
            for old in opened.values():
                if old["superseded_by"] is None and _same_subscription(old, new):
                    old["superseded_by"] = c
            opened[c] = new
        elif rec["kind"] == "ws_frame" and c in opened and opened[c]["superseded_by"] is not None:
            opened[c]["late_frames"] += start <= rec["received_at_ns"] < end
    return list(opened.values())


def _lane_records(source, lane: dict, by_connection: dict):
    """一个逻辑订阅的记录。被别处的连接取代时，在该时刻插入取代标记，其后旧连接的帧即被隔离。"""
    for rec in source():
        c = rec.get("connection_instance_id")
        if c in lane:
            yield rec
        elif rec["kind"] == "ws_open":
            for old in lane:
                if by_connection[old]["superseded_by"] == c:
                    yield {**rec, "kind": "ws_superseded", "connection_instance_id": old}
                    break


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
    connections = _connections(source, start, end)
    windows = [(d["name"], *_damage_window(d, source, start, end)) for d in damages]
    # 各项计数一律按收到时刻归入 [start, end)，相邻两份报告不会重复计同一事件
    spots = {m: [s for s in v if start <= s["at"] < end] for m, v in spot_checks(source()).items()}
    outcomes, closes = {}, []
    checks, differences = {m: {"requested": 0, "agreed": 0, "differed": 0} for m in layers}, []
    by_connection, lanes = {c["connection"]: c for c in connections}, {}
    for c in connections:
        lanes.setdefault((c["id"], c["markets"]), []).append(c["connection"])
    for (_, markets), lane in lanes.items():
        wanted = [m for m in sorted(markets) if m in layers]
        if not wanted:
            continue
        spans, c = rebuild(lambda x=lane: _lane_records(source, x, by_connection), sorted(markets), start, end, probe := SpotProbe({m: spots[m] for m in wanted if m in spots}))
        differences += [d for d in c.differences if d["market"] in layers]
        closes += [x for x in c.closes if x["market"] in layers and start <= x["known_at_ns"] < end]
        for m in wanted:
            for s in spots.get(m, []):  # 任一路独立可信的结论即可采用
                outcome = probe.verdict(s, m, c, [w[1:] for w in windows])
                outcomes[s["ref"]] = min(outcomes.get(s["ref"], outcome), outcome, key=lambda o: ("agreed", "differed", "incomparable").index(o[0]))
        for m in wanted:
            for k in checks[m]:
                checks[m][k] += c.checks[m][k]
        for m in wanted:
            layers[m].append([{k: s[k] for k in ("start_ns", "end_ns", "state", "cause", "evidence_ref")} for s in spans if s["market"] == m and s["start_ns"] < s["end_ns"]])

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
        rest = {"agreed": 0, "differed": 0, "incomparable": 0}
        for s in spots.get(m, []):
            verdict, levels = outcomes.get(s["ref"], ("incomparable", None))
            rest[verdict] += 1
            if verdict == "differed":
                differences.append({"market": m, "source": "rest", "evidence_ref": s["ref"], "at_ns": s["at"], "levels": levels})
        result[m] = {**_summary(time, lost), "snapshot_checks": {"stream": checks[m], "rest": rest}, "intervals": spans}
    lost = {}
    for r in result.values():
        for k, v in r["lost_ns"].items():
            lost[k] = lost.get(k, 0) + v
    late = [
        {"connection": c["connection"], "superseded_by": c["superseded_by"], "late_frames": c["late_frames"],
         "reason": "same_subscription" if None not in (c["id"], by_connection[c["superseded_by"]]["id"]) else "identity_undeclared"}
        for c in connections if c["late_frames"]
    ]  # fmt: skip
    report = {"start_ns": start, "end_ns": end, "late_connections": late, "explained_closes": sorted(closes, key=lambda x: (x["known_at_ns"], x["evidence_ref"])), "snapshot_differences": sorted(differences, key=lambda d: (d["at_ns"], d["evidence_ref"])), "total": _summary(totals, lost), "markets": result}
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
