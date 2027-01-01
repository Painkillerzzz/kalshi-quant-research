"""质量报告。每个市场的计划时段被切成互斥且完备的区间，纳秒数严格守恒。"""

from bisect import bisect_left
from dataclasses import dataclass, field

from kqr.core.canonical import digest
from kqr.standard.continuity import FOREVER, HOUR_NS, LATE_MS, Continuity, FrameVerdicts, arrival, join_span, judge_frames, ordered, touching, whole
from kqr.standard.spot import SpotProbe, spot_checks

STATES = ("valid", "gap", "resync", "maintenance", "not_open")
# 能说明原因的失效。不在此列的一律计为未知缺口。
KNOWN_CAUSES = {
    "not_connected", "never_subscribed", "recorder_killed", "connection_closed", "sequence_gap", "sequence_conflict", "missing_seq",
    "unreadable_frame", "resubscribed", "server_error_10", "server_error_25", "unsubscribed", "ack_conflict", "inconsistent_book",
    "close_unproven", "awaiting_snapshot", "damaged_segment", "unproven_tail", "snapshot_mismatch", "empty_unexplained",
    "received_late", "receive_stalled", "receive_paused", "write_backlog_open", "clock_went_back", "received_untimed",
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


def _stale(spans: list[dict], late: list[list], cause: str) -> list[dict]:
    """有效区间中，没有及时收到的部分改记缺口。两者都按时间排列，一遍走完。"""
    out, i = [], 0
    for s in spans:
        if s["state"] != "valid":
            out.append(s)
            continue
        at, end = s["start_ns"], s["end_ns"]
        while i < len(late) and late[i][1] <= at:
            i += 1
        k = i
        while k < len(late) and late[k][0] < end:
            a, b = max(at, late[k][0]), min(end, late[k][1])
            if at < a:
                out.append({**s, "start_ns": at, "end_ns": a})
            out.append({**s, "start_ns": a, "end_ns": b, "state": "gap", "cause": cause, "evidence_ref": late[k][2]})
            at, k = b, k + 1
        if at < end:
            out.append({**s, "start_ns": at})
    return out


def timely(spans: list[dict], market: str, c: Continuity, halts: list[tuple]) -> list[dict]:
    """一路中一个市场的区间，扣除没有及时收到的时段。质量报告与盘口库的认证共用，须在 finish 之后调用。

    扣除前后的差别只在本机何时收到：序号连续的部分，交易所当时的深度仍然可知。
    """
    for late, cause in ((c.paused, "receive_paused"), (c.markets[market].late, "received_late"), (c.markets[market].unproven, "received_untimed")):
        spans = _stale(spans, late, cause)
    for cause, a, b, ref in halts:
        spans = _overlay(spans, a, b, lambda s, x={"state": "gap", "cause": cause, "evidence_ref": ref}: x if s["state"] == "valid" else {})
    return spans


def interruptions(others) -> list[tuple]:
    """录制进程自己记下的接收循环停顿，与没有结束的写盘积压：(原因, 起, 止, 证据)。对同一进程的各路都成立。

    停顿不超过迟到门槛的不算。积压最终追上的，收到时刻仍然准确；没有等到结束的，说明进程在积压中中断，
    自最早一条未落盘的记录起，到下一个录制进程开始写入为止，其后各路本来就要等新快照；没有下一个的，没有终点。
    """
    out, pending = [], {}  # 录制实例 → (起, 证据)

    def unfinished(until, *still):
        for k in [k for k in pending if k not in still]:
            out.append(("write_backlog_open", pending[k][0], until, pending.pop(k)[1]))

    for r in others:
        at = arrival(r)
        instance = r.get("recorder_instance_id")
        if at is None or instance is None:
            continue
        unfinished(at, instance)
        if r["kind"] != "storage_event":
            continue
        if r["event"] == "receive_stalled":
            if r["lasted_ms"] >= LATE_MS:
                out.append(("receive_stalled", at - r["lasted_ms"] * 10**6 - 250 * 10**6, at, r["raw_ref"]))  # 按节拍测得，至多少计 0.25 秒
        elif r["event"] == "write_backlog":
            if r["state"] == "started":
                pending[instance] = at - r["late_ms"] * 10**6, r["raw_ref"]
            else:
                pending.pop(instance, None)
    unfinished(FOREVER)
    return [x for x in out if x[1] < x[2]]


def _prompt(rec: dict) -> bool:
    """取时刻与写入之间没有等待，因此读数应随采集次序不减：推送连接的全部记录，录制进程自己的告警，以及目录查询与盘口抽检的失败。"""
    return rec["kind"].startswith("ws_") or rec["kind"] == "storage_event" or rec.get("event") in ("discovery_failed", "spot_check_failed")


@dataclass
class Setbacks:
    """本机时钟回拨的时段，由记录的读数与采集次序看出。任何记录的读数都不晚于它写入的时刻，因此都抬高“此前最高读数”；
    而低于它即说明回拨的有两种：在录制的事件循环里取时刻并随即写入的记录（见 _prompt）；同一条记录中先取的请求时刻高于后取的收到时刻。
    REST 页先取时刻、后写入，单凭收到时刻低于别的记录不能说明什么。

    回拨的时段为 [最低读数, 此前最高读数]，这段读数出现过两次，分不清先后；真实的迟到也可能少计，至多少计回拨的幅度。
    少计之后仍在门槛之内的，其变化时刻必不早于最低读数减去门槛，因此不可用的时段再往前放宽一个门槛。
    """

    low: tuple | None = None  # 即时写入的记录中的 (最低读数, 采集序号, 引用)
    high: int | None = None
    spans: list = field(default_factory=list)  # [最低, 此前最高, 采集序号, 引用]，按时间排列，互不相交

    def saw(self, rec: dict) -> None:
        at = arrival(rec)
        if at is None:
            return
        if whole(asked := rec.get("requested_at_ns")):
            if at < asked:
                self._add((at, rec["ingest_seq"], rec["raw_ref"]), asked)
            self.high = asked if self.high is None else max(self.high, asked)
        if _prompt(rec):
            here = at, rec["ingest_seq"], rec["raw_ref"]
            if self.low is None or at < self.low[0]:
                self.low = here
            if self.high is not None and at < self.high:
                self._add(here, self.high)
        self.high = at if self.high is None else max(self.high, at)

    def then(self, later: "Setbacks") -> None:
        """接上其后一段记录的汇总，结果与逐条看过相同。"""
        if later.high is None:
            return
        if self.high is not None and later.low is not None and later.low[0] < self.high:
            self._add(later.low, self.high)
        for low, high, seq, ref in later.spans:
            self._add((low, seq, ref), high)
        self.low = min((x for x in (self.low, later.low) if x is not None), default=None)
        self.high = later.high if self.high is None else max(self.high, later.high)

    def _add(self, here: tuple, high: int) -> None:
        """按实际区间求并集，与加入的次序无关。证据取并集中读数最低的一条，相同时取最先采集的。"""
        i, j = touching(self.spans, here[0], high)
        for low, top, seq, ref in self.spans[i:j]:
            here, high = min(here, (low, seq, ref)), max(high, top)
        self.spans[i:j] = [[here[0], high, *here[1:]]]

    def halts(self) -> list[tuple]:
        return [("clock_went_back", low - LATE_MS * 10**6, high, ref) for low, high, _, ref in self.spans]


def _percentiles(seen: dict) -> dict:
    """{晚到的毫秒数: 增量数} → 分位数，按最近秩取实际出现过的值。没有交易所时刻的单独计数。"""
    timed = sorted((ms, n) for ms, n in seen.items() if type(ms) is int)
    total = sum(n for _, n in timed)
    out = {"deltas": total + seen.get(None, 0), "untimed": seen.get(None, 0), "unverified": seen.get("unverified", 0), "rejected": seen.get("rejected", 0), "p50_ms": None, "p95_ms": None, "p99_ms": None, "max_ms": timed[-1][0] if timed else None}
    for q in (50, 95, 99):
        count = 0
        for ms, n in timed:
            count += n
            if count * 100 >= total * q:
                out[f"p{q}_ms"] = ms
                break
    return out | {"over_5s": sum(n for ms, n in timed if ms > LATE_MS)}


def _same_subscription(a: dict, b: dict) -> bool:
    """后开的连接是否取代先开的。都声明了 subscription_id 时以它为准；有一方未声明则无法判定，市场有交集就按取代处理。"""
    if a["id"] is not None and b["id"] is not None:
        return a["id"] == b["id"]
    return not a["markets"].isdisjoint(b["markets"])


class Connections:
    """按次序送入连接的打开与帧的到达，得到取代关系，以及被取代之后仍到达的帧数。"""

    def __init__(self):
        self._opened, self._live = {}, {}

    def opened(self, rec: dict) -> None:
        c = rec.get("connection_instance_id")
        new = {"connection": c, "id": rec.get("subscription_id"), "markets": frozenset(rec["subscription"]["market_tickers"]), "superseded_by": None, "late_frames": 0}
        for name, old in list(self._live.items()):
            if _same_subscription(old, new):
                old["superseded_by"] = c
                del self._live[name]
        self._opened[c] = self._live[c] = new

    def arrived(self, connection, count: int = 1) -> None:
        if connection in self._opened and connection not in self._live:
            self._opened[connection]["late_frames"] += count

    def listed(self) -> list[dict]:
        return list(self._opened.values())


def _survey(source, damages: list[dict], start: int, end: int) -> tuple[list[dict], list[tuple], Setbacks]:
    """一次读完：按打开顺序列出连接、其声明的逻辑订阅、被取代之后仍在报告时段内到达的帧数，每个损坏段的影响范围，以及时钟回拨。

    损坏段之后、下一条已封记录之前的时段同样没有证据，一并算入。范围未知时取整个报告时段。
    """
    connections, clock = Connections(), Setbacks()
    ends = sorted(d["end_ns"] for d in damages if d["start_ns"] is not None)
    following = [end] * len(ends)  # 每条记录只归入最近的一个损坏段，最后再向前取最小，因此不随损坏段数变慢
    for rec in source():
        clock.saw(rec)
        at = rec.get("received_at_ns") or 0
        if (i := bisect_left(ends, at) - 1) >= 0 and at < following[i]:
            following[i] = at
        if rec["kind"] == "ws_open":
            connections.opened(rec)
        elif rec["kind"] == "ws_frame" and start <= at < end:
            connections.arrived(rec.get("connection_instance_id"))
    windows = [(d["name"], start, end) if d["start_ns"] is None else (d["name"], d["start_ns"], min(following[bisect_left(ends, d["end_ns"]) :])) for d in damages]
    return connections.listed(), windows, clock


class _Lane:
    """一个逻辑订阅的重算。各路状态互不相通，因此可以在同一遍读取中一起推进。"""

    def __init__(self, name: str | None, markets: frozenset, planned, spots: dict, verdicts: FrameVerdicts, start: int, end: int):
        self.name = name  # 逻辑订阅标识
        self.wanted = [m for m in sorted(markets) if m in planned]
        self.state = Continuity(sorted(markets), start, verdicts.rejected, end)
        self.probe = SpotProbe({m: spots[m] for m in self.wanted if m in spots})

    def feed(self, rec: dict) -> None:
        self.probe.before(rec, self.state)
        self.state.feed(rec)
        self.probe.after(self.state)


def _replay(source, connections: list[dict], planned, spots: dict, verdicts: FrameVerdicts, start: int, end: int, mine: set | None = None) -> list[_Lane | None]:
    """一遍读取，把每条记录交给它所属的一路。被别路的连接取代时，在该时刻插入取代标记，其后旧连接的帧即被隔离。

    mine 给出时只推进含有这些连接的各路，其余在结果中为 None。source 须含这些连接的全部记录，以及所有连接的打开。
    """
    lanes, members, marks = {}, {}, {}
    for c in connections:
        key = c["id"], c["markets"]
        if key not in lanes:
            lanes[key] = _Lane(c["id"], c["markets"], planned, spots, verdicts, start, end)
        members[c["connection"]] = lanes[key]
    for c in connections:
        if (new := c["superseded_by"]) and members[new] is not members[c["connection"]]:
            marks.setdefault(new, []).append(c["connection"])
    for rec in source():
        if rec["raw_ref"] in verdicts.duplicates:
            continue
        c = rec.get("connection_instance_id")
        if rec["kind"] == "ws_open":
            for old in marks.get(c, []):
                members[old].feed({**rec, "kind": "ws_superseded", "connection_instance_id": old})
        if c in members and members[c].wanted and (mine is None or c in mine):
            members[c].feed(rec)
    active = set(members if mine is None else mine)
    ours = {id(lane) for c, lane in members.items() if c in active}
    return [x if id(x) in ours else None for x in lanes.values() if x.wanted]


def _by_hour(anomalies: list[tuple], start: int, end: int) -> dict:
    """市场 → 按小时的重复与冲突帧数，只列非零的小时。缺少市场名与空市场名都归入空串。"""
    out = {}
    for market, at, kind in anomalies:
        if start <= at < end:
            row = out.setdefault(market or "", {}).setdefault(at // HOUR_NS * HOUR_NS, {"duplicates": 0, "conflicts": 0})
            row[kind] += 1
    return {m: [{"hour_ns": h, **n} for h, n in sorted(hours.items())] for m, hours in out.items()}


def quality_report(records, plan: dict, damages: list[dict] = (), verdicts: FrameVerdicts | None = None, others=None, scan=None) -> dict:
    """plan: {"start_ns", "end_ns", "markets": {名称: [[开始, 结束], …]}, "maintenance": [[开始, 结束], …]}。

    计划开盘时段来自目录与日历，不从收到的数据推断；从未订阅的计划市场全程记为缺口。
    verdicts 为同一批记录已有的帧判定。读取次数固定，不随订阅数、损坏段数增长。
    others 给出时，每次调用都产出推送帧以外的全部记录，抽检只读它。
    scan 为 kqr.parallel.Scan，给出时由它读取推送帧，结果相同；此时 verdicts 与 others 必须给出。
    """
    source, start, end = ordered(records), plan["start_ns"], plan["end_ns"]
    if not start < end:
        raise ValueError("报告时段为空")
    layers, delays = {m: [] for m in plan["markets"]}, {m: [] for m in plan["markets"]}
    pauses = []
    verdicts = verdicts or judge_frames(source)
    connections, windows, clock = scan.survey(damages) if scan else _survey(source, damages, start, end)
    anomalies = _by_hour(verdicts.anomalies, start, end)
    # 各项计数一律按收到时刻归入 [start, end)，相邻两份报告不会重复计同一事件
    spots = {m: [s for s in v if start <= s["at"] < end] for m, v in spot_checks((others or source)()).items()}
    outcomes, closes, resumed = {}, [], []
    halts = interruptions((others or source)()) + clock.halts()
    checks, differences = {m: {"requested": 0, "agreed": 0, "differed": 0} for m in layers}, []
    by_connection = {c["connection"]: c for c in connections}
    for lane in scan.replay(connections, layers, spots, verdicts, start, end) if scan else _replay(source, connections, layers, spots, verdicts, start, end):
        wanted, c, probe, spans = lane.wanted, lane.state, lane.probe, {}
        for s in c.finish(end):
            if s["start_ns"] < s["end_ns"]:
                spans.setdefault(s["market"], []).append({k: s[k] for k in ("start_ns", "end_ns", "state", "cause", "evidence_ref")})
        differences += [d for d in c.differences if d["market"] in layers]
        closes += [x for x in c.closes if x["market"] in layers and start <= x["known_at_ns"] < end]
        # 这是对区间的解释而不是计数：只要解释到本时段就列出，获知时刻可能晚于 end
        resumed += [x for x in c.resumptions if x["market"] in layers and x["valid_from_ns"] < end and x["known_at_ns"] >= start]
        for m in wanted:
            # 抽检先逐路排除不可用的时段，再在各路之间选用
            unusable = [(a, b) for _, a, b, *_ in (*windows, *halts)] + [(a, b) for a, b, _ in (*c.paused, *c.markets[m].late, *c.markets[m].unproven)] if m in spots else []
            for s in spots.get(m, []):  # 任一路独立可信的结论即可采用
                outcome = probe.verdict(s, m, c, unusable)
                outcomes[s["ref"]] = min(outcomes.get(s["ref"], outcome), outcome, key=lambda o: ("agreed", "differed", "incomparable").index(o[0]))
        for m in wanted:
            for k in checks[m]:
                checks[m][k] += c.checks[m][k]
        for m in wanted:
            layers[m].append(timely(spans[m], m, c, halts))
            delays[m] += [{"subscription_id": lane.name, "hour_ns": h, **_percentiles(seen)} for h, seen in c.markets[m].delays.items()]
        if stops := [(max(a, start), min(b, end)) for a, b, _ in c.paused if a < end and b > start]:
            pauses.append({"subscription_id": lane.name, "markets": wanted, "pauses": len(stops), "paused_ns": sum(b - a for a, b in stops), "longest_ns": max(b - a for a, b in stops)})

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
        result[m] = {**_summary(time, lost), "snapshot_checks": {"stream": checks[m], "rest": rest}, "frame_anomalies": anomalies.get(m, []), "receive_delay": sorted(delays[m], key=lambda x: (x["hour_ns"], x["subscription_id"] or "")), "intervals": spans}
    lost = {}
    for r in result.values():
        for k, v in r["lost_ns"].items():
            lost[k] = lost.get(k, 0) + v
    late = [
        {"connection": c["connection"], "superseded_by": c["superseded_by"], "late_frames": c["late_frames"],
         "reason": "same_subscription" if None not in (c["id"], by_connection[c["superseded_by"]]["id"]) else "identity_undeclared"}
        for c in connections if c["late_frames"]
    ]  # fmt: skip
    report = {"start_ns": start, "end_ns": end, "late_connections": late, "clock_setbacks": [{"from_ns": a, "to_ns": b, "unusable_from_ns": since, "evidence_ref": ref} for (a, b, _, ref), (_, since, *_) in zip(clock.spans, clock.halts()) if since < end and b > start], "receive_pauses": sorted(pauses, key=lambda x: (x["subscription_id"] or "", x["markets"])), "other_frame_anomalies": {m: v for m, v in anomalies.items() if m not in layers}, "explained_closes": sorted(closes, key=lambda x: (x["known_at_ns"], x["evidence_ref"])), "explained_resumptions": sorted(resumed, key=lambda x: (x["known_at_ns"], x["evidence_ref"])), "snapshot_differences": sorted(differences, key=lambda d: (d["at_ns"], d["evidence_ref"])), "total": _summary(totals, lost), "markets": result}
    if verdicts.unproven:  # 只在有这种转记时出现，没有转记的录制报告不变
        report["unproven_relays"] = dict(sorted(verdicts.unproven.items()))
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
