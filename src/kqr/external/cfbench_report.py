"""结算指数实测报告：python -m kqr.external.cfbench_report --data-dir <目录> [--against <5Hz 目录>]

只读已封段，回答：源时间是否恰在整秒、有几位小数、缺了哪些秒、延迟多大、重连后是否补发，
以及交易所给出的整刻钟均值对应哪种窗口端点。输出只有计数、时间与延迟，不含指数数值。
"""

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

from kqr.core.canonical import FIXED, loads
from kqr.external.cfbench import AHEAD_MS, CHANNEL, CHANNEL_5HZ, INDEX, reading
from kqr.ingest.segments import SegmentReader, StoreFailed
from kqr.standard.continuity import whole

HOUR_MS, QUARTER_MS, MINUTE_MS, SECOND_MS = 3_600_000, 900_000, 60_000, 1000
DAY_MS = 86_400_000
# 两种均值自报的 (起, 止) 相对窗口终点的毫秒数。整刻钟均值含收盘那一条，终点按“不含”应为次一毫秒，而官方示例写成该条的源时间，两种都认
BOUNDS_MS = {"close_inclusive": {(-MINUTE_MS, 1), (-MINUTE_MS, 0)}, "close_exclusive": {(-MINUTE_MS, 0)}}
VERDICTS = ("confirmed", "different", "indistinct", "incomplete", "partial", "conflicting", "window_missing", "window_mismatched")
MAX_GAPS = 200  # 只列前若干段，缺失总秒数不受影响


@dataclass(frozen=True)
class Average:
    value: Fraction
    size: int  # 已计入的秒数
    start_ms: int | None  # 自报的窗口起止，缺失或不是整数时为空
    end_ms: int | None


@dataclass(frozen=True)
class Tick:
    connection: str
    source_ms: int
    value: str  # 上游给出的文本，不转浮点
    exchange_ms: int
    received_at_ns: int
    quarter: Average | None  # 整刻钟前最后一分钟的均值
    trailing: Average | None  # 每条都附带的前 60 秒均值
    bad_averages: int  # 附带了但读不出的均值个数
    extra: tuple[str, ...]  # 上游附加的字段名，例如更正标记


def _average(x) -> Average | None:
    sound = isinstance(x, dict) and isinstance(x.get("value"), str) and FIXED.fullmatch(x["value"]) and whole(x.get("window_size"))
    return Average(Fraction(x["value"]), x["window_size"], *(x.get(k) if whole(x.get(k)) else None for k in ("window_start_ts_ms", "window_end_ts_exclusive"))) if sound else None


def _plausible(x: Tick) -> bool:
    """源时间可信才用来算覆盖、窗口与延迟。以交易所收到的时刻为准，不以本机为准，免得本机时钟回拨时误伤；后者也须与本机相差不到一天。"""
    return abs(x.exchange_ms - x.received_at_ns // 10**6) < DAY_MS and -DAY_MS < x.source_ms - x.exchange_ms <= AHEAD_MS


def _tick(record: dict, msg: dict) -> Tick:
    at, value, data = reading(msg)
    given = [msg["msg"].get(k) for k in ("last_60s_windowed_average_15min", "avg_60s_data")]
    averages = [_average(x) for x in given]
    return Tick(record["connection_instance_id"], at, value, msg["msg"]["received_at"], record["received_at_ns"], *averages,
                sum(x is not None and a is None for x, a in zip(given, averages, strict=True)), tuple(sorted(set(data) - {"type", "id", "time", "value"})))  # fmt: skip


def read(root: Path) -> Iterator[tuple[str, object]]:
    """依次产出 ("open" / "close" / "backlog" / "storage", 记录)、("frame", 连接)、("tick", Tick)、("seq", (连接, 序号))、("unreadable", 记录) 与 ("unusable_time", 记录)。"""
    for r in SegmentReader(root).records():
        if r["kind"] in ("ws_open", "ws_close", "ws_backlog"):
            yield r["kind"].removeprefix("ws_"), r
        if r["kind"] == "storage_event":
            yield "storage", r
        if r["kind"] != "ws_frame":
            continue
        yield "frame", r["connection_instance_id"]
        try:
            msg = loads(r["raw"])
            if whole(msg.get("seq")):
                yield "seq", (r["connection_instance_id"], msg["seq"])
            if msg["type"] in (CHANNEL, CHANNEL_5HZ) and msg["msg"]["index_id"] == INDEX:
                x = _tick(r, msg)
                yield ("tick", x) if _plausible(x) else ("unusable_time", r)
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            yield "unreadable", r


class _Lane:
    """一路订阅跨连接的连续性。断口为上一个连接最后一个点到下一个连接第一个点的本机时间差。"""

    def __init__(self):
        self.connections, self.closed, self.seconds, self.breaks = 0, Counter(), set(), []
        self.received, self.kept, self.counted, self.longest = 0, 0, 0, None
        self.backlogs, self.behind, self.last = [], {}, None  # behind 为连接 → 积压开始时刻；last 为 (连接, 收到时刻)

    def tick(self, x: Tick) -> None:
        self.seconds.add(x.source_ms // SECOND_MS)
        if self.last and self.last[0] != x.connection:
            self.breaks.append((x.received_at_ns - self.last[1]) // 10**6)
        self.last = x.connection, x.received_at_ns

    def close(self, record: dict, kept: int) -> None:
        self.closed[record["reason"]] += 1
        if "frames" in record:
            self.received, self.kept, self.counted = self.received + record["frames"], self.kept + kept, self.counted + 1
            self.longest = max(self.longest or 0, record["longest_block_ms"])

    def backlog(self, record: dict) -> None:
        """只在同一连接内配对。连接断开或进程被杀时没有读完的，留在 behind 里算未完成，不计时长。"""
        connection, at = record["connection_instance_id"], record["received_at_ns"]
        if record["state"] == "started":
            self.behind[connection] = at
        elif record["state"] == "ended" and connection in self.behind:
            self.backlogs.append((at - self.behind.pop(connection)) // 10**6)

    def summary(self) -> dict:
        unfinished = len(self.behind)
        breaks, backlogs = ([x for x in lasted if x >= 0] for lasted in (self.breaks, self.backlogs))  # 负值说明本机时钟回拨过，时长不可信
        return {
            "connections": self.connections, "closed": dict(sorted(self.closed.items())), "missing_seconds": sum(g["seconds"] for g in _gaps(self.seconds)), "breaks": len(self.breaks), "break_ms": _spread(breaks),
            "frames_received": self.received, "frames_kept": self.kept, "connections_uncounted": self.connections - self.counted, "longest_block_ms": self.longest,
            "backlogs": len(self.backlogs) + unfinished, "backlogs_unfinished": unfinished, "backlog_ms": _spread(backlogs),
            "clock_set_back": len(self.breaks) - len(breaks) + len(self.backlogs) - len(backlogs),
        }  # fmt: skip


def _spread(values: list[int]) -> dict:
    values.sort()
    pick = {f"p{q}": values[min(len(values) - 1, len(values) * q // 100)] for q in (50, 95, 99)} if values else {}
    return pick | ({"max": values[-1]} if values else {})


def _gaps(seconds: set[int]) -> list[dict]:
    ordered = sorted(seconds)
    return [{"from_s": a + 1, "seconds": b - a - 1} for a, b in zip(ordered, ordered[1:]) if b - a > 1]


def _windows(values: dict[int, set[Fraction]], averages: dict[int, set[Average]], unit: str, protocol: str) -> dict:
    """核对交易所给出的 60 秒均值，键为窗口终点。每个均值恰好一种结论，其和等于总数。

    先看它自报的窗口是否就是约定的那一个，再用该窗口所需的 60 个逐秒值复算；价格不变时错位的窗口也会算出同样的均值，不能只看数值。
    close_inclusive 与 close_exclusive 是收盘秒含或不含时各自相符的个数，不问自报的窗口，只作诊断。bounds 为自报起止相对终点的毫秒数。
    """
    out = {unit: len(averages)} | dict.fromkeys(VERDICTS, 0) | {"close_inclusive": 0, "close_exclusive": 0}
    bounds = Counter()
    for close, given in averages.items():
        if len(given) > 1:
            out["conflicting"] += 1  # 各路或各次给出的内容不同，无从判断哪个为准
            continue
        x = next(iter(given))
        if x.size != 60:
            out["partial"] += 1
            continue
        same = {}
        for name, first in (("close_inclusive", 0), ("close_exclusive", 1)):
            points = [values.get(close - s * SECOND_MS, set()) for s in range(first, first + 60)]
            same[name] = abs(sum(next(iter(p)) for p in points) / 60 - x.value) <= Fraction(1, 10**8) if all(len(p) == 1 for p in points) else None  # 缺点或有冲突时为空
            out[name] += same[name] is True
        if x.start_ms is None or x.end_ms is None:
            out["window_missing"] += 1
            continue
        bounds[x.start_ms - close, x.end_ms - close] += 1
        if (x.start_ms - close, x.end_ms - close) not in BOUNDS_MS[protocol]:
            out["window_mismatched"] += 1
            continue
        mine, other = same.pop(protocol), *same.values()
        out["incomplete" if mine is None else "different" if not mine else "indistinct" if other else "confirmed"] += 1
    return out | {"bounds": {f"{a}..{b}": n for (a, b), n in sorted(bounds.items())}}


def _storage(events: list[dict]) -> dict:
    """接收停顿与写盘积压。积压时长取自结束记录里最久的一条；没有结束的计入未完成。"""
    stalls = [e["lasted_ms"] for e in events if e["event"] == "receive_stalled"]
    backlogs = [e for e in events if e["event"] == "write_backlog"]
    started, ended = (sum(e["state"] == s for e in backlogs) for s in ("started", "ended"))
    return {
        "receive_stalls": len(stalls), "receive_stall_ms": _spread(stalls),
        "write_backlogs": started, "write_backlogs_unfinished": started - ended, "write_late_ms": _spread([e["late_ms"] for e in backlogs if e["state"] == "ended"]),
    }  # fmt: skip


def report(root: Path, against: Path | None = None) -> dict:
    opened, last_seq, values, averages, trailing = {}, {}, {}, {}, {}
    storage = []
    lanes, lane_of, frames = {}, {}, Counter()  # 各路；连接 → 所属的路；连接 → 留存帧数
    decimals, extra, local, exchange = Counter(), Counter(), {}, []  # local 按源时间的小时分组
    n = Counter(ticks=0, off_grid=0, replayed_after_open=0, unreadable=0, unreadable_averages=0, unusable_times=0, seq_gaps=0)
    for kind, x in read(root):
        if kind == "open":
            opened[x["connection_instance_id"]] = x["received_at_ns"]
            lane = lane_of[x["connection_instance_id"]] = lanes.setdefault(x["subscription_id"], _Lane())
            lane.connections += 1
        elif kind == "frame":
            frames[x] += 1
        elif kind == "close":
            if x["connection_instance_id"] in lane_of:
                lane_of[x["connection_instance_id"]].close(x, frames[x["connection_instance_id"]])
        elif kind == "backlog":
            lanes.setdefault(x["subscription_id"], _Lane()).backlog(x)
        elif kind == "storage":
            storage.append(x)
        elif kind == "unreadable":
            n["unreadable"] += 1
        elif kind == "unusable_time":
            n["unusable_times"] += 1
        elif kind == "seq":
            connection, seq = x
            n["seq_gaps"] += connection in last_seq and seq != last_seq[connection] + 1
            last_seq[connection] = seq
        else:
            n["ticks"] += 1
            if x.connection in lane_of:
                lane_of[x.connection].tick(x)
            if x.source_ms not in values:
                n["off_grid"] += x.source_ms % SECOND_MS != 0
            values.setdefault(x.source_ms, set()).add(Fraction(x.value))  # 按数值比较：100.2 与 100.20 不是冲突
            decimals[str(len(x.value.partition(".")[2]))] += 1
            extra.update(x.extra)
            local.setdefault(x.source_ms // HOUR_MS, []).append(x.received_at_ns // 10**6 - x.source_ms)
            exchange.append(x.exchange_ms - x.source_ms)
            n["replayed_after_open"] += x.source_ms * 10**6 < opened.get(x.connection, 0) - 10**9
            n["unreadable_averages"] += x.bad_averages
            if x.trailing and x.source_ms % MINUTE_MS == 0:
                trailing.setdefault(x.source_ms, set()).add(x.trailing)
            if x.quarter and x.source_ms % QUARTER_MS == 0:
                averages.setdefault(x.source_ms, set()).add(x.quarter)
    gaps = _gaps({t // SECOND_MS for t in values})
    out = {
        "connections": len(opened), **n, "distinct_times": len(values), "conflicts": sum(len(v) > 1 for v in values.values()),
        "first_ms": min(values, default=None), "last_ms": max(values, default=None), "missing_seconds": sum(g["seconds"] for g in gaps), "gaps": gaps[:MAX_GAPS],
        "decimals": dict(sorted(decimals.items())), "extra_fields": dict(sorted(extra.items())),
        "source_to_exchange_ms": _spread(exchange), "source_to_local_ms": _spread([x for hour in local.values() for x in hour]),
        "source_to_local_ms_by_hour": {f"{datetime.fromtimestamp(h * 3600, UTC):%Y-%m-%dT%H:%M:%SZ}": _spread(x) for h, x in sorted(local.items())},
        "quarter_average": _windows(values, averages, "quarters", "close_inclusive"), "trailing_average": _windows(values, trailing, "minutes", "close_exclusive"), "lanes": {name: lane.summary() for name, lane in sorted(lanes.items())},
        "storage": _storage(storage),
    }  # fmt: skip
    if against:
        fast = {}
        for kind, x in read(against):
            if kind == "tick":
                fast.setdefault(x.source_ms, set()).add(Fraction(x.value))
        common = values.keys() & fast.keys()
        out["against"] = {"common_times": len(common), "equal": sum(values[t] == fast[t] for t in common)}
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="结算指数实测报告，不含数值")
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--against", type=Path, help="5Hz 频道的目录，核对同一时刻的值是否一致")
    a = p.parse_args(argv)
    try:
        print(json.dumps(report(a.data_dir, a.against), ensure_ascii=False, indent=1))
    except StoreFailed as e:
        print(f"无法生成：{e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
