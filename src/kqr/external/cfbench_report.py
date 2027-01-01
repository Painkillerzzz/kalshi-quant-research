"""结算指数实测报告：python -m kqr.external.cfbench_report --data-dir <目录> [--against <5Hz 目录>] [--from <起> --to <止> [--lane <路>]...]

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

from kqr.core.canonical import FIXED, loads, utc_ns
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
    unreadable: tuple[bool, bool]  # 上述两种均值是否附带了却读不出
    averaged: bool  # 是否来自每条都附带均值的频道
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
                tuple(x is not None and a is None for x, a in zip(given, averages, strict=True)), msg["type"] == CHANNEL, tuple(sorted(set(data) - {"type", "id", "time", "value"})))  # fmt: skip


def read(root: Path) -> Iterator[tuple[str, object]]:
    """依次产出 ("open" / "close" / "backlog" / "storage", 记录)、("frame", 连接)、("channel", 频道)、("tick", Tick)、("seq", (连接, 序号))、("unreadable", 记录) 与 ("unusable_time", 记录)。"""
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
                yield "channel", msg["type"]
                x = _tick(r, msg)
                yield ("tick", x) if _plausible(x) else ("unusable_time", r)
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            yield "unreadable", r


def _one_channel(root: Path, wanted: str | None = None, *, required: bool = False) -> Iterator[tuple[str, object]]:
    """两种频道混在一个目录时拒绝：5Hz 的值会补上标准频道缺的秒，或与它冲突，覆盖与均值的结论都不可信。

    值读不出或时间不可信的推送也算。给出 wanted 时只许有该频道的推送，required 时还须至少有一条。
    """
    first = None
    for kind, x in read(root):
        if kind != "channel":
            yield kind, x
            continue
        first = first or x
        if x != first:
            raise StoreFailed(f"{root} 里有两种频道的推送，须分目录录制，用 --against 对照")
        if wanted and x != wanted:
            raise StoreFailed(f"{root} 里是 {x} 的推送，此处须为 {wanted}")
    if required and not first:
        raise StoreFailed(f"{root} 里没有 {wanted} 的推送，无从对照")


class _Backlogs:
    """按归属（同一连接或同一次运行）配对积压的开始与结束记录。只剩一半的单列，不与别的一次相抵：另一半多半在损坏段里。"""

    def __init__(self):
        self.open, self.pairs, self.unpaired = {}, [], 0

    def add(self, owner: str, record: dict) -> None:
        if record["state"] == "started":
            self.unpaired += owner in self.open
            self.open[owner] = record
        elif owner not in self.open:
            self.unpaired += 1
        elif record["state"] == "ended":  # 断线时记的 lost 不是读完，留作未完成
            self.pairs.append((self.open.pop(owner), record))

    @property
    def total(self) -> int:
        return len(self.pairs) + len(self.open) + self.unpaired


class _Lane:
    """一路订阅跨连接的连续性。断口为上一个连接最后一个点到下一个连接第一个点的本机时间差。"""

    def __init__(self):
        self.connections, self.closed, self.times, self.breaks = 0, Counter(), set(), []  # times 为源时间的毫秒
        self.received, self.kept, self.counted, self.longest = 0, 0, 0, None
        self.backlogs, self.last = _Backlogs(), None  # last 为 (连接, 收到时刻)

    def tick(self, x: Tick) -> None:
        self.times.add(x.source_ms)
        if self.last and self.last[0] != x.connection:
            self.breaks.append((x.received_at_ns - self.last[1]) // 10**6)
        self.last = x.connection, x.received_at_ns

    def close(self, record: dict, kept: int) -> None:
        self.closed[record["reason"]] += 1
        if "frames" in record:
            self.received, self.kept, self.counted = self.received + record["frames"], self.kept + kept, self.counted + 1
            self.longest = max(self.longest or 0, record["longest_block_ms"])

    def summary(self) -> dict:
        waits = [(b["received_at_ns"] - a["received_at_ns"]) // 10**6 for a, b in self.backlogs.pairs]  # 断线或进程中断时没有读完的算未完成，不计时长
        breaks, backlogs = ([x for x in lasted if x >= 0] for lasted in (self.breaks, waits))  # 负值说明本机时钟回拨过，时长不可信
        return {
            "connections": self.connections, "closed": dict(sorted(self.closed.items())), "missing_seconds": sum(g["seconds"] for g in _gaps({t // SECOND_MS for t in self.times})), "breaks": len(self.breaks), "break_ms": _spread(breaks),
            "frames_received": self.received, "frames_kept": self.kept, "connections_uncounted": self.connections - self.counted, "longest_block_ms": self.longest,
            "backlogs": self.backlogs.total, "backlogs_unfinished": len(self.backlogs.open), "backlogs_unpaired": self.backlogs.unpaired, "backlog_ms": _spread(backlogs),
            "clock_set_back": len(self.breaks) - len(breaks) + len(waits) - len(backlogs),
        }  # fmt: skip


def _spread(values: list[int]) -> dict:
    values.sort()
    pick = {f"p{q}": values[min(len(values) - 1, len(values) * q // 100)] for q in (50, 95, 99)} if values else {}
    return pick | ({"max": values[-1]} if values else {})


def _gaps(seconds: set[int]) -> list[dict]:
    ordered = sorted(seconds)
    return [{"from_s": a + 1, "seconds": b - a - 1} for a, b in zip(ordered, ordered[1:]) if b - a > 1]


def _windows(values: dict[int, set[Fraction]], averages: dict[int, set[Average]], unreadable: set[int], due: range, unit: str, protocol: str) -> dict:
    """核对交易所给出的 60 秒均值，键为窗口终点。每个均值恰好一种结论，其和等于总数。

    先看它自报的窗口是否就是约定的那一个，再用该窗口所需的 60 个逐秒值复算；价格不变时错位的窗口也会算出同样的均值，不能只看数值。
    due 为应当有均值的时点。应有数为读到的、读不出的与缺失的之和，各路按同一时点合并。checkable 为有了结论的个数，即相符、不符与两可之和。
    close_inclusive 与 close_exclusive 是收盘秒含或不含时各自相符的个数，不问自报的窗口，只作诊断。bounds 为自报起止相对终点的毫秒数。
    """
    bad = unreadable - averages.keys()
    absent = len(set(due) - averages.keys() - bad)
    out = {unit: len(averages), "expected": len(averages) + len(bad) + absent, "missing": absent, "unreadable": len(bad)} | dict.fromkeys(VERDICTS, 0) | {"close_inclusive": 0, "close_exclusive": 0}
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
    return out | {"checkable": out["confirmed"] + out["different"] + out["indistinct"], "bounds": {f"{a}..{b}": n for (a, b), n in sorted(bounds.items())}}


def _storage(events: list[dict]) -> dict:
    """接收停顿与写盘积压。积压时长取自结束记录里最久的一条；没有结束的计入未完成。"""
    stalls = [e["lasted_ms"] for e in events if e["event"] == "receive_stalled"]
    backlogs = _Backlogs()
    for e in events:
        if e["event"] == "write_backlog":
            backlogs.add(e["recorder_instance_id"], e)
    late = [e["late_ms"] for e in events if e["event"] == "write_backlog" and e["state"] == "ended"]
    return {
        "receive_stalls": len(stalls), "receive_stall_ms": _spread(stalls),
        "write_backlogs": backlogs.total, "write_backlogs_unfinished": len(backlogs.open), "write_backlogs_unpaired": backlogs.unpaired, "write_late_ms": _spread(late),
    }  # fmt: skip


def _planned(start: int, end: int, values: dict, quarters: tuple, minutes: tuple, lanes: dict[str, _Lane], expected: list[str] | None) -> dict:
    """按计划的 [起, 止) 计数，首末推送之外的静默也算缺。窗口前一分钟的值只用来复算首个均值。

    缺秒看那一秒内有没有推送，缺点看恰在整秒的那一点有没有：均值只能用后者复算，推送都偏离整秒时秒不缺而点全缺。
    short 列出有缺的项，含计划内各路自身的缺失：各路合并后齐全，不代表每一路都齐全。为空只说明本窗口的点与均值没有问题，延迟、断线、积压与损坏段另看。
    """
    first, last = start // SECOND_MS, end // SECOND_MS

    def absent(times) -> tuple[list[dict], dict]:
        inside = {t for t in times if start <= t < end}
        gaps = _gaps({t // SECOND_MS for t in inside} | {first - 1, last})
        return gaps, {"missing_seconds": sum(g["seconds"] for g in gaps), "missing_points": last - first - sum(t % SECOND_MS == 0 for t in inside)}

    gaps, missing = absent(values)
    seen = {name: lane.times for name, lane in lanes.items()}
    averages = {}
    for name, (found, bad), step, unit, protocol in (("quarter_average", quarters, QUARTER_MS, "quarters", "close_inclusive"), ("trailing_average", minutes, MINUTE_MS, "minutes", "close_exclusive")):
        due = range(-(-start // step) * step, end, step)
        averages[name] = _windows(values, {t: x for t, x in found.items() if start <= t < end}, {t for t in bad if start <= t < end}, due, unit, protocol)
    named = {name: absent(seen.get(name, ()))[1] for name in sorted({*seen, *(expected or ())})}
    conflicts = sum(len(v) > 1 for t, v in values.items() if start <= t < end)
    off_grid = sum(start <= t < end and t % SECOND_MS != 0 for t in values)
    strays = [name for name in named if name not in expected] if expected else []
    short = {
        "missing_points": missing["missing_points"], "off_grid": off_grid, "conflicts": conflicts, "lanes_not_given": not expected,
        "lanes": any(x["missing_points"] for name, x in named.items() if name not in strays), "lanes_unexpected": strays,
    } | {name: x["expected"] - x["confirmed"] - x["indistinct"] for name, x in averages.items()}  # fmt: skip
    return {
        "from_ms": start, "to_ms": end, "seconds": last - first, **missing, "gaps": gaps[:MAX_GAPS], "off_grid": off_grid, "conflicts": conflicts,
        "lanes_expected": expected, "lanes_unexpected": strays, "lanes": named, "short": [name for name, x in short.items() if x],
    } | averages  # fmt: skip


def report(root: Path, against: Path | None = None, window: tuple[int, int] | None = None, expected: list[str] | None = None) -> dict:
    """window 为计划的 [起, 止) 毫秒，只用于每秒一条的标准频道；expected 为计划内应有的各路。"""
    opened, last_seq, values = {}, {}, {}
    quarters, minutes = ({}, set()), ({}, set())  # 整刻钟与逐分钟的均值：(时点 → 读到的, 读不出的时点)
    averaged = set()  # 附带均值的频道有推送的时点
    storage = []
    lanes, lane_of, frames = {}, {}, Counter()  # 各路；连接 → 所属的路；连接 → 留存帧数
    decimals, extra, local, exchange = Counter(), Counter(), {}, []  # local 按源时间的小时分组
    n = Counter(ticks=0, off_grid=0, replayed_after_open=0, unreadable=0, unreadable_averages=0, stray_averages=0, unusable_times=0, seq_gaps=0)
    for kind, x in _one_channel(root, CHANNEL if against or window else None, required=against is not None):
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
            lanes.setdefault(x["subscription_id"], _Lane()).backlogs.add(x["connection_instance_id"], x)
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
            if not x.averaged:
                n["stray_averages"] += sum(x.unreadable) + (x.quarter is not None) + (x.trailing is not None)
                continue
            n["unreadable_averages"] += sum(x.unreadable)
            averaged.add(x.source_ms)
            for step, (found, bad), average, broken in zip((QUARTER_MS, MINUTE_MS), (quarters, minutes), (x.quarter, x.trailing), x.unreadable, strict=True):
                if x.source_ms % step == 0:
                    if average:
                        found.setdefault(x.source_ms, set()).add(average)
                    if broken:
                        bad.add(x.source_ms)
    due = lambda step: range(-(-min(averaged) // step) * step, max(averaged) + 1, step) if averaged else range(0)  # noqa: E731  首末之间的每个时点，含其间没有推送的
    gaps = _gaps({t // SECOND_MS for t in values})
    out = {
        "connections": len(opened), **n, "distinct_times": len(values), "conflicts": sum(len(v) > 1 for v in values.values()),
        "first_ms": min(values, default=None), "last_ms": max(values, default=None), "missing_seconds": sum(g["seconds"] for g in gaps), "gaps": gaps[:MAX_GAPS],
        "decimals": dict(sorted(decimals.items())), "extra_fields": dict(sorted(extra.items())),
        "source_to_exchange_ms": _spread(exchange), "source_to_local_ms": _spread([x for hour in local.values() for x in hour]),
        "source_to_local_ms_by_hour": {f"{datetime.fromtimestamp(h * 3600, UTC):%Y-%m-%dT%H:%M:%SZ}": _spread(x) for h, x in sorted(local.items())},
        "quarter_average": _windows(values, *quarters, due(QUARTER_MS), "quarters", "close_inclusive"), "trailing_average": _windows(values, *minutes, due(MINUTE_MS), "minutes", "close_exclusive"), "lanes": {name: lane.summary() for name, lane in sorted(lanes.items())},
        "storage": _storage(storage), "damaged_segments": len(SegmentReader(root).damaged_spans()),
    }  # fmt: skip
    if window:
        out["planned"] = _planned(*window, values, quarters, minutes, lanes, expected)
    if against:
        fast = {}
        for kind, x in _one_channel(against, CHANNEL_5HZ, required=True):
            if kind == "tick":
                fast.setdefault(x.source_ms, set()).add(Fraction(x.value))
        common = values.keys() & fast.keys()
        out["against"] = {"common_times": len(common), "equal": sum(values[t] == fast[t] for t in common)}
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="结算指数实测报告，不含数值")
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--against", type=Path, help="5Hz 频道的目录，核对同一时刻的值是否一致；--data-dir 须为标准频道")
    p.add_argument("--from", dest="start", metavar="UTC", help="计划开始的时刻，整秒，例如 2027-01-01T10:04:00Z；与 --to 同时给出")
    p.add_argument("--to", dest="end", metavar="UTC", help="计划结束的时刻，不含")
    p.add_argument("--lane", action="append", help="计划内应有的一路，例如 BRTI#a，可重复；从未出现的按全缺计")
    a = p.parse_args(argv)
    if (a.start is None) != (a.end is None):
        p.error("--from 与 --to 须同时给出")
    if a.lane and a.start is None:
        p.error("--lane 须与 --from、--to 一起给出")
    window = None
    if a.start is not None:
        try:
            start, end = utc_ns(a.start), utc_ns(a.end)
        except ValueError:
            p.error("--from 与 --to 须为 UTC 时刻")
        if start >= end or start % 10**9 or end % 10**9:
            p.error("--from 须早于 --to，且都为整秒")
        window = start // 10**6, end // 10**6
    try:
        print(json.dumps(report(a.data_dir, a.against, window, a.lane), ensure_ascii=False, indent=1))
    except StoreFailed as e:
        print(f"无法生成：{e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
