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
from fractions import Fraction
from pathlib import Path

from kqr.core.canonical import FIXED, loads
from kqr.external.cfbench import CHANNEL, CHANNEL_5HZ, INDEX
from kqr.ingest.segments import SegmentReader, StoreFailed
from kqr.standard.continuity import whole

QUARTER_MS, MINUTE_MS, SECOND_MS = 900_000, 60_000, 1000
MAX_GAPS = 200  # 只列前若干段，缺失总秒数不受影响


@dataclass(frozen=True)
class Tick:
    connection: str
    source_ms: int
    value: str  # 上游给出的文本，不转浮点
    exchange_ms: int
    received_at_ns: int
    quarter: tuple[str, int] | None  # 整刻钟前最后一分钟的 (均值, 已计入的秒数)
    extra: tuple[str, ...]  # 上游附加的字段名，例如更正标记


def _tick(record: dict, msg: dict) -> Tick:
    body = msg["msg"]
    data = loads(body["data"])
    value, at = data["value"], data["time"]
    value = value if isinstance(value, str) else format(value, "f") if not isinstance(value, bool | int) else str(value)
    if data["id"] != INDEX or not whole(at) or not whole(body["received_at"]) or not FIXED.fullmatch(value):
        raise ValueError
    q = body.get("last_60s_windowed_average_15min")
    if q is not None and not (FIXED.fullmatch(q["value"]) and whole(q["window_size"])):
        raise ValueError
    return Tick(record["connection_instance_id"], at, value, body["received_at"], record["received_at_ns"], (q["value"], q["window_size"]) if q else None,
                tuple(sorted(set(data) - {"type", "id", "time", "value"})))  # fmt: skip


def read(root: Path) -> Iterator[tuple[str, object]]:
    """依次产出 ("open", 记录)、("tick", Tick)、("seq", (连接, 序号)) 与 ("unreadable", 记录)。"""
    for r in SegmentReader(root).records():
        if r["kind"] == "ws_open":
            yield "open", r
        if r["kind"] != "ws_frame":
            continue
        try:
            msg = loads(r["raw"])
            if whole(msg.get("seq")):
                yield "seq", (r["connection_instance_id"], msg["seq"])
            if msg["type"] in (CHANNEL, CHANNEL_5HZ) and msg["msg"]["index_id"] == INDEX:
                yield "tick", _tick(r, msg)
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            yield "unreadable", r


def _spread(values: list[int]) -> dict:
    values.sort()
    pick = {f"p{q}": values[min(len(values) - 1, len(values) * q // 100)] for q in (50, 95, 99)} if values else {}
    return pick | ({"max": values[-1]} if values else {})


def _gaps(seconds: set[int]) -> list[dict]:
    ordered = sorted(seconds)
    return [{"from_s": a + 1, "seconds": b - a - 1} for a, b in zip(ordered, ordered[1:]) if b - a > 1]


def _quarters(values: dict[int, set[str]], averages: dict[int, set[str]]) -> dict:
    """用录到的逐秒值复算整刻钟均值。收盘秒含或不含各算一次；样本不是恰好 60 个或有冲突时算不完整。"""
    out = {"quarters": len(averages), "incomplete": 0, "close_inclusive": 0, "close_exclusive": 0}
    for close, given in averages.items():
        whole_window = [values.get(close - s * SECOND_MS, set()) for s in range(61)]  # 收盘秒在前
        if len(given) != 1 or any(len(v) != 1 for v in whole_window):
            out["incomplete"] += 1
            continue
        samples = [Fraction(next(iter(v))) for v in whole_window]
        target = Fraction(next(iter(given)))
        for name, window in (("close_inclusive", samples[:60]), ("close_exclusive", samples[1:])):
            out[name] += abs(sum(window) / 60 - target) <= Fraction(1, 10**8)
    return out


def report(root: Path, against: Path | None = None) -> dict:
    opened, last_seq, values, averages = {}, {}, {}, {}
    decimals, extra, local, exchange = Counter(), Counter(), [], []
    n = Counter(ticks=0, off_grid=0, replayed_after_open=0, unreadable=0, seq_gaps=0)
    for kind, x in read(root):
        if kind == "open":
            opened[x["connection_instance_id"]] = x["received_at_ns"]
        elif kind == "unreadable":
            n["unreadable"] += 1
        elif kind == "seq":
            connection, seq = x
            n["seq_gaps"] += connection in last_seq and seq != last_seq[connection] + 1
            last_seq[connection] = seq
        else:
            n["ticks"] += 1
            if x.source_ms not in values:
                n["off_grid"] += x.source_ms % SECOND_MS != 0
            values.setdefault(x.source_ms, set()).add(x.value)
            decimals[str(len(x.value.partition(".")[2]))] += 1
            extra.update(x.extra)
            local.append(x.received_at_ns // 10**6 - x.source_ms)
            exchange.append(x.exchange_ms - x.source_ms)
            n["replayed_after_open"] += x.source_ms * 10**6 < opened.get(x.connection, 0) - 10**9
            if x.quarter and x.quarter[1] == 60 and x.source_ms % QUARTER_MS == 0:
                averages.setdefault(x.source_ms, set()).add(x.quarter[0])
    gaps = _gaps({t // SECOND_MS for t in values})
    out = {
        "connections": len(opened), **n, "distinct_times": len(values), "conflicts": sum(len(v) > 1 for v in values.values()),
        "first_ms": min(values, default=None), "last_ms": max(values, default=None), "missing_seconds": sum(g["seconds"] for g in gaps), "gaps": gaps[:MAX_GAPS],
        "decimals": dict(sorted(decimals.items())), "extra_fields": dict(sorted(extra.items())),
        "source_to_exchange_ms": _spread(exchange), "source_to_local_ms": _spread(local), "quarter_average": _quarters(values, averages),
    }  # fmt: skip
    if against:
        fast = {}
        for kind, x in read(against):
            if kind == "tick":
                fast.setdefault(x.source_ms, set()).add(Fraction(x.value))
        common = values.keys() & fast.keys()
        out["against"] = {"common_times": len(common), "equal": sum({Fraction(v) for v in values[t]} == fast[t] for t in common)}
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
