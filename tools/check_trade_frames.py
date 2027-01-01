"""核对真实逐笔帧是否符合逐笔覆盖证明（trade_coverage_as_of）的前提，在录制机器上离线只读运行。输出只有份数、比例、毫秒数与摘要，不含代码、价格、数量或时刻。

用法：python tools/check_trade_frames.py --market-dir <盘口录制> [--segments N]
只读已封段的记录，不需要 pyarrow。--segments 只读最早的 N 段，用于先试；不写则全部。证明由 kqr.book.rebuild 的同一份规则推进，不另写。

覆盖比例的时间轴是成交时刻。观察窗为一路首次连接到最后一条记录的收到时刻，同一市场取各路观察窗的并集；区间先裁到窗内再取并集，没有证明的时间留在分母。
- promised  曾经承诺收全的。
- standing  各段作废或结束时仍成立的，已扣除因迟到而让出的两端；让到一点不剩的整段撤回。
- usable    该时刻之前整 60 秒都在 standing 之内，且没有争议、已撤回或漏收的成交，即可以据此认定有没有成交。
lanes_ppm 按路与市场合计，markets 为任一路可用即可用；worst 为最差的一个市场。一路断开后再未重连的，其后不在它自己的窗内，缺口看录制的覆盖率报告。

退出码：0 序号逐条连续、承诺从未被后到的逐笔推翻，成交时刻的颠倒不超过证明所让出的 1 秒，且每一路都有仍成立的证明；3 有任一项不符或证据不足；1 输入不可用。通过不等于 G2 验收。
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kqr.book.rebuild import BAD_TRADE, DISORDER_MS, book_rows, lane_name, timeline  # noqa: E402
from kqr.core.canonical import ListDigest, digest  # noqa: E402
from kqr.ingest.segments import SegmentReader, StoreFailed  # noqa: E402
from kqr.standard.continuity import judge_frames  # noqa: E402
from kqr.standard.trades import _from_record  # noqa: E402

WINDOW_MS = 60_000
LAGS = ((0, "in_order"), (100, "within_100ms"), (1000, "within_1s"), (5000, "within_5s"))  # 比同一订阅此前最晚的成交早多少


class Heard:
    """见过的成交。编号未必跨市场唯一，只有编号与全部内容都相同才是重发或另一路的同一笔。保留内容本身，不以散列代替。"""

    def __init__(self):
        self.contents: dict[str, tuple] = {}

    def fresh(self, trade_id: str, t: dict) -> bool:
        facts, known = tuple(t[k] for k in sorted(t)), self.contents.get(trade_id, ())
        if facts in known:
            return False
        self.contents[trade_id] = (*known, facts)
        return True

    def disputed(self, t: dict):
        """同编号而内容不同的各笔，给出 (市场, 成交时刻)。t 为任一笔，只用来取字段次序。"""
        market, at = (sorted(t).index(k) for k in ("ticker", "trade_time_ms"))
        return ((x[market], x[at]) for rows in self.contents.values() if len(rows) > 1 for x in rows)


def union(spans) -> list[tuple[int, int]]:
    out = []
    for a, b in sorted(x for x in spans if x[0] < x[1]):
        if out and a <= out[-1][1]:
            out[-1] = out[-1][0], max(out[-1][1], b)
        else:
            out.append((a, b))
    return out


def clipped(spans, windows) -> int:
    """与观察窗相交的总长，重叠只计一次。"""
    windows = union(windows)
    return sum(max(0, min(b, y) - max(a, x)) for a, b in union(spans) for x, y in windows)


def whole_windows(spans, doubts) -> list[tuple[int, int]]:
    """之前整 WINDOW_MS 都在同一段内而不含疑点的时刻。"""
    out = []
    for a, b in union(spans):
        for d in sorted(x for x in doubts if a <= x < b):
            out.append((a + WINDOW_MS, d))
            a = d + 1
        out.append((a + WINDOW_MS, b))
    return union(out)


def coverage(lanes: dict, promised: dict, standing: dict, doubts: dict) -> dict:
    """lanes：路 → (市场, 观察窗)。比例以百万分之一计。"""
    by_market, sums = {}, Counter()
    for lane, (names, window) in lanes.items():
        for m in names:
            rows = [promised.get(lane, []), standing.get(lane, []), whole_windows(standing.get(lane, []), doubts.get(m, ()))]
            for kind, spans in zip(("promised", "standing", "usable"), rows, strict=True):
                sums[kind] += clipped(spans, [window])
                by_market.setdefault(m, {}).setdefault(kind, []).extend(spans)
            sums["whole"] += window[1] - window[0]
            by_market[m].setdefault("windows", []).append(window)
    ppm = lambda part, whole: part * 10**6 // whole if whole else 0  # noqa: E731
    got = [(sum(b - a for a, b in union(x["windows"])), *(clipped(x[k], x["windows"]) for k in ("promised", "standing", "usable"))) for x in by_market.values()]
    whole = sum(x[0] for x in got)
    return {
        "lanes_ppm": {f"{k}_ppm": ppm(sums[k], sums["whole"]) for k in ("promised", "standing", "usable")},
        "markets": {"count": len(got), "observed_ms": whole, **{f"{k}_ppm": ppm(sum(x[i] for x in got), whole) for i, k in enumerate(("promised", "standing", "usable"), 1)},
                    "worst_usable_ppm": min((ppm(x[3], x[0]) for x in got), default=0)},
    }  # fmt: skip


def examine(records) -> dict:
    count, causes, disorder, worst = Counter(), Counter(), Counter(), 0
    lanes, latest, proofs, markets = {}, {}, {}, {}  # 连接 → 路；订阅 → 已见最晚成交时刻；路 → 当前证明；订阅 → 见过的市场
    covers, promised, standing, heard = {}, {}, {}, Heard()  # 路 → (市场, 观察窗)；路 → 说过收全的各段，证明作废后仍算数；路 → 各段最后的证明
    spans, rows, doubts, shape = set(), ListDigest(), {}, None
    source = timeline(records, [])
    withdrawn = judge_frames(source).conflicts

    def watched():
        nonlocal worst, shape
        for r in source():
            count["records"] += 1
            conn = r.get("connection_instance_id")
            if r["kind"] == "ws_open":
                names = frozenset(r["subscription"]["market_tickers"])
                lanes[conn] = lane_name(r.get("subscription_id"), names)
                covers.setdefault(lanes[conn], (names, None))
                count["connections"] += 1
            if (at := r.get("arrived_at_ns")) is not None and (lane := lanes.get(conn)):
                names, seen = covers[lane]
                at //= 10**6
                covers[lane] = names, (min(seen[0], at), max(seen[1], at)) if seen else (at, at)
            try:
                trades = list(_from_record(r)) if r["kind"] == "ws_frame" else []
            except BAD_TRADE:
                count["invalid_trades"] += 1
                trades = []
            for trade_id, t in trades:
                count["trade_frames"] += 1
                fresh, shape = heard.fresh(trade_id, t), t
                sub, ms = (conn, json.loads(r["raw"]).get("sid")), t["trade_time_ms"]
                markets.setdefault(sub, set()).add(t["ticker"])
                if t["is_block_trade"]:
                    count["block_trades"] += 1
                    continue
                back = latest.get(sub, ms) - ms
                worst, latest[sub] = max(worst, back), max(latest.get(sub, ms), ms)
                disorder[next((n for limit, n in LAGS if back <= limit), "later")] += 1
                # 任何一路说过收全，却又来了一笔从未见过的。每笔至多计一次
                broken = fresh and any(a <= ms < b for lane, old in promised.items() if t["ticker"] in covers[lane][0] for a, b in old)
                count["promises_broken"] += broken
                if broken or r["raw_ref"] in withdrawn:
                    doubts.setdefault(t["ticker"], set()).add(ms)
            yield r

    def close(lane):
        if lane in proofs:
            standing.setdefault(lane, []).append(proofs.pop(lane))

    for table, row in book_rows(watched):
        if table != "trade_proofs":
            continue
        rows.add(row)
        lane = row["lane"]
        spans.add(lane)
        if row["cause"] is not None:
            if row["cause"] == "excess_disorder":
                proofs.pop(lane, None)  # 同一段的结论被撤回，不是正常结束
            close(lane)
            causes[row["cause"]] += 1
        else:
            proofs[lane] = row["since_ms"], row["proved_ms"]
            promised[lane] = union([*promised.get(lane, []), proofs[lane]])
    for lane in list(proofs):
        close(lane)
    for market, ms in heard.disputed(shape) if shape else ():
        doubts.setdefault(market, set()).add(ms)
    return {
        **{k: count[k] for k in ("records", "connections", "trade_frames", "block_trades", "invalid_trades", "promises_broken")},
        "lanes": len(spans), "lanes_proven": len(standing), "trade_subscriptions": len(markets), "subscriptions_with_several_markets": sum(len(m) > 1 for m in markets.values()),
        "causes": dict(sorted(causes.items())), "disorder": dict(sorted(disorder.items())), "worst_disorder_ms": worst,
        "disputed_or_missed_moments": sum(len(x) for x in doubts.values()), **coverage(covers, promised, standing, doubts), "proofs": rows.count, "proofs_sha256": rows.hexdigest(),
    }  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--market-dir", type=Path, required=True)
    p.add_argument("--segments", type=int)
    a = p.parse_args(argv)
    try:
        reader = SegmentReader(a.market_dir)
        names, damaged = reader.segments[: a.segments], len(reader.damaged_spans())
        out = examine(lambda: (r for n in names for r in reader.segment(n)))
    except (OSError, ValueError, KeyError, TypeError, StoreFailed) as e:
        print(f"输入不可用: {type(e).__name__}", file=sys.stderr)
        return 1
    out = {"segments": len(names), "segments_sha256": digest(names), "damaged_segments": damaged, "unsealed_segments": reader.unsealed} | out
    broken = sum(out["causes"].get(k, 0) for k in ("sequence_gap", "sequence_conflict", "missing_seq", "invalid_trade", "unreadable_frame", "subscription_changed"))
    out["as_assumed"] = not (damaged or broken or out["promises_broken"] or out["worst_disorder_ms"] > DISORDER_MS or out["invalid_trades"]) and 0 < out["lanes"] == out["lanes_proven"]
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if out["as_assumed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
