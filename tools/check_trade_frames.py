"""核对真实逐笔帧是否符合逐笔覆盖证明（trade_coverage_as_of）的前提，在录制机器上离线只读运行。输出只有份数、比例、毫秒数与摘要，不含代码、价格、数量或时刻。

用法：python tools/check_trade_frames.py --market-dir <盘口录制> [--segments N]
只读已封段的记录，不需要 pyarrow。--segments 只读最早的 N 段，用于先试；不写则全部。证明由 kqr.book.rebuild 的同一份规则推进，不另写。

退出码：0 序号逐条连续、承诺从未被后到的逐笔推翻，且每一路都得到过证明；3 有任一项不符或证据不足；1 输入不可用。通过不等于 G2 验收。
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kqr.book.rebuild import BAD_TRADE, book_rows, lane_name, timeline  # noqa: E402
from kqr.core.canonical import ListDigest, digest  # noqa: E402
from kqr.ingest.segments import SegmentReader, StoreFailed  # noqa: E402
from kqr.standard.trades import _from_record  # noqa: E402

LAGS = ((0, "in_order"), (100, "within_100ms"), (1000, "within_1s"), (5000, "within_5s"))  # 比同一订阅此前最晚的成交早多少


def examine(records) -> dict:
    count, causes, disorder, worst = Counter(), Counter(), Counter(), 0
    lanes, latest, proofs, markets = {}, {}, {}, {}  # 连接 → 路；订阅 → 已见最晚成交时刻；路 → 当前证明；订阅 → 见过的市场
    edges, spans, proven, rows = [None, None], {}, Counter(), ListDigest()

    def watched():
        nonlocal worst
        for r in timeline(records, [])():
            count["records"] += 1
            if (at := r.get("arrived_at_ns")) is not None:
                edges[:] = [at if edges[0] is None else min(edges[0], at), at if edges[1] is None else max(edges[1], at)]
            conn = r.get("connection_instance_id")
            if r["kind"] == "ws_open":
                lanes[conn] = lane_name(r.get("subscription_id"), frozenset(r["subscription"]["market_tickers"]))
                count["connections"] += 1
            try:
                trades = list(_from_record(r)) if r["kind"] == "ws_frame" else []
            except BAD_TRADE:
                count["invalid_trades"] += 1
                trades = []
            for _, t in trades:
                count["trade_frames"] += 1
                sub, ms = (conn, json.loads(r["raw"]).get("sid")), t["trade_time_ms"]
                markets.setdefault(sub, set()).add(t["ticker"])
                if t["is_block_trade"]:
                    count["block_trades"] += 1
                    continue
                back = latest.get(sub, ms) - ms
                worst, latest[sub] = max(worst, back), max(latest.get(sub, ms), ms)
                disorder[next((n for limit, n in LAGS if back <= limit), "later")] += 1
                since, proved = proofs.get(lanes.get(conn), (None, None))
                count["promises_broken"] += since is not None and since <= ms < proved  # 已说收全，却又来了一条
            yield r

    def close(lane):
        since, proved = proofs.pop(lane, (None, None))
        if since is not None:
            proven[lane] += proved - since

    for table, row in book_rows(watched):
        if table != "trade_proofs":
            continue
        rows.add(row)
        lane = row["lane"]
        spans.setdefault(lane, 0)
        if row["cause"] is not None:
            close(lane)
            causes[row["cause"]] += 1
        else:
            proofs[lane] = row["since_ms"], row["proved_ms"]
    for lane in list(proofs):
        close(lane)
    length = (edges[1] - edges[0]) / 10**6 if edges[0] is not None and edges[1] > edges[0] else 0
    return {
        **{k: count[k] for k in ("records", "connections", "trade_frames", "block_trades", "invalid_trades", "promises_broken")},
        "lanes": len(spans), "lanes_ever_proven": len(proven), "trade_subscriptions": len(markets), "subscriptions_with_several_markets": sum(len(m) > 1 for m in markets.values()),
        "causes": dict(sorted(causes.items())), "disorder": dict(sorted(disorder.items())), "worst_disorder_ms": worst,
        "proven_ppm_of_whole_span": [int(proven[lane] * 10**6 / length) if length else 0 for lane in sorted(spans)], "proofs": rows.count, "proofs_sha256": rows.hexdigest(),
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
    out["as_assumed"] = not (damaged or broken or out["promises_broken"] or out["invalid_trades"]) and 0 < out["lanes"] == out["lanes_ever_proven"]
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if out["as_assumed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
