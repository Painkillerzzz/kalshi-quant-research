"""逐份复算 KXBTC15M 的结算值，在录制机器上离线运行。输出只有份数与是否一致，不含任何价格或指数数值，可以转述。

读两个目录：指数历史回补（kqr.external.cfbench_history）与公开目录采集（kqr.ingest）。口径判定在 kqr.models.btc15m.reconcile。

用法（范围按收盘时刻，含终点、不含起点）：
  python tools/reconcile_btc15m.py --index-dir <回补目录> --catalog-dir <目录采集> --from 2030-01-01T00:00:00Z --to 2030-01-20T00:00:00Z
先用一段确定口径，再用从未看过的另一段加 --frozen <取点,端点,舍入> 复验。复验只报告该口径，免得又拿样本外数据去挑。

退出码：0 口径确定（或冻结的口径逐份相符）、每个刻钟都有合约可比且没有异常；3 其中任一不满足；1 输入不可用。
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kqr.catalog.markets import PageError, market_rows  # noqa: E402
from kqr.core.canonical import utc_ns  # noqa: E402
from kqr.external.cfbench_history import HOUR, read  # noqa: E402
from kqr.ingest.segments import SegmentReader  # noqa: E402
from kqr.models.btc15m.reconcile import CANDIDATES, Candidate, Settled, reconcile  # noqa: E402

SERIES, QUARTER, NS = "KXBTC15M", 900, 10**9
PUBLISHED = ("open_time", "close_time", "floor_strike", "expiration_value", "result")


def second(text) -> int | None:
    """整秒的时刻，否则为空。"""
    try:
        ns = utc_ns(text) if isinstance(text, str) else None
    except (ValueError, OverflowError):
        return None
    return None if ns is None or ns % NS else ns // NS


def settled(records, first: int, last: int) -> tuple[list[Settled], Counter]:
    """收盘时刻在 (first, last] 内的已结算合约，以及没有取用的份数与原因。同一合约多次出现取最后收到的一份。"""
    latest, seen, skipped = {}, {}, Counter()
    pages = [r for r in records if r["kind"] == "rest_page" and r["path"] in ("/markets", "/historical/markets")]
    for rec in sorted(pages, key=lambda r: (r["received_at_ns"], r["ingest_seq"])):
        try:
            rows, _ = market_rows(rec["raw"])
        except PageError:
            skipped["unreadable_page"] += 1
            continue
        for row in rows:
            if str(row.get("event_ticker")).partition("-")[0] != SERIES:
                continue
            latest[row["ticker"]] = row
            if row.get("result"):
                seen.setdefault(row["ticker"], set()).add(tuple(str(row.get(k)) for k in PUBLISHED))
    out = []
    for ticker, row in sorted(latest.items()):
        start, end = second(row.get("open_time")), second(row.get("close_time"))
        if end is not None and not first < end <= last:
            continue
        if start is None or end is None:
            skipped["unreadable_time"] += 1
        elif not row.get("result"):
            skipped["not_settled"] += 1
        else:
            skipped["published_values_changed"] += len(seen[ticker]) > 1  # 仍取用，另行计数
            strike, final = ("" if row.get(k) is None else str(row[k]) for k in ("floor_strike", "expiration_value"))
            out.append(Settled(ticker, start, end, strike, final, str(row["result"])))
    return out, +skipped


def fetched(pages, contracts: list[Settled]) -> tuple[list[tuple[int, str]], list[Settled], int]:
    """各窗口所需的点、所需小时都抓取过的合约、因有小时未抓取而排除的份数。抓取过但为空或不可用的小时不排除，由复算记为缺数。"""
    ends = {s for m in contracts for s in (m.open_s, m.close_s)}
    wanted = {s for e in ends for s in range(e - 60, e + 1)}
    hours, points = set(), []
    for p in pages:
        hours.add(p.start_s)
        points += [(ms, v) for ms, v in p.points or () if ms // 1000 in wanted]
    needed = lambda m: {s // HOUR * HOUR for e in (m.open_s, m.close_s) for s in (e - 60, e)}  # noqa: E731
    kept = [m for m in contracts if needed(m) <= hours]
    return points, kept, len(contracts) - len(kept)


def summary(index_dir: Path, catalog_dir: Path, first: int, last: int, frozen: Candidate | None = None) -> tuple[dict, bool]:
    contracts, skipped = settled(SegmentReader(catalog_dir).records(), first, last)
    points, kept, unfetched = fetched(read(index_dir), contracts)
    r = reconcile(points, kept)
    name = lambda c: ",".join((c.sampling, c.endpoint, c.rounding))  # noqa: E731
    chosen = frozen or r.determined
    row = r.rows[chosen] if chosen else None
    whole = len(kept) == (last - first) // QUARTER  # 范围内每个刻钟恰有一份，且指数都抓取过
    agrees = bool(row and kept and not r.unusable and not row.unresolved and not row.mismatched)
    clean = bool(row and not r.result_mismatched and not row.target_mismatched and not row.target_unresolved)
    out = {
        "series": SERIES, "mode": "holdout" if frozen else "selection", "quarters": (last - first) // QUARTER, "contracts": len(contracts), "compared": len(kept),
        "index_not_fetched": unfetched, "skipped": dict(skipped), "unusable": dict(r.unusable), "result_mismatched": r.result_mismatched,
        "convention": name(chosen) if chosen else None, "agrees_with_every_contract": agrees, "covers_every_quarter": whole, "no_anomalies": clean,
        "candidates": {
            name(c): {"matched": v.matched, "mismatched": v.mismatched, "unresolved": dict(v.unresolved), "target_mismatched": v.target_mismatched, "target_unresolved": v.target_unresolved}
            for c, v in r.rows.items() if frozen in (None, c)
        },
    }  # fmt: skip
    return out, agrees and clean and whole


def convention(text: str) -> Candidate:
    found = [c for c in CANDIDATES if (c.sampling, c.endpoint, c.rounding) == tuple(text.split(","))]
    if not found:
        raise argparse.ArgumentTypeError("须为 取点,端点,舍入，例如 last,close_inclusive,half_up")
    return found[0]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="逐份复算 KXBTC15M 的结算值，只输出份数")
    p.add_argument("--index-dir", required=True, type=Path)
    p.add_argument("--catalog-dir", required=True, type=Path)
    p.add_argument("--from", dest="first", required=True)
    p.add_argument("--to", dest="last", required=True)
    p.add_argument("--frozen", type=convention, help="已冻结的口径，用于样本外复验")
    a = p.parse_args(argv)
    first, last = second(a.first), second(a.last)
    if first is None or last is None or first % QUARTER or last % QUARTER or first >= last:
        p.error("--from 与 --to 须为整刻钟且先后有序")
    try:
        out, good = summary(a.index_dir, a.catalog_dir, first, last, a.frozen)
    except (OSError, ValueError, KeyError) as e:
        print(f"输入不可用：{type(e).__name__}", file=sys.stderr)  # 不转述内容，免得带出数值
        return 1
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if good else 3


if __name__ == "__main__":
    sys.exit(main())
