"""报告计划：PYTHONPATH=src python -m kqr.plan --catalog-dir <目录> --series <系列> --start <时间> --end <时间> --out plan.json

应录的市场与时段只取自一次独立、完整、且在报告时段结束之后才开始的公开目录采集，不看录到了什么。
录制期间没被发现的市场因此也会进入分母，如实记为缺口。
"""

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from kqr.build import _publish
from kqr.catalog.markets import market_rows
from kqr.core.canonical import utc_ns
from kqr.ingest.catalog import SIDES, verify_runs
from kqr.ingest.evidence import verify_evidence

ET = ZoneInfo("America/New_York")


class PlanRefused(RuntimeError):
    pass


def maintenance(start: int, end: int) -> list[list[int]]:
    """每周四 03:00–05:00（美东）例行维护，裁到 [start, end)。"""
    out, day = [], datetime.fromtimestamp(start // 10**9, ET).date() - timedelta(days=1)
    while day <= datetime.fromtimestamp(end // 10**9, ET).date():
        if day.weekday() == 3:
            a, b = (_at(day, h) for h in (3, 5))
            if max(a, start) < min(b, end):
                out.append([max(a, start), min(b, end)])
        day += timedelta(days=1)
    return out


def _at(day: date, hour: int) -> int:
    return int(datetime(day.year, day.month, day.day, hour, tzinfo=ET).timestamp()) * 10**9


def make_plan(records, series: list[str], start: int, end: int) -> dict:
    """records 可调用，每次从头给出目录采集的全部记录。"""
    if not start < end:
        raise PlanRefused("报告时段为空")
    began = {}
    for r in records():
        if r["kind"] == "rest_page" and "run_id" in r:
            began.setdefault(r["run_id"], r["received_at_ns"])
    complete = {k: v["series"] for k, v in verify_runs(records()).items() if v["chain_complete"] and began[k] >= end}
    chosen = {s: max((k for k, x in complete.items() if x == s), key=began.get, default=None) for s in series}
    if missing := [s for s, k in chosen.items() if k is None]:
        raise PlanRefused(f"没有在报告时段结束之后开始且完整的目录采集：{', '.join(missing)}")
    runs, markets = set(chosen.values()), {}
    for r in records():
        if r["kind"] != "rest_page" or r.get("run_id") not in runs or r["path"] not in SIDES:
            continue
        for m in market_rows(r["raw"])[0]:
            try:
                span = [utc_ns(m["open_time"]), utc_ns(m["close_time"])]
            except (KeyError, TypeError, ValueError):
                raise PlanRefused(f"{m['ticker']} 缺少开收盘时间") from None
            markets[m["ticker"]] = span  # 同一市场在两侧都出现时，以后读到的为准
    spans = {t: [[max(a, start), min(b, end)]] for t, (a, b) in sorted(markets.items()) if max(a, start) < min(b, end)}
    return {"start_ns": start, "end_ns": end, "markets": spans, "maintenance": maintenance(start, end), "catalog_runs": chosen}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="由独立的公开目录采集生成质量报告计划")
    p.add_argument("--catalog-dir", required=True, type=Path, help="kqr.ingest 的采集目录，须在报告时段结束之后采集")
    p.add_argument("--series", required=True, action="append")
    p.add_argument("--start", required=True, help="带时区，如 2030-01-01T00:00:00Z")
    p.add_argument("--end", required=True)
    p.add_argument("--out", required=True, type=Path, help="只能新建，不覆盖")
    a = p.parse_args(argv)
    try:
        plan = make_plan(verify_evidence(a.catalog_dir).reader.records, sorted(set(a.series)), utc_ns(a.start), utc_ns(a.end))
        _publish(a.out, json.dumps(plan, ensure_ascii=False, indent=1) + "\n")
    except Exception as e:
        print(f"未生成计划：{type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"{len(plan['markets'])} 个市场，维护时段 {len(plan['maintenance'])} 个")
    return 0


if __name__ == "__main__":
    sys.exit(main())
