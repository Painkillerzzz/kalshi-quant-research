"""报告计划：PYTHONPATH=src python -m kqr.plan --catalog-dir <目录> --series <系列> --start <时间> --end <时间> --out plan.json

应录的市场与时段只取自一次独立、完整、且在报告时段结束之后才开始的公开目录采集，不看录到了什么。
录制期间没被发现的市场因此也会进入分母，如实记为缺口。
只读核验认定的最终页：断点续传时被重取替换的旧页，其市场与时间都不进入计划。
完整的分页不能证明市场全集，因此 universe_verified 恒为假；来源随计划写入报告，供另行核对。
"""

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from kqr.build import _publish, _safe_output
from kqr.catalog.markets import market_rows
from kqr.core.canonical import digest, utc_ns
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


def _span(m: dict) -> list[int]:
    try:
        opens, closes = utc_ns(m["open_time"]), utc_ns(m["close_time"])
    except (KeyError, TypeError, ValueError):
        raise PlanRefused(f"{m['ticker']} 缺少开收盘时间") from None
    if opens >= closes:  # 先于裁剪核对，否则会被当成时段外而悄悄消失
        raise PlanRefused(f"{m['ticker']} 的开盘不早于收盘")
    return [opens, closes]


def make_plan(records, series: list[str], start: int, end: int, evidence_sha256: str | None = None) -> dict:
    """records 可调用，每次从头给出目录采集的全部记录。evidence_sha256 为该目录全部原始证据的摘要。"""
    if not start < end:
        raise PlanRefused("报告时段为空")
    environments = {r["environment"] for r in records()}
    # 最终所用的每次请求都须在报告时段结束之后才发出：已知的发出时刻有一个更早即不用，不因别的请求缺少时刻而放过。
    # 没有记下发出时刻的早期数据只能按收到时刻判断，在来源中标明
    since = lambda v: min(t for t in (v["began_at_ns"], v["received_from_ns"]) if t is not None)  # noqa: E731
    complete = {k: v for k, v in verify_runs(records()).items() if v["chain_complete"] and since(v) >= end}
    chosen = {s: max((k for k, v in complete.items() if v["series"] == s), key=lambda k: since(complete[k]), default=None) for s in series}
    if missing := [s for s, k in chosen.items() if k is None]:
        raise PlanRefused(f"没有在报告时段结束之后开始且完整的目录采集：{', '.join(missing)}")
    wanted = {ref for k in chosen.values() for refs in complete[k]["pages"].values() for ref in refs}
    raws = {r["raw_ref"]: r["raw"] for r in records() if r["raw_ref"] in wanted}
    markets, conflicts, sources = {}, [], {}
    for s, k in chosen.items():
        v, sides = complete[k], []
        for side in SIDES:
            seen = {}
            for ref in v["pages"][side]:
                seen |= {m["ticker"]: (_span(m), ref) for m in market_rows(raws[ref])[0]}  # 翻页期间改动的，以后读到的为准
            sides.append(seen)
        live, past = sides
        for t in sorted(live.keys() & past.keys()):
            if live[t][0] != past[t][0]:
                conflicts.append({"ticker": t, "chosen": SIDES[1], **{side: {"span_ns": x[t][0], "raw_ref": x[t][1]} for side, x in zip(SIDES, sides)}})
        markets |= {t: span for t, (span, _) in (live | past).items()}  # 历史侧后读，且是市场结束后的定稿
        sources[s] = {"run_id": k, "began_at_ns": v["began_at_ns"], "received_from_ns": v["received_from_ns"], "start_proven": v["start_proven"],
                      "pages": v["pages"], "cutoffs": v["cutoffs"], "cutoff_moved": v["cutoff_moved"]}  # fmt: skip
    if len(environments) != 1:
        raise PlanRefused(f"目录采集混有多个环境：{', '.join(sorted(environments))}")
    plan = {
        "start_ns": start, "end_ns": end, "maintenance": maintenance(start, end),
        "markets": {t: [[max(a, start), min(b, end)]] for t, (a, b) in sorted(markets.items()) if max(a, start) < min(b, end)},
        "source": {"environment": environments.pop(), "evidence_sha256": evidence_sha256, "series": sources, "conflicts": conflicts, "universe_verified": False},
    }  # fmt: skip
    return {**plan, "plan_sha256": digest(plan)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="由独立的公开目录采集生成质量报告计划")
    p.add_argument("--catalog-dir", required=True, type=Path, help="kqr.ingest 的采集目录，须在报告时段结束之后采集")
    p.add_argument("--series", required=True, action="append")
    p.add_argument("--start", required=True, help="带时区，如 2030-01-01T00:00:00Z")
    p.add_argument("--end", required=True)
    p.add_argument("--out", required=True, type=Path, help="只能新建，不覆盖")
    a = p.parse_args(argv)
    try:
        _safe_output(a.out, a.catalog_dir)
        evidence = verify_evidence(a.catalog_dir)
        plan = make_plan(evidence.reader.records, sorted(set(a.series)), utc_ns(a.start), utc_ns(a.end), digest(evidence.files))
        _publish(a.out, json.dumps(plan, ensure_ascii=False, indent=1) + "\n")
    except Exception as e:
        print(f"未生成计划：{type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"{len(plan['markets'])} 个市场，维护时段 {len(plan['maintenance'])} 个，两侧时间不同的市场 {len(plan['source']['conflicts'])} 个")
    if unproven := [s for s, v in plan["source"]["series"].items() if not v["start_proven"]]:
        print(f"注意：{', '.join(unproven)} 的目录由早期版本采集，没有请求发出时刻，不能证明开始于报告时段结束之后", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
