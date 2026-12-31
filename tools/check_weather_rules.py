"""天气系列的规则映射核对：用公开的结算结果、NWS 日报和站点观测，逐指纹给出份数与样本标识。

四类输入都由核对人自行下载，不入库；输出只有份数、日期与合约代码，不列温度与价格。核对的是最终值与各来源是否一致，不证明结算源的内部做法。
退出码：0 没有任何不符；3 有不符、缺日报或没有样本；1 输入不可用。用法见 research/rule-mapping-evidence.md。
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kqr.catalog.mappings import APPROVALS  # noqa: E402
from kqr.catalog.rules import DefinitionInvalid, plain, settles_yes, template  # noqa: E402

MONTHS = {m: i for i, m in enumerate("JANUARY FEBRUARY MARCH APRIL MAY JUNE JULY AUGUST SEPTEMBER OCTOBER NOVEMBER DECEMBER".split(), 1)}
SUMMARY = re.compile(r"CLIMATE\s+SUMMARY\s+FOR\s+([A-Z]+)\s+(\d{1,2})\s+(\d{4})")
MAXIMUM = re.compile(r"TEMPERATURE \(F\)[^\n]*\n\s*(YESTERDAY|TODAY)[^\n]*\n\s*MAXIMUM\s+(-?\d+|MM)")
HALF = Decimal("0.5")


def reports(text: str, location: str) -> tuple[dict[date, list[tuple[bool, str]]], int]:
    """气候日 → 按文件次序的 (是否正式, 最高温原文)。文件须按签发先后排列；认不出的份数另计。"""
    out, unreadable = defaultdict(list), 0
    for part in re.split(r"(?m)^(?=CDUS\d\d )", text)[1:]:
        lines = part.splitlines()
        if len(lines) < 2 or lines[1].strip() != location:
            continue
        day, high = SUMMARY.search(part), MAXIMUM.search(part)
        if not day or not high or day[1] not in MONTHS:
            unreadable += 1
            continue
        out[date(int(day[3]), MONTHS[day[1]], int(day[2]))].append((high[1] == "YESTERDAY", high[2]))
    return out, unreadable


def highs(rows: Iterable[dict], offset_h: int) -> dict[date, Decimal]:
    """按固定时差归日的观测最高值。观测有间隔，它只是真实最高温的下限。"""
    out: dict[date, Decimal] = {}
    for r in rows:
        try:
            value = Decimal(r["tmpf"])
        except InvalidOperation:
            continue  # 缺测写作 M
        day = (datetime.strptime(r["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=UTC) + timedelta(hours=offset_h)).date()
        out[day] = max(out.get(day, value), value)
    return out


def check(series: str, source: dict, markets: Iterable[dict], texts: str, location: str, rows: Iterable[dict], offset_h: int, summer: tuple[date, date], samples: int = 3) -> tuple[dict, bool]:
    known = {a.template_fingerprint: a for a in APPROVALS if a.series_ticker == series}
    groups, finals, skipped = {}, {}, Counter()
    for m in {m["ticker"]: m for m in markets}.values():
        if m["event_ticker"].split("-")[0] != series:
            skipped["other_series"] += 1
            continue
        try:
            t = template(m, source)
            floor, cap = plain(m.get("floor_strike")), plain(m.get("cap_strike"))
        except DefinitionInvalid:
            skipped["unreadable"] += 1
            continue
        if t.fingerprint not in known:
            skipped["other_fingerprint"] += 1
            continue
        if m.get("result") not in ("yes", "no") or not m.get("expiration_value"):
            skipped["not_settled"] += 1
            continue
        value, day = Decimal(m["expiration_value"]), date.fromisoformat(t.market_day)
        g = groups.setdefault(t.fingerprint, {"comparison": t.comparison, "days": set(), "n": 0, "yes": 0, "wrong": [], "edge": defaultdict(list)})
        g["n"] += 1
        g["yes"] += m["result"] == "yes"
        g["days"].add(day)
        if settles_yes(t.comparison, floor, cap, value) != (m["result"] == "yes"):
            g["wrong"].append(m["ticker"])
        for name, strike in (("floor", floor), ("cap", cap)):
            if strike is not None and abs(gap := value - Decimal(strike)) <= 1:
                g["edge"][f"{name}{'-1..0' if -1 <= gap < 0 else '+0..1' if gap else ''}:{m['result']}"].append(m["ticker"])
        finals.setdefault(day, set()).add(value)

    issued, unreadable = reports(texts, location)
    days = defaultdict(list)
    for day, values in finals.items():
        formal = [v for final, v in issued.get(day, ()) if final]
        early = [v for final, v in issued.get(day, ()) if not final]
        if len(values) > 1:
            days["markets_disagree"].append(day)
        elif not formal or formal[0] == "MM":
            days["no_formal_report"].append(day)
        else:
            days["equals_first_formal" if values == {Decimal(formal[0])} else "differs_from_first_formal"].append(day)
            if early and early[-1] != formal[0]:
                days["preliminary_was_different"].append(day)
            if len(set(formal)) > 1:
                days["formal_was_revised"].append(day)

    # 观测高过最终值半度以上，才能否定一种日界；低于最终值不说明问题
    rows, over = list(rows), {}
    standard, civil = highs(rows, offset_h), highs(rows, offset_h + 1)
    for day, values in finals.items():
        if summer[0] <= day < summer[1] and len(values) == 1 and day in standard and day in civil:
            limit = next(iter(values)) + HALF
            over[day] = (standard[day] > limit, civil[day] > limit)
    boundary = {name: sorted(str(d) for d, x in over.items() if x == flags) for name, flags in (("rules_out_civil_day", (False, True)), ("rules_out_standard_day", (True, False)), ("above_under_both", (True, True)))}

    report = {
        "series": series, "location": location, "skipped": dict(sorted(skipped.items())), "unreadable_reports": unreadable, "missing_fingerprints": sorted(known.keys() - groups.keys()),
        "fingerprints": {f: {
            "comparison": g["comparison"], "markets": g["n"], "resolved_yes": g["yes"], "days": len(g["days"]), "first_day": str(min(g["days"])), "last_day": str(max(g["days"])), "result_disagrees": sorted(g["wrong"]),
            "at_or_next_to_strike": {k: {"count": len(v), "samples": sorted(v)[:samples]} for k, v in sorted(g["edge"].items())},
        } for f, g in sorted(groups.items())},
        "final_value_vs_reports": {"days": len(finals), **{k: len(v) for k, v in sorted(days.items())}},
        "exceptions": {k: sorted(map(str, days[k])) for k in ("markets_disagree", "no_formal_report", "differs_from_first_formal") if days[k]},
        "day_boundary": {"summer_days_compared": len(over), **boundary},
    }  # fmt: skip
    clean = bool(groups) and not (report["missing_fingerprints"] or report["exceptions"] or unreadable or skipped["unreadable"] or boundary["rules_out_standard_day"] or any(g["wrong"] for g in groups.values()))
    return report, clean


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--series", required=True, help="系列代码，如 KXHIGHNY")
    p.add_argument("--series-file", type=Path, required=True, help="/series/{系列} 的响应")
    p.add_argument("--markets", type=Path, nargs="+", required=True, help="/markets 或 /historical/markets 的响应页")
    p.add_argument("--reports", type=Path, required=True, help="NWS 日报原文，按签发先后排列")
    p.add_argument("--location", required=True, help="日报代号，如 CLINYC")
    p.add_argument("--observations", type=Path, required=True, help="站点观测 CSV，含 valid（UTC）与 tmpf 两列")
    p.add_argument("--standard-offset-hours", type=int, required=True, help="当地标准时相对 UTC 的小时数，纽约 -5，芝加哥 -6")
    p.add_argument("--summer", type=date.fromisoformat, nargs=2, required=True, metavar=("起", "止"), help="夏令时的市场日范围，左闭右开")
    a = p.parse_args(argv)
    try:
        load = lambda f: json.loads(f.read_text("utf-8"), parse_float=Decimal)  # noqa: E731
        with a.observations.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        markets = [m for page in a.markets for m in load(page)["markets"]]
        report, clean = check(a.series, load(a.series_file)["series"], markets, a.reports.read_text("utf-8", "replace"), a.location, rows, a.standard_offset_hours, tuple(a.summer))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as e:
        print(f"输入不可用: {type(e).__name__}", file=sys.stderr)
        return 1
    report["generated_at"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0 if clean else 3


if __name__ == "__main__":
    raise SystemExit(main())
