"""天气系列的规则映射核对：用公开的结算结果、NWS 日报和站点观测，逐指纹给出份数与样本标识。

输入由核对人自行下载并写进清单（见 research/rule-mapping-evidence.md），原始数据与摘要不入库；输出只有份数、日期与合约代码，不列温度与价格。
结论 complete 要求：指定范围内每个市场日的合约都已结算、无重复矛盾、行权区间首尾相接且恰好覆盖全部温度，每天有正式日报，夏令时期间每天的观测足够。
它说明样本完整且没有反例，不证明结算源的内部做法，也不等于批准映射。退出码：0 complete；3 incomplete 或 contradicted，只可作诊断；1 输入不可用。
"""

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kqr.catalog.mappings import APPROVALS  # noqa: E402
from kqr.catalog.rules import DefinitionInvalid, plain, settles_yes, template  # noqa: E402
from kqr.catalog.types import DailyHighRule  # noqa: E402
from kqr.core.canonical import utc_ns  # noqa: E402

MONTHS = {m: i for i, m in enumerate("JANUARY FEBRUARY MARCH APRIL MAY JUNE JULY AUGUST SEPTEMBER OCTOBER NOVEMBER DECEMBER".split(), 1)}
HEADER = re.compile(r"CDUS\d\d [A-Z]{4} (\d\d)(\d\d)(\d\d)(?: ([A-Z]{3}))?\s*$")
DATED = re.compile(r"(?m)^\s*\d{3,4} [AP]M [A-Z]{3} [A-Z]{3} ([A-Z]{3}) +(\d{1,2}) (\d{4})\s*$")
SUMMARY = re.compile(r"CLIMATE\s+SUMMARY\s+FOR\s+([A-Z]+)\s+(\d{1,2})\s+(\d{4})")
MAXIMUM = re.compile(r"TEMPERATURE \(F\)[^\n]*\n\s*(YESTERDAY|TODAY)[^\n]*\n\s*MAXIMUM\s+(-?\d+|MM)")
HALF, HOURS_NEEDED = Decimal("0.5"), 20


def reports(text: str, location: str, zone: ZoneInfo) -> tuple[dict[date, list[tuple[datetime, bool, str, bool]]], int]:
    """气候日 → 按签发时刻排序的 (签发时刻, 是否正式, 最高温原文, 是否更正)。认不出的份数另计。

    签发时刻取报头的 UTC 日时，更正版会沿用正文里的旧时刻。正式指正文写 YESTERDAY 且在气候日之后签发；写 TODAY 且当天签发的是初步报告；其余组合不猜。
    """
    out, unreadable = defaultdict(list), 0
    for part in re.split(r"(?m)^(?=CDUS\d\d )", text)[1:]:
        lines = part.splitlines()
        if len(lines) < 2 or lines[1].strip() != location:
            continue
        head, dated, day, high = HEADER.match(lines[0]), DATED.search(part), SUMMARY.search(part), MAXIMUM.search(part)
        try:
            climate = date(int(day[3]), MONTHS[day[1]], int(day[2]))
            near = date(int(dated[3]), next(i for m, i in MONTHS.items() if m[:3] == dated[1]), int(dated[2]))
            issued = next(d for d in (near + timedelta(n) for n in range(-1, 8)) if d.day == int(head[1]))
            at = datetime.combine(issued, time(int(head[2]), int(head[3])), UTC)
            formal = high[1] == "YESTERDAY"
            if formal != (at.astimezone(zone).date() > climate):
                raise ValueError
        except (TypeError, ValueError, KeyError, StopIteration):
            unreadable += 1
            continue
        out[climate].append((at, formal, high[2], bool(head[4])))
    return {d: sorted(v) for d, v in out.items()}, unreadable


def highs(rows: Iterable[dict], station: str, offset: timedelta) -> tuple[dict[date, Decimal], dict[date, set[int]]]:
    """按固定时差归日的观测最高值与有观测的小时。观测有间隔，最高值只是真实最高温的下限。"""
    top, hours = {}, defaultdict(set)
    for r in rows:
        if r["station"] not in (station, station[1:]):
            raise ValueError("观测来自别的站点")
        try:
            value = Decimal(r["tmpf"])
        except InvalidOperation:
            continue  # 缺测写作 M
        at = datetime.strptime(r["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=UTC) + offset
        top[at.date()] = max(top.get(at.date(), value), value)
        hours[at.date()].add(at.hour)
    return top, hours


def distinct(markets: Iterable[dict]) -> tuple[dict[str, dict], list[str]]:
    """每个代码一份。除价量等易变字段外完全一致才去重；不一致的列出代码，一份也不取，与文件次序无关。"""
    fields = ("event_ticker", "strike_type", "floor_strike", "cap_strike", "result", "expiration_value", "rules_primary", "rules_secondary", "early_close_condition",
              "open_time", "close_time", "market_type", "notional_value_dollars", "settlement_bounds_type")  # fmt: skip
    kept, clash = {}, set()
    for m in markets:
        if any(kept.setdefault(m["ticker"], m).get(k) != m.get(k) for k in fields):
            clash.add(m["ticker"])
    return {t: m for t, m in kept.items() if t not in clash}, sorted(clash)


def covers(ranges: list[tuple[str, str | None, str | None]]) -> bool:
    """一天的合约恰好把整数温度分完：低于 a，a 至 b，b+1 至 c，…，高于最后一个上界。缺任何一个桶都不成立。"""
    less, between, greater = ([(f, c) for k, f, c in ranges if k == kind] for kind in ("less", "between", "greater"))
    if (len(less), len(greater)) != (1, 1) or len(less) + len(between) + len(greater) != len(ranges):
        return False
    edge = Decimal(less[0][1])
    for f, c in sorted((Decimal(f), Decimal(c)) for f, c in between):
        if f != edge or c < f:
            return False
        edge = c + 1
    return Decimal(greater[0][0]) == edge - 1


def check(series: str, source: dict, markets: Iterable[dict], texts: str, rows: Iterable[dict], zone: ZoneInfo, first: date, last: date, samples: int = 3) -> dict:
    """[first, last] 为市场日，两端都含。"""
    known = {a.template_fingerprint: a.rule for a in APPROVALS if a.series_ticker == series and isinstance(a.rule, DailyHighRule)}
    if not known or len(set(known.values())) != 1:
        raise ValueError("该系列没有唯一的天气登记")
    rule = next(iter(known.values()))
    offset, span = timedelta(seconds=rule.standard_utc_offset_s), [first + timedelta(n) for n in range((last - first).days + 1)]
    if not span:
        raise ValueError("市场日范围为空")
    unique, clash = distinct(m for m in markets if m["event_ticker"].split("-")[0] == series)
    groups, finals, ranges, problems, outside = {}, defaultdict(set), defaultdict(list), Counter(), 0
    for m in unique.values():
        try:
            t = template(m, source)
            floor, cap = plain(m.get("floor_strike")), plain(m.get("cap_strike"))
        except DefinitionInvalid:
            problems["unreadable"] += 1
            continue
        day = date.fromisoformat(t.market_day) if t.market_day else None
        if day is None or not first <= day <= last:
            outside += 1
            continue
        if t.fingerprint not in known:
            problems["other_fingerprint"] += 1
            continue
        if m.get("result") not in ("yes", "no") or not m.get("expiration_value"):
            problems["not_settled"] += 1
            continue
        value = Decimal(m["expiration_value"])
        g = groups.setdefault(t.fingerprint, {"comparison": t.comparison, "days": set(), "n": 0, "yes": 0, "wrong": [], "edge": defaultdict(list)})
        g["n"] += 1
        g["yes"] += m["result"] == "yes"
        g["days"].add(day)
        if settles_yes(t.comparison, floor, cap, value) != (m["result"] == "yes"):
            g["wrong"].append(m["ticker"])
        for name, strike in (("floor", floor), ("cap", cap)):
            if strike is not None and abs(gap := value - Decimal(strike)) <= 1:
                g["edge"][f"{name}{'-1..0' if gap < 0 else '+0..1' if gap else ''}:{m['result']}"].append(m["ticker"])
        finals[day].add(value)
        ranges[day].append((t.comparison, floor, cap))

    issued, unreadable = reports(texts, rule.climate_code, zone)
    days = defaultdict(list)
    for day in span:
        if not covers(ranges[day]):
            days["contracts_incomplete"].append(day)
        said = issued.get(day, [])
        formal, early = ([v for _, f, v, _ in said if f == want] for want in (True, False))
        at = [t for t, f, *_ in said if f]
        if not formal or formal[0] == "MM":
            days["no_formal_report"].append(day)
            continue
        if len({v for t, f, v, _ in said if f and t == at[0]}) > 1:
            days["first_formal_ambiguous"].append(day)
            continue
        if early and early[-1] != formal[0]:
            days["preliminary_was_different"].append(day)
        if len(set(formal)) > 1:
            days["formal_was_revised"].append(day)
        if len(finals[day]) > 1:
            days["markets_disagree"].append(day)
        elif finals[day]:
            days["equals_first_formal" if finals[day] == {Decimal(formal[0])} else "differs_from_first_formal"].append(day)

    # 观测高过最终值半度以上，才能否定一种日界；低于最终值不说明问题
    rows, over = list(rows), {}
    (standard, hours), (civil, _) = highs(rows, rule.station, offset), highs(rows, rule.station, offset + timedelta(hours=1))
    summer = [d for d in span if datetime.combine(d, time(12), zone).dst()]
    for day in summer:
        # 标准时一日须基本齐全，且民用日独有的那一小时（前一天标准时 23 点）也要有
        if len(hours[day]) < HOURS_NEEDED or 23 not in hours[day - timedelta(1)]:
            days["observations_incomplete"].append(day)
        elif len(finals[day]) == 1:
            limit = next(iter(finals[day])) + HALF
            over[day] = (standard[day] > limit, civil[day] > limit)
    boundary = {name: sorted(str(d) for d, x in over.items() if x == flags) for name, flags in (("rules_out_civil_day", (False, True)), ("rules_out_standard_day", (True, False)), ("above_under_both", (True, True)))}

    against = {k: sorted(map(str, days[k])) for k in ("markets_disagree", "differs_from_first_formal") if days[k]}
    against |= {"rules_out_standard_day": boundary["rules_out_standard_day"]} if boundary["rules_out_standard_day"] else {}
    against |= {"result_disagrees": wrong} if (wrong := sorted(t for g in groups.values() for t in g["wrong"])) else {}
    lacking = {k: sorted(map(str, days[k])) for k in ("contracts_incomplete", "no_formal_report", "first_formal_ambiguous", "observations_incomplete") if days[k]}
    lacking |= {"conflicting_duplicates": clash} if clash else {}
    lacking |= {"missing_fingerprints": sorted(known.keys() - groups.keys())} if known.keys() - groups.keys() else {}
    lacking |= dict(sorted(problems.items())) | ({"unreadable_reports": unreadable} if unreadable else {})
    return {
        "series": series, "climate_code": rule.climate_code, "station": rule.station, "first_day": str(first), "last_day": str(last), "expected_days": len(span),
        "status": "contradicted" if against else "incomplete" if lacking else "complete", "contradictions": against, "gaps": lacking,
        "contracts": sum(g["n"] for g in groups.values()), "outside_range": outside,
        "fingerprints": {f: {
            "comparison": g["comparison"], "contracts": g["n"], "resolved_yes": g["yes"], "days": len(g["days"]),
            "at_or_next_to_strike": {k: {"count": len(v), "samples": sorted(v)[:samples]} for k, v in sorted(g["edge"].items())},
        } for f, g in sorted(groups.items())},
        "days": {k: len(days[k]) for k in ("equals_first_formal", "preliminary_was_different", "formal_was_revised")},
        "day_boundary": {"summer_days": len(summer), "compared": len(over), **boundary},
    }  # fmt: skip


def load(manifest: Path) -> tuple[dict, list[dict]]:
    """按清单读取输入并核对摘要。清单内容见 research/rule-mapping-evidence.md；文件路径相对清单所在目录。"""
    listed = json.loads(manifest.read_text("utf-8"))
    parsed, inputs = {"markets": []}, []
    for role in ("series", "markets", "reports", "observations"):
        entries = listed[role] if role == "markets" else [listed[role]]
        if not entries:
            raise ValueError("清单缺少合约页")
        for e in entries:
            raw = (manifest.parent / e["path"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != e["sha256"]:
                raise ValueError("文件与清单摘要不符")
            utc_ns(e["fetched_at"])
            about = {"role": role, "url": str(e["url"]), "fetched_at": e["fetched_at"], "sha256": e["sha256"]}
            text = raw.decode("utf-8", "replace" if role == "reports" else "strict")
            if role == "series":
                parsed[role] = json.loads(text, parse_float=Decimal)["series"]
            elif role == "markets":
                page = json.loads(text, parse_float=Decimal)
                parsed[role] += page["markets"]
                about |= {"rows": len(page["markets"]), "more_pages": bool(page.get("cursor"))}
            else:
                parsed[role] = text if role == "reports" else list(csv.DictReader(text.splitlines()))
            inputs.append(about)
    return parsed, inputs


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, required=True, help="输入清单（JSON）")
    p.add_argument("--series", required=True, help="系列代码，如 KXHIGHNY")
    p.add_argument("--timezone", required=True, help="当地时区，如 America/New_York")
    p.add_argument("--from", dest="first", type=date.fromisoformat, required=True, help="首个市场日，含")
    p.add_argument("--to", dest="last", type=date.fromisoformat, required=True, help="末个市场日，含")
    a = p.parse_args(argv)
    try:
        parsed, inputs = load(a.manifest)
        report = check(a.series, parsed["series"], parsed["markets"], parsed["reports"], parsed["observations"], ZoneInfo(a.timezone), a.first, a.last)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as e:
        print(f"输入不可用: {type(e).__name__}", file=sys.stderr)
        return 1
    print(json.dumps({**report, "inputs": inputs}, ensure_ascii=False, indent=1))
    return 0 if report["status"] == "complete" else 3


if __name__ == "__main__":
    raise SystemExit(main())
