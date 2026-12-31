"""天气系列的规则映射核对：用公开的结算结果、NWS 日报和站点观测，逐指纹给出份数与样本标识。

输入由核对人自行下载并写进清单（见 research/rule-mapping-evidence.md），原始数据与摘要不入库；输出只有份数、日期与合约代码，不列温度与价格。
结论依次为：contradicted 有反例；incomplete 样本不全，或无法证明已取全；unexplained 有观测在两种日界下都高于最终值，原因未明；complete 以上皆无。
complete 要求：现行与历史两个接口都沿 cursor 取到末页，指定范围内每个市场日的合约都已结算、无重复矛盾、行权区间首尾相接且恰好覆盖全部温度，每天有正式日报，两种日界不同的日子（夏令时期间与换季日）观测足够。
它不证明结算源的内部做法，也不等于批准映射。退出码：0 complete；3 其余三种，只可作诊断；1 输入不可用。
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
from decimal import Decimal
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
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
EXACT = re.compile(r" T([01])(\d{3})[01]\d{3}(?= |$)")  # 报文附注里的精确温度，十分之一摄氏度
WHOLE = re.compile(r" (M?)(\d\d)/(?:M?\d\d)?(?= |$)")  # 正文里的整数摄氏度
ZONES = {"KNYC": "America/New_York", "KMDW": "America/Chicago"}  # 站点所在时区，不由调用者指定
LIVE, PAST = "/markets", "/historical/markets"


def reports(text: str, location: str, zone: ZoneInfo) -> tuple[dict[date, list[tuple[datetime, bool, str, bool]]], int]:
    """气候日 → 按签发时刻排序的 (签发时刻, 是否正式, 最高温原文, 是否更正)。认不出的份数另计。

    签发时刻取报头的 UTC 日时，更正版会沿用正文里的旧时刻。正式指正文写 YESTERDAY 且在气候日之后签发；写 TODAY 且在站点当地当天签发的是初步报告；其余组合不猜。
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
            local = at.astimezone(zone).date()
            if not (local > climate if formal else local == climate):
                raise ValueError
        except (TypeError, ValueError, KeyError, StopIteration):
            unreadable += 1
            continue
        out[climate].append((at, formal, high[2], bool(head[4])))
    return {d: sorted(v) for d, v in out.items()}, unreadable


def reading(metar: str) -> Decimal | None:
    """报文能保证的最低华氏温度，缺测为空。没有精确组时只知道整数摄氏度，直接换算会虚高近一度。单位以报文格式为准，不用下载方换算过的列。"""
    body, _, remarks = metar.partition(" RMK")
    if m := EXACT.search(remarks):
        celsius = Decimal(m[2]) / 10 * (-1 if m[1] == "1" else 1) - Decimal("0.05")
    elif m := WHOLE.search(body):
        celsius = Decimal(m[2]) * (-1 if m[1] else 1) - HALF
    else:
        return None
    if not -60 <= celsius <= 60:
        raise ValueError("温度超出可能范围")
    return celsius * 9 / 5 + 32


def highs(rows: Iterable[dict], station: str, offset: timedelta, zone: ZoneInfo) -> tuple[dict[date, Decimal], dict[date, Decimal], dict[date, set[int]], Counter]:
    """标准时一日与民用日各自的观测最高值、标准时一日内有观测的小时，以及缺测与无效的份数。观测有间隔，最高值只是真实最高温的下限。"""
    standard, civil, hours, count = {}, {}, defaultdict(set), Counter()
    for r in rows:
        if r["station"] not in (station, station[1:]):
            raise ValueError("观测来自别的站点")
        at = datetime.strptime(r["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=UTC) + offset
        try:
            if f"{station} " not in r["metar"]:
                raise ValueError
            value = reading(r["metar"])
        except ValueError:
            count["invalid"] += 1
            continue
        if value is None:
            count["missing"] += 1
            continue
        for top, day in ((standard, at.date()), (civil, (at - offset).astimezone(zone).date())):
            top[day] = max(top.get(day, value), value)
        hours[at.date()].add(at.hour)
    return standard, civil, hours, count


def unproven(pages: list[dict], series: str) -> list[str]:
    """不能证明已取全的原因。两个接口各自须从首页沿 cursor 逐页相连到空 cursor，且没有别的筛选条件；历史页须在现行页之后取，免得合约在两次请求之间移走。"""
    chains, why = {LIVE: {}, PAST: {}}, set()
    for p in pages:
        url = urlsplit(p["url"])
        asked = parse_qs(url.query, keep_blank_values=True)
        path = next((x for x in (PAST, LIVE) if url.path.endswith("/trade-api/v2" + x)), None)
        if path is None:
            why.add("other_endpoint")
        elif asked.get("series_ticker") != [series] or asked.keys() - {"series_ticker", "limit", "cursor"} or any(len(v) != 1 for v in asked.values()):
            why.add("other_request")
        elif (start := asked.get("cursor", [""])[0]) in chains[path]:
            why.add("page_repeated")
        else:
            chains[path][start] = p
    for path, chain in chains.items():
        at, left = "", dict(chain)
        while (page := left.pop(at, None)) is not None and (at := page["cursor"]) and isinstance(at, str):
            pass
        if any(not isinstance(p["cursor"], str) for p in chain.values()):
            why.add("cursor_invalid")  # 末页以空字符串表示；缺字段、false、0 都不能证明没有下一页
        if page is None:
            why.add("cursor_loop" if isinstance(at, str) and at in chain else f"page_missing:{path}")
        if left:
            why.add("page_unlinked")
    if chains[LIVE] and chains[PAST] and max(p["fetched_ns"] for p in chains[LIVE].values()) > min(p["fetched_ns"] for p in chains[PAST].values()):
        why.add("history_fetched_before_live")
    return sorted(why)


def distinct(markets: Iterable[dict]) -> tuple[dict[str, dict], list[str]]:
    """每个代码一份。除价量等易变字段外完全一致才去重；不一致的列出代码，一份也不取，与文件次序无关。"""
    fields = ("event_ticker", "strike_type", "floor_strike", "cap_strike", "result", "expiration_value", "rules_primary", "rules_secondary", "early_close_condition",
              "open_time", "close_time", "settlement_ts", "market_type", "notional_value_dollars", "settlement_bounds_type")  # fmt: skip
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


def check(series: str, source: dict, pages: list[dict], cutoff_ns: int, texts: str, rows: Iterable[dict], first: date, last: date, samples: int = 3) -> dict:
    """pages 每项含 url、fetched_ns、cursor、markets。cutoff_ns 之前结算的合约应在历史接口，其余在现行接口。[first, last] 为市场日，两端都含。"""
    known = {a.template_fingerprint: a.rule for a in APPROVALS if a.series_ticker == series and isinstance(a.rule, DailyHighRule)}
    if not known or len(set(known.values())) != 1:
        raise ValueError("该系列没有唯一的天气登记")
    rule = next(iter(known.values()))
    zone = ZoneInfo(ZONES[rule.station])
    offset, span = timedelta(seconds=rule.standard_utc_offset_s), [first + timedelta(n) for n in range((last - first).days + 1)]
    if any(datetime.combine(d, time(12), zone).utcoffset() - datetime.combine(d, time(12), zone).dst() != offset for d in span):
        raise ValueError("登记的标准时差与站点时区不符")
    if not span:
        raise ValueError("市场日范围为空")
    markets, where = [m for p in pages for m in p["markets"]], defaultdict(set)
    for p in pages:
        for m in p["markets"]:
            where[m["ticker"]].add(PAST if urlsplit(p["url"]).path.endswith(PAST) else LIVE)
    # 先认出涉及本系列的代码，再拿这些代码的全部记录比对，免得改了系列的副本绕过冲突检查，或替别的接口作证
    codes = {m["ticker"] for m in markets if series in (m["ticker"].split("-")[0], m["event_ticker"].split("-")[0])}
    unique, clash = distinct(m for m in markets if m["ticker"] in codes)
    groups, finals, ranges, problems, outside = {}, defaultdict(set), defaultdict(list), Counter(), 0
    for m in unique.values():
        if m["ticker"].split("-")[0] != m["event_ticker"].split("-")[0]:
            problems["series_unclear"] += 1
            continue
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
        if (PAST if utc_ns(m["settlement_ts"]) < cutoff_ns else LIVE) not in where[m["ticker"]]:
            problems["not_in_expected_source"] += 1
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
    standard, civil, hours, readings = highs(rows, rule.station, offset, zone)
    early = {d for d in (*span, last + timedelta(1)) if datetime.combine(d, time(), zone).dst()}  # 当天零点已是夏令时
    summer = [d for d in span if d in early or d + timedelta(1) in early]  # 两种日界不同的日子，含春秋两个换季日
    for day in summer:
        # 标准时一日须基本齐全，且民用日独有的那一小时（前一天标准时 23 点）也要有
        if len(hours[day]) < HOURS_NEEDED or day in early and 23 not in hours[day - timedelta(1)]:
            days["observations_incomplete"].append(day)
        elif len(finals[day]) == 1:
            limit = next(iter(finals[day])) + HALF
            over[day] = (standard[day] > limit, civil[day] > limit)
    boundary = {name: sorted(str(d) for d, x in over.items() if x == flags) for name, flags in (("rules_out_civil_day", (False, True)), ("rules_out_standard_day", (True, False)), ("above_under_both", (True, True)))}

    against = {k: sorted(map(str, days[k])) for k in ("markets_disagree", "differs_from_first_formal") if days[k]}
    against |= {"rules_out_standard_day": boundary["rules_out_standard_day"]} if boundary["rules_out_standard_day"] else {}
    against |= {"result_disagrees": wrong} if (wrong := sorted(t for g in groups.values() for t in g["wrong"])) else {}
    lacking = {k: sorted(map(str, days[k])) for k in ("contracts_incomplete", "no_formal_report", "first_formal_ambiguous", "observations_incomplete") if days[k]}
    lacking |= {"pages_unproven": why} if (why := unproven(pages, series)) else {}
    lacking |= {"invalid_observations": readings["invalid"]} if readings["invalid"] else {}
    lacking |= {"conflicting_duplicates": clash} if clash else {}
    lacking |= {"missing_fingerprints": sorted(known.keys() - groups.keys())} if known.keys() - groups.keys() else {}
    lacking |= dict(sorted(problems.items())) | ({"unreadable_reports": unreadable} if unreadable else {})
    return {
        "series": series, "climate_code": rule.climate_code, "station": rule.station, "timezone": zone.key, "first_day": str(first), "last_day": str(last), "expected_days": len(span),
        "status": "contradicted" if against else "incomplete" if lacking else "unexplained" if boundary["above_under_both"] else "complete", "contradictions": against, "gaps": lacking,
        "contracts": sum(g["n"] for g in groups.values()), "outside_range": outside,
        "fingerprints": {f: {
            "comparison": g["comparison"], "contracts": g["n"], "resolved_yes": g["yes"], "days": len(g["days"]),
            "at_or_next_to_strike": {k: {"count": len(v), "samples": sorted(v)[:samples]} for k, v in sorted(g["edge"].items())},
        } for f, g in sorted(groups.items())},
        "days": {k: len(days[k]) for k in ("equals_first_formal", "preliminary_was_different", "formal_was_revised")},
        "day_boundary": {"summer_days": len(summer), "compared": len(over), "observations_missing": readings["missing"], **boundary},
    }  # fmt: skip


def load(manifest: Path) -> tuple[dict, list[dict]]:
    """按清单读取输入并核对摘要。清单内容见 research/rule-mapping-evidence.md；文件路径相对清单所在目录。"""
    listed = json.loads(manifest.read_text("utf-8"))
    parsed, inputs = {"markets": []}, []
    for role in ("cutoff", "series", "markets", "reports", "observations"):
        entries = listed[role] if role == "markets" else [listed[role]]
        if not entries:
            raise ValueError("清单缺少合约页")
        for e in entries:
            raw = (manifest.parent / e["path"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != e["sha256"]:
                raise ValueError("文件与清单摘要不符")
            fetched = utc_ns(e["fetched_at"])
            about = {"role": role, "url": str(e["url"]), "fetched_at": e["fetched_at"], "sha256": e["sha256"]}
            text = raw.decode("utf-8", "replace" if role == "reports" else "strict")
            if role == "series":
                parsed[role] = json.loads(text, parse_float=Decimal)["series"]
            elif role == "cutoff":
                parsed[role] = utc_ns(json.loads(text)["market_settled_ts"])
            elif role == "markets":
                page = json.loads(text, parse_float=Decimal)
                parsed[role].append({"url": e["url"], "fetched_ns": fetched, "cursor": page.get("cursor"), "markets": page["markets"]})
                about |= {"rows": len(page["markets"]), "more_pages": bool(page.get("cursor"))}
            else:
                parsed[role] = text if role == "reports" else list(csv.DictReader(text.splitlines()))
            inputs.append(about)
    return parsed, inputs


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, required=True, help="输入清单（JSON）")
    p.add_argument("--series", required=True, help="系列代码，如 KXHIGHNY")
    p.add_argument("--from", dest="first", type=date.fromisoformat, required=True, help="首个市场日，含")
    p.add_argument("--to", dest="last", type=date.fromisoformat, required=True, help="末个市场日，含")
    a = p.parse_args(argv)
    try:
        parsed, inputs = load(a.manifest)
        report = check(a.series, parsed["series"], parsed["markets"], parsed["cutoff"], parsed["reports"], parsed["observations"], a.first, a.last)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as e:
        print(f"输入不可用: {type(e).__name__}", file=sys.stderr)
        return 1
    print(json.dumps({**report, "inputs": inputs}, ensure_ascii=False, indent=1))
    return 0 if report["status"] == "complete" else 3


if __name__ == "__main__":
    raise SystemExit(main())
