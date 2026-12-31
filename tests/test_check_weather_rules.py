"""天气规则核对工具：样本不全、重复矛盾或出现反例时都不得给出 complete。市场、日报与观测全部合成。"""

import hashlib
import importlib.util
import json
import sys
from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlencode

import pytest
from test_rules import SERIES, fp, high

from kqr.catalog.mappings import APPROVALS

spec = importlib.util.spec_from_file_location("check_weather_rules", Path(__file__).parents[1] / "tools/check_weather_rules.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

DAYS = [date(2030, 7, 1) + timedelta(n) for n in range(4)]
FINAL = dict(zip(DAYS, (79, 80, 81, 84), strict=True))  # 低于 80；80 至 81；82 至 83；高于 83。各落在边界一侧或边界上


def markets(days=DAYS):
    out = []
    for d in days:
        code, short, long, value = d.strftime("%y%b%d").upper(), f"{d:%b} {d.day}, {d.year}", f"{d:%B %d, %Y}", FINAL[d]
        for name, kind, floor, cap, yes in (("L", "less", None, 80, value < 80), ("B1", "between", 80, 81, 80 <= value <= 81), ("B2", "between", 82, 83, 82 <= value <= 83), ("G", "greater", 83, None, value > 83)):
            out.append({**high(code, long, short, kind, floor, cap, expiration_value=f"{value}.00", result="yes" if yes else "no"), "ticker": f"SYNHIGH-{code}-{name}", "settlement_ts": f"{d + timedelta(1)}T12:00:00Z"})
    return out


def product(day, value, formal=True, code="CLITST", at=None, mark=""):
    """正式日报次日 06:17Z 签发，初步报告当天 20:30Z 签发。at 为 (报头日期, 时分)。"""
    when, line, (sent, hhmm) = ("YESTERDAY", day + timedelta(1), at or (day + timedelta(1), "0617")) if formal else ("TODAY", day, at or (day, "2030"))
    month = lambda d: f"{d:%B}".upper()  # noqa: E731
    return (f"000 \nCDUS41 KTST {sent:%d}{hhmm}{mark}\n{code}\n\nCLIMATE REPORT\n217 AM EDT MON {month(line)[:3]} {line.day:02} {line.year}\n\n"
            f"...THE TESTVILLE CLIMATE SUMMARY FOR {month(day)} {day.day} {day.year}...\n\nTEMPERATURE (F)          \n {when}      \n  MAXIMUM         {value}   1208 AM  99\n  MINIMUM         60\n")  # fmt: skip


def texts(skip=(), **changed):
    return [p for d, v in FINAL.items() if d not in skip for p in (product(d, v - 1, formal=False), product(d, changed.get(f"d{d.day}", v)))]


def metar(day, hhmm, celsius):
    """celsius 为文字时按整数正文书写，没有精确组；为 None 时缺测。"""
    if celsius is None or isinstance(celsius, str):
        return f"KTST {day:%d}{hhmm}Z AUTO 00000KT 10SM CLR {'M' if celsius is None else celsius + '/10'} A3000 RMK AO2 $"
    tenths = round(celsius * 10)
    return f"KTST {day:%d}{hhmm}Z AUTO 00000KT 10SM CLR 20/10 A3000 RMK AO2 SLP101 T{int(tenths < 0)}{abs(tenths):03}0100 $"


def seen(day, hhmm, celsius):
    return {"station": "TST", "valid": f"{day} {hhmm[:2]}:{hhmm[2:]}", "metar": metar(day, hhmm, celsius)}


def obs(*extra, skip=()):
    """标准时每小时 51 分一次，平时 15 度，15 时达到当日最高。"""
    out = []
    for d in (DAYS[0] - timedelta(1), *DAYS):
        for h in range(24):
            if (d, h) not in skip:
                peak = (FINAL[d] - 32) / 1.8 if h == 15 and d in FINAL else 15
                out.append(seen(d + timedelta(h + 5 >= 24), f"{(h + 5) % 24:02}51", peak))
    return out + [seen(*x) for x in extra]


API, CUTOFF = "https://example.invalid/trade-api/v2", "2030-07-03T00:00:00Z"  # 前一天的合约已移到历史接口，其余在现行接口


def page(source, rows, start="", cursor="", at=None, **asked):
    query = {"series_ticker": "SYNHIGH", "limit": 1000} | ({"cursor": start} if start else {}) | asked
    return {"url": f"{API}{source}?{urlencode(query)}", "fetched_ns": at or (2 if source == tool.PAST else 1), "cursor": cursor, "markets": rows}


def paged(rows):
    """按结算时刻分到两个接口；现行接口取一页，历史接口取两页。"""
    old, new = ([m for m in rows if (m["settlement_ts"] < CUTOFF) == past] for past in (True, False))
    return [page(tool.LIVE, new), page(tool.PAST, old[:2], cursor="a/b="), page(tool.PAST, old[2:], start="a/b=")]


@pytest.fixture(autouse=True)
def registered(monkeypatch):
    weather = next(a for a in APPROVALS if a.series_ticker == "KXHIGHNY")
    rule = replace(weather.rule, climate_code="CLITST", station="KTST")
    monkeypatch.setitem(tool.ZONES, "KTST", "America/New_York")
    monkeypatch.setattr(tool, "APPROVALS", tuple(replace(weather, series_ticker="SYNHIGH", template_fingerprint=f, rule=rule) for f in sorted({fp(m) for m in markets()})))


def check(rows=None, reports=None, observed=None, first=DAYS[0], last=DAYS[-1], pages=None):
    pages = paged(markets() if rows is None else rows) if pages is None else pages
    return tool.check("SYNHIGH", SERIES, pages, tool.utc_ns(CUTOFF), "".join(texts() if reports is None else reports), obs() if observed is None else observed, first, last)


def test_complete_evidence_covers_the_boundary_and_both_sides():
    out = check()
    assert (out["status"], out["gaps"], out["contradictions"], out["contracts"], out["days"]["equals_first_formal"], out["days"]["preliminary_was_different"]) == ("complete", {}, {}, 16, 4, 4)
    edges = {g["comparison"]: {k: v["count"] for k, v in g["at_or_next_to_strike"].items()} for g in out["fingerprints"].values()}
    assert edges["less"] == {"cap-1..0:yes": 1, "cap:no": 1, "cap+0..1:no": 1} and edges["greater"] == {"floor+0..1:yes": 1}
    assert edges["between"] == {"floor-1..0:no": 2, "floor:yes": 1, "floor+0..1:yes": 1, "cap-1..0:yes": 1, "cap:yes": 1, "cap+0..1:no": 1}
    assert out["day_boundary"] == {"summer_days": 4, "compared": 4, "observations_missing": 0, "rules_out_civil_day": [], "rules_out_standard_day": [], "above_under_both": []}


# ---- 重复与冲突 ----


def test_identical_duplicates_count_once_and_volatile_fields_do_not_matter():
    out = check(markets() + [{**m, "open_interest_fp": "9.00", "status": "finalized"} for m in markets()])
    assert out["status"] == "complete" and out["contracts"] == 16


@pytest.mark.parametrize("change", [{"result": "yes"}, {"expiration_value": "80.00"}, {"result": "", "expiration_value": ""}, {"floor_strike": 81}, {"rules_secondary": "new"}])
def test_conflicting_duplicates_are_refused_whatever_the_file_order(change):
    rows = markets()
    other = {**rows[1], **change}
    a, b = check([*rows, other]), check([other, *rows])
    assert a == b and a["status"] == "incomplete" and a["gaps"] == {"conflicting_duplicates": [rows[1]["ticker"]], "contracts_incomplete": ["2030-07-01"]}


@pytest.mark.parametrize("moved", [False, True])
@pytest.mark.parametrize("turned", [False, True])
def test_a_copy_filed_under_another_series_is_a_conflict_and_proves_no_source(moved, turned):
    """首日合约应在历史接口。那里只有一份改成别的系列的副本时，不能替现行页的那份作证。"""
    live, one, two = paged(markets())
    mine = one["markets"][0]
    one["markets"] = [*one["markets"][moved:], {**mine, "event_ticker": "OTHER-30JUL01"}]
    if moved:
        live["markets"] = [*live["markets"], mine]
    pages = [{**p, "markets": p["markets"][::-1]} for p in (two, one, live)] if turned else [live, one, two]
    out = check(pages=pages)
    assert out["status"] == "incomplete" and out["gaps"] == {"conflicting_duplicates": [mine["ticker"]], "contracts_incomplete": ["2030-07-01"]}


@pytest.mark.parametrize("change", [{"event_ticker": "OTHER-30JUL01"}, {"ticker": "OTHER-30JUL01-L"}])
def test_a_contract_whose_two_codes_name_different_series_is_a_gap(change):
    rows = markets()
    out = check([*rows, {**rows[0], "ticker": "SYNHIGH-30JUL01-X", **change}])
    assert out["status"] == "incomplete" and out["gaps"] == {"series_unclear": 1}


def test_the_same_contract_on_both_sources_counts_once_and_other_series_do_not_matter():
    live, one, two = paged(markets())
    live["markets"] = [*live["markets"], one["markets"][0], {**one["markets"][0], "ticker": "OTHER-30JUL01-L", "event_ticker": "OTHER-30JUL01"}]
    out = check(pages=[live, one, two])
    assert out["status"] == "complete" and out["contracts"] == 16


# ---- 覆盖 ----


@pytest.mark.parametrize("name", ["L", "B1", "B2", "G"])
def test_one_missing_bucket_makes_the_day_incomplete(name):
    out = check([m for m in markets() if m["ticker"] != f"SYNHIGH-30JUL02-{name}"])
    assert out["status"] == "incomplete" and out["gaps"] == {"contracts_incomplete": ["2030-07-02"]}


def test_a_page_cut_out_of_the_middle_or_a_missing_day_is_incomplete():
    rows = markets()
    assert check(rows[:6] + rows[11:])["gaps"] == {"contracts_incomplete": ["2030-07-02", "2030-07-03"]}
    assert check(markets(DAYS[:-1]))["gaps"] == {"contracts_incomplete": ["2030-07-04"]}
    assert check(first=DAYS[0], last=DAYS[-1] + timedelta(1))["status"] == "incomplete"


def test_one_contract_per_fingerprint_is_not_enough():
    out = check(markets()[:2] + markets()[3:4])
    assert out["status"] == "incomplete" and len(out["fingerprints"]) == 3 and len(out["gaps"]["contracts_incomplete"]) == 4


def test_unsettled_unreadable_and_foreign_rows_in_range_are_gaps():
    rows = markets()
    rows[0] |= {"result": "", "expiration_value": ""}
    rows[4] |= {"rules_secondary": "new"}
    rows[8] |= {"floor_strike": "80"}
    out = check([*rows, {**rows[1], "ticker": "Z", "event_ticker": "OTHER-30JUL01"}])
    assert out["gaps"] == {"contracts_incomplete": ["2030-07-01", "2030-07-02", "2030-07-03"], "not_settled": 1, "other_fingerprint": 1, "unreadable": 1}
    assert check([m for m in markets() if m["strike_type"] != "less"])["gaps"]["missing_fingerprints"]


def test_days_outside_the_range_are_only_counted():
    out = check(last=DAYS[1])
    assert (out["status"], out["contracts"], out["outside_range"]) == ("complete", 8, 8)


# ---- 分页 ----


def without(n):
    return lambda p: p.pop(n)


@pytest.mark.parametrize(("change", "why"), [
    (lambda p: p[0].update(cursor="more"), "page_missing:/markets"),  # 末页仍有 cursor，而已见的桶都齐
    (lambda p: p[2].update(cursor="more"), "page_missing:/historical/markets"),
    (lambda p: p[2].update(cursor="a/b="), "cursor_loop"),
    (lambda p: p.append(page(tool.PAST, [], start="far")), "page_unlinked"),
    (lambda p: p.append(page(tool.LIVE, [])), "page_repeated"),
    (lambda p: p.append({**page(tool.LIVE, []), "url": API + "/events?series_ticker=SYNHIGH"}), "other_endpoint"),
    (lambda p: p.append(page(tool.LIVE, [], start="x", series_ticker="OTHER")), "other_request"),
    (lambda p: p.append(page(tool.LIVE, [], start="x", status="settled")), "other_request"),
    (lambda p: p[0].update(fetched_ns=9), "history_fetched_before_live"),
])  # fmt: skip
def test_pages_not_proven_complete_are_a_gap_even_when_every_bucket_is_there(change, why):
    pages = paged(markets())
    change(pages)
    out = check(pages=pages)
    assert out["status"] == "incomplete" and out["gaps"] == {"pages_unproven": [why]}


def test_a_skipped_inner_page_is_a_gap():
    live, one, two = paged(markets())
    one, middle = {**one, "cursor": "m"}, page(tool.PAST, [], start="m", cursor="a/b=")
    assert check(pages=[live, one, middle, two])["status"] == "complete" and check(pages=[two, middle, one, live])["status"] == "complete"
    assert check(pages=[live, one, two])["gaps"] == {"pages_unproven": ["page_missing:/historical/markets", "page_unlinked"]}


def test_both_sources_are_needed_and_each_contract_must_be_in_its_own():
    live, *past = paged(markets())
    assert check(pages=past)["gaps"]["pages_unproven"] == ["page_missing:/markets"]
    everything = [page(tool.LIVE, markets()), page(tool.PAST, [])]
    assert check(pages=everything)["gaps"] == {"not_in_expected_source": 4}  # 首日的四份已过分界，应在历史接口


# ---- 日报 ----


def test_reports_are_ordered_by_issue_time_not_by_file_order():
    late = product(DAYS[0], 85, at=(DAYS[0] + timedelta(2), "1200"), mark=" CCA")
    for reports in ([late, *texts()], [*texts(), late], texts()[::-1] + [late]):
        out = check(reports=reports)
        assert out["status"] == "complete" and out["days"]["formal_was_revised"] == 1


def test_a_final_value_taken_from_a_later_correction_is_a_contradiction():
    reports = [*texts(d2=78), product(DAYS[1], 80, at=(DAYS[1] + timedelta(1), "2011"), mark=" CCA")]
    out = check(reports=reports)
    assert out["status"] == "contradicted" and out["contradictions"] == {"differs_from_first_formal": ["2030-07-02"]}


@pytest.mark.parametrize(("at", "seen_as"), [
    ((DAYS[1] - timedelta(1), "2030"), 1), ((DAYS[1], "0359"), 1),  # 前一天签发；UTC 已到当天而当地还是前一天
    ((DAYS[1], "0401"), 0), ((DAYS[1] + timedelta(1), "0359"), 0),  # 当地当天的首尾
    ((DAYS[1] + timedelta(1), "0401"), 1),
])  # fmt: skip
def test_a_report_for_today_must_be_issued_on_that_local_day(at, seen_as):
    out = check(reports=[*texts(), product(DAYS[1], 70, formal=False, at=at)])
    assert (out["status"], out["gaps"]) == (("incomplete", {"unreadable_reports": 1}) if seen_as else ("complete", {}))


def test_two_different_first_reports_of_the_same_moment_are_ambiguous():
    assert check(reports=[*texts(), product(DAYS[0], 85, mark=" CCA")])["gaps"] == {"first_formal_ambiguous": ["2030-07-01"]}


@pytest.mark.parametrize("last", [[], [product(DAYS[3], "MM")], [product(DAYS[3], 84, formal=False)], [product(DAYS[3], 84, code="CLIOTH")]])
def test_a_day_without_a_formal_value_is_a_gap(last):
    assert check(reports=texts(skip=DAYS[3:]) + last)["gaps"] == {"no_formal_report": ["2030-07-04"]}


@pytest.mark.parametrize("bad", [product(DAYS[0], 79, at=(DAYS[0], "2030")), product(DAYS[0], 79, formal=False, at=(DAYS[0] + timedelta(1), "0617")),
                                 product(DAYS[0], 79).replace("MAXIMUM", "HIGHEST"), product(DAYS[0], 79, at=(DAYS[0] + timedelta(20), "0617"))])  # fmt: skip
def test_a_report_whose_kind_or_time_is_unclear_is_a_gap(bad):
    assert check(reports=[*texts(), bad])["gaps"] == {"unreadable_reports": 1}


# ---- 观测与日界 ----


NEXT = DAYS[1]
LATE, NIGHT = (NEXT, "0430"), (DAYS[0], "0430")  # 04:30Z 是夏令时当日 0:30，标准时前一日 23:30


def test_an_observation_above_the_final_value_under_one_boundary_rules_that_one_out():
    out = check(observed=obs((*LATE, 28.9)))  # 84.0 度，高于前后两天的最终值
    assert out["status"] == "contradicted" and out["contradictions"] == {"rules_out_standard_day": ["2030-07-01"]} and out["day_boundary"]["rules_out_civil_day"] == ["2030-07-02"]
    out = check(observed=obs((*NIGHT, 26.5)))  # 最低可能 79.61 度，最终值 79
    assert out["status"] == "complete" and out["day_boundary"]["rules_out_civil_day"] == ["2030-07-01"]
    out = check(observed=obs((*NIGHT, 26.4), (*NIGHT, None)))  # 最低可能 79.43 度，不足以排除
    assert out["status"] == "complete" and out["day_boundary"]["rules_out_civil_day"] == [] and out["day_boundary"]["observations_missing"] == 1


def test_an_observation_above_the_final_value_under_both_boundaries_is_unexplained():
    out = check(observed=obs((DAYS[0], "1800", 28.0)))
    assert (out["status"], out["gaps"], out["contradictions"], out["day_boundary"]["above_under_both"]) == ("unexplained", {}, {}, ["2030-07-01"])


@pytest.mark.parametrize(("celsius", "low"), [(21.0, "69.71"), (-1.7, "28.85"), ("21", "68.9"), ("M05", "22.1"), (None, None)])
def test_a_reading_is_the_lowest_value_the_message_allows(celsius, low):
    """整数摄氏度换算出的华氏值有近一度误差，不能当精确值用。"""
    assert tool.reading(metar(DAYS[0], "1800", celsius)) == (None if low is None else Decimal(low))


def test_a_whole_degree_message_does_not_contradict_a_value_within_its_precision():
    assert check(observed=obs((DAYS[0], "1800", "26")))["status"] == "complete"  # 26 度换算为 78.8，实际在 77.9 与 79.7 之间
    assert check(observed=obs((DAYS[0], "1800", "27")))["status"] == "unexplained"  # 至少 79.7，高于 79.5


@pytest.mark.parametrize("bad", ["KOTH 011800Z AUTO CLR 20/10 A3000 RMK AO2 T02000100", "KTST 011800Z AUTO CLR 99/10 A3000 RMK AO2", ""])
def test_an_invalid_message_is_a_gap_apart_from_a_missing_reading(bad):
    out = check(observed=[*obs(), {"station": "TST", "valid": "2030-07-01 18:00", "metar": bad}])
    assert out["status"] == "incomplete" and out["gaps"] == {"invalid_observations": 1} and out["day_boundary"]["observations_missing"] == 0


def test_missing_observations_are_a_gap():
    assert check(observed=[])["gaps"] == {"observations_incomplete": [str(d) for d in DAYS]}
    assert check(observed=obs(skip={(DAYS[0], 23)}))["gaps"] == {"observations_incomplete": ["2030-07-02"]}  # 民用日独有的一小时
    assert check(observed=obs(skip={(DAYS[0], h) for h in range(5)}))["gaps"] == {"observations_incomplete": ["2030-07-01"]}


def moved(start):
    """把四天的合成样本整体移到另一个日期，返回 (合约, 日报, 观测) 的取法。"""
    return [start + timedelta(n) for n in range(4)]


@pytest.mark.parametrize(("start", "summer"), [(date(2030, 1, 7), 0), (date(2030, 11, 1), 3), (date(2030, 3, 8), 2), (date(2030, 7, 1), 4)])
def test_days_with_two_different_boundaries_need_observations(monkeypatch, start, summer):
    """2030 年夏令时为 3 月 10 日至 11 月 3 日。冬季两种日界相同，不需观测；换季日的民用日是 23 或 25 小时，不能简单平移一小时。"""
    days = moved(start)
    monkeypatch.setattr(sys.modules[__name__], "DAYS", days)
    monkeypatch.setattr(sys.modules[__name__], "FINAL", dict(zip(days, FINAL.values(), strict=True)))
    kw = {"rows": markets(days), "reports": texts(), "first": days[0], "last": days[-1], "pages": [page(tool.LIVE, markets(days)), page(tool.PAST, [])]}
    monkeypatch.setattr(sys.modules[__name__], "CUTOFF", "2030-01-01T00:00:00Z")
    out = check(observed=obs(), **kw)
    assert (out["status"], out["timezone"], out["day_boundary"]["summer_days"]) == ("complete", "America/New_York", summer)
    assert check(observed=[], **kw)["status"] == ("incomplete" if summer else "complete")


def test_the_civil_day_follows_the_clock_on_the_day_it_changes():
    zone, five = tool.ZoneInfo("America/New_York"), timedelta(hours=-5)
    at = lambda d, t: tool.highs([seen(d, t, 20.0)], "KTST", five, zone)[:2]  # noqa: E731
    fall, spring = date(2030, 11, 3), date(2030, 3, 10)
    assert [list(x) for x in at(fall, "0430")] == [[fall - timedelta(1)], [fall]] and [list(x) for x in at(fall + timedelta(1), "0430")] == [[fall], [fall]]
    assert [list(x) for x in at(spring, "0430")] == [[spring - timedelta(1)]] * 2 and [list(x) for x in at(spring + timedelta(1), "0430")] == [[spring], [spring + timedelta(1)]]


def test_a_registered_offset_unlike_the_station_zone_is_refused(monkeypatch):
    monkeypatch.setitem(tool.ZONES, "KTST", "America/Chicago")
    with pytest.raises(ValueError):
        check()


def test_observations_of_another_station_are_refused():
    with pytest.raises(ValueError):
        check(observed=[{**r, "station": "LGA"} for r in obs()])


# ---- 最终值 ----


def test_contradictory_results_and_final_values_are_named():
    rows = markets()
    rows[1]["result"] = "yes"
    rows[4]["expiration_value"] = "80.50"
    out = check(rows)
    assert out["status"] == "contradicted" and out["contradictions"] == {"markets_disagree": ["2030-07-02"], "result_disagrees": [rows[1]["ticker"]]}


# ---- 命令行 ----


@pytest.fixture
def manifest(tmp_path):
    pages = paged(markets())
    files = {
        "cutoff": [json.dumps({"market_settled_ts": CUTOFF})], "series": [json.dumps({"series": SERIES})], "markets": [json.dumps({"markets": p["markets"], "cursor": p["cursor"]}) for p in pages],
        "reports": ["".join(texts())], "observations": ["station,valid,metar\n" + "".join(f"{r['station']},{r['valid']},{r['metar']}\n" for r in obs())],
    }  # fmt: skip
    out = {}
    for role, parts in files.items():
        out[role] = []
        for n, text in enumerate(parts):
            (tmp_path / f"{role}{n}").write_bytes(text.encode())
            out[role].append({"path": f"{role}{n}", "url": pages[n]["url"] if role == "markets" else "https://example.invalid/", "fetched_at": "2030-07-06T00:00:00Z", "sha256": hashlib.sha256(text.encode()).hexdigest()})
    out = {k: v if k == "markets" else v[0] for k, v in out.items()}

    def run(change=lambda m: None):
        listed = json.loads(json.dumps(out))
        change(listed)
        (tmp_path / "m.json").write_text(json.dumps(listed), "utf-8")
        return tool.main(["--manifest", str(tmp_path / "m.json"), "--series", "SYNHIGH", "--from", "2030-07-01", "--to", "2030-07-04"])

    return run


def test_command_line_records_the_frozen_inputs(manifest, capsys):
    assert manifest() == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "complete" and [(i["role"], i.get("rows"), i.get("more_pages")) for i in out["inputs"]] == [("cutoff", None, None), ("series", None, None), ("markets", 12, False), ("markets", 2, True), ("markets", 2, False), ("reports", None, None), ("observations", None, None)]


def test_a_dropped_page_is_diagnostic_only(manifest, capsys):
    assert manifest(lambda m: m["markets"].pop()) == 3 and json.loads(capsys.readouterr().out)["status"] == "incomplete"


@pytest.mark.parametrize("where", [0, 2])
@pytest.mark.parametrize("cursor", [None, False, 0, NEVER := object()])
def test_a_last_page_must_say_so_with_an_empty_string(manifest, tmp_path, capsys, where, cursor):
    """缺字段、空值、false、0 都不等于末页，即使桶已齐全、摘要也已更新。"""
    def change(m):
        entry = m["markets"][where]
        body = json.loads((tmp_path / entry["path"]).read_text())
        body = {"markets": body["markets"]} | ({} if cursor is NEVER else {"cursor": cursor})
        (tmp_path / entry["path"]).write_text(json.dumps(body))
        entry["sha256"] = hashlib.sha256((tmp_path / entry["path"]).read_bytes()).hexdigest()

    assert manifest(change) == 3 and json.loads(capsys.readouterr().out)["gaps"] == {"pages_unproven": ["cursor_invalid"]}


def test_the_zone_cannot_be_chosen_by_the_caller(manifest, capsys):
    assert manifest() == 0 and json.loads(capsys.readouterr().out)["timezone"] == "America/New_York"
    with pytest.raises(SystemExit):
        tool.main(["--timezone", "UTC"])


@pytest.mark.parametrize("change", [lambda m: m["reports"].update(sha256="0" * 64), lambda m: m["reports"].pop("fetched_at"), lambda m: m["reports"].update(fetched_at="昨天"), lambda m: m["markets"].clear(), lambda m: m.pop("series")])
def test_an_unusable_manifest_is_refused(manifest, capsys, change):
    assert manifest(change) == 1
    said = capsys.readouterr()
    assert not said.out and said.err.startswith("输入不可用: ")
