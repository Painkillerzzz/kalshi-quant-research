"""天气规则核对工具：样本不全、重复矛盾或出现反例时都不得给出 complete。市场、日报与观测全部合成。"""

import hashlib
import importlib.util
import json
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from test_rules import SERIES, fp, high

from kqr.catalog.mappings import APPROVALS

spec = importlib.util.spec_from_file_location("check_weather_rules", Path(__file__).parents[1] / "tools/check_weather_rules.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

EAST = ZoneInfo("America/New_York")
DAYS = [date(2030, 7, 1) + timedelta(n) for n in range(4)]
FINAL = dict(zip(DAYS, (79, 80, 81, 84), strict=True))  # 低于 80；80 至 81；82 至 83；高于 83。各落在边界一侧或边界上


def markets(days=DAYS):
    out = []
    for d in days:
        code, short, long, value = d.strftime("%y%b%d").upper(), f"{d:%b} {d.day}, {d.year}", f"{d:%B %d, %Y}", FINAL[d]
        for name, kind, floor, cap, yes in (("L", "less", None, 80, value < 80), ("B1", "between", 80, 81, 80 <= value <= 81), ("B2", "between", 82, 83, 82 <= value <= 83), ("G", "greater", 83, None, value > 83)):
            out.append({**high(code, long, short, kind, floor, cap, expiration_value=f"{value}.00", result="yes" if yes else "no"), "ticker": f"SYNHIGH-{code}-{name}"})
    return out


def product(day, value, formal=True, code="CLITST", at=None, mark=""):
    """正式日报次日 06:17Z 签发，初步报告当天 20:30Z 签发。at 为 (报头日期, 时分)。"""
    when, line, (sent, hhmm) = ("YESTERDAY", day + timedelta(1), at or (day + timedelta(1), "0617")) if formal else ("TODAY", day, at or (day, "2030"))
    month = lambda d: f"{d:%B}".upper()  # noqa: E731
    return (f"000 \nCDUS41 KTST {sent:%d}{hhmm}{mark}\n{code}\n\nCLIMATE REPORT\n217 AM EDT MON {month(line)[:3]} {line.day:02} {line.year}\n\n"
            f"...THE TESTVILLE CLIMATE SUMMARY FOR {month(day)} {day.day} {day.year}...\n\nTEMPERATURE (F)          \n {when}      \n  MAXIMUM         {value}   1208 AM  99\n  MINIMUM         60\n")  # fmt: skip


def texts(skip=(), **changed):
    return [p for d, v in FINAL.items() if d not in skip for p in (product(d, v - 1, formal=False), product(d, changed.get(f"d{d.day}", v)))]


def obs(*extra, skip=()):
    """标准时每小时 51 分一次，平时 60 度，15 时达到当日最高。"""
    out = []
    for d in (DAYS[0] - timedelta(1), *DAYS):
        for h in range(24):
            if (d, h) not in skip:
                utc = f"{d + timedelta(h + 5 >= 24)} {(h + 5) % 24:02}:51"
                out.append({"station": "TST", "valid": utc, "tmpf": f"{FINAL.get(d, 60) if h == 15 else 60}.00"})
    return out + [{"station": "TST", "valid": t, "tmpf": v} for t, v in extra]


@pytest.fixture(autouse=True)
def registered(monkeypatch):
    weather = next(a for a in APPROVALS if a.series_ticker == "KXHIGHNY")
    rule = replace(weather.rule, climate_code="CLITST", station="KTST")
    monkeypatch.setattr(tool, "APPROVALS", tuple(replace(weather, series_ticker="SYNHIGH", template_fingerprint=f, rule=rule) for f in sorted({fp(m) for m in markets()})))


def check(rows=None, reports=None, observed=None, first=DAYS[0], last=DAYS[-1]):
    return tool.check("SYNHIGH", SERIES, markets() if rows is None else rows, "".join(texts() if reports is None else reports), obs() if observed is None else observed, EAST, first, last)


def test_complete_evidence_covers_the_boundary_and_both_sides():
    out = check()
    assert (out["status"], out["gaps"], out["contradictions"], out["contracts"], out["days"]["equals_first_formal"], out["days"]["preliminary_was_different"]) == ("complete", {}, {}, 16, 4, 4)
    edges = {g["comparison"]: {k: v["count"] for k, v in g["at_or_next_to_strike"].items()} for g in out["fingerprints"].values()}
    assert edges["less"] == {"cap-1..0:yes": 1, "cap:no": 1, "cap+0..1:no": 1} and edges["greater"] == {"floor+0..1:yes": 1}
    assert edges["between"] == {"floor-1..0:no": 2, "floor:yes": 1, "floor+0..1:yes": 1, "cap-1..0:yes": 1, "cap:yes": 1, "cap+0..1:no": 1}
    assert out["day_boundary"] == {"summer_days": 4, "compared": 4, "rules_out_civil_day": [], "rules_out_standard_day": [], "above_under_both": []}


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


def test_only_an_observation_above_the_final_value_rules_out_a_day_boundary():
    # 04:30Z 是夏令时次日 0:30，标准时当日 23:30
    out = check(observed=obs(("2030-07-02 04:30", "84.0")))
    assert out["status"] == "contradicted" and out["contradictions"] == {"rules_out_standard_day": ["2030-07-01"]} and out["day_boundary"]["rules_out_civil_day"] == ["2030-07-02"]
    out = check(observed=obs(("2030-07-01 04:30", "79.6")))
    assert out["status"] == "complete" and out["day_boundary"]["rules_out_civil_day"] == ["2030-07-01"]
    out = check(observed=obs(("2030-07-01 04:30", "79.5"), ("2030-07-01 12:00", "M")))
    assert out["status"] == "complete" and out["day_boundary"]["rules_out_civil_day"] == []


def test_missing_observations_are_a_gap():
    assert check(observed=[])["gaps"] == {"observations_incomplete": [str(d) for d in DAYS]}
    assert check(observed=obs(skip={(DAYS[0], 23)}))["gaps"] == {"observations_incomplete": ["2030-07-02"]}  # 民用日独有的一小时
    assert check(observed=obs(skip={(DAYS[0], h) for h in range(5)}))["gaps"] == {"observations_incomplete": ["2030-07-01"]}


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
    rows, observed = markets(), obs()
    files = {
        "series": [json.dumps({"series": SERIES})], "markets": [json.dumps({"markets": rows[:9], "cursor": "x"}), json.dumps({"markets": rows[9:], "cursor": ""})],
        "reports": ["".join(texts())], "observations": ["station,valid,tmpf\n" + "".join(f"{r['station']},{r['valid']},{r['tmpf']}\n" for r in observed)],
    }  # fmt: skip
    out = {}
    for role, pages in files.items():
        out[role] = []
        for n, text in enumerate(pages):
            (tmp_path / f"{role}{n}").write_bytes(text.encode())
            out[role].append({"path": f"{role}{n}", "url": f"https://example.invalid/{role}?{n}", "fetched_at": "2030-07-06T00:00:00Z", "sha256": hashlib.sha256(text.encode()).hexdigest()})
    out = {k: v if k == "markets" else v[0] for k, v in out.items()}

    def run(change=lambda m: None):
        listed = json.loads(json.dumps(out))
        change(listed)
        (tmp_path / "m.json").write_text(json.dumps(listed), "utf-8")
        return tool.main(["--manifest", str(tmp_path / "m.json"), "--series", "SYNHIGH", "--timezone", "America/New_York", "--from", "2030-07-01", "--to", "2030-07-04"])

    return run


def test_command_line_records_the_frozen_inputs(manifest, capsys):
    assert manifest() == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "complete" and [(i["role"], i.get("rows"), i.get("more_pages")) for i in out["inputs"]] == [("series", None, None), ("markets", 9, True), ("markets", 7, False), ("reports", None, None), ("observations", None, None)]


def test_a_dropped_page_is_diagnostic_only(manifest, capsys):
    assert manifest(lambda m: m["markets"].pop()) == 3 and json.loads(capsys.readouterr().out)["status"] == "incomplete"


@pytest.mark.parametrize("change", [lambda m: m["reports"].update(sha256="0" * 64), lambda m: m["reports"].pop("fetched_at"), lambda m: m["reports"].update(fetched_at="昨天"), lambda m: m["markets"].clear(), lambda m: m.pop("series")])
def test_an_unusable_manifest_is_refused(manifest, capsys, change):
    assert manifest(change) == 1
    said = capsys.readouterr()
    assert not said.out and said.err.startswith("输入不可用: ")
