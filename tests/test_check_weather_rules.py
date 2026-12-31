"""天气规则核对工具：每种不符都须被发现。市场、日报与观测全部合成。"""

import importlib.util
import json
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pytest
from test_rules import SERIES, fp, high

from kqr.catalog.mappings import APPROVALS

spec = importlib.util.spec_from_file_location("check_weather_rules", Path(__file__).parents[1] / "tools/check_weather_rules.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

DAYS = [date(2030, 7, 1) + timedelta(n) for n in range(3)]
FINAL = {DAYS[0]: 80, DAYS[1]: 81, DAYS[2]: 82}  # 行权价固定为 80-81、低于 81、高于 81，三天覆盖边界与两侧


def markets():
    out = []
    for d, value in FINAL.items():
        code, short, long = d.strftime("%y%b%d").upper(), f"{d:%b} {d.day}, {d.year}", f"{d:%B %d, %Y}"
        for kind, floor, cap, yes in (("between", 80, 81, 80 <= value <= 81), ("less", None, 81, value < 81), ("greater", 81, None, value > 81)):
            row = high(code, long, short, kind, floor, cap, expiration_value=f"{value}.00", result="yes" if yes else "no")
            out.append({**row, "ticker": f"SYNHIGH-{code}-{kind}"})
    return out


def product(day, value, formal=True, location="CLITST"):
    when = "YESTERDAY" if formal else "TODAY"
    return f"000 \nCDUS41 KTST 010600\n{location}\n\n...THE TESTVILLE CLIMATE SUMMARY FOR {f"{day:%B}".upper()} {day.day} {day.year}...\n\nTEMPERATURE (F)          \n {when}      \n  MAXIMUM         {value}   1208 AM  99\n  MINIMUM         60\n"


def texts(**changed):
    return "".join(product(d, v - 1, formal=False) + product(d, changed.get(str(d.day), v)) for d, v in FINAL.items())


def obs(*extra):
    return [{"valid": f"{d} 18:00", "tmpf": f"{v}.00"} for d, v in FINAL.items()] + [{"valid": t, "tmpf": v} for t, v in extra]


@pytest.fixture(autouse=True)
def registered(monkeypatch):
    known = [replace(APPROVALS[0], series_ticker="SYNHIGH", template_fingerprint=fp(m)) for m in markets()[:3]]
    monkeypatch.setattr(tool, "APPROVALS", tuple(known))


def check(rows=None, reports=None, observed=None):
    return tool.check("SYNHIGH", SERIES, rows or markets(), reports or texts(), "CLITST", observed or obs(), -5, (DAYS[0], date(2030, 11, 3)))


def test_consistent_evidence_passes_with_samples_on_the_boundary_and_both_sides():
    out, clean = check()
    assert clean and not out["skipped"] and out["final_value_vs_reports"] == {"days": 3, "equals_first_formal": 3, "preliminary_was_different": 3}
    edges = {g["comparison"]: {k: v["count"] for k, v in g["at_or_next_to_strike"].items()} for g in out["fingerprints"].values()}
    assert edges["less"] == {"cap-1..0:yes": 1, "cap:no": 1, "cap+0..1:no": 1} and edges["greater"] == {"floor-1..0:no": 1, "floor:no": 1, "floor+0..1:yes": 1}
    assert edges["between"]["floor:yes"] == edges["between"]["cap:yes"] == edges["between"]["cap+0..1:no"] == 1


def test_a_result_that_contradicts_the_rule_is_named():
    rows = markets()
    rows[1]["result"] = "no"
    out, clean = check(rows)
    assert not clean and [g["result_disagrees"] for g in out["fingerprints"].values() if g["result_disagrees"]] == [[rows[1]["ticker"]]]


def test_the_first_formal_report_is_compared_not_a_preliminary_or_later_one():
    late = texts() + product(DAYS[0], 85)
    out, clean = check(reports=late)
    assert clean and out["final_value_vs_reports"]["formal_was_revised"] == 1
    out, clean = check(reports=texts(**{"2": 85}))
    assert not clean and out["exceptions"] == {"differs_from_first_formal": ["2030-07-02"]}


@pytest.mark.parametrize("reports", [texts(**{"3": "MM"}), "".join(product(d, FINAL[d]) for d in DAYS[:2]) + product(DAYS[2], 82, formal=False),
                                     "".join(product(d, FINAL[d]) for d in DAYS[:2]) + product(DAYS[2], 82, location="CLIOTH")])  # fmt: skip
def test_a_day_without_a_formal_value_is_an_exception(reports):
    out, clean = check(reports=reports)
    assert not clean and out["exceptions"] == {"no_formal_report": ["2030-07-03"]}


def test_only_an_observation_above_the_final_value_rules_out_a_day_boundary():
    # 04:30Z 是夏令时次日 0:30，标准时当日 23:30
    out, clean = check(observed=obs(("2030-07-02 04:30", "84.0")))
    assert not clean and out["day_boundary"]["rules_out_standard_day"] == ["2030-07-01"] and out["day_boundary"]["rules_out_civil_day"] == ["2030-07-02"]
    out, clean = check(observed=obs(("2030-07-01 04:30", "80.6")))
    assert clean and out["day_boundary"]["rules_out_civil_day"] == ["2030-07-01"]
    out, clean = check(observed=obs(("2030-07-01 04:30", "80.5"), ("2030-07-01 12:00", "M")))
    assert clean and out["day_boundary"]["rules_out_civil_day"] == []


def test_other_rows_are_counted_and_missing_fingerprints_fail():
    rows = markets()
    other = [{**rows[0], "ticker": "a", "event_ticker": "OTHER-30JUL01"}, {**rows[0], "ticker": "b", "result": ""}, {**rows[0], "ticker": "c", "rules_secondary": "new"}]
    out, clean = check(rows + other)
    assert clean and out["skipped"] == {"not_settled": 1, "other_fingerprint": 1, "other_series": 1}
    out, clean = check([m for m in rows if m["strike_type"] != "less"])
    assert not clean and len(out["missing_fingerprints"]) == 1


def test_markets_of_one_day_must_share_the_final_value():
    rows = markets()
    rows[0]["expiration_value"] = "80.50"
    out, clean = check(rows)
    assert not clean and out["exceptions"] == {"markets_disagree": ["2030-07-01"]}


def test_command_line(tmp_path, capsys):
    files = {"s": json.dumps({"series": SERIES}), "m": json.dumps({"markets": markets()}), "r": texts(), "o": "valid,tmpf\n" + "".join(f"{r['valid']},{r['tmpf']}\n" for r in obs())}
    for name, text in files.items():
        (tmp_path / name).write_text(text, "utf-8")
    f = lambda n: str(tmp_path / n)  # noqa: E731
    args = ["--series", "SYNHIGH", "--series-file", f("s"), "--markets", f("m"), "--reports", f("r"), "--location", "CLITST", "--observations", f("o"), "--standard-offset-hours", "-5", "--summer", "2030-07-01", "2030-11-03"]
    assert tool.main(args) == 0 and json.loads(capsys.readouterr().out)["final_value_vs_reports"]["days"] == 3
    (tmp_path / "m").write_text("{}", "utf-8")
    assert tool.main(args) == 1 and capsys.readouterr().err == "输入不可用: KeyError\n"
