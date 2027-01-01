"""KXBTC15M 规则映射核对：只输出份数。合约全部合成。"""

import importlib.util
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from test_reconcile_btc15m_tool import FIRST, QUARTER, capture

from kqr.catalog.mappings import APPROVALS
from kqr.catalog.rules import template
from kqr.core.canonical import loads
from kqr.ingest.segments import SegmentStore

spec = importlib.util.spec_from_file_location("check_btc15m_rules", Path(__file__).parents[1] / "tools/check_btc15m_rules.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

LAST = FIRST + 8 * QUARTER
iso = lambda s: f"{datetime.fromtimestamp(s, UTC):%Y-%m-%dT%H:%M:%SZ}"  # noqa: E731


def phrase(s):
    return f"{datetime.fromtimestamp(s, ZoneInfo('America/New_York')):%-I:%M %p %Z on %b %-d, %Y}"


def market(n, final="100.00", target="100.00", result="yes", fixed=False, **kw):
    """第 n 个刻钟。fixed 为目标价直接写作数字的那种文本。"""
    end = FIRST + n * QUARTER
    goal = target if fixed else f"the simple average of the sixty seconds of BRTI before {phrase(end - QUARTER)}"
    event = f"{datetime.fromtimestamp(end, ZoneInfo('America/New_York')):KXBTC15M-%y%b%d%H%M}".upper()
    return {"ticker": f"{event}-00", "event_ticker": event, "open_time": iso(end - QUARTER), "close_time": iso(end), "settlement_ts": iso(end + 5), "status": "finalized", "result": result,
            "floor_strike": json.loads(target), "expiration_value": final, "strike_type": "greater_or_equal", "market_type": "binary", "notional_value_dollars": "1.0000", "settlement_value_dollars": "1.0000" if result == "yes" else "0.0000", "settlement_bounds_type": "default",
            "rules_primary": f"If the simple average of the sixty seconds of BRTI before {phrase(end)} is at least {goal}, then Yes.", "rules_secondary": "", **kw}  # fmt: skip


@pytest.fixture
def check(tmp_path, capsys, monkeypatch):
    series = {"ticker": "KXBTC15M", "settlement_sources": [{"name": "CF Benchmarks"}], "contract_terms_url": "https://example.invalid/t.pdf"}
    both = [template(loads(json.dumps(market(1, fixed=f))), series).fingerprint for f in (False, True)]
    rule = replace(next(a for a in APPROVALS if a.series_ticker == "KXBTC15M"), environment="synthetic", terms_sha256="a" * 64)

    def go(*rows, registered=both, more=(), series=series, key=None, **kw):
        """rows 为一次采集的历史侧内容；more 为同一目录里的其他采集。"""
        monkeypatch.setattr(tool.summary, "__defaults__", ([replace(rule, template_fingerprint=f, **key or {}) for f in registered],))
        with SegmentStore(tmp_path / "c", environment="synthetic") as s:
            capture(s, list(rows), **kw)
            for other in more:
                capture(s, other.pop("rows"), **other)
        with SegmentStore(tmp_path / "f", environment="synthetic") as s:
            s.append({"kind": "rest_page", "source": "kalshi_rest", "path": "/series/KXBTC15M", "params": {}, "received_at_ns": LAST * 10**9, "raw": json.dumps({"series": series})})
            s.append({"kind": "contract_terms", "source": "kalshi_terms", "url": "https://example.invalid/t.pdf", "blob_sha256": "a" * 64, "size_bytes": 1, "received_at_ns": LAST * 10**9})
        code = tool.main(["--catalog-dir", str(tmp_path / "c"), "--reference-dir", str(tmp_path / "f"), "--from", iso(FIRST), "--to", iso(LAST)])
        text = capsys.readouterr().out
        return code, json.loads(text or "null"), text

    go.prints, go.series = both, series
    return go


def test_both_wordings_are_counted_apart_and_no_value_is_printed(check):
    code, out, text = check(market(1, "123.45", "100.10"), market(2, "99.99", result="no"), market(3), market(4, "100.01", fixed=True))
    a, b = (out["fingerprints"][f] for f in check.prints)
    assert code == 0 and (a["contracts"], a["compared"], a["contradictions"], a["equal_yes"], a["equal_no"]) == (3, 3, 0, 1, 0) and (b["contracts"], b["status"]) == (1, "proposed")
    assert not any(v in text for v in ("123.45", "100.1", "99.99", "100.01"))


@pytest.mark.parametrize(("row", "counted"), [
    (market(1, "100.01", result="no"), "contradictions"),
    (market(1, "99.99", result="yes"), "contradictions"),
    (market(1, result="no"), "contradictions"),  # 相等而判 NO
])
def test_a_result_against_the_published_values_is_a_contradiction(check, row, counted):
    code, out, _ = check(row, market(2))
    assert code == 3 and out["fingerprints"][check.prints[0]][counted] == 1


def test_an_unregistered_wording_or_an_unreadable_rule_is_not_passed_over(check):
    code, out, _ = check(market(1), market(2, fixed=True), market(3, rules_primary=""), registered=check.prints[:1])
    assert code == 3 and out["unregistered"] == 2 and out["fingerprints"][check.prints[1]]["status"] == "unregistered" and out["fingerprints"]["unreadable"]["contracts"] == 1


def test_missing_values_are_counted_and_not_compared(check):
    code, out, _ = check(market(1), market(2, final=""), market(3, floor_strike=None))
    g = out["fingerprints"][check.prints[0]]
    assert code == 0 and (g["contracts"], g["compared"], g["unpublished"]) == (3, 1, 2)


@pytest.mark.parametrize(("how", "elsewhere"), [({"drop": (2,)}, 1), ({"asked": LAST - 60}, 2)])
def test_a_list_that_did_not_reach_the_end_or_began_too_early_proves_nothing(check, how, elsewhere):
    code, out, _ = check(market(1), live=[market(2)], **how)
    assert (code, out["run"], out["contracts"], out["outside_run"]["missing"]) == (3, None, 0, elsewhere)


def test_only_the_pages_of_the_chosen_complete_run_are_counted(check):
    """走完的那次在范围内没有合约，中断的另一次才有一份相符的：不能互相背书。"""
    code, out, _ = check(market(9), more=[{"rows": [market(1)], "run": "broken", "drop": (3,), "asked": FIRST + 95000}])
    assert (code, out["run"]["run_id"], out["contracts"], out["outside_run"]["missing"]) == (3, "r", 0, 1)


def test_the_latest_complete_run_is_chosen_and_an_earlier_one_must_add_nothing(check):
    later = {"rows": [market(1), market(2)], "run": "later", "asked": FIRST + 95000}
    code, out, _ = check(market(1), more=[later])
    assert (code, out["run"]["run_id"], out["run"]["pages"], out["contracts"], out["outside_run"]["missing"]) == (0, "later", 2, 2, 0)


NEW = {"run": "s", "asked": FIRST + 80000}  # 早于所选采集的另一次


@pytest.mark.parametrize(("rows", "found"), [
    ([market(2, status="active", result="", settlement_ts=None)], {"observed": 1, "missing": 1}),  # 链外只见到、且未终态
    ([market(2, status="determined")], {"observed": 1, "missing": 1}),
    ([market(1, close_time=iso(FIRST + 99 * QUARTER))], {"observed": 1, "final": 1, "moved": 1, "changed": 1}),
    ([market(1, close_time="x", status="active", result="")], {"observed": 1, "moved": 1}),
    ([market(1, "100.01")], {"observed": 1, "final": 1, "changed": 1}),
    ([market(1, event_ticker="OTHER-1")], {"unreadable": 1}),
])  # fmt: skip
def test_what_other_pages_saw_must_agree_with_the_chosen_run(check, rows, found):
    code, out, _ = check(market(1), more=[{"rows": rows, **NEW}])
    assert (code, out["run"]["run_id"], out["contracts"]) == (3, "r", 1)
    assert {k: v for k, v in out["outside_run"].items() if v} == found


def test_a_contract_the_chosen_run_moved_out_of_range_is_not_hidden_by_its_name(check):
    code, out, _ = check(market(1), market(2, close_time=iso(FIRST + 99 * QUARTER)), more=[{"rows": [market(2)], **NEW}])
    assert code == 3 and out["contracts"] == 1 and out["outside_run"]["moved"] == 1 and out["outside_run"]["missing"] == 0


def test_ordinary_progress_and_repeated_pages_are_not_disagreements(check):
    early = {"rows": [market(1, "", result="", status="active", settlement_ts=None), market(9)], **NEW}
    code, out, _ = check(market(1), market(2), more=[early, {"rows": [market(1), market(2)], "run": "again", "asked": FIRST + 85000}])
    assert code == 0 and out["outside_run"] == {"observed": 2, "final": 2, "missing": 0, "moved": 0, "changed": 0, "unreadable": 0, "payout_contradictions": 0, "payout_unreadable": 0}


@pytest.mark.parametrize(("result", "final", "paid", "kind", "code"), [
    ("yes", "100.01", "1.0000", "matches", 0), ("yes", "100.01", "1", "matches", 0), ("no", "99.99", "0.00", "matches", 0),
    ("yes", "100.01", "0.0000", "contradictions", 3), ("no", "99.99", "1.0000", "contradictions", 3), ("yes", "100.01", "0.5000", "contradictions", 3),
    ("yes", "100.01", None, "missing", 0), ("no", "99.99", None, "missing", 0), ("yes", "100.01", "", "unreadable", 3), ("no", "99.99", "", "unreadable", 3),
    ("yes", "100.01", "1e0", "unreadable", 3), ("yes", "100.01", "abc", "unreadable", 3),
    ("yes", "100.01", 1, "unreadable", 3), ("yes", "100.01", 1.0, "unreadable", 3), ("yes", "100.01", "1.0000000", "unreadable", 3), ("no", "99.99", 0, "unreadable", 3), ("no", "99.99", "0", "matches", 0),
    ("yes", "100.01", "1.000000", "matches", 0), ("yes", "100.01", "1.00000", "matches", 0), ("no", "99.99", "0.000000", "matches", 0),
    ("yes", "100.01", "0.999999", "contradictions", 3), ("yes", "100.01", "1.000001", "unreadable", 3), ("no", "99.99", "0.000001", "contradictions", 3), ("no", "99.99", "-0", "unreadable", 3),
])  # fmt: skip
def test_the_published_payout_is_checked_against_the_result(check, result, final, paid, kind, code):
    """公布值、方向与时刻都相符，支付仍可能相反。没有提供与明确矛盾分开计。"""
    got, out, _ = check(market(1, final, result=result, settlement_value_dollars=paid))
    g = out["fingerprints"][check.prints[0]]
    assert got == code and g["contradictions"] == 0 and {k: v for k, v in g.items() if k.startswith("payout_") and v} == {f"payout_{kind}": 1}


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize(("result", "final"), [("yes", "100.01"), ("no", "99.99")])
@pytest.mark.parametrize(("kind", "found"), [("wrong", "payout_contradictions"), ("bad", "payout_unreadable"), ("number", "payout_unreadable"), ("empty", "payout_unreadable"), ("right", None), ("other_form", None), ("absent", None)])
def test_a_bad_payout_is_found_on_either_side_even_when_the_other_gives_none(check, result, final, kind, found, swap):
    """一侧没有提供支付，另一侧给出的仍按它自己的结果核对。没有提供、等值的不同写法都不算错。"""
    right, wrong = ("1.0000", "0.0000") if result == "yes" else ("0.0000", "1.0000")
    paid = {"wrong": wrong, "bad": "abc", "number": int(right[0]), "empty": "", "right": right, "other_form": right[0], "absent": None}[kind]
    chain, other = (market(1, final, result=result, settlement_value_dollars=v) for v in ((paid, None) if swap else (None, paid)))
    code, out, _ = check(chain, more=[{"rows": [other], **NEW}])
    g, outside = out["fingerprints"][check.prints[0]], out["outside_run"]
    at, quiet = (g, outside) if swap else (outside, g)
    assert code == (3 if found else 0) and out["contracts"] == g["contracts"] == outside["observed"] == 1 and outside["changed"] == 0
    for k in ("payout_contradictions", "payout_unreadable"):
        assert (at[k], quiet[k]) == (int(k == found), 0)
    assert g["payout_missing"] == (0 if swap and kind != "absent" else 1)


def test_an_absent_field_is_counted_as_missing_and_never_as_a_match(check):
    row = market(1)
    del row["settlement_value_dollars"]
    code, out, _ = check(row)
    g = out["fingerprints"][check.prints[0]]
    assert (code, g["payout_missing"], g["payout_matches"]) == (0, 1, 0)


def test_a_contract_with_an_unreadable_and_an_opposite_payout_keeps_both_reasons(check):
    rows = [market(1, settlement_value_dollars=v) for v in ("abc", "0.0000")]
    code, out, _ = check(market(1), more=[{"rows": rows, **NEW}])
    assert (code, out["outside_run"]["payout_contradictions"], out["outside_run"]["payout_unreadable"]) == (3, 1, 1)


def test_one_wrong_payout_among_right_ones_is_enough(check):
    """同一页列出同一合约两次，一份支付相反；所选采集给出的则相符。"""
    code, out, _ = check(market(1), more=[{"rows": [market(1), market(1, settlement_value_dollars="0.0000")], **NEW}])
    assert (code, out["outside_run"]["payout_contradictions"], out["outside_run"]["observed"]) == (3, 1, 1)
    assert out["fingerprints"][check.prints[0]]["payout_matches"] == 1


@pytest.mark.parametrize("row", [market(1, ""), market(1, result="void")])
def test_nothing_compared_is_never_a_pass(check, row):
    code, out, _ = check(row)
    assert code == 3 and out["fingerprints"][check.prints[0]]["compared"] == 0


def test_one_wording_without_a_comparison_is_not_covered_by_the_other(check):
    assert check(market(1), market(2, "", fixed=True))[0] == 3


@pytest.mark.parametrize("key", [{"environment": "prod"}, {"series_ticker": "OTHER"}, {"terms_sha256": "b" * 64}])
def test_every_part_of_the_registration_key_is_compared(check, key):
    code, out, _ = check(market(1), key=key)
    assert code == 3 and out["unregistered"] == 1


def test_the_settlement_source_comes_from_the_series_page(check):
    code, out, _ = check(market(1), series=check.series | {"settlement_sources": [{"name": "Other"}]})
    assert code == 3 and out["unregistered"] == 1


def test_a_target_in_the_text_that_differs_from_the_published_strike_is_unregistered(check):
    row = market(2, "100.01", fixed=True)
    code, out, _ = check(market(1), row | {"floor_strike": 100.01})
    assert code == 3 and out["unregistered"] == 1


def test_missing_reference_records_are_an_input_error(check):
    assert check(market(1), series=check.series | {"contract_terms_url": "https://example.invalid/new.pdf"})[0] == 1


def test_contracts_outside_the_range_or_not_final_are_left_out(check):
    code, out, _ = check(market(1), market(9), market(2, status="determined"))
    assert code == 3 and out["contracts"] == 1 and out["skipped"] == {"not_final": 1}
