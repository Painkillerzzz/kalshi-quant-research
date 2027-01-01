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
            "floor_strike": json.loads(target), "expiration_value": final, "strike_type": "greater_or_equal", "market_type": "binary", "notional_value_dollars": "1.0000", "settlement_bounds_type": "default",
            "rules_primary": f"If the simple average of the sixty seconds of BRTI before {phrase(end)} is at least {goal}, then Yes.", "rules_secondary": "", **kw}  # fmt: skip


@pytest.fixture
def check(tmp_path, capsys, monkeypatch):
    source = {"settlement_sources": [{"name": "CF Benchmarks"}]}
    both = [template(loads(json.dumps(market(1, fixed=f))), source).fingerprint for f in (False, True)]
    rule = next(a for a in APPROVALS if a.series_ticker == "KXBTC15M")

    def go(rows, registered=both, **kw):
        approvals = [replace(rule, template_fingerprint=f) for f in registered]
        monkeypatch.setattr(tool.summary, "__defaults__", (approvals,))
        with SegmentStore(tmp_path / "c", environment="synthetic") as s:
            capture(s, rows, **kw)
        code = tool.main(["--catalog-dir", str(tmp_path / "c"), "--from", iso(FIRST), "--to", iso(LAST)])
        text = capsys.readouterr().out
        return code, json.loads(text), text

    go.prints = both
    return go


def test_both_wordings_are_counted_apart_and_no_value_is_printed(check):
    code, out, text = check([market(1, "123.45", "100.10"), market(2, "99.99", result="no"), market(3), market(4, "100.01", fixed=True)])
    a, b = (out["fingerprints"][f] for f in check.prints)
    assert code == 0 and (a["contracts"], a["compared"], a["contradictions"], a["equal_yes"], a["equal_no"]) == (3, 3, 0, 1, 0) and (b["contracts"], b["status"]) == (1, "proposed")
    assert not any(v in text for v in ("123.45", "100.1", "99.99", "100.01"))


@pytest.mark.parametrize(("row", "counted"), [
    (market(1, "100.01", result="no"), "contradictions"),
    (market(1, "99.99", result="yes"), "contradictions"),
    (market(1, result="no"), "contradictions"),  # 相等而判 NO
])
def test_a_result_against_the_published_values_is_a_contradiction(check, row, counted):
    code, out, _ = check([row, market(2)])
    assert code == 3 and out["fingerprints"][check.prints[0]][counted] == 1


def test_an_unregistered_wording_or_an_unreadable_rule_is_not_passed_over(check):
    code, out, _ = check([market(1), market(2, fixed=True), market(3, rules_primary="")], registered=check.prints[:1])
    assert code == 3 and out["unregistered"] == 2 and out["fingerprints"][check.prints[1]]["status"] == "unregistered" and out["fingerprints"]["unreadable"]["contracts"] == 1


def test_missing_values_are_counted_and_not_compared(check):
    code, out, _ = check([market(1), market(2, final=""), market(3, floor_strike=None)])
    g = out["fingerprints"][check.prints[0]]
    assert code == 0 and (g["contracts"], g["compared"], g["unpublished"]) == (3, 1, 2)


@pytest.mark.parametrize("how", [{"drop": (2,)}, {"asked": LAST - 60}])
def test_a_list_that_did_not_reach_the_end_or_began_too_early_is_not_complete(check, how):
    code, out, _ = check([market(1)], live=[market(2)], **how)
    assert code == 3 and not out["catalog_complete"]


def test_contracts_outside_the_range_or_not_final_are_left_out(check):
    code, out, _ = check([market(1), market(9), market(2, status="determined")])
    assert code == 3 and out["contracts"] == 1 and out["skipped"] == {"not_final": 1}
