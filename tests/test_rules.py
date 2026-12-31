"""规则模板：正常换期指纹不变，含义改变指纹必变。规则文本全部为合成。"""

from decimal import Decimal

import pytest

from kqr.catalog.rules import DefinitionInvalid, climate_window, settles_yes, template
from kqr.catalog.types import DailyHighRule
from kqr.core.canonical import utc_ns

SERIES = {"ticker": "SYNHIGH", "settlement_sources": [{"name": "Synthetic Weather", "url": "https://example.invalid"}]}
INDEX = {"ticker": "SYNBTC", "settlement_sources": [{"name": "Synthetic Index", "url": "https://example.invalid"}]}


def high(day="30JAN01", long="January 01, 2030", short="Jan 1, 2030", kind="between", floor=42, cap=43, says=None, **kw):
    phrase = {"between": f"between {floor}-{cap}°", "less": f"less than {cap}°", "greater": f"greater than {floor}°"}[kind]
    row = {
        "ticker": f"SYNHIGH-{day}-X", "event_ticker": f"SYNHIGH-{day}", "market_type": "binary", "strike_type": kind, "notional_value_dollars": "1.0000",
        "settlement_bounds_type": "default", "open_time": "2029-12-31T15:00:00Z", "close_time": "2030-01-02T04:59:00Z",
        "rules_primary": says or f"If the maximum temperature recorded at Testville (CLITST) for {short}, is {phrase} fahrenheit according to Synthetic Weather, then Yes.",
        "rules_secondary": "Preliminary data may be rounded.",
        "early_close_condition": f"Trading ends 11:59 PM local time on {long}; expires 7:00 AM ET after data for {long}, or one week after {long}.",
        **({"floor_strike": floor} if kind != "less" else {}), **({"cap_strike": cap} if kind != "greater" else {}), **kw,
    }  # fmt: skip
    return row


def btc(close="30JAN011000", said="10:00 AM EST on Jan 1, 2030", before="9:45 AM EST on January 1, 2030", **kw):
    return {
        "ticker": f"SYNBTC-{close}-00", "event_ticker": f"SYNBTC-{close}", "market_type": "binary", "notional_value_dollars": "1.0000", "settlement_bounds_type": "default",
        "open_time": "2030-01-01T14:45:00Z", "close_time": "2030-01-01T15:00:00Z",
        "rules_primary": f"If the simple average of the sixty seconds of BRTI before {said} is at least the simple average of the sixty seconds of BRTI before {before}, then Yes.",
        "rules_secondary": "60 prices are collected and rounded to the nearest 2 decimal places.", **kw,
    }  # fmt: skip


def fp(row, series=SERIES):
    return template(row, series).fingerprint


def test_rolling_to_another_day_or_strike_keeps_the_fingerprint():
    base = fp(high())
    assert base == fp(high("30FEB11", "February 11, 2030", "Feb 11, 2030", floor=-3, cap=-2))
    assert base == fp(high("30SEP07", "September 07, 2030", "Sep 7, 2030", floor=7, cap=8))  # 行权价与条款里的 7:00 相同也不混淆
    t = template(high(), SERIES)
    assert (t.station_or_index, t.comparison, t.payout_model, t.strike_unit, t.market_day) == ("CLITST", "between", "binary_1usd", "degF", "2030-01-01")
    assert "{floor}" in t.normalized_rule and "2030" not in t.normalized_rule


def test_rolling_the_index_contract_across_noon_midnight_and_dst():
    a = template(btc(), INDEX)
    noon = btc("30JAN011200", "12:00 PM EST on Jan 1, 2030", "11:45 AM EST on January 1, 2030", open_time="2030-01-01T16:45:00Z", close_time="2030-01-01T17:00:00Z")
    midnight = btc("30JAN020000", "12:00 AM EST on Jan 2, 2030", "11:45 PM EST on January 1, 2030", open_time="2030-01-02T04:45:00Z", close_time="2030-01-02T05:00:00Z")
    summer = btc("30JUL011000", "10:00 AM EDT on Jul 1, 2030", "9:45 AM EDT on July 1, 2030", open_time="2030-07-01T13:45:00Z", close_time="2030-07-01T14:00:00Z")
    assert {fp(x, INDEX) for x in (noon, midnight, summer)} == {a.fingerprint}
    assert (a.station_or_index, a.comparison, a.strike_unit, a.market_day) == ("BRTI", "greater_or_equal", "USD", None)


def test_strike_becoming_known_or_closing_early_does_not_change_the_meaning():
    assert fp(btc(), INDEX) == fp(btc(strike_type="greater_or_equal", floor_strike=Decimal("60000.00"), close_time="2030-01-01T14:55:00Z"), INDEX)


@pytest.mark.parametrize("change", [
    {"rules_primary": high()["rules_primary"].replace("CLITST", "CLIOTH")},
    {"rules_primary": high()["rules_primary"].replace("Synthetic Weather", "Another Agency")},
    {"rules_primary": high()["rules_primary"].replace("42-43", "42-44")},  # 文本与结构化行权价不一致
    {"rules_primary": high()["rules_primary"].replace("Jan 1,", "Jan 2,")},  # 文本日期与代码不一致
    {"rules_primary": high()["rules_primary"].replace("maximum", "minimum")},
    {"rules_secondary": "Preliminary data may be rounded. New clause."},
    {"early_close_condition": high()["early_close_condition"].replace("7:00", "8:00")},
    {"strike_type": "greater"},  # 与文本所写的比较方式矛盾
    {"settlement_bounds_type": "floor"},
])  # fmt: skip
def test_any_change_of_meaning_changes_the_fingerprint(change):
    assert fp(high(**change)) != fp(high())


def test_sources_and_their_priority_are_part_of_the_meaning():
    two = [{"name": "A"}, {"name": "B"}]
    assert len({fp(high()), fp(high(), {**SERIES, "settlement_sources": two}), fp(high(), {**SERIES, "settlement_sources": two[::-1]})}) == 3


def test_a_fixed_target_is_replaced_whatever_its_trailing_zeros():
    fixed = lambda text, value: fp(btc(rules_primary=f"If the simple average of the sixty seconds of BRTI before 10:00 AM EST on Jan 1, 2030 is at least {text}, then Yes.", floor_strike=Decimal(value)), INDEX)  # noqa: E731
    assert fixed("60838.40", "60838.4") == fixed("61000.00", "61000") == fixed("61000.25", "61000.25") != fixed("60838.41", "60838.4")


def test_swapping_the_two_windows_is_not_normalised_away():
    assert fp(btc(said="9:45 AM EST on Jan 1, 2030", before="10:00 AM EST on January 1, 2030"), INDEX) != fp(btc(), INDEX)


@pytest.mark.parametrize("bad", [{"market_type": "weird"}, {"notional_value_dollars": "2.0000"}, {"rules_primary": ""}, {"rules_primary": None}, {"settlement_bounds_type": "new"}, {"floor_strike": "42"}, {"floor_strike": True}])
def test_unknown_required_fields_are_refused(bad):
    with pytest.raises(DefinitionInvalid):
        template(high(**bad), SERIES)
    for s in ({}, {"settlement_sources": []}, {"settlement_sources": [{"name": ""}]}):
        with pytest.raises(DefinitionInvalid):
            template(high(), s)


def test_comparison_edges():
    yes = lambda kind, lo, hi, x: settles_yes(kind, lo, hi, Decimal(x))  # noqa: E731
    assert [yes("between", "46", "47", x) for x in ("45.9", "46", "47", "47.5", "48")] == [False, True, True, False, False]
    assert [yes("greater", "49", None, x) for x in ("49", "49.1")] == [False, True]
    assert [yes("less", None, "42", x) for x in ("42", "41.9")] == [False, True]
    assert [yes("greater_or_equal", "60000", None, x) for x in ("59999.99", "60000.00")] == [False, True]
    for bad in (("greater", None, None), ("between", "1", None), ("less", "1", None), ("other", "1", "2")):
        with pytest.raises(ValueError):
            settles_yes(*bad, Decimal(1))


def test_climate_day_follows_standard_time_all_year():
    rule = DailyHighRule("m", "W3", "CLITST", "KTST", -5 * 3600, "degF", "assumed_local_standard", "inferred", "S")
    assert climate_window(rule, "2030-01-01") == (utc_ns("2030-01-01T05:00:00Z"), utc_ns("2030-01-02T05:00:00Z"))
    assert climate_window(rule, "2030-07-01") == (utc_ns("2030-07-01T01:00:00-04:00"), utc_ns("2030-07-02T01:00:00-04:00"))
