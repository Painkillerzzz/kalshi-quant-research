"""费用、舍入与累积器。期望值来自官方样例与手算，见 docs/replay-and-ledger.md 第 4 节。"""

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from kqr.ledger.fees import ROUNDING_RULE, FeeUnknown, charge, terms_from_version, terms_over
from kqr.ledger.types import FeeTerms

TERMS = FeeTerms("FV", "0.07", "0.0175", 0, None, "verified")
CASES = json.loads((Path(__file__).parents[1] / "research/examples/fees.synthetic.json").read_text())["cases"]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_published_and_hand_computed_fills(case):
    acc = 0
    for fill, want in zip(case["fills"], case["expected"], strict=True):
        revenue = -fill["price_e4"] * fill["count_e2"]
        got = charge(TERMS, "taker", fill["price_e4"], fill["count_e2"], revenue, acc, case["precision_e6"])
        acc = got.accumulator_e6
        assert {k: getattr(got, k) for k in want} == want


def test_official_accumulator_table_carries_remainder_and_rebates_whole_units():
    """官方表：每笔累积 0.004，第三笔返还 0.01，结转 0.002。系数取 0，由价格造出 0.004 的余数。"""
    free, acc, seen = replace(TERMS, taker_rate="0"), 0, []
    for _ in range(3):
        got = charge(free, "taker", 1600, 10, -16_000, acc, 10_000)  # 0.1 张 0.16，对齐到 -0.02
        acc = got.accumulator_e6
        seen.append((got.rounding_e6, got.rebate_e6, acc))
    # 第三笔本身只多收 0.004，不足以承担 0.01 的返还，按净费非负推后
    assert seen == [(4_000, 0, 4_000), (4_000, 0, 8_000), (4_000, 0, 12_000)]
    got = charge(TERMS, "taker", 5000, 100, -500_000, acc, 10_000)  # 费 0.0175，余 0.0025，合计 0.0145
    assert (got.rounding_e6, got.rebate_e6, got.accumulator_e6) == (2_500, 10_000, 4_500)


def test_net_fee_is_never_negative_and_cash_stays_on_grid():
    for precision in (100, 10_000):
        acc = 0
        for i in range(400):
            p, c = 1 + i * 37 % 9999, 1 + i * 13 % 250
            got = charge(TERMS, "taker", p, c, -p * c, acc, precision)
            assert got.net_fee_e6 >= 0 and got.cash_e6 % precision == 0 and got.accumulator_e6 >= 0
            assert got.cash_e6 == -p * c - got.net_fee_e6
            acc = got.accumulator_e6


def test_accumulator_continues_from_taker_to_maker_fill():
    first = charge(TERMS, "taker", 5500, 100, -550_000, 0, 100)
    second = charge(TERMS, "maker", 5500, 100, -550_000, first.accumulator_e6, 100)
    # maker 模型费 0.00433125 → 0.004332，对齐到 0.5544，余 0.000068，累积 0.000143 返还 0.0001
    assert (second.trade_fee_e6, second.rounding_e6, second.rebate_e6) == (4_332, 68, 100)


def test_maker_without_known_rate_is_unknown_not_free():
    with pytest.raises(FeeUnknown):
        charge(replace(TERMS, maker_rate=None), "maker", 5500, 100, -550_000, 0, 100)


VERSION = dict(
    fee_version_id="V", fee_type="quadratic", multiplier="0.5", taker_coefficient="0.07", maker_coefficient="0.0175",
    maker_multiplier="0", effective_from_ns=5, effective_to_ns=9, rounding_rule=ROUNDING_RULE,
    account_precision_e6=None, status="verified",
)


# 十进制库读得懂，但不是合同所定的普通十进制文本（G3-FEE-09）
ODD_DECIMALS = ("0_1", "0.0_7", " 0.07", "0.07\n", "+0.07", "7e-2", ".07", "0.", "０.07", "0.0700000000001", "10000")


@pytest.mark.parametrize("field", ["taker_coefficient", "maker_coefficient", "multiplier", "maker_multiplier"])
@pytest.mark.parametrize("text", [*ODD_DECIMALS, "NaN", "-0.07", 0.07, 1])
def test_direct_conversion_accepts_only_plain_decimal_text(field, text):
    with pytest.raises(ValueError, match="费率版本"):
        terms_from_version(SimpleNamespace(**VERSION | {field: text}), 100)


@pytest.mark.parametrize("field", ["taker_coefficient", "maker_coefficient", "multiplier"])
def test_only_the_maker_multiplier_may_be_absent(field):
    with pytest.raises(ValueError, match="费率版本"):
        terms_from_version(SimpleNamespace(**VERSION | {field: None}), 100)


def test_terms_from_catalog_version():
    got = terms_from_version(SimpleNamespace(**VERSION), 100)
    assert (Fraction(got.taker_rate), Fraction(got.maker_rate)) == (Fraction("0.035"), 0)
    assert got.taker_rate == "0.035"
    assert (got.effective_from_ns, got.effective_to_ns, got.status) == (5, 9, "verified")


def test_absent_maker_multiplier_leaves_maker_unknown():
    assert terms_from_version(SimpleNamespace(**VERSION | {"maker_multiplier": None}), 100).maker_rate is None


@pytest.mark.parametrize("patch", [{"fee_type": "flat"}, {"rounding_rule": "ceil_cent"}, {"rounding_rule": None}, {"account_precision_e6": 10_000}])
def test_unsupported_version_is_unknown(patch):
    with pytest.raises(FeeUnknown):
        terms_from_version(SimpleNamespace(**VERSION | patch), 100)


def test_window_walks_every_interval_and_gap_is_unknown():
    a, b = replace(TERMS, effective_to_ns=10), replace(TERMS, effective_from_ns=10, effective_to_ns=20)
    look = lambda t: next((x for x in (a, b) if x.covers(t)), None)
    assert terms_over(look, 5, 9) == (a,)
    assert terms_over(look, 5, 10) == (a, b)
    assert terms_over(look, 5, 20) == ()  # 20 起无版本
    assert terms_over(lambda t: a, 5, 15) == ()  # 查询给出不覆盖该时刻的版本
