"""意图、订单、成交与分录类型：只收合法值，能无损往返，分录符合冻结合同。"""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from kqr.ledger.types import (
    CancelRequested, CashMove, Determination, FeeTerms, Fill, FillBooking, Intent, LedgerEntry, MarketRef,
    OrderClosed, Reserve, Reviewed, SettlementPaid, Statement, decode, encode, own_price_e4,
)

ROOT = Path(__file__).parents[1]
MARKET = MarketRef("SYN-A", "SYN-EV", "SYN", 2, 1, "binary")
FEES = FeeTerms("FV", "0.07", "0.0175", 0, None, "verified")
INTENT = Intent("synthetic", "I1", "S1", MARKET, "yes", 5500, 400, "ioc", 1_000, 2_000, ("ev-book",), 7_000)
FILL = Fill("synthetic", "F1", "I1", "SYN-A", "yes", 5400, 200, "taker", 1_100, 0, "ev-fill")
FACTS = [
    CashMove("synthetic", "C1", "external_flow", 2, 100_000_000, "ev"), Reserve(INTENT, (FEES,), False, "ev"),
    CancelRequested("synthetic", "I1", "ev"), FillBooking(FILL, FEES), FillBooking(FILL, None),
    OrderClosed("synthetic", "I1", 200, "ioc_remainder", "ev"), Determination("synthetic", "SYN-A", 0, 10_000, 5, "ev"),
    SettlementPaid("synthetic", "SYN-A", 0, 6, "ev"), Statement("synthetic", "D1", 2, 1, (("SYN-A", -200),), "ev"),
    Reviewed("synthetic", "R1", "INC", "已核对", "ev"),
]


@pytest.mark.parametrize("fact", FACTS, ids=lambda f: type(f).__name__)
def test_round_trip_is_lossless(fact):
    text = json.dumps(encode(fact))
    assert decode(json.loads(text)) == fact


@pytest.mark.parametrize("base,patch", [
    (INTENT, {"limit_yes_e4": 0}), (INTENT, {"limit_yes_e4": 10_000}), (INTENT, {"limit_yes_e4": 5500.0}),
    (INTENT, {"count_e2": 0}), (INTENT, {"count_e2": True}), (INTENT, {"environment": ""}),
    (INTENT, {"environment": "production"}), (INTENT, {"outcome_side": "bid"}), (INTENT, {"tif": "day"}),
    (INTENT, {"valid_until_ns": 999}), (INTENT, {"intent_id": ""}), (INTENT, {"signal_evidence": ["ev"]}),
    (FILL, {"yes_price_e4": 10_000}), (FILL, {"count_e2": -1}), (FILL, {"role": "both"}),
    (MARKET, {"count_step_e2": 0}), (MARKET, {"exchange_index": -1}), (FEES, {"taker_rate": "1"}),
    (FEES, {"taker_rate": "-0.1"}), (FEES, {"taker_rate": 0.07}), (FEES, {"taker_rate": "nan"}), (FEES, {"status": "guess"}),
    (FEES, {"effective_to_ns": 0}), (FACTS[6], {"yes_value_e4": 10_001}), (FACTS[0], {"amount_e6": 0}),
])
def test_invalid_values_are_rejected(base, patch):
    with pytest.raises(ValueError):
        replace(base, **patch)


def test_count_must_match_market_step():
    with pytest.raises(ValueError):
        replace(INTENT, market=replace(MARKET, count_step_e2=100), count_e2=150)


def test_fee_window_is_half_open():
    assert [replace(FEES, effective_from_ns=5, effective_to_ns=9).covers(t) for t in (4, 5, 8, 9)] == [False, True, True, False]


def test_own_price_is_complemented_only_for_no():
    """D5：YES 轴 0.63 上做多 NO，自己付 0.37。"""
    assert (own_price_e4("yes", 6300), own_price_e4("no", 6300)) == (6300, 3700)


def test_entry_matches_frozen_contract_and_examples():
    schema = Draft202012Validator(json.loads((ROOT / "contracts/ledger_entry.schema.json").read_text()))
    for row in json.loads((ROOT / "research/examples/ledger_entries.synthetic.json").read_text()):
        entry = LedgerEntry.from_row(row)
        assert entry.to_row() == row
        schema.validate(entry.to_row())


def test_unbalanced_entry_cannot_be_built():
    with pytest.raises(ValueError, match="借贷不平"):
        LedgerEntry("E1", "fill", "F1", "ev", 2, 1, (("fees", 1), ("cash_available", -2)), None)
