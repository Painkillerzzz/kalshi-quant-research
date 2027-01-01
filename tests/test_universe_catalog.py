"""预测全集与真实目录表核对：目录由合成的接口页重建，不用替身。"""

import pytest
from test_contracts import ENV, T0, S, Tape, table
from test_roster import listing, row

from kqr.models.interface import MarketTerms
from kqr.research.universe import Case, recover, roster

TIMES = range(T0 + 10 * S, T0 + 40 * S, 10 * S)


def check(t, *listed, age=60 * S, times=TIMES):
    catalog = table(t.rows)
    close = {m.ticker: m.close_time_ns for m in catalog.roster_as_of(ENV, "SYNBTC", times[-1], max_listing_age_ns=age).members}
    cases = tuple(Case("SYNBTC", f"SYNBTC-E{n}", (MarketTerms(k := f"SYNBTC-E{n}-T", "sha", "greater", "1", None, "x", close[k], "def", "V1", T0),), at, f"E{n}", ()) for at in times for n in listed)
    return recover(cases, roster(catalog, ENV, ["SYNBTC"], times, age))


def tape(*rows):
    t = Tape()
    t.events(0, ("SYNBTC-E1", "SYNBTC"), ("SYNBTC-E2", "SYNBTC"))
    listing(t, 0, rows)
    return t


def test_a_market_the_catalog_knew_cannot_be_left_out():
    """G5-EVAL-25：市场 B 全程没有盘口，只有目录知道它。"""
    t = tape(row(1), row(2))
    assert check(t, 1, 2).unusable == ()
    with pytest.raises(ValueError, match="没有列入预测全集: SYNBTC-E2-T"):
        check(t, 1)


def test_an_unmapped_market_is_counted_at_every_decision():
    roll = check(tape(row(1), row(2, rules_primary="全新的规则文本")), 1)
    assert roll.unusable == tuple(("SYNBTC-E2-T", "SYNBTC-E2", t, "needs_mapping") for t in TIMES) and roll.blocked == ()


def test_a_market_is_required_only_from_when_it_was_known():
    t = tape(row(1))
    listing(t, 25, [row(1), row(2)])
    with pytest.raises(ValueError, match=f"SYNBTC-E2-T，时刻 {T0 + 30 * S}"):
        check(t, 1)
    with pytest.raises(ValueError, match="目录当时没有"):
        check(t, 1, 2)


def test_a_listing_past_its_age_limit_proves_nothing():
    with pytest.raises(ValueError, match="stale"):
        check(tape(row(1)), 1, age=15 * S)
