"""预测全集与真实目录表核对：目录由合成的接口页重建，不用替身。"""

from dataclasses import replace

import pytest
from test_contracts import ENV, T0, S, Tape, table
from test_roster import listing, minute, owned, page, row

from kqr.catalog.types import CatalogMember
from kqr.models.interface import MarketTerms
from kqr.research.universe import Case, Roster, recover, roster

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


def test_a_listing_whose_first_page_points_further_is_never_complete():
    """G2-CAT-名单-07：只收到第一页而游标非空，后面可能还有市场。即使第一页的市场都列入，也不能核对。"""
    t = tape()
    t.rows = [r for r in t.rows if r.get("path") != "/markets"]
    page(t, 1, [row(1)], None, "next")
    with pytest.raises(ValueError, match="不能证明完整"):
        check(t, 1)


@pytest.mark.parametrize("put", [None, "SYNBTC-E3", "SYNBTC-E4", "SYNBTC-X"], ids=["省略", "归A", "归B", "单列"])
def test_a_market_of_unknown_event_blocks_every_event_it_may_belong_to(put):
    """G5-EVAL-150-01：市场 X 在两页同版本的目录里分属两个事件，分不清先后。无论接入方怎样列它，当时的事件都不能说市场已列全，它只计一次。"""
    t = Tape()
    t.events(0, *((f"SYNBTC-E{n}", "SYNBTC") for n in (1, 2, 3, 4)))
    listing(t, 0, [row(3), row(4)])
    for at, event in ((3, "SYNBTC-E1"), (4, "SYNBTC-E2")):
        listing(t, minute(at), [row(3), row(4), owned(event, "13:00:00")])
    times = range(T0 + minute(2) * S, T0 + minute(7) * S, 60 * S)
    known = roster(table(t.rows), ENV, ["SYNBTC"], times, 3600 * S)
    close = {(m.ticker, at): m.close_time_ns for at in times for m in known.members["SYNBTC", at]}
    (x,) = [m.ticker for m in known.members["SYNBTC", times[-1]] if m.event_ticker is None]
    since = [at for at in times if any(m.ticker == x and m.event_ticker is None for m in known.members["SYNBTC", at])]
    assert since and since[0] > times[0]  # 归属起初还没有冲突
    terms = lambda k: MarketTerms(k, "sha", "greater", "1", None, "x", close[k, at] or times[-1] + 3600 * S, "def", "V1", T0)  # noqa: E731
    cases = []
    for at in times:
        legs = {f"SYNBTC-E{n}": [terms(f"SYNBTC-E{n}-T")] for n in (3, 4)}
        if at in since and put:
            legs.setdefault(put, []).append(terms(x))
        elif at not in since and any(m.ticker == x for m in known.members["SYNBTC", at]):
            legs["SYNBTC-E1"] = [terms(x)]
        cases += [Case("SYNBTC", k, tuple(v), at, k, ()) for k, v in legs.items()]
    roll = recover(tuple(cases), known)
    wanted = {("SYNBTC-E3", at) for at in since} | {("SYNBTC-E4", at) for at in since} | ({("SYNBTC-X", at) for at in since} if put == "SYNBTC-X" else set())
    assert set(roll.blocked) == wanted  # 更早的时刻不受影响
    assert roll.unusable == (() if put else tuple((x, None, at, "conflict") for at in since))


@pytest.mark.parametrize("close, blocked", [(None, True), (T0 + 1, False)], ids=["收盘不明", "已收盘"])
def test_an_unknown_market_blocks_only_its_own_series_while_it_may_be_open(close, blocked):
    times = range(T0 + S, T0 + 2 * S, S)
    whole = CatalogMember("A-T", "A", T0 + 60 * S, 0, "e", None, None)
    members = {("SYNA", times[0]): (whole, CatalogMember("X", None, close, 0, "e", "conflict", None)), ("SYNB", times[0]): (replace(whole, ticker="B-T", event_ticker="B"),)}
    cases = tuple(Case(f"SYN{n}", n, (MarketTerms(f"{n}-T", "sha", "greater", "1", None, "x", T0 + 60 * S, "def", "V1", T0),), times[0], n, ()) for n in "AB")
    assert recover(cases, Roster(members, (), ())).blocked == ((("A", times[0]),) if blocked else ())
