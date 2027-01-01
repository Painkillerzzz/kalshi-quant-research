"""某系列在决策时刻已知的全部市场。"""

import pytest
import test_contracts as tc
from test_contracts import BTC, ENV, T0, S, Tape, close_frame, closing, table, utc_ns

from kqr.core.canonical import DEEPEST


def row(n, event=None, **kw):
    event = event or f"SYNBTC-E{n}"
    return closing("15:00:00", "13:00:00", ticker=f"SYNBTC-E{n}-T", event_ticker=event, **kw)


def listing(t, at, *pages, step=0, **params):
    """一次翻页：各页首尾相接，末页游标为空。"""
    refs, cursor = [], None
    for n, rows in enumerate(pages):
        following = f"{at}/{n}" if n < len(pages) - 1 else ""
        refs.append(page(t, at + n * step, rows, cursor, following, **params))
        cursor = following
    return refs


def page(t, at, rows, cursor=None, following="", **params):
    params = {"series_ticker": "SYNBTC", "limit": 1000, "min_close_ts": T0 // S - 300, "cursor": cursor, **params}
    return t.page(at, "/markets", {"markets": list(rows), "cursor": following}, **{k: v for k, v in params.items() if v != "omit"})


def roster(t, at, age=None, series="SYNBTC", **kw):
    return table(t.rows, **kw).roster_as_of(ENV, series, T0 + int(at * S), max_listing_age_ns=age)


def names(r):
    return {m.ticker.split("-")[1]: m.reason for m in r.members}


def test_every_known_market_is_listed_with_its_event_close_first_sight_and_evidence():
    t = Tape()
    (a,) = listing(t, 0, [closing("15:00:00", "13:00:00")])
    (b,) = listing(t, 20, [closing("14:50:00", "14:00:10"), row(2)])
    early, late = roster(t, 10), roster(t, 20)
    assert [(m.ticker, m.event_ticker, m.close_time_ns, m.first_seen_ns, m.evidence_id, m.reason) for m in early.members] == [(BTC, tc.btc()["event_ticker"], tc.C1500, T0, a, None)]
    got = {m.ticker: m for m in late.members}
    assert got[BTC].close_time_ns == tc.C1450 and (got[BTC].first_seen_ns, got[BTC].evidence_id) == (T0, a)
    assert (got["SYNBTC-E2-T"].first_seen_ns, got["SYNBTC-E2-T"].evidence_id) == (T0 + 20 * S, b)
    assert early.complete and late.complete and (late.listed_at_ns, late.pages, late.evidence_ids) == (T0 + 20 * S, 1, (b,)) and late.close_from_ns == T0 - 300 * S


@pytest.mark.parametrize("at", [-61, -1, 0, 19, 20, 25, 26, 40])
def test_later_evidence_never_changes_an_earlier_answer(at):
    t = Tape()
    listing(t, 0, [row(1)])
    listing(t, 20, [row(1)], [row(2)], step=5)
    t.frame(26, "created", ticker="SYNBTC-E3-T")
    t.events(30, ("SYNBTC-E4", "SYNBTC"))
    listing(t, 35, [row(1, close_time="2030-01-01T14:30:00Z", updated_time="2030-01-01T14:00:31Z")])
    seen = Tape(reference=False)
    seen.rows = [r for r in t.rows if r["received_at_ns"] <= T0 + at * S]
    assert roster(t, at) == roster(seen, at)


def test_unusable_markets_stay_in_the_list_with_their_reason():
    t = Tape()
    t.events(0, *((f"SYNBTC-E{n}", "SYNBTC") for n in range(1, 9)))
    bad = [row(1), row(2, rules_primary="全新的规则文本"), row(3, price_ranges=None), row(4, close_time="x"), {k: v for k, v in row(5).items() if k != "event_ticker"}, row(6, event="OTHER-E6"), row(7, event="-E7"), row(8)]
    listing(t, 0, bad)
    listing(t, 5, [*bad[:-1], row(8, close_time="2030-01-01T14:55:00Z")])  # 同一更新时刻，内容不同
    r = roster(t, 10)
    assert names(r) == {"E1": None, "E2": "needs_mapping", "E3": "unsupported", "E4": "unsupported", "E5": "unsupported", "E6": "unsupported", "E7": "unsupported", "E8": "conflict"}
    got = {m.ticker.split("-")[1]: m for m in r.members}
    assert (got["E6"].detail, got["E7"].detail) == ("series_mismatch", "series_unproven") and got["E5"].event_ticker is None
    assert [got[k].close_time_ns for k in ("E3", "E4", "E8")] == [tc.C1500, None, None]
    assert names(roster(t, 10, approvals=[]))["E1"] == "needs_mapping" and {m.ticker: m.close_time_ns for m in roster(t, 10, approvals=[]).members}["SYNBTC-E1-T"] == tc.C1500


def test_markets_of_a_series_without_reference_data_are_listed_with_their_close():
    t = Tape(reference=False)
    listing(t, 0, [row(1)])
    (m,) = roster(t, 1).members
    assert (m.reason, m.close_time_ns) == ("not_yet_available", tc.C1500)


def test_a_market_named_only_by_a_frame_and_an_event_without_markets_are_listed():
    t = Tape()
    listing(t, 0, [row(1)])
    f = t.frame(5, "created", ticker="SYNBTC-E2-T")
    e = t.events(6, ("SYNBTC-E1", "SYNBTC"), ("SYNBTC-E3", "SYNBTC"), ("SYNHIGH-E4", "SYNHIGH"))
    r = roster(t, 10)
    got = {m.ticker: m for m in r.members}["SYNBTC-E2-T"]
    assert (got.event_ticker, got.close_time_ns, got.reason, got.first_seen_ns, got.evidence_id) == (None, None, "not_yet_available", T0 + 5 * S, f)
    empty = {x.event_ticker: (x.first_seen_ns, x.evidence_id) for x in r.events_without_markets}
    assert empty["SYNBTC-E3"] == (T0 + 6 * S, e) and not {"SYNBTC-E1", "SYNHIGH-E4"} & set(empty)


def test_a_close_moved_by_a_frame_is_used_from_when_it_was_received():
    t = Tape()
    listing(t, 0, [closing("15:00:00", "13:00:00")])
    close_frame(t, 20, "14:50:00", sent=10)
    assert [roster(t, at).members[0].close_time_ns for at in (19, 20)] == [tc.C1500, tc.C1450]


def test_a_listing_counts_only_once_its_last_page_has_arrived():
    t = Tape()
    refs = listing(t, 0, [row(1)], [row(2)], [row(3)], step=5)
    early, late = roster(t, 9), roster(t, 10)
    assert (early.complete, early.reason, early.detail, early.listed_at_ns) == (False, "not_yet_available", "listing_incomplete", None) and set(names(early)) == {"E1", "E2"}
    assert late.complete and (late.listed_at_ns, late.pages, late.evidence_ids) == (T0, 3, tuple(refs))


def test_nothing_known_is_not_an_empty_but_complete_list():
    t = Tape()
    r = roster(t, 10)
    assert (r.members, r.complete, r.reason, r.detail) == ((), False, "not_yet_available", "never_listed")
    listing(t, 5, [])
    assert roster(t, 10).complete and roster(t, 10, series="SYNHIGH").complete is False and roster(t, 4).complete is False


@pytest.mark.parametrize("break_it", [
    lambda t: (page(t, 0, [row(1)], None, "a"), page(t, 1, [row(2)], "b", "")),  # 接不上
    lambda t: (page(t, 0, [row(1)], None, "a"), page(t, 1, [row(1), row(2)], "a", "")),  # 游标被忽略，又给了首页
    lambda t: (page(t, 0, [row(1)], None, "a"), page(t, 1, [row(2)], "a", "a"), page(t, 2, [row(3)], "a", "")),
    lambda t: page(t, 0, [row(1)], None, None),
    lambda t: (page(t, 0, [row(1)], None, "a"), page(t, 1, [{"ticker": 1}], "a", "")),
    lambda t: (page(t, 0, [row(1)], None, "a"), page(t, 1, [row(2)], "a", "", min_close_ts=T0 // S - 299)),
    lambda t: page(t, 0, [row(1)], status="open"),
    lambda t: page(t, 0, [row(1)], event_ticker="SYNBTC-E1"),
    lambda t: page(t, 0, [row(1)], series_ticker="omit"),
    lambda t: page(t, 0, [row(1)], min_close_ts=T0 // S + 1),  # 起点晚于当时，漏掉马上要收盘的
    lambda t: page(t, 0, [row(1)], min_close_ts="0"),
    lambda t: t.page(0, "/historical/markets", {"markets": [row(1)], "cursor": ""}, series_ticker="SYNBTC"),
])  # fmt: skip
def test_a_listing_that_cannot_be_proven_whole_is_not_complete(break_it):
    t = Tape()
    break_it(t)
    r = roster(t, 10)
    assert not r.complete and r.reason == "not_yet_available" and r.listed_at_ns is None


def test_a_page_nested_too_deep_breaks_the_listing_until_a_whole_one_arrives():
    """坏页在中途：同页市场当次不用，名单不算走完，恢复后的完整翻页重新成立。"""
    t = Tape()
    page(t, 0, [row(1)], None, "a")
    page(t, 1, [row(2, custom_strike="DEEP"), row(3)], "a", "")
    t.rows[-1]["raw"] = t.rows[-1]["raw"].replace('"DEEP"', tc.nested(DEEPEST))
    listing(t, 5, [row(1)], [row(2), row(3)])
    early, late = roster(t, 4), roster(t, 5)
    assert (early.complete, early.detail, set(names(early))) == (False, "listing_incomplete", {"E1"})
    assert late.complete and set(names(late)) == {"E1", "E2", "E3"}


def test_two_captures_at_once_are_followed_separately():
    t = Tape()
    for run, n in (("x", 1), ("y", 2)):
        page(t, n, [row(1)], None, f"{run}1")
        t.rows[-1]["run_id"] = run
    for run, n in (("x", 3), ("y", 4)):
        page(t, n, [row(2)], f"{run}1", "")
        t.rows[-1]["run_id"] = run
    assert [roster(t, at).listed_at_ns for at in (2, 3, 4)] == [None, T0 + S, T0 + 2 * S]


def test_the_time_of_a_listing_is_when_its_first_page_was_asked_for_if_known():
    t = Tape()
    listing(t, 5, [row(1)])
    t.rows[-1]["requested_at_ns"] = T0 + 3 * S
    assert roster(t, 10).listed_at_ns == T0 + 3 * S


@pytest.mark.parametrize(("age", "ok"), [(10 * S, True), (10 * S - 1, False), (None, True)])
def test_an_old_listing_is_stale(age, ok):
    t = Tape()
    listing(t, 0, [row(1)])
    r = roster(t, 10, age)
    assert (r.complete, r.reason, r.listed_at_ns) == (ok, None if ok else "stale", T0) and set(names(r)) == {"E1"}


def test_an_open_market_missing_from_the_latest_listing_contradicts_it():
    """官方说明：翻页途中改了收盘时间的市场可能被跳过。已知未收盘而不在名单里，说明名单不全。"""
    t = Tape()
    (a,) = listing(t, 0, [row(1), row(2), row(3, close_time="2030-01-01T14:00:08Z")])
    (b,) = listing(t, 5, [row(1)])
    r = roster(t, 10)
    assert (r.complete, r.reason, r.missing) == (False, "conflict", ("SYNBTC-E2-T",)) and set(names(r)) == {"E1", "E2", "E3"}
    assert roster(t, 7).missing == ("SYNBTC-E2-T", "SYNBTC-E3-T") and roster(t, 4).complete
    listing(t, 20, [row(1), row(2)])
    assert roster(t, 20).complete


@pytest.mark.parametrize("bad", [1.0, None, "0"])
def test_the_decision_time_must_be_whole_nanoseconds(bad):
    with pytest.raises(ValueError):
        table([]).roster_as_of(ENV, "SYNBTC", bad, max_listing_age_ns=None)


def test_the_answer_does_not_depend_on_the_order_of_the_input():
    t = Tape()
    listing(t, 0, [row(1)], [row(2)], step=5)
    close_frame(t, 7, "14:50:00", ticker="SYNBTC-E1-T")
    want = roster(t, 10)
    t.rows.reverse()
    assert roster(t, 10) == want and want.complete and utc_ns("2030-01-01T14:50:00Z") in {m.close_time_ns for m in want.members}
