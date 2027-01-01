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


@pytest.mark.parametrize(("pages", "why"), [
    ([([row(1)], None, "x"), (None, None, "y"), ([row(3)], "x", "")], "cursor_unmatched"),  # 同参数的新首页读不出，旧链不得跨过它接上末页
    ([([row(1)], None, "x"), (None, "x", "y"), ([row(3)], "y", "")], "cursor_unmatched"),
    ([([row(1)], None, "x"), ([row(2)], "x", "y"), ([row(2)], "y", "")], "no_progress"),
    ([([row(1)], None, "x"), ([row(2), row(3)], "x", "y"), ([row(3), row(2)], "y", "z"), ([row(4)], "z", "")], "cursor_unmatched"),
    ([([row(1)], None, "x"), ([row(2)], "x", "x")], "cursor_repeated"),
    ([([row(1)], None, "x"), ([row(1), row(2)], "x", "")], "cursor_ignored"),
    ([([row(1)], None, "x"), ([row(2)], "x", None)], "no_end_evidence"),
    ([([row(1)], None, "x"), (None, "x", "")], "unreadable_page"),
])  # fmt: skip
@pytest.mark.parametrize("run", [None, "r"])
def test_pages_are_never_joined_across_a_failure_or_without_progress(run, pages, why):
    """失败之后，此前走完的名单仍按原龄期使用，失败不刷新它；新的首页重新开始。"""
    t = Tape()
    (whole,) = listing(t, 0, [row(1), row(2)])
    for n, (rows, cursor, following) in enumerate(pages):
        ref = page(t, 10 + n, rows or [], cursor, following)
        t.rows[-1] |= {"run_id": run} | ({} if rows else {"raw": t.rows[-1]["raw"].replace('"markets": []', f'"markets": {tc.nested(DEEPEST)}')})
    r = roster(t, 20)
    assert (r.listed_at_ns, r.evidence_ids) == (T0, (whole,)) and (r.last_failure.reason, r.last_failure.evidence_id) == (why, ref)
    assert roster(t, 20, 15 * S).reason == "stale" and roster(t, 5).last_failure is None
    refs = listing(t, 30, [row(1)], [row(2), row(3)], [row(3), row(4)])  # 部分重叠是合法的
    r = roster(t, 30)
    assert r.complete and r.evidence_ids == tuple(refs) and r.last_failure is None


def test_a_bad_page_of_one_capture_does_not_break_another():
    t = Tape()
    for n, (run, rows, cursor, following) in enumerate([("x", [row(1)], None, "a"), ("y", None, None, ""), ("x", [row(2)], "a", "")]):
        page(t, n, rows or [], cursor, following)
        t.rows[-1] |= {"run_id": run} | ({} if rows else {"raw": "{"})
    r = roster(t, 5)
    assert r.complete and r.listed_at_ns == T0 and (r.last_failure.reason, r.last_failure.at_ns) == ("unreadable_page", T0 + S)


@pytest.mark.parametrize(("run", "again", "why"), [("r", [2, 3], None), ("r", [3, 2], None), ("r", [3], "resume_mismatch"), ("r", [], "resume_mismatch"), (None, [2, 3], "cursor_unmatched")])
def test_a_page_fetched_again_is_a_retry_only_with_its_anchor_inside_one_capture(run, again, why):
    """续传重取某页须仍含当时的首条，与采集器同一条件；换了内容即游标可能已失效。没有采集标识时分不清是重试还是另一次查询。"""
    t = Tape()
    (whole,) = listing(t, 0, [row(1)])
    refs = []
    for n, (rows, cursor, following) in enumerate([([row(1)], None, "a"), ([row(2)], "a", "b"), ([row(k) for k in again], "a", "c"), ([row(4)], "c", "")], 10):
        refs.append(page(t, n, rows, cursor, following))
        t.rows[-1]["run_id"] = run
    r, failed = roster(t, 20), roster(t, 12).last_failure
    assert r.evidence_ids == ((whole,) if why else (refs[0], *refs[2:])) and r.complete and set(names(r)) == {"E1", "E2", "E4", *(f"E{k}" for k in again)}
    assert (failed and failed.reason) == why and (r.last_failure is None) == (why is None)
    fresh = listing(t, 30, [row(1)], [row(2), row(3)], [row(3), row(4)])
    assert (late := roster(t, 30)).complete and late.evidence_ids == tuple(fresh)


def test_an_empty_page_has_no_anchor_to_check():
    t = Tape()
    for n, (rows, cursor, following) in enumerate([([row(1)], None, "a"), ([], "a", "b"), ([row(2)], "a", "")]):
        page(t, n, rows, cursor, following)
        t.rows[-1]["run_id"] = "r"
    assert roster(t, 5).complete


def test_a_page_asked_for_before_the_previous_one_arrived_does_not_follow_it():
    t = Tape()
    page(t, 1, [row(1)], None, "a")
    page(t, 3, [row(2)], "a", "")
    t.rows[-2]["requested_at_ns"], t.rows[-1]["requested_at_ns"] = T0, T0 + S - 1
    assert roster(t, 5).last_failure.reason == "overlapping_requests"
    t.rows[-1]["requested_at_ns"] = T0 + S
    assert roster(t, 5).complete


def doubtful(t, how):
    """B 在新的查询之前已见，但不知道何时收盘。"""
    if how == "frame":
        t.frame(1, "created", ticker="SYNBTC-E2-T")
    elif how == "unreadable":
        listing(t, 1, [row(2, close_time="x")])
    elif how == "dispute":
        listing(t, 1, [row(2)])
        listing(t, 2, [row(2, close_time="2030-01-01T14:55:00Z")])
    else:
        listing(t, 1, [row(2, event="OTHER-E2")])


@pytest.mark.parametrize("how", ["frame", "unreadable", "dispute", "mismatch"])
@pytest.mark.parametrize("cure", ["listed", "closed", "settled"])
def test_an_unlisted_market_with_an_unknown_close_keeps_the_list_unproven(how, cure):
    t = Tape()
    doubtful(t, how)
    listing(t, 10, [row(1)])
    r = roster(t, 15)
    assert (r.complete, r.reason, r.detail, r.missing, r.unresolved) == (False, "conflict", "unresolved_known_markets", (), ("SYNBTC-E2-T",))
    if cure == "listed":
        listing(t, 20, [row(1), row(2, updated_time="2030-01-01T14:00:19Z")])
    elif cure == "closed":  # 有效的定义说明它已收盘，此后的目录不再列出
        page(t, 20, [row(2, updated_time="2030-01-01T14:00:19Z", close_time="2030-01-01T14:00:05Z")], event_ticker="SYNBTC-E2")
        listing(t, 21, [row(1)])
    else:
        t.frame(20, "determined", ticker="SYNBTC-E2-T", seq=9)
    late = roster(t, 25)
    assert late.complete and {"SYNBTC-E1-T", "SYNBTC-E2-T"} == {m.ticker for m in late.members}
    assert roster(t, 15) == r


def test_a_contradicted_settlement_frame_does_not_prove_the_market_closed():
    t = Tape()
    doubtful(t, "frame")
    listing(t, 10, [row(1)])
    t.frame(20, "determined", ticker="SYNBTC-E2-T", seq=7)
    t.frame(30, "determined", ticker="SYNBTC-E2-T", seq=7, result="no")
    assert [roster(t, at).complete for at in (19, 20, 29, 30)] == [False, True, True, False]


def nested_events(t, at, markets, **kw):
    return t.page(at, "/events", {"events": [{"event_ticker": "SYNBTC-E1", "series_ticker": "SYNBTC", "markets": markets, **kw}], "cursor": ""}, series_ticker="SYNBTC", with_nested_markets=True)


def test_markets_nested_in_an_event_are_members_but_prove_neither_definition_nor_listing():
    """同一事件有 A、B，目录只见 A。B 只在事件内嵌的数组里出现，不得消失。"""
    t = Tape()
    b = {**row(2), "ticker": "SYNBTC-E1-B", "event_ticker": "SYNBTC-E1"}
    first = nested_events(t, 1, [row(1), b])
    nested_events(t, 2, [b])
    r = roster(t, 5)
    assert not r.complete and r.detail == "never_listed" and [(m.ticker, m.event_ticker, m.close_time_ns, m.reason, m.evidence_id, m.first_seen_ns) for m in r.members] == [
        (k, "SYNBTC-E1", tc.C1500, "not_yet_available", first, T0 + S) for k in ("SYNBTC-E1-B", "SYNBTC-E1-T")]  # fmt: skip
    listing(t, 10, [row(1)])
    r = roster(t, 15)
    assert (r.complete, r.missing, names(r)["E1"]) == (False, ("SYNBTC-E1-B",), None) and roster(t, 0).members == ()
    listing(t, 20, [row(1), b])
    assert roster(t, 20).complete and roster(t, 15) == r


def test_a_nested_market_of_another_event_is_kept_in_doubt():
    t = Tape()
    nested_events(t, 1, [row(2)])
    (m,) = roster(t, 5).members
    assert (m.ticker, m.reason, m.detail, m.close_time_ns) == ("SYNBTC-E2-T", "unsupported", "event_mismatch", None)


@pytest.mark.parametrize("bad", [{}, "x", 0, [1], [{"event_ticker": "SYNBTC-E1"}], [{"ticker": ""}]])
def test_unreadable_nested_markets_leave_the_list_unproven_until_the_next_listing(bad):
    t = Tape()
    listing(t, 0, [row(1)])
    nested_events(t, 5, bad)
    assert [(r.complete, r.reason, r.detail) for r in (roster(t, 4), roster(t, 5))] == [(True, None, None), (False, "unsupported", "unreadable_nested_markets")]
    listing(t, 10, [row(1)])
    assert roster(t, 12).complete


@pytest.mark.parametrize("asked", [True, "true", False, None])
@pytest.mark.parametrize("shown", [{"markets": None}, {}])
def test_nested_markets_that_were_asked_for_but_not_given_are_not_an_empty_list(asked, shown):
    t = Tape()
    listing(t, 0, [row(1)])
    t.page(5, "/events", {"events": [{"event_ticker": "SYNBTC-E1", "series_ticker": "SYNBTC", **shown}], "cursor": ""}, with_nested_markets=asked)
    r = roster(t, 6)
    assert (r.complete, r.detail) == ((False, "unreadable_nested_markets") if asked in (True, "true") else (True, None))


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("times", [1, 2])
def test_a_bad_entry_does_not_hide_the_readable_markets_beside_it(first, times):
    t = Tape()
    b, bad = {**row(2), "ticker": "SYNBTC-E1-B", "event_ticker": "SYNBTC-E1"}, {"event_ticker": "SYNBTC-E1"}
    refs = [nested_events(t, n, [bad, b] if first else [b, bad]) for n in range(1, 1 + times)]
    r = roster(t, 5)
    assert [(m.ticker, m.evidence_id, m.close_time_ns) for m in r.members] == [("SYNBTC-E1-B", refs[0], tc.C1500)]
    for at in (10, 20):
        listing(t, at, [row(1)])
        r = roster(t, at)
        assert (r.complete, r.detail, r.missing) == (False, "missing_known_markets", ("SYNBTC-E1-B",))
    listing(t, 30, [row(1), b])
    assert roster(t, 30).complete and roster(t, 20) == r


def test_a_bad_event_does_not_hide_the_markets_of_the_events_beside_it():
    """整页不能证明归属，但其中可辨认的事件与市场仍是线索。"""
    t = Tape()
    good = {"event_ticker": "SYNBTC-E2", "series_ticker": "SYNBTC", "markets": [row(2)]}
    t.page(1, "/events", {"events": [{"series_ticker": "SYNBTC"}, 1, good], "cursor": ""}, series_ticker="SYNBTC", with_nested_markets=True)
    listing(t, 0, [row(1)])
    r = roster(t, 5)
    assert set(names(r)) == {"E1", "E2"} and r.detail == "unreadable_nested_markets"
    listing(t, 10, [row(1)])
    assert roster(t, 10).missing == ("SYNBTC-E2-T",)


def minute(m, s=0):
    return m * 60 + s


def nested_b(t, at, close="14:05:00", updated="13:00:00"):
    b = closing(close, updated or "13:00:00", ticker="SYNBTC-E1-B", event_ticker="SYNBTC-E1")
    return nested_events(t, at, [b if updated else {k: v for k, v in b.items() if k != "updated_time"}])


def member_b(t, at):
    r = roster(t, at)
    (m,) = [m for m in r.members if m.ticker == "SYNBTC-E1-B"]
    return r, m


B = {"ticker": "SYNBTC-E1-B"}


def test_an_extension_of_a_market_seen_only_in_an_event_keeps_it_open():
    """事件里 B 原定 14:05 收盘，14:03 延期到 15:00；14:06 的目录只列 A。"""
    t = Tape()
    n = nested_b(t, 0)
    f = close_frame(t, minute(3), "15:00:00", **B)
    listing(t, minute(6), [row(1)])
    r, m = member_b(t, minute(7))
    assert (r.complete, r.missing, r.unresolved) == (False, ("SYNBTC-E1-B",), ()) and (m.close_time_ns, m.close_evidence_ids, m.reason) == (tc.C1500, (f,), "not_yet_available")
    before = member_b(t, minute(2))
    assert (before[1].close_time_ns, before[1].close_evidence_ids) == (utc_ns("2030-01-01T14:05:00Z"), (n,))
    listing(t, minute(8), [row(1), {**row(2), "ticker": "SYNBTC-E1-B", "event_ticker": "SYNBTC-E1", "updated_time": "2030-01-01T14:03:30Z"}])
    assert roster(t, minute(8)).complete and member_b(t, minute(7)) == (r, m) and member_b(t, minute(2)) == before


def test_without_an_extension_such_a_market_is_closed_on_time():
    t = Tape()
    nested_b(t, 0)
    listing(t, minute(6), [row(1)])
    assert roster(t, minute(7)).complete


@pytest.mark.parametrize(("build", "close", "gap"), [
    (lambda t: (nested_b(t, 60, "15:00:00", "14:00:30"), close_frame(t, 90, "14:05:00", sent=10, **B)), tc.C1500, "missing"),  # 迟到的旧帧
    (lambda t: (nested_b(t, 60, updated=None), close_frame(t, 90, "15:00:00", sent=80, **B)), tc.C1500, "missing"),  # 更新时刻不详，但帧在收到之后才发出
    (lambda t: (nested_b(t, 60, updated=None), close_frame(t, 90, "15:00:00", sent=50, **B)), None, "unresolved"),  # 分不清先后
    (lambda t: (nested_b(t, 60, updated=None), close_frame(t, 90, "14:05:00", sent=50, **B)), utc_ns("2030-01-01T14:05:00Z"), None),  # 分不清先后，但说法一致
    (lambda t: (nested_b(t, 60), close_frame(t, 90, "15:00:00", seq=9, **B), close_frame(t, 100, "14:04:00", seq=9, **B)), None, "unresolved"),  # 同一帧键内容矛盾
    (lambda t: (nested_b(t, 60), t.frame(90, "close_date_updated", close_ts="x", **B)), None, "unresolved"),
    (lambda t: (nested_b(t, 60), nested_b(t, 90, "14:04:00")), None, "unresolved"),  # 同一更新时刻，两种说法
    (lambda t: (nested_b(t, 60), nested_b(t, 90, "15:00:00", "14:01:00")), tc.C1500, "missing"),
    (lambda t: (t.frame(60, "created", **B), close_frame(t, 90, "15:00:00", seq=2, **B)), tc.C1500, "missing"),
])  # fmt: skip
def test_the_close_of_a_market_without_a_definition_follows_the_provable_order(build, close, gap):
    t = Tape()
    refs = build(t)
    listing(t, minute(6), [row(1)])
    r, m = member_b(t, minute(7))
    assert (m.close_time_ns, r.missing, r.unresolved) == (close, *(("SYNBTC-E1-B",) if gap == k else () for k in ("missing", "unresolved"))) and r.complete == (gap is None)
    assert m.reason == "not_yet_available" and set(m.close_evidence_ids) <= set(refs) and (close is not None or refs[-1] in m.close_evidence_ids)
    listing(t, minute(8), [row(1), closing("15:00:00", "14:07:30", **B, event_ticker="SYNBTC-E1")])
    assert (late := member_b(t, minute(8)))[0].complete and late[1].close_time_ns == tc.C1500 and member_b(t, minute(7)) == (r, m)


def test_an_event_may_show_a_later_close_than_the_last_market_page():
    """成员的收盘证据与可交易的定义分开：定义只认目录页与帧。"""
    t = Tape()
    page(t, 0, [closing("14:05:00", "13:00:00", **B, event_ticker="SYNBTC-E1")])
    nested_b(t, minute(3), "15:00:00", "14:02:00")
    listing(t, minute(6), [row(1)])
    r, m = member_b(t, minute(7))
    assert r.missing == ("SYNBTC-E1-B",) and m.close_time_ns == tc.C1500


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


# ---- 事件归属 ----

M = "SYNBTC-E1-T"


def owned(event, updated, **kw):
    return {**row(1), "event_ticker": event, "updated_time": updated and f"2030-01-01T{updated}Z", **kw}


def owner(t, at):
    r = roster(t, at)
    (m,) = [m for m in r.members if m.ticker == M]
    return m, [e.event_ticker for e in r.events_without_markets if e.event_ticker.startswith("SYNBTC-E")]


def both_events(t):
    t.events(0, ("SYNBTC-E1", "SYNBTC"), ("SYNBTC-E2", "SYNBTC"))


@pytest.mark.parametrize("newer_first", [True, False])
def test_an_outdated_page_never_moves_a_market_to_another_event(newer_first):
    t = Tape()
    both_events(t)
    new, old = owned("SYNBTC-E1", "14:02:00"), owned("SYNBTC-E2", "14:01:00", close_time="2030-01-01T14:50:00Z")
    (a,), (b,) = (listing(t, minute(m), [x]) for m, x in zip((3, 4), (new, old) if newer_first else (old, new), strict=True))
    early, late = owner(t, minute(3)), owner(t, minute(5))
    assert (late[0].event_ticker, late[0].close_time_ns, late[0].reason, late[1]) == ("SYNBTC-E1", tc.C1500, None, ["SYNBTC-E2"])
    assert late[0].event_evidence_ids == ((a,) if newer_first else (b,)) and late[0].evidence_id == a
    assert table(t.rows).contract_as_of(ENV, M, T0 + minute(5) * S, max_age_ns=None).value.definition.event_ticker == "SYNBTC-E1"
    assert (early[0].event_ticker, early[1]) == (("SYNBTC-E1", ["SYNBTC-E2"]) if newer_first else ("SYNBTC-E2", ["SYNBTC-E1"]))


@pytest.mark.parametrize(("updated", "recovers"), [("14:02:00", "14:03:30"), (None, "14:05:30")])
def test_an_ownership_that_cannot_be_ordered_is_unproven_until_a_newer_page(updated, recovers):
    """同一更新时刻，或都没写更新时刻，两页各说一个事件：不取其一，两个事件也都不算没有市场。"""
    t = Tape()
    both_events(t)
    (a,), (b,) = (listing(t, minute(m), [owned(e, updated)]) for m, e in ((3, "SYNBTC-E1"), (4, "SYNBTC-E2")))
    before, m = owner(t, minute(3)), owner(t, minute(5))
    assert (m[0].event_ticker, m[0].reason, set(m[0].event_evidence_ids), m[1]) == (None, "conflict", {a, b}, [])
    listing(t, minute(6), [owned("SYNBTC-E2", recovers)])
    late = owner(t, minute(6))
    assert (late[0].event_ticker, late[0].reason, late[1]) == ("SYNBTC-E2", None, ["SYNBTC-E1"])
    assert owner(t, minute(5)) == m and owner(t, minute(3)) == before and before[0].event_ticker == "SYNBTC-E1"


@pytest.mark.parametrize(("nested", "event", "reason"), [("14:04:00", "SYNBTC-E2", "conflict"), ("14:01:00", "SYNBTC-E1", None), (None, None, "conflict"), ("14:02:00", None, "conflict")])
def test_an_event_that_claims_a_market_defined_under_another_makes_it_unusable_unless_outdated(nested, event, reason):
    """定义只认目录页，名单的归属还要看事件内嵌的市场。两者不一时，名单不给出可用。"""
    t = Tape()
    both_events(t)
    (a,) = listing(t, minute(3), [owned("SYNBTC-E1", "14:02:00")])
    b = {k: v for k, v in owned("SYNBTC-E2", nested).items() if v is not None}
    t.page(minute(5), "/events", {"events": [{"event_ticker": "SYNBTC-E2", "series_ticker": "SYNBTC", "markets": [b]}], "cursor": ""}, series_ticker="SYNBTC", with_nested_markets=True)
    m, _ = owner(t, minute(6))
    assert (m.event_ticker, m.reason) == (event, reason) and (reason is None or m.detail == "event_ticker" and set(m.event_evidence_ids) <= set(m.related_evidence) and a in m.related_evidence)


def test_a_market_later_proven_to_belong_to_another_series_is_not_usable_in_the_first():
    t = Tape()
    both_events(t)
    listing(t, minute(3), [owned("SYNBTC-E1", "14:02:00")])
    page(t, minute(4), [owned("OTHER-E1", "14:03:00")], series_ticker="OTHER")
    m, alone = owner(t, minute(5))
    assert (m.event_ticker, m.reason is None, alone) == ("OTHER-E1", False, ["SYNBTC-E1", "SYNBTC-E2"])


# ---- 收盘证据可复核 ----


@pytest.mark.parametrize("again", [True, False])
def test_the_listed_close_evidence_alone_reproduces_the_answer(again):
    """14:05 才收到 14:02 发出的延期帧。14:04 又见到没写更新时刻的旧收盘，先后便不可证，所列证据须含 14:04 那份。"""
    t = Tape()
    first = nested_b(t, 0, updated=None)
    second = nested_b(t, minute(4), updated=None) if again else None
    f = close_frame(t, minute(5), "15:00:00", sent=minute(2), **B)
    nested_b(t, minute(8), updated=None)
    listing(t, minute(6), [row(1)])
    r, m = member_b(t, minute(7))
    assert (m.close_time_ns, m.evidence_id) == (None if again else tc.C1500, first) and m.close_evidence_ids == ((second, f) if again else (f,))
    assert (r.unresolved, r.missing) == ((m.ticker,), ()) if again else ((), (m.ticker,))
    alone = Tape()
    alone.rows = [x for x in t.rows if x["raw_ref"] in m.close_evidence_ids]
    assert member_b(alone, minute(7))[1].close_time_ns == m.close_time_ns
    assert member_b(t, minute(4))[1].close_time_ns == utc_ns("2030-01-01T14:05:00Z")


def test_redelivered_contradictions_list_the_copy_that_sets_their_time():
    """两份没写更新时刻而内容不同的目录页，其后又重送一份：相争的范围到重送为止，所列证据须含它。"""
    t = Tape()
    x, y = (closing(c, "13:00:00", **B, event_ticker="SYNBTC-E1", updated_time=None) for c in ("14:05:00", "14:06:00"))
    for at, one in ((0, x), (30, y), (minute(4), y)):
        page(t, at, [one])
    close_frame(t, minute(5), "15:00:00", sent=minute(2), **B)
    _, m = member_b(t, minute(7))
    alone = Tape()
    alone.rows = [r for r in t.rows if r["raw_ref"] in m.close_evidence_ids]
    assert m.close_time_ns is None and member_b(alone, minute(7))[1].close_time_ns is None and len(m.close_evidence_ids) == 4
