"""某系列在决策时刻已知的全部市场。"""

import pytest
import test_contracts as tc
from test_contracts import BTC, ENV, T0, S, Tape, close_frame, closing, table, utc_ns

from kqr.catalog.types import ListingFailure
from kqr.core.canonical import DEEPEST, digest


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


@pytest.mark.parametrize(("run", "whole"), [("r", True), (None, False)])
def test_a_page_fetched_again_is_a_retry_only_inside_one_capture(run, whole):
    """续传重取最后一页，以新取的为准。没有采集标识时分不清是重试还是另一次查询。"""
    t = Tape()
    refs = []
    for n, (rows, cursor, following) in enumerate([([row(1)], None, "a"), ([row(2)], "a", "b"), ([row(3)], "a", "c"), ([row(4)], "c", "")]):
        refs.append(page(t, n, rows, cursor, following))
        t.rows[-1]["run_id"] = run
    r = roster(t, 5)
    assert r.complete == whole and r.evidence_ids == ((refs[0], *refs[2:]) if whole else ()) and set(names(r)) == {"E1", "E2", "E3", "E4"}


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
    nested_events(t, 11, None)
    assert roster(t, 12).complete


def receipt(t, at, *rows, kept, event="discovery_checked", **kw):
    """与录制器所写的同形：市场集合没有变化，不另存原页。"""
    shape = sorted([r["ticker"], r["event_ticker"], str(r["status"]), r["open_time"], r["close_time"]] for r in rows)
    seqs = [r["ingest_seq"] for r in t.rows if r["raw_ref"] in kept]
    body = {"path": "/markets", "event": event, "series": "SYNBTC", "pages": len(kept), "markets": len(rows), "min_close_ts": T0 // S - 300 + at, "requested_at_ns": T0 + at * S - S // 2,
            "markets_sha256": digest(shape), "terms_sha256": "a", "kept_terms_sha256": "a", "kept_ingest_seqs": seqs}  # fmt: skip
    return t.add(at, "rest_event", **{**body, **kw})


def test_a_check_without_change_moves_the_list_forward():
    t = Tape()
    refs = listing(t, 0, [row(1)], [row(2)])
    checked = receipt(t, 60, row(2), row(1), kept=refs)
    r = roster(t, 65, 10 * S)
    assert r.complete and (r.listed_at_ns, r.close_from_ns, r.pages, r.evidence_ids) == (T0 + 60 * S - S // 2, T0 - 240 * S, 2, (*refs, checked))
    assert roster(t, 59, 10 * S).reason == "stale" and roster(t, 80, 10 * S).reason == "stale"
    t.frame(70, "created", ticker="SYNBTC-E3-T")
    receipt(t, 90, row(2), row(1), kept=refs)
    assert roster(t, 95).unresolved == ("SYNBTC-E3-T",)


@pytest.mark.parametrize(("bad", "why"), [
    ({"markets_sha256": "0" * 64}, "receipt_unmatched"), ({"markets_sha256": None}, "receipt_unmatched"), ({"kept_ingest_seqs": []}, "receipt_unmatched"), ({"kept_ingest_seqs": [0]}, "receipt_unmatched"),
    ({"kept_ingest_seqs": None}, "receipt_unreadable"), ({"requested_at_ns": None}, "receipt_unreadable"), ({"requested_at_ns": T0 + 61 * S}, "receipt_unreadable"),
    ({"min_close_ts": T0 // S + 60}, "receipt_unreadable"), ({"min_close_ts": None}, "receipt_unreadable"), ({"pages": 0}, "receipt_unreadable"), ({"series": "SYNHIGH"}, None),
    ({"event": "discovery_failed"}, "discovery_failed"), ({"event": "discovery_skipped", "state": "started"}, "discovery_skipped"), ({"event": "discovery_skipped", "state": "ended"}, None),
])  # fmt: skip
def test_a_check_that_does_not_match_the_kept_pages_moves_nothing(bad, why):
    t = Tape()
    refs = listing(t, 0, [row(1)])
    ref = receipt(t, 60, row(1), kept=refs, **bad)
    r = roster(t, 65, 10 * S)
    assert (r.complete, r.reason, r.listed_at_ns) == (False, "stale", T0)
    assert r.last_failure == (why and ListingFailure(T0 + 60 * S, why, ref))


def test_a_check_cannot_stand_on_pages_that_were_never_a_whole_listing():
    t = Tape()
    half = page(t, 0, [row(1)], None, "a")
    receipt(t, 60, row(1), kept=[half])
    r = roster(t, 65)
    assert (r.complete, r.listed_at_ns, r.last_failure.reason) == (False, None, "receipt_unmatched")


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
