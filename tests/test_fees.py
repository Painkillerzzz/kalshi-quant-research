"""费率版本。答案只由决策时刻已收到的公告决定，与之后的公告、读入次序无关。"""

import dataclasses
import json
import random
from dataclasses import replace

import pytest

from kqr.catalog.fees import FeeSchedule, FeeTable
from kqr.core.canonical import sha256, utc_ns

S = 10**9
H = 3600 * S
T0 = utc_ns("2030-01-01T00:00:00Z")
SCHEDULE = FeeSchedule(0, "https://example.invalid/fees", "0.07", "0.0175", frozenset({"SYN"}))
SER, EV = "/series/fee_changes", "/events/fee_changes"


def iso(t):
    from datetime import UTC, datetime

    return datetime.fromtimestamp((T0 + t) // S, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class Polls:
    """按相对时刻构造目录页记录。"""

    def __init__(self):
        self.rows = []

    def page(self, t, path, body, asked=None, **params):
        raw = body if isinstance(body, str) else json.dumps(body)
        n = len(self.rows)
        self.rows.append({"kind": "rest_page", "source": "kalshi_rest", "environment": "synthetic", "path": path, "params": params, "requested_at_ns": T0 + (t - 1 if asked is None else asked), "received_at_ns": T0 + t,
                          "ingest_seq": n, "raw_ref": f"r{n}", "raw": raw, "raw_sha256": sha256(raw)})  # fmt: skip
        return f"r{n}"

    def series(self, t, kind="quadratic", mult=1, name="SYN"):
        return self.page(t, f"/series/{name}", {"series": {"ticker": name, "fee_type": kind, "fee_multiplier": mult}})

    def series_changes(self, t, *rows):
        body = [{"id": i, "series_ticker": "SYN", "fee_type": k, "fee_multiplier": m, "scheduled_ts": iso(at)} for i, k, m, at in rows]
        return self.page(t, SER, {"series_fee_change_arr": body}, show_historical="true")

    def event(self, t, name="SYN-E", asked=None, **override):
        return self.page(t, "/events", {"events": [{"event_ticker": name, "series_ticker": "SYN", **override}], "cursor": ""}, asked, series_ticker="SYN")

    def event_changes(self, t, *rows, cursor="", asked=None, **params):
        body = [{"id": i, "event_ticker": e, "series_ticker": "SYN", "fee_type_override": k, "fee_multiplier_override": m, "scheduled_ts": iso(at)} for i, e, k, m, at in rows]
        return self.page(t, EV, {"event_fee_changes": body, "cursor": cursor}, asked, limit=200, **params)

    def quiet(self, t, *series_rows):
        """一轮没有事件覆盖的完整轮询。"""
        self.series(t)
        self.series_changes(t, *series_rows)
        self.event(t)
        self.event_changes(t)
        return self


def ask(polls, trade, decided=None, event="SYN-E", schedule=SCHEDULE, **kw):
    table = FeeTable(polls.rows if isinstance(polls, Polls) else polls, schedule, **kw)
    return table.fee_as_of("synthetic", "SYN", event, T0 + trade, T0 + (trade if decided is None else decided))


def brief(a):
    v = a.value
    return a.reason or (v.scope, v.fee_type, v.multiplier, v.effective_to_ns and (v.effective_to_ns - T0) // H, v.status_reason)


def test_plain_series_fee_is_verified_and_carries_every_field():
    a = ask(Polls().quiet(H), H)
    v = a.value
    assert (v.scope, v.scope_ticker, v.multiplier, v.taker_coefficient, v.maker_coefficient, v.maker_multiplier) == ("series", "SYN", "1", "0.07", "0.0175", "0")
    assert (v.effective_from_ns, v.effective_to_ns, v.status, v.status_reason, v.account_precision_e6, v.rounding_rule) == (T0 + H, None, "verified", None, None, "order_accumulator_v1")
    assert (a.available_at_ns, a.evidence_id, a.tier) == (T0 + H, "r0", "V1")
    assert ask(Polls().quiet(H), H - 1).reason == ask(Polls().quiet(H), H - 1, H).reason == "not_yet_available"


def test_announced_change_bounds_the_current_version_and_can_be_queried_ahead():
    p = Polls().quiet(H).quiet(2 * H, ("a", "quadratic", 0.5, 9 * H))
    assert brief(ask(p, H)) == ("series", "quadratic", "1", None, None)  # 当时还不知道
    assert brief(ask(p, 2 * H)) == ("series", "quadratic", "1", 9, None)
    assert brief(ask(p, 9 * H - 1, 2 * H)) == ("series", "quadratic", "1", 9, None)
    later = ask(p, 9 * H, 2 * H)
    assert brief(later) == ("series", "quadratic", "0.5", None, None) and later.value.effective_from_ns == T0 + 9 * H
    assert ask(p, H).value.fee_version_id == ask(p, 2 * H).value.fee_version_id != later.value.fee_version_id


def test_withdrawn_only_when_a_complete_poll_lacks_it():
    p = Polls().quiet(H, ("a", "quadratic", 2, 9 * H)).quiet(2 * H)
    assert ask(p, 9 * H, H).value.multiplier == "2"  # 撤回之前的答案不改写
    assert ask(p, 9 * H, 2 * H).value.multiplier == "1"
    q = Polls().quiet(H, ("a", "quadratic", 2, 9 * H))
    q.page(2 * H, SER, {"series_fee_change_arr": []}, show_historical="true", series_ticker="OTHER")
    assert ask(q, 9 * H, 2 * H).value.multiplier == "2"


def test_event_change_survives_an_unfinished_poll_and_joins_its_pages():
    p = Polls().quiet(H)
    p.event_changes(H, ("x", "SYN-E", "quadratic", 3, 9 * H))
    p.event_changes(2 * H, ("y", "SYN-F", "quadratic", 4, 9 * H), cursor="c1")
    assert ask(p, 9 * H, 2 * H).value.multiplier == "3"  # 只收到首页
    p.event_changes(2 * H + S, ("x", "SYN-E", "quadratic", 3, 9 * H), cursor="c1")
    assert ask(p, 9 * H, 2 * H + S).value.multiplier == "3"  # 游标不相接，不成链
    q = Polls().quiet(H)
    q.event_changes(H, ("x", "SYN-E", "quadratic", 3, 9 * H))
    q.event_changes(2 * H, ("y", "SYN-F", "quadratic", 4, 9 * H), cursor="c1")
    q.rows.append({**q.rows[-1], "ingest_seq": 99, "raw_ref": "last", "received_at_ns": T0 + 2 * H + S, "params": {"limit": 200, "cursor": "c1"},
                   "raw": json.dumps({"event_fee_changes": [], "cursor": ""})})  # fmt: skip
    assert ask(q, 9 * H, 2 * H).value.multiplier == "3" and ask(q, 9 * H, 2 * H + S).value.multiplier == "1"
    assert ask(q, 9 * H, 2 * H + S, event="SYN-F").value.multiplier == "4"


def test_effective_change_stays_after_leaving_the_upcoming_list():
    p = Polls().quiet(H)
    p.event_changes(H, ("x", "SYN-E", None, 3, 2 * H))
    p.event_changes(2 * H + 60 * S)
    assert ask(p, 2 * H + 60 * S).value.multiplier == "3"
    q = Polls().quiet(H)
    q.event_changes(H, ("x", "SYN-E", None, 3, 2 * H))
    q.event_changes(2 * H - 10 * S)  # 本机时钟略慢于服务端：即将生效的一刻消失，不当作撤回
    assert ask(q, 2 * H).value.multiplier == "3"


def test_rescheduled_change_moves():
    p = Polls().quiet(H, ("a", "quadratic", 2, 5 * H)).quiet(2 * H, ("a", "quadratic", 2, 9 * H))
    assert ask(p, 6 * H, H).value.multiplier == "2" and brief(ask(p, 6 * H, 2 * H)) == ("series", "quadratic", "1", 9, None)


def test_event_override_wins_falls_back_per_field_and_can_be_cleared():
    p = Polls().quiet(H, ("a", "quadratic", 5, 6 * H))
    p.event_changes(H, ("x", "SYN-E", None, 3, 4 * H), ("y", "SYN-E", None, None, 8 * H))
    got = [brief(ask(p, t * H, H)) for t in (1, 4, 6, 8)]
    assert got == [("series", "quadratic", "1", 4, None), ("event", "quadratic", "3", 8, None), ("event", "quadratic", "3", 8, None), ("series", "quadratic", "5", None, None)]
    assert brief(ask(p, 6 * H, H, event="SYN-G"))[:3] == ("series", "quadratic", "5")
    kind = Polls().quiet(H)
    kind.event_changes(H, ("x", "SYN-E", "quadratic_with_maker_fees", None, 4 * H))
    v = ask(kind, 4 * H, H).value
    assert (v.scope, v.scope_ticker, v.multiplier, v.maker_multiplier, v.status_reason) == ("event", "SYN-E", "1", None, "maker_multiplier_unverified")


def test_override_already_in_force_is_read_from_the_event_page():
    p = Polls().quiet(H)
    p.event(2 * H, fee_type_override="quadratic", fee_multiplier_override=0)
    assert ask(p, H).value.multiplier == "1" and ask(p, 2 * H).value.multiplier == "0"
    p.event(3 * H)
    assert ask(p, 3 * H).value.multiplier == "1"  # 事件页不再有覆盖，即已解除


@pytest.mark.parametrize("skip, why", [("series", "series_page_stale"), ("series_changes", "series_changes_stale"), ("event", "event_page_stale"), ("event_changes", "event_changes_stale")])
def test_missing_or_old_poll_cannot_be_verified(skip, why):
    p = Polls().quiet(0)
    for name in ("series", "series_changes", "event", "event_changes"):
        if name != skip:
            getattr(p, name)(3 * H)
    v = ask(p, 3 * H).value
    assert (v.status, v.status_reason) == ("scenario", why)
    assert ask(p, H).value.status == "verified" and ask(p, H + 1).value.status == "scenario"
    assert ask(p, 3 * H, max_poll_age_ns=3 * H).value.status == "verified"


def test_never_polled_and_other_reasons_are_all_named():
    p = Polls()
    p.series(H)
    late = FeeSchedule(T0 + 5 * H, "u", "0.07", "0.0175", frozenset())
    assert ask(p, H, schedule=late).value.status_reason == "before_fee_schedule,series_not_confirmed,series_changes_stale,event_page_stale,event_changes_stale"
    assert ask(p, 5 * H, H, schedule=late).value.status_reason.startswith("series_not_confirmed")
    assert ask(p, H, schedule=late).value.effective_to_ns is None  # 费率内容不变，只是证据等级不同


def test_unknown_types_are_unsupported_and_simultaneous_contradiction_conflicts():
    for kind in ("flat", "brand_new"):
        p = Polls()
        p.series(H, kind)
        a = ask(p, H)
        assert (a.reason, a.detail, a.value) == ("unsupported", kind, None)
    p = Polls().quiet(H, ("a", "quadratic", 2, 5 * H), ("b", "quadratic", 3, 5 * H))
    assert brief(ask(p, 4 * H, H))[3] == 5
    a = ask(p, 5 * H, H)
    assert a.reason == "conflict" and a.evidence_id == "r1"
    same = Polls().quiet(H, ("a", "quadratic", 2, 5 * H), ("b", "quadratic", 2.0, 5 * H))
    assert ask(same, 5 * H, H).value.multiplier == "2"


def test_series_page_repeats_do_not_split_the_interval():
    p = Polls().quiet(H).quiet(2 * H).quiet(3 * H)
    assert ask(p, 3 * H).value.effective_from_ns == T0 + H and ask(p, 3 * H).evidence_id == "r0"
    p.series(4 * H, mult=2)  # 未公布的变化：从看到时起算
    assert ask(p, 4 * H).value.multiplier == "2" and ask(p, 4 * H - 1).value.multiplier == "1"


def test_bad_pages_are_set_aside_whole_and_do_not_refresh_the_poll():
    good = {"id": "a", "series_ticker": "SYN", "fee_type": "quadratic", "fee_multiplier": 2, "scheduled_ts": iso(5 * H)}
    bad = [
        (SER, "not json"), (SER, []), (SER, {}), (SER, {"series_fee_change_arr": [good, {**good, "id": "b", "fee_multiplier": "2"}]}),
        *((SER, {"series_fee_change_arr": [good, {**good, "id": "b", k: v}]}) for k, v in (("fee_multiplier", -1), ("fee_multiplier", True), ("fee_multiplier", None), ("fee_multiplier", 1e300), ("scheduled_ts", "soon"), ("fee_type", None), ("id", 5))),
        (SER, {"series_fee_change_arr": [good, {k: v for k, v in good.items() if k != "scheduled_ts"}]}),
        ("/series/SYN", {"series": {"ticker": "OTHER", "fee_type": "quadratic", "fee_multiplier": 2}}), ("/series/SYN", {"series": None}),
        (EV, {"event_fee_changes": [], "cursor": 5}), (EV, {"event_fee_changes": [{"id": "x"}], "cursor": ""}), ("/events", {"events": [{"event_ticker": 1}], "cursor": ""}),
    ]  # fmt: skip
    for path, body in bad:
        p = Polls().quiet(0)
        ref = p.page(2 * H, path, body)
        table = FeeTable(p.rows, SCHEDULE)
        assert [r["raw_ref"] for r in table.rejected] == [ref], body
        v = table.fee_as_of("synthetic", "SYN", "SYN-E", T0 + 5 * H, T0 + 2 * H).value
        assert v.multiplier == "1" and v.status == "scenario"


def test_environments_do_not_mix():
    p = Polls().quiet(H)
    assert FeeTable(p.rows, SCHEDULE).fee_as_of("prod", "SYN", "SYN-E", T0 + H, T0 + H).reason == "not_yet_available"


def test_future_records_and_input_order_never_change_an_answer():
    rng = random.Random(5)
    for _ in range(25):
        p = Polls()
        for _ in range(14):
            t, at = rng.randrange(20) * H, rng.randrange(24) * H
            pick = rng.randrange(5)
            if pick == 0:
                p.series(t, mult=rng.choice((1, 2)))
            elif pick == 1:
                p.series_changes(t, *((i, "quadratic", rng.choice((1, 2)), rng.randrange(24) * H) for i in "abc" if rng.random() < 0.6))
            elif pick == 2:
                p.event_changes(t, *((i, "SYN-E", None, rng.choice((None, 3)), rng.randrange(24) * H) for i in "xy" if rng.random() < 0.6), cursor=rng.choice(("", "", "c")))
            elif pick == 3:
                p.event(t, **rng.choice(({}, {"fee_multiplier_override": 4})))
            else:
                p.quiet(t, ("d", "quadratic", 7, at))
        whole, mixed = FeeTable(p.rows, SCHEDULE), FeeTable(rng.sample(p.rows, len(p.rows)), SCHEDULE)
        for d in range(0, 20, 3):
            past = FeeTable([r for r in p.rows if r["received_at_ns"] <= T0 + d * H], SCHEDULE)
            for t in range(0, 24, 4):
                q = ("synthetic", "SYN", "SYN-E", T0 + t * H, T0 + d * H)
                assert whole.fee_as_of(*q) == mixed.fee_as_of(*q) == past.fee_as_of(*q)


def test_an_announcement_is_unknown_before_it_is_received_and_applies_only_from_its_effective_time():
    p = Polls().quiet(100 * S).quiet(200 * S, ("a", "quadratic", 2, 300 * S))
    show = lambda trade, decided: (a := ask(p, trade * S, decided * S)).reason or a.value.multiplier  # noqa: E731
    assert [show(400, d) for d in (99, 199, 200, 400)] == ["not_yet_available", "1", "2", "2"]
    assert [show(t, 200) for t in (200, 299, 300)] == ["1", "1", "2"]
    assert ask(p, 400 * S, 200 * S - 1).value.multiplier == "1"


NOT_NS = [float("nan"), float("inf"), float("-inf"), True, 1.0, "1", None]


@pytest.mark.parametrize("bad", NOT_NS, ids=repr)
@pytest.mark.parametrize("series", ["SYN", "NEVER"])
def test_only_integer_nanoseconds_are_accepted_in_queries(bad, series):
    table = FeeTable(Polls().quiet(100 * S).rows, SCHEDULE)
    for trade, decided in ((bad, T0 + H), (T0 + H, bad)):
        with pytest.raises(ValueError, match="整数纳秒"):
            table.fee_as_of("synthetic", series, "SYN-E", trade, decided)


@pytest.mark.parametrize("bad", NOT_NS, ids=repr)
def test_only_integer_nanoseconds_are_accepted_when_building(bad):
    rows = Polls().quiet(100 * S).rows
    with pytest.raises(ValueError, match="整数纳秒"):
        FeeTable([*rows, {**rows[0], "received_at_ns": bad}], SCHEDULE)
    with pytest.raises(ValueError, match="整数纳秒"):
        FeeTable(rows, SCHEDULE, max_poll_age_ns=bad)
    with pytest.raises(ValueError, match="整数纳秒"):
        FeeTable(rows, replace(SCHEDULE, effective_from_ns=bad))


def test_a_negative_poll_age_is_refused():
    with pytest.raises(ValueError):
        FeeTable([], SCHEDULE, max_poll_age_ns=-1)


@pytest.mark.parametrize("before, kept", [(119, True), (120, True), (121, False)])
@pytest.mark.parametrize("scope", ["系列", "事件"])
def test_a_change_missing_within_the_grace_counts_as_effective_and_outside_it_as_withdrawn(scope, before, kept):
    at, p = 9 * H - before * S, Polls().quiet(H)
    if scope == "系列":
        p.series_changes(H, ("a", "quadratic", 2, 9 * H))
        p.series_changes(at)
    else:
        p.event_changes(H, ("a", "SYN-E", "quadratic", 2, 9 * H))
        p.event_changes(at)
    assert ask(p, 9 * H, at - 1).value.multiplier == "2"  # 旧决策不变
    assert ask(p, 9 * H, at).value.multiplier == ("2" if kept else "1")
    assert ask(p, 9 * H - 1, at).value.multiplier == "1"


def test_a_broken_page_never_withdraws_and_a_full_retry_does():
    p = Polls().quiet(H)
    p.event_changes(H, ("a", "SYN-E", "quadratic", 2, 9 * H))
    p.event_changes(2 * H, cursor="c1")
    p.page(2 * H + S, EV, "{", limit=200, cursor="c1")  # 末页是坏页
    p.event_changes(2 * H + 2 * S, cursor="c1")  # 从头重试，仍未走完
    assert ask(p, 9 * H, 2 * H + 2 * S).value.multiplier == "2"
    p.event_changes(2 * H + 3 * S, **{"cursor": ""})
    assert [ask(p, 9 * H, 2 * H + n * S).value.multiplier for n in (1, 2, 3)] == ["2", "2", "1"]


def test_digest_follows_the_pages_and_settings_but_not_the_input_order():
    rows = Polls().quiet(H).quiet(2 * H).rows
    base = FeeTable(rows, SCHEDULE).sha256
    assert FeeTable(rows[::-1], SCHEDULE).sha256 == base == FeeTable([*rows, {**rows[0], "path": "/markets"}], SCHEDULE).sha256  # 不读的页不计
    changed = [
        FeeTable(rows[:-1], SCHEDULE), FeeTable([{**rows[0], "raw_ref": "x"}, *rows[1:]], SCHEDULE), FeeTable([{**rows[0], "raw": rows[0]["raw"] + " "}, *rows[1:]], SCHEDULE),
        FeeTable([{**rows[0], "received_at_ns": T0}, *rows[1:]], SCHEDULE), FeeTable([{**rows[0], "environment": "demo"}, *rows[1:]], SCHEDULE),
        FeeTable(rows, SCHEDULE, max_poll_age_ns=1), FeeTable(rows, dataclasses.replace(SCHEDULE, confirmed_series=frozenset())),
    ]  # fmt: skip
    assert len({base, *(t.sha256 for t in changed)}) == len(changed) + 1


# ---- 推送帧 ----


def fee_frame(polls, t, kind="quadratic", mult=2, seq=1, sent="same", conn="a", sid=1, event="SYN-E", what="event_fee_update", **msg):
    """事件费率变更的推送。sent 为相对时刻，None 为没有写。"""
    body = {"event_ticker": event, "fee_type_override": kind, "fee_multiplier_override": mult} | msg
    raw = {"type": what, "sid": sid, "seq": seq, "sending_ts_ms": None if sent is None else (T0 + (t if sent == "same" else sent)) // 10**6, "msg": body}
    raw, n = json.dumps({k: v for k, v in raw.items() if v is not None}), len(polls.rows)
    polls.rows.append({"kind": "ws_frame", "source": "kalshi_ws", "environment": "synthetic", "connection_instance_id": conn, "received_at_ns": T0 + t, "ingest_seq": n, "raw_ref": f"r{n}", "raw": raw, "raw_sha256": sha256(raw)})  # fmt: skip
    return f"r{n}"


def mults(polls, *times, **kw):
    """各时刻以当时所知查得的乘数，或原因。"""
    return [(a.reason or a.value.multiplier) for a in (ask(polls, t, **kw) for t in times)]


CLEAR, MS = {"kind": None, "mult": None}, 10**6


def test_a_pushed_override_counts_from_when_it_arrived_until_it_is_cleared():
    p = Polls().quiet(H)
    ref = fee_frame(p, 2 * H, sent=2 * H - S)
    fee_frame(p, 2 * H + 30 * S, seq=2, **CLEAR)
    assert mults(p, 2 * H - 1, 2 * H, 2 * H + 29 * S, 2 * H + 30 * S) == ["1", "2", "2", "1"]
    a = ask(p, 2 * H)
    assert (a.value.scope, a.evidence_id, a.available_at_ns - T0) == ("event", ref, 2 * H)
    assert ask(p, 3 * H, decided=2 * H - 1).value.multiplier == "1"  # 当时还不知道


def test_a_page_still_showing_what_was_just_replaced_is_not_followed_until_the_next_round():
    """页面滞后，还是又改了回去而推送未到，分不清。"""
    p = Polls().quiet(H)
    fee_frame(p, 2 * H)
    fee_frame(p, 2 * H + 30 * S, seq=2, **CLEAR)
    p.event(2 * H + 40 * S, fee_type_override="quadratic", fee_multiplier_override=2)
    assert mults(p, 2 * H + 39 * S, 2 * H + 50 * S) == ["1", "conflict"]
    p.event(2 * H + 600 * S, fee_type_override="quadratic", fee_multiplier_override=2)
    assert mults(p, 2 * H + 600 * S) == ["2"]


def test_the_other_route_delivering_an_older_change_late_does_not_bring_it_back():
    p = Polls().quiet(H)
    fee_frame(p, 2 * H)
    fee_frame(p, 2 * H + 10 * S, seq=2, **CLEAR)
    fee_frame(p, 2 * H + 12 * S, conn="b", sent=2 * H)
    fee_frame(p, 2 * H + 13 * S, conn="b", seq=2, sent=2 * H + 10 * S, **CLEAR)
    assert mults(p, 2 * H + 9 * S, 2 * H + 12 * S, 2 * H + 13 * S) == ["2", "1", "1"]


@pytest.mark.parametrize("sent", [None, 2 * H])
def test_different_changes_that_cannot_be_ordered_stop_until_a_page(sent):
    """两条订阅给出不同内容，没有发出时刻或时刻相同。"""
    p = Polls().quiet(H)
    a = fee_frame(p, 2 * H, sent=sent)
    b = fee_frame(p, 2 * H + S, mult=3, conn="b", sent=sent)
    c = fee_frame(p, 2 * H + 2 * S, mult=3, seq=2)  # 停用期间更晚的推送也列为证据
    got = ask(p, 2 * H + 3 * S)
    assert (got.reason, {got.evidence_id, *got.related_evidence}) == ("conflict", {a, b, c}) and mults(p, 2 * H) == ["2"]
    p.event(2 * H + 600 * S, fee_type_override="quadratic", fee_multiplier_override=3)
    assert mults(p, 2 * H + 599 * S, 2 * H + 600 * S) == ["conflict", "3"]


def test_within_one_subscription_the_sequence_decides():
    p = Polls().quiet(H)
    fee_frame(p, 2 * H, seq=5, sent=None)
    fee_frame(p, 2 * H + S, seq=4, sent=None, mult=3)
    assert mults(p, 2 * H + 2 * S) == ["2"]
    fee_frame(p, 2 * H + 3 * S, seq=6, sent=None, mult=3)
    assert mults(p, 2 * H + 3 * S) == ["3"]


@pytest.mark.parametrize("fee_first", [True, False])
@pytest.mark.parametrize("other", ["event_fee_update", "market_lifecycle_v2", "event_lifecycle", "event_finalized", "milestone_updated"])
def test_another_content_under_the_same_key_stops_the_event(other, fee_first):
    """同一频道的各种帧共用序号。"""
    p = Polls().quiet(H)
    steps = [lambda t: fee_frame(p, t, seq=7), lambda t: fee_frame(p, t, seq=7, what=other, event="SYN-F", mult=3)]
    refs = {step(t) for step, t in zip(steps if fee_first else steps[::-1], (2 * H, 2 * H + S), strict=True)}
    a = ask(p, 2 * H + S)
    assert (a.reason, {a.evidence_id, *a.related_evidence}) == ("conflict", refs)
    assert mults(p, 2 * H) == ["2" if fee_first else "1"]


def test_a_collision_found_after_a_later_page_confirmed_the_fee_changes_nothing():
    p = Polls().quiet(H)
    fee_frame(p, 2 * H, seq=7)
    p.event(2 * H + 600 * S, fee_type_override="quadratic", fee_multiplier_override=2)
    p.rows[-1]["requested_at_ns"] = p.rows[-1]["received_at_ns"] - S
    fee_frame(p, 2 * H + 700 * S, seq=7, what="event_finalized")
    assert mults(p, 2 * H + 700 * S) == ["2"]


@pytest.mark.parametrize("bad", [{"sid": 0}, {"seq": -1}, {"seq": "1"}, {"sid": None}, {"sid": True}, {"mult": "2"}, {"mult": -1}, {"kind": 5}, {"kind": ""}])
def test_a_change_that_cannot_be_read_or_keyed_is_not_applied_and_stops_the_event(bad):
    p = Polls().quiet(H)
    ref = fee_frame(p, 2 * H, **bad)
    table = FeeTable(p.rows, SCHEDULE)
    a = ask(p, 2 * H)
    assert (a.reason, a.evidence_id) == ("conflict", ref) and [r["raw_ref"] for r in table.rejected] == [ref]
    assert mults(p, 2 * H, event="SYN-F") == ["1"] and mults(p, 2 * H - 1) == ["1"]
    p.event(2 * H + 600 * S)
    assert mults(p, 2 * H + 600 * S) == ["1"]


@pytest.mark.parametrize("gone", ["fee_type_override", "fee_multiplier_override"])
def test_an_absent_field_is_not_read_as_cleared(gone):
    """协议要求两个字段必有，清除写作 null。"""
    p = Polls().quiet(H)
    fee_frame(p, 2 * H)
    body = json.loads(p.rows[-1]["raw"])
    del body["msg"][gone]
    p.rows[-1]["raw"] = json.dumps(body)
    assert mults(p, 2 * H) == ["conflict"]


def test_a_frame_sent_before_the_last_page_was_asked_for_does_not_override_it():
    """稍早的分不清先后，停用；早出时钟宽限的是旧消息，不理会。内容相同则无事。"""
    for early, mult, want in ((S, 2, "conflict"), (600 * S, 2, "1"), (S, None, "1")):
        p = Polls().quiet(H)
        p.event(2 * H)
        p.rows[-1]["requested_at_ns"] = T0 + 2 * H - S
        fee_frame(p, 2 * H + S, kind=None, mult=mult, sent=2 * H - S - early)
        assert mults(p, 2 * H + S) == [want]


def test_frames_do_not_depend_on_reading_order_and_are_part_of_the_input_digest():
    p = Polls().quiet(H)
    plain = FeeTable(p.rows, SCHEDULE).sha256
    fee_frame(p, 2 * H, what="orderbook_delta")
    assert FeeTable(p.rows, SCHEDULE).sha256 == plain
    fee_frame(p, 2 * H)
    fee_frame(p, 2 * H)  # 重送
    fee_frame(p, 2 * H + S, seq=2, mult=3)
    fee_frame(p, 2 * H + 2 * S, conn="b", sent=2 * H)
    want = FeeTable(p.rows, SCHEDULE).sha256, mults(p, 2 * H, 2 * H + 2 * S)
    assert want[0] != plain and want[1] == ["2", "3"]
    for seed in range(5):
        random.Random(seed).shuffle(p.rows)
        assert (FeeTable(p.rows, SCHEDULE).sha256, mults(p, 2 * H, 2 * H + 2 * S)) == want


def test_a_frame_does_not_stand_in_for_the_event_page():
    """推送只说明这一次变更，不证明没有漏掉别的。"""
    p = Polls()
    p.series(H)
    p.series_changes(H)
    p.event_changes(H)
    fee_frame(p, H)
    assert ask(p, H).value.status_reason == "event_page_stale"


SETTING = {"fee_type_override": "quadratic", "fee_multiplier_override": 2}


@pytest.mark.parametrize("clear", [False, True])
@pytest.mark.parametrize("early", [3 * H, 121 * S, 120 * S, S, 1, 0])
def test_a_push_matching_a_change_not_yet_due_is_not_applied_early(early, clear):
    """也可能只是预告。从收到到到期之间未知，到期后按排期；此前的答案不变。"""
    p, due = Polls().quiet(H), 5 * H
    p.event(H + 1, **(SETTING if clear else {}))
    p.event_changes(H + 2, ("c1", "SYN-E", *((None, None) if clear else ("quadratic", 2)), due))
    old, new = ("2", "1") if clear else ("1", "2")
    before = [ask(p, t, decided=due - early - 1) for t in (due - early - 1, due - 1, due)]
    fee_frame(p, due - early, **(CLEAR if clear else {}))
    assert mults(p, due - early - 1, due - early, due - 1, due) == [old, *(["conflict"] * 2 if early else [new, old]), new]
    assert [ask(p, t, decided=due - early - 1) for t in (due - early - 1, due - 1, due)] == before
    if early:
        assert [ask(p, t, decided=due - early).reason for t in (due - 1, due)] == ["conflict", None]  # 当时即知到期后的费率


def test_an_announcement_later_withdrawn_or_contradicted_waits_for_a_page():
    for other in (False, True):
        p = Polls().quiet(H)
        p.event_changes(2 * H, ("c1", "SYN-E", "quadratic", 2, 5 * H))
        fee_frame(p, 3 * H)
        fee_frame(p, 3 * H + S, seq=2, mult=3) if other else p.event_changes(3 * H + S)
        assert mults(p, 5 * H) == ["conflict"]
        p.event(6 * H)
        assert mults(p, 6 * H) == ["1"]


@pytest.mark.parametrize("how", ["collision", "unreadable", "unordered"])
def test_a_scheduled_change_falling_due_does_not_end_a_stop(how):
    """只有最近一份不可信证据之后才发起的事件页能恢复；停用过的时段此后仍为未知。"""
    p = Polls().quiet(10 * S)
    p.event_changes(11 * S, ("c1", "SYN-E", "quadratic", 2, 600 * S))
    first = {"collision": {"seq": 7, "mult": 3}, "unreadable": {"mult": "x"}, "unordered": {"mult": 3, "sent": 200 * S}}[how]
    second = {"collision": {"seq": 7, "mult": 4}, "unreadable": {"seq": 0}, "unordered": {"mult": 4, "conn": "b", "sent": 200 * S}}[how]
    fee_frame(p, 299 * S, **first)
    fee_frame(p, 300 * S, **second)
    assert mults(p, 300 * S, 601 * S) == ["conflict"] * 2 and mults(p, 601 * S, event="SYN-F") == ["1"]
    p.event(602 * S, asked=300 * S, **SETTING)  # 停用之前或同时发起的旧页
    p.event(603 * S, asked=601 * S, **SETTING)
    del p.rows[-1]["requested_at_ns"]
    assert mults(p, 604 * S) == ["conflict"]
    past = [ask(p, t, decided=604 * S) for t in (298 * S, 300 * S, 601 * S)]
    p.event(700 * S, asked=604 * S, **SETTING)
    assert mults(p, 699 * S, 700 * S) == ["conflict", "2"] and ask(p, 699 * S, decided=800 * S).reason == "conflict"
    assert [ask(p, t, decided=604 * S) for t in (298 * S, 300 * S, 601 * S)] == past and [a.reason for a in past] == [None, "conflict", "conflict"]
    v = ask(p, 298 * S, decided=800 * S).value
    assert v.effective_to_ns - T0 == 299 * S
    assert ask(p, 800 * S).value.effective_from_ns - T0 == 700 * S


def test_later_bad_evidence_during_a_stop_needs_a_page_asked_after_it():
    p = Polls().quiet(H)
    a, b = fee_frame(p, 2 * H, seq=0), fee_frame(p, 2 * H + 10 * S, seq=-1)
    p.event(2 * H + 11 * S, asked=2 * H + 5 * S)
    got = ask(p, 2 * H + 11 * S)
    assert (got.reason, {got.evidence_id, *got.related_evidence}) == ("conflict", {a, b})
    p.event(2 * H + 20 * S, asked=2 * H + 10 * S + 1)
    assert mults(p, 2 * H + 20 * S) == ["1"]


@pytest.mark.parametrize("bad_in_page", [False, True])
@pytest.mark.parametrize("kw, page, want", [({}, {}, "2"), (CLEAR, SETTING, "1")])
def test_a_change_arriving_while_the_recovery_page_is_in_flight_is_not_lost(kw, page, want, bad_in_page):
    """停用后发起的页，若其间又到了更晚的推送，页面可能还是旧的，须等再下一次。"""
    p = Polls().quiet(50 * S)
    fee_frame(p, 100 * S, seq=-1)
    fee_frame(p, 102 * S, seq=2, conn="b" if bad_in_page else "a", **kw)
    p.event(103 * S, asked=101 * S, **page)
    p.event(104 * S, asked=102 * S, **page)  # 与推送同时发起，也不能证明在其后
    assert mults(p, 103 * S, 104 * S) == ["conflict"] * 2
    past = ask(p, 103 * S, decided=104 * S)
    p.event(110 * S, asked=104 * S + 1, **({} if kw else SETTING))
    assert mults(p, 109 * S, 110 * S) == ["conflict", want] and ask(p, 103 * S, decided=200 * S).reason == "conflict" and ask(p, 103 * S, decided=104 * S) == past


def test_copies_and_older_changes_during_a_stop_do_not_delay_recovery():
    p = Polls().quiet(50 * S)
    fee_frame(p, 90 * S, seq=5)
    fee_frame(p, 100 * S, seq=-1)
    for kw in ({"seq": 5, "sent": 90 * S}, {"seq": 4, "mult": 3}, {"seq": 5, "conn": "b", "sent": 90 * S}, {"seq": 4, "conn": "b", "sent": 80 * S, "mult": 3}):
        fee_frame(p, 102 * S, **kw)
    p.event(103 * S, asked=101 * S, **SETTING)
    assert mults(p, 102 * S, 103 * S) == ["conflict", "2"]


def test_a_change_without_a_sending_time_may_be_new_even_when_it_repeats_the_last_one():
    """另一条连接送来与上一份相同而没有发出时刻的推送：可能是迟到的同一份，也可能是清除之后又设置。"""
    p = Polls().quiet(50 * S)
    fee_frame(p, 190 * S, sent=None)
    fee_frame(p, 191 * S, sent=None, conn="b")
    assert mults(p, 191 * S) == ["2"]
    p.event(600 * S)
    fee_frame(p, 700 * S, sent=None, conn="b", seq=9)
    assert mults(p, 600 * S, 700 * S) == ["1", "conflict"]
    p = Polls().quiet(50 * S)
    fee_frame(p, 190 * S, sent=None)
    fee_frame(p, 200 * S, seq=-1)
    fee_frame(p, 202 * S, sent=None, conn="b")
    p.event(203 * S, asked=201 * S)
    assert mults(p, 203 * S) == ["conflict"]


def test_a_change_older_than_an_unorderable_one_already_received_is_ignored():
    """与已采用的那份分不清先后、但有发出时刻的一份，仍能证明随后到的更早。"""
    p = Polls().quiet(50 * S)
    fee_frame(p, 300 * S, sent=None)
    fee_frame(p, 307 * S, conn="b", seq=3, sent=306 * S)
    fee_frame(p, 308 * S, seq=2, sent=305 * S, **CLEAR)
    fee_frame(p, 309 * S, seq=3, sent=306 * S)
    assert mults(p, 307 * S, 308 * S, 309 * S) == ["2", "2", "2"]


def test_a_change_overtaken_by_an_unorderable_one_is_not_applied():
    """先到一份没有发出时刻、与现值相同的，随后到的变更可能比它更早。"""
    for late, sent, want in ((S, 309 * S, "conflict"), (121 * S, 309 * S, "conflict"), (121 * S, 310 * S + MS, "3")):
        p = Polls().quiet(50 * S)
        fee_frame(p, 300 * S)
        b = fee_frame(p, 310 * S, conn="b", sent=None, seq=5)
        c = fee_frame(p, 310 * S + late, seq=2, mult=3, sent=sent)
        got = ask(p, 310 * S + late)
        assert (got.reason or got.value.multiplier) == want and (want == "3" or {got.evidence_id, *got.related_evidence} == {b, c})


@pytest.mark.parametrize("asked", [301 * S, 302 * S])
@pytest.mark.parametrize("clear", [False, True])
def test_an_unorderable_repeat_makes_a_page_already_in_flight_doubtful(clear, asked):
    """值没有变，但它可能是页面那个值之后又设回来的。"""
    kw, shown = (CLEAR, SETTING) if clear else ({}, {**SETTING, "fee_multiplier_override": 3})
    p = Polls().quiet(50 * S)
    fee_frame(p, 80 * S, seq=1, mult=5)
    fee_frame(p, 90 * S, seq=2, **kw)
    b, old = fee_frame(p, 302 * S, conn="b", sent=None, **kw), "1" if clear else "2"
    assert mults(p, 302 * S) == [old]
    page = p.event(303 * S, asked=asked, **shown)
    got, past = ask(p, 303 * S), ask(p, 302 * S, decided=302 * S)
    assert (got.reason, {got.evidence_id, *got.related_evidence}) == ("conflict", {b, page})
    p.event(310 * S, asked=304 * S, **shown)
    assert mults(p, 309 * S, 310 * S) == ["conflict", "2" if clear else "3"]
    assert ask(p, 302 * S, decided=302 * S) == past and ask(p, 305 * S, decided=400 * S).reason == "conflict"


def test_a_repeat_known_to_be_old_leaves_the_page_in_flight_usable():
    for kw in ({"seq": 2, "sent": 90 * S}, {"seq": 1, "mult": 5, "sent": None}, {"seq": 7, "conn": "b", "sent": 90 * S}, {"seq": 7, "conn": "b", "mult": 5, "sent": 80 * S}):
        p = Polls().quiet(50 * S)
        fee_frame(p, 90 * S, seq=2)
        fee_frame(p, 302 * S, **kw)
        p.event(303 * S, asked=301 * S, **{**SETTING, "fee_multiplier_override": 3})
        assert mults(p, 303 * S) == ["3"]


def test_a_change_without_a_sending_time_right_after_a_page_may_be_older_than_it():
    for late, want in ((20 * S, "conflict"), (121 * S, "2")):
        p = Polls().quiet(50 * S)
        p.event(200 * S)
        fee_frame(p, 200 * S + late, sent=None)
        assert mults(p, 200 * S + late) == [want]


@pytest.mark.parametrize("override", [SETTING, {}])
def test_an_answer_after_a_stop_rests_on_the_page_that_ended_it(override):
    """费率与停用前相同，可用时刻也不得早于恢复它的页；原来的费率依据另列。"""
    p = Polls().quiet(40 * S)
    p.event_changes(45 * S, ("c1", "SYN-E", "quadratic", 7, 600 * S))
    source = p.event(50 * S, **override) if override else "r0"
    before = ask(p, 99 * S)
    fee_frame(p, 100 * S, seq=-1)
    page = p.event(110 * S, asked=109 * S, **override)
    a = ask(p, 120 * S)
    assert (a.value.multiplier, a.evidence_id, a.available_at_ns - T0) == ("2" if override else "1", page, 110 * S) and a.related_evidence == (source,)
    since = ask(p, 99 * S, decided=200 * S)  # 事后问停用之前：依据不变，只是知道了这段费率止于停用
    assert (since.evidence_id, since.available_at_ns, since.value.multiplier, since.value.effective_to_ns - T0) == (before.evidence_id, before.available_at_ns, before.value.multiplier, 100 * S)
    assert ask(p, 99 * S) == before and before.evidence_id == source and ask(p, 105 * S, decided=200 * S).reason == "conflict"
    later = ask(p, 601 * S)  # 排期早已公布，能用它仍须先恢复
    assert (later.value.multiplier, later.evidence_id) == ("7", page)
    newer = p.event(700 * S, **{**SETTING, "fee_multiplier_override": 4}) and p.event(900 * S, **{**SETTING, "fee_multiplier_override": 9})
    assert ask(p, 900 * S).evidence_id == newer


@pytest.mark.parametrize("clear", [False, True])
@pytest.mark.parametrize("asked, back, want", [(120 * S - 1, S, "conflict"), (120 * S, S, "conflict"), (120 * S + 1, S, "old"), (119 * S, 2 * S, "conflict"), (119 * S, S // 2, "conflict"), (1, 300 * S, "conflict")])
def test_a_page_with_the_old_value_is_judged_by_when_it_was_asked_for(clear, asked, back, want):
    """推送后 120 秒内（含）请求的页显示推送之前的值，不论何时返回都停用；更晚请求的照用。"""
    p = Polls().quiet(50 * S)
    old, new = (SETTING, CLEAR) if clear else ({}, {})
    if clear:
        p.event(60 * S, **SETTING)
    fee_frame(p, 300 * S, **new)
    p.event(300 * S + asked + back, asked=300 * S + asked, **old)
    at, before = 300 * S + asked + back, ask(p, 301 * S, decided=299 * S)
    assert mults(p, 300 * S, at) == (["1", "2"] if clear else ["2", "1"])[:1] + [want if want == "conflict" else "2" if clear else "1"]
    p.event(at + 200 * S, **old)
    assert mults(p, at + 200 * S) == ["2" if clear else "1"] and ask(p, 301 * S, decided=299 * S) == before
    if want == "conflict":
        assert ask(p, at, decided=at + 200 * S).reason == "conflict"


@pytest.mark.parametrize("shown", [{}, {**SETTING, "fee_multiplier_override": 3}, SETTING])
def test_a_page_without_its_request_time_cannot_replace_a_pushed_value(shown):
    p = Polls().quiet(50 * S)
    fee_frame(p, 300 * S)
    p.event(900 * S, **shown)
    del p.rows[-1]["requested_at_ns"]
    assert mults(p, 900 * S) == ["2" if shown is SETTING else "conflict"]


@pytest.mark.parametrize("by", ["push", "page", "schedule"])
def test_falling_back_after_a_clearing_rests_on_both_the_clearing_and_the_series(by):
    p = Polls().quiet(H)
    never = ask(p, 2 * H - 1)
    if by == "schedule":
        clearing, at = p.event_changes(2 * H + 20 * S, ("c", "SYN-E", None, None, 2 * H + 30 * S)), 2 * H + 30 * S
    fee_frame(p, 2 * H)
    if by == "push":
        clearing, at = fee_frame(p, 2 * H + 30 * S, seq=2, **CLEAR), 2 * H + 30 * S
        fee_frame(p, 2 * H + 31 * S, seq=2, conn="b", sent=2 * H + 30 * S, **CLEAR)  # 另一路的副本
    elif by == "page":
        clearing, at = p.event(2 * H + 300 * S), 2 * H + 300 * S
    a = ask(p, at + 5 * S)
    known = 2 * H + 20 * S if by == "schedule" else at
    assert (a.value.scope, a.value.multiplier, a.evidence_id, a.available_at_ns - T0, a.related_evidence) == ("series", "1", clearing, known, ("r0",))
    assert (never.evidence_id, never.related_evidence) == ("r0", ())  # 从未覆盖的只凭系列
    s = p.series(at + 600 * S, mult=4)
    b = ask(p, at + 600 * S)
    assert (b.value.multiplier, b.evidence_id, b.related_evidence) == ("4", s, (clearing,))


def test_overlapping_page_requests_with_different_values_cannot_be_ordered():
    p = Polls().quiet(50 * S)
    a = p.event(300 * S, asked=290 * S, **SETTING)
    b = p.event(450 * S, asked=300 * S - 1)
    got = ask(p, 450 * S)
    assert (got.reason, {got.evidence_id, *got.related_evidence}) == ("conflict", {a, b})
    p.event(700 * S, asked=450 * S + 1)
    assert mults(p, 300 * S, 700 * S) == ["2", "1"]
    p = Polls().quiet(50 * S)
    p.event(300 * S, **SETTING)
    p.event(450 * S, asked=420 * S)  # 前一页收到 120 秒内请求的，也可能是页面滞后
    assert mults(p, 450 * S) == ["conflict"]
    p.rows[-1]["requested_at_ns"] += 1
    assert mults(p, 450 * S) == ["1"]


def test_a_page_asked_for_before_a_change_arrived_does_not_override_it():
    """未停用时同理。页面可能是之前的，也可能已含更晚的变更，与推送的发出时刻无关。"""
    for sent, shown, want in ((102 * S, 3, "conflict"), (None, 3, "conflict"), (100 * S, 3, "conflict"), (100 * S, None, "conflict"), (100 * S, 2, "2")):
        p = Polls().quiet(50 * S)
        fee_frame(p, 102 * S, sent=sent)
        p.event(103 * S, asked=101 * S, **({} if shown is None else {**SETTING, "fee_multiplier_override": shown}))
        assert mults(p, 103 * S) == [want]


def test_a_page_in_flight_when_a_scheduled_change_took_effect_does_not_end_a_stop_with_another_value():
    p = Polls().quiet(50 * S)
    p.event_changes(100 * S, ("c", "SYN-E", "quadratic", 2, 600 * S))
    fee_frame(p, 200 * S, seq=-1)
    p.event(602 * S, asked=598 * S, **{**SETTING, "fee_multiplier_override": 3})
    p.event(700 * S, asked=699 * S, **SETTING)
    assert mults(p, 602 * S, 699 * S, 700 * S) == ["conflict", "conflict", "2"]


def test_a_series_page_in_flight_when_a_scheduled_change_took_effect_waits_for_the_next_round():
    for asked, want in ((600 * S, "2"), (600 * S + 1, "3")):
        p = Polls().quiet(50 * S, ("c", "quadratic", 2, 600 * S))
        p.page(602 * S, "/series/SYN", {"series": {"ticker": "SYN", "fee_type": "quadratic", "fee_multiplier": 3}}, asked)
        assert mults(p, 602 * S) == [want]


@pytest.mark.parametrize("clear", [False, True])
@pytest.mark.parametrize("sent, want", [(180 * S - MS, "page"), (180 * S, "conflict"), (300 * S - MS, "conflict"), (300 * S, "conflict"), (300 * S + MS, "conflict"), (303 * S - MS, "conflict"),
                                        (303 * S, "conflict"), (303 * S + MS, "push"), (None, "conflict")])  # fmt: skip
def test_a_change_sent_while_a_page_was_in_flight_does_not_replace_what_it_showed(clear, sent, want):
    """页面在请求与收到之间取得，其间发出的推送先后不明。请求前 120 秒以上发出的更早，收到之后发出的才更晚。"""
    p, kw = Polls().quiet(50 * S), CLEAR if clear else {}
    shown = {**SETTING, "fee_multiplier_override": 3}
    page = p.event(303 * S, asked=300 * S, **shown)
    before = ask(p, 303 * S)
    late = fee_frame(p, 304 * S, seq=1, sent=sent, **kw)
    got, new = ask(p, 304 * S), "1" if clear else "2"
    assert (got.reason or got.value.multiplier) == {"page": "3", "push": new}.get(want, want)
    fee_frame(p, 305 * S, seq=2, mult=3, sent=302 * S if sent is None else max(sent + MS, 302 * S))
    if want == "conflict":
        assert {got.evidence_id, *got.related_evidence} == {page, late} and mults(p, 305 * S) == ["conflict"]
        p.event(330 * S, asked=320 * S, **shown)
        assert mults(p, 329 * S, 330 * S) == ["conflict", "3"]
    assert ask(p, 303 * S) == before and ask(p, 303 * S, decided=400 * S).value.multiplier == "3"


def stopped_at_304(clear):
    """第 303 秒的页已是现值，第 304 秒才收到在途期间发出的推送，停用。"""
    p = Polls().quiet(50 * S)
    p.event(303 * S, asked=300 * S, **{**SETTING, "fee_multiplier_override": 3})
    fee_frame(p, 304 * S, sent=301 * S, **(CLEAR if clear else {}))
    return p, {**SETTING, "fee_multiplier_override": 3}, {} if clear else {**SETTING, "fee_multiplier_override": 4}


@pytest.mark.parametrize("clear", [False, True])
@pytest.mark.parametrize("b_asked", [303 * S + S // 2, 304 * S - 1, 304 * S, 304 * S + 1])
@pytest.mark.parametrize("swapped", [False, True])
def test_overlapping_pages_during_a_stop_cannot_end_it(swapped, b_asked, clear):
    """两页取值不同而请求重叠，与停用前同值的一页也可能更旧。"""
    p, old, new = stopped_at_304(clear)
    before, early = ask(p, 303 * S), b_asked <= 304 * S
    pages = {}
    for at, name in ((308, "a"), (309, "b")) if swapped else ((308, "b"), (309, "a")):
        pages[name] = p.event(at * S, asked=305 * S if name == "a" else b_asked, **(old if name == "a" else new))
    got = ask(p, 309 * S)
    assert got.reason == "conflict" and set(pages.values()) <= {got.evidence_id, *got.related_evidence}
    fresh = "1" if clear else "4"
    assert mults(p, 308 * S) == ["3" if swapped else "conflict" if early or clear else fresh]  # 当时只有一份请求在停用之后的页；120 秒内又见旧值的不算
    fee_frame(p, 310 * S, sent=301 * S, **(CLEAR if clear else {}))  # 重送
    p.event(311 * S, asked=b_asked, **new)
    assert mults(p, 310 * S, 311 * S) == ["conflict"] * 2
    p.event(450 * S, asked=440 * S, **new)
    assert mults(p, 449 * S, 450 * S) == ["conflict", fresh]
    assert ask(p, 309 * S, decided=400 * S).reason == "conflict" and ask(p, 303 * S) == before


@pytest.mark.parametrize("clear", [False, True])
@pytest.mark.parametrize("asked, want", [(308 * S - 1, "conflict"), (308 * S, "conflict"), (308 * S + 1, "3")])
def test_only_a_page_asked_for_after_the_contrary_one_arrived_ends_the_stop(asked, want, clear):
    p, old, new = stopped_at_304(clear)
    p.event(308 * S, asked=303 * S, **new)
    p.event(309 * S, asked=asked, **old)
    assert mults(p, 308 * S, 309 * S) == ["conflict", want]


@pytest.mark.parametrize("clear", [False, True])
@pytest.mark.parametrize("sent, want", [(480 * S - MS, None), (599 * S, None), (600 * S - MS, None), (600 * S, None), (600 * S + MS, "push"), (None, None)])
@pytest.mark.parametrize("late", [False, True])
def test_a_scheduled_change_counts_from_when_it_took_effect_whenever_its_notice_arrived(late, sent, want, clear):
    """同样的排期与推送，谁先收到，证据齐备后都不得给出到期之前的值。"""
    p = Polls().quiet(50 * S)
    row, kw = ("c", "SYN-E", *((None, None) if clear else ("quadratic", 3)), 600 * S), {"mult": 2}
    if clear:
        p.event(60 * S, **{**SETTING, "fee_multiplier_override": 4})
    notice = None if late else p.event_changes(599 * S, row, asked=598 * S)
    push = fee_frame(p, 602 * S, sent=sent, **kw)
    then = ask(p, 602 * S)
    notice = p.event_changes(603 * S, row, asked=598 * S) if late else notice
    got, due = ask(p, 603 * S), "1" if clear else "3"
    if want:
        assert got.value.multiplier == "2"
    elif not late and sent == 480 * S - MS:
        assert got.value.multiplier == due  # 早已被排期取代的推送，没有采用过
    else:
        assert got.reason == "conflict" and {notice, push} <= {got.evidence_id, *got.related_evidence}
        p.event(900 * S, **({} if clear else {**SETTING, "fee_multiplier_override": 3}))
        assert mults(p, 899 * S, 900 * S) == ["conflict", due] and ask(p, 700 * S, decided=900 * S).reason == "conflict"
    assert ask(p, 602 * S) == then


def test_a_late_notice_is_compared_with_pages_as_well_and_a_later_page_outlives_it():
    for asked, got_at, want in ((598 * S, 602 * S, "conflict"), (600 * S, 602 * S, "conflict"), (600 * S + 1, 602 * S, "2"), (None, 602 * S, "conflict")):
        p = Polls().quiet(50 * S)
        p.event(got_at, asked=asked or 0, **SETTING)
        if asked is None:
            del p.rows[-1]["requested_at_ns"]
        p.event_changes(603 * S, ("c", "SYN-E", "quadratic", 3, 600 * S), asked=598 * S)
        assert mults(p, 602 * S, 603 * S) == ["conflict" if asked is None else "2", want]
        p.event_changes(604 * S, ("c", "SYN-E", "quadratic", 3, 700 * S), asked=598 * S)  # 改期：已到期的那次不抹去，新的到期后照常生效
        p.event(800 * S, **{**SETTING, "fee_multiplier_override": 3})
        assert mults(p, 800 * S) == ["3"]


def test_a_page_without_its_request_time_cannot_replace_what_an_earlier_page_showed():
    p = Polls().quiet(50 * S)
    p.event(900 * S, **SETTING)
    del p.rows[-1]["requested_at_ns"]
    p.event(1500 * S, **SETTING)
    assert mults(p, 899 * S, 900 * S, 1500 * S) == ["1", "conflict", "2"]


@pytest.mark.parametrize("asked", [598 * S, None])
def test_a_page_without_its_request_time_is_no_more_trusted_around_a_scheduled_change(asked):
    p = Polls().quiet(50 * S)
    planned = p.event_changes(100 * S, ("c", "SYN-E", "quadratic", 3, 600 * S))
    page = p.event(602 * S, asked=asked or 0, **SETTING)
    if asked is None:
        del p.rows[-1]["requested_at_ns"]
    got = ask(p, 602 * S)
    assert (got.reason, {got.evidence_id, *got.related_evidence}) == ("conflict", {planned, page})
    p.event(900 * S, **{**SETTING, "fee_multiplier_override": 3})
    assert mults(p, 602 * S - 1, 900 * S) == ["3", "3"]


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("asked, want", [(598 * S, "3"), (600 * S, "3"), (600 * S + 1, "2"), (None, "3")])
def test_a_series_notice_gives_the_same_answer_whichever_arrived_first(asked, want, late):
    p, row = Polls().quiet(50 * S), ("c", "quadratic", 3, 600 * S)
    late or p.series_changes(599 * S, row)
    p.page(602 * S, "/series/SYN", {"series": {"ticker": "SYN", "fee_type": "quadratic", "fee_multiplier": 2}}, asked or 0)
    if asked is None:
        del p.rows[-1]["requested_at_ns"]
    late and p.series_changes(603 * S, row)
    assert mults(p, 603 * S) == [want] and mults(p, 602 * S) == ["2" if late else want]
    p.page(930 * S, "/series/SYN", {"series": {"ticker": "SYN", "fee_type": "quadratic", "fee_multiplier": 2}})
    p.series_changes(931 * S, row, ("d", "quadratic", 5, 800 * S))  # 到期 120 秒之后请求的页已见过到期后的值
    assert mults(p, 931 * S) == ["2"]


@pytest.mark.parametrize("clear", [False, True])
@pytest.mark.parametrize("when", ["before", "same_first", "same_last", "after"])
def test_a_notice_of_the_same_change_makes_a_push_a_possible_announcement_whenever_it_arrives(when, clear):
    p, kw = Polls().quiet(50 * S), CLEAR if clear else {}
    if clear:
        p.event(60 * S, **SETTING)
    row, got = ("c", "SYN-E", *((None, None) if clear else ("quadratic", 2)), 600 * S), {}
    steps = [("push", lambda: fee_frame(p, 300 * S, **kw)), ("notice", lambda: p.event_changes({"before": 299, "after": 301}.get(when, 300) * S, row, asked=298 * S))]
    for name, step in steps[::-1] if when in ("before", "same_first") else steps:
        got[name] = step()
    old, new = ("2", "1") if clear else ("1", "2")
    a = ask(p, 301 * S)
    assert a.reason == "conflict" and {a.evidence_id, *a.related_evidence} == set(got.values())
    assert mults(p, 299 * S, 300 * S, 600 * S - 1, 600 * S) == [old, new if when == "after" else "conflict", "conflict", new]  # 到期即按排期；当时的决定不变
    assert mults(p, 600 * S, decided=301 * S) == [new]


@pytest.mark.parametrize("late", [False, True])
def test_a_possible_announcement_equal_to_the_present_value_does_not_hide_an_older_change(late):
    """预告的取值与现值相同，随后较早的一份变更才到：不能当作已被取代。"""
    for page, want in ((None, "conflict"), (306 * S, "1")):
        p, row = Polls().quiet(50 * S), ("c", "SYN-E", None, None, 900 * S)
        late or p.event_changes(290 * S, row)
        fee_frame(p, 302 * S, seq=2, **CLEAR)
        if page:
            p.event(page, asked=305 * S)
        fee_frame(p, 307 * S, conn="b", sent=300 * S)
        late and p.event_changes(308 * S, row)
        assert mults(p, 302 * S, 308 * S, 900 * S) == ["1", want, "1"]


@pytest.mark.parametrize("how", ["confirmed", "confirmed_later", "other_value", "withdrawn", "moved", "moved_onto"])
def test_a_push_followed_by_its_notice_waits_for_whatever_settles_it(how):
    p, row = Polls().quiet(50 * S), ("c", "SYN-E", "quadratic", 2, 900 * S)
    fee_frame(p, 200 * S)
    if how == "confirmed":  # 事件页见过它已生效，就不是预告
        p.event(330 * S, **SETTING)
        p.event_changes(340 * S, row)
        assert mults(p, 340 * S) == ["2"]
    elif how == "other_value":
        p.event_changes(340 * S, ("c", "SYN-E", "quadratic", 3, 900 * S))
        assert mults(p, 340 * S, 900 * S) == ["2", "3"]
    elif how == "moved_onto":  # 原来内容不同，改成同值
        p.event_changes(330 * S, ("c", "SYN-E", "quadratic", 3, 900 * S))
        p.event_changes(340 * S, row)
        assert mults(p, 330 * S, 340 * S, 900 * S) == ["2", "conflict", "2"]
    else:
        p.event_changes(340 * S, row)
        if how == "confirmed_later":
            p.event(350 * S, **SETTING)
            assert mults(p, 349 * S, 350 * S) == ["conflict", "2"]
        else:
            p.event_changes(350 * S) if how == "withdrawn" else p.event_changes(350 * S, (*row[:-1], 1900 * S))
            assert mults(p, 340 * S, 900 * S, 1900 * S) == ["conflict"] * 3  # 改等事件页
            p.event(2000 * S)
            assert mults(p, 2000 * S) == ["1"]


@pytest.mark.parametrize("scope", ["event", "series"])
@pytest.mark.parametrize("asked, gone", [(100 * S, False), (102 * S - 1, False), (102 * S, True)])
def test_a_list_overlapping_the_one_that_showed_a_change_does_not_withdraw_it(asked, gone, scope):
    p = Polls().quiet(50 * S)
    def poll(t, *rows, asked):  # noqa: E306
        if scope == "event":
            return p.event_changes(t, *rows, asked=asked)
        body = [{"id": i, "series_ticker": "SYN", "fee_type": k, "fee_multiplier": m, "scheduled_ts": iso(at)} for i, _, k, m, at in rows]
        return p.page(t, SER, {"series_fee_change_arr": body}, asked, show_historical="true")
    poll(102 * S, ("c", "SYN-E", "quadratic", 2, 600 * S), asked=101 * S)
    poll(103 * S, asked=asked)
    assert mults(p, 600 * S, decided=103 * S) == ["1" if gone else "2"]
    poll(400 * S, asked=399 * S)  # 没有重叠的完整空列表确认撤回
    assert mults(p, 600 * S) == ["1"]


def test_a_list_read_page_by_page_counts_from_its_first_request():
    p = Polls().quiet(50 * S)
    p.event_changes(100 * S, cursor="n", asked=99 * S)
    q = p.event_changes(102 * S, ("c", "SYN-E", "quadratic", 2, 600 * S), asked=101 * S, filter="x")
    p.event_changes(103 * S, cursor="n", asked=99 * S)
    p.page(105 * S, EV, {"event_fee_changes": [], "cursor": ""}, 104 * S, limit=200, cursor="n")
    assert ask(p, 600 * S, decided=105 * S).evidence_id == q


def series_page(polls, t, mult, asked):
    return polls.page(t, "/series/SYN", {"series": {"ticker": "SYN", "fee_type": "quadratic", "fee_multiplier": mult}}, asked)


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("shown, asked, want", [(1, 601 * S, "3"), (1, 720 * S, "3"), (1, 720 * S + 1, "1"), (2, 600 * S, "3"), (2, 601 * S, "2"), (2, 720 * S + 1, "2")])
def test_a_late_series_notice_does_not_revive_a_page_that_had_to_wait(shown, asked, want, late):
    """到期后 120 秒内请求的系列页仍是旧值，不论排期先到后到都等下一轮；无关的远期排期不改变什么。"""
    p, row, far = Polls().quiet(50 * S), ("c", "quadratic", 3, 600 * S), ("f", "quadratic", 9, 9000 * S)
    notice = None if late else p.series_changes(599 * S, row)
    at = asked + S
    page = series_page(p, at, shown, asked)
    then = ask(p, at)
    notice = p.series_changes(at + S, row) if late else notice
    got = ask(p, at + S)
    assert got.value.multiplier == want and then.value.multiplier == (str(shown) if late else want)
    assert got.evidence_id == (notice if want == "3" else page) and got.available_at_ns - T0 == (at if want != "3" else at + S if late else 599 * S)
    p.series_changes(at + 2 * S, row, far)
    after = ask(p, at + 2 * S)
    assert (after.value.multiplier, after.evidence_id, after.value.effective_from_ns) == (want, got.evidence_id, got.value.effective_from_ns)
    assert ask(p, at) == then


@pytest.mark.parametrize("late", [False, True])
def test_overlapping_series_pages_wait_whichever_arrived_first(late):
    p, row = Polls().quiet(50 * S), ("c", "quadratic", 3, 600 * S)
    late or p.series_changes(599 * S, row)
    series_page(p, 800 * S, 3, 790 * S)
    series_page(p, 801 * S, 2, 795 * S)
    late and p.series_changes(802 * S, row)
    assert mults(p, 802 * S) == ["3"]
    series_page(p, 1000 * S, 2, 999 * S)
    assert mults(p, 1000 * S) == ["2"]


def test_series_answers_do_not_depend_on_when_the_notices_arrived():
    """同样的系列页与排期，只有排期的收到时刻不同：都收到之后，答案的费率与起点相同。"""
    for seed in range(400):
        r, plain, seen = random.Random(seed), [], set()
        rows = [(f"c{n}", "quadratic", r.choice([1, 2, 3]), t * S) for n, t in enumerate(sorted(r.sample(range(200, 700), r.randint(1, 3))))]
        for _ in range(r.randint(1, 6)):
            asked = r.choice([r.randint(100, 900), r.choice(rows)[-1] // S + r.randint(-5, 125)])
            plain.append((asked + r.randint(0, 8) + 0.5, r.choice([1, 2, 3]), asked))
        for when in range(4):
            p = Polls().quiet(50 * S)
            notices = [(51.25 + n if when == 0 else r.randint(60, 1100) + 0.25, None, rows[: n + 1]) for n in range(len(rows))]
            for at, mult, what in sorted([*plain, *notices], key=lambda a: a[0]):
                series_page(p, round(at * 4) * S // 4, mult, what * S) if mult else p.page(round(at * 4) * S // 4, SER, {"series_fee_change_arr": [{"id": i, "series_ticker": "SYN", "fee_type": k, "fee_multiplier": m, "scheduled_ts": iso(t)} for i, k, m, t in what]}, show_historical="true", limit=9)
            table = FeeTable(p.rows, SCHEDULE)
            seen.add(tuple((a.value.multiplier, a.value.effective_from_ns) for a in (table.fee_as_of("synthetic", "SYN", "SYN-E", T0 + t * S, T0 + 2000 * S) for t in range(100, 1201, 50))))
        assert len(seen) == 1, seed


def test_a_page_asked_for_after_a_scheduled_change_but_showing_the_old_value_cannot_be_ordered():
    """可能是页面滞后，也可能到期后又改了回去。"""
    for asked, want in ((599 * S, "conflict"), (720 * S, "conflict"), (720 * S + 1, "1")):
        p = Polls().quiet(50 * S)
        p.event_changes(100 * S, ("c", "SYN-E", "quadratic", 3, 600 * S))
        p.event(721 * S, asked=asked)
        assert mults(p, 721 * S) == [want]


def test_a_change_sent_before_a_page_without_a_request_time_arrived_cannot_be_ordered():
    for sent, want in ((1, "conflict"), (303 * S, "conflict"), (303 * S + MS, "2")):
        p = Polls()
        p.series(50 * S)
        p.event(303 * S, **{**SETTING, "fee_multiplier_override": 3})
        del p.rows[-1]["requested_at_ns"]
        fee_frame(p, 304 * S, sent=sent)
        assert mults(p, 304 * S) == [want]


@pytest.mark.parametrize("sent, late, want", [(480 * S - MS, 604, "3"), (480 * S, 604, "conflict"), (600 * S, 604, "conflict"), (600 * S + MS, 604, "2"), (None, 720, "conflict"), (None, 721, "2")])
def test_a_change_sent_before_a_scheduled_one_took_effect_does_not_replace_it(sent, late, want):
    p = Polls().quiet(50 * S)
    planned = p.event_changes(100 * S, ("c", "SYN-E", "quadratic", 3, 600 * S))
    push = fee_frame(p, late * S, sent=sent)
    got = ask(p, late * S)
    assert (got.reason or got.value.multiplier) == want and mults(p, 600 * S) == ["3"]
    assert want != "conflict" or {got.evidence_id, *got.related_evidence} == {planned, push}


@pytest.mark.parametrize("asked, want", [(600 * S, "conflict"), (600 * S + 1, "2")])
def test_a_page_in_flight_when_a_scheduled_change_took_effect_cannot_be_ordered(asked, want):
    p = Polls().quiet(50 * S)
    planned = p.event_changes(100 * S, ("c", "SYN-E", "quadratic", 3, 600 * S))
    page = p.event(602 * S, asked=asked, **SETTING)
    got = ask(p, 602 * S)
    assert (got.reason or got.value.multiplier) == want and (want == "2" or {got.evidence_id, *got.related_evidence} == {planned, page})


@pytest.mark.parametrize("override", [{}, {"fee_type_override": "quadratic"}])
def test_a_later_series_change_keeps_the_page_that_ended_a_stop_as_evidence(override):
    """单看系列证明不了停用已经解除。"""
    p = Polls().quiet(40 * S)
    source = [p.event(50 * S, **override)] if override else []
    fee_frame(p, 100 * S, seq=-1)
    page = p.event(110 * S, asked=109 * S, **override)
    before = ask(p, 99 * S, decided=110 * S)
    newer = p.series(200 * S, mult=4)
    a = ask(p, 200 * S)
    assert (a.value.multiplier, a.evidence_id, a.available_at_ns - T0, a.related_evidence) == ("4", newer, 200 * S, tuple(sorted([*source, page])))
    assert ask(p, 99 * S, decided=200 * S) == before and page not in (before.evidence_id, *before.related_evidence)
    again = fee_frame(p, 300 * S, seq=-1)
    b = ask(p, 300 * S)
    assert (b.reason, b.evidence_id, b.related_evidence) == ("conflict", again, ())
    last = p.event(310 * S, asked=309 * S, **override)
    c = ask(p, 310 * S)
    assert (c.evidence_id, c.related_evidence) == (last, tuple(sorted([*source, newer])))
    assert ask(p, 250 * S, decided=400 * S).related_evidence == a.related_evidence


@pytest.mark.parametrize("how", ["other_id", "moved_and_back", "incomplete", "swapped_in_one_page"])
def test_a_withdrawn_announcement_announced_again_does_not_end_the_stop(how):
    p, due = Polls().quiet(H), 5 * H
    change = ("SYN-E", "quadratic", 2, due)
    p.event_changes(2 * H, ("c1", *change))
    fee_frame(p, 3 * H)
    known = [ask(p, t, decided=3 * H) for t in (4 * H, due)]
    if how == "other_id":
        p.event_changes(3 * H + S)
        p.event_changes(3 * H + 2 * S, ("c2", *change))
    elif how == "moved_and_back":
        p.event_changes(3 * H + S, ("c1", "SYN-E", "quadratic", 2, due + H))
        p.event_changes(3 * H + 2 * S, ("c1", *change))
    elif how == "incomplete":  # 没有走完的一轮不证明撤回
        p.event_changes(3 * H + S, cursor="more")
    else:  # 同一页里换了编号，始终在排期中
        p.event_changes(3 * H + S, ("c2", *change))
    gone = how in ("other_id", "moved_and_back")
    assert mults(p, due - 1, due) == ["conflict", "conflict" if gone else "2"]
    assert [ask(p, t, decided=3 * H) for t in (4 * H, due)] == known
    p.event(due + S, **SETTING)
    assert mults(p, due + S) == ["2"]


def test_the_time_a_page_was_asked_for_is_part_of_the_input_digest():
    """只差事件页的请求时刻，答案便不同，摘要也须不同。"""
    got = {}
    for asked in (298 * S, 200 * S, None):
        p = Polls().quiet(50 * S)
        p.event(300 * S, asked=asked or 0)
        if asked is None:
            del p.rows[-1]["requested_at_ns"]
        fee_frame(p, 301 * S, sent=99 * S)
        got[asked] = FeeTable(p.rows, SCHEDULE).sha256, mults(p, 301 * S)
        for seed in range(3):
            random.Random(seed).shuffle(p.rows)
            assert (FeeTable(p.rows, SCHEDULE).sha256, mults(p, 301 * S)) == got[asked]
    assert [v[1] for v in got.values()] == [["1"], ["conflict"], ["conflict"]] and len({v[0] for v in got.values()}) == 3


def test_a_page_asked_for_after_it_arrived_is_set_aside_and_a_malformed_time_is_an_error():
    p = Polls().quiet(H)
    ref = p.event(2 * H, asked=2 * H + 1, **SETTING)
    table = FeeTable(p.rows, SCHEDULE)
    assert [r["raw_ref"] for r in table.rejected] == [ref] and mults(p, 2 * H) == ["1"]
    for bad in ("1", 1.5, True):
        p.rows[-1]["requested_at_ns"] = bad
        with pytest.raises((TypeError, ValueError)):
            FeeTable(p.rows, SCHEDULE)


def test_records_may_come_as_a_stream():
    p = Polls().quiet(H)
    fee_frame(p, 2 * H)
    assert FeeTable(iter(p.rows), SCHEDULE).sha256 == FeeTable(p.rows, SCHEDULE).sha256


def test_no_answer_goes_back_behind_evidence_already_received():
    """随机的设置与清除，经两条连接与事件页送达，各有延迟、缺发出时刻、坏帧。给得出费率时，它须是已收到的最新证据当时或其后的真值。

    假设同一连接内不乱序，发出时刻属实。部分变更事先排期，由变更列表公布。
    """
    values, answered = {None: (None, None), 2: ("quadratic", 2), 3: ("quadratic", 3)}, 0
    for seed in range(600):
        r, p, t, last = random.Random(seed), Polls().quiet(H), 7200, {"a": 0, "b": 0}
        gap, truth, arrivals = r.choice([5, 300]), [(0, None)], []
        for n in range(r.randint(1, 4)):
            t += r.randint(1, gap)
            truth.append((t, r.choice([v for v in values if v != truth[-1][1]])))
            for conn in "ab":
                last[conn] = max(last[conn] + 0.1, t + r.randint(0, 4) + 0.1)
                arrivals.append((last[conn], t, truth[-1][1], {"conn": conn, "seq": -1 if r.random() < 0.15 else n + 1, "sent": None if r.random() < 0.3 else t * S}))
        dense = seed % 2  # 页面请求挤在一起，互相重叠
        for _ in range(r.randint(1, 5 + 2 * dense)):
            asked = 7200 + r.randint(0, 15 if dense else t - 7000)
            seen = asked + r.randint(0, 4) + 0.3
            arrivals.append((seen + r.randint(0, 6 if dense else 3) + 0.2, seen, [v for s, v in truth if s <= seen][-1], {"asked": round(asked * S + S // 20)}))
        planned = [(f"c{n}", "SYN-E", *values[v], at * S) for n, (at, v) in enumerate(truth) if at and r.random() < 0.3]
        for at in {t - r.randint(1, 15 if dense else 400) for _ in range(3)} if planned else ():
            if at > 7200:  # 列表只含取样时尚未生效的，可以晚到
                arrivals.append((at + 0.5 + r.randint(0, 6), 0, None, [c for c in planned if c[-1] > at * S]))
        newest, known = 0, {}
        for at, seen, value, kw in sorted(arrivals, key=lambda a: a[0]):
            at, (kind, mult) = round(at * 10) * (S // 10), values[value]
            if isinstance(kw, list):
                p.event_changes(at, *kw)
                known |= {c[-1] // S: c for c in kw}
            elif "asked" in kw:
                p.event(at, fee_type_override=kind, fee_multiplier_override=mult, **kw)
                if r.random() < 0.1:
                    del p.rows[-1]["requested_at_ns"]
            else:
                fee_frame(p, at, kind, mult, **kw)
            newest, a, just = max(newest, seen, *(d for d in known if d <= at / S)), ask(p, at), ask(p, at, decided=at - 1)
            if (a.reason, a.value and a.value.multiplier) != (just.reason, just.value and just.value.multiplier):
                assert a.available_at_ns == T0 + at, seed  # 因刚收到的证据而变的答案，可用时刻就是此刻
            if a.reason is None:
                answered += 1
                allowed = {[v for s, v in truth if s <= newest][-1], *(v for s, v in truth if newest < s <= at / S)}
                assert (None if a.value.scope == "series" else int(a.value.multiplier)) in allowed, seed
    assert answered > 1000
