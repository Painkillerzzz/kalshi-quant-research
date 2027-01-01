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

    def page(self, t, path, body, **params):
        raw = body if isinstance(body, str) else json.dumps(body)
        n = len(self.rows)
        self.rows.append({"kind": "rest_page", "source": "kalshi_rest", "environment": "synthetic", "path": path, "params": params, "received_at_ns": T0 + t,
                          "ingest_seq": n, "raw_ref": f"r{n}", "raw": raw, "raw_sha256": sha256(raw)})  # fmt: skip
        return f"r{n}"

    def series(self, t, kind="quadratic", mult=1, name="SYN"):
        return self.page(t, f"/series/{name}", {"series": {"ticker": name, "fee_type": kind, "fee_multiplier": mult}})

    def series_changes(self, t, *rows):
        body = [{"id": i, "series_ticker": "SYN", "fee_type": k, "fee_multiplier": m, "scheduled_ts": iso(at)} for i, k, m, at in rows]
        return self.page(t, SER, {"series_fee_change_arr": body}, show_historical="true")

    def event(self, t, name="SYN-E", **override):
        return self.page(t, "/events", {"events": [{"event_ticker": name, "series_ticker": "SYN", **override}], "cursor": ""}, series_ticker="SYN")

    def event_changes(self, t, *rows, cursor="", **params):
        body = [{"id": i, "event_ticker": e, "series_ticker": "SYN", "fee_type_override": k, "fee_multiplier_override": m, "scheduled_ts": iso(at)} for i, e, k, m, at in rows]
        return self.page(t, EV, {"event_fee_changes": body, "cursor": cursor}, limit=200, **params)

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
