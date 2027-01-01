"""例行维护时段没有挂牌的取证与判定。交易所全部合成。"""

import json
from datetime import UTC, datetime

import pytest
from helpers import http_server

from kqr.core.canonical import utc_ns
from kqr.ingest import absence
from kqr.ingest.absence import MARGIN, QUARTER, event_name, paused, prove
from kqr.ingest.rest import Endpoint, ReadClient, RequestFailed
from kqr.ingest.segments import SegmentReader, SegmentStore

SERIES, NS = "SYN15M", 10**9


def sec(text):
    return utc_ns(text) // NS


FIRST, LAST = sec("2026-12-10T07:30:00Z"), sec("2026-12-10T10:30:00Z")  # 周四，维护为 08:00 至 10:00
QUIET = paused(FIRST, LAST)
GRID = set(range(FIRST + QUARTER, LAST + 1, QUARTER))
LISTED = {event_name(SERIES, c): c for c in GRID - QUIET}
LATE = max(QUIET) + MARGIN


def iso(s):
    return f"{datetime.fromtimestamp(s, UTC):%Y-%m-%dT%H:%M:%S}Z"


def event(name, close, **kw):
    return {"event_ticker": name, "series_ticker": SERIES, "strike_date": iso(close), **kw}


class Exchange:
    def __init__(self, events=LISTED, size=1):
        self.events, self.size, self.hidden, self.fail = dict(events), size, set(), None

    def __call__(self, path, params, n):
        if self.fail == n:
            return 400, {}, {}
        if path == "/events":
            names = sorted(e for e in self.events if e not in self.hidden)
            at = int(params.get("cursor") or 0)
            after = at + self.size
            return 200, {}, {"events": [event(e, self.events[e]) for e in names[at:after]], "cursor": str(after) if after < len(names) else ""}
        name = path.removeprefix("/events/")
        return (200, {}, {"event": event(name, self.events[name]), "markets": []}) if name in self.events else (404, {}, {"error": {"code": "not_found"}})


def collect(tmp_path, exchange, at=LATE + 60):
    with http_server(exchange) as (port, seen), SegmentStore(tmp_path, environment="synthetic") as s:
        absence.capture(s, ReadClient(Endpoint("synthetic", port), sleep=lambda _: None, clock=lambda: at * NS), SERIES, QUIET)
    return list(SegmentReader(tmp_path).records()), seen


def judge(recs, closes=LISTED, quiet=QUIET):
    return prove(recs, SERIES, quiet, closes, FIRST, LAST)


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    return collect(tmp_path_factory.mktemp("good"), Exchange())[0]


@pytest.mark.parametrize(("close", "name"), [
    ("2026-12-10T08:00:00Z", "SYN15M-26DEC100300"), ("2027-01-02T05:00:00Z", "SYN15M-27JAN020000"), ("2026-07-09T07:15:00Z", "SYN15M-26JUL090315"), ("2026-07-10T03:45:00Z", "SYN15M-26JUL092345"),
])  # fmt: skip
def test_the_event_code_is_the_eastern_close(close, name):
    assert event_name("SYN15M", sec(close)) == name


@pytest.mark.parametrize(("day", "opens", "closes"), [("2026-07-09", "07:00:00", "09:00:00"), ("2026-12-10", "08:00:00", "10:00:00")])
def test_quarters_wholly_inside_the_weekly_maintenance_follow_eastern_time(day, opens, closes):
    """夏令时与冬令时各一个周四，共八个刻钟：首个在维护开始后一刻收盘，末个恰在维护结束时收盘。两侧紧邻的照常应有，别的日子没有。"""
    a, b, midnight = (sec(f"{day}T{x}Z") for x in (opens, closes, "00:00:00"))
    want = set(range(a + QUARTER, b + 1, QUARTER))
    assert len(want) == 8 and paused(midnight, midnight + 86400) == want and absence.controls(want) == {a, b + QUARTER}
    assert paused(a + QUARTER, b - QUARTER) == want - {a + QUARTER, b} and paused(a - QUARTER, a) == paused(b, b + QUARTER) == set()
    assert paused(midnight - 6 * 86400, midnight) == set()


def test_both_kinds_of_evidence_prove_that_nothing_was_listed(tmp_path):
    recs, seen = collect(tmp_path, Exchange())
    assert judge(recs) == (QUIET, [])
    assert len([1 for _, path, *_ in seen if path.count("/") == 4]) == len(QUIET) + 2 and sum(r.get("event") == "not_found" for r in recs) == len(QUIET)


@pytest.mark.parametrize("hidden", [False, True])
def test_an_event_inside_maintenance_is_found_even_if_the_enumeration_misses_it(tmp_path, hidden):
    """市场目录没有见到它。枚举漏读时，点查仍能发现。"""
    q = min(QUIET)
    ex = Exchange(LISTED | {event_name(SERIES, q): q})
    ex.hidden = {event_name(SERIES, q)} if hidden else set()
    proven, problems = judge(collect(tmp_path, ex)[0])
    assert q not in proven and "event_exists" in problems and proven == (QUIET - {q} if hidden else set())


def test_an_event_seen_by_any_capture_outweighs_a_later_denial(tmp_path, good):
    q = min(QUIET)
    with_it = collect(tmp_path, Exchange(LISTED | {event_name(SERIES, q): q}))[0]
    assert q not in judge([*with_it, *good])[0] and judge([*with_it, *good])[0] == QUIET - {q}


ODD = [None, "x", "2026-12-10T07:40:00.5Z", 7, iso(FIRST - 86400), iso(FIRST + QUARTER)]


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("where", ["lookup", "enumeration"])
@pytest.mark.parametrize("strike", ODD)
def test_an_event_named_for_the_quarter_blocks_it_whatever_its_time_says(good, swap, where, strike):
    """A 批见到了候选的代码，时间缺失、读不出或对不上，所以 A 不成立。B 批一切正常而答 404。见到过的优先，只影响这一个。"""
    q = sorted(QUIET)[2]
    name = event_name(SERIES, q)
    odd = {**event(name, q), "strike_date": strike}
    page = {**good[0], "run_id": "a", "path": "/events" if where == "enumeration" else f"/events/{name}", "raw": json.dumps({"events": [odd], "cursor": ""} if where == "enumeration" else {"event": odd})}
    page["ingest_seq"] = 10**6 if swap else -1
    page["params"] = page["params"] if where == "enumeration" else {}
    proven, problems = judge([*good, page] if swap else [page, *good])
    assert proven == QUIET - {q} and "event_exists" in problems


@pytest.mark.parametrize("change", [{"raw": "{"}, {"raw": "[]"}, {"raw": "{}"}, {"run_id": None}, {"series": "OTHER"}])
def test_an_answered_lookup_blocks_its_quarter_even_if_unreadable_or_unlabelled(good, change):
    q = min(QUIET)
    page = {**good[0], "run_id": "a", "path": f"/events/{event_name(SERIES, q)}", "params": {}, "raw": "{}", **change}
    assert judge([page, *good])[0] == QUIET - {q}


@pytest.mark.parametrize(("seen", "blocked"), [
    ({"event_ticker": "SYN15M-ODD", "strike_date": iso(min(QUIET) - 60)}, {min(QUIET)}),
    ({"event_ticker": None, "strike_date": iso(min(QUIET))}, {min(QUIET)}),
    ({"event_ticker": "SYN15M-ODD", "strike_date": None}, QUIET),  # 说不清是哪一个
    ({"event_ticker": "SYN15M-ODD", "strike_date": iso(FIRST)}, set()),
    ({"event_ticker": "SYN15M-26DEC010000", "strike_date": None}, set()),
    ({"event_ticker": "OTHER-1", "series_ticker": "OTHER", "strike_date": iso(min(QUIET))}, set()),
])  # fmt: skip
def test_a_doubtful_event_blocks_only_what_it_may_be(good, seen, blocked):
    page = {**good[0], "run_id": "a", "raw": json.dumps({"events": [event("x", 0) | seen], "cursor": ""})}
    assert judge([page, *good])[0] == QUIET - blocked


def last_of(good, path):
    return max(i for i, r in enumerate(good) if r["path"].startswith(path))


@pytest.mark.parametrize("change", [{"status": None}, {"status": 500}, {"status": "404"}, {"status": 404.0}, {"status": True}, {"kind": "ws_frame"}, {"event": "gone"}, {"path": "/events/"}, {"path": "/markets/X"}, {"path": None}, {"requested_at_ns": 2**70}, {"received_at_ns": None}])
def test_a_denial_must_be_a_recorded_404_of_that_very_lookup(good, change):
    n = next(i for i, r in enumerate(good) if r.get("event") == "not_found")
    bad = [{**r, "run_id": "a"} for r in spoil(good, n, **change)]
    assert judge(bad)[0] == set() and judge([*bad, *good])[0] == QUIET and judge([*good, *bad])[0] == QUIET


@pytest.mark.parametrize("which", ["first page", "middle page", "control before", "control after", "lookup"])
def test_every_request_the_proof_rests_on_is_late_enough(good, which):
    q = max(QUIET)
    lookups = [i for i, r in enumerate(good) if r["path"] != "/events"]
    n = {"first page": 0, "middle page": 1, "control before": lookups[0], "control after": lookups[-1], "lookup": lookups[-2]}[which]
    early = [{**r, "run_id": "a"} for r in spoil(good, n, requested_at_ns=(q + MARGIN) * NS - 1)]
    assert judge(early) == (QUIET - {q}, ["asked_too_early"]) and judge([*early, *good])[0] == QUIET


def test_the_enumeration_must_agree_with_the_market_list_event_by_event(good):
    some = dict(list(LISTED.items())[1:])
    for closes in (some, LISTED | {"SYN15M-X": LAST}, {k: v + (k in some) for k, v in LISTED.items()}):
        assert judge(good, closes) == (set(), ["events_disagree_with_markets"])


def test_a_series_whose_codes_do_not_follow_the_rule_proves_nothing(tmp_path):
    """代码规则不成立时，查不到只说明代码猜错了。"""
    odd = {f"{k}X" if n == 0 else k: v for n, (k, v) in enumerate(sorted(LISTED.items()))}
    proven, problems = judge(collect(tmp_path, Exchange(odd))[0], odd)
    assert proven == set() and "event_name_unproven" in problems


def test_a_control_that_cannot_be_found_voids_its_block(tmp_path):
    ex = Exchange()
    real = ex.__call__
    missing = event_name(SERIES, min(QUIET) - QUARTER)
    recs, _ = collect(tmp_path, lambda p, q, n: (404, {}, {}) if p.endswith(missing) else real(p, q, n))
    assert judge(recs) == (set(), ["control_not_found"])


@pytest.mark.parametrize(("late", "ok"), [(MARGIN - 1, False), (MARGIN, True)])
def test_evidence_is_taken_well_after_the_close(tmp_path, good, late, ok):
    shift = (max(QUIET) + late) * NS
    recs = [{**r, "requested_at_ns": shift} for r in good]
    assert judge(recs) == ((QUIET, []) if ok else (QUIET - {max(QUIET)}, ["asked_too_early"]))
    if not ok:
        with pytest.raises(ValueError):
            collect(tmp_path, Exchange(), at=max(QUIET) + late)


def spoil(recs, n, **kw):
    return [{**r, **kw} if i == n else r for i, r in enumerate(recs)]


def raw(r, **kw):
    return json.dumps({**json.loads(r["raw"]), **kw})


@pytest.mark.parametrize(("change", "why"), [
    (lambda g: g[1:], "enumeration_broken"),
    (lambda g: [g[0], *g[2:]], "enumeration_broken"),
    (lambda g: [r for r in g if r["path"] != "/events"], "enumeration_incomplete"),
    (lambda g: [r for i, r in enumerate(g) if i != sum(x["path"] == "/events" for x in g) - 1], "enumeration_incomplete"),
    (lambda g: [g[0], {**g[0], "ingest_seq": g[0]["ingest_seq"] + 0.5}, *g[1:]], "enumeration_broken"),
    (lambda g: spoil(g, 1, raw=raw(g[1], events=json.loads(g[0]["raw"])["events"])), "enumeration_broken"),
    (lambda g: spoil(g, 0, params={**g[0]["params"], "status": "settled"}), "filtered"),
    (lambda g: spoil(g, 0, params={**g[0]["params"], "limit": 0}), "filtered"),
    (lambda g: spoil(g, 0, params={**g[0]["params"], "series_ticker": "OTHER"}), "filtered"),
    (lambda g: spoil(g, 0, raw="{"), "unreadable_evidence"),
    (lambda g: spoil(g, 0, raw=json.dumps({"events": [{**event("SYN15M-1", 0), "series_ticker": "OTHER"}], "cursor": ""})), "unreadable_evidence"),
    (lambda g: spoil(g, len(g) - 1, raw=json.dumps({"event": event("SYN15M-1", 0)})), "unreadable_evidence"),
    (lambda g: spoil(g, 0, requested_at_ns=None), "request_time_unusable"),
    (lambda g: [{k: v for k, v in r.items() if k != "run_id"} for r in g], "no_evidence"),
    (lambda g: [{**r, "series": "OTHER"} for r in g], "no_evidence"),
    (lambda g: [], "no_evidence"),
])  # fmt: skip
def test_evidence_with_any_flaw_proves_nothing(good, change, why):
    proven, problems = judge(change(good))
    assert proven == set() and why in problems


def test_a_quarter_that_was_not_looked_up_stays_unproven(good):
    q = sorted(QUIET)[3]
    recs = [r for r in good if r["path"] != f"/events/{event_name(SERIES, q)}"]
    assert judge(recs) == (QUIET - {q}, ["not_looked_up"])


@pytest.mark.parametrize("fail", [1, 3, 6])
def test_an_interrupted_capture_proves_nothing_and_is_started_afresh(tmp_path, fail):
    ex = Exchange()
    ex.fail = fail
    with pytest.raises(RequestFailed):
        collect(tmp_path, ex)
    proven, problems = judge(SegmentReader(tmp_path).records())
    assert proven < QUIET and problems
    assert judge(collect(tmp_path, Exchange())[0])[0] == QUIET


def test_the_command_reports_counts_only(tmp_path, capsys):
    window = ["--environment", "synthetic", "--series", SERIES, "--data-dir", str(tmp_path), "--from", iso(FIRST), "--to", iso(LAST), "--pause-s", "0"]
    with http_server(Exchange()) as (port, _):
        assert absence.main([*window, "--loopback-port", str(port)]) == 0
    assert capsys.readouterr().out == "已取证：候选刻钟 8 个，对照 2 个\n"
    assert judge(SegmentReader(tmp_path).records())[0] == QUIET
    with http_server(lambda *a: (400, {}, {})) as (port, _):
        assert absence.main([*window, "--loopback-port", str(port)]) == 1
    assert absence.main([*window[:-5], iso(FIRST), "--to", iso(FIRST + QUARTER), "--loopback-port", "1"]) == 1  # 没有候选


def command(tmp_path, exchange, *args):
    with http_server(exchange) as (port, seen):
        code = absence.main(["--environment", "synthetic", "--series", SERIES, "--data-dir", str(tmp_path), "--from", iso(FIRST), "--to", iso(LAST), "--loopback-port", str(port), *args])
    return code, len(seen)


def test_every_request_waits_two_seconds_by_default(tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr(absence, "time", type("T", (), {"sleep": staticmethod(waits.append)}))
    code, asked = command(tmp_path, Exchange())
    assert code == 0 and asked > 10 and waits == [2] * asked


@pytest.mark.parametrize("pause", ["-1", "-0.001", "nan", "inf", "-inf", "x"])
def test_an_invalid_pause_is_refused_before_any_request(tmp_path, pause):
    with pytest.raises(SystemExit) as e:
        command(tmp_path / "d", Exchange(), f"--pause-s={pause}")
    assert e.value.code == 2 and not (tmp_path / "d").exists()


@pytest.mark.parametrize("after", ["3600", "0"])
def test_a_throttled_capture_stops_and_proves_nothing(tmp_path, after, monkeypatch):
    """要求等待超过上限时不提前重试；等待后仍被限流则次数有限。两者都中止，限流不当作没有挂牌。"""
    monkeypatch.setattr(ReadClient, "_delay", (lambda real: lambda self, *a: real(self, *a) * 0)(ReadClient._delay))
    ex, hits = Exchange(), []

    def throttled(path, params, n):
        if path.startswith("/events/"):
            hits.append(path)
            return 429, {"Retry-After": after}, {}
        return ex(path, params, n)

    code, _ = command(tmp_path, throttled, "--pause-s", "0")
    assert code == 1 and len(hits) == (1 if after == "3600" else 5)
    proven, problems = judge(SegmentReader(tmp_path).records())
    assert not proven and problems


@pytest.mark.parametrize("headers", [{}, {"Retry-After": "0"}])
def test_a_retry_waits_by_backoff_not_by_the_pause(tmp_path, headers, monkeypatch):
    """两秒的间隔只加在每次查询之前；限流而没有给出等待时间时，首次重试另等 0.25 至 0.5 秒。"""
    waits, pauses, ex = [], [], Exchange()
    monkeypatch.setattr(absence, "time", type("T", (), {"sleep": staticmethod(pauses.append)}))
    real = ReadClient._delay
    monkeypatch.setattr(ReadClient, "_delay", lambda self, *a: waits.append(real(self, *a)) or 0)
    code, asked = command(tmp_path, lambda path, params, n: (429, headers, {}) if n == 1 else ex(path, params, n))
    assert code == 0 and len(waits) == 1 and 0.25 <= waits[0] <= 0.5 and pauses == [2] * (asked - 1)
