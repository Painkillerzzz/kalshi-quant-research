"""结算指数历史回补。数值、密钥与服务器全部是合成的。"""

import json
import time

import pytest
from helpers import http_server
from test_cfbench import CHANNEL, CLOSE, KEY_ID, keys, store_of, tick  # noqa: F401  keys 是夹具

from kqr.core.canonical import sha256
from kqr.external.cfbench_history import main, points, read, report
from kqr.ingest.segments import SegmentReader

HOUR = 3600
START = 1_893_456_000  # 2030-01-01T00:00:00Z
NOW = START + 30 * HOUR


def body(start_s, step_ms=200, value="100.25", skip=()):
    rows = [{"value": value, "time": start_s * 1000 + t} for t in range(0, HOUR * 1000, step_ms) if t // 1000 not in skip]
    return {"data": {"serverTime": "x", "payload": rows}}


class Source:
    """按请求的小时回答；answers 可以逐小时改写。"""

    def __init__(self):
        self.answers, self.asked = {}, []

    def __call__(self, path, params, n):
        if path == "/api_keys":
            return 200, {}, {"api_keys": [{"api_key_id": KEY_ID, "scopes": ["read"]}]}
        assert path == "/cfbenchmarks/history/values" and params["id"] == "BRTI" and params["timespan"] == "HOUR"
        start = int(time.mktime(time.strptime(params["timestamp"], "%Y-%m-%dT%H:%M:%S.000Z")) - time.timezone)
        self.asked.append(start)
        answer = self.answers.get(start, body(start, 60_000))
        return answer if isinstance(answer, tuple) else (200, {}, answer)


@pytest.fixture
def run(keys, monkeypatch):  # noqa: F811
    monkeypatch.setattr("kqr.external.cfbench_history.now_s", lambda: NOW)

    def go(source, *args):
        with http_server(source) as (port, _):
            return main(["--environment", "synthetic", "--loopback-port", str(port), "--key-dir", str(keys), "--pause-s", "0", *map(str, args)])

    return go


def iso(s):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(s))


def span(first, last):
    return ["--from", iso(START + first * HOUR), "--to", iso(START + last * HOUR)]


def test_backfill_keeps_the_original_and_marks_it_as_not_visible_at_the_time(tmp_path, run):
    d = tmp_path / "h"
    assert run(Source(), *span(0, 2), "--data-dir", d) == 0
    rows = [r for r in SegmentReader(d).records() if r["kind"] == "rest_page"]
    assert [r["params"]["timestamp"] for r in rows] == ["2030-01-01T00:00:00.000Z", "2030-01-01T01:00:00.000Z"]
    assert all(r["visibility_tier"] == "V3" and r["backfilled_at_ns"] == r["received_at_ns"] > 0 for r in rows)
    assert json.loads(rows[0]["raw"]) == body(START, 60_000)
    pages = list(read(d))
    assert [p.start_s for p in pages] == [START, START + HOUR] and pages[0].raw_sha256 == sha256(rows[0]["raw"])
    assert pages[0].points[:2] == [(START * 1000, "100.25"), (START * 1000 + 60_000, "100.25")]


def test_rerun_only_fetches_what_is_missing_and_reads_in_time_order(tmp_path, run):
    d, source = tmp_path / "h", Source()
    assert run(source, *span(3, 4), "--data-dir", d) == 0
    assert run(source, *span(1, 5), "--data-dir", d) == 0
    assert source.asked == [START + h * HOUR for h in (3, 1, 2, 4)]
    assert [p.start_s for p in read(d)] == [START + h * HOUR for h in (1, 2, 3, 4)]


def test_hours_that_may_still_be_incomplete_are_not_fetched(tmp_path, run, capsys):
    """官方说明数据至多在该时段结束一小时后齐全。"""
    source = Source()
    assert run(source, *span(27, 31), "--data-dir", tmp_path / "h") == 0
    assert source.asked == [START + h * HOUR for h in (27, 28)]
    assert "尚未齐全" in capsys.readouterr().err


@pytest.mark.parametrize("bad", [{"data": {"payload": None, "error": "x"}}, {"data": {}}, "not json", body(START + HOUR, 60_000), {"data": {"payload": []}}])
def test_an_unusable_hour_is_kept_reported_and_retried(tmp_path, run, capsys, bad):
    """最后两例：返回了别的时段，或空列表。都不能当成已取得。"""
    d, source = tmp_path / "h", Source()
    source.answers[START] = bad
    assert run(source, *span(0, 2), "--data-dir", d) == 1
    assert "2030-01-01T00:00" in capsys.readouterr().err
    assert [p.points is None for p in read(d)] == [True, False]
    source.answers.clear()
    assert run(source, *span(0, 2), "--data-dir", d) == 0
    assert source.asked == [START, START + HOUR, START]
    assert [p.points is None for p in read(d)] == [False, False]


def test_denied_access_stops_at_once(tmp_path, run):
    source = Source()
    source.answers = {START + h * HOUR: (403, {}, {}) for h in range(5)}
    assert run(source, *span(0, 5), "--data-dir", tmp_path / "h") == 1
    assert len(source.asked) == 1


def test_failed_hour_is_skipped_but_reported(tmp_path, run):
    source = Source()
    source.answers[START] = (404, {}, {})
    assert run(source, *span(0, 2), "--data-dir", tmp_path / "h") == 1
    assert [p.start_s for p in read(tmp_path / "h")] == [START + HOUR]


OK_FROM, OK_TO = "2030-01-01T00:00:00Z", "2030-01-01T01:00:00Z"


@pytest.mark.parametrize("args", [
    [], ["--from", OK_FROM], ["--from", OK_TO, "--to", OK_TO], ["--from", OK_TO, "--to", OK_FROM], ["--from", OK_FROM, "--to", "2130-01-01T00:00:00Z"],
    *(["--from", bad, "--to", OK_TO] for bad in ("2030-01-01T00:30:00Z", "2030-01-01T00:00:00.000000001Z", "2030-01-01T00:00:00.5Z", "2029-12-31T23:59:59.999999999Z", "2030-01-01T00:00:00+05:30", "2030-01-01T00:00:00")),
    *(["--from", OK_FROM, "--to", bad] for bad in ("2030-01-01T01:00:00.000000001Z", "2030-01-01T01:00:00.5Z", "2030-01-01T01:59:59.999999999Z")),
    *(["--from", OK_FROM, "--to", OK_TO, "--pause-s", bad] for bad in ("-1", "nan", "inf")),
])  # fmt: skip
def test_bad_ranges_are_refused_before_any_request(tmp_path, keys, capsys, args):  # noqa: F811
    source = Source()
    with http_server(source) as (port, seen):
        assert main(["--environment", "synthetic", "--loopback-port", str(port), "--key-dir", str(keys), "--data-dir", str(tmp_path / "h"), *args]) == 1
    assert seen == [] and not (tmp_path / "h").exists() and "回补中止" in capsys.readouterr().err


def test_the_largest_range_is_accepted_and_one_more_hour_is_refused_without_any_request(tmp_path, run):
    """范围全在未来，恰好上限时也无须请求，只看是否接受。"""
    d, source, most = tmp_path / "h", Source(), 4096 * 24
    assert run(source, *span(30, 30 + most + 1), "--data-dir", d) == 1
    assert source.asked == [] and not d.exists()
    assert run(source, *span(30, 30 + most), "--data-dir", d) == 0
    assert source.asked == [] and states(d)[0] == {"not_mature": most}


@pytest.mark.parametrize(("first", "last"), [("2030-01-01T05:30:00+05:30", "2030-01-01T07:30:00+05:30"), ("2029-12-31T19:00:00-05:00", "2030-01-01T02:00:00.000Z")])
def test_equivalent_whole_hours_in_other_zones_are_half_open(tmp_path, run, first, last):
    source = Source()
    assert run(source, "--from", first, "--to", last, "--data-dir", tmp_path / "h") == 0
    assert source.asked == [START, START + HOUR]
    assert report(tmp_path / "h")["planned_ranges"] == [[iso(START), iso(START + 2 * HOUR)]]


def test_foreign_directory_is_refused(tmp_path, run):
    d = store_of(tmp_path / "live", [(CLOSE, tick(CLOSE))])
    source = Source()
    assert run(source, *span(0, 1), "--data-dir", d) == 1 and source.asked == []


def test_points_keep_text_order_and_conflicts():
    rows = [{"time": START * 1000 + 200, "value": "2.50"}, {"time": START * 1000, "value": "1.0"}, {"time": START * 1000, "value": "1.1"}, {"time": START * 1000 + 400, "value": True}]
    got, unreadable, extra = points(json.dumps({"data": {"payload": [*rows, {**rows[0], "amendTime": 1}]}}), START)
    assert got == [(START * 1000, "1.0"), (START * 1000, "1.1"), (START * 1000 + 200, "2.50"), (START * 1000 + 200, "2.50")]
    assert unreadable == 1 and extra == {"amendTime": 1}


DAY = 24 * HOUR
TODAY = NOW // DAY


class Coverage(Source):
    """最近 days 天有数据，更早为空；个别日期可以改写。按请求生成，不预建。"""

    def __init__(self, days, special=None):
        super().__init__()
        self.first, self.special = TODAY - days, special or {}

    def __call__(self, path, params, n):
        status, headers, answer = super().__call__(path, params, n)
        if path == "/api_keys":
            return status, headers, answer
        at = self.asked[-1]
        if at // DAY in self.special:
            answer = self.special[at // DAY]
            return answer if isinstance(answer, tuple) else (200, {}, answer)
        if at // DAY < self.first:
            return 200, {}, {"data": {"payload": []}}
        return 200, {}, body(at, 200 if len(self.asked) == 1 else 600_000, value="777.77")


def test_probe_explains_coverage_without_values_or_writing(tmp_path, run, capsys):
    source, before = Coverage(100), sorted(tmp_path.rglob("*"))
    assert run(source, "--probe") == 0
    got = json.loads(capsys.readouterr().out)
    assert got["sample"]["points"] == 18_000 and got["sample"]["spacing_ms"] == {"200": 17_999} and got["sample"]["first_offset_ms"] == 0 and got["sample"]["last_offset_ms"] == 3_599_800
    assert got["earliest_day"] == iso((TODAY - 100) * DAY)[:10] and got["unresolved"] is None and "连续" in got["assumption"]
    assert "777" not in json.dumps(got) and sorted(tmp_path.rglob("*")) == before and len(source.asked) < 25


@pytest.mark.parametrize("answer", [(400, {}, {}), (404, {}, {}), "not json", {"data": {"payload": None}}, body(START, 600_000)])
@pytest.mark.parametrize("back", [128, 96])
def test_probe_never_takes_an_unclear_answer_for_no_data(run, capsys, answer, back):
    """倍增途中（128）与二分中点（96）各一次：说不清的回答不得当作没有数据，也就不给出最早日期。"""
    assert run(Coverage(100, {TODAY - back: answer}), "--probe") == 1
    got = json.loads(capsys.readouterr().out)
    assert got["earliest_day"] is None and got["unresolved"]["day"] == iso((TODAY - back) * DAY)[:10] and got["unresolved"]["reason"]
    assert got["earliest_day_with_data"] == iso((TODAY - 64) * DAY)[:10]


def states(d):
    r = report(d)
    assert sum(r["states"].values()) == r["planned_hours"]
    return {k: v for k, v in r["states"].items() if v}, r["hours_by_state"]


def test_report_accounts_for_every_planned_hour(tmp_path, run):
    d, source = tmp_path / "h", Source()
    source.answers = {START + 24 * HOUR: (404, {}, {}), START + 26 * HOUR: {"data": {"payload": []}}, START + 27 * HOUR: "not json", START + 28 * HOUR: (404, {}, {})}
    assert run(source, *span(24, 32), "--data-dir", d) == 1
    counts, hours = states(d)
    assert counts == {"ok": 1, "empty": 1, "unusable": 1, "failed": 2, "not_mature": 3}
    assert hours["failed"] == [iso(START + 24 * HOUR), iso(START + 28 * HOUR)] and hours["not_mature"][0] == iso(START + 29 * HOUR)
    source.answers.clear()
    assert run(source, *span(24, 29), "--data-dir", d) == 0
    assert states(d)[0] == {"ok": 5, "not_mature": 3}  # 重试成功只计一次


def test_the_same_plan_completes_once_its_last_hours_have_matured(tmp_path, run, monkeypatch):
    d, source, plan = tmp_path / "h", Source(), span(27, 31)
    assert run(source, *plan, "--data-dir", d) == 0
    assert states(d)[0] == {"ok": 2, "not_mature": 2}
    monkeypatch.setattr("kqr.external.cfbench_history.now_s", lambda: NOW + HOUR)
    source.answers[START + 29 * HOUR] = (404, {}, {})
    assert run(source, *plan, "--data-dir", d) == 1
    assert states(d)[0] == {"ok": 2, "failed": 1, "not_mature": 1}
    monkeypatch.setattr("kqr.external.cfbench_history.now_s", lambda: NOW + 2 * HOUR)
    source.answers.clear()
    assert run(source, *plan, "--data-dir", d) == 0
    assert states(d)[0] == {"ok": 4}
    assert source.asked == [START + h * HOUR for h in (27, 28, 29, 29, 30)]


def test_an_aborted_run_leaves_its_tail_on_record_until_completed(tmp_path, run):
    """30 天全部失败：第五次后中止，其余小时须报为未尝试；补齐后恰为 720。"""
    d = tmp_path / "h"
    first = NOW - HOUR - 720 * HOUR
    args = ["--from", iso(first), "--to", iso(first + 720 * HOUR), "--data-dir", d]
    down = Source()
    down.answers = {first + h * HOUR: (404, {}, {}) for h in range(720)}
    assert run(down, *args) == 1 and len(down.asked) == 5
    assert states(d)[0] == {"failed": 5, "not_attempted": 715}
    partly = Source()
    partly.answers = {first + h * HOUR: (403, {}, {}) for h in range(6, 720)}
    assert run(partly, *args) == 1
    assert states(d)[0] == {"ok": 6, "failed": 1, "not_attempted": 713}


@pytest.mark.parametrize("late_ms", [0, 1000, -200])
def test_report_finds_a_constant_offset_between_live_and_history(tmp_path, run, late_ms):
    """实时在源时间 t 给出的是历史 t − late_ms 的值：同一时刻几乎都不同，错开后才全部相符。整点附近两侧不全的点不参与。"""
    d, source = tmp_path / "h", Source()
    value = lambda ms: f"{100 + ms // 200 % 9973}.25"  # noqa: E731
    page = body(START)
    for row in page["data"]["payload"]:
        row["value"] = value(row["time"])
    source.answers = {START: page}
    run(source, *span(0, 1), "--data-dir", d)
    seconds = [START * 1000 + s * 1000 for s in (0, 1, 2, 60, 61, 3598, 3599)]
    live = report(d, store_of(tmp_path / "live", [(t + 100, tick(t, value(t - late_ms))) for t in seconds]))["live"]
    assert live["offsets_by_hour"] == {iso(START): {"compared": 3, "unchanged": 0, "incomplete_grid": 4, "matched_nowhere": 0, "ambiguous": 0, "unique": {str(-late_ms): 3}}}
    assert live["equal"] == (7 if late_ms == 0 else 0)


def test_offsets_ignore_still_seconds_and_single_out_revisions(tmp_path, run):
    d, source = tmp_path / "h", Source()
    page = body(START)
    for row in page["data"]["payload"]:
        at = row["time"] - START * 1000
        row["value"] = "100.25" if at < 60_000 else f"{at}.00"
    source.answers = {START: page}
    run(source, *span(0, 1), "--data-dir", d)
    at = START * 1000
    live = report(d, store_of(tmp_path / "live", [(at + t + 100, tick(at + t, v)) for t, v in ((30_000, "100.25"), (90_000, "90000"), (91_000, "1"))]))["live"]
    assert live["offsets_by_hour"] == {iso(START): {"compared": 2, "unchanged": 1, "incomplete_grid": 0, "matched_nowhere": 1, "ambiguous": 0, "unique": {"0": 1}}}


def test_a_price_held_for_several_steps_points_to_no_single_offset(tmp_path, run):
    """前后整秒的值都不同，但 0 与 +200 毫秒同价：说不清是哪一个，单列为多解，不给任何错开量计数。"""
    d, source = tmp_path / "h", Source()
    page = body(START)
    for row in page["data"]["payload"]:
        at = row["time"] - START * 1000
        row["value"] = f"{at - 200 if at % 1000 == 200 else at}.00"
    source.answers = {START: page}
    run(source, *span(0, 1), "--data-dir", d)
    at = START * 1000 + 90_000
    live = report(d, store_of(tmp_path / "live", [(at + 100, tick(at, "90000"))]))["live"]
    assert live["offsets_by_hour"] == {iso(START): {"compared": 1, "unchanged": 0, "incomplete_grid": 0, "matched_nowhere": 0, "ambiguous": 1, "unique": {}}}


def test_report_compares_with_live(tmp_path, run, capsys):
    d, source = tmp_path / "h", Source()
    source.answers = {START: body(START, skip=(7,)), START + HOUR: {"data": {"payload": []}}}
    run(source, *span(0, 2), "--data-dir", d)
    run(source, *span(3, 4), "--data-dir", d)
    at = START * 1000
    live = store_of(tmp_path / "live", [(at + 100, tick(at, "100.250")), (at + 1100, tick(at + 1000, "100.3")), (at + 7100, tick(at + 7000, "100.25")), (at + 5 * HOUR * 1000, tick(at + 5 * HOUR * 1000, "1"))])
    r = report(d, live)
    assert r["planned_ranges"] == [[iso(START), iso(START + 2 * HOUR)], [iso(START + 3 * HOUR), iso(START + 4 * HOUR)]]
    assert r["points"] == 17_995 + 60 and r["decimals"] == {"2": 18_055}
    assert r["seconds_without_whole_second_point"] == 1 + 3540
    assert r["live"] == {"compared": 3, "equal": 1, "different": 1, "absent_from_history": 1, "offsets_by_hour": {iso(START): {"compared": 0, "unchanged": 0, "incomplete_grid": 3, "matched_nowhere": 0, "ambiguous": 0, "unique": {}}}}
    capsys.readouterr()
    assert main(["--report", str(d), "--live", str(live)]) == 0
    assert json.loads(capsys.readouterr().out) == r and "100.25" not in json.dumps(r)
