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


@pytest.mark.parametrize("args", [["--from", "2030-01-01T00:30:00Z", "--to", "2030-01-01T02:00:00Z"], ["--from", "2030-01-01T02:00:00Z", "--to", "2030-01-01T02:00:00Z"], []])
def test_bad_ranges_are_refused(tmp_path, run, args):
    assert run(Source(), *args, "--data-dir", tmp_path / "h") == 1
    assert not (tmp_path / "h").exists()


def test_foreign_directory_is_refused(tmp_path, run):
    d = store_of(tmp_path / "live", [(CLOSE, tick(CLOSE))])
    source = Source()
    assert run(source, *span(0, 1), "--data-dir", d) == 1 and source.asked == []


def test_points_keep_text_order_and_conflicts():
    rows = [{"time": START * 1000 + 200, "value": "2.50"}, {"time": START * 1000, "value": "1.0"}, {"time": START * 1000, "value": "1.1"}, {"time": START * 1000 + 400, "value": True}]
    got, unreadable, extra = points(json.dumps({"data": {"payload": [*rows, {**rows[0], "amendTime": 1}]}}), START)
    assert got == [(START * 1000, "1.0"), (START * 1000, "1.1"), (START * 1000 + 200, "2.50"), (START * 1000 + 200, "2.50")]
    assert unreadable == 1 and extra == {"amendTime": 1}


def test_probe_explains_coverage_without_values_or_writing(tmp_path, run, capsys):
    source = Source()
    source.answers = {h: body(h, value="777.77") for h in range(START - 24 * HOUR * 2000, NOW, 24 * HOUR)}
    earliest = (NOW // 86400 - 100) * 86400
    original = Source.__call__

    def answer(path, params, n):
        status, headers, b = original(source, path, params, n)
        if source.asked and source.asked[-1] < earliest:
            return 200, {}, {"data": {"payload": []}}
        return (status, headers, body(source.asked[-1], value="777.77")) if path != "/api_keys" else (status, headers, b)

    before = sorted(tmp_path.rglob("*"))
    assert run(answer, "--probe") == 0
    got = json.loads(capsys.readouterr().out)
    assert got["sample"]["points"] == 18_000 and got["sample"]["spacing_ms"] == {"200": 17_999} and got["sample"]["first_offset_ms"] == 0 and got["sample"]["last_offset_ms"] == 3_599_800
    assert got["earliest_day"] == iso(earliest)[:10] and "777" not in json.dumps(got)
    assert sorted(tmp_path.rglob("*")) == before and len(source.asked) < 25


def test_report_separates_not_fetched_from_no_data_and_compares_with_live(tmp_path, run, capsys):
    d, source = tmp_path / "h", Source()
    source.answers = {START: body(START, skip=(7,)), START + HOUR: {"data": {"payload": []}}}
    run(source, *span(0, 2), "--data-dir", d)
    run(source, *span(3, 4), "--data-dir", d)
    at = START * 1000
    live = store_of(tmp_path / "live", [(at + 100, tick(at, "100.250")), (at + 1100, tick(at + 1000, "100.3")), (at + 7100, tick(at + 7000, "100.25")), (at + 5 * HOUR * 1000, tick(at + 5 * HOUR * 1000, "1"))])
    r = report(d, live)
    assert r["hours"] == 2 and r["hours_without_data"] == [START + HOUR] and r["hours_not_fetched"] == [START + 2 * HOUR]
    assert r["points"] == 17_995 + 60 and r["decimals"] == {"2": 18_055}
    assert r["seconds_without_whole_second_point"] == 1 + 3540
    assert r["live"] == {"compared": 3, "equal": 1, "different": 1, "absent_from_history": 1}
    capsys.readouterr()
    assert main(["--report", str(d), "--live", str(live)]) == 0
    assert json.loads(capsys.readouterr().out) == r and "100.25" not in json.dumps(r)
