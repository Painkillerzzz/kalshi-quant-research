import json

import pytest
from helpers import http_server, market

from kqr.build import build
from kqr.core.canonical import utc_ns
from kqr.ingest.catalog import capture_series
from kqr.ingest.rest import Endpoint, ReadClient
from kqr.ingest.segments import SegmentReader, SegmentStore
from kqr.plan import PlanRefused, main, maintenance, make_plan

DAY = "2030-01-01T"
START, END = utc_ns(DAY + "10:00:00Z"), utc_ns(DAY + "11:00:00Z")


def row(name, a, b, **kw):
    return market(name, open_time=f"{DAY}{a}:00Z", close_time=f"{DAY}{b}:00Z", **kw)


ROWS = [row("SYN-A", "09:45", "10:05"), row("SYN-B", "10:05", "10:20"), row("SYN-OLD", "09:00", "10:00"), row("SYN-NEXT", "11:00", "11:15")]
PAST = [row("SYN-A", "09:45", "10:04"), row("SYN-H", "10:30", "12:00")]


def catalog(root, began, live=ROWS, past=PAST, cursor=""):
    def respond(path, q, n):
        if path == "/historical/cutoff":
            return 200, {}, {"market_settled_ts": "2030-01-01T00:00:00Z"}
        return 200, {}, {"markets": live if path == "/markets" else past, "cursor": cursor}

    ticks = iter(range(began, began + 10**6))
    with http_server(respond) as (port, _), SegmentStore(root, environment="synthetic") as s:
        capture_series(s, ReadClient(Endpoint("synthetic", port), clock=lambda: next(ticks)), "SYN")
    return SegmentReader(root).records


def test_plan_comes_from_the_catalog_and_is_clipped(tmp_path):
    plan = make_plan(catalog(tmp_path, END), ["SYN"], START, END)
    minute = lambda m: START + m * 60 * 10**9  # noqa: E731
    assert plan["markets"] == {"SYN-A": [[START, minute(4)]], "SYN-B": [[minute(5), minute(20)]], "SYN-H": [[minute(30), END]]}
    assert plan["maintenance"] == []


def test_catalog_taken_too_early_or_missing_or_broken_is_refused(tmp_path):
    records = catalog(tmp_path / "early", END - 10**6)
    with pytest.raises(PlanRefused, match="SYN"):
        make_plan(records, ["SYN"], START, END)
    records = catalog(tmp_path / "ok", END)
    with pytest.raises(PlanRefused, match="OTHER"):
        make_plan(records, ["OTHER", "SYN"], START, END)
    only_live = lambda: (r for r in records() if r["path"] != "/historical/markets")  # noqa: E731
    with pytest.raises(PlanRefused):
        make_plan(only_live, ["SYN"], START, END)
    with pytest.raises(PlanRefused, match="SYN-X"):
        make_plan(catalog(tmp_path / "bad", END, live=[market("SYN-X")]), ["SYN"], START, END)


def test_weekly_maintenance_follows_eastern_time():
    for start, end, want in (
        ("2030-01-03T00:00:00Z", "2030-01-04T00:00:00Z", [("2030-01-03T08:00:00Z", "2030-01-03T10:00:00Z")]),  # 冬令时
        ("2030-07-04T08:00:00Z", "2030-07-05T00:00:00Z", [("2030-07-04T08:00:00Z", "2030-07-04T09:00:00Z")]),  # 夏令时，裁剪
        ("2030-01-04T00:00:00Z", "2030-01-09T00:00:00Z", []),
    ):
        assert maintenance(utc_ns(start), utc_ns(end)) == [[utc_ns(a), utc_ns(b)] for a, b in want]


def test_market_never_recorded_counts_as_a_gap(tmp_path, capsys):
    catalog(tmp_path / "catalog", END)
    out = tmp_path / "plan.json"
    args = ["--catalog-dir", str(tmp_path / "catalog"), "--series", "SYN", "--start", DAY + "10:00:00Z", "--end", DAY + "11:00:00Z", "--out", str(out)]
    assert main(args) == 0 and "3 个市场" in capsys.readouterr().out
    assert main(args) == 1  # 不覆盖
    with SegmentStore(tmp_path / "live", environment="synthetic") as s:
        s.append({"kind": "note", "raw": "x", "received_at_ns": START})
    quality = build(tmp_path / "live", json.loads(out.read_text()))["quality"]
    assert set(quality["markets"]) == {"SYN-A", "SYN-B", "SYN-H"} and {q["coverage_ppm"] for q in quality["markets"].values()} == {0}
