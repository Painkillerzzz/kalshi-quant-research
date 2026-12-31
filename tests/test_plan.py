import json

import pytest
from helpers import http_server, market

from kqr.build import build
from kqr.build import main as build_main
from kqr.core.canonical import digest, utc_ns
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


# ---- 最终页、时间与来源 ----

MIN = 60 * 10**9


def paged(root, live, past=((None, [], ""),), *, asked=END, environment="synthetic", stamp=True, cutoffs=("2030-01-01T00:00:00Z",) * 2, run="r1"):
    """逐页写出一次采集。live、past 为 (本页游标, 市场, 下一游标)，按到达顺序；同一游标再次出现即为续传重取。"""
    at = [asked]

    def add(path, cursor, body):
        at[0] += 2
        s.append({"kind": "rest_page", "source": "kalshi_rest", "path": path, "params": {} if path.endswith("cutoff") else {"series_ticker": "SYN", "limit": 1000, "cursor": cursor},
                  **({"requested_at_ns": at[0] - 2} if stamp else {}), "received_at_ns": at[0] - 1, "raw": json.dumps(body), "run_id": run, "series": "SYN"})  # fmt: skip

    with SegmentStore(root, environment=environment) as s:
        add("/historical/cutoff", None, {"market_settled_ts": cutoffs[0]})
        for path, pages in (("/markets", live), ("/historical/markets", past)):
            for cursor, rows, following in pages:
                add(path, cursor, {"markets": rows, "cursor": following})
        add("/historical/cutoff", None, {"market_settled_ts": cutoffs[1]})
    return SegmentReader(root).records


A, B, C, D = (row(f"SYN-{n}", "10:00", "10:30") for n in "ABCD")


def test_g1_42_replaced_page_leaves_no_trace_in_the_plan(tmp_path):
    """断点页原为 D、B，重取后为 D、C 且 D 改了时间：结果与从未中断的采集完全相同。"""
    old = row("SYN-D", "10:00", "10:59")
    resumed = paged(tmp_path / "a", [(None, [A], "x"), ("x", [old, B], "y"), ("x", [D, C], "")])
    straight = paged(tmp_path / "b", [(None, [A], "x"), ("x", [D, C], "")])
    a, b = (make_plan(r, ["SYN"], START, END) for r in (resumed, straight))
    assert a["markets"] == b["markets"] == {f"SYN-{n}": [[START, START + 30 * MIN]] for n in "ACD"}
    assert len(a["source"]["series"]["SYN"]["pages"]["/markets"]) == 2


@pytest.mark.parametrize("bad", [("10:30", "10:00"), ("10:10", "10:10"), ("23:00", "09:00")])
@pytest.mark.parametrize("side", ["live", "past"])
def test_g1_42_reversed_times_are_refused_not_dropped(tmp_path, bad, side):
    rows = {"live": [A, B], "past": [], side: [row("SYN-A", *bad)]}
    records = paged(tmp_path, [(None, rows["live"], "")], [(None, rows["past"], "")])
    with pytest.raises(PlanRefused, match="SYN-A.*不早于"):
        make_plan(records, ["SYN"], START, END)


def test_g1_42_early_close_and_moved_cutoff_are_recorded(tmp_path):
    """历史侧给出更早的真实收盘：采用它，并列出两侧各自的时间与原文位置。"""
    early = row("SYN-A", "10:00", "10:12")
    records = paged(tmp_path, [(None, [A, B], "")], [(None, [early, B], "")], cutoffs=("2030-01-01T00:00:00Z", "2030-01-01T09:00:00Z"))
    plan = make_plan(records, ["SYN"], START, END)
    assert plan["markets"] == {"SYN-A": [[START, START + 12 * MIN]], "SYN-B": [[START, START + 30 * MIN]]}
    (c,) = plan["source"]["conflicts"]
    refs = {r["raw_ref"]: r["path"] for r in records()}
    assert (c["ticker"], c["chosen"]) == ("SYN-A", "/historical/markets") and all(refs[c[p]["raw_ref"]] == p for p in ("/markets", "/historical/markets"))
    assert [c[p]["span_ns"][1] for p in ("/markets", "/historical/markets")] == [START + 30 * MIN, START + 12 * MIN]
    assert plan["source"]["series"]["SYN"]["cutoff_moved"]


def test_g1_43_output_never_lands_in_the_evidence(tmp_path, capsys):
    root = tmp_path / "catalog"
    catalog(root, END)
    before = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*")}
    (tmp_path / "link").symlink_to(root / "damaged")
    (tmp_path / "root").symlink_to(root)
    args = ["--catalog-dir", str(root), "--series", "SYN", "--start", DAY + "10:00:00Z", "--end", DAY + "11:00:00Z", "--out"]
    for out in (root, root / "damaged", root / "sealed", root / "blobs", tmp_path / "link", tmp_path / "root", tmp_path / "root" / "open"):
        assert main([*args, str(out / "plan.json")]) == 1
    assert {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*")} == before
    assert main([*args, str(tmp_path / "plan.json")]) == 0 and main([*args, str(tmp_path / "plan.json")]) == 1
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


def test_g1_44_every_final_request_must_be_sent_after_the_window(tmp_path):
    """首个请求在结束前发出、结束后才返回，不算。没有发出时刻的早期数据可用，但须标明不能证明。"""
    rows = [(None, [A], "")]
    with pytest.raises(PlanRefused, match="之后开始"):
        make_plan(paged(tmp_path / "slow", rows, asked=END - 1), ["SYN"], START, END)
    assert make_plan(paged(tmp_path / "ok", rows), ["SYN"], START, END)["source"]["series"]["SYN"]["start_proven"]
    old = make_plan(paged(tmp_path / "old", rows, asked=END - 1, stamp=False), ["SYN"], START, END)["source"]["series"]["SYN"]
    assert not old["start_proven"] and old["began_at_ns"] is None and old["received_from_ns"] == END


def test_g1_44_captured_pages_carry_their_request_time(tmp_path):
    assert all(r["requested_at_ns"] < r["received_at_ns"] for r in catalog(tmp_path, END)())


def test_g1_44_report_binds_plan_and_source(tmp_path, capsys):
    """同一市场集合换了来源，报告摘要即不同；计划被改动、环境不一致时拒绝。"""
    plans = [make_plan(paged(tmp_path / n, [(None, [A], "")], run=n), ["SYN"], START, END, n) for n in ("one", "two")]
    assert plans[0]["markets"] == plans[1]["markets"]
    with SegmentStore(tmp_path / "live", environment="synthetic") as s:
        s.append({"kind": "note", "raw": "x", "received_at_ns": START})
    a, b = (build(tmp_path / "live", json.loads(json.dumps(p))) for p in plans)
    assert a["build_sha256"] != b["build_sha256"] and a["quality"] == b["quality"]
    assert a["plan"] == {"sha256": plans[0]["plan_sha256"], "source": plans[0]["source"], "universe_verified": False}
    edited = {**plans[0], "markets": {}}
    foreign = {**plans[0], "source": {**plans[0]["source"], "environment": "demo"}}
    foreign["plan_sha256"] = digest({k: v for k, v in foreign.items() if k != "plan_sha256"})
    for bad, why in ((edited, "改动"), (foreign, "demo")):
        with pytest.raises(ValueError, match=why):
            build(tmp_path / "live", bad)
    (tmp_path / "p.json").write_text(json.dumps(plans[0]))
    assert build_main(["--data-dir", str(tmp_path / "live"), "--plan", str(tmp_path / "p.json"), "--out", str(tmp_path / "r.json")]) == 0
    by_hand = {k: plans[0][k] for k in ("start_ns", "end_ns", "markets", "maintenance")}
    assert build(tmp_path / "live", by_hand)["plan"]["source"] is None


@pytest.mark.parametrize("missing", ["none", "last", "all"], ids=["全新", "缺一", "全旧"])
@pytest.mark.parametrize("first", [-1, 0], ids=["早一刻", "恰好"])
def test_g1_44a_known_early_request_is_refused_even_if_another_time_is_unknown(tmp_path, first, missing):
    """首个 cutoff 在 end−1 发出、end+1 收到；另一条最终页缺发出时刻，不得掩盖它。只有全都没有时刻时才按收到时刻判断。"""
    records = [dict(r) for r in catalog(tmp_path, END + 10)()]
    for i, r in enumerate(records):
        r["requested_at_ns"], r["received_at_ns"] = END + first if i == 0 else END + i, END + i + 1
        if missing == "all" or missing == "last" and i == len(records) - 1:
            del r["requested_at_ns"]
    make = lambda: make_plan(lambda: iter(records), ["SYN"], START, END)["source"]["series"]["SYN"]  # noqa: E731
    if first < 0 and missing != "all":
        with pytest.raises(PlanRefused, match="之后开始"):
            make()
        return
    s = make()
    assert s["start_proven"] is (missing == "none") and s["began_at_ns"] == (None if missing == "all" else END)


def test_g1_44b_plan_with_a_source_needs_its_digest(tmp_path):
    """保留来源、去掉摘要、删掉一个漏录市场：拒绝，否则分母会缩小而来源照旧。原样往返与手写计划照常。"""
    plan = json.loads(json.dumps(make_plan(catalog(tmp_path / "c", END), ["SYN"], START, END)))
    with SegmentStore(tmp_path / "live", environment="synthetic") as s:
        s.append({"kind": "note", "raw": "x", "received_at_ns": START})
    fewer = {**plan, "markets": {k: v for k, v in plan["markets"].items() if k != "SYN-B"}}
    bare = {k: v for k, v in fewer.items() if k != "plan_sha256"}
    for bad, why in ((fewer, "改动"), (bare, "没有摘要"), ({**bare, "source": None}, "没有摘要"), ({**fewer, "plan_sha256": None}, "改动")):
        with pytest.raises(ValueError, match=why):
            build(tmp_path / "live", bad)
    assert build(tmp_path / "live", plan)["plan"]["source"] == plan["source"]
    by_hand = {k: v for k, v in bare.items() if k != "source"}
    assert build(tmp_path / "live", by_hand)["plan"]["source"] is None


@pytest.mark.parametrize("stamp", [True, False], ids=["有发出时刻", "缺发出时刻"])
def test_same_ticker_on_several_pages_while_the_cutoff_moves(tmp_path, stamp):
    """采集期间 cutoff 移动，市场从实时侧第二页迁到历史侧第二页并改了时间：分母中只有一份，取后读的，两处原文都可追；缺发出时刻的不升级为已证明。

    同一侧两页出现同一市场时取后读的一页；若重复的恰是首页第一个市场，则可能是游标失效后又从头翻起，整次采集不用。
    """
    moved = ("2030-01-01T00:00:00Z", "2030-01-01T01:00:00Z")
    early = row("SYN-A", "10:00", "10:12")
    records = paged(tmp_path / "ok", [(None, [B], "x"), ("x", [C, A], "")], [(None, [D], "y"), ("y", [early], "")], stamp=stamp, cutoffs=moved)
    plan = make_plan(records, ["SYN"], START, END)
    assert plan["markets"] == {"SYN-A": [[START, START + 12 * MIN]], **{f"SYN-{n}": [[START, START + 30 * MIN]] for n in "BCD"}}
    source, (conflict,) = plan["source"]["series"]["SYN"], plan["source"]["conflicts"]
    assert source["cutoff_moved"] and source["start_proven"] is stamp
    raws = {r["raw_ref"]: r["raw"] for r in records()}
    for side, pages in source["pages"].items():
        assert len(pages) == 2 and conflict[side]["raw_ref"] == pages[1] and "SYN-A" in raws[pages[1]] and "SYN-A" not in raws[pages[0]]
    again = make_plan(paged(tmp_path / "again", [(None, [B, A], "x"), ("x", [early, C], "")], stamp=stamp, cutoffs=moved), ["SYN"], START, END)
    assert again["markets"] == {"SYN-A": [[START, START + 12 * MIN]], **{f"SYN-{n}": [[START, START + 30 * MIN]] for n in "BC"}}
    assert again["source"]["series"]["SYN"]["start_proven"] is stamp
    with pytest.raises(PlanRefused):
        make_plan(paged(tmp_path / "twice", [(None, [A, B], "x"), ("x", [early, C], "")], stamp=stamp, cutoffs=moved), ["SYN"], START, END)
