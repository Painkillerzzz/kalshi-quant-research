"""B4 快照核对，G1-16 坏页，G1-17 多路录制。"""

import asyncio
import json

import pytest
from helpers import Tape, http_server, snapshot
from test_quality import LIVE, M1, M2, PAST, T0, S, opened, plan, run_rows, seconds
from test_rest import client
from websockets.asyncio.server import serve

from kqr.build import build, main
from kqr.ingest.rest import RequestRefused
from kqr.ingest.segments import SegmentReader, SegmentStore
from kqr.ingest.spot import spot_check
from kqr.ingest.ws import Recorder, record_all
from kqr.standard.continuity import Continuity
from kqr.standard.quality import quality_report

LEVEL = (("0.4000", "10.00"),)


def report(tape, end):
    return quality_report(tape.rows, plan(end))


# ---- 流内快照 ----


def test_b4_agreeing_snapshot_proves_a_quiet_market():
    tape = opened(Tape(), 0)
    tape.add(50, "ws_event", event="snapshot_check", markets=[M1, M2], command_id=9)
    tape.snap(51, 3, M1)
    tape.snap(51, 4, M2)
    r = report(tape, 51)
    assert seconds(r) == [("valid", None, 0, 51)] and r["snapshot_differences"] == []
    assert r["markets"][M1]["snapshot_checks"]["stream"] == {"requested": 1, "agreed": 1, "differed": 0}


def test_b4_difference_is_kept_as_evidence_and_the_doubtful_span_is_a_gap():
    tape = opened(Tape(), 0)
    tape.snap(20, 3, M1)
    tape.delta(30, 4, M1)  # 本地 11.00
    tape.snap(40, 5, M1, yes=(("0.4000", "12.00"),))
    tape.delta(50, 6, M1)
    before = json.dumps(tape.rows)
    r = report(tape, 50)
    assert seconds(r) == [("valid", None, 0, 20), ("gap", "snapshot_mismatch", 20, 40), ("valid", None, 40, 50)]
    (d,) = r["snapshot_differences"]
    assert d["levels"] == [["yes", 4000, 1100, 1200]] and d["source"] == "stream" and d["at_ns"] == 40 * S
    assert seconds(r, M2) == [("valid", None, 0, 50)] and r["total"]["unknown_gap_ns"] == 0
    assert json.dumps(tape.rows) == before


def test_b4_online_and_offline_agree_on_differences():
    tape = opened(Tape(), 0)
    tape.snap(40, 3, M1, yes=(("0.4000", "12.00"),))
    live = Continuity([M1, M2], 0)
    for r in tape.rows:
        live.feed(r)
    assert live.differences and live.differences == report(tape, 40)["snapshot_differences"]


def test_b4_sudden_empty_book_waits_for_an_explanation():
    """没有说明：只留差异。随后判定：是收盘。随后又有增量：说明那次不是收盘，按不一致处理。"""
    base = lambda: [t := opened(Tape(), 0), t.snap(20, 3, M1, yes=())][0]  # noqa: E731
    tape = base()
    tape.delta(40, 4, M2)
    r = report(tape, 40)
    assert seconds(r) == [("valid", None, 0, 40)] and len(r["snapshot_differences"]) == 1
    tape = base()
    tape.frame(30, {"type": "market_lifecycle_v2", "sid": 9, "seq": 1, "msg": {"market_ticker": M1, "event_type": "determined"}})
    tape.delta(40, 4, M2)
    assert seconds(report(tape, 40)) == [("valid", None, 0, 30), ("not_open", "book_closed", 30, 40)]
    tape = base()
    tape.delta(40, 4, M1)
    assert seconds(report(tape, 40)) == [("gap", "snapshot_mismatch", 0, 20), ("valid", None, 20, 40)]


def test_b4_mismatch_does_not_swallow_a_later_gap():
    tape = opened(Tape(), 0)
    tape.snap(20, 3, M1, yes=())
    tape.delta(30, 4, M2)
    tape.delta(40, 9, M2)  # 断号
    tape.snap(50, 10, M1)
    tape.snap(50, 11, M2)
    assert seconds(report(tape, 50)) == [("gap", "snapshot_mismatch", 0, 20), ("valid", None, 20, 30), ("gap", "sequence_gap", 30, 40), ("resync", "awaiting_snapshot", 40, 50)]


# ---- REST 抽检 ----


def rest(tape, asked, at, yes=(), no=(), market=M1, raw=None):
    body = {"orderbook_fp": {"yes_dollars": [list(x) for x in yes], "no_dollars": [list(x) for x in no]}}
    return tape.add(at, "rest_page", None, path=f"/markets/{market}/orderbook", params={}, requested_at_ns=int(asked * S), raw=json.dumps(body) if raw is None else raw)


def spot(tape, end=60):
    r = report(tape, end)
    return r["markets"][M1]["snapshot_checks"]["rest"], [d for d in r["snapshot_differences"] if d["source"] == "rest"], r


def checked(yes, *, asked=30, at=31, frames=((20, "1.00"), (30.5, "1.00"), (40, "1.00"))):
    tape, seq = opened(Tape(), 0), 3
    steps = sorted([*((t, 0, d) for t, d in frames), (at, 1, None)], key=lambda x: x[:2])
    for t, kind, d in steps:
        if kind:
            rest(tape, asked, at, yes)
        else:
            tape.delta(t, seq, M1, d=d)
            seq += 1
    return tape


@pytest.mark.parametrize("count,want", [("10.00", "differed"), ("11.00", "agreed"), ("12.00", "agreed"), ("13.00", "differed")])
def test_b4_rest_matches_any_book_inside_its_window(count, want):
    """窗口内本地簿先后为 11、12。20 秒之前的 10 与 40 秒之后的 13 都在窗外。"""
    tape = checked((("0.4000", count),))
    counts, diffs, r = spot(tape)
    assert counts == {"agreed": 0, "differed": 0, "incomparable": 0} | {want: 1}
    assert len(diffs) == (want == "differed")
    assert r["markets"][M1]["intervals"] == report(checked((("0.4000", "11.00"),)), 60)["markets"][M1]["intervals"]  # 抽检不影响区间


def test_b4_rest_gives_no_verdict_without_proven_continuity():
    silent = checked(LEVEL, frames=((20, "1.00"),))  # 其后再无帧
    tape = opened(Tape(), 0)
    tape.delta(20, 3, M1)
    rest(tape, 30, 31, LEVEL)
    tape.delta(40, 9, M1)  # 事后得知 20 秒起已断
    for t in (silent, tape):
        assert spot(t)[0] == {"agreed": 0, "differed": 0, "incomparable": 1}


@pytest.mark.parametrize("raw", ["", "{}", '{"orderbook_fp":{"yes_dollars":[["x","1.00"]],"no_dollars":[]}}'])
def test_b4_unreadable_rest_book_is_counted_not_fatal(raw):
    tape = opened(Tape(), 0)
    rest(tape, 10, 11, raw=raw)
    tape.delta(40, 3, M1)
    assert spot(tape)[0]["incomparable"] == 1


@pytest.mark.parametrize("unified", [True, False])
def test_b4_rest_no_side_is_converted_only_for_unified_pricing(unified):
    """REST 的 NO 买 0.37；统一轴订阅报为 0.63，默认订阅仍为 0.37。"""
    tape = Tape()
    tape.add(0, "ws_open", subscription={"market_tickers": [M1, M2], "use_yes_price": unified})
    tape.frame(0, {"type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": 1}})
    s = snapshot(1, M1)
    s["msg"]["no_dollars_fp"] = [["0.6300" if unified else "0.3700", "5.00"]]
    tape.frame(0, s)
    tape.snap(0, 2, M2)
    rest(tape, 20, 21, LEVEL, (("0.3700", "5.00"),))
    tape.delta(40, 3, M2)
    assert spot(tape)[0]["agreed"] == 1


# ---- 录制侧 ----


async def book_server(ws):
    """每条连接一个盘口订阅。get_snapshot 按序号回复；连接保持安静。"""
    seq = 0
    async for text in ws:
        c = json.loads(text)
        p = c["params"]
        if c["cmd"] == "subscribe":
            await ws.send(json.dumps({"id": c["id"], "type": "subscribed", "msg": {"channel": p["channels"][0], "sid": c["id"]}}))
            if p["channels"] != ["orderbook_delta"]:
                continue
            sid = c["id"]
        for m in p["market_tickers"]:
            seq += 1
            await ws.send(json.dumps(snapshot(seq, m, sid)))


async def run_for(coro, seconds_):
    task = asyncio.ensure_future(coro)
    await asyncio.sleep(seconds_)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


FAST = {"flush_interval_s": 0.02, "base_delay_s": 0.01}


def window(rows):
    return {"start_ns": rows[0]["received_at_ns"], "end_ns": rows[-1]["received_at_ns"] + 1}


def test_b4_recorder_checks_periodically_and_spot_checks_share_the_store(tmp_path):
    book = {"orderbook_fp": {"yes_dollars": [["0.4000", "10.00"]], "no_dollars": []}}

    def respond(path, q, n):
        return (400, {}, {}) if n == 2 else (200, {}, book)

    async def go(store, port):
        async with serve(book_server, "127.0.0.1", 0) as srv:
            r = Recorder(store, [M1, M2], port=srv.sockets[0].getsockname()[1], subscription_id="a", snapshot_interval_s=0.1, **FAST)
            await asyncio.gather(run_for(r.run(), 0.8), spot_check(store, client(port), [M1, M2], interval_s=0.02, rounds=4))

    with http_server(respond) as (port, seen), SegmentStore(tmp_path, environment="synthetic") as s:
        asyncio.run(go(s, port))
    assert [p.split("/")[-2] for _, p, _, _ in seen] == [M1, M2, M1, M2]
    rows = list(SegmentReader(tmp_path).records())
    r = build(tmp_path, {**window(rows), "markets": {m: [list(window(rows).values())] for m in (M1, M2)}})["quality"]
    stream = r["markets"][M1]["snapshot_checks"]["stream"]
    assert stream["agreed"] >= 3 and stream["requested"] - stream["agreed"] in (0, 1) and stream["differed"] == 0
    assert [x["event"] for x in rows if x["kind"] == "rest_event"] == ["spot_check_failed"]
    assert sum(r["markets"][M1]["snapshot_checks"]["rest"].values()) == 2 and r["snapshot_differences"] == []


def test_g1_17_two_tasks_record_disjoint_markets_independently(tmp_path):
    async def go(store):
        async with serve(book_server, "127.0.0.1", 0) as srv:
            jobs = [("btc", [M1]), ("weather", [M2])]
            await run_for(record_all(store, jobs, port=srv.sockets[0].getsockname()[1], snapshot_interval_s=0.05, **FAST), 0.6)

    with SegmentStore(tmp_path, environment="synthetic") as s:
        asyncio.run(go(s))
        assert not s.claims
    rows = list(SegmentReader(tmp_path).records())
    assert {r["subscription_id"] for r in rows if r["kind"] == "ws_open"} == {"btc", "weather"}
    r = quality_report(rows, {**window(rows), "markets": {m: [list(window(rows).values())] for m in (M1, M2)}})
    for m in (M1, M2):
        assert r["markets"][m]["coverage_ppm"] > 600_000 and set(r["markets"][m]["lost_ns"]) <= {"not_connected", "awaiting_snapshot", "connection_closed"}
    assert r["late_connections"] == []


def test_g1_17_duplicate_or_blank_identity_is_refused(tmp_path):
    with SegmentStore(tmp_path, environment="synthetic") as s:
        with pytest.raises(ValueError, match="重复"):
            asyncio.run(record_all(s, [("a", [M1]), ("a", [M2])], port=1))
        for bad in ("", "  ", " a", None, 7):
            with pytest.raises(ValueError):
                Recorder(s, [M1], port=1, subscription_id=bad)
        with pytest.raises(TypeError):
            Recorder(s, [M1], port=1)

        async def bypass():  # 不经入口直接起两个同名录制器
            one, two = (Recorder(s, [m], port=1, subscription_id="a", **FAST) for m in (M1, M2))
            task = asyncio.ensure_future(one.run())
            await asyncio.sleep(0.01)
            with pytest.raises(RequestRefused):
                await two.run(max_connections=1)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await two.run(max_connections=1)  # 前一个结束后，同一任务可沿用标识重启

        asyncio.run(bypass())


def test_g1_17_same_task_switching_markets_still_isolates_late_frames():
    tape = opened(Tape(), 0, sub="btc")
    tape.delta(10, 3, M1)
    opened(tape, 20, "c2", markets=(M2,), sub="btc")
    tape.delta(25, 4, M1)
    tape.delta(40, 2, M2, "c2")
    r = report(tape, 40)
    assert seconds(r) == [("valid", None, 0, 10), ("gap", "recorder_killed", 10, 40)]
    assert seconds(r, M2) == [("valid", None, 0, 10), ("gap", "recorder_killed", 10, 20), ("valid", None, 20, 40)]
    assert [x["reason"] for x in r["late_connections"]] == ["same_subscription"]


# ---- G1-16 坏页贯穿完整命令 ----


@pytest.mark.parametrize("raw,bad", [
    ("{", "JSON"), ('{"markets": {}, "cursor": ""}', "markets"), ('{"markets": [{"status": "open"}], "cursor": ""}', "ticker"),
    ('{"markets": [], "cursor": ""}', None),
])  # fmt: skip
@pytest.mark.parametrize("at,side", [(2, "/markets"), (3, "/historical/markets")])
def test_g1_16_full_rebuild_locates_bad_pages(tmp_path, raw, bad, at, side):
    rows = run_rows(("cut", T0), *LIVE, *PAST, ("cut", T0))
    rows[at]["raw"] = raw
    with SegmentStore(tmp_path / "data", environment="synthetic") as s:
        for r in rows:
            s.append({**{k: v for k, v in r.items() if k != "ingest_seq"}, "received_at_ns": 1})
    (tmp_path / "plan.json").write_text(json.dumps(plan(10)))
    assert main(["--data-dir", str(tmp_path / "data"), "--plan", str(tmp_path / "plan.json"), "--out", str(tmp_path / "out.json")]) == 0
    out = json.loads((tmp_path / "out.json").read_text())
    run = out["catalog_runs"]["r"]
    if bad is None:
        assert run["chain_complete"] and out["rejected_records"] == []
        return
    (rejected,) = out["rejected_records"]
    ref = f"{SegmentReader(tmp_path / 'data').segments[0]}:{at + 1}"
    assert rejected["raw_ref"] == ref and rejected["path"] == side and bad in rejected["reason"]
    assert not run["chain_complete"] and f"incomplete:{side}" in run["problems"]


def test_g1_16_malformed_trade_is_rejected_by_reference(tmp_path):
    with SegmentStore(tmp_path, environment="synthetic") as s:
        s.append({"kind": "rest_page", "source": "kalshi_rest", "path": "/markets/trades", "params": {}, "raw": '{"trades":[{}]}', "received_at_ns": 1})
        s.append({"kind": "ws_frame", "source": "kalshi_ws", "connection_instance_id": "c", "raw": '{"type":"trade","msg":7}', "received_at_ns": 1})
    out = build(tmp_path, plan(10))
    assert [r["raw_ref"].split(":")[1] for r in out["rejected_records"]] == ["1", "2"] and out["counts"]["trades"] == 0


