import asyncio
import json
from http import HTTPStatus
from pathlib import Path

import pytest
from helpers import Tape, delta, http_server, snapshot
from websockets.asyncio.server import serve

from kqr.ingest.rest import RequestRefused
from kqr.ingest.segments import SegmentStore
from kqr.ingest.ws import Recorder
from kqr.standard.continuity import Continuity, unique_frames
from kqr.standard.trades import merge_trades

M1, M2 = "SYN-M1", "SYN-M2"


def intervals(tape, end, markets=(M1, M2), state=None):
    c = state or Continuity(list(markets), 0)
    for r in tape.rows:
        c.feed(r)
    out = {}
    for row in c.finish(end * 10**9):
        out.setdefault(row["market"], []).append((row["state"], row["start_ns"] / 1e9, row["end_ns"] / 1e9))
    for spans in out.values():  # 互斥且完备
        assert spans[0][1] == 0 and spans[-1][2] == end and all(a[2] == b[1] for a, b in zip(spans, spans[1:]))
    return out


def healthy(t=0):
    tape = Tape()
    tape.open(t)
    tape.snap(t, 1, M1)
    tape.snap(t, 2, M2)
    return tape


def test_a2c_downtime_counterexample():
    tape = healthy()
    tape.delta(600, 3, M1)  # 最后一个已落盘的连续帧；601 秒那帧未落盘，不存在于段文件
    tape.open(620, "c2")
    tape.snap(640, 1, M1, "c2")
    tape.snap(660, 2, M2, "c2")
    tape.delta(900, 3, M1, "c2")
    assert intervals(tape, 900) == {
        M1: [("valid", 0, 600), ("gap", 600, 620), ("resync", 620, 640), ("valid", 640, 900)],
        M2: [("valid", 0, 600), ("gap", 600, 620), ("resync", 620, 660), ("valid", 660, 900)],
    }


def test_a3_sequence_gap_invalidates_whole_subscription():
    tape = healthy()
    tape.delta(10, 3, M1)
    tape.delta(20, 5, M1)  # 缺 4
    tape.snap(25, 6, M2)
    tape.snap(30, 7, M1)
    tape.delta(40, 8, M1)
    got = intervals(tape, 40)
    assert got[M1] == [("valid", 0, 10), ("gap", 10, 20), ("resync", 20, 30), ("valid", 30, 40)]
    assert got[M2] == [("valid", 0, 10), ("gap", 10, 20), ("resync", 20, 25), ("valid", 25, 40)]


def test_a3_n13_connections_do_not_collide_and_late_frames_are_isolated():
    tape = healthy()
    tape.add(10, "ws_close", reason="x")
    tape.open(12, "c2")
    tape.snap(13, 1, M1, "c2", yes=[("0.4000", "5.00")])
    tape.snap(13, 2, M2, "c2")
    late = tape.delta(14, 3, M1, "c1", d="100.00")  # 旧连接迟到
    tape.delta(15, 3, M1, "c2")
    c = Continuity([M1, M2], 0)
    got = intervals(tape, 15, state=c)
    assert c.markets[M1].book == {("yes", 4000): 600}
    assert [q["raw_ref"] for q in c.quarantine] == [late["raw_ref"]]
    assert got[M1][-1] == ("valid", 13, 15)
    kept, conflicts = unique_frames(tape.rows)
    assert len(kept) == sum(r["kind"] == "ws_frame" for r in tape.rows) and not conflicts


def test_duplicate_and_conflicting_sequence():
    tape = healthy()
    dup = tape.delta(5, 3, M1)
    tape.frame(6, dup["raw"])
    c = Continuity([M1, M2], 0)
    intervals(tape, 6, state=c)
    assert c.markets[M1].book == {("yes", 4000): 1100} and not c.need_snapshot
    tape.delta(7, 3, M1, d="2.00")  # 同序号不同内容
    c = Continuity([M1, M2], 0)
    assert intervals(tape, 8, state=c)[M2][-1][0] == "resync" and c.need_snapshot
    kept, conflicts = unique_frames(tape.rows)
    assert len(conflicts) == 1


def test_n7_empty_snapshot_after_determination_is_closed_not_zero_depth():
    life = {"type": "market_lifecycle_v2", "sid": 9, "seq": 1, "msg": {"market_ticker": M1, "event_type": "determined"}}
    for first_life in (True, False):
        tape = healthy()
        steps = [lambda t: tape.frame(t, life), lambda t: tape.snap(t, 3, M1, yes=())]
        for t, step in zip((10, 11), steps if first_life else steps[::-1]):
            step(t)
        tape.delta(20, 4, M2)
        got = intervals(tape, 20)
        assert got[M1] == [("valid", 0, 11), ("not_open", 11, 20)] and got[M2] == [("valid", 0, 20)]
    tape = healthy()
    tape.snap(10, 3, M1, yes=())
    assert intervals(tape, 10)[M1] == [("valid", 0, 10)]  # 未判定时空簿仍然有效


@pytest.mark.parametrize("code", [10, 25])
def test_server_error_ends_subscription(code):
    tape = healthy()
    tape.delta(10, 3, M1)
    tape.frame(20, {"type": "error", "msg": {"code": code}})
    c = Continuity([M1, M2], 0)
    got = intervals(tape, 30, state=c)
    assert c.need_reconnect and got[M2] == [("valid", 0, 10), ("gap", 10, 20), ("resync", 20, 30)]


def test_negative_depth_only_affects_that_market():
    tape = healthy()
    tape.delta(10, 3, M1, d="-99.00")
    tape.delta(20, 4, M2)
    got = intervals(tape, 20)
    assert got[M1] == [("gap", 0, 10), ("resync", 10, 20)] and got[M2] == [("valid", 0, 20)]


def test_unreadable_frame_and_unproven_tail():
    tape = healthy()
    tape.delta(10, 3, M1)
    tape.frame(20, "{not json")
    assert intervals(tape, 30)[M1] == [("valid", 0, 10), ("gap", 10, 20), ("resync", 20, 30)]
    assert intervals(healthy(), 30)[M1] == [("gap", 0, 30)]  # 开头一帧之后再无证据


def test_d3_trades_counted_once_across_transports():
    def ws(tid, price="0.5500"):
        return {"type": "trade", "sid": 2, "seq": 1, "msg": {"trade_id": tid, "market_ticker": M1, "yes_price_dollars": price,
                "count_fp": "1.00", "taker_outcome_side": "yes", "ts_ms": 1893509460123}}  # fmt: skip

    tape = Tape()
    tape.frame(1, ws("t1"))
    tape.frame(1, ws("t2"))
    rest = {"trades": [{"trade_id": "t1", "ticker": M1, "yes_price_dollars": "0.55", "count_fp": "1.00", "taker_outcome_side": "yes",
                        "is_block_trade": False, "created_time": "2030-01-01T14:51:00.123456Z"}]}  # fmt: skip
    tape.add(2, "rest_page", None, path="/markets/trades", raw=json.dumps(rest), raw_sha256="x")
    facts, evidence, conflicts = merge_trades(tape.rows)
    assert (len(facts), len(evidence), conflicts) == (2, 3, [])
    tape.frame(3, ws("t1", "0.5600"))
    facts, _, conflicts = merge_trades(tape.rows)
    assert len(facts) == 1 and len(conflicts) == 3


def test_g1_03_same_trade_id_in_another_market_is_quarantined():
    tape = Tape()
    for m in (M1, M2):
        tape.frame(1, {"type": "trade", "sid": 2, "seq": 1, "msg": {"trade_id": "t1", "market_ticker": m, "yes_price_dollars": "0.55",
                       "count_fp": "1.00", "taker_outcome_side": "yes", "ts_ms": 1}})  # fmt: skip
    for rows in (tape.rows, tape.rows[::-1]):
        facts, evidence, conflicts = merge_trades(rows)
        assert facts == {} and len(evidence) == len(conflicts) == 2 and {c["content"]["ticker"] for c in conflicts} == {M1, M2}


def recorder(root, port, **kw):
    s = SegmentStore(root, environment="synthetic")
    return s, Recorder(s, [M1, M2], port=port, flush_interval_s=0.02, base_delay_s=0.01, **kw)


def test_recorder_against_mock_server(tmp_path):
    """第一条连接断号后按 get_snapshot 恢复，再被服务端断开；第二条连接重新从 sid=1、seq=1 开始。"""
    commands = []

    async def server(ws):
        n = sum(c["cmd"] == "connect" for c in commands)
        commands.append({"cmd": "connect"})
        async for text in ws:
            c = json.loads(text)
            commands.append(c)
            if c["cmd"] == "subscribe" and c["params"]["channels"] == ["orderbook_delta"]:
                await ws.send(json.dumps({"type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": 1}}))
                for m in (snapshot(1, M1), snapshot(2, M2)) + (() if n else (delta(4, M1),)):
                    await ws.send(json.dumps(m))
                if n:
                    await ws.close()
            elif c["cmd"] == "update_subscription":
                await ws.send(json.dumps(snapshot(5, M1)))
                await ws.send(json.dumps(snapshot(6, M2)))
                await ws.close()

    async def go():
        async with serve(server, "127.0.0.1", 0) as srv:
            s, r = recorder(tmp_path, srv.sockets[0].getsockname()[1])
            await asyncio.wait_for(r.run(max_connections=2), 10)
            return s

    with asyncio.run(go()) as s:
        rows = list(s.records())
    snaps = [c for c in commands if c["cmd"] == "update_subscription"]
    assert len(snaps) == 1 and snaps[0]["params"]["action"] == "get_snapshot"
    subs = [c for c in commands if c.get("params", {}).get("channels") == ["orderbook_delta"]]
    assert len(subs) == 2 and all(c["params"]["use_yes_price"] is True for c in subs)
    assert [r["kind"] for r in rows].count("ws_open") == 2 == len({r["connection_instance_id"] for r in rows})
    c = Continuity([M1, M2], rows[0]["received_at_ns"])
    for r in rows:
        c.feed(r)
    states = [x["state"] for x in c.finish(rows[-1]["received_at_ns"] + 1) if x["market"] == M1]
    assert states[-1] == "gap" and states.count("valid") >= 1 and "resync" in states


def test_a6_ws_redirect_refused(tmp_path):
    with http_server(lambda *a: (200, {}, {})) as (other, reached):

        def redirect(conn, request):
            r = conn.respond(HTTPStatus.FOUND, "")
            r.headers["Location"] = f"ws://127.0.0.1:{other}/steal"
            return r

        async def go():
            async with serve(lambda ws: None, "127.0.0.1", 0, process_request=redirect) as srv:
                s, r = recorder(tmp_path, srv.sockets[0].getsockname()[1])
                with s:
                    await asyncio.wait_for(r.run(max_connections=1), 10)

        asyncio.run(go())
    assert reached == []


def test_authenticated_environments_refused(tmp_path):
    with SegmentStore(tmp_path, environment="prod") as s, pytest.raises(RequestRefused):
        Recorder(s, [M1], port=1)


def test_import_direction():
    """ingest 不得被 sim、research、standard 导入。"""
    src = Path(__file__).parents[1] / "src" / "kqr"
    for layer in ("core", "catalog", "standard", "sim", "research"):
        for f in (src / layer).rglob("*.py"):
            assert "kqr.ingest" not in f.read_text(), f
