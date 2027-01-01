import asyncio
import gc
import json
import time
import tracemalloc
from http import HTTPStatus
from pathlib import Path

import pytest
from helpers import Tape, delta, http_server, snapshot
from websockets.asyncio.server import serve

from kqr.core.canonical import sha256
from kqr.ingest.rest import RequestRefused
from kqr.ingest.segments import SegmentReader, SegmentStore
from kqr.ingest.ws import CaptureStopped, Recorder
from kqr.standard import continuity
from kqr.standard.continuity import Continuity, judge_frames, ordered, rebuild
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
    v = judge_frames(ordered(tape.rows))
    assert not v.duplicates and not v.conflicts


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
    assert len(judge_frames(ordered(tape.rows)).conflicts) == 3  # 重复送达的两份与冲突的一份全部保全


def test_n7_empty_snapshot_after_determination_is_closed_not_zero_depth():
    life = {"type": "market_lifecycle_v2", "sid": 9, "seq": 1, "msg": {"market_ticker": M1, "event_type": "determined"}}
    for first_life in (True, False):
        tape = healthy()
        steps = [lambda t: tape.frame(t, life), lambda t: tape.snap(t, 3, M1, yes=())]
        for t, step in zip((10, 11), steps if first_life else steps[::-1]):
            step(t)
        tape.delta(20, 4, M2)
        got = intervals(tape, 20)
        waiting = [] if first_life else [("gap", 10, 11)]  # 先清空后判定：获知之前仍是缺口
        assert got[M1] == [("valid", 0, 11 if first_life else 10), *waiting, ("not_open", 11, 20)] and got[M2] == [("valid", 0, 20)]
    tape = healthy()
    tape.snap(10, 3, M1, yes=())
    assert intervals(tape, 10)[M1] == [("gap", 0, 10)]  # 有深度的簿突然清空而无说明，不计有效
    tape = Tape()
    tape.open(0)
    tape.snap(0, 1, M1, yes=())
    tape.snap(0, 2, M2)
    tape.delta(20, 3, M2)
    assert intervals(tape, 20)[M1] == [("valid", 0, 20)]  # 一开始就为空是正常的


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


def trade(tid, seq, m=M1, price="0.5500", sid=2):
    return {"type": "trade", "sid": sid, "seq": seq, "msg": {"trade_id": tid, "market_ticker": m, "yes_price_dollars": price,
            "count_fp": "1.00", "taker_outcome_side": "yes", "ts_ms": 1893509460123}}  # fmt: skip


REST_T1 = {"trades": [{"trade_id": "t1", "ticker": M1, "yes_price_dollars": "0.55", "count_fp": "1.00", "taker_outcome_side": "yes",
                       "is_block_trade": False, "created_time": "2030-01-01T14:51:00.123456Z"}]}  # fmt: skip


def stored(tmp_path, *frames, rest=None):
    """写入段文件再读回，证明结论来自已封记录。"""
    with SegmentStore(tmp_path, environment="synthetic") as s:
        for f in frames:
            s.append({"kind": "ws_frame", "source": "kalshi_ws", "connection_instance_id": "c1", "received_at_ns": 1, "raw": json.dumps(f)})
        if rest:
            s.append({"kind": "rest_page", "source": "kalshi_rest", "path": "/markets/trades", "received_at_ns": 2, "raw": json.dumps(rest)})
        s.seal()
        rows = list(s.records())
    a = merge_trades(rows)
    for other in (merge_trades(rows[::-1]), merge_trades(rows, batch=1)):  # 正反序一致，与批大小无关
        assert list(other.facts()) == list(a.facts()) and other.evidence_sha256 == a.evidence_sha256 and other.conflicts == a.conflicts
    return {k[2]: v for k, v in a.facts()}, a


def test_d3_trades_counted_once_across_transports(tmp_path):
    facts, m = stored(tmp_path, trade("t1", 1), trade("t2", 2), rest=REST_T1)
    assert set(facts) == {"t1", "t2"} and m.evidence_count == 3 and not m.conflicts and not m.affected_subscriptions


def test_escaped_trade_type_is_still_a_trade(tmp_path):
    with SegmentStore(tmp_path, environment="synthetic") as s:
        s.append({"kind": "ws_frame", "source": "kalshi_ws", "connection_instance_id": "c1", "received_at_ns": 1, "raw": json.dumps(trade("t1", 1)).replace('"trade"', '"tr\\u0061de"')})
        s.seal()
        assert len(list(merge_trades(list(s.records())).facts())) == 1


def test_trade_merge_memory_does_not_grow_with_trades():
    """成交与证据都不得留在内存里：每多一笔只允许增加排序批次的读取缓冲，远低于一笔成交本身。"""

    def peak(n):
        def records():
            for i in range(n):
                tid, price = f"t{i * 7919 % n:06}", "0.5500" if i % 1000 else "0.5600"
                for lane in (0, 1):  # 两路冗余；每千笔有一笔两路内容不同
                    raw = json.dumps(trade(tid, i + 1, price=price if lane else "0.5500"))
                    yield {"kind": "ws_frame", "source": "kalshi_ws", "environment": "synthetic", "connection_instance_id": f"c{lane}", "received_at_ns": 1,
                           "ingest_seq": 2 * i + lane, "raw_ref": f"r:{2 * i + lane}", "raw": raw, "raw_sha256": sha256(raw)}  # fmt: skip

        gc.collect()
        tracemalloc.start()
        m = merge_trades(records, batch=1000)
        ids = 0
        for (_, _, tid), fact in m.facts():
            ids += 1
            assert fact["yes_price_e4"] == 5500
        top = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert ids == n - n // 1000 and m.evidence_count == 2 * n and len(m.conflicts) == 2 * (n // 1000)
        return top

    assert (peak(6000) - peak(2000)) / 4000 < 150


def test_g1_05_conflicting_frames_certify_nothing(tmp_path):
    facts, m = stored(tmp_path, trade("t1", 1), trade("t2", 1), trade("t3", 2))
    assert set(facts) == {"t3"} and m.affected_subscriptions == {("c1", 2)}
    assert {c["key"][2] for c in m.conflicts} == {"t1", "t2"} and {c["conflict"] for c in m.conflicts} == {"frame_conflict"}


def test_g1_05_independent_rest_evidence_still_certifies(tmp_path):
    facts, m = stored(tmp_path, trade("t1", 1, price="0.9900"), trade("t2", 1), rest=REST_T1)
    assert set(facts) == {"t1"} and facts["t1"]["yes_price_e4"] == 5500 and m.evidence_count == 3 and len(m.conflicts) == 2


def test_g1_03_same_trade_id_in_another_market_is_quarantined(tmp_path):
    facts, m = stored(tmp_path, trade("t1", 1), trade("t1", 2, m=M2))
    assert facts == {} and len(m.conflicts) == 2 and {c["content"]["ticker"] for c in m.conflicts} == {M1, M2}


def test_g1_05_book_frame_conflict_breaks_from_the_frame_before(tmp_path):
    tape = healthy()
    tape.delta(5, 3, M1)
    tape.delta(10, 4, M1)
    tape.delta(12, 4, M1, d="2.00")
    tape.snap(15, 5, M1)
    tape.snap(15, 6, M2)
    tape.delta(20, 7, M1)
    for rows in (tape.rows, tape.rows[::-1]):
        out, c = rebuild(rows, [M1, M2], 0, 20 * 10**9)
        spans = [(r["state"], r["start_ns"] // 10**9, r["end_ns"] // 10**9) for r in out if r["market"] == M1]
        assert spans[0] == ("valid", 0, 5) and spans[-1] == ("valid", 15, 20) and {s for s, *_ in spans[1:-1]} <= {"gap", "resync"}
        assert len(c.quarantine) == 2


def life(seq, event="determined", m=M1, sid=9):
    return {"type": "market_lifecycle_v2", "sid": sid, "seq": seq, "msg": {"market_ticker": m, "event_type": event}}


def spans_of(rows, end, m=M1):
    out, c = rebuild(rows, [M1, M2], 0, end * 10**9)
    return [(r["state"], r["start_ns"] // 10**9, r["end_ns"] // 10**9, r["cause"]) for r in out if r["market"] == m], c


@pytest.mark.parametrize("order", ["determined_first", "metadata_first"])
@pytest.mark.parametrize("empty_at", [9, 13])
def test_g1_05_conflicting_lifecycle_frames_cannot_close_a_market(order, empty_at):
    """空快照先到（9 秒）或后到（13 秒）；冲突的两条消息在 10、11 秒。"""
    tape = healthy()
    a, b = life(1), life(1, "metadata_updated")
    steps = [(10, a), (11, b)] if order == "determined_first" else [(10, b), (11, a)]
    for t, what in sorted([*steps, (empty_at, None)], key=lambda x: x[0]):
        tape.frame(t, what) if what else tape.snap(t, 3, M1, yes=())
    tape.delta(20, 4, M2)
    live = Continuity([M1, M2], 0)
    for r in tape.rows:
        live.feed(r)
    spans, c = spans_of(tape.rows, 20)
    assert spans == [("valid", 0, empty_at, None), ("gap", empty_at, 20, "close_unproven")]
    assert len([q for q in c.quarantine if q["reason"] == "sequence_conflict"]) == 2 and not c.markets[M1].closed
    assert not live.markets[M1].closed and [r["state"] for r in live.finish(20 * 10**9) if r["market"] == M1][-1] in ("gap", "resync")
    assert spans_of(tape.rows, 20, M2)[0] == [("valid", 0, 20, None)]  # 不牵连其他市场

    # 重连后收到有深度的快照，证明市场仍开放
    tape.add(21, "ws_close", reason="x")
    tape.open(22, "c2")
    tape.snap(23, 1, M1, "c2")
    tape.snap(23, 2, M2, "c2")
    tape.delta(30, 3, M1, "c2")
    assert spans_of(tape.rows, 30)[0][-1] == ("valid", 23, 30, None)
    # 或者收到一条无冲突的判定消息，则正常关闭
    tape.frame(31, life(1), "c2")
    tape.snap(32, 4, M1, "c2", yes=())
    tape.delta(35, 5, M2, "c2")
    assert spans_of(tape.rows, 35)[0][-1] == ("not_open", 32, 35, "book_closed")


def test_g1_05_clean_determination_outweighs_a_conflict():
    tape = healthy()
    tape.frame(8, life(1))
    tape.frame(9, life(2, "settled"))
    tape.frame(10, life(2, "metadata_updated"))
    tape.snap(12, 3, M1, yes=())
    tape.delta(20, 4, M2)
    assert spans_of(tape.rows, 20)[0] == [("valid", 0, 12, None), ("not_open", 12, 20, "book_closed")]


def test_g1_05_late_exact_resend_changes_nothing():
    def run(resend):
        tape = healthy()
        three = tape.delta(5, 3, M1)
        tape.delta(6, 4, M1)
        if resend == "same":
            tape.frame(7, three["raw"])
        elif resend == "different":
            tape.delta(7, 3, M1, d="9.00")
        tape.delta(8, 5, M1)
        out, c = rebuild(tape.rows, [M1, M2], 0, 8 * 10**9)
        return [(r["market"], r["state"], r["start_ns"], r["end_ns"]) for r in out], c.markets[M1].book, c.quarantine

    assert run("same") == run(None)
    states, book, quarantine = run("different")
    assert book is None and len(quarantine) == 2 and "valid" not in {s for _, s, *_ in states}


def resent_ack(resend, skip, sid=1):
    tape = Tape()
    tape.add(0, "ws_open", book_command_id=7)
    ack = {"type": "subscribed", "id": 7, "msg": {"channel": "orderbook_delta", "sid": 1}}
    tape.frame(0, ack)
    tape.snap(1, 1, M1)
    tape.snap(1, 2, M2)
    tape.delta(5, 3, M1)
    if resend:
        tape.frame(6, {**ack, "msg": {**ack["msg"], "sid": sid}})
    if not skip:
        tape.delta(7, 4, M1)
    tape.delta(8, 5, M1)
    tape.delta(9, 6, M2)
    tape.snap(10, 7, M1)
    tape.snap(12, 8, M2)
    tape.delta(15, 9, M1)
    live = Continuity([M1, M2], 0)
    for r in tape.rows:
        live.feed(r)
    offline, c = rebuild(tape.rows, [M1, M2], 0, 15 * 10**9)
    strip = lambda rows: [(r["market"], r["state"], r["start_ns"] // 10**9, r["end_ns"] // 10**9) for r in rows]  # noqa: E731
    assert strip(live.finish(15 * 10**9)) == strip(offline)
    return strip(offline), c


def test_g1_06_repeated_ack_does_not_hide_a_gap():
    got, c = resent_ack(resend=True, skip=True)
    assert got == [
        (M1, "resync", 0, 1), (M1, "valid", 1, 5), (M1, "gap", 5, 8), (M1, "resync", 8, 10), (M1, "valid", 10, 15),
        (M2, "resync", 0, 1), (M2, "valid", 1, 5), (M2, "gap", 5, 8), (M2, "resync", 8, 12), (M2, "valid", 12, 15),
    ]  # fmt: skip
    assert got == resent_ack(resend=False, skip=True)[0]
    assert resent_ack(resend=True, skip=False)[0] == resent_ack(resend=False, skip=False)[0]


def test_g1_06_contradictory_ack_distrusts_the_connection():
    got, c = resent_ack(resend=True, skip=False, sid=2)
    assert [s for s in got if s[0] == M1] == [(M1, "resync", 0, 1), (M1, "valid", 1, 5), (M1, "gap", 5, 15)]
    assert c.need_reconnect and "ack_conflict" in {q["reason"] for q in c.quarantine}


def test_g1_05_offline_rebuild_does_not_depend_on_cache_size(monkeypatch):
    import kqr.standard.continuity as mod

    monkeypatch.setattr(mod, "SEEN_LIMIT", 50)

    def run(resend):
        tape = healthy()
        early = tape.delta(1, 3, M1)
        for n in range(200):
            tape.frame(2, trade(f"x{n}", n + 1))
        if resend:
            tape.frame(3, early["raw"])
        tape.delta(4, 4, M1)
        out, c = rebuild(tape.rows, [M1, M2], 0, 4 * 10**9)
        return [(r["market"], r["state"], r["start_ns"], r["end_ns"]) for r in out], c.markets[M1].book, c.quarantine

    assert run(True) == run(False)


def test_no_side_snapshot_and_delta_cancel():
    tape = Tape()
    tape.open(0)
    tape.frame(0, {"type": "orderbook_snapshot", "sid": 1, "seq": 1, "msg": {"market_ticker": M1, "yes_dollars_fp": [["0.4000", "3.00"]],
               "no_dollars_fp": [["0.4000", "2.00"], ["0.6100", "1.50"]]}})  # fmt: skip
    for seq, d in ((2, "-0.50"), (3, "-1.50")):
        msg = delta(seq, M1, d=d)
        msg["msg"]["side"] = "no"
        tape.frame(seq, msg)
    c = Continuity([M1], 0)
    intervals(tape, 3, state=c)
    assert c.markets[M1].book == {("yes", 4000): 300, ("no", 6100): 150}  # 两侧同价互不影响


def recorder(root, port, **kw):
    s = SegmentStore(root, environment="synthetic")
    return s, Recorder(s, [M1, M2], port=port, flush_interval_s=0.02, base_delay_s=0.01, **{"subscription_id": "primary", **kw})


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
    assert {r["subscription_id"] for r in rows if r["kind"] == "ws_open"} == {"primary"}  # 重连不换逻辑身份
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
                with s, pytest.raises(CaptureStopped, match="handshake_302"):
                    await asyncio.wait_for(r.run(max_connections=1), 10)

        asyncio.run(go())
    assert reached == []


def test_authenticated_environments_refused(tmp_path):
    with SegmentStore(tmp_path, environment="prod") as s, pytest.raises(RequestRefused):
        Recorder(s, [M1], port=1, subscription_id="x")


def test_import_direction():
    """ingest 不得被 sim、research、standard 导入。"""
    src = Path(__file__).parents[1] / "src" / "kqr"
    for layer in ("core", "catalog", "standard", "sim", "research"):
        for f in (src / layer).rglob("*.py"):
            assert "kqr.ingest" not in f.read_text(), f


ACK = {"type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": 1}}


def run_against(tmp_path, on_book, *, stops=None, others=lambda ws, cid: None, max_connections=2, noted=None, **kw):
    """盘口订阅到达后执行 on_book，同时持续推送 trade 帧，证明期限检查不依赖静默。返回已封记录与连接数。noted 收集录制端已落盘的事件名，供服务端按条件关闭。"""
    connections = []

    async def server(ws):
        connections.append(1)

        async def chatter():
            for n in range(1, 10_000):
                await ws.send(json.dumps(trade(f"x{len(connections)}-{n}", n)))
                await asyncio.sleep(0.005)

        task = asyncio.create_task(chatter())
        try:
            async for text in ws:
                c = json.loads(text)
                if c["cmd"] == "subscribe":
                    msg = on_book(c["id"]) if c["params"]["channels"] == ["orderbook_delta"] else others(ws, c["id"])
                    for m in msg or ():
                        await ws.send(json.dumps(m))
        finally:
            task.cancel()

    async def go():
        async with serve(server, "127.0.0.1", 0) as srv:
            s, r = recorder(tmp_path, srv.sockets[0].getsockname()[1], ack_timeout_s=0.1, snapshot_timeout_s=0.05, **kw)
            if noted is not None:
                record = r._record
                r._record = lambda kind, connection, **x: (record(kind, connection, **x), noted.append(x.get("event")))
            with s:
                if stops:
                    with pytest.raises(CaptureStopped, match=stops):
                        await asyncio.wait_for(r.run(), 5)
                else:
                    await asyncio.wait_for(r.run(max_connections=max_connections), 5)
                s.seal()
                return list(s.records())

    rows = asyncio.run(go())
    return rows, len(connections)


def reasons(rows):
    return [r["reason"] for r in rows if r["kind"] == "ws_close"]


def only_gaps(rows):
    out, _ = rebuild(rows, [M1, M2], rows[0]["received_at_ns"], rows[-1]["received_at_ns"] + 1)
    return {r["state"] for r in out} <= {"gap", "resync"}


def test_g1_06_no_ack_while_other_channels_push(tmp_path):
    rows, n = run_against(tmp_path, lambda cid: None)
    assert n == 2 and reasons(rows) == ["subscribe_ack_timeout"] * 2 and only_gaps(rows)


def test_g1_06_protocol_failures_are_bounded(tmp_path):
    rows, n = run_against(tmp_path, lambda cid: None, stops="ack_timeout", max_protocol_failures=3)
    assert n == 3


@pytest.mark.parametrize("with_id", [True, False])
def test_g1_06_rejected_subscription_stops_capture(tmp_path, with_id):
    rows, n = run_against(tmp_path, lambda cid: [{"type": "error", "msg": {"code": 9}, **({"id": cid} if with_id else {})}], stops="rejected_9")
    assert n == 1 and reasons(rows) == ["subscribe_rejected_9"] and only_gaps(rows)


def wrong_ack(cid):
    return [{**ACK, "id": cid + 900}, snapshot(1, M1), snapshot(2, M2), delta(3, M1)]


def test_g1_06_ack_with_wrong_id_builds_nothing_and_is_bounded(tmp_path):
    rows, n = run_against(tmp_path, wrong_ack, stops="ack_timeout", max_protocol_failures=3)
    assert n == 3 and reasons(rows) == ["subscribe_ack_timeout"] * 3 and only_gaps(rows)
    _, c = rebuild(rows, [M1, M2], 0, 1)
    assert [q["reason"] for q in c.quarantine].count("ack_mismatch") == 3


@pytest.mark.parametrize("ack", [lambda cid: {**ACK, "id": cid}, lambda cid: ACK])
def test_g1_06_correct_or_absent_id_recovers(tmp_path, ack):
    """不带 ID 的确认只在尚无盘口订阅时接受；带错 ID 的确认之后，正确的仍然有效。"""
    rows, n = run_against(tmp_path, lambda cid: [wrong_ack(cid)[0], ack(cid), snapshot(1, M1), snapshot(2, M2), delta(3, M1)], max_connections=1, others=closing())
    out, _ = rebuild(rows, [M1, M2], rows[0]["received_at_ns"], rows[-1]["received_at_ns"])
    assert reasons(rows) == ["closed_1000"] and "valid" in {r["state"] for r in out}


def test_g1_06_transient_rejection_reconnects(tmp_path):
    rows, n = run_against(tmp_path, lambda cid: [{"type": "error", "id": cid, "msg": {"code": 27}}])
    assert n == 2 and reasons(rows) == ["subscribe_rejected_27"] * 2


def test_g1_06_snapshot_never_arrives(tmp_path):
    rows, n = run_against(tmp_path, lambda cid: [{**ACK, "id": cid}])
    assert n == 2 and reasons(rows) == ["snapshot_timeout"] * 2 and only_gaps(rows)


def closing(errors=False, *, after=None):
    """其他频道：可选地返回错误，半秒后由服务端正常关闭。after 为 (事件表, 事件名) 时，还要等该事件落盘，不依赖机器快慢。"""

    async def later(ws):
        await asyncio.sleep(0.5)
        while after and after[1] not in after[0]:
            await asyncio.sleep(0.01)
        await ws.close()

    def reply(ws, cid):
        ws.closer = asyncio.ensure_future(later(ws))
        return [{"type": "error", "id": cid, "msg": {"code": 10}}] if errors else []

    return reply


def test_g1_06_one_market_without_snapshot_does_not_break_the_other(tmp_path):
    noted = []
    rows, n = run_against(tmp_path, lambda cid: [{**ACK, "id": cid}, snapshot(1, M1)], max_connections=1, others=closing(after=(noted, "snapshot_abandoned")), noted=noted)
    events = [r for r in rows if r["kind"] == "ws_event" and r["event"] == "snapshot_abandoned"]
    assert len(events) == 1 and events[0]["markets"] == [M2] and reasons(rows) == ["closed_1000"]


SLOW = "WebSocket server delivery exceeded 15 seconds"


@pytest.mark.parametrize(("close", "kept"), [(None, ("closed_abnormal", None)), ((1000, ""), ("closed_1000", None)), ((1008, SLOW), ("closed_1008", SLOW)), ((1008, "policy"), ("closed_1008", "policy")), ((1008, ""), ("closed_1008", None))], ids=["没有关闭帧", "没有说明", "写入受阻", "同码其他原因", "同码没有说明"])
def test_the_reason_given_by_the_server_is_kept(tmp_path, monkeypatch, close, kept):
    """录下说明，而断开照样使旧簿失效：时段取实际首末记录，并包含断开之后。"""
    last, stored, append = delta(3, M1), [], SegmentStore.append
    monkeypatch.setattr(SegmentStore, "append", lambda s, r: (append(s, r), stored.append(r.get("raw")))[0])

    async def later(ws):
        while json.dumps(last) not in stored:  # 先收到一段可证明连续的盘口再断开
            await asyncio.sleep(0.01)
        await ws.close(*close) if close else ws.transport.abort()

    def leave(ws, cid):
        ws.closer = asyncio.ensure_future(later(ws))

    rows, _ = run_against(tmp_path, lambda cid: [{**ACK, "id": cid}, snapshot(1, M1), snapshot(2, M2), last], max_connections=1, others=leave)
    (shut,) = [r for r in rows if r["kind"] == "ws_close"]
    assert (shut["reason"], shut.get("close_text")) == kept
    start, end = rows[0]["received_at_ns"], shut["received_at_ns"] + 10**9
    out = rebuild(rows, [M1, M2], start, end)[0]
    for m in (M1, M2):
        spans = [s for s in out if s["market"] == m]
        proved = next(r["received_at_ns"] for r in rows if r.get("raw") == json.dumps(last))
        assert [s["end_ns"] for s in spans if s["state"] == "valid"] == [proved]
        assert (spans[-1]["state"], spans[-1]["cause"], spans[-1]["start_ns"], spans[-1]["end_ns"]) == ("gap", "connection_closed", proved, end)
    assert out == rebuild([{k: v for k, v in r.items() if k != "close_text"} for r in rows], [M1, M2], start, end)[0]


def test_g1_06_other_channel_error_only_degrades(tmp_path):
    rows, n = run_against(tmp_path, lambda cid: [{**ACK, "id": cid}, snapshot(1, M1), snapshot(2, M2)], max_connections=1, others=closing(True))
    degraded = {r["channel"]: r["reason"] for r in rows if r["kind"] == "ws_event"}
    assert degraded == {"trade": "rejected_10", "market_lifecycle_v2": "rejected_10"} and reasons(rows) == ["closed_1000"]


def test_g1_41_partial_degradation_is_visible_retried_and_recovers(tmp_path, capsys):
    """同一连接上 M1 正常、M2 长时无快照后恢复，成交频道先被拒后接受：不重连，M2 的缺口如实保留。"""
    asked = {"trade": 0, "M2": 0}

    async def go():
        async def handler(ws):
            seq = 0
            async for text in ws:
                c = json.loads(text)
                p = c["params"]
                if c["cmd"] == "subscribe" and p["channels"] == ["trade"]:
                    asked["trade"] += 1
                    ok = asked["trade"] > 2
                    await ws.send(json.dumps({"id": c["id"], "type": "subscribed", "msg": {"channel": "trade", "sid": 7}} if ok else {"id": c["id"], "type": "error", "msg": {"code": 10}}))
                elif c["cmd"] == "subscribe":
                    book = p["channels"] == ["orderbook_delta"]
                    await ws.send(json.dumps({"id": c["id"], "type": "subscribed", "msg": {"channel": p["channels"][0], "sid": 1 if book else 9}}))
                    if book:
                        seq += 1
                        await ws.send(json.dumps(snapshot(seq, M1)))
                elif M2 in p["market_tickers"]:
                    asked["M2"] += 1
                    if asked["M2"] > 4:
                        seq += 1
                        await ws.send(json.dumps(snapshot(seq, M2)))

        async with serve(handler, "127.0.0.1", 0) as srv:
            s, r = recorder(tmp_path, srv.sockets[0].getsockname()[1], snapshot_timeout_s=0.05, degraded_retry_s=0.05)
            task = asyncio.ensure_future(r.run())
            async with asyncio.timeout(8):
                while asked["trade"] < 3 or r._down or asked["M2"] < 5 or r.state.markets[M2].book is None:
                    await asyncio.sleep(0.01)
                await asyncio.sleep(0.1)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            s.close()

    asyncio.run(go())
    rows = list(SegmentReader(tmp_path).records())
    assert sum(r["kind"] == "ws_open" for r in rows) == 1
    events = [r["event"] for r in rows if r["kind"] == "ws_event"]
    assert sorted(set(events)) == ["channel_degraded", "channel_recovered", "snapshot_abandoned", "snapshot_recovered"] and events.count("snapshot_recovered") == events.count("channel_recovered") == 1
    alerts = [json.loads(x) for x in capsys.readouterr().err.splitlines() if x.startswith("{")]
    assert sorted(x["alert"] for x in alerts) == ["channel_degraded", "channel_recovered", "markets_degraded", "snapshot_recovered"]
    assert [M2 in x["reason"] and M1 not in x["reason"] for x in alerts if x["alert"] == "markets_degraded"] == [True]
    first = next(r["received_at_ns"] for r in rows if "orderbook_snapshot" in r.get("raw", "") and M2 in r["raw"])
    out, _ = rebuild(rows, [M1, M2], rows[0]["received_at_ns"], rows[-1]["received_at_ns"])
    assert not any(r["state"] == "valid" and r["start_ns"] < first for r in out if r["market"] == M2)


def test_backoff_is_capped_without_huge_powers(tmp_path):
    s, r = recorder(tmp_path, 1, max_delay_s=2.0)
    with s:
        assert 1.0 <= r._backoff(10**9) <= 2.0


OK = {"type": "ok", "seq": 1}
LISTED = [{"channel": "orderbook_delta", "sid": 1}, {"channel": "trade", "sid": 7}]


@pytest.mark.parametrize("reply,listed,recovers", [
    (lambda i: {**OK, "id": i, "sid": 7}, None, True),
    (lambda i: {"type": "ok", "id": i}, LISTED, True),
    (lambda i: {"type": "error", "id": i, "msg": {"code": 6}}, LISTED, True),
    (lambda i: {**OK, "id": i, "sid": [7]}, LISTED, True),
    (lambda i: {"type": "ok", "id": i}, LISTED[:1], False),
    (lambda i: {"type": "ok", "id": i}, [{"channel": "trade", "sid": True}, {"channel": ["trade"], "sid": 7}, "x"], False),
    (lambda i: {"type": "ok", "id": i}, {"channel": "trade"}, False),
    (lambda i: {**OK, "id": i, "sid": 1}, LISTED[:1], False),
    (lambda i: {**OK, "id": 999, "sid": 7}, LISTED, False),
    (lambda i: {**OK, "id": [i], "sid": 7}, LISTED, False),
    (lambda i: {"type": "subscribed", "id": i, "msg": {"channel": "trade", "sid": [7]}}, LISTED, False),
    (lambda i: {"type": "subscribed", "id": i, "msg": {"channel": "trade", "sid": 1}}, LISTED, False),
], ids=["ok带标识", "ok无标识而已列出", "旧错误码而已列出", "坏标识而已列出", "未列出", "列表不合格", "列表不是数组", "标识是盘口的", "错ID", "坏ID", "确认坏标识", "确认用盘口标识"])  # fmt: skip
def test_g1_41_lost_first_acknowledgement(tmp_path, capsys, reply, listed, recovers):
    """首次确认丢失而服务端已订阅。能判明才恢复，恰好报一次；判不明就保持降级继续重试。盘口始终是同一条连接。"""
    tries, lists = [], []

    async def go():
        async def handler(ws):
            async for text in ws:
                c = json.loads(text)
                if c["cmd"] == "list_subscriptions":
                    lists.append(c["id"])
                    await ws.send(json.dumps({"id": c["id"], "type": "ok", "msg": listed}))
                elif c["cmd"] == "subscribe" and c["params"]["channels"] == ["trade"]:
                    tries.append(c["id"])
                    if len(tries) > 1:
                        for _ in range(2):  # 同一回应送达两次
                            await ws.send(json.dumps(reply(c["id"])))
                elif c["cmd"] == "subscribe":
                    book = c["params"]["channels"] == ["orderbook_delta"]
                    await ws.send(json.dumps({"id": c["id"], "type": "subscribed", "msg": {"channel": c["params"]["channels"][0], "sid": 1 if book else 9}}))
                    if book:
                        await ws.send(json.dumps(snapshot(1, M1)))
                        await ws.send(json.dumps(snapshot(2, M2)))

        async with serve(handler, "127.0.0.1", 0) as srv:
            s, r = recorder(tmp_path, srv.sockets[0].getsockname()[1], ack_timeout_s=0.05, degraded_retry_s=0.02)
            task = asyncio.ensure_future(r.run())
            async with asyncio.timeout(8):
                while len(tries) < (2 if recovers else 4) or recovers and r._down:
                    await asyncio.sleep(0.01)
                await asyncio.sleep(0.15)
            assert bool(r._down) is not recovers
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            s.close()

    asyncio.run(go())
    rows = list(SegmentReader(tmp_path).records())
    events = [r["event"] for r in rows if r["kind"] == "ws_event" and r["event"].startswith("channel_")]
    assert sum(r["kind"] == "ws_open" for r in rows) == 1 and events.count("channel_recovered") == recovers and events[0] == "channel_degraded"
    alerts = [json.loads(x)["alert"] for x in capsys.readouterr().err.splitlines() if x.startswith("{")]
    assert alerts == ["channel_degraded"] + ["channel_recovered"] * recovers
    out, _ = rebuild(rows, [M1, M2], rows[0]["received_at_ns"], rows[-1]["received_at_ns"])
    if '"seq": 1, "id"' in json.dumps(reply(1)) and '"sid": 1' in json.dumps(reply(1)):
        return  # 这条回应自称占用盘口的 1 号序号，与快照冲突，盘口理应失效重取
    assert {s["cause"] for s in out} <= {None, "not_connected", "awaiting_snapshot", "connection_closed"} and any(s["state"] == "valid" for s in out)


def test_trd_136_01_trades_on_both_sides_of_a_degraded_channel_are_never_joined(tmp_path):
    """确认丢失而服务端已在推送：频道降级后以同一标识恢复，序号恰好相接。由采集器录到建表，证明不得跨过降级。"""
    from kqr.book.build import write_books
    from kqr.book.store import BookStore

    now, tries = time.time_ns() // 10**6, []
    trade = lambda seq, ago: json.dumps({"type": "trade", "sid": 7, "seq": seq, "msg": {  # noqa: E731
        "trade_id": f"t{seq}", "market_ticker": M1, "yes_price_dollars": "0.4000", "count_fp": "1.00", "taker_outcome_side": "yes", "ts_ms": now - ago * 1000}})  # fmt: skip

    async def go():
        done = asyncio.Event()

        async def handler(ws):
            async for text in ws:
                c = json.loads(text)
                if c["cmd"] != "subscribe":
                    continue
                channel = c["params"]["channels"][0]
                if channel != "trade":
                    await ws.send(json.dumps({"id": c["id"], "type": "subscribed", "msg": {"channel": channel, "sid": 1 if channel == "orderbook_delta" else 9}}))
                    if channel == "orderbook_delta":
                        await ws.send(json.dumps(snapshot(1, M1)))
                        await ws.send(json.dumps(snapshot(2, M2)))
                    continue
                tries.append(c["id"])
                if len(tries) == 1:
                    for seq, ago in ((1, 90), (2, 80), (3, 70)):
                        await ws.send(trade(seq, ago))
                elif len(tries) == 2:
                    await ws.send(json.dumps({"id": c["id"], "type": "ok", "sid": 7}))
                    for seq, ago in ((4, 60), (5, 50)):
                        await ws.send(trade(seq, ago))
                    done.set()

        async with serve(handler, "127.0.0.1", 0) as srv:
            s, r = recorder(tmp_path / "m", srv.sockets[0].getsockname()[1], ack_timeout_s=0.5, degraded_retry_s=0.02)
            task = asyncio.ensure_future(r.run())
            async with asyncio.timeout(8):
                await done.wait()
            await asyncio.sleep(0.15)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            s.close()

    asyncio.run(go())
    rows = list(SegmentReader(tmp_path / "m").records())
    at = {json.loads(r["raw"])["seq"]: r["received_at_ns"] + 1000 for r in rows if r["kind"] == "ws_frame" and '"trade"' in r["raw"] and '"yes_price' in r["raw"]}
    (down,), (up,) = ([r["received_at_ns"] for r in rows if r.get("event") == e] for e in ("channel_degraded", "channel_recovered"))
    assert at[3] < down < up < at[4]
    write_books(rows, tmp_path / "books")
    books = BookStore(tmp_path / "books")
    ask = lambda ns: books.trade_coverage_as_of(M1, ns)  # noqa: E731
    ends = lambda a: tuple((x // 10**6 - now) // 1000 for x in (a.value.since_ns, a.value.proved_ns))  # noqa: E731
    assert ends(ask(at[3])) == (-89, -71)  # 降级之前的答案不变
    assert ask(down + 1000).detail == "channel_degraded" and not ask(at[4]).ok
    assert ends(ask(at[5])) == (-59, -51)


@pytest.mark.parametrize("late", ["same", "other"])
@pytest.mark.parametrize("sid", [9, 1])
def test_a_frame_older_than_the_cache_is_not_trusted(monkeypatch, sid, late):
    """在线缓存只留最近的键。已经忘记的旧键再次出现时无从核对，不论内容是否相同，都不得证明收盘，也不得推进盘口。"""
    monkeypatch.setattr(continuity, "SEEN_LIMIT", 4)
    tape = healthy()  # 盘口订阅为 1，序号 1 至 3
    for s in range(1, 9):
        tape.frame(4, life(s, "metadata_updated")) if sid == 9 else tape.delta(4, 2 + s, M2)
    live = Continuity([M1, M2], 0)
    for r in tape.rows:
        live.feed(r)
    assert len(live.seen) == 4 and not live.quarantine
    before = len(tape.rows)
    tape.frame(5, life(1, "metadata_updated" if late == "same" else "determined", sid=sid))
    for r in tape.rows[before:]:
        live.feed(r)
    assert [q["reason"] for q in live.quarantine] == ["sequence_conflict"] and not live.markets[M1].determined_by
    assert (live.markets[M1].book is None) == (sid == 1)


def test_a_determination_outlives_the_cache_and_can_still_be_contradicted(monkeypatch):
    monkeypatch.setattr(continuity, "SEEN_LIMIT", 4)
    tape = healthy()
    tape.frame(4, life(1))
    for s in range(2, 12):
        tape.frame(5, life(s, "metadata_updated"))
    tape.frame(6, life(1))  # 逐字重送，不起作用
    live = Continuity([M1, M2], 0)
    for r in tape.rows:
        live.feed(r)
    assert live.markets[M1].determined_by and not live.quarantine
    before = len(tape.rows)
    tape.frame(7, life(1, "metadata_updated"))
    for r in tape.rows[before:]:
        live.feed(r)
    assert not live.markets[M1].determined_by and live.markets[M1].uncertain and len(live.quarantine) == 1


def test_the_same_snapshot_again_is_ignored_while_remembered_and_unusable_afterwards(monkeypatch):
    """盘口快照逐字重送：还记得时忽略，忘记后保守失效，新快照后恢复。离线认得全部的帧，两次都不受影响。"""
    monkeypatch.setattr(continuity, "SEEN_LIMIT", 4)
    tape = healthy()
    first = json.loads(tape.rows[2]["raw"])
    assert first["type"] == "orderbook_snapshot" and first["seq"] == 1
    live, fed = Continuity([M1, M2], 0), 0

    def feed():
        nonlocal fed
        for r in tape.rows[fed:]:
            live.feed(r)
        fed = len(tape.rows)

    tape.frame(3, first)
    feed()
    assert not live.quarantine and live.markets[M1].book is not None and not live.need_snapshot
    for s in range(3, 11):
        tape.delta(4, s, M2)
    feed()
    clean = list(tape.rows)
    tape.frame(5, first)
    feed()
    assert [q["reason"] for q in live.quarantine] == ["sequence_conflict"] and live.need_snapshot
    assert all(m.book is None for m in live.markets.values())
    after = [lambda t: t.snap(6, 11, M1), lambda t: t.snap(6, 12, M2), lambda t: t.delta(9, 13, M1)]
    for step in after:
        step(tape)
    feed()
    assert all(m.book is not None for m in live.markets.values())
    plain = Tape()
    plain.rows = clean
    for step in after:
        step(plain)
    assert spans_of(tape.rows, 9)[0] == spans_of(plain.rows, 9)[0] == [("valid", 0, 9, None)]


def test_a_storm_of_forgotten_frames_leaves_bounded_state(monkeypatch):
    """同一批已忘记的旧帧反复重送，夹着新快照：不推进簿，不伪造收盘，常驻的留痕不随次数增长。"""
    for name, n in {"SEEN_LIMIT": 50, "DIFFERENCE_LIMIT": 20, "SPAN_LIMIT": 20, "EVIDENCE_LIMIT": 4}.items():
        monkeypatch.setattr(continuity, name, n)
    tape = healthy()
    for s in range(3, 103):
        tape.delta(1, s, M2)
    old = [json.loads(r["raw"]) for r in tape.rows[2:12]]
    live, seq = Continuity([M1, M2], 0), 102
    for r in tape.rows:
        live.feed(r)
    sizes = []
    for n in range(200):
        tape = Tape()
        for msg in old:
            tape.frame(2 + n, msg)
        tape.frame(2 + n, life(1, sid=1))  # 占用旧键的假判定
        for r in tape.rows:
            live.feed(r)
        assert all(m.book is None and not m.closed and not m.determined_by for m in live.markets.values()) and live.last_seq == seq
        tape = Tape()
        for m in (M1, M2):
            seq += 1
            tape.snap(2 + n, seq, m)
        seq += 1
        tape.delta(2.5 + n, seq, M1)
        for r in tape.rows:
            live.feed(r)
        assert all(m.book is not None for m in live.markets.values())
        sizes.append([len(live.quarantine), len(live.seen), len(live.kept), len(live.forgotten), *(len(m.spans) for m in live.markets.values())])
    assert max(map(max, sizes)) <= 50 and sizes[-1][0] == 20
    spans = [r for r in live.finish(300 * 10**9) if r["market"] == M1]
    assert spans[0]["cause"] == "history_not_kept" and spans[0]["start_ns"] == 0 and all(a["end_ns"] == b["start_ns"] for a, b in zip(spans, spans[1:]))


def test_repeated_determinations_and_strange_subscriptions_are_bounded(monkeypatch):
    for name, n in {"SEEN_LIMIT": 20, "EVIDENCE_LIMIT": 4, "SID_LIMIT": 8}.items():
        monkeypatch.setattr(continuity, name, n)
    tape = healthy()
    for s in range(1, 200):
        tape.frame(1, life(s))
    live = Continuity([M1, M2], 0)
    for r in tape.rows:
        live.feed(r)
    assert len(live.markets[M1].determined_by) == 4 and len(live.kept) == 4 and not live.need_reconnect
    tape = Tape()
    for s in range(1, 5):
        tape.frame(2, life(s, "metadata_updated"))  # 记下的逐一被矛盾
    for r in tape.rows:
        live.feed(r)
    assert not live.kept and live.markets[M1].uncertain
    for sid in range(100, 140):
        tape = Tape()
        tape.frame(3, life(1, "metadata_updated", sid=sid))
        live.feed(tape.rows[0])
    assert live.need_reconnect
    tape = Tape()
    tape.open(4, "c2")
    for r in tape.rows:
        live.feed(r)
    assert not live.need_reconnect and not live.forgotten and not live.kept


def test_a_long_lived_connection_keeps_a_small_cache():
    """各路各有一份缓存，整天不断的连接都会写满，数十路同录时合计占用由此决定。"""
    live = Continuity([M1, M2], 0)
    for r in healthy().rows:
        live.feed(r)
    tracemalloc.start()
    try:
        for seq in range(3, 50_000):
            tape = Tape()
            tape.delta(4, seq, M1)
            live.feed(tape.rows[0])
        held = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()
    assert live.last_seq == 49_999 and held < 12e6
