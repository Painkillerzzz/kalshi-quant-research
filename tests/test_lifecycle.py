"""全市场的生命周期消息只收一份，判定转给各路盘口。"""

import asyncio
import json

import pytest
from test_auth import Exchange, keys, live_run, plenty_of_space, until  # noqa: F401
from websockets.asyncio.server import serve

from kqr.book.rebuild import book_rows, timeline
from kqr.build import build
from kqr.core.canonical import sha256
from kqr.ingest.segments import SegmentReader, SegmentStore
from kqr.ingest.ws import LifecycleFeed
from kqr.standard.quality import quality_report
from kqr.standard.relay import LIFECYCLE, Determinations

FAST = {"flush_interval_s": 0.02, "base_delay_s": 0.01}
M, N = "SYNB-1-T", "SYNB-2-T"


def life(market, seq, event="determined", sid=2):
    return json.dumps({"type": LIFECYCLE, "sid": sid, "seq": seq, "msg": {"market_ticker": market, "event_type": event}})


def empty(market, seq):
    return json.dumps({"type": "orderbook_snapshot", "sid": 1, "seq": seq, "msg": {"market_ticker": market}})


def of(root, kind, event=None):
    return [r for r in SegmentReader(root).records() if r["kind"] == kind and (event is None or r.get("event") == event)]


def closed(live, market):
    return [r.state.markets[market].closed for r in live._recorders.values() if market in r.state.markets]


def test_every_lane_learns_of_a_determination_from_one_copy_of_the_stream(tmp_path, keys):  # noqa: F811
    """两个事件、各两路：全市场消息只订两份；判定之后清空的盘口在每一路都记为收盘，离线重算相同，且不把这两条连接当作来历不明。"""
    ex = Exchange()
    ex.list(("SYNB-1", [M], -60, 600), ("SYNB-2", [N], -60, 600))

    async def steps(live):
        await until(lambda: len(ex.feeds) == 2 and sum(r.covers(m) for r in live._recorders.values() for m in (M, N)) == 4)
        for ws in ex.feeds:
            for seq in range(1, 200):
                await ws.send(life(f"OTHER-{seq}", seq))
            await ws.send(life(M, 200))
        await until(lambda: all(len(r.state.markets[M].determined_by) == 2 for r in live._recorders.values() if M in r.state.markets))
        for ws in ex.books:
            await ws.send(empty(M, 10**6))  # 断号与空快照同时到：断号只使此前失效
        await until(lambda: closed(live, M) == [True, True])
        assert closed(live, N) == [False, False]

    root = live_run(tmp_path, keys, ex, steps)
    assert sum(c["cmd"] == "subscribe" and c["params"]["channels"] == [LIFECYCLE] for c in ex.commands) == 2
    told = of(root, "ws_event", "lifecycle_relayed")
    assert len(told) == 4 and {r["market_ticker"] for r in told} == {M}  # 两份、两路；别的市场只留原帧
    sources = {(r["connection_instance_id"], r["ingest_seq"]): r for r in of(root, "ws_frame")}
    for r in told:
        frame = sources[r["origin"]["connection_instance_id"], r["origin"]["ingest_seq"]]
        assert json.loads(frame["raw"])["msg"]["market_ticker"] == M and frame["received_at_ns"] <= r["received_at_ns"]
    rows = list(SegmentReader(root).records())
    start, end = rows[0]["received_at_ns"], rows[-1]["received_at_ns"] + 1
    plan = {"start_ns": start, "end_ns": end, "markets": {M: [[start, end]]}}
    spans = quality_report(rows, plan)["markets"][M]["intervals"]
    assert (spans[-1]["state"], spans[-1]["cause"]) == ("not_open", "book_closed")
    assert build(root, plan, jobs=1) == build(root, plan, jobs=3)
    tables = list(book_rows(timeline(rows, [])))
    assert [(r["state"], r["cause"]) for t, r in tables if t == "book_states" and r["market"] == M and r["state"] == "not_open"] == [("not_open", "book_closed")] * 2
    assert not [r for t, r in tables if t == "quarantine" and r["reason"] == "unknown_connection"]


def test_notes_wait_for_a_connection_and_reach_lanes_opened_later(tmp_path, keys):  # noqa: F811
    """判定到达时盘口断开，重连后补记在新连接名下；其后才开的一路也能得知。"""
    ex, down = Exchange(), []
    ex.list(("SYNB-1", [M], -60, 600))
    quotes = ex.quotes

    async def steps(live):
        await until(lambda: len(ex.feeds) == 1 and [r.covers(M) for r in live._recorders.values()] == [True])
        (lane,) = live._recorders.values()
        down.append(1)
        await ex.books[0].close()
        await until(lambda: lane._connection is None)
        await ex.feeds[0].send(life(M, 1))
        await until(lambda: live._notes)
        assert not lane.state.markets[M].determined_by
        down.clear()
        await until(lambda: lane.state.markets[M].determined_by)
        live.lanes["SYNB-1#a"][2].cancel()
        await until(lambda: [r for r in live._recorders.values() if r is not lane and r.state.markets[M].determined_by])

    ex.refuse = lambda n: 503 if down else None
    ex.quotes = quotes
    root = live_run(tmp_path, keys, ex, steps, copies=1)
    opens, told = of(root, "ws_open"), of(root, "ws_event", "lifecycle_relayed")
    assert [r["connection_instance_id"] for r in told] == [r["connection_instance_id"] for r in opens[1:]] and len(opens) == 3


CREATED = json.dumps({"type": "event_lifecycle", "sid": 2, "seq": 1, "msg": {"event_ticker": "SYNB-1"}})


@pytest.mark.parametrize(
    ("frames", "states", "ends"),
    [
        ([life(M, 1), life(M, 1)], ["said"], True),
        ([life(M, 1), life("OTHER", 1)], ["said", "withdrawn"], False),
        ([life(M, 1), CREATED], ["said", "withdrawn"], False),
        ([CREATED, life(M, 1)], ["withdrawn"], False),
    ],
    ids=["原样重送", "另一市场的判定", "另一类消息在后", "另一类消息在前"],
)
def test_contradicted_determinations_are_withdrawn(tmp_path, keys, frames, states, ends):  # noqa: F811
    ex = Exchange()
    ex.list(("SYNB-1", [M], -60, 600))

    async def steps(live):
        await until(lambda: len(ex.feeds) == 1 and [r.covers(M) for r in live._recorders.values()] == [True])
        (lane,) = live._recorders.values()
        await ex.feeds[0].send(frames[0])
        await ex.books[0].send(empty(M, 2))
        if states[0] == "said":
            await until(lambda: closed(live, M) == [True])
        await ex.feeds[0].send(frames[1])
        await ex.feeds[0].send(life("LAST", 2))
        # 只等两条都已读到：撤回后录制端会重取快照，空簿的状态可能转瞬即逝
        await until(lambda: all(any(raw == r.get("raw") for r in seen) for raw in (life("LAST", 2), empty(M, 2))))
        assert lane.state.markets[M].closed == ends

    seen, append = [], SegmentStore.append
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(SegmentStore, "append", lambda s, r: (seen.append(r), append(s, r))[1])
        root = live_run(tmp_path, keys, ex, steps, copies=1)
    assert [r["state"] for r in of(root, "ws_event", "lifecycle_relayed")] == states


def test_an_old_key_never_regains_the_right_to_testify():
    """判定之后再过多少帧都认得出矛盾；记不得前一帧的旧键不能作证。"""
    facts = Determinations(keep=lambda m: m != "OTHER")

    def read(raw, n):
        return facts.read({"connection_instance_id": "f", "raw_sha256": sha256(raw), "ingest_seq": n}, json.loads(raw))

    assert read(life(M, 1), 1) == [("said", M)] and read(life("OTHER", 2), 2) == []
    for n in range(3, 250_000):
        facts.read({"connection_instance_id": "f", "raw_sha256": "", "ingest_seq": n}, {"type": "event_lifecycle", "sid": 2, "seq": n, "msg": {}})
    about = {"market_ticker": M, "origin": {"connection_instance_id": "f", "sid": 2, "seq": 1, "ingest_seq": 1}}
    assert read(life(M, 1), 250_001) == [] and facts.proves(about)
    assert read(life(N, 2), 250_002) == [("withdrawn", N)]  # 前一帧没有人关心，没有记住
    assert read(life(N, 1), 250_003) == [("withdrawn", M), ("withdrawn", N)] and not facts.proves(about)
    assert read(life(M, 1), 250_004) == [] and not facts.proves(about)
    assert len(facts._kept) == 1


# ---- 重建不以转记为证 ----


class Tape:
    def __init__(self):
        self.rows = []

    def add(self, t, kind, conn, **x):
        self.rows.append({"kind": kind, "source": "kalshi_ws", "connection_instance_id": conn, "received_at_ns": t * 10**9, **x})
        return len(self.rows) - 1  # 采集序号

    def frame(self, t, conn, raw):
        return self.add(t, "ws_frame", conn, raw=raw)

    def relay(self, t, at, state="said", conn="c1", market=M, **origin):
        self.add(t, "ws_event", conn, event="lifecycle_relayed", market_ticker=market, state=state, origin={"connection_instance_id": "f1", "sid": 2, "seq": 7, "ingest_seq": at, **origin})


def book(t, seq, levels):
    return json.dumps({"type": "orderbook_snapshot", "sid": 1, "seq": seq, "msg": {"market_ticker": M, "yes_dollars_fp": levels}})


def started():
    tape = Tape()
    for f in ("f1", "f2"):
        tape.add(0, "feed_open", f, subscription={"channels": [LIFECYCLE]}, subscription_id=f"lifecycle#{f}")
    for c in ("c1", "c2"):
        tape.add(0, "ws_open", c, subscription={"market_tickers": [M], "use_yes_price": True}, subscription_id=c)
        tape.frame(0, c, json.dumps({"type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": 1}}))
        tape.frame(1, c, book(1, 1, [["0.4000", "1.00"]]))
    return tape


def rebuilt(root, tape, *, damage=None, every=3):
    """写成多段，重建出报告与“当时的盘口状态”。1 与 3 进程须一致。"""
    with SegmentStore(root, environment="synthetic") as s:
        for i, r in enumerate(tape.rows):
            assert s.append(r)["ingest_seq"] == i
            if i % every == every - 1:
                s.seal()
    reader = SegmentReader(root)
    rows = list(reader.records())
    plan = {"start_ns": 10**9, "end_ns": 20 * 10**9, "markets": {M: [[10**9, 20 * 10**9]]}}
    if damage is not None:
        rows = [r for r in rows if not r["raw_ref"].startswith(reader.segments[damage // every])]
    else:
        assert build(root, plan, jobs=1) == build(root, plan, jobs=3)
    report = quality_report(rows, plan)
    return report, list(book_rows(timeline(rows, []))), rows


def last_states(tables):
    return {r["lane"][:2]: (r["state"], r["cause"]) for t, r in tables if t == "book_states"}


OPEN, SHUT = {("gap", "close_unproven")}, {("not_open", "book_closed")}


def faulty(how):
    """c1、c2 都依第 5 秒的转记与第 6 秒的空簿记为收盘；原帧或转记各有一处毛病。"""
    tape, other = started(), json.dumps({"type": "event_lifecycle", "sid": 2, "seq": 7, "msg": {"event_ticker": "SYNB-1"}})
    if how == "矛盾在前":
        tape.frame(3, "f1", other)
    later = how == "晚于转记"
    raw = {"不是判定": life(M, 7, "created"), "另一市场": life(N, 7)}.get(how, life(M, 7))
    at = len(tape.rows) + 2 if later else tape.frame(4, "f1", raw)
    for c in ("c1", "c2"):
        tape.relay(5, 10**6 if how == "不存在" else at, conn=c, **({"seq": 8} if how == "序号不符" else {}))
    if later:
        assert tape.frame(5, "f1", raw) == at
    for c in ("c1", "c2"):
        tape.frame(6, c, book(6, 2, []))
    if how == "矛盾在后":  # 写下撤回之前中断
        tape.frame(8, "f1", other)
    return tape, at


@pytest.mark.parametrize(
    ("how", "reason"),
    [("矛盾在后", "origin_conflict"), ("矛盾在前", "origin_conflict"), ("不存在", "origin_missing"), ("晚于转记", "origin_missing"), ("不是判定", "origin_missing"), ("另一市场", "origin_mismatch"), ("序号不符", "origin_mismatch"), ("所在段损坏", "origin_missing")],
)
@pytest.mark.parametrize("backup", [False, True], ids=["没有另一份", "另一份有效"])
def test_a_relay_alone_does_not_prove_a_close(tmp_path, how, reason, backup):
    tape, at = faulty(how)
    if backup:
        proof = tape.frame(9, "f2", life(M, 3))
        for c in ("c1", "c2"):
            tape.relay(9, proof, conn=c, connection_instance_id="f2", seq=3)
            tape.frame(10, c, book(10, 3, []))
    report, tables, rows = rebuilt(tmp_path, tape, damage=at if how == "所在段损坏" else None, every=1)
    spans = report["markets"][M]["intervals"]
    shut = [(s["start_ns"] // 10**9, s["cause"]) for s in spans if s["state"] == "not_open"]
    assert shut == ([(9, "book_closed")] if backup else [])
    assert set(last_states(tables).values()) == (SHUT if backup else OPEN)
    bad = report["unproven_relays"]
    assert set(bad.values()) == {reason} and len(bad) == 2
    why = {r["reason"] for t, r in tables if t == "quarantine"}
    assert why == {"矛盾在后": {"sequence_conflict"}, "矛盾在前": {"sequence_conflict", "relay_unproven"}}.get(how, {"relay_unproven"})


def test_the_view_at_the_time_is_not_rewritten_by_a_later_contradiction(tmp_path):
    """第 8 秒才出现矛盾：此前“当时的盘口”仍是收盘，从第 8 秒起撤销；事后认证则自始不认。"""
    tape, _ = faulty("矛盾在后")
    _, tables, rows = rebuilt(tmp_path / "d", tape)
    early = list(book_rows(timeline(rows[:-1], [])))
    assert tables[: len(early)] == early and set(last_states(early).values()) == SHUT
    assert {(r["state"], r["cause"], r["available_at_ns"] // 10**9) for t, r in tables[len(early) :] if t == "book_states"} == {("gap", "close_unproven", 8)}


def test_a_sound_relay_and_recordings_without_relays_report_nothing(tmp_path):
    tape = started()
    at = tape.frame(4, "f1", life(M, 7))
    for c in ("c1", "c2"):
        tape.relay(5, at, conn=c)
        tape.frame(6, c, book(6, 2, []))
    report, tables, _ = rebuilt(tmp_path / "a", tape)
    assert "unproven_relays" not in report and set(last_states(tables).values()) == SHUT and not [r for t, r in tables if t == "quarantine"]
    old = started()
    for c in ("c1", "c2"):  # 各路自己收到判定，没有转记
        old.frame(4, c, life(M, 7))
        old.frame(6, c, book(6, 2, []))
    report, tables, _ = rebuilt(tmp_path / "b", old)
    assert "unproven_relays" not in report and set(last_states(tables).values()) == SHUT


GONE = object()
BAD_KEYS = [(part, value) for part in ("sid", "seq") for value in (GONE, None, 0, -1, True, "7")]


def unnumbered(part, value, event="determined"):
    msg = {**json.loads(life(M, 7, event)), part: value}
    return json.dumps({k: v for k, v in msg.items() if v is not GONE})


@pytest.mark.parametrize("backup", [False, True], ids=["没有另一份", "另一份有效"])
@pytest.mark.parametrize("route", ["转记", "各路直收"])
@pytest.mark.parametrize("event", ["determined", "settled"])
@pytest.mark.parametrize(("part", "value"), BAD_KEYS, ids=lambda x: "缺" if x is GONE else repr(x))
def test_g1_life_151_03_a_determination_without_a_valid_key_never_proves_a_close(tmp_path, part, value, event, route, backup):
    """两路都已收到空簿。转记与原帧一起缺键也不算；之后另一份有效的判定只从获知时起生效。"""
    tape, raw = started(), unnumbered(part, value, event)
    if route == "转记":
        at, told = tape.frame(4, "f1", raw), value if type(value) is int else None
        for c in ("c1", "c2"):
            tape.relay(5, at, conn=c, **{part: told})
    else:
        for c in ("c1", "c2"):
            tape.frame(5, c, raw)
    for c in ("c1", "c2"):
        tape.frame(6, c, book(6, 2, []))
    before = len(tape.rows)
    if backup:
        proof = tape.frame(9, "f2", life(M, 3))
        for c in ("c1", "c2"):
            tape.relay(9, proof, conn=c, connection_instance_id="f2", seq=3)
    report, tables, rows = rebuilt(tmp_path, tape)
    shut = [(s["start_ns"] // 10**9, s["cause"]) for s in report["markets"][M]["intervals"] if s["state"] == "not_open"]
    assert shut == ([(9, "book_closed")] if backup else [])
    assert set(last_states(tables).values()) == (SHUT if backup else OPEN)
    early = list(book_rows(timeline(rows[:before], [])))
    assert tables[: len(early)] == early and set(last_states(early).values()) == OPEN
    assert set(report.get("unproven_relays", {}).values()) == ({"origin_unnumbered"} if route == "转记" else set())
    why = [r["reason"] for t, r in tables if t == "quarantine"]
    plain = value in (GONE, None) or type(value) is int
    assert sorted(why) == (["relay_unproven"] * 2 + ["unnumbered_determination"] if route == "转记" else ["unnumbered_determination" if plain else "unreadable_frame"] * 2)


@pytest.mark.parametrize("first", ["有效在前", "缺键在前"])
def test_g1_life_151_03_a_bad_frame_does_not_void_a_valid_determination(tmp_path, first):
    tape = started()
    steps = [life(M, 7), unnumbered("seq", GONE)]
    for raw in steps if first == "有效在前" else steps[::-1]:
        for c in ("c1", "c2"):
            tape.frame(5, c, raw)
    for c in ("c1", "c2"):
        tape.frame(6, c, book(6, 2, []))
    report, tables, _ = rebuilt(tmp_path, tape)
    assert report["markets"][M]["intervals"][-1]["cause"] == "book_closed" and set(last_states(tables).values()) == SHUT


@pytest.mark.parametrize(("part", "value"), [*BAD_KEYS, ("sid", [1])], ids=lambda x: "缺" if x is GONE else repr(x))
def test_g1_life_151_03_the_recorder_never_vouches_for_an_unnumbered_determination(tmp_path, keys, part, value):  # noqa: F811
    """录制端记为 withdrawn，盘口不记收盘；随后有效的判定照常生效。"""
    ex = Exchange()
    ex.list(("SYNB-1", [M], -60, 600))

    async def steps(live):
        await until(lambda: len(ex.feeds) == 1 and [r.covers(M) for r in live._recorders.values()] == [True])
        (lane,) = live._recorders.values()
        await ex.books[0].send(empty(M, 2))  # 接着首份快照的序号，不引起重取
        await until(lambda: lane.state.markets[M].empty_since is not None)
        await ex.feeds[0].send(unnumbered(part, value))
        await until(lambda: lane.state.markets[M].uncertain)
        assert closed(live, M) == [False] and not lane.state.markets[M].determined_by
        await ex.feeds[0].send(life(M, 8))
        await until(lambda: closed(live, M) == [True])

    root = live_run(tmp_path, keys, ex, steps, copies=1)
    told = of(root, "ws_event", "lifecycle_relayed")
    assert [(r["state"], r["origin"]["sid"], r["origin"]["seq"]) for r in told] == [("withdrawn", None, None), ("said", 2, 8)]
    assert len(of(root, "ws_open")) == 1


@pytest.mark.parametrize("answer", ["拒绝", "不答", "断开"])
def test_a_failing_feed_leaves_the_books_alone(tmp_path, keys, answer, capsys):  # noqa: F811
    ex = Exchange()
    ex.list(("SYNB-1", [M], -60, 600))
    quotes, tries = ex.quotes, []

    class Odd:
        """只改全市场消息的回应，盘口照常。"""

        def __init__(self, ws):
            self.ws = ws

        def __getattr__(self, name):
            return getattr(self.ws, name)

        async def __aiter__(self):
            async for text in self.ws:
                c = json.loads(text)
                if c["params"].get("channels") != [LIFECYCLE]:
                    yield text
                    continue
                tries.append(1)
                if answer == "拒绝":
                    await self.ws.send(json.dumps({"id": c["id"], "type": "error", "msg": {"code": 5, "msg": "x"}}))
                elif answer == "断开":
                    await self.ws.close()

    ex.quotes = lambda ws: quotes(Odd(ws))

    async def steps(live):
        live.options["ack_timeout_s"] = 0.1
        await until(lambda: len(tries) >= 3 and live._recorders and all(r.covers(M) for r in live._recorders.values()))

    root = live_run(tmp_path, keys, ex, steps, copies=1, retry_stopped_s=0.05)
    assert len(of(root, "ws_open")) == 1 and len(of(root, "feed_open")) >= 3


def test_the_reason_given_by_the_server_is_kept_for_the_feed(tmp_path):
    """全市场消息连接的关闭记为 feed_close，说明同样留存。"""

    async def session(ws):
        await ws.recv()
        await ws.close(1008, "WebSocket server delivery exceeded 15 seconds")

    async def go():
        async with serve(session, "127.0.0.1", 0) as srv:
            with SegmentStore(tmp_path, environment="synthetic") as s:
                await asyncio.wait_for(LifecycleFeed(s, tell=lambda note: None, port=srv.sockets[0].getsockname()[1], subscription_id="lifecycle#a", **FAST).run(max_connections=1), 5)

    asyncio.run(go())
    (shut,) = of(tmp_path, "feed_close")
    assert (shut["reason"], shut["close_text"]) == ("closed_1008", "WebSocket server delivery exceeded 15 seconds") and not of(tmp_path, "ws_close")


def test_a_pause_of_the_feed_is_recorded_until_everything_is_read(tmp_path):
    """待写内容过多时这条连接同样停读，起止记在它名下。"""

    async def session(ws):
        async for text in ws:
            c = json.loads(text)
            if c["cmd"] == "subscribe":
                await ws.send(json.dumps({"id": c["id"], "type": "subscribed", "msg": {"channel": LIFECYCLE, "sid": 2}}))
                await ws.send(life(M, 1))
            else:
                for seq in (2, 3):
                    await ws.send(life(M, seq))
                await ws.send(json.dumps({"id": c["id"], "type": "ok", "msg": []}))

    class Slow:
        """首帧之后报一次写满。"""

        def __init__(self, store):
            self._store, self.polls, self.held, self.released = store, 0, [], []

        def __getattr__(self, name):
            return getattr(self._store, name)

        @property
        def full(self):
            return bool(told) and not self.held

        @property
        def draining(self):
            self.polls += 1
            return self.polls < 3

        def hold(self, c):
            self.held.append(c)

        def release(self, c, *, resumed):
            self.released.append((c, resumed))

    told = []

    async def go(store):
        async with serve(session, "127.0.0.1", 0) as srv:
            feed = LifecycleFeed(store, tell=told.append, port=srv.sockets[0].getsockname()[1], subscription_id="lifecycle#a", **FAST)
            task = asyncio.create_task(feed.run())
            await until(lambda: store.released)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    with SegmentStore(tmp_path, environment="synthetic") as s:
        slow = Slow(s)
        asyncio.run(go(slow))
    rows = [(r["kind"], r.get("state") or (r.get("raw") and json.loads(r["raw"]).get("seq"))) for r in SegmentReader(tmp_path).records()]
    assert rows == [("feed_open", None), ("ws_frame", None), ("ws_frame", 1), ("feed_event", "started"), ("ws_frame", 2), ("ws_frame", 3), ("ws_frame", None), ("feed_event", "ended"), ("feed_close", None)]
    assert len(told) == 3 and slow.held == [slow.released[0][0]] and slow.released[0][1]
