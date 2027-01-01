"""全市场的生命周期消息只收一份，判定转给各路盘口。"""

import asyncio
import json

import pytest
from test_auth import Exchange, keys, live_run, plenty_of_space, until  # noqa: F401
from websockets.asyncio.server import serve

from kqr.book.rebuild import book_rows, timeline
from kqr.build import build
from kqr.ingest.segments import SegmentReader, SegmentStore
from kqr.ingest.ws import LIFECYCLE, LifecycleFeed
from kqr.standard.quality import quality_report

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


@pytest.mark.parametrize("second", ["原样重复", "内容不同"])
def test_contradicted_determinations_are_withdrawn(tmp_path, keys, second):  # noqa: F811
    ex = Exchange()
    ex.list(("SYNB-1", [M], -60, 600))

    async def steps(live):
        await until(lambda: len(ex.feeds) == 1 and [r.covers(M) for r in live._recorders.values()] == [True])
        (lane,) = live._recorders.values()
        await ex.feeds[0].send(life(M, 1))
        await ex.books[0].send(empty(M, 10**6))
        await until(lambda: closed(live, M) == [True])
        await ex.feeds[0].send(life(M, 1) if second == "原样重复" else life("OTHER", 1))
        await ex.feeds[0].send(life(M, 2, "close_date_updated"))
        await until(lambda: sum(LIFECYCLE in r.get("raw", "") and '"seq": 2' in r["raw"] for r in seen))
        await asyncio.sleep(0.05)
        assert lane.state.markets[M].closed == (second == "原样重复")

    seen, append = [], SegmentStore.append
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(SegmentStore, "append", lambda s, r: (seen.append(r), append(s, r))[1])
        root = live_run(tmp_path, keys, ex, steps, copies=1)
    assert [r["state"] for r in of(root, "ws_event", "lifecycle_relayed")] == ["said"] + ["withdrawn"] * (second == "内容不同")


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
