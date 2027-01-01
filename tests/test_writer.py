"""写盘线程：磁盘再慢也不拖住接收，次序、内容与持久化边界同直接写盘。"""

import asyncio
import contextlib
import errno
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from helpers import snapshot
from websockets.asyncio.server import serve

import kqr.ingest.segments as segments
from kqr.core.durable import out_of_space
from kqr.ingest.segments import SegmentReader, SegmentStore, StoreFailed
from kqr.ingest.writer import BackgroundStore
from kqr.ingest.ws import Recorder

M = "SYN-M1"
WAIT = 30  # 只防卡死，不是性能要求


def ignore(*_):
    pass


@contextlib.contextmanager
def queued(root, notice=ignore, **options):
    with SegmentStore(root, environment="synthetic") as store, BackgroundStore(store, notice, **options) as q:
        yield q


def rows(root):
    return list(SegmentReader(root).records())


class Disk:
    """可以卡住的磁盘。held 期间每次刷盘都等到放行。"""

    def __init__(self, monkeypatch):
        self.free, self.waiting, self.calls, self.error = threading.Event(), threading.Event(), 0, None
        self.free.set()
        real = segments.sync

        def sync(fd):
            self.calls += 1
            if not self.free.is_set():
                self.waiting.set()
                assert self.free.wait(WAIT)
            if self.error:
                raise self.error
            real(fd)

        monkeypatch.setattr(segments, "sync", sync)

    @contextlib.contextmanager
    def held(self):
        self.waiting.clear()
        self.free.clear()
        try:
            yield
        finally:
            self.free.set()


@pytest.fixture
def disk(monkeypatch):
    return Disk(monkeypatch)


async def until(condition):
    async with asyncio.timeout(WAIT):
        while not condition():
            await asyncio.sleep(0.005)


@contextlib.contextmanager
def exchange():
    """在自己的线程里推送行情，不受录制进程的事件循环影响。每条增量带发出时刻。"""
    port, stop = [], threading.Event()

    async def session(ws):
        async for text in ws:
            m = json.loads(text)
            channel = m["params"]["channels"][0] if m["cmd"] == "subscribe" else None
            if channel:
                sid = {"orderbook_delta": 1, "trade": 2, "market_lifecycle_v2": 3}[channel]
                await ws.send(json.dumps({"id": m["id"], "type": "subscribed", "msg": {"channel": channel, "sid": sid}}))
            if m["cmd"] == "list_subscriptions":
                await ws.send(json.dumps({"id": m["id"], "type": "ok", "msg": []}))
            if channel == "orderbook_delta":
                await ws.send(json.dumps(snapshot(1, M, 1)))
                push = asyncio.create_task(pushing(ws))
        push.cancel()

    async def pushing(ws):
        for seq in range(2, 10**6):
            await ws.send(json.dumps({"type": "orderbook_delta", "sid": 1, "seq": seq, "msg": {"market_ticker": M, "price_dollars": "0.4000", "delta_fp": "1.00", "side": "yes", "ts_ms": time.time_ns() // 10**6}}))
            await asyncio.sleep(0.01)

    async def main():
        async with serve(session, "127.0.0.1", 0) as s:
            port.append(s.sockets[0].getsockname()[1])
            await asyncio.to_thread(stop.wait)

    t = threading.Thread(target=lambda: asyncio.run(main()), daemon=True)
    t.start()
    end = time.monotonic() + WAIT
    while not port and time.monotonic() < end:
        time.sleep(0.005)
    try:
        yield port[0]
    finally:
        stop.set()
        t.join(WAIT)


@pytest.mark.parametrize("background", [True, False])
def test_a_stuck_disk_no_longer_delays_receiving(tmp_path, disk, background):
    """两路录制中途刷盘卡住 1.5 秒。直接写盘的一组证明这项测试看得出问题。"""
    held_s = 1.5

    async def record(store, port):
        recorders = [Recorder(store, [M], port=port, subscription_id=f"lane#{c}") for c in "ab"]
        tasks = [asyncio.create_task(r.run()) for r in recorders]
        await until(lambda: all(r._recovered for r in recorders))
        with disk.held():
            timer = threading.Timer(held_s, disk.free.set)
            timer.start()
            await until(lambda: disk.free.is_set())
        await asyncio.sleep(0.3)
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    with exchange() as port, SegmentStore(tmp_path / "d", environment="synthetic") as store:
        if background:
            with BackgroundStore(store, ignore) as q:
                asyncio.run(record(q, port))
        else:
            asyncio.run(record(store, port))
    found = deltas(tmp_path / "d")
    late = max(t for x in found.values() for _, t in x)
    assert len(found) == 2 and all([s for s, _ in x] == list(range(2, len(x) + 2)) for x in found.values())
    assert late < held_s / 2 if background else late > held_s / 2


def test_order_content_and_segments_are_those_of_direct_writing(tmp_path):
    def fill(store):
        for i in range(500):
            store.append({"kind": "note", "raw": f"r{i}", "received_at_ns": i})
            if i % 7 == 0:
                store.flush()
            if i in (100, 101, 350):
                store.seal()

    with SegmentStore(tmp_path / "direct", environment="synthetic") as s:
        fill(s)
    with queued(tmp_path / "queued") as q:
        fill(q)
    split = lambda root: [[{k: v for k, v in r.items() if k not in ("recorder_instance_id", "raw_ref")} for r in SegmentReader(root).segment(n)] for n in SegmentReader(root).segments]  # noqa: E731
    assert split(tmp_path / "queued") == split(tmp_path / "direct") and [len(x) for x in split(tmp_path / "queued")] == [101, 1, 249, 149]


def test_one_sync_carries_everything_that_piled_up(tmp_path, disk):
    with queued(tmp_path / "d") as q:
        with disk.held():
            q.append({"kind": "note", "received_at_ns": 0})
            assert disk.waiting.wait(WAIT)
            for i in range(1, 2000):
                q.append({"kind": "note", "received_at_ns": i})
            before = disk.calls
            late, size = q.pending()
            assert late > 0 and size > 0
        end = time.monotonic() + WAIT
        while q.pending() != (0.0, 0) and time.monotonic() < end:
            time.sleep(0.005)
        assert q.pending() == (0.0, 0) and disk.calls - before <= 5
    assert [r["received_at_ns"] for r in rows(tmp_path / "d")] == list(range(2000))


def test_quiet_records_reach_the_disk_without_further_activity(tmp_path, disk):
    with queued(tmp_path / "d") as q:
        for i in range(2):  # 第二条紧跟在一次刷盘之后，须等满间隔再刷，而不是等下一条记录
            q.append({"kind": "note", "received_at_ns": i})
            end = time.monotonic() + WAIT
            while q.pending()[0] and time.monotonic() < end:
                time.sleep(0.005)
            assert q.pending() == (0.0, 0)
            (path,) = (tmp_path / "d" / "open").glob("*.jsonl")
            assert len(path.read_bytes().splitlines()) == i + 2


def test_backlog_and_stalls_are_recorded_and_reported_once(tmp_path, disk):
    told = []

    async def go(q):
        watch = asyncio.create_task(q.watch())
        for _ in range(2):
            with disk.held():
                q.append({"kind": "note", "received_at_ns": 0})
                await until(lambda: q._backlog)
            await until(lambda: q._backlog is None)
        time.sleep(1)  # 卡住事件循环本身
        await asyncio.sleep(0.05)
        await until(lambda: len(told) == 3)
        watch.cancel()

    with queued(tmp_path / "d", lambda alert, reason: told.append(alert), late_s=0.4, stall_s=0.3) as q:
        asyncio.run(go(q))
    events = [r for r in rows(tmp_path / "d") if r["kind"] == "storage_event"]
    assert [(e["event"], e.get("state")) for e in events] == [("write_backlog", "started"), ("write_backlog", "ended")] * 2 + [("receive_stalled", None)]
    assert all(e["late_ms"] >= 400 for e in events[:4]) and events[4]["lasted_ms"] >= 300
    assert sorted(told) == ["receive_stalled", "write_backlogged", "write_caught_up"]  # 每次都留痕，提示限频


def deltas(root):
    """{连接: [(盘口序号, 收到时刻减发出时刻)]}。"""
    out = {}
    for r in rows(root):
        m = json.loads(r["raw"]) if r["kind"] == "ws_frame" else {}
        if m.get("type") == "orderbook_delta":
            out.setdefault(r["connection_instance_id"], []).append((m["seq"], r["received_at_ns"] / 1e9 - m["msg"]["ts_ms"] / 1e3))
    return out


class Watched:
    """一路所见的存储。另外记下它每次查到“仍须停读”的时刻：这就是它实际没有在读的时候，与段内的记录无关，也不受机器快慢影响。"""

    def __init__(self, store):
        self._store, self.stops = store, []

    def __getattr__(self, name):
        return getattr(self._store, name)

    @property
    def draining(self):
        if found := self._store.draining:
            self.stops.append(time.time_ns())
        return found


def lane(store, port, c):
    """一路录制。它实际停读的时刻留在 store.stops[名字]。"""
    r = Recorder(Watched(store), [M], port=port, subscription_id=f"lane#{c}")
    store.stops = {**getattr(store, "stops", {}), r.subscription_id: r.store.stops}
    return r


@contextlib.asynccontextmanager
async def recording(store, port, lanes="ab", watched=True):
    """在同一个事件循环里录制并监视，同真实入口。"""
    recorders = [lane(store, port, c) for c in lanes]
    tasks = [asyncio.create_task(r.run()) for r in recorders] + [asyncio.create_task(store.watch())] * watched
    await until(lambda: all(r._recovered for r in recorders))
    try:
        yield recorders
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def test_a_full_queue_pauses_reading_but_not_the_loop(tmp_path, disk):
    """磁盘长期不返回：读取暂停，事件循环照常转，告警在恢复之前就发出；放行后序号连续，偏晚的时段有起止记录。"""
    told = []

    async def go(q, port):
        async with recording(q, port):
            with disk.held():
                await until(lambda: "receive_paused" in told)
                size, ticks = q.pending()[1], 0
                for _ in range(40):
                    began = time.monotonic()
                    await asyncio.sleep(0.01)
                    ticks = max(ticks, time.monotonic() - began)
                assert ticks < 0.3 and q.pending()[1] - size < 2000  # 循环没有停，待写内容也不再增长
            await until(lambda: "receive_continued" in told)
            await asyncio.sleep(0.2)

    with exchange() as port, queued(tmp_path / "d", lambda alert, reason: told.append(alert), limit_bytes=20_000) as q:
        asyncio.run(go(q, port))
    found = deltas(tmp_path / "d")
    assert len(found) == 2 and all([s for s, _ in x] == list(range(2, len(x) + 2)) for x in found.values())
    assert all(x and x[0][1] for x in pauses(tmp_path / "d", q.stops).values())  # 磁盘慢时放行后可能再停一次
    assert told.count("receive_paused") == told.count("receive_continued") == 1


def paused_spans(records):
    """({连接: [(停读, 恢复或空)]}, {逻辑订阅: 连接})。只认 started 与 ended，且每个终点恰好对应一个仍开放的起点。"""
    out, names = {}, {}
    for r in records:
        if r["kind"] == "ws_open":
            out[r["connection_instance_id"]] = []
            assert r["subscription_id"] not in names  # 每路只连一次
            names[r["subscription_id"]] = r["connection_instance_id"]
        elif r.get("event") == "receive_paused":
            spans, state = out[r["connection_instance_id"]], r["state"]
            still_open = bool(spans) and spans[-1][1] is None
            assert (state, still_open) in (("started", False), ("ended", True)), (state, still_open)
            if state == "started":
                spans.append((r["received_at_ns"], None))
            else:
                spans[-1] = (spans[-1][0], r["received_at_ns"])
                assert abs(r["lasted_ms"] - (spans[-1][1] - spans[-1][0]) / 1e6) < 50
    return out, names


@pytest.mark.parametrize(
    ("states", "expected"),
    [
        ((("started", 0), ("ended", 1)), [(0, 10**9)]),
        ((("started", 0),), [(0, None)]),  # 停读期间被取消，没有终点
        ((("started", 0), ("ended", 1), ("ended", 2)), None),
        ((("ended", 1),), None),
        ((("started", 0), ("started", 1)), None),
        ((("started", 0), ("paused", 1)), None),
    ],
    ids=["成对", "取消", "重复的终点", "没有起点", "重复的起点", "未知状态"],
)
def test_g1_disc_146_01_each_end_closes_one_open_start(states, expected):
    """各终点的时长都与它自己的时刻相符，只有次序不对，也须被发现。"""
    about = {"connection_instance_id": "c"}
    records = [{"kind": "ws_open", "subscription_id": "a", **about}]
    records += [{"kind": "ws_event", "event": "receive_paused", "state": s, "received_at_ns": t * 10**9, "lasted_ms": t * 1000, **about} for s, t in states]
    if expected is None:
        with pytest.raises(AssertionError):
            paused_spans(records)
    else:
        assert paused_spans(records) == ({"c": expected}, {"a": "c"})


def pauses(root, stops):
    """{连接: [(停读, 恢复或空)]}。同时核对：每一次实际停读都落在本连接记录的停读之内。

    不看收到时刻偏晚多少：机器繁忙时事件循环或对端迟迟得不到执行，没有停读的帧也会晚到。
    """
    out, names = paused_spans(rows(root))
    assert set(stops) == set(names) and all(stops.values())
    for name, times in stops.items():
        assert all(any(a <= at <= (b or float("inf")) for a, b in out[names[name]]) for at in times)
    return out


def test_every_short_pause_is_recorded_by_the_connection_itself(tmp_path, disk):
    """G1-WRITE-02：停读由停读处自己记。这里根本不运行监视，连续三次短停顿仍各有起止。"""
    told = []

    async def go(q, port):
        async with recording(q, port, watched=False):
            for _ in range(3):
                with disk.held():
                    # 须等写盘真正卡住：上一轮的停读可能还没结束，只看两条都停着会提前计时，少一次长停顿
                    await until(lambda: disk.waiting.is_set() and len(q._held) == 2)
                    await asyncio.sleep(0.15)
                await until(lambda: not q._held)

    with exchange() as port, queued(tmp_path / "d", lambda alert, reason: told.append(alert), limit_bytes=20_000) as q:
        asyncio.run(go(q, port))
    found = pauses(tmp_path / "d", q.stops)
    assert len(found) == 2 and all(sum(b - a >= 0.14e9 for a, b in x if b) >= 3 for x in found.values())  # 磁盘慢时会另有更短的
    assert all([s for s, _ in x] == list(range(2, len(x) + 2)) for x in deltas(tmp_path / "d").values())


def test_a_connection_cancelled_while_paused_leaves_its_pause_open(tmp_path, disk):
    """第二路停读中被取消：没有终点，其后只有断开。第一路照常恢复。"""
    told = []

    async def go(q, port):
        async with recording(q, port, "a"):
            other = lane(q, port, "b")
            task = asyncio.create_task(other.run())
            await until(lambda: other._recovered)
            with disk.held():
                await until(lambda: len(q._held) == 2)
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                assert len(q._held) == 1 and "receive_continued" not in told
            await until(lambda: not q._held)

    with exchange() as port, queued(tmp_path / "d", lambda alert, reason: told.append(alert), limit_bytes=20_000) as q:
        asyncio.run(go(q, port))
    a, b = pauses(tmp_path / "d", q.stops).values()
    assert len(a) == len(b) == 1 and a[0][1] and b[0][1] is None and told[:2] == ["receive_paused", "receive_continued"]
    last = [r for r in rows(tmp_path / "d") if r.get("connection_instance_id") == list(pauses(tmp_path / "d", q.stops))[1]][-1]
    assert last["kind"] == "ws_close" and last["reason"] == "cancelled"


class Scripted:
    """次序与时机都由测试给定的连接。queue 中的帧在收到之前就已排好。"""

    def __init__(self, reply):
        self.queue, self.sent, self.reply = asyncio.Queue(), [], reply

    async def send(self, text):
        m = json.loads(text)
        self.sent.append(m)
        if m["cmd"] == "subscribe":
            channel = m["params"]["channels"][0]
            self.put({"id": m["id"], "type": "subscribed", "msg": {"channel": channel, "sid": {"orderbook_delta": 1, "trade": 2, "market_lifecycle_v2": 3}[channel]}})
            if channel == "orderbook_delta":
                self.put(snapshot(1, M, 1))
        elif m["cmd"] == "list_subscriptions":
            self.reply(self, m["id"])

    def put(self, body):
        self.queue.put_nowait(json.dumps(body))

    async def recv(self):
        text = await self.queue.get()
        time.sleep(0.002)  # 每次读取都被调度拖延，耗时不能当作队列已空的依据
        return text


def scripted(tmp_path, reply, steps, **options):
    """运行一条连接，store.full 由测试拨动。返回 (段内记录, 连接)。"""

    async def go(store):
        ws = Scripted(reply)
        r = Recorder(store, [M], port=1, subscription_id="x", **options)
        task = asyncio.create_task(r._session(ws))
        await until(lambda: r._recovered)
        await steps(store, ws, r)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return ws

    with SegmentStore(tmp_path / "d", environment="synthetic") as store:
        store.draining, store.hold, store.release = False, ignore, lambda *_, **__: None
        ws = asyncio.run(go(store))
    return rows(tmp_path / "d"), ws


def order(records):
    """盘口增量的序号与停读的起止，按写入次序。"""
    out = []
    for r in records:
        if r.get("event") == "receive_paused":
            out.append(r["state"])
        elif r["kind"] == "ws_frame" and '"type": "orderbook_delta"' in r["raw"]:
            out.append(json.loads(r["raw"])["seq"])
    return out


def change(seq):
    return {"type": "orderbook_delta", "sid": 1, "seq": seq, "msg": {"market_ticker": M, "price_dollars": "0.4000", "delta_fp": "1.00", "side": "yes"}}


async def stop_reading(store, r):
    store.full = store.draining = True
    await until(lambda: r._paused is not None)


@pytest.mark.parametrize("kind", ["ok", "error"])
def test_a_pause_ends_only_after_everything_queued_before_the_reply_is_read(tmp_path, kind):
    """G1-WRITE-02：停读期间积下三帧，每次读取都被拖延；三帧读完、读到命令回复，才算恢复。其后行情不断也不推迟。"""

    def reply(ws, command):
        ws.put({"id": command, "type": kind, "msg": [] if kind == "ok" else {"code": 1, "msg": "x"}})
        for seq in range(5, 30):
            ws.put(change(seq))

    async def steps(store, ws, r):
        await stop_reading(store, r)
        for seq in (2, 3, 4):
            ws.put(change(seq))
        store.full = store.draining = False
        await until(lambda: ws.queue.empty() and r._paused is None)

    found, _ = scripted(tmp_path, reply, steps)
    assert order(found) == ["started", 2, 3, 4, "ended", *range(5, 30)]


def test_without_a_reply_the_pause_never_ends_and_is_asked_again(tmp_path):
    """没有回复、回复形状不对或命令不符，都不算恢复；到期再问，取得回复才结束。"""
    asked = []

    def reply(ws, command):
        asked.append(command)
        if len(asked) == 1:
            ws.queue.put_nowait("不是 JSON")
            for other in (command + 1000, str(command), True, None):
                ws.put({"id": other, "type": "ok", "msg": []})
            for odd in ({}, {"type": "ok"}, {"type": "ok", "msg": {}}, {"type": "subscribed", "msg": []}, {"type": "error", "msg": {}}, {"type": "error", "msg": {"code": "1"}}):
                ws.put({"id": command, **odd})  # 命令相符而形状不符
        elif len(asked) == 3:
            ws.put({"id": command, "type": "ok", "msg": []})

    async def steps(store, ws, r):
        await stop_reading(store, r)
        store.full = store.draining = False
        await until(lambda: len(asked) == 2)
        assert r._paused is not None
        await until(lambda: r._paused is None)

    found, _ = scripted(tmp_path, reply, steps, ack_timeout_s=0.3)
    assert order(found) == ["started", "ended"] and len(asked) == 3


def test_a_second_pause_before_the_reply_is_read_extends_the_first(tmp_path):
    """回复还没读到又停读：仍是同一次，旧回复不能证明第二次积下的已读完。"""
    asked = []

    def reply(ws, command):
        asked.append(command)
        if len(asked) == 2:
            ws.put({"id": asked[0], "type": "ok", "msg": []})
            ws.put(change(2))
            ws.put({"id": command, "type": "ok", "msg": []})

    async def steps(store, ws, r):
        await stop_reading(store, r)
        store.full = store.draining = False
        await until(lambda: asked)
        store.full = store.draining = True
        await until(lambda: r._marker == asked[0])
        await asyncio.sleep(0.3)
        store.full = store.draining = False
        await until(lambda: r._paused is None)

    found, _ = scripted(tmp_path, reply, steps)
    assert order(found) == ["started", 2, "ended"]


def test_a_steady_stream_is_read_without_gaps_in_the_periodic_checks(tmp_path):
    """行情连续不断时一次读多帧，期限、快照核对仍按时进行，每一帧都留存且次序不变。"""

    async def steps(store, ws, r):
        seq, end = 1, time.monotonic() + 1.2
        while time.monotonic() < end or seq <= 101:  # 机器忙时发得慢，仍须发够一百条以上；核对间隔照样按上限检查
            for _ in range(3):
                seq += 1
                ws.put(change(seq))
            await asyncio.sleep(0.006)
        await until(ws.queue.empty)
        await until(lambda: r.state.last_seq == seq)

    found, ws = scripted(tmp_path, ignore, steps, snapshot_interval_s=0.3)
    seqs = order(found)
    assert seqs == list(range(2, len(seqs) + 2)) and len(seqs) > 100
    checks = [r["received_at_ns"] for r in found if r.get("event") == "snapshot_check"]
    assert len(checks) >= 3 and all(0.29e9 <= b - a <= 0.6e9 for a, b in zip(checks, checks[1:]))


def test_compression_is_not_offered(tmp_path):
    """逐帧解压占去接收时间的三成，且只有一个进程在收。"""
    offered = []

    async def session(ws):
        offered.append(ws.request.headers.get("Sec-WebSocket-Extensions"))

    async def go(store):
        async with serve(session, "127.0.0.1", 0) as s:
            await Recorder(store, [M], port=s.sockets[0].getsockname()[1], subscription_id="x").run(max_connections=1)

    with SegmentStore(tmp_path / "d", environment="synthetic") as store:
        asyncio.run(go(store))
    assert offered == [None]


def test_staggered_pauses_are_told_from_the_first_to_the_last(tmp_path):
    told = []
    with queued(tmp_path / "d", lambda alert, reason: told.append(alert)) as q:
        q.hold("a")
        assert told == ["receive_paused"]
        q.hold("b")
        q.release("a", resumed=True)
        assert told == ["receive_paused"]
        q.release("b", resumed=True)
        assert told == ["receive_paused", "receive_continued"]


def test_other_sources_stop_adding_while_full_and_runaway_growth_ends_the_recording(tmp_path, disk):
    """盘口抽检在待写内容过多时不再发起；仍有来源不停写入的，到上限即报错，已入队的照常落盘。"""
    from types import SimpleNamespace

    from kqr.ingest.spot import spot_check

    asked = []
    client = SimpleNamespace(endpoint=SimpleNamespace(environment="synthetic"), get=asked.append)
    n = 0
    with pytest.raises(StoreFailed, match="仍在增长"), queued(tmp_path / "d", limit_bytes=2000, spare_bytes=2000) as q:
        with disk.held():
            q.append({"kind": "note", "received_at_ns": 0})
            assert disk.waiting.wait(WAIT)
            while not q.full:
                n += 1
                q.append({"kind": "note", "received_at_ns": n})
            asyncio.run(spot_check(q, client, [M], interval_s=0.001, rounds=20))
            assert not asked
            with pytest.raises(StoreFailed, match="仍在增长"):
                for _ in range(1000):
                    q.append({"kind": "note", "received_at_ns": n + 1})
                    n += 1
            assert q.failed and q.pending()[1] < 4200
    assert [r["received_at_ns"] for r in rows(tmp_path / "d")] == list(range(n + 1))


@pytest.mark.parametrize("received", [
    [50, 10, 60],  # 先收到的后入队：分页取完、解析后才入队
    [50, 60, 20],  # 时钟被往回拨
    [5_000_000_000_000_000_000, 40, 50],  # 时钟曾经跳到很远的将来
])  # fmt: skip
@pytest.mark.parametrize("stage", ["在写", "排队"])
def test_unconfirmed_range_starts_at_the_earliest_receipt(tmp_path, disk, received, stage):
    """G1-WRITE-04：按记录自己的收到时刻取最早，不由等待时长推算；已确认落盘的不算在内。"""
    with pytest.raises(StoreFailed), queued(tmp_path / "d") as q:
        q.append({"kind": "note", "received_at_ns": 1})
        end = time.monotonic() + WAIT
        while q.pending()[0] and time.monotonic() < end:
            time.sleep(0.005)
        with disk.held():
            if stage == "排队":
                q.append({"kind": "note", "received_at_ns": 999})
                assert disk.waiting.wait(WAIT)
            for at in received:
                q.append({"kind": "note", "received_at_ns": at})
            assert disk.waiting.wait(WAIT)
            disk.error = OSError(errno.ENOSPC, "No space left on device")
        q._thread.join(WAIT)
        assert q.lost_since_ns == min(received)
        with pytest.raises(StoreFailed):
            q.append({"kind": "note", "received_at_ns": 7})  # 收到更早、失败后才来得及入队的同样没有保存
        assert q.lost_since_ns == 7


def test_stopping_with_a_stuck_disk_gives_up_and_says_so(tmp_path, disk):
    """磁盘不返回时也能停：等不到进展即放弃，报错而不是当作已保存。之后重开目录，读回连续前缀。"""
    root = tmp_path / "d"

    async def go(q, port):
        async with recording(q, port):
            disk.waiting.clear()
            disk.free.clear()
            await until(disk.waiting.is_set)
            await asyncio.sleep(0.2)

    began = None
    try:
        with exchange() as port, pytest.raises(StoreFailed, match="没有进展"), SegmentStore(root, environment="synthetic") as store, BackgroundStore(store, ignore, stop_s=0.5) as q:
            asyncio.run(go(q, port))
            began = time.monotonic()
        assert time.monotonic() - began < 10 and store.failed and q.lost_since_ns <= time.time_ns()
    finally:
        disk.free.set()
    q._thread.join(WAIT)
    store._lock.close()  # 真实情况下由进程结束释放
    with SegmentStore(root, environment="synthetic") as again:
        assert not again.damages
    assert all([s for s, _ in x] == list(range(2, len(x) + 2)) for x in deltas(root).values())
    assert [r["ingest_seq"] for r in rows(root)] == list(range(len(rows(root))))


def test_stopping_waits_as_long_as_the_disk_makes_progress(tmp_path, monkeypatch):
    real = segments.sync
    with queued(tmp_path / "d", stop_s=1) as q:
        monkeypatch.setattr(segments, "sync", lambda fd: (time.sleep(0.1), real(fd)))
        for i in range(5):
            q.append({"kind": "note", "received_at_ns": i})
            q.seal()
    # 每段四次刷盘，共两秒，超过 stop_s，但其间一直有进展
    assert [r["received_at_ns"] for r in rows(tmp_path / "d")] == list(range(5))


def test_a_stuck_log_and_a_stuck_disk_together_do_not_delay_receiving(tmp_path, disk, monkeypatch):
    """日志与数据同盘：写日志也一直不返回。两路接收照常，提示溢出的条数可查，日志恢复后补写。"""
    import kqr.ingest.ws as ws

    log, written, stuck = threading.Event(), [], threading.Event()

    def write(stream, text):
        stuck.set()
        assert log.wait(WAIT)
        written.append(text)
        return b""

    monkeypatch.setattr(ws, "_write", write)
    monkeypatch.setattr(ws, "_backlog", type(ws._backlog)())
    monkeypatch.setattr(ws, "_dropped", 0)

    async def go(q, port):
        async with recording(q, port):
            with disk.held():
                await until(stuck.is_set)
                for n in range(ws.BACKLOG + 50):  # 事件循环里直接发出的提示同样不得等待
                    ws._notice("flood", str(n), "")
                await asyncio.sleep(1)
                assert len(ws._backlog) == ws.BACKLOG and ws._dropped >= 50
            await asyncio.sleep(0.1)

    with exchange() as port, ws.Courier(), queued(tmp_path / "d", lambda alert, reason: ws._notice(alert, "", reason), late_s=0.3) as q:
        asyncio.run(go(q, port))
        log.set()
    found = deltas(tmp_path / "d")
    assert len(found) == 2 and all([s for s, _ in x] == list(range(2, len(x) + 2)) and max(t for _, t in x) < 0.5 for x in found.values())
    alerts = [json.loads(t)["alert"] for t in written]
    assert alerts[0] == "write_backlogged" and "notices_dropped" in alerts and len(alerts) >= ws.BACKLOG


def test_disk_failure_is_raised_to_the_receiver_with_its_cause(tmp_path, disk):
    async def quiet(q):
        await asyncio.wait_for(q.watch(), WAIT)  # 没有新记录时也能发现

    with pytest.raises(StoreFailed) as e, queued(tmp_path / "d") as q:
        q.append({"kind": "note", "received_at_ns": 0})
        disk.error = OSError(errno.ENOSPC, "No space left on device")
        q.append({"kind": "note", "received_at_ns": 1})
        with pytest.raises(StoreFailed) as seen:
            asyncio.run(quiet(q))
        assert out_of_space(seen.value) and q.failed
        for call in (q.flush, q.seal, lambda: q.append({"kind": "note", "received_at_ns": 2})):
            with pytest.raises(StoreFailed):
                call()
    assert out_of_space(e.value)


def test_failure_while_reading_is_paused_ends_the_recording(tmp_path, disk):
    async def go(q, port):
        async with recording(q, port, "a") as (recorder,):
            running = asyncio.create_task(until(lambda: q.failed))
            with disk.held():
                await until(lambda: q.full)
                disk.error = OSError(errno.EIO, "I/O error")
            await running
            with pytest.raises(StoreFailed):
                recorder.store.flush()
        assert q.lost_since_ns <= time.time_ns()

    with exchange() as port, pytest.raises(StoreFailed), queued(tmp_path / "d", limit_bytes=5000) as q:
        asyncio.run(go(q, port))


def test_an_unexpected_writer_error_never_passes_silently(tmp_path, monkeypatch):
    with pytest.raises(StoreFailed, match="意外退出: RuntimeError"), queued(tmp_path / "d") as q:
        monkeypatch.setattr(q._store, "write", lambda *_: (_ for _ in ()).throw(RuntimeError("x")))
        q.append({"kind": "note", "received_at_ns": 0})


CHILD = """
import os, sys, threading, time
import kqr.ingest.segments as segments
from kqr.ingest.writer import BackgroundStore
store = segments.SegmentStore(sys.argv[1], environment="synthetic")
q = BackgroundStore(store, print)
q.__enter__()
for i in range(50):
    q.append({"kind": "note", "raw": f"r{i}", "received_at_ns": i})
while q.pending()[0]:
    time.sleep(0.01)
stuck = threading.Event()
def sync(fd):
    stuck.set()
    time.sleep(60)
segments.sync = sync
q.append({"kind": "note", "raw": "r50", "received_at_ns": 50})
stuck.wait()
for i in range(51, 5000):
    q.append({"kind": "note", "raw": f"r{i}", "received_at_ns": i})
os._exit(9)
"""


def test_killed_with_a_backlog_leaves_a_prefix_without_holes(tmp_path):
    src = str(Path(segments.__file__).parents[2])
    assert subprocess.run([sys.executable, "-c", CHILD, str(tmp_path / "d")], env={**os.environ, "PYTHONPATH": src}, timeout=WAIT).returncode == 9
    with SegmentStore(tmp_path / "d", environment="synthetic") as s:
        assert not s.damages
        s.append({"kind": "note", "raw": "after", "received_at_ns": 10**6})
    found = rows(tmp_path / "d")
    assert [r["ingest_seq"] for r in found] == list(range(len(found)))
    assert [r["raw"] for r in found[:-1]] == [f"r{i}" for i in range(len(found) - 1)] and 50 <= len(found) - 1 < 5000


def test_the_manifest_written_while_recording_equals_one_rebuilt_from_the_segments(tmp_path):
    """封段不再逐行解析，清单内容随写入累计。删掉清单由段文件重建，逐行相同。"""
    import sqlite3

    def manifest():
        with contextlib.closing(sqlite3.connect(tmp_path / "d" / "manifest.sqlite3")) as db:
            return [db.execute(f"SELECT * FROM {t} ORDER BY 1, 2").fetchall() for t in ("raw_segments", "record_index")]

    with queued(tmp_path / "d") as q:
        for i, at in enumerate([5, 3, 9, 7, 2**62, 1, 8, 8]):
            q.append({"kind": "note", "raw": "行情\\n" * i, "received_at_ns": at, **({"index": [f"k{i % 3}", f"v{i}"]} if i % 2 else {})})
            if i in (2, 3):
                q.seal()
    with SegmentStore(tmp_path / "d", environment="synthetic") as s:
        s.append({"kind": "note"})  # 直接写盘，且没有收到时刻
    written = manifest()
    assert len(written[0]) == 4 and len(written[1]) == 4
    for p in (tmp_path / "d").glob("manifest.sqlite3*"):
        p.unlink()
    SegmentStore(tmp_path / "d", environment="synthetic").close()
    assert manifest() == written


OPENED = lambda: 10**18  # noqa: E731  段头时刻固定：真实时钟的末几位偶尔恰为下面要改的数字


def alter(path, old, new):
    """磁盘上的字节被改动，长度、行数与格式都不变。"""
    data = path.read_bytes()
    assert len(old) == len(new) and data.count(old) == 1
    with open(path, "r+b") as f:
        f.seek(data.index(old))
        f.write(new)
    return data.replace(old, new)


@pytest.mark.parametrize("change", [(b"777000", b"777600"), (b"777999", b"777001")], ids=["最早后移", "最晚前移"])
@pytest.mark.parametrize("stuck", [False, True])
@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("lost", [0, 2], ids=["首次重启前清单丢失", "隔离后清单丢失"])
def test_g1_109_01_a_segment_with_an_altered_time_is_never_published(tmp_path, monkeypatch, background, stuck, change, lost):
    """收到时刻变了一位，仍是合法的记录，raw 摘要也对。封段发现后移入 damaged/；移走失败的由下次接管认出。检查点不推进。"""
    root, real = tmp_path / "d", os.replace
    if stuck:
        monkeypatch.setattr(os, "replace", lambda a, b: (_ for _ in ()).throw(OSError(errno.EIO, "I/O error")) if Path(b).parent.name == "damaged" else real(a, b))
    with SegmentStore(root, environment="synthetic") as s:
        s.append({"kind": "note", "raw": "先前", "received_at_ns": 100})
    (good,) = SegmentReader(root).segments
    with pytest.raises(StoreFailed), SegmentStore(root, environment="synthetic", clock=OPENED) as s:
        with BackgroundStore(s, ignore) if background else contextlib.nullcontext(s) as q:
            q.append({"kind": "note", "raw": "aaaa", "received_at_ns": 777000})
            q.append({"kind": "note", "raw": "bbbb", "received_at_ns": 777999})
            promote, changed = s._promote, []
            s._promote = lambda path: (changed.append(alter(path, *change)), promote(path))[1]
            if background:
                q.seal()  # 错误在退出时报出
            else:
                q.seal({"流": 1})
    assert s.failed
    monkeypatch.setattr(os, "replace", real)
    for i in range(3):
        if i == lost:
            for p in root.glob("manifest.sqlite3*"):
                p.unlink()
        with SegmentStore(root, environment="synthetic") as again:
            ((name, digest, _, after),) = again.damages
            assert digest == segments.sha256(changed[0]) and after == 0 and again.checkpoint("流") is None
            assert [r["raw"] for r in again.records()] == ["先前"]
    assert SegmentReader(root).segments == [good] and not list((root / "open").iterdir()) and (root / "damaged" / name).read_bytes() == changed[0]
    (span,) = SegmentReader(root).damaged_spans()
    assert span["name"] == name and span["start_ns"] == 100 and span["end_ns"] == segments.FOREVER  # 自上一条已封记录起；其后还没有记录
    with SegmentStore(root, environment="synthetic") as s:
        s.append({"kind": "rest_page", "raw": "先取时刻、后写入", "received_at_ns": 777500})
        s.append({"kind": "storage_event", "received_at_ns": 888000})
    (span,) = SegmentReader(root).damaged_spans()
    assert (span["start_ns"], span["end_ns"] >= 887999) == (100, True)


def unreadable(monkeypatch, directory, nth):
    """列出该目录的第 nth 次失败一次。glob 与 iterdir 两种列法都算。返回已列的次数。"""
    import glob

    real, seen = os.scandir, []

    def scandir(path="."):
        if not isinstance(path, int) and Path(path) == directory:
            seen.append(1)
            if len(seen) == nth:
                raise OSError(errno.EIO, "I/O error")
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)
    for kind in ("_Globber", "_StringGlobber"):
        if hasattr(glob, kind):
            monkeypatch.setattr(getattr(glob, kind), "scandir", staticmethod(scandir), raising=False)
    return seen


@pytest.mark.parametrize("part", ["open", "damaged", "adopted", "sealed"])
@pytest.mark.parametrize("change", [(b"777000", b"777600"), (b"777999", b"777001")], ids=["最早后移", "最晚前移"])
@pytest.mark.parametrize("background", [False, True])
def test_g1_109_01_a_directory_that_cannot_be_listed_stops_the_start_and_keeps_the_evidence(tmp_path, monkeypatch, background, change, part):
    """坏段没能移走，重启时任何一次列目录恰好失败：启动失败，段与应有摘要都还在。故障解除后连续重启，照样隔离，缺口边界不变。"""
    made, real = tmp_path / "made", os.replace
    with SegmentStore(made, environment="synthetic") as s:
        s.append({"kind": "note", "raw": "先前", "received_at_ns": 100})
        s.seal({"流": 1})
    monkeypatch.setattr(os, "replace", lambda a, b: (_ for _ in ()).throw(OSError(errno.EIO, "I/O error")) if Path(b).parent.name == "damaged" else real(a, b))
    with pytest.raises(StoreFailed), SegmentStore(made, environment="synthetic", clock=OPENED) as s:
        with BackgroundStore(s, ignore) if background else contextlib.nullcontext(s) as q:
            q.append({"kind": "note", "raw": "aaaa", "received_at_ns": 777000})
            q.append({"kind": "note", "raw": "bbbb", "received_at_ns": 777999})
            promote = s._promote
            s._promote = lambda path: (alter(path, *change), promote(path))[1]
            q.seal()
    monkeypatch.setattr(os, "replace", real)
    held = lambda root: {p.name: p.read_bytes() for d in ("open", "damaged") for p in (root / d).iterdir()}  # noqa: E731
    before = held(made)
    ((name, _), (proof, _)) = sorted(before.items())
    assert proof == name + segments.EXPECTED
    for nth in range(1, 20):
        root = tmp_path / f"d{nth}"
        shutil.copytree(made, root)
        with monkeypatch.context() as m:
            seen = unreadable(m, root / part, nth)
            try:
                SegmentStore(root, environment="synthetic").close()
                failed = False
            except (StoreFailed, OSError):
                failed = True
        assert failed == (len(seen) >= nth)
        if failed:
            now = held(root)
            assert now[name] == before[name] and (now.get(proof) == before[proof] or (root / "damaged" / name).exists())  # 证据只在隔离之后清除
        for _ in range(3):
            with SegmentStore(root, environment="synthetic") as again:
                assert [d[0] for d in again.damages] == [name] and again.checkpoint("流") == 1 and [r["raw"] for r in again.records()] == ["先前"]
        (span,) = SegmentReader(root).damaged_spans()
        assert (span["name"], span["start_ns"], span["end_ns"]) == (name, 100, segments.FOREVER)
        if not failed:
            break
    assert not failed and nth > 2


@pytest.mark.parametrize("part", ["damaged", "sealed"])
def test_g1_109_01_an_unlistable_directory_is_never_read_as_empty(tmp_path, monkeypatch, part):
    """只读一侧同样：列不出损坏段或已封段时报错，不当作没有。"""
    root = tmp_path / "d"
    with SegmentStore(root, environment="synthetic") as s:
        s.append({"kind": "note", "raw": "a", "received_at_ns": 1})
    unreadable(monkeypatch, root / part, 1)
    with pytest.raises(StoreFailed, match="无法列出"):
        SegmentReader(root).damaged_spans()


@pytest.mark.parametrize("lost", [False, True])
@pytest.mark.parametrize("at", ["before_rename", "after_seal", "after_manifest"])
def test_g1_109_01_an_interruption_while_sealing_is_still_adopted(tmp_path, at, lost):
    """已登记应有的摘要而封段中断，内容没有变：照常接管一次，重复启动结果相同，清单丢失也一样。"""
    root = tmp_path / "d"

    def fault(point):
        if point == at:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt), SegmentStore(root, environment="synthetic", fault=fault) as s:
        s.append({"kind": "note", "raw": "a", "received_at_ns": 1})
        try:
            s.seal()
        finally:
            s.failed = True  # 进程已中断，不再收尾
    if lost:
        for p in root.glob("manifest.sqlite3*"):
            p.unlink()
    for _ in range(3):
        with SegmentStore(root, environment="synthetic") as again:
            assert not again.damages and [r["raw"] for r in again.records()] == ["a"]
        assert not list((root / "open").iterdir()) and len(SegmentReader(root).segments) == 1


def test_g1_109_01_a_torn_tail_is_still_adopted_without_the_manifest(tmp_path):
    """没有走到封段的残尾没有应有摘要，照常截去残行接管一次。"""
    root = tmp_path / "d"
    with SegmentStore(root, environment="synthetic") as s:
        s.append({"kind": "note", "raw": "a", "received_at_ns": 1})
        s.flush()
        s.failed = True
    (path,) = (root / "open").iterdir()
    path.write_bytes(path.read_bytes() + b'{"kind":"no')
    for p in root.glob("manifest.sqlite3*"):
        p.unlink()
    for _ in range(2):
        with SegmentStore(root, environment="synthetic") as again:
            assert not again.damages and [r["raw"] for r in again.records()] == ["a"]
    assert len(list((root / "adopted").iterdir())) == 1


@pytest.mark.parametrize("slow", ["write", "sync"])
def test_g1_109_02_one_large_backlog_counts_as_progress(tmp_path, monkeypatch, slow):
    """同一段里积下许多条，逐块写出的总时长超过 stop_s，其间一直有进展：全部落盘，由段文件重建的清单相同。"""
    import kqr.ingest.writer as writer

    monkeypatch.setattr(segments, "CHUNK", 1000)
    monkeypatch.setattr(writer, "CHUNK", 1000)
    monkeypatch.setattr(segments, "SYNC_BYTES", 2000)
    root, n = tmp_path / "d", 60
    with queued(root, stop_s=1, flush_interval_s=60) as q:
        with q._more:  # 写盘线程取走之前先全部入队
            for i in range(n):
                q.append({"kind": "note", "raw": "x" * 900, "received_at_ns": i})
        began = time.monotonic()
        if slow == "sync":
            real = segments.sync
            monkeypatch.setattr(segments, "sync", lambda fd: (time.sleep(0.1), real(fd)))
        else:
            put = q._store.write
            monkeypatch.setattr(q._store, "write", lambda x: (time.sleep(0.05), put(x)))
    assert time.monotonic() - began > 2
    assert [r["received_at_ns"] for r in rows(root)] == list(range(n))
    with contextlib.closing(SegmentStore(root, environment="synthetic")) as s:
        listed = s.db.execute("SELECT * FROM raw_segments").fetchall()
    for p in root.glob("manifest.sqlite3*"):
        p.unlink()
    with contextlib.closing(SegmentStore(root, environment="synthetic")) as s:
        assert s.db.execute("SELECT * FROM raw_segments").fetchall() == listed and len(listed) == 1


def test_g1_109_02_a_large_record_over_the_threshold_is_synced_in_parts(tmp_path, monkeypatch):
    """已有将满一次的未刷数据，再来一条远超阈值的记录。慢盘按实际未刷的字节数耗时：每次刷盘都有上限，全部排空。"""
    monkeypatch.setattr(segments, "CHUNK", 1000)
    monkeypatch.setattr(segments, "SYNC_BYTES", 8000)
    root, held, real = tmp_path / "d", [], segments.sync
    with queued(root, stop_s=0.8, flush_interval_s=60) as q:
        store = q._store

        def sync(fd):
            held.append(store._unsynced)
            time.sleep(store._unsynced / 20_000)  # 每秒 2 万字节，一次刷完约需 2 秒
            real(fd)

        monkeypatch.setattr(segments, "sync", sync)
        with q._more:
            for i in range(7):
                q.append({"kind": "note", "raw": "x" * 900, "received_at_ns": i})
            q.append({"kind": "note", "raw": "y" * 32_000, "received_at_ns": 7})
        began = time.monotonic()
    assert time.monotonic() - began > 1.5 and 8000 <= max(held) < 8000 + 1000
    assert [len(r["raw"]) for r in rows(root)] == [900] * 7 + [32_000]
    listed = []
    for _ in range(2):
        with contextlib.closing(SegmentStore(root, environment="synthetic")) as s:
            listed.append(s.db.execute("SELECT * FROM raw_segments").fetchall())
        for p in root.glob("manifest.sqlite3*"):
            p.unlink()
    assert listed[0] == listed[1] and len(listed[0]) == 1


def test_g1_109_02_one_record_larger_than_a_block_also_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(segments, "CHUNK", 1000)
    with SegmentStore(tmp_path / "d", environment="synthetic") as s:
        s.append({"kind": "note", "raw": "y" * 5000, "received_at_ns": 1})
        assert s.progress >= 5
        s.seal()
        assert s.progress >= 12  # 读回同样逐块计
    assert [len(r["raw"]) for r in rows(tmp_path / "d")] == [5000]


def test_a_segment_that_reads_back_differently_is_not_sealed(tmp_path):
    with pytest.raises(StoreFailed, match="读回的内容与写入的不符"), SegmentStore(tmp_path / "d", environment="synthetic") as s:
        s.append({"kind": "note", "raw": "aaaa", "received_at_ns": 1})
        s.flush()
        data = s._path.read_bytes()
        with open(s._path, "r+b") as f:  # 磁盘上的字节被改动，行数与格式都不变
            f.seek(data.index(b"aaaa"))
            f.write(b"b")
        s.seal()


def test_g1_109_04_checks_follow_a_burst_even_when_nothing_else_arrives(tmp_path):
    """突发后静默：首帧之后至多 0.05 秒就做各项检查，不等满刷盘间隔（这里为 30 秒）。快照检查到期才发，到期后有帧即发。"""

    async def go(store):
        r = Recorder(store, [M], port=1, subscription_id="x", flush_interval_s=30, snapshot_interval_s=0.5)
        frames, asked, looks = asyncio.Queue(), [], []
        type(store).full = property(lambda self: looks.append(time.monotonic()))

        class Socket:
            recv = staticmethod(frames.get)

            async def send(self, text):
                m = json.loads(text)
                if m["cmd"] == "subscribe":
                    channel = m["params"]["channels"][0]
                    frames.put_nowait(json.dumps({"id": m["id"], "type": "subscribed", "msg": {"channel": channel, "sid": ["orderbook_delta", "trade", "market_lifecycle_v2"].index(channel) + 1}}))
                    if channel == "orderbook_delta":
                        frames.put_nowait(json.dumps(snapshot(1, M, 1)))
                else:
                    asked.append((time.monotonic(), m["params"]["action"]))

        async def delta(seq):
            frames.put_nowait(json.dumps({"type": "orderbook_delta", "sid": 1, "seq": seq, "msg": {"market_ticker": M, "price_dollars": "0.4000", "delta_fp": "1.00", "side": "yes"}}))
            await until(lambda: r.state.last_seq == seq)

        began = time.monotonic()
        task = asyncio.create_task(r._session(Socket()))
        await until(lambda: r._recovered)
        await delta(2)
        await delta(3)
        seen = len(looks)
        async with asyncio.timeout(5):
            while len(looks) == seen:
                await asyncio.sleep(0.005)
        for seq in range(4, 10**4):
            await delta(seq)
            await asyncio.sleep(0.01)
            if asked:
                break
        ((at, action),) = asked
        assert action == "get_snapshot" and at - began >= 0.5
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    class Watched(SegmentStore):
        pass

    with Watched(tmp_path / "d", environment="synthetic") as store:
        asyncio.run(go(store))


def test_connections_share_one_segment_counter(tmp_path):
    """两路同时录制，合计达到上限封一次，不再紧跟一个很小的段。"""

    async def go(q, port):
        async with recording(q, port) as recorders:
            for r in recorders:
                r.records_per_segment = 60
            await asyncio.sleep(1.5)

    with exchange() as port, queued(tmp_path / "d") as q:
        asyncio.run(go(q, port))
    reader = SegmentReader(tmp_path / "d")
    sizes = [len(list(reader.segment(n))) for n in reader.segments]
    assert len(sizes) >= 4 and all(x >= 60 for x in sizes[1:-2])  # 首段在改上限之前，末两段由断开封出
