"""写盘线程：磁盘再慢也不拖住接收，次序、内容与持久化边界同直接写盘。"""

import asyncio
import contextlib
import errno
import json
import os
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
    late, seqs = [], {}
    for r in rows(tmp_path / "d"):
        m = json.loads(r["raw"]) if r["kind"] == "ws_frame" else {}
        if m.get("type") == "orderbook_delta":
            late.append(r["received_at_ns"] / 1e9 - m["msg"]["ts_ms"] / 1e3)
            seqs.setdefault(r["connection_instance_id"], []).append(m["seq"])
    assert len(seqs) == 2 and all(s == list(range(2, len(s) + 2)) for s in seqs.values())
    assert max(late) < held_s / 2 if background else max(late) > held_s / 2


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


def test_a_full_queue_waits_for_the_disk_and_drops_nothing(tmp_path, disk):
    done = threading.Event()
    with queued(tmp_path / "d", limit_bytes=20_000) as q:
        with disk.held():
            q.append({"kind": "note", "received_at_ns": 0})
            assert disk.waiting.wait(WAIT)

            def more():
                for i in range(1, 1000):
                    q.append({"kind": "note", "received_at_ns": i})
                done.set()

            t = threading.Thread(target=more, daemon=True)
            t.start()
            assert not done.wait(0.2) and q.pending()[1] < 21_000
        assert done.wait(WAIT)
        t.join()
    assert [r["received_at_ns"] for r in rows(tmp_path / "d")] == list(range(1000))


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


def test_failure_while_waiting_for_room_wakes_the_receiver(tmp_path, disk):
    with contextlib.suppress(StoreFailed), queued(tmp_path / "d", limit_bytes=1) as q:
        q.append({"kind": "note", "received_at_ns": 0})
        while q.pending()[0]:
            time.sleep(0.005)
        with disk.held():
            q.append({"kind": "note", "received_at_ns": 0})
            assert disk.waiting.wait(WAIT)
            q.append({"kind": "note", "received_at_ns": 1})
            disk.error = OSError(errno.EIO, "I/O error")
            threading.Timer(0.1, disk.free.set).start()
            with pytest.raises(StoreFailed):
                q.append({"kind": "note", "received_at_ns": 2})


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
