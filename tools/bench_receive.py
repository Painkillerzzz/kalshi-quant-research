"""录制端满载时每秒能收多少帧：本机回环、合成增量，含接收、连续性核对、编号、写盘与刷盘。不含 TLS 与真实网络，只用于比较改动前后。

python tools/bench_receive.py --frames 60000
"""

import argparse
import asyncio
import json
import multiprocessing
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from websockets.asyncio.server import serve  # noqa: E402

from kqr.ingest.segments import SegmentStore  # noqa: E402
from kqr.ingest.writer import BackgroundStore  # noqa: E402
from kqr.ingest.ws import Recorder  # noqa: E402

M = "SYN-M1"
SIDS = {"orderbook_delta": 1, "trade": 2, "market_lifecycle_v2": 3}


def exchange(ports, frames: int) -> None:
    """在另一进程里尽快推送，不与录制端抢处理器。"""
    deltas = [json.dumps({"type": "orderbook_delta", "sid": 1, "seq": n + 2, "msg": {"market_ticker": M, "price_dollars": f"0.{n % 98 + 1:02d}00", "delta_fp": "12.00", "side": "yes", "ts_ms": 1893456000000 + n}}) for n in range(frames)]

    async def session(ws):
        async for text in ws:
            m = json.loads(text)
            if m["cmd"] != "subscribe":
                continue
            channel = m["params"]["channels"][0]
            await ws.send(json.dumps({"id": m["id"], "type": "subscribed", "msg": {"channel": channel, "sid": SIDS[channel]}}))
            if channel == "orderbook_delta":
                await ws.send(json.dumps({"type": "orderbook_snapshot", "sid": 1, "seq": 1, "msg": {"market_ticker": M, "yes_dollars_fp": [["0.5000", "1.00"]]}}))
            elif channel == "market_lifecycle_v2":  # 最后一个订阅，此后只有行情
                for d in deltas:
                    await ws.send(d)

    async def main():
        async with serve(session, "127.0.0.1", 0) as s:
            ports.put(s.sockets[0].getsockname()[1])
            await asyncio.Future()

    asyncio.run(main())


def measure(frames: int) -> dict:
    context = multiprocessing.get_context("spawn")
    ports = context.Queue()
    peer = context.Process(target=exchange, args=(ports, frames), daemon=True)
    peer.start()

    async def go(store):
        r = Recorder(store, [M], port=ports.get(timeout=60), subscription_id="bench")
        task = asyncio.create_task(r.run())
        while r.state.last_seq is None:
            await asyncio.sleep(0.001)
        began, used = time.perf_counter(), time.process_time()
        while r.state.last_seq < frames + 1 and not task.done():
            await asyncio.sleep(0.005)
        seconds, cpu = time.perf_counter() - began, time.process_time() - used
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return {"frames": frames, "received": r.state.last_seq - 1, "frames_per_s": round(frames / seconds), "cpu_us_per_frame": round(cpu / frames * 1e6, 1)}

    try:
        with tempfile.TemporaryDirectory() as d, SegmentStore(Path(d) / "d", environment="synthetic") as store, BackgroundStore(store, lambda *_: None) as queue:
            return asyncio.run(go(queue))
    finally:
        peer.terminate()
        peer.join()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="测量录制端满载吞吐")
    p.add_argument("--frames", type=int, default=60_000)
    print(json.dumps(measure(p.parse_args().frames)))
