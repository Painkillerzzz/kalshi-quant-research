"""录制端的吞吐与延迟：本机回环、合成增量、TLS，含接收、连续性核对、编号、写盘、刷盘与封段。不含真实网络，只用于比较改动前后。

分开给出两个时长：receive 从放行首条增量到收完末条；durable 到全部落盘、末段封出为止。磁盘跟不上时，前者看不出来。
结束后独立读回：增量序号须恰为 2、3、…，清单与段文件相符，否则报错，不给出数字。
--rate 为每秒推送帧数，缺省为尽快推送，此时延迟主要是排队，只看吞吐；给出低于上限的速率时延迟才有意义。

TLS 不可省：每解一条 TLS 记录都要释放并重新取得解释器锁，另一线程若在做纯 Python 计算，接收会因此慢几十倍。

python tools/bench_receive.py --frames 220000
python tools/bench_receive.py --frames 120000 --rate 8000
"""

import argparse
import asyncio
import datetime
import ipaddress
import json
import logging
import multiprocessing
import os
import resource
import sqlite3
import ssl
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from cryptography import x509  # noqa: E402
from cryptography.hazmat.primitives import hashes, serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ec  # noqa: E402
from websockets.asyncio.server import serve  # noqa: E402

from kqr.ingest.segments import SegmentReader, SegmentStore  # noqa: E402
from kqr.ingest.writer import BackgroundStore  # noqa: E402
from kqr.ingest.ws import Recorder  # noqa: E402

M = "SYN-M1"
SIDS = {"orderbook_delta": 1, "trade": 2, "market_lifecycle_v2": 3}


def certificate(folder: Path) -> Path:
    """只供本机回环的临时自签证书，与私钥同放一个文件。"""
    key, name = ec.generate_private_key(ec.SECP256R1()), x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "bench")])
    now = datetime.datetime.now(datetime.UTC)
    made = x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key()).serial_number(1).not_valid_before(now - datetime.timedelta(1)).not_valid_after(now + datetime.timedelta(1))
    made = made.add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), False).add_extension(x509.BasicConstraints(True, None), True).sign(key, hashes.SHA256())
    path = folder / "bench.pem"
    path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()) + made.public_bytes(serialization.Encoding.PEM))
    return path


def exchange(ports, go, frames: int, rate: float, pem: str, missing: int | None) -> None:
    """在另一进程里推送，不与录制端抢处理器。首帧等录制端放行，计时因此不漏掉开头。missing 为不发出的序号，供测试。"""
    heads = [(n + 2, json.dumps({"type": "orderbook_delta", "sid": 1, "seq": n + 2, "msg": {"market_ticker": M, "price_dollars": f"0.{n % 98 + 1:02d}00", "delta_fp": "12.00", "side": "yes"}})[:-2]) for n in range(frames)]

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
                await asyncio.to_thread(go.wait)
                began = time.perf_counter()
                for i, (seq, head) in enumerate(heads):
                    if rate and i % 20 == 0:
                        await asyncio.sleep(max(0.0, began + i / rate - time.perf_counter()))
                    if seq != missing:
                        await ws.send(f'{head}, "ts_ms": {time.time_ns() // 10**6}}}}}')

    logging.getLogger("websockets").setLevel(logging.CRITICAL)  # 录制端收完即断开，不算故障

    async def main():
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(pem)
        async with serve(session, "127.0.0.1", 0, ssl=tls) as s:
            ports.put(s.sockets[0].getsockname()[1])
            await asyncio.Future()

    asyncio.run(main())


def measure(frames: int, *, rate: float = 0, timeout_s: float = 600, missing: int | None = None) -> dict:
    """接收阶段超过 timeout_s，或任何一步失败，都报错，不一直等。其后的排空、清理与读回不另设期限。"""
    context = multiprocessing.get_context("spawn")
    ports, go = context.Queue(), context.Event()
    limit = time.monotonic() + timeout_s

    async def receive(store):
        port = ports.get(timeout=min(60, timeout_s))
        r = Recorder(store, [M], port=port, subscription_id="bench")
        r._loopback = f"wss://127.0.0.1:{port}"
        task = asyncio.create_task(r.run())
        stall = 0.0

        async def reach(seq):
            nonlocal stall
            while r.state.last_seq is None or r.state.last_seq < seq:
                if task.done():
                    task.result()
                    raise RuntimeError("录制提前结束")
                if time.monotonic() > limit:
                    raise TimeoutError(f"{timeout_s:g} 秒内只收到序号 {r.state.last_seq}，应到 {seq}")
                due = time.perf_counter() + 0.002
                await asyncio.sleep(0.002)
                stall = max(stall, time.perf_counter() - due)

        try:
            await reach(1)
            stall, began, used = 0.0, time.perf_counter(), time.process_time()
            go.set()
            await reach(frames + 1)
            return began, time.perf_counter() - began, time.process_time() - used, stall
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    with tempfile.TemporaryDirectory() as d:
        trusted = os.environ.get("SSL_CERT_FILE")
        os.environ["SSL_CERT_FILE"] = pem = str(certificate(Path(d)))
        peer = context.Process(target=exchange, args=(ports, go, frames, rate, pem, missing), daemon=True)
        try:
            peer.start()
            root = Path(d) / "d"
            with SegmentStore(root, environment="synthetic") as store, BackgroundStore(store, lambda *_: None) as queue:
                began, seconds, cpu, stall = asyncio.run(receive(queue))
            durable = time.perf_counter() - began
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // (2**20 if sys.platform == "darwin" else 1024)  # 读回之前取，不计核对所用
            delays, segments = check(root, frames)
        finally:
            go.set()
            if trusted is None:
                del os.environ["SSL_CERT_FILE"]
            else:
                os.environ["SSL_CERT_FILE"] = trusted
            if peer.pid is not None:  # 可能没有启动成功
                peer.terminate()
                peer.join()
    at = lambda q: delays[min(len(delays) - 1, int(q * len(delays)))]  # noqa: E731
    return {
        "frames": frames, "segments": segments, "receive_s": round(seconds, 2), "durable_s": round(durable, 2), "received_per_s": round(frames / seconds), "durable_per_s": round(frames / durable),
        "cpu_us_per_frame": round(cpu / frames * 1e6, 1), "longest_stall_ms": round(stall * 1000), "delay_ms": {"p50": at(0.5), "p95": at(0.95), "p99": at(0.99), "max": delays[-1]}, "peak_rss_mib": peak,
    }  # fmt: skip


def check(root: Path, frames: int) -> tuple[list[int], int]:
    """由段文件读回，与录制端的计数无关。返回各帧的延迟（毫秒，已排序）与段数。"""
    reader, seqs, delays, sizes = SegmentReader(root), [], [], {}
    for name in reader.segments:
        n = 0
        for rec in reader.segment(name):
            n += 1
            m = json.loads(rec["raw"]) if rec["kind"] == "ws_frame" else {}
            if m.get("type") == "orderbook_delta":
                seqs.append(m["seq"])
                delays.append(rec["received_at_ns"] // 10**6 - m["msg"]["ts_ms"])
        sizes[name] = n
    if seqs != list(range(2, frames + 2)):
        raise RuntimeError(f"读回 {len(seqs)} 条增量，应为 {frames} 条且序号连续")
    db = sqlite3.connect(root / "manifest.sqlite3")
    listed = dict(db.execute("SELECT sha256, records FROM raw_segments"))
    db.close()
    if listed != sizes or reader.unsealed or reader.damaged_spans():
        raise RuntimeError("清单与段文件不符，或仍有未封、损坏的段")
    return sorted(delays), len(sizes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="测量录制端的吞吐与延迟")
    p.add_argument("--frames", type=int, default=60_000)
    p.add_argument("--rate", type=float, default=0, help="每秒推送帧数，0 为尽快")
    p.add_argument("--timeout", type=float, default=600, help="接收阶段最多等多少秒")
    a = p.parse_args()
    print(json.dumps(measure(a.frames, rate=a.rate, timeout_s=a.timeout)))
