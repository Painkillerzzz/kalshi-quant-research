"""录制端满载时每秒能收多少帧：本机回环、合成增量、TLS，含接收、连续性核对、编号、写盘、刷盘与封段；并给出其间事件循环最长一次停顿。不含真实网络，只用于比较改动前后。

TLS 不可省：每解一条 TLS 记录都要释放并重新取得解释器锁，另一线程若在做纯 Python 计算，接收会因此慢几十倍。

python tools/bench_receive.py --frames 60000
"""

import argparse
import asyncio
import datetime
import ipaddress
import json
import multiprocessing
import os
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

from kqr.ingest.segments import SegmentStore  # noqa: E402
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


def exchange(ports, frames: int, pem: str) -> None:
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
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(pem)
        async with serve(session, "127.0.0.1", 0, ssl=tls) as s:
            ports.put(s.sockets[0].getsockname()[1])
            await asyncio.Future()

    asyncio.run(main())


def measure(frames: int) -> dict:
    context = multiprocessing.get_context("spawn")
    ports = context.Queue()
    async def go(store):
        port = ports.get(timeout=60)
        r = Recorder(store, [M], port=port, subscription_id="bench")
        r._loopback = f"wss://127.0.0.1:{port}"
        task = asyncio.create_task(r.run())
        while r.state.last_seq is None:
            await asyncio.sleep(0.001)
        began, used = time.perf_counter(), time.process_time()
        stall = 0.0
        while r.state.last_seq < frames + 1 and not task.done():
            due = time.perf_counter() + 0.002
            await asyncio.sleep(0.002)
            stall = max(stall, time.perf_counter() - due)
        seconds, cpu = time.perf_counter() - began, time.process_time() - used
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return {"frames": frames, "received": r.state.last_seq - 1, "frames_per_s": round(frames / seconds), "cpu_us_per_frame": round(cpu / frames * 1e6, 1), "longest_stall_ms": round(stall * 1000)}

    with tempfile.TemporaryDirectory() as d:
        os.environ["SSL_CERT_FILE"] = pem = str(certificate(Path(d)))
        peer = context.Process(target=exchange, args=(ports, frames, pem), daemon=True)
        peer.start()
        try:
            with SegmentStore(Path(d) / "d", environment="synthetic") as store, BackgroundStore(store, lambda *_: None) as queue:
                return asyncio.run(go(queue))
        finally:
            del os.environ["SSL_CERT_FILE"]
            peer.terminate()
            peer.join()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="测量录制端满载吞吐")
    p.add_argument("--frames", type=int, default=60_000)
    print(json.dumps(measure(p.parse_args().frames)))
