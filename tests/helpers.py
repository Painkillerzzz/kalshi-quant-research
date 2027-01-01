"""合成夹具与本机模拟服务器。"""

import contextlib
import json
import os
import subprocess
import sys
import threading
from functools import cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer
from urllib.parse import parse_qsl, urlsplit

HERE = Path(__file__).parent


def encode_body(body) -> bytes:
    return body.encode() if isinstance(body, str) else json.dumps(body).encode()


@contextlib.contextmanager
def btc15m_samples_read_once():
    """内容相同的样本集只解析一次，参数相同的合成环境只生成一次：各用例多是复制同一份再换标签，逐个重来占去大半时间。

    样本不可变，列表与对照表每次另给一份。合成环境的内容不可变，scenarios 是字典，用例不得改写。
    """
    from kqr.samples.btc15m import develop, synthetic

    read, kept = develop.samples, {}
    world = synthetic.world

    def samples(d):
        key = d.manifest["dataset_sha256"]
        if key not in kept:
            kept[key] = read(d)
        rows, restored = kept[key]
        return list(rows), dict(restored)

    samples.uncached = read
    develop.samples, synthetic.world = samples, cache(world)
    try:
        yield
    finally:
        develop.samples, synthetic.world = read, world


@contextlib.contextmanager
def btc15m_coarse_grid():
    """回放改为每分钟一次决策，样本只留能落在格点上的五个剩余时刻。决策次数为六分之一，预测者、轮次与情景不减。

    收盘前 30 秒与 10 秒、每 10 秒一次决策的完整路径由 test_btc15m_tail.py 覆盖。
    """
    import pytest

    from kqr.samples.btc15m import desk, develop, slices

    left = (840, 600, 300, 120, 60)
    with pytest.MonkeyPatch.context() as m:
        for module in (slices, desk, develop):
            m.setattr(module, "REMAINING_S", left)
        m.setattr(desk, "STEP_NS", 60 * 10**9)
        yield len(left)


class LocalServer(ThreadingHTTPServer):
    """不做名称反查。标准库绑定时会用 socket.getfqdn 求 server_name，macOS 执行机上每个进程首次要等约 35 秒；这里用不到主机名。"""

    def server_bind(self):
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


@contextlib.contextmanager
def http_server(respond):
    """respond(path, params, n) -> (status, headers, body)。产出 (端口, 收到的请求列表)。

    头里自带 Content-Length 即以它为准，可声明得比正文长，造成中断；body 可调用时，声明有正文，发完头后调用它，不发正文。
    """
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            u = urlsplit(self.path)
            seen.append((self.command, u.path, dict(parse_qsl(u.query)), dict(self.headers)))
            status, headers, body = respond(u.path.removeprefix("/trade-api/v2"), dict(parse_qsl(u.query)), len(seen))
            data = b"" if callable(body) else encode_body(body)
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            if "Content-Length" not in headers:
                self.send_header("Content-Length", "100" if callable(body) else str(len(data)))
            self.end_headers()
            if callable(body):
                body()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    s = LocalServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=s.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    try:
        yield s.server_port, seen
    finally:
        s.shutdown()
        s.server_close()


def market(ticker, **kw):
    return {"ticker": ticker, "event_ticker": "SYN-E", "market_type": "binary", "close_time": "2030-01-01T15:00:00Z",
            "floor_strike": 60000, "status": "active", "open_interest_fp": "1.00", **kw}


class Tape:
    """按相对秒构造原始记录。"""

    def __init__(self):
        self.rows = []

    def add(self, t, kind, conn="c1", **kw):
        n = len(self.rows)
        rec = {"kind": kind, "source": "kalshi_ws", "environment": "synthetic", "connection_instance_id": conn,
               "received_at_ns": int(t * 10**9), "ingest_seq": n, "raw_ref": f"t:{n}", **kw}
        self.rows.append(rec)
        return rec

    def open(self, t, conn="c1", sid=1):
        self.add(t, "ws_open", conn)
        self.frame(t, {"type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": sid}}, conn)

    def frame(self, t, msg, conn="c1"):
        from kqr.core.canonical import sha256

        raw = msg if isinstance(msg, str) else json.dumps(msg)
        return self.add(t, "ws_frame", conn, raw=raw, raw_sha256=sha256(raw))

    def snap(self, t, seq, m, conn="c1", sid=1, yes=(("0.4000", "10.00"),)):
        return self.frame(t, snapshot(seq, m, sid, yes), conn)

    def delta(self, t, seq, m, conn="c1", sid=1, d="1.00"):
        body = delta(seq, m, sid, d)
        body["msg"]["ts_ms"] = int(t * 1000)  # 及时送达
        return self.frame(t, body, conn)


def snapshot(seq, m, sid=1, yes=(("0.4000", "10.00"),)):
    body = {"market_ticker": m, "market_id": "", "clock": seq}
    if yes:
        body["yes_dollars_fp"] = [list(x) for x in yes]
    return {"type": "orderbook_snapshot", "sid": sid, "seq": seq, "msg": body}


def delta(seq, m, sid=1, d="1.00"):
    return {"type": "orderbook_delta", "sid": sid, "seq": seq,
            "msg": {"market_ticker": m, "market_id": "", "clock": seq, "price_dollars": "0.4000", "delta_fp": d, "side": "yes"}}


def child(script, *args):
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(HERE.parent / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    who = {"user": 65534, "group": 65534, "extra_groups": []} if os.geteuid() == 0 else {}
    return subprocess.run([sys.executable, str(HERE / script), *map(str, args)], env=env, cwd="/", capture_output=True, text=True, **who)


def trade(tid, seq, m="SYN-M1", price="0.5500", sid=2, ts_ms=1893509460123):
    return {"type": "trade", "sid": sid, "seq": seq, "msg": {"trade_id": tid, "market_ticker": m, "yes_price_dollars": price,
            "count_fp": "1.00", "taker_outcome_side": "yes", "ts_ms": ts_ms}}  # fmt: skip


PAIRS = 300


def trade_records():
    """两路冗余各录一遍同样的成交，乱序到达；每 50 笔有一笔两路价格不同。同一笔的两份相隔半程，小批时必落在不同批次。"""
    from kqr.core.canonical import sha256

    for n in range(2 * PAIRS):
        lane, i = divmod(n, PAIRS)
        raw = json.dumps(trade(f"t{i * 7919 % PAIRS:04}", i + 1, price="0.5600" if lane and i % 50 == 0 else "0.5500"))
        yield {"kind": "ws_frame", "source": "kalshi_ws", "environment": "synthetic", "connection_instance_id": f"c{lane}", "received_at_ns": 1,
               "ingest_seq": n, "raw_ref": f"r:{n}", "raw": raw, "raw_sha256": sha256(raw)}  # fmt: skip
