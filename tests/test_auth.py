"""认证录制。密钥全部是测试时现生成的合成密钥，服务器在本机。"""

import asyncio
import base64
import contextlib
import errno
import itertools
import json
import logging
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
import traceback
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qsl, urlsplit

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, rsa
from helpers import HERE, snapshot
from websockets.asyncio.server import serve

import kqr.core.durable as durable
from kqr.catalog.contracts import ContractTable
from kqr.catalog.markets import PageError
from kqr.core.canonical import utc_ns
from kqr.ingest.auth import KeyRefused, load_signer
from kqr.ingest.live import Live, LiveConfig, due, main
from kqr.ingest.rest import WS_PATH, Endpoint, ReadClient, RequestFailed, RequestRefused
from kqr.ingest.scopes import ScopeRefused
from kqr.ingest.segments import SegmentReader, SegmentStore, StoreFailed, load_segment
from kqr.ingest.ws import CaptureStopped, Recorder
from kqr.standard.continuity import Continuity
from kqr.standard.quality import quality_report

KEY_ID = "synthetic-key-0001"


@pytest.fixture(autouse=True)
def plenty_of_space(monkeypatch):
    """提醒线默认 15 GB。结果不得取决于运行测试的机器还剩多少空间；要测不足时各自另设。"""
    import kqr.ingest.live as mod

    monkeypatch.setattr(mod.shutil, "disk_usage", lambda p: type("U", (), {"free": 50e9}))


FAST = {"flush_interval_s": 0.02, "base_delay_s": 0.01}
NS = 10**9
RSA_KEY = rsa.generate_private_key(65537, 2048)
ED_KEY = ed25519.Ed25519PrivateKey.generate()


def pem(key, encryption=None):
    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, encryption or serialization.NoEncryption())


@pytest.fixture
def keys(tmp_path):
    """返回一个函数，写出密钥目录。"""

    def write(key=ED_KEY, key_id=KEY_ID, raw=None):
        d = tmp_path / "keys"
        d.mkdir(mode=0o700, exist_ok=True)
        for name, data in (("key_id", key_id.encode()), ("private_key.pem", raw or pem(key))):
            (d / name).write_bytes(data)
            (d / name).chmod(0o600)
        return d

    return write


def verify(key, headers, path):
    text = f"{headers['KALSHI-ACCESS-TIMESTAMP']}GET{path}".encode()
    signature = base64.b64decode(headers["KALSHI-ACCESS-SIGNATURE"])
    if isinstance(key, rsa.RSAPrivateKey):
        key.public_key().verify(signature, text, padding.PSS(padding.MGF1(hashes.SHA256()), 32), hashes.SHA256())
    else:
        key.public_key().verify(signature, text)


# ---- 本地密钥 ----


@pytest.mark.parametrize("key", [ED_KEY, RSA_KEY])
def test_signature_matches_documented_scheme(keys, key):
    s = load_signer(keys(key, KEY_ID + "\n"), clock=lambda: 1_893_509_460_123_456_789)
    h = s.headers(WS_PATH)
    assert h["KALSHI-ACCESS-TIMESTAMP"] == "1893509460123" and h["KALSHI-ACCESS-KEY"] == KEY_ID
    verify(key, h, WS_PATH)
    with pytest.raises(RequestRefused):
        s.headers("/trade-api/v2/markets?limit=1")
    assert KEY_ID not in repr(s) and KEY_ID not in repr(ReadClient(Endpoint("prod"), s))


def test_unsafe_storage_is_refused(keys, tmp_path):
    d = keys()
    load_signer(d)
    for target, mode in ((d, 0o750), (d / "key_id", 0o644), (d / "private_key.pem", 0o640)):
        before = target.stat().st_mode
        target.chmod(mode)
        with pytest.raises(KeyRefused, match="权限"):
            load_signer(d)
        target.chmod(before)
    link = tmp_path / "link"
    link.symlink_to(d)
    with pytest.raises(KeyRefused):
        load_signer(link)
    real = tmp_path / "elsewhere.pem"
    (d / "private_key.pem").rename(real)
    (d / "private_key.pem").symlink_to(real)
    with pytest.raises(KeyRefused):
        load_signer(d)
    (d / "private_key.pem").unlink()
    os.mkfifo(d / "private_key.pem", 0o600)
    with pytest.raises(KeyRefused):  # 不阻塞
        load_signer(d)
    with pytest.raises(KeyRefused):
        load_signer(tmp_path / "missing")
    (tmp_path / ".git").mkdir()
    with pytest.raises(KeyRefused, match="仓库"):
        load_signer(keys_after(d))


def keys_after(d):
    (d / "private_key.pem").unlink()
    (d / "private_key.pem").write_bytes(pem(ED_KEY))
    (d / "private_key.pem").chmod(0o600)
    return d


def test_unusable_keys_are_refused_without_echoing_them(keys):
    secret = "SECRET-CONTENT"
    cases = [
        {"raw": b"\n".join([pem(ED_KEY).splitlines()[0], secret.encode(), pem(ED_KEY).splitlines()[-1]])},
        {"raw": pem(ED_KEY, serialization.BestAvailableEncryption(b"x"))},
        {"key": ec.generate_private_key(ec.SECP256R1())},
        {"key": rsa.generate_private_key(65537, 1024)},
        {"raw": b"x" * 20_000},
        {"key_id": f"{secret}\r\nX-Injected: 1"},
        {"key_id": ""},
    ]
    for case in cases:
        with pytest.raises(KeyRefused) as e:
            load_signer(keys(**case))
        assert secret not in "".join(traceback.format_exception(e.value))


def test_live_hosts_are_fixed():
    assert Endpoint("prod").websocket_url() == "wss://external-api-ws.kalshi.com/trade-api/ws/v2"
    assert Endpoint("demo").websocket_url() == "wss://external-api-ws.demo.kalshi.co/trade-api/ws/v2"


# ---- 模拟交易所：同一端口提供 REST 与行情，逐次核对签名 ----


def iso(ns):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ns // NS))


class Exchange:
    def __init__(self, key=ED_KEY, scopes=("read",)):
        self.key, self.scopes, self.rows = key, list(scopes), []
        self.rest, self.shakes, self.commands = [], [], []
        self.books, self.feeds = [], []  # 订阅了盘口的连接；订阅了全市场消息的连接
        self.spoil = lambda series, body: body  # 目录响应正文 → 实际发出的正文
        self.refuse = lambda n: None  # 第 n 次握手 → 状态码、(状态码, 头) 或 None

    def signed(self, headers, path):
        try:
            verify(self.key, headers, path)
        except Exception:
            return False
        return headers["KALSHI-ACCESS-KEY"] == KEY_ID and abs(int(headers["KALSHI-ACCESS-TIMESTAMP"]) - time.time() * 1000) < 30_000

    def process(self, conn, request):
        u, h = urlsplit(request.path), request.headers
        if u.path == WS_PATH:
            self.shakes.append(dict(h.raw_items()))
            refusal = self.refuse(len(self.shakes)) if self.signed(h, WS_PATH) else 401
            if refusal is None:
                return None
            status, extra = refusal if isinstance(refusal, tuple) else (refusal, {})
            body = "{}"
        else:
            self.rest.append((u.path, dict(parse_qsl(u.query)), dict(h.raw_items())))
            status, extra = 200, {}
            if u.path.endswith("/api_keys"):
                ok = self.signed(h, u.path)
                status, body = (200, {"api_keys": [{"api_key_id": KEY_ID, "name": "x", "scopes": self.scopes}]}) if ok else (401, {})
            elif u.path.endswith("/orderbook"):
                body = {"orderbook_fp": {"yes_dollars": [["0.4000", "10.00"]], "no_dollars": []}}
            else:
                series = dict(parse_qsl(u.query))["series_ticker"]
                body = {"markets": [r for r in self.rows if r["ticker"].startswith(series)], "cursor": ""}
                body = self.spoil(series, json.dumps(body))
            body = body if isinstance(body, str) else json.dumps(body)
        r = conn.respond(HTTPStatus(status), body)
        for k, v in extra.items():
            r.headers[k] = v
        return r

    async def quotes(self, ws):
        seq, names = 0, []
        async for text in ws:
            c = json.loads(text)
            self.commands.append(c)
            p = c["params"]
            if c["cmd"] == "subscribe" and p["channels"] == ["orderbook_delta"]:
                names = p["market_tickers"]
                self.books.append(ws)
                await ws.send(json.dumps({"id": c["id"], "type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": 1}}))
            elif c["cmd"] == "subscribe":
                if p["channels"] == ["market_lifecycle_v2"]:
                    self.feeds.append(ws)
                await ws.send(json.dumps({"id": c["id"], "type": "subscribed", "msg": {"channel": p["channels"][0], "sid": 2}}))
                continue
            for m in p.get("market_tickers", names):
                seq += 1
                await ws.send(json.dumps(snapshot(seq, m)))

    def subscribed(self):
        """已发出盘口订阅的连接数。此时客户端必已记下 ws_open；握手完成时则未必。"""
        return sum(c["cmd"] == "subscribe" and c["params"]["channels"] == ["orderbook_delta"] for c in self.commands)

    def list(self, *events):
        """(事件, [市场], 开盘偏移秒, 收盘偏移秒)"""
        now = time.time_ns()
        self.rows = [{"ticker": m, "event_ticker": e, "status": "active", "open_time": iso(now + a * NS), "close_time": iso(now + b * NS)} for e, ms, a, b in events for m in ms]

    @contextlib.asynccontextmanager
    async def serving(self):
        async with serve(self.quotes, "127.0.0.1", 0, process_request=self.process) as srv:
            yield srv.sockets[0].getsockname()[1]


async def proven(port, signer):
    c = ReadClient(Endpoint("synthetic", port), signer, base_delay_s=0.01)
    await asyncio.to_thread(c.require_read_only)
    return c


def opened(root):
    return [r["subscription_id"] for r in SegmentReader(root).records() if r["kind"] == "ws_open"]


async def until(condition, timeout=5):
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("key", [ED_KEY, RSA_KEY])
def test_handshake_is_signed_fresh_each_time_and_nothing_secret_is_stored(tmp_path, keys, key, caplog):
    caplog.set_level(logging.DEBUG)  # 即使全局打开调试日志，也不得记下签名头
    ex, data = Exchange(key), tmp_path / "data"

    async def go():
        async with ex.serving() as port:
            c = await proven(port, load_signer(keys(key)))
            with SegmentStore(data, environment="synthetic") as s:
                r = Recorder(s, ["SYN-A"], client=c, subscription_id="a", max_protocol_failures=2, **FAST)
                task = asyncio.ensure_future(r.run())
                await until(lambda: r._recovered)
                for ws in list(live_connections):
                    await ws.close()
                await until(lambda: len(ex.shakes) == 2 and r._recovered)
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    live_connections, quotes = [], ex.quotes

    async def tracked(ws):
        live_connections.append(ws)
        await quotes(ws)

    ex.quotes = tracked
    asyncio.run(go())
    assert len(ex.shakes) == 2 and all(ex.signed(h, WS_PATH) for h in ex.shakes)
    assert {c["cmd"] for c in ex.commands} <= {"subscribe", "update_subscription"}
    secrets = [KEY_ID, *(h["KALSHI-ACCESS-SIGNATURE"] for h in ex.shakes), *(h["KALSHI-ACCESS-SIGNATURE"] for *_, h in ex.rest if "KALSHI-ACCESS-SIGNATURE" in h)]
    stored = b"".join(p.read_bytes() for p in data.rglob("*") if p.is_file())
    logged = " ".join(x.getMessage() for x in caplog.records if x.name != "websockets.server")  # 模拟服务器自己的日志不算
    assert "asyncio" in {x.name for x in caplog.records}  # 调试日志确实开着
    assert not [x for x in secrets if x.encode() in stored or x in logged]
    assert "KALSHI-ACCESS" not in logged and b"KALSHI-ACCESS" not in stored


@pytest.mark.parametrize("sync_s", [0, 0.2], ids=["正常落盘", "慢落盘"])
def test_bad_frame_while_degraded_then_reconnect(tmp_path, keys, caplog, capsys, monkeypatch, sync_s):
    """成交频道降级期间收到一条坏帧，随后断线重连：只有那一帧不可读，盘口在两条连接上各恢复一次，签名头不进日志。"""
    caplog.set_level(logging.DEBUG)
    sync = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (time.sleep(sync_s), sync(fd))[1])
    ex, data, bad = Exchange(), tmp_path / "data", '{"type": "trade", "x": 1e99999999999999999999}'

    async def quotes(ws):
        first, seq = len(ex.shakes) == 1, 0
        async for text in ws:
            c = json.loads(text)
            name = c["params"].get("channels", [None])[0]
            if name == "trade" and first:
                await ws.send(json.dumps({"id": c["id"], "type": "error", "msg": {"code": 1}}))
                await ws.send(bad)
                continue
            if name:
                await ws.send(json.dumps({"id": c["id"], "type": "subscribed", "msg": {"channel": name, "sid": c["id"]}}))
                book = c["id"] if name == "orderbook_delta" else None
            if name in (None, "orderbook_delta"):
                sid = book if name else sid
                seq += 1
                await ws.send(json.dumps(snapshot(seq, "SYN-A", sid)))
                if first and name is None:  # 坏帧之后的补取
                    await asyncio.sleep(0.1)
                    return await ws.close()

    ex.quotes = quotes

    async def go():
        async with ex.serving() as port:
            c = await proven(port, load_signer(keys()))
            with SegmentStore(data, environment="synthetic") as s:
                r = Recorder(s, ["SYN-A"], client=c, subscription_id="a", **FAST)
                task = asyncio.ensure_future(r.run())
                record, books = r._record, []

                def noted(kind, connection, **x):
                    record(kind, connection, **x)
                    if "orderbook_snapshot" in x.get("raw", ""):
                        books.append(connection)

                r._record = noted
                await until(lambda: len(set(books)) == 2 and len(books) >= 3, timeout=30)  # 三次建簿都已落盘
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(go())
    rows = list(SegmentReader(data).records())
    state = Continuity(["SYN-A"], rows[0]["received_at_ns"])
    healthy = []  # 每次由无簿变为有簿时所在的连接
    for r in rows:
        had = state.markets["SYN-A"].book is not None
        state.feed(r)
        if not had and state.markets["SYN-A"].book is not None:
            healthy.append(r["connection_instance_id"])
    opened_ = [r["connection_instance_id"] for r in rows if r["kind"] == "ws_open"]
    assert len(opened_) == 2 and healthy == [opened_[0], opened_[0], opened_[1]]  # 首次建簿、坏帧后补取、重连后
    assert [r["raw"] for r in rows if r["kind"] == "ws_frame" and r["raw"] == bad] == [bad]
    assert [a["reason"] for a in state.quarantine] == ["unreadable_frame"]
    assert [r["event"] for r in rows if r["kind"] == "ws_event" and r["event"].startswith("channel_")] == ["channel_degraded"]
    assert [x["alert"] for x in notices(capsys)] == ["channel_degraded"]
    logged = " ".join(x.getMessage() for x in caplog.records if x.name != "websockets.server")
    assert "KALSHI-ACCESS" not in logged and not [h for h in ex.shakes if h["KALSHI-ACCESS-SIGNATURE"] in logged]


def test_no_connection_without_proof(tmp_path, keys):
    ex = Exchange(scopes=("read", "write::trade"))

    async def go():
        async with ex.serving() as port:
            c = ReadClient(Endpoint("synthetic", port), load_signer(keys()))
            with pytest.raises(ScopeRefused):
                await asyncio.to_thread(c.require_read_only)
            with SegmentStore(tmp_path / "d", environment="synthetic") as s:
                with pytest.raises(RequestRefused, match="尚未证明"):
                    Recorder(s, ["SYN-A"], client=c, subscription_id="a")
                with pytest.raises(ValueError):
                    Recorder(s, ["SYN-A"], subscription_id="a")
                ex.scopes = ["read"]
                await asyncio.to_thread(c.require_read_only)
                r = Recorder(s, ["SYN-A"], client=c, subscription_id="a", **FAST)
                c.endpoint = Endpoint("prod")  # 证明之后换端点：不得把签名带到别处
                with pytest.raises(RequestRefused, match="尚未证明"):
                    await r.run()

    asyncio.run(go())
    assert ex.shakes == []


def test_handshake_refusals(tmp_path, keys, monkeypatch, capsys):
    import kqr.ingest.ws as mod

    waits, real = [], asyncio.sleep

    async def sleep(s):
        waits.append(s)
        await real(0)

    async def go(name, refuse, **kw):
        ex = Exchange()
        ex.refuse = refuse
        async with ex.serving() as port:
            c = await proven(port, load_signer(keys()))
            monkeypatch.setattr(mod.asyncio, "sleep", sleep)
            try:
                with SegmentStore(tmp_path / name, environment="synthetic") as s:
                    await Recorder(s, ["SYN-A"], client=c, subscription_id=name, max_protocol_failures=3, **FAST).run(**kw)
            finally:
                monkeypatch.setattr(mod.asyncio, "sleep", real)
                assert len(ex.shakes) == expected

    expected = 3
    with pytest.raises(CaptureStopped, match="handshake_401.*时钟"):
        asyncio.run(go("denied", lambda n: 401))
    expected = 1
    with pytest.raises(CaptureStopped, match="handshake_307"):
        asyncio.run(go("moved", lambda n: (307, {"Location": "ws://127.0.0.1:1/x"})))
    waits.clear()
    expected = 6
    asyncio.run(go("busy", lambda n: (429, {"Retry-After": "7"}) if n == 1 else (503, {"Retry-After": "bad"}), max_connections=6))
    assert waits[0] == 7 and max(waits[1:]) < 7
    notices = [json.loads(x) for x in capsys.readouterr().err.splitlines()]
    assert [(x["alert"], x["subscription_id"]) for x in notices] == [("capture_interrupted", "busy")]


# ---- 换约 ----

CONFIG = {"series": ["SYNB", "SYNW"], "copies": 2, "lead_s": 5, "linger_s": 2, "snapshot_interval_s": 1, "discovery_interval_s": 0.05, "spot_interval_s": 0.05}


def test_due_uses_times_and_refuses_incomplete_rows():
    c = LiveConfig.from_dict({**CONFIG, "lead_s": 60, "linger_s": 180})
    row = {"ticker": "A", "event_ticker": "E", "open_time": "2030-01-01T10:00:00Z", "close_time": "2030-01-01T10:15:00Z"}
    base = 1893492000 * NS
    assert [bool(due([row], base + t * NS, c)) for t in (-61, -60, 0, 900, 1079, 1080)] == [False, True, True, True, True, False]
    for bad in ({**row, "open_time": None}, {**row, "event_ticker": ""}, {"ticker": "A"}):
        with pytest.raises(PageError):
            due([bad], base, c)


@pytest.mark.parametrize("bad", [{}, {"series": []}, {"series": ["A", "A"]}, {"series": ["A"], "copies": 0}, {"series": ["A"], "copies": 1.5},
                                 {"series": ["A"], "port": 1}, {"series": ["A"], "linger_s": 30}, {"series": ["A"], "lead_s": True}])  # fmt: skip
def test_bad_live_config(bad):
    with pytest.raises(ValueError):
        LiveConfig.from_dict(bad)


def live_run(tmp_path, keys, ex, steps, **config):
    """steps(live) 为协程，结束后停止录制。"""

    async def go():
        async with ex.serving() as port:
            c = await proven(port, load_signer(keys()))
            with SegmentStore(tmp_path / "live", environment="synthetic") as s:
                live = Live(s, ReadClient(c.endpoint, max_attempts=1), c, LiveConfig.from_dict({**CONFIG, **config}), **FAST)
                task = asyncio.ensure_future(live.run())
                try:
                    await steps(live)
                finally:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                assert not s.claims

    asyncio.run(go())
    return tmp_path / "live"


def test_rollover_overlaps_and_leaves_other_lanes_alone(tmp_path, keys):
    ex = Exchange()
    ex.list(("SYNB-1", ["SYNB-1-T"], -60, 60), ("SYNW-D", ["SYNW-D-1", "SYNW-D-2"], -60, 600))

    async def steps(live):
        await until(lambda: ex.subscribed() == 4)
        ex.list(("SYNB-1", ["SYNB-1-T"], -60, 0), ("SYNB-2", ["SYNB-2-T"], 1, 60), ("SYNW-D", ["SYNW-D-1", "SYNW-D-2", "SYNW-D-3"], -60, 600))
        await until(lambda: ex.subscribed() == 8)
        assert "SYNB-1#a" in live.lanes and "SYNB-2#a" in live.lanes  # 新旧两期重叠
        ex.list(("SYNB-1", ["SYNB-1-T"], -60, -9), ("SYNB-2", ["SYNB-2-T"], 0, 60), ("SYNW-D", ["SYNW-D-1", "SYNW-D-2", "SYNW-D-3"], -60, 600))
        await until(lambda: "SYNB-1#a" not in live.lanes and "SYNB-1#b" not in live.lanes)
        assert live._spot == ["SYNB-2-T", "SYNW-D-1", "SYNW-D-2", "SYNW-D-3"]
        polled = len(ex.rest)
        await until(lambda: len(ex.rest) >= polled + 12 and len(ex.commands) >= 40)

    root = live_run(tmp_path, keys, ex, steps)
    assert sorted(opened(root)) == sorted(f"{e}#{c}" for c in "ab" for e in ("SYNB-1", "SYNB-2", "SYNW-D", "SYNW-D+SYNW-D-3"))  # 每路只连过一次
    rows = list(SegmentReader(root).records())
    spans = {}  # 每个市场从首个快照到最后一个快照：安静市场的连续性只证明到最近一次核对
    for m in ("SYNW-D-1", "SYNB-2-T"):
        times = [x["received_at_ns"] for x in rows if "orderbook_snapshot" in x.get("raw", "") and m in x["raw"]]
        spans[m] = [[min(times), max(times)]]
    plan = {"start_ns": min(s[0][0] for s in spans.values()), "end_ns": max(s[0][1] for s in spans.values()), "markets": spans}
    assert {m: q["coverage_ppm"] for m, q in quality_report(rows, plan)["markets"].items()} == dict.fromkeys(spans, 1_000_000)  # 换约没有打断任何一路
    pages = [r for r in rows if r["kind"] == "rest_page" and r["path"] == "/markets"]
    assert len(pages) <= 6 < len([p for p, *_ in ex.rest if p.endswith("/markets")])  # 目录共三版、两个系列，只在变化时留存
    assert not [h for p, _, h in ex.rest if not p.endswith("/api_keys") and any(k.upper().startswith("KALSHI") for k in h)]  # 公开请求不签名


@pytest.mark.parametrize("change", ["新增", "提前收盘"])
def test_a_directory_that_was_not_kept_is_not_acted_upon(tmp_path, keys, monkeypatch, change):
    """G1-WRITE-05：待写内容过多时目录短暂变化、恢复前又变回原样。没有留存的目录不影响选取，跳过的起止写入段内。"""
    ex = Exchange()
    usual = ("SYNB-1", ["SYNB-1-T"], -60, 600)
    ex.list(usual)

    async def steps(live):
        await until(lambda: "SYNB-1#a" in live.lanes)
        monkeypatch.setattr(live.store, "full", True, raising=False)
        monkeypatch.setattr(live.store, "draining", True, raising=False)
        monkeypatch.setattr(live.store, "hold", lambda *_: None, raising=False)
        monkeypatch.setattr(live.store, "release", lambda *_, **__: None, raising=False)
        before, known = live._shape["SYNB"], dict(live._known["SYNB"])
        ex.list(usual, ("SYNB-2", ["SYNB-2-T"], -60, 900)) if change == "新增" else ex.list(("SYNB-1", ["SYNB-1-T"], -60, -30))
        seen = len(ex.rest)
        await until(lambda: len(ex.rest) >= seen + 6)
        assert live._shape["SYNB"] == before and live._known["SYNB"] == known and set(live.lanes) == {"SYNB-1#a"}
        ex.list(usual)
        seen = len(ex.rest)
        await until(lambda: len(ex.rest) >= seen + 4)
        live.store.full = live.store.draining = False
        await until(lambda: "SYNB" not in live._skipping)
        ex.list(usual, ("SYNB-3", ["SYNB-3-T"], -60, 900))  # 恢复后的变化照常留存并采用
        await until(lambda: "SYNB-3#a" in live._recorders and live._recorders["SYNB-3#a"]._recovered)

    rows = list(SegmentReader(live_run(tmp_path, keys, ex, steps, copies=1)).records())
    skipped = [r for r in rows if r.get("event") == "discovery_skipped" and r["series"] == "SYNB"]
    assert [r["state"] for r in skipped] == ["started", "ended"] and skipped[0]["since_ns"] <= skipped[0]["received_at_ns"]
    pages = [r["raw"] for r in rows if r["kind"] == "rest_page" and r["path"] == "/markets"]
    assert not any("SYNB-2" in p for p in pages) and "SYNB-3" in pages[-1]
    opened = {m for r in rows if r["kind"] == "ws_open" for m in r["subscription"]["market_tickers"]}
    assert opened == {"SYNB-1-T", "SYNB-3-T"}


def test_every_directory_check_leaves_a_receipt(tmp_path, keys, monkeypatch):
    """没有变化的查询留一条小记录，指向所沿用的原页；查询失败也留痕。事后分得清“没有变化”与“没有查到”。"""
    import kqr.ingest.live as mod

    monkeypatch.setattr(mod, "TERMS_EVERY_S", 3600)
    ex = Exchange()
    ex.list(("SYNB-1", ["SYNB-1-T"], -60, 600))
    ex.rows[0] |= {"rules_primary": "甲"}

    async def polls(n):
        seen = len(ex.rest)
        await until(lambda: len(ex.rest) >= seen + n)

    async def steps(live):
        await until(lambda: live._shape.get("SYNB"))
        await polls(6)
        ex.rows[0]["rules_primary"] = "乙"  # 定义变了，但在限频之内，暂不另存
        await polls(6)
        listing = live._list
        live._list = lambda series: (_ for _ in ()).throw(RequestFailed("查询失败"))
        await until(lambda: "SYNB" in live._failing)
        live._list = listing
        await polls(4)

    rows = [r for r in SegmentReader(live_run(tmp_path, keys, ex, steps, copies=1)).records()]
    pages = {r["ingest_seq"]: r for r in rows if r["kind"] == "rest_page" and r["path"] == "/markets"}
    assert all(r["requested_at_ns"] <= r["received_at_ns"] for r in pages.values())
    every = [r for r in rows if r.get("event") == "discovery_checked" and r["series"] == "SYNB"]
    first, checks = every[0], every[1:]
    assert first["saved"] and not any(r["saved"] for r in checks) and first["ingest_seq"] > max(first["kept_ingest_seqs"])
    assert len(checks) >= 4 and all(r["requested_at_ns"] <= r["received_at_ns"] and (r["pages"], r["markets"]) == (1, 1) and isinstance(r["min_close_ts"], int) for r in checks)
    assert len({r["markets_sha256"] for r in checks}) == 1 and len({tuple(r["kept_ingest_seqs"]) for r in checks}) == 1
    kept = [pages[n] for n in checks[0]["kept_ingest_seqs"]]
    assert len(kept) == 1 and "SYNB-1-T" in kept[0]["raw"] and kept[0]["received_at_ns"] <= checks[0]["requested_at_ns"]
    same = [r["terms_sha256"] == r["kept_terms_sha256"] for r in checks]
    assert same[0] and not same[-1] and same == sorted(same, reverse=True)  # 定义已变而未另存的，也看得出来
    failed = [r for r in rows if r.get("event") == "discovery_failed" and r["series"] == "SYNB"]
    assert failed and failed[0]["reason"] == "查询失败" and failed[0]["raw_kept"] is False

    table = ContractTable(rows)  # 合约目录读得懂这些留痕：每次成功的查询都推进名单的起点，失败不推进
    env, end = rows[0]["environment"], max(r["received_at_ns"] for r in rows)
    at = [table.roster_as_of(env, "SYNB", r["received_at_ns"], max_listing_age_ns=None) for r in checks]
    assert all(r.complete for r in at) and [r.listed_at_ns for r in at] == [r["requested_at_ns"] for r in checks]
    broken = table.roster_as_of(env, "SYNB", failed[0]["received_at_ns"], max_listing_age_ns=None)
    assert broken.last_failure.reason == "discovery_failed" and broken.listed_at_ns < failed[0]["received_at_ns"] and table.roster_as_of(env, "SYNB", end, max_listing_age_ns=None).last_failure is None


def directory(*pages, first_cursor=None):
    """逐页的目录响应，各页相隔 1 毫秒收到。pages 为 [{市场: 规则文本}, …]。"""
    row = lambda m, rule: {"ticker": m, "event_ticker": "SYNB-1", "status": "active", "market_type": "binary", "open_time": opens, "close_time": closes, "rules_primary": rule}  # noqa: E731
    opens, closes = stamp(-60), stamp(600)  # 只取一次：各行分别取时，恰好跨秒就成了两页内容不同
    now, out = time.time_ns(), []
    for i, markets in enumerate(pages):
        text = json.dumps({"markets": [row(m, rule) for m, rule in markets.items()], "cursor": f"p{i + 1}" if i + 1 < len(pages) else ""})
        params = {"series_ticker": "SYNB", "min_close_ts": 1, "limit": 1000, "cursor": f"p{i}" if i else None}
        out.append(SimpleNamespace(response=SimpleNamespace(text=text, path="/markets", params=params, requested_at_ns=now + i * 10**6 - 1, received_at_ns=now + i * 10**6)))
    return out


def stamp(offset):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + offset))


def offline(tmp_path, steps, lane=None):
    """不联网、不建连，只推进目录查询。给出 lane 时照常增减各路，以它代替真实连接。listing 为各系列的结果：各页，或要抛出的异常。"""

    async def go():
        with SegmentStore(tmp_path / "d", environment="synthetic") as s:
            live = Live(s, SimpleNamespace(clock=time.time_ns, signer=None, endpoint=0), SimpleNamespace(endpoint=0, websocket=lambda: None), LiveConfig.from_dict(CONFIG))
            live.store = store = SimpleNamespace(full=False, append=s.append)
            listing = {}

            def answer(series):
                if isinstance(x := listing[series], Exception):
                    raise x
                return x

            async def unchanged(*_):
                pass

            live._list = answer
            if lane:
                live._lane = lane
            else:
                live._reconcile = unchanged
            try:
                await steps(live, store, listing)
            finally:
                for _, _, task in live.lanes.values():
                    task.cancel()
                await asyncio.gather(*(task for _, _, task in live.lanes.values()), return_exceptions=True)

    asyncio.run(go())
    rows = list(SegmentReader(tmp_path / "d").records())
    return lambda event, series="SYNB": [r for r in rows if r.get("event") == event and r["series"] == series], rows


def test_g1_disc_01_a_failure_while_the_queue_is_full_is_recorded(tmp_path, capsys):
    """待写内容过多时查询失败：逐系列写入开始，连续失败合计，直到完整取回并采用才结束。两个系列互不影响。"""
    good = directory({"A": "甲"})

    async def steps(live, store, listing):
        listing |= {"SYNB": good, "SYNW": good}
        for x in ("SYNB", "SYNW"):
            await live._refresh(x)
        store.full = True
        listing["SYNB"] = RequestFailed("首次")
        await live._refresh("SYNB")
        await live._refresh("SYNW")
        listing["SYNB"] = RequestFailed("再次")
        await live._refresh("SYNB")
        store.full = False
        await live._refresh("SYNW")  # 另一系列先恢复，不能替它结束
        await live._refresh("SYNB")  # 队列已降而查询仍失败，跳过没有结束
        listing["SYNB"] = good
        await live._refresh("SYNB")

    events, rows = offline(tmp_path, steps)
    started, ended = events("discovery_skipped")
    assert (started["state"], started["reason"], started["raw_kept"]) == ("started", "首次", False) and started["since_ns"] <= started["received_at_ns"]
    assert (ended["state"], ended["failures"], ended["last_reason"]) == ("ended", 2, "再次")
    (failed,) = events("discovery_failed")
    checks = events("discovery_checked")
    assert len(checks) == 2 and checks[0]["ingest_seq"] < started["ingest_seq"] < failed["ingest_seq"] < checks[1]["ingest_seq"] < ended["ingest_seq"]
    assert failed["requested_at_ns"] <= failed["received_at_ns"]
    assert [(r["state"], r.get("failures"), r.get("reason")) for r in events("discovery_skipped", "SYNW")] == [("started", None, None), ("ended", 0, None)]


def test_g1_disc_01_an_interruption_leaves_the_gap_open(tmp_path, capsys):
    async def steps(live, store, listing):
        store.full, listing["SYNB"] = True, RequestFailed("断网")
        await live._refresh("SYNB")

    events, _ = offline(tmp_path, steps)
    assert [(r["state"], r["reason"]) for r in events("discovery_skipped")] == [("started", "断网")] and not events("discovery_checked")


@pytest.mark.parametrize("cut", [False, True])
def test_g1_disc_02_only_a_complete_directory_confirms_recovery(tmp_path, capsys, cut):
    """两页目录：确认写在全部页之后，时刻取末页；只写下首页就中断的没有确认。"""
    pages = directory({"A": "甲"}, {"B": "甲"})

    async def steps(live, store, listing):
        listing["SYNB"] = RequestFailed("断网")
        await live._refresh("SYNB")
        listing["SYNB"] = pages
        append, written = store.append, []

        def once(r):
            if cut and written:
                raise StoreFailed("写到一半中断")
            written.append(r)
            return append(r)

        store.append = once
        with pytest.raises(StoreFailed) if cut else contextlib.nullcontext():
            await live._refresh("SYNB")

    events, rows = offline(tmp_path, steps)
    kept = [r for r in rows if r["kind"] == "rest_page"]
    assert len(kept) == (1 if cut else 2) and json.loads(kept[0]["raw"])["cursor"]
    if cut:
        assert not events("discovery_checked")
    else:
        (check,) = events("discovery_checked")
        assert check["saved"] and check["kept_ingest_seqs"] == [r["ingest_seq"] for r in kept] and check["pages"] == 2
        assert check["received_at_ns"] == kept[1]["received_at_ns"] > kept[0]["received_at_ns"]


@pytest.mark.parametrize("second,conflicts", [("甲", []), ("乙", ["B"])])
def test_g1_disc_03_repeated_markets_are_counted_once_and_conflicts_listed(tmp_path, capsys, second, conflicts):
    async def steps(live, store, listing):
        listing["SYNB"] = directory({"A": "甲", "B": "甲"}, {"B": second, "C": "甲"})
        await live._refresh("SYNB")

    events, rows = offline(tmp_path, steps)
    (check,) = events("discovery_checked")
    assert (check["rows"], check["markets"], check["conflicts"]) == (4, 3, conflicts)
    assert len([r for r in rows if r["kind"] == "rest_page"]) == 2


def relist(pages, page, market, **change):
    """改动某一页中一个市场的字段。"""
    body = json.loads(pages[page].response.text)
    next(r for r in body["markets"] if r["ticker"] == market).update(change)
    pages[page].response.text = json.dumps(body)


@pytest.mark.parametrize("odd", [0, 1])
@pytest.mark.parametrize("change", [{"close_time": -60}, {"open_time": 300}, {"event_ticker": "SYNB-2"}])
def test_g1_disc_04_a_conflicting_listing_never_ends_a_recording(tmp_path, capsys, odd, change):
    """同一市场列出两次而时间或归组不同：两种次序都不取消在录的各路，也不重开；下一次目录没有冲突时才据以缩减。"""
    change = {k: v if isinstance(v, str) else stamp(v) for k, v in change.items()}
    cancelled = []

    async def lane(name, markets):
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            cancelled.append(name)
            raise

    async def steps(live, store, listing):
        listing["SYNB"] = directory({"B": "甲"})
        await live._refresh("SYNB")
        before = {n: x[2] for n, x in live.lanes.items()}
        assert set(before) == {"SYNB-1#a", "SYNB-1#b"} and live._wanted["SYNB"] == {"B"}
        listing["SYNB"] = directory({"A": "甲", "B": "甲"}, {"B": "甲", "C": "甲"})
        relist(listing["SYNB"], odd, "B", **change)
        for _ in range(2):  # 连续冲突也一样
            await live._refresh("SYNB")
            assert "B" in live._wanted["SYNB"] and not cancelled and all(live.lanes[n][2] is t and not t.done() for n, t in before.items())
            assert sorted(m for n, (_, ms, _) in live.lanes.items() if n.endswith("#a") for m in ms) == ["A", "B", "C"]
        listing["SYNB"] = directory({"A": "甲", "B": "甲", "C": "甲"})
        relist(listing["SYNB"], 0, "B", close_time=stamp(-60))
        await live._refresh("SYNB")
        assert live._wanted["SYNB"] == {"A", "C"} and sorted(cancelled) == ["SYNB-1#a", "SYNB-1#b"]

    events, _ = offline(tmp_path, steps, lane)
    assert [r["conflicts"] for r in events("discovery_checked")] == [[], ["B"], ["B"], []]
    assert capsys.readouterr().err.count("discovery_conflict") == 1


@pytest.mark.parametrize("odd", [0, 1])
def test_g1_disc_04_a_new_market_with_a_conflict_is_recorded(tmp_path, capsys, odd):
    """首次见到就有冲突：只要有一种说法在交易时段内就录。"""

    async def lane(name, markets):
        await asyncio.sleep(3600)

    async def steps(live, store, listing):
        listing["SYNB"] = directory({"A": "甲", "B": "甲"}, {"B": "甲", "C": "甲"})
        relist(listing["SYNB"], odd, "B", close_time=stamp(-60), event_ticker="SYNB-2")
        await live._refresh("SYNB")
        assert live._wanted["SYNB"] == {"A", "B", "C"}

    offline(tmp_path, steps, lane)


@pytest.mark.parametrize("swap", [False, True], ids=["先处理旧组", "先处理新组"])
@pytest.mark.parametrize("torn", [True, False], ids=["首次即冲突", "归组直接改变"])
def test_g1_disc_127_01_a_regrouped_market_never_loses_its_recorder(tmp_path, capsys, monkeypatch, swap, torn):
    """B 先归 SYNB-1，下一轮归 SYNB-2，同时 A 新归 SYNB-1：旧路仍在录 B，新路不得顶掉它。每份副本对 A、B 各一条；一路退出只清理自身；最终全部收齐。"""
    import kqr.ingest.live as mod

    made = []

    class Fake:
        def __init__(self, store, markets, *, client, subscription_id, **_):
            self.name, self.markets, self.stop, self.ended = subscription_id, markets, asyncio.Event(), False
            made.append(self)

        def relay(self, *notes):
            pass

        async def run(self):
            try:
                await self.stop.wait()
                raise CaptureStopped("停采")
            finally:
                await asyncio.sleep(0)  # 退出要几步才完成
                self.ended = True

    monkeypatch.setattr(mod, "Recorder", Fake)

    def one_each(live, markets):
        on = [x for x in made if not x.ended]
        assert sorted((m, x.name[-1]) for x in on for m in x.markets) == [(m, c) for m in markets for c in "ab"]
        assert {n: id(x) for n, x in live._recorders.items()} == {x.name: id(x) for x in on}  # 每一路都有人监管
        assert len({t for *_, t in live.lanes.values()}) == len(live.lanes) == len(on) and not any(t.done() for *_, t in live.lanes.values())
        return on

    async def steps(live, store, listing):
        del live._lane  # 用真实的一路，只换掉其中的连接
        listing["SYNB"] = directory({"B": "甲"}, {"B": "甲"} if torn else {})
        if torn:
            relist(listing["SYNB"], 1, "B", event_ticker="SYNB-2")
        await live._refresh("SYNB")
        old = one_each(live, ["B"])
        order = {"A": "甲", "B": "甲"}
        listing["SYNB"] = directory(dict(reversed(order.items())) if swap else order)
        relist(listing["SYNB"], 0, "B", event_ticker="SYNB-2")
        for _ in range(3):  # 重复刷新不增长
            live._wanted.clear()
            await live._refresh("SYNB")
            on = one_each(live, ["A", "B"])
            assert len(made) == 4 and all(x in on for x in old)
        first = next(x for x in old if x.name.endswith("#a"))
        first.stop.set()
        while not first.ended or first.name in live._recorders:
            await asyncio.sleep(0)
        assert len(live._recorders) == 3 and first.name not in live._recorders
        await live._refresh("SYNB")
        one_each(live, ["A", "B"])
        steps.tasks = [t for *_, t in live.lanes.values()]

    offline(tmp_path, steps, lane=True)
    assert all(x.ended for x in made) and len(made) == 5 and all(t.done() for t in steps.tasks)


def test_changed_terms_are_kept_at_a_limited_rate(tmp_path, keys, monkeypatch):
    """行权价、规则文本与未知字段变化也留存目录页；频繁变化时限频，但最终版本不漏。价格变化不留存。"""
    import kqr.ingest.live as mod

    monkeypatch.setattr(mod, "TERMS_EVERY_S", 0.4)
    ex = Exchange()
    ex.list(("SYNB-1", ["SYNB-1-T"], -60, 600))
    ex.rows[0] |= {"floor_strike": 1.5, "rules_primary": "甲"}

    async def polls(n):
        seen = len(ex.rest)
        await until(lambda: len(ex.rest) >= seen + n)

    def kept(root):
        return [json.loads(r["raw"])["markets"] for r in SegmentReader(root).records() if r["kind"] == "rest_page" and r["path"] == "/markets" and "SYNB" in r["raw"]]

    async def steps(live):
        await until(lambda: live._shape.get("SYNB"))
        first = live._shape["SYNB"][2]
        for n in range(20):
            ex.rows[0]["last_price_dollars"] = f"0.{n + 10}00"
            await polls(2)
        await asyncio.sleep(max(0.0, first + 0.4 - time.monotonic()))
        await polls(4)
        assert live._shape["SYNB"][2] == first  # 只有价格变化
        began = time.monotonic()
        for n in range(30):
            ex.rows[0]["unlisted_field"] = n
            await polls(2)
        ex.rows[0] |= {"floor_strike": 2.5, "rules_primary": "乙", "unlisted_field": "last"}
        await asyncio.sleep(0.5)  # 超过一个限频间隔
        await polls(4)
        steps.lasted = time.monotonic() - began

    pages = kept(live_run(tmp_path, keys, ex, steps))
    assert [pages[0][0][k] for k in ("floor_strike", "rules_primary")] == [1.5, "甲"]
    assert [pages[-1][0][k] for k in ("floor_strike", "rules_primary", "unlisted_field")] == [2.5, "乙", "last"]
    assert 2 <= len(pages) <= 2 + steps.lasted / 0.4


def test_losing_every_copy_is_reported_and_losing_one_is_not(tmp_path, keys, monkeypatch, capsys):
    """一路断开有另一路顶着，不提示；两路同时断开是真实缺口，起止都告警并写入段内。"""
    import kqr.ingest.live as mod

    monkeypatch.setattr(mod, "UNCOVERED_S", 0.1)
    monkeypatch.setattr(mod, "COVER_TICK_S", 0.01)
    ex, blocked = Exchange(), []
    ex.refuse = lambda n: 503 if blocked else None
    ex.list(("SYNB-1", ["SYNB-1-T"], -60, 600))
    covering = lambda live: [r.covers("SYNB-1-T") for r in live._recorders.values()]  # noqa: E731

    async def steps(live):
        await until(lambda: covering(live) == [True, True])
        blocked.append(1)
        await ex.books[0].close()
        await until(lambda: sorted(covering(live)) == [False, True])
        await asyncio.sleep(0.3)
        assert "coverage_lost" not in (told := [x["alert"] for x in notices(capsys)]), told
        await ex.books[1].close()
        await until(lambda: "coverage_lost" in events)
        blocked.clear()
        await until(lambda: "coverage_restored" in events)

    events, append = [], SegmentStore.append
    monkeypatch.setattr(SegmentStore, "append", lambda s, r: (events.append(r.get("event")), append(s, r))[1])
    root = live_run(tmp_path, keys, ex, steps)
    assert [x["alert"] for x in notices(capsys) if x["alert"].startswith("coverage")] == ["coverage_lost", "coverage_restored"]
    lost, back = [r for r in SegmentReader(root).records() if r["kind"] == "storage_event"]
    assert lost["markets"] == back["markets"] == ["SYNB-1-T"] and back["lasted_ms"] >= 100


def test_failed_discovery_keeps_recording_and_stopped_lane_retries(tmp_path, keys, capsys):
    ex = Exchange()
    ex.list(("SYNB-1", ["SYNB-1-T"], -60, 60))

    async def steps(live):
        await until(lambda: len(ex.shakes) == 2 and ex.subscribed() == 1)  # 一路盘口与一路全市场消息
        ex.rows[0].pop("close_time")
        await until(lambda: "SYNB" in capsys.readouterr().err)
        assert not live.lanes["SYNB-1#a"][2].done()
        ex.refuse = lambda n: 307 if n == 3 else None
        ex.list(("SYNB-1", ["SYNB-1-T"], -60, 60), ("SYNB-2", ["SYNB-2-T"], -60, 60))
        await until(lambda: len(live.lanes) == 2 and ex.subscribed() == 2)

    root = live_run(tmp_path, keys, ex, steps, copies=1, retry_stopped_s=0.2)
    assert opened(root) == ["SYNB-1#a", "SYNB-2#a"]


def notices(capsys):
    return [json.loads(x) for x in capsys.readouterr().err.splitlines() if x.startswith("{")]


def test_low_disk_space_only_reminds(tmp_path, keys, monkeypatch, capsys):
    import kqr.ingest.live as mod

    ex, free = Exchange(), [14e9]
    ex.list(("SYNB-1", ["SYNB-1-T"], -60, 60))
    monkeypatch.setattr(mod.shutil, "disk_usage", lambda p: type("U", (), {"free": free[0]}))

    async def steps(live):
        for value in (14e9, 50e9, 13e9):  # 低、恢复、再低
            free[0], seen = value, len(ex.rest)
            await until(lambda n=seen: len(ex.rest) >= n + 10)
        assert not any(t.done() for *_, t in live.lanes.values())

    root = live_run(tmp_path, keys, ex, steps)
    assert opened(root) == ["SYNB-1#a", "SYNB-1#b"]
    assert [x["alert"] for x in notices(capsys)] == ["disk_low", "disk_low"]  # 同一次不足只提醒一次


def test_g1_46_compactor_that_cannot_start_never_disturbs_recording(tmp_path, keys, monkeypatch, capsys):
    """首次就拉不起来，其后也一直拉不起来：两路各自始终是同一条连接，序号继续前进，只告警一次。"""
    import kqr.ingest.live as mod

    ex, tries = Exchange(), []
    ex.list(("SYNB-1", ["SYNB-1-T"], -60, 60))

    def refuse(*a, **k):
        tries.append(1)
        raise BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")

    monkeypatch.setattr(mod.subprocess, "Popen", refuse)
    monkeypatch.setattr(mod.Compactor, "_wait", lambda self: 0.0)  # 每轮都再试

    async def steps(live):
        live._chores = mod.Compactor(live.store.root).ensure
        await until(lambda: len(tries) >= 5)
        before = live.store._seq
        await until(lambda: live.store._seq > before + 5 and len(tries) >= 10)
        assert not any(t.done() for *_, t in live.lanes.values())

    root = live_run(tmp_path, keys, ex, steps)
    assert opened(root) == ["SYNB-1#a", "SYNB-1#b"] and [x["alert"] for x in notices(capsys)].count("compactor_unavailable") == 1
    seqs = [r["ingest_seq"] for r in SegmentReader(root).records()]
    assert seqs == list(range(len(seqs)))


def full_error(kind):
    if kind == "sqlite_full":
        e = sqlite3.OperationalError("database or disk is full")
        e.sqlite_errorcode = sqlite3.SQLITE_FULL
        return e
    return OSError(getattr(errno, kind), kind)


def outage(tmp_path, keys, monkeypatch, *, error, free, pauses, log_fails=False, times=1):
    """录制中途写盘开始报错；pauses(次数, 状态) 在每次等待时调用，由它决定何时清理。返回数据目录与状态。"""
    import kqr.ingest.live as mod
    import kqr.ingest.segments as seg
    import kqr.ingest.ws as ws

    ex, state, real, write = Exchange(), {"full": False, "waits": 0, "runs": 0, "kept": {}}, seg.sync, ws._write
    ex.list(("SYNB-1", ["SYNB-1-T"], -60, 600))
    root = tmp_path / "out"

    def sync(fd):
        if state["full"]:
            raise full_error(error)
        real(fd)

    def emit(stream, text):
        if state["full"] and log_fails:
            raise OSError(errno.ENOSPC, "No space left on device")
        write(stream, text)

    def pause(stop, seconds):
        state["waits"] += 1
        for p in (root / "open").glob("*.jsonl"):  # 已完整落盘的行，连同内容一起记下
            state["kept"] |= {json.loads(x)["ingest_seq"]: x for x in p.read_text().splitlines()[1:] if x.endswith("}")}
        pauses(state["waits"], state, stop)

    monkeypatch.setattr(seg, "sync", sync)
    monkeypatch.setattr(ws, "_write", emit)
    monkeypatch.setattr(mod, "_pause", pause)
    monkeypatch.setattr(mod.shutil, "disk_usage", lambda p: type("U", (), {"free": free if state["full"] else 50e9}))

    async def until_signal(live):  # 主线程之外不能装信号处理，改为按进度停止
        state["runs"] += 1
        want = ex.subscribed() + 2
        task = asyncio.ensure_future(live.run())
        done = lambda: ex.subscribed() == want and all(r._recovered for r in live._recorders.values()) and not live._resuming  # noqa: E731
        try:
            await asyncio.wait([task, waiting := asyncio.ensure_future(until(done))], return_when=asyncio.FIRST_COMPLETED)
            if state["runs"] <= times:
                began = time.monotonic()
                await until(lambda: live.store.pending()[0] < time.monotonic() - began)  # 先让此刻已收到的落盘，再开始报错
                state["full"] = True
                await asyncio.wait_for(task, 5)
        finally:
            waiting.cancel()
            task.cancel()
            await asyncio.gather(task, waiting, return_exceptions=True)

    monkeypatch.setattr(mod, "_until_signal", until_signal)

    async def go():
        async with ex.serving() as port:
            c = await proven(port, load_signer(keys()))
            await asyncio.wait_for(asyncio.to_thread(mod._record, root, "synthetic", CONFIG, ReadClient(c.endpoint), c, LiveConfig.from_dict(CONFIG)), 15)

    asyncio.run(go())
    return root, state


def clean_at(n):
    def pauses(waits, state, stop):
        if waits % n == 0:
            state["full"] = False

    return pauses


def disk_notices(capsys):
    return [x["alert"] for x in notices(capsys) if x["alert"] in ("disk_full", "disk_recovered", "feed_recovered")]


@pytest.mark.parametrize("free", [0, 50e9])
@pytest.mark.parametrize("error", ["ENOSPC", "EDQUOT", "sqlite_full"])
@pytest.mark.parametrize("log_fails", [False, True])
def test_full_disk_waits_then_resumes_in_the_same_directory(tmp_path, keys, monkeypatch, capsys, error, free, log_fails):
    """空间、配额或 inode 用尽都等待，与剩余容量高低无关；日志同时写不出也一样。清理后自动接续，已落盘的内容逐字不变。"""
    root, state = outage(tmp_path, keys, monkeypatch, error=error, free=free, pauses=clean_at(3), log_fails=log_fails)
    assert disk_notices(capsys) == ["disk_full", "disk_recovered", "feed_recovered"] and state["runs"] == 2 and state["waits"] == 3
    rows = list(SegmentReader(root).records())
    assert [r["ingest_seq"] for r in rows] == list(range(len(rows))) and state["kept"]
    stored = {json.loads(x)["ingest_seq"]: x for name in SegmentReader(root).segments for x in load_segment(root, name).decode().splitlines()[1:]}
    assert state["kept"].items() <= stored.items()
    (event,) = [r for r in rows if r["kind"] == "storage_event"]
    opens = [r for r in rows if r["kind"] == "ws_open"]
    assert sorted(r["subscription_id"] for r in opens) == ["SYNB-1#a"] * 2 + ["SYNB-1#b"] * 2
    # 中断前最后一条盘口帧起，到恢复后首个快照止，任一路都不得算作有效
    before = max(r["received_at_ns"] for r in rows if r["kind"] == "ws_frame" and r["ingest_seq"] < event["ingest_seq"])
    after = min(r["received_at_ns"] for r in rows if "orderbook_snapshot" in r.get("raw", "") and r["ingest_seq"] > event["ingest_seq"])
    q = quality_report(rows, {"start_ns": before, "end_ns": after, "markets": {"SYNB-1-T": [[before, after]]}})
    assert event["unconfirmed_since_ns"] <= event["interrupted_at_ns"]
    assert q["total"]["coverage_ppm"] == 0 and before < event["interrupted_at_ns"] < event["received_at_ns"] < after


def test_disk_filling_up_again_waits_again(tmp_path, keys, monkeypatch, capsys):
    root, state = outage(tmp_path, keys, monkeypatch, error="ENOSPC", free=0, pauses=clean_at(2), times=2)
    assert disk_notices(capsys) == ["disk_full", "disk_recovered", "feed_recovered"] * 2 and state["runs"] == 3
    seqs = [r["ingest_seq"] for r in SegmentReader(root).records()]
    assert seqs == list(range(len(seqs))) and state["kept"].keys() <= set(seqs)


def test_waiting_for_space_can_be_stopped(tmp_path, keys, monkeypatch, capsys):
    def pauses(waits, state, stop):
        if waits == 2:
            stop.set()

    _, state = outage(tmp_path, keys, monkeypatch, error="ENOSPC", free=0, pauses=pauses, log_fails=True)
    assert state["waits"] == 2 and state["runs"] == 1


def test_torn_line_is_trimmed_and_the_rest_kept(tmp_path):
    """写满常留下半行：接管时截去半行，之前的内容不变。"""
    from kqr.ingest.live import _prove

    s = SegmentStore(tmp_path, environment="synthetic")
    for n in range(3):
        s.append({"kind": "note", "n": n})
    s.flush()
    whole = s._path.read_bytes()
    with open(s._path, "ab") as f:
        f.write(b'{"kind":"note","n":3')
    s._file.close(), s.db.close(), s._lock.close()
    with SegmentStore(tmp_path, environment="synthetic") as again:
        _prove(again, 1, "x", 1)
    first = SegmentReader(tmp_path).segments[0]
    assert (tmp_path / "sealed" / f"{first}.jsonl").read_bytes() == whole
    assert [r["kind"] for r in SegmentReader(tmp_path).records()] == ["note"] * 3 + ["storage_event"]


def sqlite_error(code):
    e = sqlite3.DatabaseError("x")
    e.sqlite_errorcode = code
    return e


@pytest.mark.parametrize("cause", [OSError(errno.EIO, "I/O error"), sqlite_error(sqlite3.SQLITE_CORRUPT), sqlite_error(sqlite3.SQLITE_IOERR), None])
@pytest.mark.parametrize("free", [0, 50e9])
def test_other_storage_failures_exit_even_when_space_is_low(tmp_path, keys, monkeypatch, cause, free):
    import kqr.ingest.live as mod

    async def broken(live):
        try:
            raise OSError(errno.ENOSPC, "此前另一处写满")  # 只是先后发生，不是原因
        except OSError:
            raise StoreFailed("写盘失败") from cause

    monkeypatch.setattr(mod, "_until_signal", broken)
    monkeypatch.setattr(mod.shutil, "disk_usage", lambda p: type("U", (), {"free": free}))
    ex = Exchange()

    async def go():
        async with ex.serving() as port:
            c = await proven(port, load_signer(keys()))
            args = "synthetic", CONFIG, ReadClient(c.endpoint), c, LiveConfig.from_dict(CONFIG)
            with pytest.raises(StoreFailed, match="写盘失败"):
                await asyncio.to_thread(mod._record, tmp_path / "x", *args)
            with SegmentStore(tmp_path / "x", environment="synthetic"), pytest.raises(StoreFailed, match="另一个写进程"):
                await asyncio.to_thread(mod._record, tmp_path / "x", *args)

    asyncio.run(go())


def test_first_failure_is_the_reported_one(tmp_path):
    s = SegmentStore(tmp_path, environment="synthetic")
    s.append({"kind": "note"})
    with pytest.raises(StoreFailed), pytest.MonkeyPatch.context() as m:
        m.setattr("kqr.ingest.segments.sync", lambda fd: (_ for _ in ()).throw(OSError(errno.EIO, "I/O error")))
        s.flush()
    with pytest.raises(StoreFailed, match="I/O error") as e:
        s.append({"kind": "note"})
    assert e.value.__cause__.errno == errno.EIO and not durable.out_of_space(e.value)
    s.close()


def test_unwritable_log_is_kept_and_written_later(monkeypatch, tmp_path):
    """真实的缓冲流：写失败的内容不得滞留在缓冲里再次报错，恢复后按次序补齐且不重复。"""
    import io

    import kqr.ingest.ws as ws

    class Raw(io.RawIOBase):
        full, data = True, b""

        def writable(self):
            return True

        def write(self, b):
            if self.full:
                raise OSError(errno.ENOSPC, "No space left on device")
            self.data += bytes(b[:7])  # 每次只写进一部分
            return min(len(b), 7)

    raw = Raw()
    stream = io.TextIOWrapper(io.BufferedWriter(raw), encoding="utf-8", line_buffering=True)
    monkeypatch.setattr(ws.sys, "stderr", stream)
    ws._notice("disk_full", "", "甲")
    ws._notice("disk_low", "", "乙")
    stream.flush()
    raw.full = False
    ws.deliver()
    assert [json.loads(x)["reason"] for x in raw.data.decode().splitlines()] == ["甲", "乙"] and not ws._backlog


def test_g1_37_output_without_progress_returns_at_once(monkeypatch):
    """底层非阻塞输出写了一部分后再无进展：立即返回，留待下次；之后从断处接着写，不重复前缀。"""
    import io

    import kqr.ingest.ws as ws

    class Raw(io.RawIOBase):
        room, data = 10, b""

        def writable(self):
            return True

        def write(self, b):
            n = min(len(b), self.room)
            self.data, self.room = self.data + bytes(b[:n]), self.room - n
            return n or None

    raw = Raw()
    monkeypatch.setattr(ws.sys, "stderr", io.TextIOWrapper(io.BufferedWriter(raw), encoding="utf-8"))
    ws._notice("a", "", "甲")
    for _ in range(3):
        ws._notice("b", "", "乙")
    assert len(raw.data) == 10 and len(ws._backlog) == 4
    raw.room = 10**6
    ws.deliver()
    assert [json.loads(x)["alert"] for x in raw.data.decode().splitlines()] == ["a", "b", "b", "b"] and not ws._backlog


def _plain(writer):
    """没有 buffer 属性、只有文件描述符的文本流。"""
    return type("Plain", (), {"fileno": lambda self: writer, "write": lambda self, s: os.write(writer, s.encode()), "flush": lambda self: None, "detach": lambda self: None})()


@pytest.mark.parametrize("layers", ["有缓冲", "无缓冲", "只有描述符"])
def test_g1_37_blocked_pipe_never_stalls_recording(tmp_path, keys, monkeypatch, layers):
    """真实的阻塞管道，对端不读：两路照常录制并封段，能正常停止；积压溢出的条数在恢复后可见，已写出的内容不重复。"""
    import io

    import kqr.ingest.ws as ws

    reader, writer = os.pipe()
    raw = io.FileIO(writer, "w")  # python -u 时标准错误即为文本层直接套在它上面
    stream = {"有缓冲": lambda: io.TextIOWrapper(io.BufferedWriter(raw), encoding="utf-8"), "无缓冲": lambda: io.TextIOWrapper(raw, encoding="utf-8", write_through=True), "只有描述符": lambda: _plain(writer)}[layers]()
    monkeypatch.setattr(ws.sys, "stderr", stream)
    ex, slowest = Exchange(), [0.0]
    ex.list(("SYNB-1", ["SYNB-1-T"], -60, 600))

    async def steps(live):
        await until(lambda: ex.subscribed() == 2)
        for n in range(3000):
            began = time.monotonic()
            ws._notice("flood", str(n), "x" * 200)
            slowest[0] = max(slowest[0], time.monotonic() - began)
        assert len(ws._backlog) == ws.BACKLOG and ws._dropped
        before, sealed = live.store._seq, len(list((live.store.root / "sealed").iterdir()))
        for r in live._recorders.values():
            r.records_per_segment = 1
        await until(lambda: live.store._seq > before + 4 and len(list((live.store.root / "sealed").iterdir())) > sealed)
        assert not any(t.done() for *_, t in live.lanes.values())

    began = time.monotonic()
    root = live_run(tmp_path, keys, ex, steps)
    assert time.monotonic() - began < 10 and slowest[0] < 1 and sorted(opened(root)) == ["SYNB-1#a", "SYNB-1#b"]
    data = b""
    os.set_blocking(reader, False)
    while ws._backlog:  # 对端恢复读取
        with contextlib.suppress(BlockingIOError):
            data += os.read(reader, 1 << 20)
        ws.deliver()
    data += os.read(reader, 1 << 20)
    rows = [json.loads(x) for x in data.decode().splitlines()]
    seen = [int(x["subscription_id"]) for x in rows if x["alert"] == "flood"]
    (lost,) = [int(x["reason"].split()[1]) for x in rows if x["alert"] == "notices_dropped"]
    assert seen == sorted(set(seen)) and len(seen) + lost == 3000 and seen[-1] == 2999
    os.close(reader)
    stream.detach()


# ---- 订阅标识冲突 ----


@pytest.mark.parametrize("order", ["盘口先确认", "盘口最后确认", "盘口居中"])
@pytest.mark.parametrize("shared", [None, ("orderbook_delta", "trade"), ("orderbook_delta", "market_lifecycle_v2"), ("trade", "market_lifecycle_v2")], ids=["各不相同", "成交同盘口", "生命周期同盘口", "两辅助相同"])
def test_g1_54_shared_sid_is_never_healthy_in_any_order(tmp_path, order, shared):
    """两个频道的确认带同一标识：不论谁先到，恰有一个辅助频道降级，不会都判健康；标识不同则不误报。盘口始终是同一条连接。"""
    names = ["orderbook_delta", "trade", "market_lifecycle_v2"]
    sids = dict(zip(names, (1, 2, 3)))
    if shared:
        sids[shared[1]] = sids[shared[0]]
    arrival = {"盘口先确认": [0, 1, 2], "盘口最后确认": [1, 2, 0], "盘口居中": [2, 0, 1]}[order]

    async def server(ws):
        ids = {}
        async for text in ws:
            c = json.loads(text)
            if c["cmd"] != "subscribe":
                continue
            ids[c["params"]["channels"][0]] = c["id"]
            if len(ids) == 3:
                for name in (names[i] for i in arrival):
                    await ws.send(json.dumps({"id": ids[name], "type": "subscribed", "msg": {"channel": name, "sid": sids[name]}}))
                await ws.send(json.dumps(snapshot(1, "SYN-A")))

    async def go(store):
        async with serve(server, "127.0.0.1", 0) as srv:
            r = Recorder(store, ["SYN-A"], port=srv.sockets[0].getsockname()[1], subscription_id="a", ack_timeout_s=0.3, **FAST)
            task = asyncio.ensure_future(r.run())
            await until(lambda: r.state.markets["SYN-A"].book)
            await asyncio.sleep(0.4)  # 超过确认期限
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    with SegmentStore(tmp_path / "d", environment="synthetic") as s:
        asyncio.run(go(s))
    rows = list(SegmentReader(tmp_path / "d").records())
    down = {r["channel"] for r in rows if r.get("event") == "channel_degraded"}
    assert len([r for r in rows if r["kind"] == "ws_open"]) == 1
    assert len(down) == (shared is not None) and down <= set(shared or ()) - {"orderbook_delta"}


# ---- 坏目录 ----


def limited(monkeypatch, free):
    import kqr.ingest.live as mod

    monkeypatch.setattr(mod.shutil, "disk_usage", lambda p: type("U", (), {"free": free}))


def without_space(capsys, free):
    """低空间提醒应恰好与余量相符；其余告警另行核对。"""
    alerts = [x["alert"] for x in notices(capsys)]
    assert alerts.count("disk_low") == (free < 15e9)
    return [x for x in alerts if x != "disk_low"]


def merges(live, late=0.0):
    """记下每个系列处理完的目录查询次数；late 为响应取回后迟多久才交给主循环。只有处理完才算数，收到请求不算。"""
    done, listing, refresh = {s: 0 for s in live.config.series}, live._list, live._refresh

    def slowly(series):
        pages = listing(series)
        time.sleep(late)
        return pages

    async def counted(series):
        await refresh(series)
        done[series] += 1

    live._list, live._refresh = slowly, counted
    return done


async def settled(done, series, rounds):
    """再处理完若干次。首次可能在此之前已发出请求，不计入。"""
    seen = done[series]
    await until(lambda: done[series] > seen + rounds)


QUICK_S = 0.01  # 目录查询间隔。“延迟”须比它长，响应才会晚过下一次查询的时刻


@pytest.mark.parametrize("late", [0, 0.02], ids=["即时", "延迟"])
@pytest.mark.parametrize("bad", ["", '{"markets": [', "[]", '{"markets": [], "cursor": ""}', '{"markets": [{"ticker": "SYNB-1-T"}], "cursor": ""}', "[" * 100_000])
@pytest.mark.parametrize("free", [5e9, 50e9], ids=["小卷", "充足"])
def test_one_bad_catalog_page_never_stops_healthy_lanes(tmp_path, keys, capsys, monkeypatch, bad, free, late):
    """坏目录期间各路不变；其后目录变空，时钟推进到原定收盘与保留期之后，仅到期的系列退出。"""
    limited(monkeypatch, free)
    ex, now = Exchange(), [time.time_ns()]
    ex.list(("SYNB-1", ["SYNB-1-T"], -60, 600), ("SYNW-D", ["SYNW-D-1", "SYNW-D-2"], -60, 7200))

    async def steps(live):
        await until(lambda: ex.subscribed() == 4)
        live.public.clock = lambda: now[0]
        tasks, done = {n: t for n, (*_, t) in live.lanes.items()}, merges(live, late)
        for spoil in (lambda series, body: bad if series == "SYNB" else body, lambda series, body: body, lambda series, body: '{"markets": [], "cursor": ""}' if series == "SYNB" else body):
            ex.spoil = spoil
            await settled(done, "SYNB", 3)
            assert {n: t for n, (*_, t) in live.lanes.items()} == tasks and not any(t.done() for t in tasks.values())
        close = max(utc_ns(r["close_time"]) for r in ex.rows if r["ticker"].startswith("SYNB"))
        now[0] = close + NS  # 已收盘，仍在 2 秒保留期内
        await settled(done, "SYNB", 1)
        assert set(live.lanes) == set(tasks)
        now[0] = close + 2 * NS
        await settled(done, "SYNB", 1)
        assert set(live.lanes) == {"SYNW-D#a", "SYNW-D#b"} and not any(t.done() for n, t in tasks.items() if n.startswith("SYNW"))

    root = live_run(tmp_path, keys, ex, steps, discovery_interval_s=QUICK_S)
    assert sorted(opened(root)) == ["SYNB-1#a", "SYNB-1#b", "SYNW-D#a", "SYNW-D#b"]
    alerts = without_space(capsys, free)
    assert alerts[0] == ("discovery_shrunk" if bad.startswith('{"markets": []') else "discovery_failed") and alerts.count(alerts[0]) <= 2


@pytest.mark.parametrize("free", [5e9, 50e9], ids=["小卷", "充足"])
def test_partial_catalog_and_early_close(tmp_path, keys, capsys, monkeypatch, free):
    """少了一个市场时照录并提示一次；目录给出更早的收盘时间则据此结束；分组改变须留存。"""
    limited(monkeypatch, free)
    ex = Exchange()
    ex.list(("SYNW-1", ["SYNW-1-A"], -60, 600), ("SYNW-2", ["SYNW-2-A"], -60, 600))

    async def steps(live):
        await until(lambda: ex.subscribed() == 2)
        ex.list(("SYNW-2", ["SYNW-2-A"], -60, 600))
        seen = len(ex.rest)
        await until(lambda: len(ex.rest) >= seen + 8)
        assert set(live.lanes) == {"SYNW-1#a", "SYNW-2#a"}
        ex.list(("SYNW-1", ["SYNW-1-A"], -60, -30), ("SYNW-2", ["SYNW-2-A"], -60, 600))
        await until(lambda: set(live.lanes) == {"SYNW-2#a"})
        ex.rows[1]["event_ticker"] = "SYNW-9"
        seen = len(ex.rest)
        await until(lambda: len(ex.rest) >= seen + 6)
        assert set(live.lanes) == {"SYNW-2#a"}

    root = live_run(tmp_path, keys, ex, steps, copies=1, series=["SYNW"])
    assert without_space(capsys, free) == ["discovery_shrunk"]
    pages = [r["raw"] for r in SegmentReader(root).records() if r["kind"] == "rest_page" and r["path"] == "/markets"]
    assert "SYNW-9" in pages[-1]


def test_disk_failure_ends_the_whole_run(tmp_path, keys):
    ex = Exchange()
    ex.list(("SYNB-1", ["SYNB-1-T"], -60, 60))

    async def go():
        async with ex.serving() as port:
            c = await proven(port, load_signer(keys()))
            with SegmentStore(tmp_path / "x", environment="synthetic") as s:

                def fault(point):
                    if point == "after_write" and s._seq > 8:
                        s.failed = True

                s._fault = fault
                live = Live(s, ReadClient(c.endpoint), c, LiveConfig.from_dict(CONFIG), **FAST)
                with pytest.raises(StoreFailed):
                    await asyncio.wait_for(live.run(), 5)
                assert all(t.done() for *_, t in live.lanes.values())

    asyncio.run(go())


@pytest.mark.parametrize("line,alerts", [(1e-6, []), (86_000, ["disk_low"])])  # 不依赖本机实际剩余空间
def test_command_line_checks_then_records_until_terminated(tmp_path, keys, capsys, line, alerts):
    ex, config = Exchange(), tmp_path / "live.json"
    ex.list(("SYNB-1", ["SYNB-1-T"], -60, 600))
    config.write_text(json.dumps({**CONFIG, "min_free_gb": line}))
    d = keys()

    async def go():
        async with ex.serving() as port:
            args = ["--environment", "synthetic", "--loopback-port", str(port), "--config", str(config), "--key-dir", str(d), "--data-dir", str(tmp_path / "out")]
            assert await asyncio.to_thread(main, [*args, "--check"]) == 0
            assert len(ex.shakes) == 1 and not (tmp_path / "out").exists()
            env = {**os.environ, "PYTHONPATH": str(HERE.parent / "src")}
            proc = subprocess.Popen([sys.executable, "-B", "-m", "kqr.ingest.live", *args], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            await until(lambda: ex.subscribed() == 2, 15)
            proc.send_signal(signal.SIGTERM)
            out, err = await asyncio.to_thread(proc.communicate, None, 15)
            assert proc.returncode == 0 and [json.loads(x)["alert"] for x in err.splitlines()] == alerts and "开始录制" in out
            ex.scopes = ["read", "write"]
            assert await asyncio.to_thread(main, args) == 1
            assert await asyncio.to_thread(main, [*args[:-1], str(Path(__file__).parent / "never")]) == 1

    asyncio.run(go())
    shown = capsys.readouterr()
    assert "握手成功" in shown.out and "1 个事件、1 个市场" in shown.out and "恰为 read" in shown.err and "仓库" in shown.err
    assert KEY_ID not in shown.out + shown.err
    assert not list((tmp_path / "out" / "open").iterdir()) and sorted(opened(tmp_path / "out")) == ["SYNB-1#a", "SYNB-1#b"]


def test_g1_disc_127_02_one_data_directory_has_one_recorder(tmp_path, keys):
    """同一数据目录再起一个录制进程：拿不到目录锁即非零退出，不订阅、不写入，先起的照常。强杀之后锁随进程释放，无须清理即可接管。"""
    ex, config, out = Exchange(), tmp_path / "live.json", tmp_path / "out"
    ex.list(("SYNB-1", ["SYNB-1-T"], -60, 600))
    config.write_text(json.dumps(CONFIG))
    started = []

    async def go():
        async with ex.serving() as port:

            def launch():
                args = ["--environment", "synthetic", "--loopback-port", str(port), "--config", str(config), "--key-dir", str(d), "--data-dir", str(out)]
                started.append(subprocess.Popen([sys.executable, "-B", "-m", "kqr.ingest.live", *args], env={**os.environ, "PYTHONPATH": str(HERE.parent / "src")}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
                return started[-1]

            first = launch()
            await until(lambda: ex.subscribed() == 2, 15)
            for paused in (False, True):  # 先起的进程暂停响应、迟迟不退出时，目录仍归它，同样不得接管
                if paused:
                    first.send_signal(signal.SIGSTOP)
                second = launch()
                shown, err = await asyncio.to_thread(second.communicate, None, 15)
                assert second.returncode == 1 and "录制中止：StoreFailed" in err and "开始录制" not in shown
            first.send_signal(signal.SIGCONT)
            assert first.poll() is None and ex.subscribed() == 2 and len(ex.shakes) == 4  # 两路盘口与两路全市场消息
            first.kill()
            await asyncio.to_thread(first.wait, 15)  # 不等输出管道关闭：整理子进程至多 10 秒后才发现它已退出，接管不必等那么久
            third = launch()
            await until(lambda: ex.subscribed() == 4, 15)
            third.send_signal(signal.SIGTERM)
            await asyncio.to_thread(third.communicate, None, 15)
            assert third.returncode == 0

    d = keys()
    try:
        asyncio.run(go())
    finally:
        for x in started:
            x.kill()
            x.wait()
    rows = list(SegmentReader(out).records())
    assert len([r for r in rows if r["kind"] == "ws_open"]) == 4 and len({r["connection_instance_id"] for r in rows if r["kind"] == "ws_open"}) == 4
    writers = [k for k, _ in itertools.groupby(r["recorder_instance_id"] for r in rows)]
    assert len(writers) == len(set(writers)) == 2  # 先后两个进程各写一段，接管之后旧进程不再写入，被拒绝的两个没有写入


# ---- 落盘 ----


def test_full_sync_is_used_where_available_with_fallback(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(durable, "_FULL", 51)
    monkeypatch.setattr(durable.fcntl, "fcntl", lambda fd, op: calls.append(op))
    monkeypatch.setattr(durable.os, "fsync", lambda fd: calls.append("fsync"))
    durable.sync(1)
    assert calls == [51]

    def unsupported(fd, op):
        raise OSError(errno.ENOTSUP, "Operation not supported")

    monkeypatch.setattr(durable.fcntl, "fcntl", unsupported)
    durable.sync(1)
    assert calls == [51, "fsync"]

    def broken(fd, op):
        raise OSError(errno.EIO, "I/O error")

    monkeypatch.setattr(durable.fcntl, "fcntl", broken)
    with pytest.raises(OSError, match="I/O error"):  # 真正的写盘错误不得降级
        durable.sync(1)
    assert calls == [51, "fsync"]


def test_lanes_share_one_sync_per_interval(tmp_path, monkeypatch):
    import kqr.ingest.segments as seg

    calls, real = [], seg.sync
    with SegmentStore(tmp_path, environment="synthetic") as s:
        monkeypatch.setattr(seg, "sync", lambda fd: (calls.append(fd), real(fd)))
        for n in range(5):
            s.append({"kind": "note", "n": n})
            s.flush(unless_within_s=30)
        before = len(calls)
        s.flush()  # 无条件刷盘不受影响
        assert len(calls) == before + 1
        assert sum(fd == s._file.fileno() for fd in calls) == 2


# ---- 访问边界 ----


def reachable_by_others(root):
    return [p for p in (root, *root.rglob("*")) if p.lstat().st_mode & 0o077]


def test_raw_data_is_owner_only(tmp_path, monkeypatch):
    """默认 umask 022 下，新目录、早期的宽松目录、备份与恢复副本都只有所有者能进。"""
    from kqr.ingest.backup import backup, restore

    old = os.umask(0o022)
    try:
        with SegmentStore(tmp_path / "deep" / "d", environment="synthetic") as s:
            s.append({"kind": "note"})
            s.put_blob(b"x")
            assert reachable_by_others(s.root) == []
        root = tmp_path / "deep" / "d"
        for p in (root, *root.rglob("*")):  # 早期版本的样子
            p.chmod(0o755 if p.is_dir() else 0o444 if p.parent.name in ("sealed", "blobs") else 0o644)
        SegmentStore(root, environment="synthetic").close()
        assert reachable_by_others(root) == []
        catalog = backup(root, tmp_path / "b")
        restore(catalog, tmp_path / "r")
        for made in (tmp_path / "b", tmp_path / "r"):
            assert not made.stat().st_mode & 0o077
        assert reachable_by_others(tmp_path / "r") == []
    finally:
        os.umask(old)


def everything(root):
    """目录树的类型、权限、内容，不跟随链接。"""
    return {str(p): (p.lstat().st_mode, os.readlink(p) if p.is_symlink() else p.read_bytes() if p.is_file() else None) for p in [root, *root.rglob("*")]}


def _make(other, kind, outside):
    """本人的 0700 普通目录，以及各种与本系统相像而不是的目录。"""
    other.mkdir(mode=0o755 if kind == "wide" else 0o700)
    (other / "notes").mkdir(mode=0o755)
    (other / "notes" / "a.txt").write_text("x")
    if kind in ("same_names", "sealed_only"):
        for d in ("open", "sealed", "blobs") if kind == "same_names" else ("sealed",):
            (other / d).mkdir(mode=0o755)
            (other / d / "report.pdf").write_text("x")
    if kind == "part_link":
        shutil.rmtree(other / "notes")
        (other / "sealed").symlink_to(outside)
    if kind in ("lock_link", "lock_hardlink", "lock_directory"):
        shutil.rmtree(other / "notes")
        target = other / "writer.lock"
        {"lock_link": lambda: target.symlink_to(outside / "keep"), "lock_hardlink": lambda: os.link(outside / "keep", target), "lock_directory": target.mkdir}[kind]()
    if kind == "part_file":
        shutil.rmtree(other / "notes")
        (other / "sealed").write_text("x")


@pytest.mark.parametrize("kind", ["private", "wide", "same_names", "sealed_only", "part_link", "part_file", "lock_link", "lock_hardlink", "lock_directory"])
def test_g1_39_unrecognised_directory_is_refused_untouched(tmp_path, kind):
    from kqr.ingest.backup import backup

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").write_text("precious")
    other = tmp_path / "home"
    _make(other, kind, outside)
    with SegmentStore(tmp_path / "d", environment="synthetic") as s:
        s.append({"kind": "note"})
    before, link = [everything(other), everything(outside)], tmp_path / "link"
    link.symlink_to(tmp_path / "d")
    with pytest.raises(StoreFailed):
        SegmentStore(other, environment="synthetic")
    with pytest.raises(StoreFailed):
        backup(tmp_path / "d", other)
    with pytest.raises(StoreFailed, match="真实目录"):
        SegmentStore(link, environment="synthetic")
    assert [everything(other), everything(outside)] == before


def test_g1_39_busy_directory_and_foreign_files_are_left_alone(tmp_path):
    """锁被占用时不改动任何内容；认得出的目录里若有别的文件，照常录制但不碰它。"""
    root = tmp_path / "d"
    with SegmentStore(root, environment="synthetic") as s:
        s.append({"kind": "note"})
        s.seal()
        (root / "writer.lock").write_bytes(b"keep")
        (root / "readme.txt").write_text("x")
        (root / "sealed" / "mine.txt").write_text("x")
        for p in (root / "readme.txt", root / "sealed" / "mine.txt", root / "sealed"):
            p.chmod(0o755)
        before = everything(root)
        with pytest.raises(StoreFailed, match="另一个写进程"):
            SegmentStore(root, environment="synthetic")
        assert everything(root) == before
    SegmentStore(root, environment="synthetic").close()
    after = everything(root)
    assert [after[str(p)] == before[str(p)] for p in (root / "readme.txt", root / "sealed" / "mine.txt", root / "writer.lock")] == [True] * 3 and after[str(root / "sealed")][0] & 0o077 == 0


@pytest.mark.parametrize("part,name", [("blobs", "a" * 64), ("sealed", "b" * 64 + ".jsonl"), ("sealed", "b" * 64 + ".jsonl.xz"), ("open", "0" * 36 + "-7.jsonl"), ("damaged", "0" * 36 + "-7.jsonl")])
@pytest.mark.parametrize("kind", ["hardlink", "symlink", "directory"])
def test_g1_39_member_shared_with_outside_is_refused_untouched(tmp_path, part, name, kind):
    """名字像本系统的成员，其实与目录外的文件是同一个，或类型不对：拒绝，内外的内容与权限都不变。"""
    root, outside = tmp_path / "d", tmp_path / "outside"
    with SegmentStore(root, environment="synthetic") as s:
        s.append({"kind": "note"})
    outside.write_text("precious")
    outside.chmod(0o644)
    root.chmod(0o755)
    target = root / part / name
    {"hardlink": lambda: os.link(outside, target), "symlink": lambda: target.symlink_to(outside), "directory": target.mkdir}[kind]()
    before = everything(root), everything(outside)
    with pytest.raises(StoreFailed, match="未改动任何内容"):
        SegmentStore(root, environment="synthetic")
    assert (everything(root), everything(outside)) == before


def test_g1_39_wide_root_is_tightened_only_with_the_lock(tmp_path):
    """已有写进程占用时，过宽的根目录权限也不改；取得锁后才收紧。"""
    root = tmp_path / "d"
    with SegmentStore(root, environment="synthetic"):
        root.chmod(0o755)
        before = everything(root)
        with pytest.raises(StoreFailed, match="另一个写进程"):
            SegmentStore(root, environment="synthetic")
        assert everything(root) == before
    SegmentStore(root, environment="synthetic").close()
    assert root.stat().st_mode & 0o777 == 0o700


def test_directory_of_another_user_is_refused(tmp_path, monkeypatch):
    SegmentStore(tmp_path / "d", environment="synthetic").close()
    monkeypatch.setattr(os, "geteuid", lambda: 12345)
    with pytest.raises(StoreFailed, match="不属于当前用户"):
        SegmentStore(tmp_path / "d", environment="synthetic")
