"""认证录制。密钥全部是测试时现生成的合成密钥，服务器在本机。"""

import asyncio
import base64
import contextlib
import json
import logging
import os
import signal
import subprocess
import sys
import time
import traceback
from http import HTTPStatus
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, rsa
from helpers import HERE, snapshot
from websockets.asyncio.server import serve

import kqr.core.durable as durable
from kqr.catalog.markets import PageError
from kqr.ingest.auth import KeyRefused, load_signer
from kqr.ingest.live import Live, LiveConfig, due, main
from kqr.ingest.rest import WS_PATH, Endpoint, ReadClient, RequestRefused
from kqr.ingest.scopes import ScopeRefused
from kqr.ingest.segments import SegmentReader, SegmentStore, StoreFailed
from kqr.ingest.ws import CaptureStopped, Recorder
from kqr.standard.quality import quality_report

KEY_ID = "synthetic-key-0001"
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
            body = json.dumps(body)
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
                await ws.send(json.dumps({"id": c["id"], "type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": 1}}))
            elif c["cmd"] == "subscribe":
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
        await until(lambda: len(ex.shakes) == 4)
        ex.list(("SYNB-1", ["SYNB-1-T"], -60, 0), ("SYNB-2", ["SYNB-2-T"], 1, 60), ("SYNW-D", ["SYNW-D-1", "SYNW-D-2", "SYNW-D-3"], -60, 600))
        await until(lambda: len(ex.shakes) == 8)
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


def test_failed_discovery_keeps_recording_and_stopped_lane_retries(tmp_path, keys, capsys):
    ex = Exchange()
    ex.list(("SYNB-1", ["SYNB-1-T"], -60, 60))

    async def steps(live):
        await until(lambda: len(ex.shakes) == 1)
        ex.rows[0].pop("close_time")
        await until(lambda: "SYNB" in capsys.readouterr().err)
        assert not live.lanes["SYNB-1#a"][2].done()
        ex.refuse = lambda n: 307 if n == 2 else None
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


def test_full_disk_waits_for_space_then_resumes_in_the_same_directory(tmp_path, keys, monkeypatch, capsys):
    """写满：已落盘的记录一条不少，中断期间没有记录，清理后自动接续，不需要重启进程。"""
    import kqr.ingest.live as mod
    import kqr.ingest.segments as seg

    ex, state, real = Exchange(), {"full": False, "waits": 0}, seg.sync
    ex.list(("SYNB-1", ["SYNB-1-T"], -60, 600))

    def sync(fd):
        if state["full"]:
            raise OSError(28, "No space left on device")
        real(fd)

    monkeypatch.setattr(seg, "sync", sync)
    monkeypatch.setattr(mod.shutil, "disk_usage", lambda p: type("U", (), {"free": 0 if state["full"] else 50e9}))
    root = tmp_path / "out"

    def pause(_):  # 代替等待：第三次检查时用户已清理
        state["waits"] += 1
        if state["waits"] == 1:
            state["kept"] = [json.loads(x)["ingest_seq"] for p in (root / "open").glob("*.jsonl") for x in p.read_text().splitlines()[1:]]
        elif state["waits"] == 3:
            state["full"] = False

    monkeypatch.setattr(mod.time, "sleep", pause)

    async def until_signal(live):  # 主线程之外不能装信号处理，改为按进度停止
        shakes = len(ex.shakes)
        task = asyncio.ensure_future(live.run())
        try:
            await asyncio.wait([task, waiting := asyncio.ensure_future(until(lambda: ex.subscribed() == shakes + 2))], return_when=asyncio.FIRST_COMPLETED)
            if shakes == 0:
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
    assert [x["alert"] for x in notices(capsys) if x["alert"] in ("disk_full", "disk_recovered")] == ["disk_full", "disk_recovered"] and state["waits"] == 3
    reader = SegmentReader(root)
    seqs = [r["ingest_seq"] for r in reader.records()]
    assert seqs == list(range(len(seqs))) and set(state["kept"]) <= set(seqs) and state["kept"]
    assert not reader.damaged_spans() and not reader.unsealed and sorted(opened(root)) == ["SYNB-1#a"] * 2 + ["SYNB-1#b"] * 2


def test_other_storage_failures_still_exit(tmp_path, keys, monkeypatch):
    import kqr.ingest.live as mod

    async def broken(live):
        raise StoreFailed("写盘失败")

    monkeypatch.setattr(mod, "_until_signal", broken)
    ex = Exchange()

    async def go():
        async with ex.serving() as port:
            c = await proven(port, load_signer(keys()))
            with pytest.raises(StoreFailed):
                await asyncio.to_thread(mod._record, tmp_path / "x", "synthetic", CONFIG, ReadClient(c.endpoint), c, LiveConfig.from_dict(CONFIG))

    asyncio.run(go())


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


def test_command_line_checks_then_records_until_terminated(tmp_path, keys, capsys):
    ex, config = Exchange(), tmp_path / "live.json"
    ex.list(("SYNB-1", ["SYNB-1-T"], -60, 600))
    config.write_text(json.dumps(CONFIG))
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
            assert proc.returncode == 0 and err == "" and "开始录制" in out
            ex.scopes = ["read", "write"]
            assert await asyncio.to_thread(main, args) == 1
            assert await asyncio.to_thread(main, [*args[:-1], str(Path(__file__).parent / "never")]) == 1

    asyncio.run(go())
    shown = capsys.readouterr()
    assert "握手成功" in shown.out and "1 个事件、1 个市场" in shown.out and "恰为 read" in shown.err and "仓库" in shown.err
    assert KEY_ID not in shown.out + shown.err
    assert not list((tmp_path / "out" / "open").iterdir()) and sorted(opened(tmp_path / "out")) == ["SYNB-1#a", "SYNB-1#b"]


# ---- 落盘 ----


def test_full_sync_is_used_where_available_with_fallback(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(durable, "_FULL", 51)
    monkeypatch.setattr(durable.fcntl, "fcntl", lambda fd, op: calls.append(op))
    monkeypatch.setattr(durable.os, "fsync", lambda fd: calls.append("fsync"))
    durable.sync(1)
    assert calls == [51]

    def unsupported(fd, op):
        raise OSError(45, "Operation not supported")

    monkeypatch.setattr(durable.fcntl, "fcntl", unsupported)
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
