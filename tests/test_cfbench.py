"""结算指数录制。数值、密钥与服务器全部是合成的。"""

import asyncio
import base64
import contextlib
import json
import logging
import threading
import time
import uuid
from http import HTTPStatus
from types import SimpleNamespace
from urllib.parse import parse_qsl, urlsplit

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosedError
from websockets.frames import Close

from kqr.external import cfbench
from kqr.external.cfbench import CHANNEL, CHANNEL_5HZ, IndexClient, IndexFeed, main, reading
from kqr.external.cfbench_report import report
from kqr.external.cfbench_report import main as report_main
from kqr.ingest import segments
from kqr.ingest.auth import load_signer
from kqr.ingest.rest import WS_PATH, Endpoint, RequestRefused
from kqr.ingest.segments import SegmentReader, SegmentStore, StoreFailed

KEY_ID = "synthetic-key-0001"
KEY = ed25519.Ed25519PrivateKey.generate()
FAST = {"flush_interval_s": 0.02, "base_delay_s": 0.01, "max_delay_s": 0.02, "stall_s": 0.4}
MINUTE = 60_000
CLOSE = 1_893_456_900_000  # 整刻钟


@pytest.fixture
def keys(tmp_path):
    d = tmp_path / "keys"
    d.mkdir(mode=0o700)
    pem = KEY.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    for name, data in (("key_id", KEY_ID.encode()), ("private_key.pem", pem)):
        (d / name).write_bytes(data)
        (d / name).chmod(0o600)
    return d


def tick(ms, value="100.25", *, seq=1, late=40, channel=CHANNEL, quarter=None, trailing=None, index="BRTI", **extra):
    data = {"type": "value", "id": index, "time": ms, "value": value, **extra}
    msg = {"index_id": index, "received_at": ms + late, "data": json.dumps(data)}
    for name, given, bounds in (("last_60s_windowed_average_15min", quarter, (ms - MINUTE, ms + 1)), ("avg_60s_data", trailing, (ms - MINUTE, ms))):  # 前者含收盘那一毫秒，后者不含
        if given:
            msg[name] = {"value": given[0], "window_size": given[1]} | dict(zip(("window_start_ts_ms", "window_end_ts_exclusive"), given[2] if len(given) > 2 else bounds, strict=True))
    return {"type": channel, "sid": 1, "seq": seq, "msg": msg}


class Exchange:
    def __init__(self):
        self.scopes, self.listed, self.ticks, self.pace_s = ["read"], ["BRTI", "ETHUSD_RTI"], 3, 0
        self.shakes, self.commands, self.rest, self.sockets, self.sent = 0, [], [], [], []
        self.frame = lambda i, now, channel: tick(now + i * 1000, seq=i + 1, channel=channel)  # 第 i 条推送
        self.refuse = lambda n: None  # 第 n 次握手 → 状态码或 None
        self.reply = lambda n: None  # 第 n 次订阅 → 代替确认的消息或 None
        self.history = lambda q: (200, {"data": {"serverTime": "x", "payload": [{"time": 1, "value": "777.77"}, {"time": 2, "value": "777.78"}]}})

    def signed(self, h, path):
        try:
            KEY.public_key().verify(base64.b64decode(h["KALSHI-ACCESS-SIGNATURE"]), f"{h['KALSHI-ACCESS-TIMESTAMP']}GET{path}".encode())
        except Exception:
            return False
        return h["KALSHI-ACCESS-KEY"] == KEY_ID

    def process(self, conn, request):
        u = urlsplit(request.path)
        ok = self.signed(request.headers, u.path)
        if u.path == WS_PATH:
            self.shakes += 1
            status = self.refuse(self.shakes) if ok else 401
            return conn.respond(HTTPStatus(status), "{}") if status else None
        self.rest.append((u.path, dict(parse_qsl(u.query))))
        if not ok:
            status, body = 401, {}
        elif u.path.endswith("/api_keys"):
            status, body = 200, {"api_keys": [{"api_key_id": KEY_ID, "scopes": self.scopes}]}
        else:
            status, body = self.history(dict(parse_qsl(u.query)))
        return conn.respond(HTTPStatus(status), json.dumps(body))

    async def talk(self, ws):
        self.sockets.append(ws)
        with contextlib.suppress(Exception):
            async for text in ws:
                c = json.loads(text)
                self.commands.append(c)
                if c["cmd"] == "subscribe":
                    n = sum(x["cmd"] == "subscribe" for x in self.commands)
                    channel = c["params"]["channels"][0]
                    if other := self.reply(n):
                        await ws.send(json.dumps({"id": c["id"], **other}))
                        continue
                    await ws.send(json.dumps({"id": c["id"], "type": "subscribed", "msg": {"channel": channel, "sid": 1}}))
                    now = time.time_ns() // 10**9 * 1000
                    for i in range(self.ticks):
                        self.sent.append(json.dumps(self.frame(i, now, channel), indent=i % 5))  # 各条空白不同，改写即看得出
                        await ws.send(self.sent[-1])
                        await asyncio.sleep(self.pace_s)
                elif c["params"].get("action") == "indexlist":
                    await ws.send(json.dumps({"id": c["id"], "type": f"{CHANNEL}_indexlist", "sid": 1, "seq": 9, "msg": {"index_ids": self.listed}}))

    @contextlib.asynccontextmanager
    async def serving(self):
        async with serve(self.talk, "127.0.0.1", 0, process_request=self.process) as s:
            try:
                yield s.sockets[0].getsockname()[1]
            finally:  # 被测端已结束。命令行在自己的事件循环里退出时不关套接字（真实进程退出时由系统关），不断开就要干等两次关闭时限，共 20 秒
                for ws in self.sockets:
                    ws.transport.abort()


async def until(condition, timeout=5):
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.01)


def record(ex, keys, root, condition, **options):
    """录到 condition 成立为止，返回全部记录。"""

    async def go():
        async with ex.serving() as port:
            client = IndexClient(Endpoint("synthetic", port), load_signer(keys), base_delay_s=0.01)
            await asyncio.to_thread(client.require_read_only)
            with SegmentStore(root, environment="synthetic") as store:
                task = asyncio.create_task(IndexFeed(store, client, **{"copies": 1, **FAST, **options}).run())
                try:
                    await until(lambda: task.done() or condition())
                finally:
                    task.cancel()
                    results = await asyncio.gather(task, return_exceptions=True)
                if not isinstance(results[0], asyncio.CancelledError):
                    raise results[0]

    asyncio.run(go())
    return list(SegmentReader(root).records())


def alerts(capsys):
    return [(x["alert"], x["reason"]) for x in map(json.loads, capsys.readouterr().err.splitlines())]


# ---- 录制 ----


def test_frames_are_kept_verbatim_with_connection_and_receive_time(tmp_path, keys, caplog):
    caplog.set_level(logging.DEBUG)
    ex = Exchange()
    rows = record(ex, keys, tmp_path / "d", lambda: ex.shakes == 4, copies=2, stall_s=0.3)  # 重连说明前两次的推送都已处理完
    opens = [r for r in rows if r["kind"] == "ws_open"]
    assert {r["subscription_id"] for r in opens} == {"BRTI#a", "BRTI#b"}
    assert all(c["params"] == {"channels": [CHANNEL], "index_ids": ["BRTI"]} for c in ex.commands)
    raw = [r["raw"] for r in rows if r["kind"] == "ws_frame"]
    assert all(raw.count(text) >= ex.sent[:6].count(text) for text in ex.sent[:6])
    assert {c["cmd"] for c in ex.commands} == {"subscribe"}
    for frame in (r for r in rows if r["kind"] == "ws_frame"):
        assert frame["connection_instance_id"] in {r["connection_instance_id"] for r in opens} and frame["received_at_ns"] > 0
    stored = b"".join(p.read_bytes() for p in (tmp_path / "d").rglob("*") if p.is_file())
    logged = " ".join(x.getMessage() for x in caplog.records if x.name != "websockets.server")
    assert KEY_ID.encode() not in stored and b"KALSHI-ACCESS" not in stored
    assert KEY_ID not in logged and "KALSHI-ACCESS" not in logged


def test_a_silent_feed_is_reconnected(tmp_path, keys):
    ex = Exchange()  # 每次连接只推三条，然后保持连接但不再推送
    rows = record(ex, keys, tmp_path / "d", lambda: ex.shakes == 3)
    assert [r["reason"] for r in rows if r["kind"] == "ws_close"][:2] == ["stalled", "stalled"]


def test_unlisted_index_stalls_instead_of_looking_healthy(tmp_path, keys, capsys):
    """订阅确认不代表该指数可用：没有推送就一直算未恢复，并提示一次。"""
    ex = Exchange()
    ex.ticks = 0
    record(ex, keys, tmp_path / "d", lambda: ex.shakes == 7, stall_s=0.03)
    assert alerts(capsys) == [("capture_interrupted", "stalled")]


def broken(i, now, channel):
    """内层缺数据、内层是别的指数、数值不可读、时间在很久以后。外层都写着 BRTI。"""
    t = tick(now + i * 1000, seq=i + 1)
    data = [None, {"id": "ETHUSD_RTI", "time": now + i * 1000, "value": "1"}, {"id": "BRTI", "time": now + i * 1000, "value": "n/a"}, {"id": "BRTI", "time": now + 10**9, "value": "1"}][i % 4]
    t["msg"] |= {"data": json.dumps(data)} if data else {}
    if data is None:
        del t["msg"]["data"]
    return t


FROZEN = time.time_ns() // 10**9 * 1000


def stale(i, now, channel):
    return tick(FROZEN - i * 1000, seq=i + 1)  # 首条之后都不比之前的新


class Finished(Exception):
    pass


class VirtualLoop(asyncio.SelectorEventLoop):
    """没有事可做时直接拨快时钟，所以用例可以用生产的时限，又与机器快慢无关。"""

    def __init__(self):
        super().__init__()
        self.at, select = 0.0, self._selector.select

        def skip(timeout):
            ready = select(0)
            if not ready and timeout:
                self.at += timeout
            return ready

        self._selector.select = skip

    def time(self):
        return self.at


def replay(root, monkeypatch, plans, *, disk_s=0.0, disk_until=float("inf"), silent=False, copies=1, closing=None):
    """逐次连接推送给定的帧，推完断开；silent 时改为再无动静。帧写成 (连接后第几秒到达, 帧)，已到而未读的留在缓冲里。

    disk_s 为第 disk_until 秒之前每次刷盘阻塞的秒数。返回各次连接留存的原文，以及各次连接持续的秒数。
    """
    script, spans, flush = iter(plans), [], SegmentStore.flush

    def slow(self, **options):
        loop = asyncio.get_running_loop()
        loop.at += disk_s if loop.at < disk_until else 0
        flush(self, **options)

    class Socket:
        def __init__(self, frames):
            self.frames, self.next, self.opened = iter(frames), None, asyncio.get_running_loop().time()

        async def send(self, text):
            pass

        async def recv(self):
            self.next = self.next or next(self.frames, None)
            if self.next is None:
                if silent:
                    await asyncio.Event().wait()
                raise ConnectionClosedError(closing, None)
            at, frame = self.next if isinstance(self.next, tuple) else (0, self.next)
            if (left := self.opened + at - asyncio.get_running_loop().time()) > 0:
                await asyncio.sleep(left)
            self.next = None
            return json.dumps(frame)

    @contextlib.asynccontextmanager
    async def connect(client):
        frames = next(script, None)
        if frames is None:
            raise Finished
        ws = Socket(frames)
        try:
            yield ws
        finally:
            spans.append(asyncio.get_running_loop().time() - ws.opened)

    monkeypatch.setattr(cfbench, "_connect", connect)
    client = SimpleNamespace(endpoint=Endpoint("synthetic", 1), websocket=lambda: None)
    with SegmentStore(root, environment="synthetic") as store, pytest.raises(Finished):
        monkeypatch.setattr(SegmentStore, "flush", slow)
        try:
            asyncio.run(IndexFeed(store, client, copies=copies, base_delay_s=0, max_delay_s=0, seal_s=1e9).run(), loop_factory=VirtualLoop)
        finally:
            monkeypatch.setattr(SegmentStore, "flush", flush)
    rows = list(SegmentReader(root).records())
    opened = [r["connection_instance_id"] for r in rows if r["kind"] == "ws_open"]
    return [[json.loads(r["raw"]) for r in rows if r["kind"] == "ws_frame" and r["connection_instance_id"] == c] for c in opened], spans


def closings(root):
    return [r["reason"] for r in SegmentReader(root).records() if r["kind"] == "ws_close"]


@pytest.mark.parametrize(("closing", "kept"), [(None, [("closed_abnormal", None)]), (Close(1000, ""), [("closed_1000", None)]), (Close(1008, "too slow"), [("closed_1008", "too slow")])], ids=["没有关闭帧", "没有说明", "有说明"])
def test_the_reason_given_by_the_server_is_kept(tmp_path, monkeypatch, closing, kept):
    replay(tmp_path / "d", monkeypatch, [[]], closing=closing)
    assert [(r["reason"], r.get("close_text")) for r in SegmentReader(tmp_path / "d").records() if r["kind"] == "ws_close"] == kept


@pytest.mark.parametrize("pace_s", [0.1, 1])
@pytest.mark.parametrize("frame", [broken, stale])
def test_useless_frames_do_not_count_as_healthy(tmp_path, monkeypatch, capsys, frame, pace_s):
    """推送源源不断，但读不出新的点：只能以停滞结束，已收到的原帧全部留存。"""
    plans = [[(i * pace_s, frame(i, FROZEN, CHANNEL)) for i in range(1000)] for _ in range(cfbench.NOTICE_AFTER + 1)]
    kept, spans = replay(tmp_path / "d", monkeypatch, plans)
    assert all(15 <= x <= 15.5 for x in spans)
    assert all(got == [f for _, f in plan[: len(got)]] and len(got) >= 15 / pace_s for got, plan in zip(kept, plans, strict=True))
    assert set(closings(tmp_path / "d")) == {"stalled"}
    assert alerts(capsys) == [("capture_interrupted", "stalled")]


@pytest.mark.parametrize("copies", [1, 2])
def test_a_local_backlog_is_reported_but_never_mistaken_for_silence(tmp_path, monkeypatch, capsys, copies):
    """前 10 分钟每次刷盘卡 10 秒，缓冲里先是一长串旧帧，之后才是新的点，每 10 秒一个。不得断开，积压与追上各提示一次。"""
    base = FROZEN - 1_000_000
    plan = [(1, tick(base)), *(tick(base - i * 1000) for i in range(1, 61)), *((i * 10, tick(base + i * 1000)) for i in range(1, 200))]
    kept, spans = replay(tmp_path / "d", monkeypatch, [plan] * copies, disk_s=10, disk_until=600, copies=copies)
    assert "stalled" not in closings(tmp_path / "d") and spans[0] == pytest.approx(1990)
    assert all(len(got) >= len(plan) - 1 and got == [f[1] if isinstance(f, tuple) else f for f in plan[: len(got)]] for got in kept)
    assert sorted(a for a, _ in alerts(capsys)) == ["capture_backlogged"] * copies + ["capture_caught_up"] * copies
    assert sorted((r["state"], r["subscription_id"]) for r in SegmentReader(tmp_path / "d").records() if r["kind"] == "ws_backlog") == [(s, n) for s in ("ended", "started") for n in ("BRTI#a", "BRTI#b")[:copies]]
    for lane in report(tmp_path / "d")["lanes"].values():
        assert lane["frames_received"] == lane["frames_kept"] > 0 and lane["longest_block_ms"] >= 10_000
        assert (lane["backlogs"], lane["backlogs_unfinished"]) == (1, 0)


@pytest.mark.parametrize("copies", [1, 2])
def test_a_new_connection_never_reports_the_backlog_of_a_dead_one_as_read(tmp_path, monkeypatch, capsys, copies):
    """积压中断线：未读的帧可能已丢。新连接先超时再收到新点，不能替旧连接报追上。"""
    base = FROZEN - 1_000_000
    first = [(1, tick(base)), *(tick(base - i * 1000) for i in range(1, 10))]
    second = [(5, tick(base + 1000)), (10, tick(base + 2000)), (20, tick(base + 3000))]
    kept, _ = replay(tmp_path / "d", monkeypatch, [first] * copies + [second] * copies, disk_s=10, disk_until=60, copies=copies)
    assert len(kept) == 2 * copies and all(len(x) >= 2 for x in kept)
    assert sorted(a for a, _ in alerts(capsys)) == ["capture_backlog_lost"] * copies + ["capture_backlogged"] * copies
    lanes = report(tmp_path / "d")["lanes"].values()
    assert [(x["backlogs"], x["backlogs_unfinished"], x["backlog_ms"]) for x in lanes] == [(1, 1, {})] * copies


@pytest.mark.parametrize("copies", [1, 2])
def test_a_ten_minute_block_loses_nothing_that_had_arrived(tmp_path, monkeypatch, capsys, copies):
    """单次阻塞 600 秒，其间每秒一点照常到达。恢复后逐帧读完，两路都不断开。库的心跳不在此模拟之内。"""
    base = FROZEN - 1_000_000
    plan = [(1 + i, tick(base + i * 1000)) for i in range(900)]
    kept, _ = replay(tmp_path / "d", monkeypatch, [plan] * copies, disk_s=600, disk_until=2, copies=copies)
    assert "stalled" not in closings(tmp_path / "d")
    assert all(len(x) >= 899 and x == [f for _, f in plan[: len(x)]] for x in kept)
    lanes = report(tmp_path / "d")["lanes"]
    assert len(lanes) == copies and all(x["missing_seconds"] == 0 and x["breaks"] == 0 for x in lanes.values())


@pytest.mark.parametrize("copies", [1, 2])
@pytest.mark.parametrize("pace_s", [0.02, 0.2, 1])
def test_silence_behind_useless_frames_is_found_soon_after_the_disk_recovers(tmp_path, monkeypatch, capsys, pace_s, copies):
    """最坏情形：对方只推旧帧，前 120 秒每次刷盘还卡 1 秒。读完积压后，至多再过一个停滞时限就断开。"""
    plan = [(0, tick(FROZEN)), *((i * pace_s, tick(FROZEN - 1000)) for i in range(1, int(200 / pace_s)))]
    _, spans = replay(tmp_path / "d", monkeypatch, [plan] * copies, disk_s=1, disk_until=120, copies=copies)
    assert max(spans) <= 120 + 1 + 15.5 and "stalled" in closings(tmp_path / "d")


@pytest.mark.parametrize(("disk_s", "latest"), [(0, 15.5), (0.05, 15.6), (10, 36)])
def test_real_silence_is_noticed_in_time_even_on_a_slow_disk(tmp_path, monkeypatch, capsys, disk_s, latest):
    """缓冲确实空着，就说明阻塞期间对方也没有推送：不能靠本机阻塞掩盖。至多再晚两次刷盘。"""
    _, spans = replay(tmp_path / "d", monkeypatch, [[tick(FROZEN)]], disk_s=disk_s, silent=True)
    assert 15 <= spans[0] <= latest and closings(tmp_path / "d") == ["stalled"]
    assert "capture_backlogged" not in [a for a, _ in alerts(capsys)]


@pytest.mark.parametrize(("offsets", "recovers"), [([0, 0, 0], False), ([0, -1000, -2000], False), ([-1000, 0, 1000], True)])
def test_only_a_newer_source_time_recovers_after_reconnect(tmp_path, monkeypatch, capsys, offsets, recovers):
    """首次连接给出一个有效点；之后先静默到提示中断，再重连后推送同时刻、倒序或真正更新的点。"""
    plans = [[tick(FROZEN)], *[[]] * cfbench.NOTICE_AFTER, [tick(FROZEN + x, f"10{i}.5", seq=i + 1) for i, x in enumerate(offsets)]]
    assert replay(tmp_path / "d", monkeypatch, plans)[0] == plans
    assert [a for a, _ in alerts(capsys)] == ["capture_interrupted"] + ["capture_resumed"] * recovers


def not_a_quote(value):
    return lambda i, now, channel: tick(now + i * 1000, value, seq=i + 1)


@pytest.mark.parametrize("value", [True, False, None, [], {}, "", " 1", "1e3", "NaN", float("nan"), float("inf"), 0, "0.00", "-1.5"])
def test_values_that_are_not_quotes_are_unreadable(tmp_path, value):
    message = not_a_quote(value)(0, CLOSE, CHANNEL)
    with pytest.raises(ValueError):
        reading(message)
    r = report(store_of(tmp_path / "d", [(CLOSE + 50, message)]))
    assert r["ticks"] == 0 and r["unreadable"] == 1


@pytest.mark.parametrize(("value", "text"), [("100.20", "100.20"), (100, "100"), (100.25, "100.25")])
def test_quotes_keep_their_text(value, text):
    assert reading(not_a_quote(value)(0, CLOSE, CHANNEL))[1] == text


@pytest.mark.parametrize("value", [True, False])
def test_boolean_values_never_look_healthy_and_a_real_one_recovers_once(tmp_path, monkeypatch, capsys, value):
    bad, good = ([tick(FROZEN + i * 1000, x, seq=i + 1) for i in range(3)] for x in (value, "100.25"))
    plans = [bad] * cfbench.NOTICE_AFTER + [good]
    assert replay(tmp_path / "d", monkeypatch, plans)[0] == plans
    assert [a for a, _ in alerts(capsys)] == ["capture_interrupted", "capture_resumed"]
    r = report(tmp_path / "d")
    assert r["unreadable"] == 3 * cfbench.NOTICE_AFTER and set(r["decimals"]) == {"2"}


def test_replayed_ticks_after_reconnect_are_not_a_recovery(tmp_path, monkeypatch, capsys):
    old, new = ([tick(FROZEN + at + i * 1000, seq=i + 1) for i in range(3)] for at in (0, 55_000))
    plans = [old] * (cfbench.NOTICE_AFTER + 1) + [new]
    assert replay(tmp_path / "d", monkeypatch, plans)[0] == plans
    assert [a for a, _ in alerts(capsys)] == ["capture_interrupted", "capture_resumed"]


@pytest.mark.parametrize("frame", [broken, stale, not_a_quote(True), not_a_quote(False)])
def test_check_separates_access_from_usable_data(keys, capsys, monkeypatch, frame):
    monkeypatch.setattr("kqr.external.cfbench.CHECK_WAIT_S", 0.3)
    ex = Exchange()
    ex.frame, ex.ticks = frame, 8
    assert cli(ex, "--key-dir", keys, "--check") == 1
    got = capsys.readouterr()
    assert "BRTI 在可用列表中" in got.out and "数据可用" not in got.out
    assert "已授权" in got.err and "收到 8 条推送" in got.err


def test_disconnect_resumes(tmp_path, keys):
    ex = Exchange()

    async def drop():
        await until(lambda: len(ex.commands) == 1)
        await ex.sockets[0].close()

    original = ex.talk

    async def talk(ws):
        first = not ex.sockets
        task = asyncio.create_task(drop()) if first else None
        await original(ws)
        if task:
            await task

    ex.talk = talk
    rows = record(ex, keys, tmp_path / "d", lambda: len(ex.commands) == 2, stall_s=5)
    assert [r["kind"] for r in rows if r["kind"] in ("ws_open", "ws_close")] == ["ws_open", "ws_close", "ws_open", "ws_close"]


@pytest.mark.parametrize("failure", ["handshake", "code"])
def test_denied_access_is_reported_at_once_and_retried_slowly(tmp_path, keys, capsys, failure):
    ex = Exchange()
    if failure == "handshake":
        ex.refuse = lambda n: 403 if n == 1 else None
    else:
        ex.reply = lambda n: {"type": "error", "msg": {"code": 9, "msg": "x"}} if n == 1 else None
    started = time.monotonic()
    record(ex, keys, tmp_path / "d", lambda: ex.shakes == 2 and len(ex.commands) == (1 if failure == "handshake" else 2), rejected_retry_s=0.3, stall_s=5)
    assert time.monotonic() - started >= 0.3
    seen = alerts(capsys)
    assert seen[0][0] == "capture_interrupted" and ("403" if failure == "handshake" else "rejected_9") in seen[0][1]
    assert len(seen) <= 2 and (len(seen) == 1 or seen[1][0] == "capture_resumed")


def test_transient_error_is_retried_quickly(tmp_path, keys, capsys):
    ex = Exchange()
    ex.reply = lambda n: {"type": "error", "msg": {"code": 10}} if n == 1 else None
    rows = record(ex, keys, tmp_path / "d", lambda: len(ex.commands) == 2, rejected_retry_s=60, stall_s=5)
    assert "rejected_10" in [r["reason"] for r in rows if r["kind"] == "ws_close"]
    assert alerts(capsys) == []


def test_write_failure_ends_the_whole_recorder(tmp_path, keys, monkeypatch):
    ex = Exchange()
    original = SegmentStore.append

    def append(self, rec):
        if rec["kind"] == "ws_frame":
            raise StoreFailed("synthetic")
        return original(self, rec)

    monkeypatch.setattr(SegmentStore, "append", append)
    with pytest.raises(StoreFailed):
        record(ex, keys, tmp_path / "d", lambda: False, copies=2)


def test_segments_are_sealed_on_a_timer(tmp_path, keys):
    ex, root = Exchange(), tmp_path / "d"
    record(ex, keys, root, lambda: len(list((root / "sealed").glob("*.jsonl"))) >= 1, seal_s=0.1, stall_s=30)


def test_history_is_signed_without_query_and_needs_proof(keys):
    ex = Exchange()

    async def go():
        async with ex.serving() as port:
            c = IndexClient(Endpoint("synthetic", port), load_signer(keys))
            with pytest.raises(RequestRefused):
                await asyncio.to_thread(c.history, "BRTI", 1_893_456_000)
            await asyncio.to_thread(c.require_read_only)
            await asyncio.to_thread(c.history, "BRTI", 1_893_456_000)

    asyncio.run(go())
    assert ex.rest[1:] == [("/trade-api/v2/cfbenchmarks/history/values", {"id": "BRTI", "timespan": "HOUR", "timestamp": "2030-01-01T00:00:00.000Z"})]


# ---- 命令行 ----


def cli(ex, *args):
    async def go():
        async with ex.serving() as port:
            return await asyncio.to_thread(main, ["--environment", "synthetic", "--loopback-port", str(port), *map(str, args)])

    return asyncio.run(go())


def test_check_reports_access_without_values_and_writes_nothing(tmp_path, keys, capsys):
    before = sorted(tmp_path.rglob("*"))
    assert cli(Exchange(), "--key-dir", keys, "--check") == 0
    out = capsys.readouterr().out
    assert "恰为 read" in out and "BRTI 在可用列表中" in out and "BRTI 数据可用" in out and out.count("2 个点") == 2
    assert "777" not in out and "100.25" not in out and KEY_ID not in out
    assert sorted(tmp_path.rglob("*")) == before


def test_check_fails_when_the_index_is_unavailable(keys, capsys):
    ex = Exchange()
    ex.listed = ["ETHUSD_RTI"]
    assert cli(ex, "--key-dir", keys, "--check") == 1
    assert "BRTI 不在可用列表中" in capsys.readouterr().err
    ex = Exchange()
    ex.reply = lambda n: {"type": "error", "msg": {"code": 9}}
    assert cli(ex, "--key-dir", keys, "--check") == 1
    assert "rejected_9" in capsys.readouterr().err


def test_check_treats_history_as_optional(keys, capsys):
    ex = Exchange()
    ex.history = lambda q: (403, {})
    assert cli(ex, "--key-dir", keys, "--check") == 0
    assert capsys.readouterr().out.count("不可用（403）") == 2


def test_excess_scope_and_foreign_directories_are_refused(tmp_path, keys, capsys):
    ex = Exchange()
    ex.scopes = ["read", "write"]
    assert cli(ex, "--key-dir", keys, "--data-dir", tmp_path / "d") == 1 and ex.shakes == 0
    with SegmentStore(tmp_path / "market", environment="synthetic", config={"live": {}}) as s:
        s.append({"kind": "ws_event", "received_at_ns": 1})
    ex = Exchange()
    assert cli(ex, "--key-dir", keys, "--data-dir", tmp_path / "market") == 1 and ex.shakes == 0
    assert "其他录制" in capsys.readouterr().err
    assert cli(ex, "--key-dir", keys) == 1  # 录制必须给出目录


def recording(ex, keys, root, monkeypatch, act):
    """从命令行录制，act(feed, 任务) 结束后正常停止。返回退出码。"""

    async def until_signal(feed):  # 主线程之外不能装信号处理
        task = asyncio.ensure_future(feed.run())
        acting = asyncio.ensure_future(act(feed))
        try:
            await asyncio.wait([task, acting], return_when=asyncio.FIRST_COMPLETED)
            if task.done():
                task.result()
            acting.result()
        finally:
            for t in (task, acting):
                t.cancel()
            await asyncio.gather(task, acting, return_exceptions=True)

    monkeypatch.setattr(cfbench, "_until_signal", until_signal)
    return cli(ex, "--key-dir", keys, "--data-dir", root, "--copies", 1)


def test_a_blocked_disk_does_not_delay_receiving(tmp_path, keys, monkeypatch):
    """落盘一直卡着，推送照收，收到时刻如实；放行后全部落盘。"""
    ex, gate, released, sync = Exchange(), threading.Event(), [], segments.sync
    ex.ticks, ex.pace_s = 20, 0.01

    def blocked(fd):
        released.append(gate.wait(3))
        sync(fd)

    async def act(feed):
        monkeypatch.setattr(segments, "sync", blocked)
        await until(lambda: feed._latest["BRTI#a"] and len(ex.sent) == 20 and feed._latest["BRTI#a"] == json.loads(json.loads(ex.sent[-1])["msg"]["data"])["time"])
        act.at = time.time_ns()
        gate.set()

    assert recording(ex, keys, tmp_path / "d", monkeypatch, act) == 0
    assert released and all(released), "落盘放行之前就应收完"
    frames = [r for r in SegmentReader(tmp_path / "d").records() if r["kind"] == "ws_frame"]
    assert [r["raw"] for r in frames[1:]] == ex.sent and all(r["received_at_ns"] <= act.at for r in frames)
    (lane,) = report(tmp_path / "d")["lanes"].values()
    assert lane["closed"] == {"cancelled": 1} and lane["frames_received"] == lane["frames_kept"] == 21


def test_a_failed_disk_ends_the_recorder_even_when_nothing_arrives(tmp_path, keys, monkeypatch, capsys):
    ex = Exchange()
    ex.ticks = 0

    def broken(fd):
        raise OSError(5, "synthetic")

    async def act(feed):
        await until(lambda: ex.commands)
        monkeypatch.setattr(segments, "sync", broken)
        feed.store.append({"kind": "ws_event", "received_at_ns": 1})
        await asyncio.sleep(5)

    started = time.monotonic()
    assert recording(ex, keys, tmp_path / "d", monkeypatch, act) == 1 and time.monotonic() - started < 4
    assert "录制中止：StoreFailed" in capsys.readouterr().err


def test_a_stalled_receiver_is_recorded(tmp_path, keys, monkeypatch):
    async def act(feed):
        await asyncio.sleep(0.3)
        time.sleep(1.3)
        await asyncio.sleep(0.1)

    assert recording(Exchange(), keys, tmp_path / "d", monkeypatch, act) == 0
    found = report(tmp_path / "d")["storage"]
    assert found["receive_stalls"] == 1 and 1000 <= found["receive_stall_ms"]["max"] < 5000 and found["write_backlogs"] == 0


# ---- 实测报告 ----


def store_of(root, *connections):
    """每个连接为 [(收到时刻毫秒, 消息)]，首项之前一秒建连。"""
    with SegmentStore(root, environment="synthetic") as s:
        for n, frames in enumerate(connections):
            base = {"source": "kalshi_ws", "connection_instance_id": f"c{n}"}
            s.append({**base, "kind": "ws_open", "subscription_id": "BRTI#a", "received_at_ns": (frames[0][0] - 1000) * 10**6})
            for at, m in frames:
                s.append({**base, "kind": "ws_frame", "received_at_ns": at * 10**6, "raw": m if isinstance(m, str) else json.dumps(m)})
    return root


def test_report_measures_grid_precision_gaps_delay_and_replay(tmp_path):
    t = CLOSE
    first = [(t + s * 1000 + 100, tick(t + s * 1000, "100.2", seq=s + 1)) for s in range(5)]
    second = [
        (t + 9100, tick(t + 4000, "100.2", seq=1)),  # 重连后补发的旧值
        (t + 9100, tick(t + 9000, "100.25", seq=2, repeatOfPreviousValue=True)),
        (t + 10300, tick(t + 10_200, "100.253", seq=5)),
        (t + 11100, "not json"),
        (t + 11100, tick(t + 10_200, "999", seq=6)),
        (t + 11100, tick(t + 11_000, "1", seq=7, index="ETHUSD_RTI")),
        (t + 11100, {**tick(t + 11_000, seq=8), "msg": {"index_id": "BRTI", "received_at": 1, "data": "{}"}}),
    ]
    r = report(store_of(tmp_path / "d", first, second))
    assert r["connections"] == 2 and r["ticks"] == 9 and r["distinct_times"] == 7
    assert r["missing_seconds"] == 4 and r["gaps"] == [{"from_s": t // 1000 + 5, "seconds": 4}]
    assert r["off_grid"] == 1 and r["decimals"] == {"0": 1, "1": 6, "2": 1, "3": 1}
    assert r["replayed_after_open"] == 1 and r["conflicts"] == 1 and r["unreadable"] == 2 and r["seq_gaps"] == 1
    assert r["extra_fields"] == {"repeatOfPreviousValue": 1}
    assert r["source_to_local_ms"]["p50"] == 100 and r["source_to_exchange_ms"] == {"p50": 40, "p95": 40, "p99": 40, "max": 40}
    assert "100.2" not in json.dumps(r)


@pytest.mark.parametrize("endpoint", ["close_inclusive", "close_exclusive"])
def test_report_finds_which_window_reproduces_the_quarter_average(tmp_path, endpoint):
    values = {s: 100 + s for s in range(-60, 1)}
    window = range(-59, 1) if endpoint == "close_inclusive" else range(-60, 0)
    average = f"{sum(values[s] for s in window) / 60:.8f}"
    frames = [(CLOSE + s * 1000 + 50, tick(CLOSE + s * 1000, str(v), seq=s + 61, quarter=(average, 60) if s == 0 else None)) for s, v in values.items()]
    q = report(store_of(tmp_path / "d", frames))["quarter_average"]
    assert q == verdicts("quarters", "confirmed" if endpoint == "close_inclusive" else "different", bounds={"-60000..1": 1}, **{endpoint: 1})
    q = report(store_of(tmp_path / "e", frames[:30] + frames[31:]))["quarter_average"]
    assert q == verdicts("quarters", "incomplete", bounds={"-60000..1": 1})


def verdicts(unit, *found, bounds, close_inclusive=0, close_exclusive=0, missing=0, unreadable=0):
    """每个均值恰好一种结论；应有数为读到的、缺失的与读不出的之和。"""
    names = ("confirmed", "different", "indistinct", "incomplete", "partial", "conflicting", "window_missing", "window_mismatched")
    due = {"expected": len(found) + missing + unreadable, "missing": missing, "unreadable": unreadable, "checkable": sum(k in names[:3] for k in found)}
    return {unit: len(found), **due, **{k: found.count(k) for k in names}, "close_inclusive": close_inclusive, "close_exclusive": close_exclusive, "bounds": bounds}


def closing_minute(root, quarter, *, flat=False, skip=None, again=None):
    """整刻钟前 60 秒逐秒一条，收盘那条附带给定的均值；again 为另一路给出的均值。"""
    values = {s: 100 if flat else 100 + s for s in range(-60, 1) if s != skip}
    lane = lambda q: [(CLOSE + s * 1000 + 50, tick(CLOSE + s * 1000, str(v), seq=s + 61, quarter=q if s == 0 else None)) for s, v in values.items()]  # noqa: E731
    return report(store_of(root, *map(lane, [quarter, *([again] if again else [])])))["quarter_average"]


RISING = f"{sum(range(41, 101)) / 60:.8f}"  # 含收盘秒、不含开头秒


@pytest.mark.parametrize("bounds", [(CLOSE - 61_000, CLOSE - 999), (CLOSE - 59_000, CLOSE + 1001), (CLOSE - 60_000, CLOSE + 1001)])
def test_an_average_of_another_window_is_never_confirmed(tmp_path, bounds):
    """价格不变时各窗口的均值都相同，只看数值会误认。窗口起止与约定不符就不能确认；两种窗口的对照仍给出，只作诊断。"""
    q = closing_minute(tmp_path / "d", ("100.00000000", 60, bounds), flat=True)
    assert q == verdicts("quarters", "window_mismatched", bounds={f"{bounds[0] - CLOSE}..{bounds[1] - CLOSE}": 1}, close_inclusive=1, close_exclusive=1)


def test_an_average_is_checked_with_the_sixty_points_it_needs(tmp_path):
    assert closing_minute(tmp_path / "a", (RISING, 60), skip=-60) == verdicts("quarters", "confirmed", bounds={"-60000..1": 1}, close_inclusive=1)
    assert closing_minute(tmp_path / "b", (RISING, 60), skip=-59) == verdicts("quarters", "incomplete", bounds={"-60000..1": 1})


@pytest.mark.parametrize("given, again, found, bounds", [
    ((RISING, 60, (None, CLOSE)), None, "window_missing", {}),
    ((RISING, 60), ("1.00000000", 60), "conflicting", {}),
    ((RISING, 60), (RISING, 60, (CLOSE - 61_000, CLOSE)), "conflicting", {}),
    ((RISING, 59), None, "partial", {}),
    ((RISING, 60, (CLOSE - MINUTE, CLOSE)), None, "confirmed", {"-60000..0": 1}),
])  # fmt: skip
def test_averages_that_cannot_be_judged_are_listed_apart(tmp_path, given, again, found, bounds):
    """末项：官方示例把终点写成该条的源时间，与文字所说含收盘秒并存，两种写法都认。"""
    q = closing_minute(tmp_path / "d", given, again=again)
    one_way = {"close_inclusive": q["close_inclusive"], "close_exclusive": q["close_exclusive"]}
    assert q == verdicts("quarters", found, bounds=bounds, **one_way)


def test_a_flat_price_cannot_tell_the_windows_apart(tmp_path):
    assert closing_minute(tmp_path / "d", ("100.00000000", 60), flat=True)["indistinct"] == 1


@pytest.mark.parametrize("wrong", [CLOSE * 10**6, CLOSE + 62_501, CLOSE - 2 * 86_400_000, -(10**18)])
def test_an_absurd_source_time_is_set_apart(tmp_path, wrong):
    """误把纳秒当毫秒，或远离交易所收到的时刻：原帧照留、单独计数，不进覆盖、均值窗口与延迟，报告照常完成。"""
    frames = [(CLOSE + s * 1000 + 50, tick(CLOSE + s * 1000, seq=s + 1)) for s in range(3)]
    bad = tick(wrong, "7", seq=4, quarter=("7.00000000", 60), trailing=("7.00000000", 60))
    bad["msg"]["received_at"] = CLOSE + 2500
    frames.append((CLOSE + 2550, bad))
    frames.append((CLOSE + 3050, tick(CLOSE + 3000, seq=5)))
    usual = report(store_of(tmp_path / "a", frames[:3] + frames[4:]))
    r = report(store_of(tmp_path / "b", frames))
    assert (r.pop("unusable_times"), usual.pop("unusable_times")) == (1, 0) and usual.pop("seq_gaps") == 1 and r.pop("seq_gaps") == 0
    assert r == usual and r["missing_seconds"] == 0 and r["ticks"] == 4


def test_an_absurd_exchange_time_is_set_apart(tmp_path):
    odd = tick(CLOSE + 1000, seq=2)
    odd["msg"]["received_at"] = CLOSE * 10**6
    r = report(store_of(tmp_path / "d", [(CLOSE + 50, tick(CLOSE)), (CLOSE + 1050, odd)]))
    assert r["unusable_times"] == 1 and r["source_to_exchange_ms"]["max"] == 40


def test_frames_with_an_absurd_time_still_count_as_received(tmp_path):
    with SegmentStore(tmp_path / "d", environment="synthetic") as store:
        base = {"source": "kalshi_ws", "connection_instance_id": "c"}
        store.append({**base, "kind": "ws_open", "subscription_id": "BRTI#a", "received_at_ns": CLOSE * 10**6})
        for at, ms in ((1, CLOSE), (2, CLOSE * 10**6), (3, CLOSE + 1000)):
            store.append({**base, "kind": "ws_frame", "received_at_ns": CLOSE * 10**6 + at, "raw": json.dumps(tick(ms))})
        store.append({**base, "kind": "ws_close", "received_at_ns": CLOSE * 10**6 + 4, "reason": "cancelled", "frames": 3, "longest_block_ms": 0})
    (lane,) = report(tmp_path / "d")["lanes"].values()
    assert (lane["frames_received"], lane["frames_kept"], lane["missing_seconds"], lane["breaks"]) == (3, 3, 0, 0)


def test_report_checks_the_trailing_average_apart_from_the_quarter_average(tmp_path):
    """同一条推送带两种均值，窗口各不相同，分开核对。每分钟核对一次；本例含整刻钟与其后一分钟，后者的均值故意给错。"""
    values = {s: 100 + s * s % 37 for s in range(-60, 61)}
    mean = lambda window: f"{sum(values[s] for s in window) / 60:.8f}"  # noqa: E731
    given = {0: {"quarter": (mean(range(-59, 1)), 60), "trailing": (mean(range(-60, 0)), 60)}, 60: {"trailing": ("1.00000000", 60)}, 30: {"trailing": ("n/a", 60)}}
    frames = [(CLOSE + s * 1000 + 50, tick(CLOSE + s * 1000, str(v), seq=s + 61, **given.get(s, {}))) for s, v in values.items()]
    r = report(store_of(tmp_path / "d", frames))
    assert r["quarter_average"] == verdicts("quarters", "confirmed", bounds={"-60000..1": 1}, close_inclusive=1)
    assert r["trailing_average"] == verdicts("minutes", "confirmed", "different", bounds={"-60000..0": 2}, close_exclusive=1, missing=1)  # 首分钟没有附带
    assert r["unreadable_averages"] == 1 and r["ticks"] == 121


QUARTER = 15 * MINUTE


@pytest.mark.parametrize("lanes, missing, unreadable", [
    ([[True, None]], 1, 0),
    ([[True, "n/a"]], 0, 1),
    ([[True, None], [None, True]], 0, 0),
    ([[True, None], [True, None]], 1, 0),
    ([["n/a", True], [True, None]], 0, 0),
    ([[True, None, "silent", True]], 2, 0),
])  # fmt: skip
def test_averages_that_never_came_are_counted(tmp_path, lanes, missing, unreadable):
    """首末之间每个整刻钟都应有一个均值。没有附带的与读不出的分别列出，各路按同一时点合并；整刻钟那条推送没有到的也算缺。"""
    one = lambda i, x: tick(CLOSE + i * QUARTER, seq=i + 1, quarter=(("1.00000000" if x is True else x), 60) if x else None)  # noqa: E731
    frames = [[(CLOSE + i * QUARTER + 50, one(i, x)) for i, x in enumerate(lane) if x != "silent"] for lane in lanes]
    q = report(store_of(tmp_path / "d", *frames))["quarter_average"]
    due = len(lanes[0])
    assert (q["expected"], q["missing"], q["unreadable"], q["quarters"], q["checkable"]) == (due, missing, unreadable, due - missing - unreadable, 0)


@pytest.mark.parametrize("value", ["1.00000000", "n/a"])
def test_averages_on_the_fast_channel_never_count(tmp_path, value):
    """5Hz 频道不该附带均值。带了的另计，好坏都不进覆盖与核对。"""
    fast = tick(CLOSE, channel=CHANNEL_5HZ, quarter=(value, 60), trailing=(value, 60))
    r = report(store_of(tmp_path / "d", [(CLOSE + 50, fast)]))
    assert r["quarter_average"] == verdicts("quarters", bounds={}) and r["trailing_average"] == verdicts("minutes", bounds={})
    assert r["stray_averages"] == 2 and r["unreadable_averages"] == 0


@pytest.mark.parametrize("fast_ms, value", [(CLOSE - 30_000, "70"), (CLOSE - 30_000, "7"), (CLOSE - 29_800, "70")])
def test_a_directory_holding_both_channels_is_refused(tmp_path, capsys, fast_ms, value):
    """5Hz 的值会补上标准频道缺的那一秒，或与它冲突，从而改变核对结论。两种频道只能分目录，用 --against 对照。"""
    values = {s: 100 + s for s in range(-60, 1)}
    minute = {"quarter": (RISING, 60), "trailing": (f"{sum(range(40, 100)) / 60:.8f}", 60)}
    slow = [(CLOSE + s * 1000 + 50, tick(CLOSE + s * 1000, str(v), seq=s + 61, **(minute if s == 0 else {}))) for s, v in values.items() if s != -30]
    fast = [(fast_ms + 50, tick(fast_ms, value, channel=CHANNEL_5HZ))]
    both, one, other = store_of(tmp_path / "both", slow, fast), store_of(tmp_path / "one", slow), store_of(tmp_path / "other", fast)
    for args in (["--data-dir", str(both)], ["--data-dir", str(one), "--against", str(both)]):
        assert report_main(args) == 1
        seen = capsys.readouterr()
        assert seen.out == "" and "无法生成" in seen.err
    alone, compared = report(one), report(one, other)
    assert compared.pop("against")["common_times"] == 0 and compared == alone
    assert alone["quarter_average"]["incomplete"] == alone["trailing_average"]["incomplete"] == 1 and alone["missing_seconds"] == 1


@pytest.mark.parametrize("value", ["100.25", "7"])
@pytest.mark.parametrize("fast_first", [False, True])
def test_a_full_standard_recording_mixed_with_the_fast_channel_is_refused(tmp_path, capsys, value, fast_first):
    """标准频道不缺点时，同一秒给出相同或不同的值，不论先后，都拒绝。"""
    slow = [(CLOSE + s * 1000 + 50, tick(CLOSE + s * 1000)) for s in range(3)]
    fast = [(CLOSE + 1050, tick(CLOSE + 1000, value, channel=CHANNEL_5HZ))]
    both, one = store_of(tmp_path / "both", *((fast, slow) if fast_first else (slow, fast))), store_of(tmp_path / "one", slow)
    for args in (["--data-dir", str(both)], ["--data-dir", str(one), "--against", str(both)]):
        assert report_main(args) == 1 and capsys.readouterr().out == ""


@pytest.mark.parametrize("bad", ["value", "time"])
def test_an_unusable_push_of_the_other_channel_is_refused_too(tmp_path, bad):
    """读不出或时间不可信的推送也计入帧数与异常数，同样不能混。"""
    other = tick(CLOSE * 10**6 if bad == "time" else CLOSE, "n/a" if bad == "value" else "7", channel=CHANNEL_5HZ)
    with pytest.raises(StoreFailed, match="两种频道"):
        report(store_of(tmp_path / "d", [(CLOSE + 50, tick(CLOSE)), (CLOSE + 60, other)]))


def test_a_comparison_needs_the_standard_channel_against_the_fast_one(tmp_path, capsys):
    """同一份数据自己对自己必然全部相等，不算核对。别名、两份标准、反过来传、没有推送的目录都拒绝。"""
    slow, twin = (store_of(tmp_path / name, [(CLOSE + s * 1000, tick(CLOSE + s * 1000)) for s in range(3)]) for name in ("s", "twin"))
    fast = store_of(tmp_path / "f", [(CLOSE + i * 200, tick(CLOSE + i * 200, channel=CHANNEL_5HZ)) for i in range(8)])
    (tmp_path / "alias").symlink_to(slow)
    with SegmentStore(tmp_path / "empty", environment="synthetic"):
        pass
    for main_dir, against in ((slow, slow), (slow, tmp_path / "alias"), (slow, twin), (fast, slow), (fast, fast), (slow, tmp_path / "empty"), (tmp_path / "empty", fast)):
        assert report_main(["--data-dir", str(main_dir), "--against", str(against)]) == 1
        assert capsys.readouterr().out == ""
    assert report(slow, fast)["against"] == {"common_times": 2, "equal": 2} and report(fast)["ticks"] == 8


def window(frm, to):
    return ["--from", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(CLOSE // 1000 + frm)), "--to", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(CLOSE // 1000 + to))]


def test_a_planned_window_counts_the_silence_at_both_ends(tmp_path, capsys):
    """首末推送之外的静默只有对照计划起止才看得出来。窗口含起、不含止；窗口外的推送不计，但可供首个均值复算。"""
    mean = f"{sum(range(40, 100)) / 60:.8f}"
    lanes = [[(CLOSE + s * 1000 + 50, tick(CLOSE + s * 1000, str(100 + s), seq=s + 61, **({"quarter": (RISING, 60), "trailing": (mean, 60)} if s == 0 else {}))) for s in range(-60, last)] for last in (3, 2)]
    root = store_of(tmp_path / "d", *lanes)
    assert report_main(["--data-dir", str(root), *window(0, 901)]) == 0
    plan = json.loads(capsys.readouterr().out)["planned"]
    assert (plan["seconds"], plan["missing_seconds"], plan["gaps"], plan["conflicts"]) == (901, 898, [{"from_s": CLOSE // 1000 + 3, "seconds": 898}], 0)
    assert plan["lanes"] == {"BRTI#a": {"missing_seconds": 898, "missing_points": 898}} and (plan["missing_points"], plan["off_grid"]) == (898, 0)
    assert plan["quarter_average"] == verdicts("quarters", "confirmed", bounds={"-60000..1": 1}, close_inclusive=1, missing=1)
    assert plan["trailing_average"] == verdicts("minutes", "confirmed", bounds={"-60000..0": 1}, close_exclusive=1, missing=15)
    early = report(root, window=(CLOSE - 90_000, CLOSE - 30_000))["planned"]
    assert (early["missing_seconds"], early["gaps"]) == (30, [{"from_s": CLOSE // 1000 - 90, "seconds": 30}])


def test_a_planned_window_with_nothing_in_it_is_all_missing(tmp_path):
    with SegmentStore(tmp_path / "d", environment="synthetic"):
        pass
    plan = report(tmp_path / "d", window=(CLOSE, CLOSE + 900_000))["planned"]
    assert plan["missing_seconds"] == 900 and plan["quarter_average"]["missing"] == 1 and plan["trailing_average"]["missing"] == 15


@pytest.mark.parametrize("bad", ["value", "time"])
def test_a_planned_window_over_unusable_fast_pushes_is_refused(tmp_path, capsys, bad):
    """录错了频道，不能报成标准频道全缺；标准频道自身的坏推送照常计数，缺的照算。"""
    push = lambda channel: [(CLOSE + 50, tick(CLOSE * 10**6 if bad == "time" else CLOSE, "n/a" if bad == "value" else "7", channel=channel))]  # noqa: E731
    fast, slow = store_of(tmp_path / "f", push(CHANNEL_5HZ)), store_of(tmp_path / "s", push(CHANNEL))
    assert report_main(["--data-dir", str(fast), *window(0, 60)]) == 1 and capsys.readouterr().out == ""
    assert report(fast)["ticks"] == 0
    r = report(slow, window=(CLOSE, CLOSE + MINUTE))
    assert r["unreadable"] + r["unusable_times"] == 1 and r["planned"]["missing_seconds"] == 60


def test_a_planned_window_counts_points_off_the_grid(tmp_path):
    """每秒都有推送但都偏半秒：秒数不缺，能供复算的整秒点全缺。窗口外正常，不能替窗口内遮掩。"""
    mean = f"{sum(range(40, 100)) / 60:.8f}"
    close = {"quarter": (RISING, 60), "trailing": (mean, 60)}
    usual = [(CLOSE + s * 1000 + 50, tick(CLOSE + s * 1000, str(100 + s), **(close if s == 0 else {}))) for s in range(-60, 0)]
    shifted = [(CLOSE + s * 1000 + 550, tick(CLOSE + s * 1000 + 500)) for s in range(60)]
    r = report(store_of(tmp_path / "d", usual + shifted), window=(CLOSE, CLOSE + MINUTE))
    plan = r["planned"]
    assert (plan["missing_seconds"], plan["missing_points"], plan["off_grid"]) == (0, 60, 60) and r["missing_seconds"] == 0
    assert plan["lanes"] == {"BRTI#a": {"missing_seconds": 0, "missing_points": 60}}
    assert plan["quarter_average"]["missing"] == plan["trailing_average"]["missing"] == 1


def test_a_planned_lane_that_never_appeared_is_all_missing(tmp_path, capsys):
    root = store_of(tmp_path / "d", [(CLOSE + s * 1000 + 50, tick(CLOSE + s * 1000)) for s in range(60)])
    assert report_main(["--data-dir", str(root), *window(0, 60), "--lane", "BRTI#a", "--lane", "BRTI#b"]) == 0
    plan = json.loads(capsys.readouterr().out)["planned"]
    assert plan["missing_seconds"] == 0 and plan["lanes_expected"] == ["BRTI#a", "BRTI#b"]
    assert plan["lanes"] == {"BRTI#a": {"missing_seconds": 0, "missing_points": 0}, "BRTI#b": {"missing_seconds": 60, "missing_points": 60}}
    assert report(root, window=(CLOSE, CLOSE + MINUTE))["planned"]["lanes_expected"] is None
    with pytest.raises(SystemExit):
        report_main(["--data-dir", str(root), "--lane", "BRTI#a"])


def minute_of(root, *, lane="BRTI#a", again=None):
    """一路在 [收盘−60 秒, 收盘＋60 秒) 内逐秒齐全，均值都对；again 为同一路另一连接在第 5 秒给出的值。"""
    mean = lambda a, b: f"{sum(range(a, b)) / 60:.8f}"  # noqa: E731
    push = lambda s: tick(CLOSE + s * 1000, str(100 + s), quarter=(RISING, 60) if s == 0 else None, trailing=(mean(40, 100), 60) if s == 0 else None)  # noqa: E731
    with SegmentStore(root, environment="synthetic") as store:
        for n, frames in enumerate([[(s, push(s)) for s in range(-60, 60)], *([[(5, tick(CLOSE + 5000, again))]] if again else [])]):
            base = {"source": "kalshi_ws", "connection_instance_id": f"c{n}"}
            store.append({**base, "kind": "ws_open", "subscription_id": lane, "received_at_ns": (CLOSE - 61_000) * 10**6})
            for s, m in frames:
                store.append({**base, "kind": "ws_frame", "received_at_ns": (CLOSE + s * 1000 + 50) * 10**6, "raw": json.dumps(m)})
    return root


def test_a_planned_window_says_what_falls_short(tmp_path):
    """各路合并后的零缺不等于齐全：只录到计划外的一路时，计划内的那路全缺。有冲突的点在，却不能用来复算。"""
    at = (CLOSE, CLOSE + MINUTE)
    whole_lane = minute_of(tmp_path / "a")
    fine = report(whole_lane, window=at, expected=["BRTI#a"])["planned"]
    assert fine["short"] == [] and fine["lanes_unexpected"] == []
    assert report(whole_lane, window=at)["planned"]["short"] == ["lanes_not_given"]
    other = report(minute_of(tmp_path / "b", lane="BRTI#b"), window=at, expected=["BRTI#a"])["planned"]
    assert other["missing_points"] == 0 and other["lanes"]["BRTI#a"]["missing_points"] == 60 and other["lanes_unexpected"] == ["BRTI#b"]
    assert other["short"] == ["lanes", "lanes_unexpected"]
    clash = report(minute_of(tmp_path / "c", again="7"), window=at, expected=["BRTI#a"])["planned"]
    assert (clash["missing_points"], clash["conflicts"], clash["short"]) == (0, 1, ["conflicts"])
    early = report(whole_lane, window=(CLOSE - 2 * MINUTE, CLOSE + MINUTE), expected=["BRTI#a"])["planned"]
    assert early["short"] == ["missing_points", "lanes", "trailing_average"]


def test_a_planned_window_must_make_sense(tmp_path, capsys):
    slow, fast = store_of(tmp_path / "s", [(CLOSE + 50, tick(CLOSE))]), store_of(tmp_path / "f", [(CLOSE + 50, tick(CLOSE, channel=CHANNEL_5HZ))])
    for root, args in ((slow, window(60, 0)), (slow, window(0, 60)[:2]), (slow, ["--from", "x", "--to", "y"]), (fast, window(0, 60))):
        with contextlib.suppress(SystemExit):
            assert report_main(["--data-dir", str(root), *args]) == 1
        assert capsys.readouterr().out == ""


def test_averages_are_not_expected_of_the_fast_channel(tmp_path):
    r = report(store_of(tmp_path / "d", [(CLOSE + 50, tick(CLOSE, channel=CHANNEL_5HZ))]))
    assert r["quarter_average"]["expected"] == r["trailing_average"]["expected"] == 0


def test_report_shows_when_the_delay_grew(tmp_path):
    hour = CLOSE // 3_600_000 * 3_600_000
    frames = [(hour + h * 3_600_000 + s * 1000 + delay, tick(hour + h * 3_600_000 + s * 1000, seq=1)) for h, delay in ((0, 100), (1, 1400)) for s in range(3)]
    by_hour = report(store_of(tmp_path / "d", frames))["source_to_local_ms_by_hour"]
    assert [x["p50"] for x in by_hour.values()] == [100, 1400] and all(k.endswith(":00Z") for k in by_hour)


def test_equal_values_written_differently_are_not_a_conflict(tmp_path):
    values = {s: 100 + s for s in range(-60, 1)}
    average = f"{sum(values[s] for s in range(-59, 1)) / 60:.8f}"
    one = [(CLOSE + s * 1000 + 50, tick(CLOSE + s * 1000, str(v), seq=s + 61, quarter=(average, 60) if s == 0 else None)) for s, v in values.items()]
    two = [(at, tick(CLOSE + s * 1000, f"{v}.00", seq=s + 61, quarter=(average + "0", 60) if s == 0 else None)) for (at, _), (s, v) in zip(one, values.items())]
    r = report(store_of(tmp_path / "d", one, two))
    assert r["conflicts"] == 0 and r["decimals"] == {"0": 61, "2": 61}
    assert r["quarter_average"] == verdicts("quarters", "confirmed", bounds={"-60000..1": 1}, close_inclusive=1)


def test_a_bad_average_does_not_discard_the_value(tmp_path):
    r = report(store_of(tmp_path / "d", [(CLOSE + 50, tick(CLOSE, quarter=("n/a", 60)))]))
    assert r["ticks"] == 1 and r["unreadable_averages"] == 1 and r["unreadable"] == 0 and r["quarter_average"]["quarters"] == 0


def test_report_compares_with_the_fast_channel(tmp_path, capsys):
    slow = store_of(tmp_path / "s", [(CLOSE + s * 1000, tick(CLOSE + s * 1000, f"10{s}.0")) for s in range(3)])
    fast = store_of(tmp_path / "f", [(CLOSE + i * 200, tick(CLOSE + i * 200, "100.00" if i < 5 else "7", channel=CHANNEL_5HZ)) for i in range(8)])
    assert report_main(["--data-dir", str(slow), "--against", str(fast)]) == 0
    assert json.loads(capsys.readouterr().out)["against"] == {"common_times": 2, "equal": 1}


def test_report_accounts_for_each_lane(tmp_path):
    """断口、各路缺秒、收到与留存的帧数分路列出；没有记录帧数的旧数据不算作丢失。"""
    t = CLOSE

    def rows():
        for lane, n, start, seconds, close in (("a", 0, 0, 3, {"reason": "stalled", "frames": 4, "longest_block_ms": 70}), ("a", 1, 9, 2, {"reason": "closed_1001"}), ("b", 2, 0, 11, None)):
            base = {"source": "kalshi_ws", "connection_instance_id": f"c{n}"}
            at = lambda s: (t + s * 1000 + 50) * 10**6  # noqa: E731
            yield {**base, "kind": "ws_open", "subscription_id": f"BRTI#{lane}", "received_at_ns": at(start) - 10**9}
            for s in range(start, start + seconds):
                yield {**base, "kind": "ws_frame", "received_at_ns": at(s), "raw": json.dumps(tick(t + s * 1000, seq=s + 1))}
            if n == 2:
                yield {**base, "kind": "ws_backlog", "subscription_id": "BRTI#b", "state": "started", "received_at_ns": at(4)}
                yield {**base, "kind": "ws_backlog", "subscription_id": "BRTI#b", "state": "ended", "received_at_ns": at(6)}
                yield {**base, "kind": "ws_backlog", "subscription_id": "BRTI#b", "state": "started", "received_at_ns": at(8)}
            if close:
                yield {**base, "kind": "ws_close", "received_at_ns": at(start + seconds), **close}

    with SegmentStore(tmp_path / "d", environment="synthetic") as store:
        for row in rows():
            store.append(row)
    r = report(tmp_path / "d")
    assert r["missing_seconds"] == 0
    assert r["lanes"] == {
        "BRTI#a": {"connections": 2, "closed": {"closed_1001": 1, "stalled": 1}, "missing_seconds": 6, "breaks": 1, "break_ms": {"p50": 7000, "p95": 7000, "p99": 7000, "max": 7000},
                   "frames_received": 4, "frames_kept": 3, "connections_uncounted": 1, "longest_block_ms": 70, "backlogs": 0, "backlogs_unfinished": 0, "backlogs_unpaired": 0, "backlog_ms": {}, "clock_set_back": 0},
        "BRTI#b": {"connections": 1, "closed": {}, "missing_seconds": 0, "breaks": 0, "break_ms": {},
                   "frames_received": 0, "frames_kept": 0, "connections_uncounted": 1, "longest_block_ms": None, "backlogs": 2, "backlogs_unfinished": 1, "backlogs_unpaired": 0, "backlog_ms": {"p50": 2000, "p95": 2000, "p99": 2000, "max": 2000}, "clock_set_back": 0},
    }  # fmt: skip


@pytest.mark.parametrize("closed", [True, False])
def test_report_pairs_backlogs_within_one_connection(tmp_path, closed):
    """旧连接积压后断开或进程被杀（没有 ws_close）；新连接自己又积压并追上。两路交错写入。"""
    with SegmentStore(tmp_path / "d", environment="synthetic") as store:

        def add(lane, n, kind, at, **extra):
            store.append({"source": "kalshi_ws", "connection_instance_id": f"{lane}{n}", "kind": kind, "received_at_ns": (CLOSE + at * 1000) * 10**6, **extra})

        def both(n, kind, at, **extra):
            for lane in "ab":
                add(lane, n, kind, at + (lane == "b"), **({"subscription_id": f"BRTI#{lane}"} if kind != "ws_close" else {}), **extra)

        both(0, "ws_open", 0)
        both(0, "ws_backlog", 10, state="started")
        if closed:
            both(0, "ws_backlog", 20, state="lost")
            both(0, "ws_close", 20, reason="closed_1006")
        both(1, "ws_open", 100)
        both(1, "ws_backlog", 200, state="started")
        add("a", 1, "ws_backlog", 203, subscription_id="BRTI#a", state="ended")
        add("b", 1, "ws_backlog", 206, subscription_id="BRTI#b", state="ended")
    lanes = report(tmp_path / "d")["lanes"]
    assert [(x["backlogs"], x["backlogs_unfinished"], x["backlog_ms"]["max"]) for x in lanes.values()] == [(2, 1, 3000), (2, 1, 5000)]


def test_a_clock_set_back_is_counted_but_never_measured(tmp_path):
    """本机时钟回拨：断口与积压的次数照计，时长不可信，单列而不进分位数。另一路正常。"""
    with SegmentStore(tmp_path / "d", environment="synthetic") as store:

        def add(lane, n, kind, at, **extra):
            store.append({"source": "kalshi_ws", "connection_instance_id": f"{lane}{n}", "kind": kind, "received_at_ns": (CLOSE + at * 1000) * 10**6, **extra})

        for lane, back in (("a", 3600), ("b", 0)):
            name = {"subscription_id": f"BRTI#{lane}"}
            add(lane, 0, "ws_open", 0, **name)
            add(lane, 0, "ws_frame", 1, raw=json.dumps(tick(CLOSE)))
            add(lane, 0, "ws_backlog", 10, state="started", **name)
            add(lane, 0, "ws_backlog", 14 - back, state="ended", **name)
            add(lane, 1, "ws_open", 15 - 2 * back, **name)
            add(lane, 1, "ws_frame", 16 - 2 * back, raw=json.dumps(tick(CLOSE + 1000)))
    lanes = report(tmp_path / "d")["lanes"]
    picked = [(x["breaks"], x["break_ms"].get("max"), x["backlogs"], x["backlogs_unfinished"], x["backlog_ms"].get("max"), x["clock_set_back"]) for x in lanes.values()]
    assert picked == [(1, None, 1, 0, None, 2), (1, 15_000, 1, 0, 4000, 0)]


def storage_of(root, *runs):
    """每次运行为若干 write_backlog 状态；"stalled" 为一次接收停顿。"""
    for run in runs:
        with SegmentStore(root, environment="synthetic") as store:
            for at, state in enumerate(run):
                event = {"event": "receive_stalled", "lasted_ms": 1200} if state == "stalled" else {"event": "write_backlog", "state": state, "late_ms": 9000 if state == "ended" else 5000}
                store.append({"kind": "storage_event", "source": "recorder", "received_at_ns": CLOSE * 10**6 + at, **event})
    return report(root)["storage"]


def test_report_counts_slow_writes(tmp_path):
    """写盘积压的时长取自结束记录；没有结束的只计次数。"""
    found = storage_of(tmp_path / "d", ["started", "ended", "stalled", "started"])
    assert found == {
        "receive_stalls": 1, "receive_stall_ms": {"p50": 1200, "p95": 1200, "p99": 1200, "max": 1200},
        "write_backlogs": 2, "write_backlogs_unfinished": 1, "write_backlogs_unpaired": 0, "write_late_ms": {"p50": 9000, "p95": 9000, "p99": 9000, "max": 9000},
    }  # fmt: skip


@pytest.mark.parametrize("runs, total, unfinished, unpaired", [
    ([["ended"]], 1, 0, 1),
    ([["ended", "started"]], 2, 1, 1),
    ([["started", "started", "ended"]], 2, 0, 1),
    ([["started"], ["ended"]], 2, 1, 1),
    ([["started"], ["started", "ended"]], 2, 1, 0),
])  # fmt: skip
def test_a_backlog_record_without_its_other_half_is_set_apart(tmp_path, runs, total, unfinished, unpaired):
    """开始或结束所在的段损坏时只剩一半，不能与别的一次相抵。只在同一次运行内配对，运行结束时未读完的算未完成。"""
    found = storage_of(tmp_path / "d", *runs)
    assert (found["write_backlogs"], found["write_backlogs_unfinished"], found["write_backlogs_unpaired"]) == (total, unfinished, unpaired)


@pytest.mark.parametrize("states, total, unfinished, unpaired", [(["ended"], 1, 0, 1), (["ended", "started"], 2, 1, 1), (["started", "started", "ended"], 2, 0, 1), (["lost"], 1, 0, 1), (["started", "lost"], 1, 1, 0)])
def test_a_lane_backlog_without_its_other_half_is_set_apart(tmp_path, states, total, unfinished, unpaired):
    with SegmentStore(tmp_path / "d", environment="synthetic") as store:
        for at, state in enumerate(states):
            store.append({"kind": "ws_backlog", "source": "kalshi_ws", "subscription_id": "BRTI#a", "connection_instance_id": "c", "state": state, "received_at_ns": CLOSE * 10**6 + at})
    (lane,) = report(tmp_path / "d")["lanes"].values()
    assert (lane["backlogs"], lane["backlogs_unfinished"], lane["backlogs_unpaired"]) == (total, unfinished, unpaired)


def test_damaged_segments_are_announced(tmp_path):
    """有损坏段时各项计数都可能偏少，须先看到这一项。"""
    root = tmp_path / "d"
    storage_of(root, ["started", "ended"])
    assert report(root)["damaged_segments"] == 0
    (root / "damaged" / f"{uuid.uuid4()}-1.jsonl").write_text("{}\n")
    assert report(root)["damaged_segments"] == 1


def test_report_on_an_empty_directory(tmp_path, capsys):
    with SegmentStore(tmp_path / "d", environment="synthetic"):
        pass
    assert report(tmp_path / "d")["ticks"] == 0
    assert report_main(["--data-dir", str(tmp_path / "none")]) == 1
