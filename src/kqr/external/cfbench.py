"""结算指数录制：python -m kqr.external.cfbench --environment prod --key-dir <目录> --data-dir <目录>

订阅交易所转发的 CF Benchmarks 指数（默认 BRTI），原始帧整条落盘，不解析、不改写数值。
独立进程、独立目录，与盘口录制互不影响。--check 只核对权限，不写任何数据，也不显示指数数值。
指数数据只供自身交易研究在内部留存，不得进入仓库或转交他人。
"""

import argparse
import asyncio
import contextlib
import json
import random
import ssl
import sys
import time
import uuid
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException

from kqr.core.canonical import FIXED, loads
from kqr.ingest.auth import inside_repository, load_signer
from kqr.ingest.live import _keep_awake, _until_signal
from kqr.ingest.rest import Endpoint, ReadClient, RequestFailed, RequestRefused, Response
from kqr.ingest.segments import SegmentStore, StoreFailed
from kqr.ingest.writer import BackgroundStore
from kqr.ingest.ws import NOTICE_AFTER, TRANSIENT, CaptureStopped, Courier, _emit, _NoRedirect, _notice, _quiet, _refused, deliver
from kqr.standard.continuity import whole

CHANNEL, CHANNEL_5HZ = "cfbenchmarks_value", "cfbenchmarks_value_5hz"
INDEX = "BRTI"
HISTORY_PATH = "/cfbenchmarks/history/values"
AHEAD_MS = 60_000  # 源时间最多可以比本机时钟快多少；签名本来就要求本机误差在 30 秒内
CHECK_WAIT_S = 15.0
CHECK_POINTS = 3


def quote(value: object) -> str:
    """数值的原文。文档给的是文本；整数与小数也读，其他类型（含布尔）、非定点写法与非正数都不是报价，抛 ValueError。"""
    if whole(value) or isinstance(value, Decimal):
        value = format(value, "f") if isinstance(value, Decimal) else str(value)
    if not isinstance(value, str) or not FIXED.fullmatch(value) or Decimal(value) <= 0:
        raise ValueError("数值不是报价")
    return value


def reading(message: dict) -> tuple[int, str, dict]:
    """一条推送里的 (源时间毫秒, 数值原文, 上游数据)。缺字段、内外层指数不符或数值不可读时抛 ValueError。录制与报告共用此规则。"""
    try:
        body = message["msg"]
        data = loads(body["data"])
        at, value = data["time"], quote(data["value"])
        if body["index_id"] != INDEX or data["id"] != INDEX or not whole(at) or not whole(body["received_at"]):
            raise ValueError("推送内容不合格")
    except (KeyError, TypeError, RecursionError) as e:
        raise ValueError("推送内容不合格") from e
    return at, value, data


def advance(message: dict, last_ms: int) -> int:
    """读得出且源时间比 last_ms 新时返回该源时间，否则返回 last_ms。远在将来的时间不可信，不予采用，以免此后的正常推送都显得陈旧。"""
    try:
        at = reading(message)[0]
    except ValueError:
        return last_ms
    return at if last_ms < at <= time.time_ns() // 10**6 + AHEAD_MS else last_ms


class IndexClient(ReadClient):
    """在公开数据之外只多一个固定路径：指数历史。它须签名，且账户另需开通。"""

    def history(self, index_id: str, at_s: int) -> Response:
        """自 at_s 起一小时的逐点历史。at_s 须为整点；官方说明该时段结束一小时后数据才保证齐全。"""
        if at_s % 3600:
            raise ValueError("须为整点")
        signer, endpoint = self.signer, self.endpoint
        if signer is None or self._proof != (signer, endpoint):
            raise RequestRefused("密钥权限尚未证明，不签名发送请求")
        timestamp = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(at_s))
        return self._get(HISTORY_PATH, {"id": index_id, "timespan": "HOUR", "timestamp": timestamp}, signer, endpoint)


class _Ended(Exception):
    """本次连接结束。rejected 表示权限或配置问题，马上重试没有意义。"""

    def __init__(self, reason: str, *, rejected: bool = False):
        super().__init__(reason)
        self.rejected = rejected


def _connect(client: ReadClient):
    url, headers = client.websocket()  # 签名有时效，每次建连重新取
    return _NoRedirect(url, additional_headers=headers, logger=_quiet, proxy=None, open_timeout=10, close_timeout=2)


def _subscription(channel: str) -> dict:
    return {"channels": [channel], "index_ids": [INDEX]}


def _message(text: str | bytes) -> tuple[str | None, dict, dict]:
    """(类型, 整条, msg)。看不懂的一律返回空类型；原文已先落盘。"""
    try:
        m = loads(text)
    except (ValueError, RecursionError):
        return None, {}, {}
    if not isinstance(m, dict) or not isinstance(m.get("type"), str):
        return None, {}, {}
    return m["type"], m, m["msg"] if isinstance(m.get("msg"), dict) else {}


def _raise_if_ended(kind: str | None, body: dict) -> None:
    if kind == "error":
        code = body.get("code")
        raise _Ended(f"rejected_{code if whole(code) else 'unreadable'}", rejected=whole(code) and code not in TRANSIENT)
    if kind == "unsubscribed":
        raise _Ended("subscription_ended")


CAUGHT_UP_S = 0.001  # 读取时须等这么久，就说明缓冲已读空


class _Watch:
    """区分对方静默与本机积压。静默才断开；积压只提示，断开会丢下缓冲里已到的推送。

    静默有两种证据，都从上一个新的点算起：
    - 连续两次等待都超时。第二次开始时缓冲是空的，所以到那时为止的全部时间里对方都没有新的点，本机阻塞与否都一样。
    - 一直有推送但都不新：累计真正花在等待上的时间，不含本机处理与写盘。
    积压是缓冲一直读不空时，本机处理与写盘累计占去的时间。
    """

    def __init__(self, at: float):
        self.newest, self.waited, self.blocked, self.silent, self.timeouts = at, 0.0, 0.0, 0.0, 0
        self.behind = False  # 已提示积压、尚未追上。只属于本次连接：换了连接，旧缓冲就再也读不到

    def received(self, started: float, waited: float, *, timed_out: bool) -> None:
        self.timeouts = self.timeouts + 1 if timed_out else 0
        self.waited += waited
        self.silent = max(self.waited, started - self.newest if self.timeouts > 1 else 0.0)
        if waited > CAUGHT_UP_S:
            self.blocked = 0.0

    def advanced(self, at: float) -> None:
        self.newest, self.waited, self.silent = at, 0.0, 0.0


class IndexFeed:
    """冗余连接各自录制，去重留给离线处理。无论何种断线都一直重试；只有写盘失败与权限证明失效才终止。

    是否正常只看有没有读得出、且源时间向前推进的推送。订阅得到确认、收到坏帧或重发的旧值都不算；原帧照样留存。
    """

    def __init__(self, store: SegmentStore | BackgroundStore, client: IndexClient, *, channel: str = CHANNEL, copies: int = 2, stall_s: float = 15.0, flush_interval_s: float = 0.2,
                 seal_s: float = 900.0, base_delay_s: float = 0.5, max_delay_s: float = 30.0, rejected_retry_s: float = 300.0):  # fmt: skip
        if client.endpoint.environment != store.environment:
            raise ValueError("客户端与存储的环境不一致")
        client.websocket()  # 权限未证明时在启动前就拒绝
        self.store, self.client, self.channel = store, client, channel
        self.names = [f"{INDEX}#{c}" for c in "abcd"[:copies]]
        self.stall_s, self.flush_interval_s, self.seal_s = stall_s, flush_interval_s, seal_s
        self.base_delay_s, self.max_delay_s, self.rejected_retry_s = base_delay_s, max_delay_s, rejected_retry_s
        self._alive: set[str] = set()  # 本次连接已有新数据的各路
        self._latest = dict.fromkeys(self.names, 0)  # 各路已见的最新源时间，跨连接保留
        self._told: set[str] = set()  # 已提示中断、尚未恢复的各路
        self._busy = 0.0  # 各路与定时封段累计占用事件循环的秒数；占用期间谁也读不到推送

    async def run(self) -> None:
        watch = [self.store.watch()] if isinstance(self.store, BackgroundStore) else []
        tasks = [asyncio.create_task(x) for x in (*watch, self._housekeeping(), *map(self._lane, self.names))]
        try:
            await asyncio.gather(*tasks)
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    @contextlib.contextmanager
    def _local(self):
        now = asyncio.get_running_loop().time
        started = now()
        try:
            yield
        finally:
            self._busy += now() - started

    async def _housekeeping(self) -> None:
        while True:
            await asyncio.sleep(self.seal_s)
            with self._local():
                self.store.seal()  # 封段后才能离线读取与压缩
                deliver()

    async def _lane(self, name: str) -> None:
        failures = 0
        while True:
            self._alive.discard(name)
            reason, wait_s, rejected = await self._attempt(name)
            failures = 0 if name in self._alive else failures + 1
            if (rejected or failures >= NOTICE_AFTER) and name not in self._told:
                self._told.add(name)
                _notice("capture_interrupted", name, reason)
            backoff = min(self.max_delay_s, self.base_delay_s * 2 ** min(failures, 16)) * random.uniform(0.5, 1)
            await asyncio.sleep(max(wait_s, backoff, self.rejected_retry_s if rejected else 0))

    async def _attempt(self, name: str) -> tuple[str, float, bool]:
        """连接一次，直到它结束。返回 (原因, 服务端要求的等待秒数, 是否属于被拒)。"""
        try:
            async with _connect(self.client) as ws:
                await self._session(ws, name)
        except _Ended as e:
            return str(e), 0.0, e.rejected
        except InvalidStatus as e:
            refusal, wait_s = _refused(e)
            return str(refusal or f"handshake_{e.response.status_code}"), wait_s, refusal is not None
        except ssl.SSLCertVerificationError:
            return "certificate_rejected", 0.0, True
        except (OSError, WebSocketException, TimeoutError) as e:
            return type(e).__name__, 0.0, False

    async def _session(self, ws, name: str) -> None:
        connection = str(uuid.uuid4())

        def note(kind: str, **extra) -> None:
            self.store.append({"kind": kind, "source": "kalshi_ws", "connection_instance_id": connection, "received_at_ns": time.time_ns(), **extra})

        params = _subscription(self.channel)
        with self._local():
            note("ws_open", subscription=params, subscription_id=name)
        reason, frames, longest, watch = "cancelled", 0, 0.0, None
        try:
            await ws.send(json.dumps({"id": 1, "cmd": "subscribe", "params": params}))
            now = asyncio.get_running_loop().time
            watch = _Watch(now())
            while True:
                started, busy, raw = now(), self._busy, None
                with contextlib.suppress(TimeoutError):
                    raw = await asyncio.wait_for(ws.recv(), self.flush_interval_s)
                arrived = now()
                watch.received(started, arrived - started - (self._busy - busy), timed_out=raw is None)
                frames += raw is not None
                with self._local():
                    self._report_backlog(name, watch, note)
                    if raw is not None and self._take(raw, name, note):
                        watch.advanced(arrived)
                    if watch.silent > self.stall_s:
                        raise _Ended("stalled")
                    self.store.flush(unless_within_s=self.flush_interval_s)
                watch.blocked += self._busy - busy
                longest = max(longest, self._busy - busy)
        except ConnectionClosed as e:
            reason = f"closed_{e.rcvd.code if e.rcvd else 'abnormal'}"
            raise
        except _Ended as e:
            reason = str(e)
            raise
        finally:
            if not self.store.failed:
                with self._local():
                    if watch and watch.behind:
                        note("ws_backlog", subscription_id=name, state="lost")
                        _notice("capture_backlog_lost", name, "积压未读完，连接已结束，未读的推送可能已丢")
                    note("ws_close", reason=reason, frames=frames, longest_block_ms=round(longest * 1000))  # 帧数供离线核对收到与留存是否一致
                    self.store.flush()

    def _take(self, raw: str | bytes, name: str, note: Callable) -> bool:
        """留存一帧，返回它是否带来新的点。"""
        text = raw if isinstance(raw, str) else raw.decode("utf-8", "backslashreplace")
        note("ws_frame", raw=text)
        kind, message, body = _message(text)
        _raise_if_ended(kind, body)
        latest = advance(message, self._latest[name]) if kind == self.channel else self._latest[name]
        if latest <= self._latest[name]:
            return False
        self._latest[name] = latest
        self._alive.add(name)
        if name in self._told:
            self._told.discard(name)
            _notice("capture_resumed", name, "已恢复")
        return True

    def _report_backlog(self, name: str, watch: _Watch, note: Callable) -> None:
        if watch.blocked > self.stall_s and not watch.behind:
            watch.behind = True
            note("ws_backlog", subscription_id=name, state="started")
            _notice("capture_backlogged", name, "本机处理或写盘跟不上推送，连接保持")
        elif not watch.blocked and watch.behind:
            watch.behind = False
            note("ws_backlog", subscription_id=name, state="ended")
            _notice("capture_caught_up", name, "积压已读完")


async def _check(client: IndexClient, channel: str, out: Callable[[str], None]) -> None:
    """核对频道权限、可用列表与实际推送，再试历史接口。只报有无与条数，不报数值。"""
    listed, received, usable, latest, wait_s = None, 0, 0, 0, CHECK_WAIT_S
    try:
        async with _connect(client) as ws, asyncio.timeout(wait_s):
            await ws.send(json.dumps({"id": 1, "cmd": "subscribe", "params": _subscription(channel)}))
            while listed is None or usable < CHECK_POINTS:
                kind, message, body = _message(await ws.recv())
                _raise_if_ended(kind, body)
                if kind == "subscribed":
                    out(f"频道 {channel}：订阅已确认")
                    await ws.send(json.dumps({"id": 2, "cmd": "update_subscription", "params": {"sid": body.get("sid"), "action": "indexlist"}}))
                elif kind == f"{channel}_indexlist":
                    listed = body.get("index_ids") if isinstance(body.get("index_ids"), list) else []
                    if INDEX not in listed:
                        raise CaptureStopped(f"{INDEX} 不在可用列表中（列表共 {len(listed)} 个）")
                    out(f"{INDEX} 在可用列表中（列表共 {len(listed)} 个）")
                elif kind == channel:
                    received += 1
                    newer = advance(message, latest)
                    usable, latest = usable + (newer > latest), newer
    except TimeoutError:
        access = "未取得可用列表" if listed is None else "已授权，但没有足够的可用数据"
        raise CaptureStopped(f"{access}：{wait_s:g} 秒内收到 {received} 条推送，其中有效且源时间递增的 {usable} 条") from None
    except InvalidStatus as e:
        raise CaptureStopped(f"handshake_{e.response.status_code}") from None
    except _Ended as e:
        raise CaptureStopped(str(e)) from None
    out(f"{INDEX} 数据可用：{usable} 条推送有效且源时间递增")
    hour = int(time.time()) // 3600 * 3600 - 2 * 3600
    for label, at in (("最近一个齐全的整小时", hour), ("30 天前", hour - 30 * 86_400)):
        out(f"历史接口，{label}：{await asyncio.to_thread(_history, client, at)}")


def _history(client: IndexClient, at_s: int) -> str:
    try:
        body = client.history(INDEX, at_s).json()
        points = body["data"]["payload"]
        return f"可用，{len(points)} 个点"
    except RequestFailed as e:
        return f"不可用（{e.status or '无响应'}）"
    except (RequestRefused, ValueError, KeyError, TypeError):
        return "返回内容无法识别"


def _claim(store: SegmentStore, config: dict) -> None:
    """一个目录只放一种录制，避免把指数写进盘口目录，或混用两个频道。"""
    for (header,) in store.db.execute("SELECT header FROM raw_segments"):
        if json.loads(header).get("config") != config:
            raise StoreFailed("该目录已有其他录制的数据，请另选目录")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="用只读密钥录制 CF Benchmarks 结算指数")
    p.add_argument("--environment", required=True, choices=["prod", "demo", "synthetic"])
    p.add_argument("--key-dir", required=True, type=Path)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--channel", choices=[CHANNEL, CHANNEL_5HZ], default=CHANNEL)
    p.add_argument("--copies", type=int, choices=[1, 2, 3, 4], default=2, help="冗余连接数")
    p.add_argument("--check", action="store_true", help="只核对权限与推送，不录制，不写数据")
    p.add_argument("--loopback-port", type=int, help="仅用于 synthetic")
    a = p.parse_args(argv)
    try:
        if not a.check and a.data_dir is None:
            raise RequestRefused("录制须给出 --data-dir")
        if a.data_dir and inside_repository(a.data_dir):
            raise RequestRefused("数据目录位于代码仓库内，请移到仓库之外")
        client = IndexClient(Endpoint(a.environment, a.loopback_port), load_signer(a.key_dir), max_attempts=3)
        client.require_read_only()
        _emit("stdout", "密钥权限：恰为 read")
        if a.check:
            asyncio.run(_check(client, a.channel, lambda s: _emit("stdout", s)))
            return 0
        config = {"cfbench": {"channel": a.channel, "index_id": INDEX}}
        with SegmentStore(a.data_dir, environment=a.environment, config=config) as store:
            _claim(store, config)
            if store.damages:
                _emit("stderr", f"警告：{len(store.damages)} 个段中部损坏，已移入 damaged/")
            _keep_awake()
            _emit("stdout", "开始录制")
            # 每秒只有几条推送，磁盘须连续卡住一天以上，待写内容才会达到上限，因此不设暂停；真到那时由 BackgroundStore 报错结束
            with Courier(), BackgroundStore(store, lambda alert, reason: _notice(alert, "", reason)) as queued:
                asyncio.run(_until_signal(IndexFeed(queued, client, channel=a.channel, copies=a.copies)))
    except Exception as e:  # 一律只报类型与原因，不输出栈
        _emit("stderr", f"录制中止：{type(e).__name__}: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
