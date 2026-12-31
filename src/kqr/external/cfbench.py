"""结算指数录制：python -m kqr.external.cfbench --environment prod --key-dir <目录> --data-dir <目录>

订阅交易所转发的 CF Benchmarks 指数（默认 BRTI），原始帧整条落盘，不解析、不改写数值。
独立进程、独立目录，与盘口录制互不影响。--check 只核对权限，不写任何数据，也不显示指数数值。
指数数据只供自身交易研究在内部留存，不得进入仓库或转交他人。
"""

import argparse
import asyncio
import json
import random
import ssl
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException

from kqr.core.canonical import loads
from kqr.ingest.auth import inside_repository, load_signer
from kqr.ingest.live import _keep_awake, _until_signal
from kqr.ingest.rest import Endpoint, ReadClient, RequestFailed, RequestRefused, Response
from kqr.ingest.segments import SegmentStore, StoreFailed
from kqr.ingest.ws import NOTICE_AFTER, TRANSIENT, CaptureStopped, _emit, _NoRedirect, _notice, _quiet, _refused, deliver
from kqr.standard.continuity import whole

CHANNEL, CHANNEL_5HZ = "cfbenchmarks_value", "cfbenchmarks_value_5hz"
INDEX = "BRTI"
HISTORY_PATH = "/cfbenchmarks/history/values"


class IndexClient(ReadClient):
    """在公开数据之外只多一个固定路径：指数历史。它须签名，且账户另需开通。"""

    def history(self, index_id: str, at_s: int) -> Response:
        """at_s 所在或之前一小时的逐点历史。窗口的确切含义以实测为准。"""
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


def _subscription(channel: str, index_id: str) -> dict:
    return {"channels": [channel], "index_ids": [index_id]}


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


class IndexFeed:
    """冗余连接各自录制，去重留给离线处理。无论何种断线都一直重试；只有写盘失败与权限证明失效才终止。

    是否正常只看有没有收到该指数的推送：订阅得到确认并不说明该指数可用。
    """

    def __init__(self, store: SegmentStore, client: IndexClient, *, channel: str = CHANNEL, index_id: str = INDEX, copies: int = 2, stall_s: float = 15.0, flush_interval_s: float = 0.2,
                 seal_s: float = 900.0, base_delay_s: float = 0.5, max_delay_s: float = 30.0, rejected_retry_s: float = 300.0):  # fmt: skip
        if client.endpoint.environment != store.environment:
            raise ValueError("客户端与存储的环境不一致")
        client.websocket()  # 权限未证明时在启动前就拒绝
        self.store, self.client, self.channel, self.index_id = store, client, channel, index_id
        self.names = [f"{index_id}#{c}" for c in "abcd"[:copies]]
        self.stall_s, self.flush_interval_s, self.seal_s = stall_s, flush_interval_s, seal_s
        self.base_delay_s, self.max_delay_s, self.rejected_retry_s = base_delay_s, max_delay_s, rejected_retry_s
        self._alive: set[str] = set()  # 本次连接已收到推送的各路
        self._told: set[str] = set()  # 已提示中断、尚未恢复的各路

    async def run(self) -> None:
        tasks = [asyncio.create_task(x) for x in (self._housekeeping(), *map(self._lane, self.names))]
        try:
            await asyncio.gather(*tasks)
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _housekeeping(self) -> None:
        while True:
            await asyncio.sleep(self.seal_s)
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

        params = _subscription(self.channel, self.index_id)
        note("ws_open", subscription=params, subscription_id=name)
        reason = "cancelled"
        try:
            await ws.send(json.dumps({"id": 1, "cmd": "subscribe", "params": params}))
            now = asyncio.get_running_loop().time
            last = now()
            while True:
                try:
                    raw = await asyncio.wait_for(ws.recv(), self.flush_interval_s)
                except TimeoutError:
                    pass
                else:
                    text = raw if isinstance(raw, str) else raw.decode("utf-8", "backslashreplace")
                    note("ws_frame", raw=text)
                    kind, _, body = _message(text)
                    _raise_if_ended(kind, body)
                    if kind == self.channel and body.get("index_id") == self.index_id:
                        last = now()
                        self._alive.add(name)
                        if name in self._told:
                            self._told.discard(name)
                            _notice("capture_resumed", name, "已恢复")
                self.store.flush(unless_within_s=self.flush_interval_s)
                if now() - last > self.stall_s:
                    raise _Ended("stalled")
        except ConnectionClosed as e:
            reason = f"closed_{e.rcvd.code if e.rcvd else 'abnormal'}"
            raise
        except _Ended as e:
            reason = str(e)
            raise
        finally:
            if not self.store.failed:
                note("ws_close", reason=reason)
                self.store.flush()


async def _check(client: IndexClient, channel: str, out: Callable[[str], None], *, wait_s: float = 15.0) -> None:
    """核对频道权限、可用列表与实际推送，再试历史接口。只报有无与条数，不报数值。"""
    listed, ticks = None, 0
    try:
        async with _connect(client) as ws, asyncio.timeout(wait_s):
            await ws.send(json.dumps({"id": 1, "cmd": "subscribe", "params": _subscription(channel, INDEX)}))
            while listed is None or ticks < 3:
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
                elif kind == channel and body.get("index_id") == INDEX:
                    ticks += 1
    except TimeoutError:
        raise CaptureStopped(f"{wait_s:g} 秒内可用列表{'未' if listed is None else '已'}返回，收到 {ticks} 条推送") from None
    except InvalidStatus as e:
        raise CaptureStopped(f"handshake_{e.response.status_code}") from None
    except _Ended as e:
        raise CaptureStopped(str(e)) from None
    out(f"收到 {INDEX} 推送")
    hour = int(time.time()) // 3600 * 3600
    for label, at in (("上一小时", hour), ("30 天前", hour - 30 * 86_400)):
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
            asyncio.run(_until_signal(IndexFeed(store, client, channel=a.channel, copies=a.copies)))
    except Exception as e:  # 一律只报类型与原因，不输出栈
        _emit("stderr", f"录制中止：{type(e).__name__}: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
