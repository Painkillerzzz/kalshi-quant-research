"""WebSocket 录制。先落原始帧，再更新连续性状态。

认证连接尚未实现：生产与 Demo 的行情频道需要密钥，因此本模块目前只接受本机模拟服务器。
"""

import asyncio
import json
import random
import sys
import time
import uuid
from collections.abc import Callable

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, WebSocketException

from kqr.core.canonical import loads
from kqr.ingest.rest import RequestRefused
from kqr.ingest.segments import SegmentStore
from kqr.standard.continuity import Continuity, whole


class _NoRedirect(connect):
    """库默认跟随重定向，跨源时只剥离 Authorization 与 Cookie，不认识交易所的签名头，因此整体关掉。"""

    def process_redirect(self, exc):
        return exc


def synthetic_url(port: int) -> str:
    return f"ws://127.0.0.1:{int(port)}/trade-api/ws/v2"


# 重试可能成功的错误：处理失败、频道错误、超时、缓冲溢出、请求过多。其余视为配置错误，重试无意义。
TRANSIENT = {1, 10, 18, 25, 27}


class CaptureStopped(RuntimeError):
    """需要人工处理，录制已停止。原因也已写入段文件。"""


class _EndSession(Exception):
    def __init__(self, reason: str, *, stop: bool = False):
        super().__init__(reason)
        self.stop = stop


class Recorder:
    """网络断开时无限次重试，间隔有上限。协议层连续失败（无确认、无快照、被拒）达到上限即停采。"""

    def __init__(self, store: SegmentStore, markets: list[str], *, port: int, flush_interval_s=0.2, ack_timeout_s=10.0, snapshot_timeout_s=10.0,
                 max_snapshot_requests=3, max_protocol_failures=10, records_per_segment=50_000, snapshot_interval_s=60.0, base_delay_s=0.5, max_delay_s=30.0, close_timeout_s=2.0, clock=time.time_ns, subscription_id: str):
        """subscription_id 标识逻辑订阅，重启后须保持不变。同一标识的新连接取代旧连接；有意并行的冗余录制须用不同标识。"""
        if not isinstance(subscription_id, str) or not subscription_id.strip() or subscription_id != subscription_id.strip():
            raise ValueError("逻辑订阅标识须为非空白字符串，首尾不含空白")
        if store.environment != "synthetic":
            raise RequestRefused("认证录制尚未实现，拒绝以公开模式冒充")
        self.subscription_id = subscription_id
        self.store, self.markets, self.url, self.clock = store, markets, synthetic_url(port), clock
        self.flush_interval_s, self.ack_timeout_s, self.snapshot_timeout_s = flush_interval_s, ack_timeout_s, snapshot_timeout_s
        self.max_snapshot_requests, self.max_protocol_failures = max_snapshot_requests, max_protocol_failures
        self.snapshot_interval_s, self.close_timeout_s = snapshot_interval_s, close_timeout_s
        self.records_per_segment, self.base_delay_s, self.max_delay_s = records_per_segment, base_delay_s, max_delay_s
        self.state = Continuity(markets, clock())
        self._since_seal = 0
        self._command = 0
        self._recovered = False

    def _record(self, kind: str, connection: str, **extra) -> None:
        rec = self.store.append({"kind": kind, "source": "kalshi_ws", "connection_instance_id": connection, "received_at_ns": self.clock(), **extra})
        self.state.feed({**rec, "raw_ref": f"live:{rec['ingest_seq']}"})
        self._since_seal += 1

    def _backoff(self, failures: int) -> float:
        return min(self.max_delay_s, self.base_delay_s * 2 ** min(failures, 16)) * random.uniform(0.5, 1)

    async def run(self, *, max_connections: int | None = None) -> None:
        if self.subscription_id in self.store.claims:
            raise RequestRefused(f"逻辑订阅 {self.subscription_id} 已在录制，后开的一路会取代先开的，拒绝启动")
        self.store.claims.add(self.subscription_id)
        try:
            await self._run(max_connections)
        finally:
            self.store.claims.discard(self.subscription_id)

    async def _run(self, max_connections: int | None) -> None:
        failures = protocol_failures = n = 0
        while max_connections is None or n < max_connections:
            n += 1
            self._recovered = False
            ended = None
            try:
                async with _NoRedirect(self.url, proxy=None, max_size=32 * 2**20, open_timeout=10, close_timeout=self.close_timeout_s) as ws:
                    ended = await self._session(ws)
            except (OSError, WebSocketException, TimeoutError):
                pass  # 断线原因已记入 ws_close；建连失败时缺口本来就开着
            self.store.seal()
            self._since_seal = 0
            failures = 0 if self._recovered else failures + 1
            protocol_failures = 0 if self._recovered else protocol_failures + (ended is not None)
            if ended and (ended.stop or protocol_failures >= self.max_protocol_failures):
                raise CaptureStopped(f"停止录制：{ended}，连续协议失败 {protocol_failures} 次")
            if max_connections is None or n < max_connections:
                await asyncio.sleep(self._backoff(failures))

    async def _send(self, ws, cmd: str, params: dict) -> int:
        self._command += 1
        await ws.send(json.dumps({"id": self._command, "cmd": cmd, "params": params}))
        return self._command

    async def _session(self, ws) -> _EndSession | None:
        connection = str(uuid.uuid4())
        params = {"channels": ["orderbook_delta"], "market_tickers": self.markets, "use_yes_price": True}
        self._record("ws_open", connection, subscription=params, subscription_id=self.subscription_id, book_command_id=self._command + 1)
        reason = "cancelled"
        try:
            await self._pump(ws, connection, params)
        except ConnectionClosed as e:
            reason = f"closed_{e.rcvd.code if e.rcvd else 'abnormal'}"
            raise
        except _EndSession as e:
            reason = str(e)
            return e  # 不向外抛，连接按正常方式关闭
        finally:
            if not self.store.failed:
                self._record("ws_close", connection, reason=reason)
                self.store.flush()

    async def _pump(self, ws, connection: str, params: dict) -> None:
        now = asyncio.get_running_loop().time
        pending = {}  # 命令 ID → (频道, 确认期限)
        for channel, p in (
            ("orderbook_delta", params),
            ("trade", {"channels": ["trade"], "market_tickers": self.markets}),
            ("market_lifecycle_v2", {"channels": ["market_lifecycle_v2"]}),  # 该频道不支持市场过滤
        ):
            pending[await self._send(ws, "subscribe", p)] = (channel, now() + self.ack_timeout_s)
        flushed = checked = now()
        requests, asked, abandoned = 0, None, False
        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), self.flush_interval_s)
            except TimeoutError:
                pass
            else:
                text = raw if isinstance(raw, str) else raw.decode("utf-8", "backslashreplace")
                self._record("ws_frame", connection, raw=text)
                self._answer(text, pending, connection)
            # 以下检查不依赖是否有帧到达：其他频道持续推送时同样生效
            if now() - flushed >= self.flush_interval_s:
                self.store.flush()
                flushed = now()
            for command, (channel, deadline) in list(pending.items()):
                if now() > deadline:
                    del pending[command]
                    self._channel_failed(channel, "ack_timeout", connection)
            if self.state.need_reconnect:
                raise _EndSession("subscription_ended")
            if self._since_seal >= self.records_per_segment:
                self.store.seal()
                self._since_seal = 0
            if self.state.sid is None:
                continue
            open_markets = {name: m for name, m in self.state.markets.items() if not m.closed}
            waiting = [name for name, m in open_markets.items() if m.book is None]
            if now() - checked >= self.snapshot_interval_s:
                # 回复占用订阅序号，因此既核对本地簿，也证明安静市场连续
                checked = now()
                if held := [name for name in open_markets if name not in waiting]:
                    command = await self._send(ws, "update_subscription", {"sids": [self.state.sid], "action": "get_snapshot", "market_tickers": held})
                    self._record("ws_event", connection, event="snapshot_check", markets=held, command_id=command)
            if len(waiting) < len(open_markets) or not open_markets:
                self._recovered = True
            if not waiting:
                requests, asked, abandoned, self.state.need_snapshot = 0, None, False, False
                continue
            asked = now() if asked is None else asked
            due = now() - asked > self.snapshot_timeout_s
            if self.state.need_snapshot and abandoned:
                requests, abandoned = 0, False  # 新的断档，重新计数
            if self.state.need_snapshot and requests == 0 or due and requests < self.max_snapshot_requests:
                requests, asked, self.state.need_snapshot = requests + 1, now(), False
                await self._send(ws, "update_subscription", {"sids": [self.state.sid], "action": "get_snapshot", "market_tickers": waiting})
            elif due and not abandoned:
                if len(waiting) == len(open_markets):
                    raise _EndSession("snapshot_timeout")
                abandoned = True  # 部分市场无快照：保留其缺口，不为它们打断其余市场
                self._record("ws_event", connection, event="snapshot_abandoned", markets=waiting)

    def _answer(self, text: str, pending: dict, connection: str) -> None:
        """按命令 ID 关联确认与错误。没有 ID 的错误在盘口尚未确认时归给盘口。

        形状不合格的确认与错误同样要有结论。确认须带整数订阅标识，且不是盘口的那一个；命令 ID 可以省略，给出（包括空值）则须是整数且与命令相符；
        不合格的不算确认，该频道照常等到期限。错误的命令 ID 不可读等于没有；错误码不可读时无从判断能否重试，按可重试处理，次数由连续协议失败上限约束。
        """
        try:
            msg = loads(text)
            kind, body = msg["type"], msg.get("msg")
        except (ValueError, KeyError, TypeError):
            return
        if kind not in ("subscribed", "error"):
            return
        body = body if isinstance(body, dict) else {}
        if kind == "subscribed" and body.get("channel") == "orderbook_delta":
            if self.state.sid is not None:  # 是否有效由状态机判定，与重算同一规则
                for c in [c for c, (channel, _) in pending.items() if channel == "orderbook_delta"]:
                    del pending[c]
            return
        command = msg.get("id")
        if kind == "subscribed" and (not self._auxiliary(body.get("sid")) or "id" in msg and not whole(command)):
            return
        if not whole(command):
            wanted = body.get("channel") if kind == "subscribed" else "orderbook_delta"
            command = next((c for c, (channel, _) in pending.items() if channel == wanted), None)
        if command not in pending:
            return
        channel, _ = pending[command]
        if kind == "error":
            del pending[command]
            code = body.get("code")
            self._channel_failed(channel, f"rejected_{code if whole(code) else 'unreadable'}", connection, stop=whole(code) and code not in TRANSIENT)
        elif body.get("channel") == channel:
            del pending[command]

    def _auxiliary(self, sid: object) -> bool:
        """可以是辅助频道的订阅标识：真正的整数，且不是盘口的那一个。"""
        return whole(sid) and sid != self.state.sid

    def _channel_failed(self, channel: str, why: str, connection: str, *, stop: bool = False) -> None:
        """盘口失败则结束连接；其他频道失败只降级并留痕。"""
        if channel == "orderbook_delta":
            raise _EndSession(f"subscribe_{why}", stop=stop)
        self._record("ws_event", connection, event="channel_degraded", channel=channel, reason=why)


def _announce(name: str, error: BaseException) -> None:
    print(json.dumps({"alert": "capture_stopped", "subscription_id": name, "reason": f"{type(error).__name__}: {error}"}, ensure_ascii=False), file=sys.stderr, flush=True)


async def record_all(store: SegmentStore, jobs: list[tuple[str, list[str]]], *, port: int, max_connections: int | None = None, on_stop: Callable[[str, BaseException], None] = _announce, **options) -> None:
    """多路录制入口。jobs 为 (逻辑订阅标识, 市场)；同一任务重启须沿用标识，冗余录制须另起标识。

    任一路停采不影响其余各路：停采后即在独立线程中调用 on_stop(标识, 原因)，不等其余各路；全部结束后再报错。
    停采到回调之间有关闭握手（至多 close_timeout_s）与一次封段。回调阻塞不影响录制；回调抛错写入标准错误，原始故障照常保留。
    """
    names = [name for name, _ in jobs]
    if len(set(names)) != len(names):
        raise ValueError("逻辑订阅标识重复")
    recorders = [Recorder(store, markets, port=port, subscription_id=name, **options) for name, markets in jobs]

    async def watched(name: str, recorder: Recorder) -> None:
        try:
            await recorder.run(max_connections=max_connections)
        except Exception as e:  # 取消不是停采
            try:
                await asyncio.to_thread(on_stop, name, e)
            except Exception as failed:
                _announce(name, e)
                print(json.dumps({"alert": "on_stop_failed", "subscription_id": name, "reason": f"{type(failed).__name__}: {failed}"}, ensure_ascii=False), file=sys.stderr, flush=True)
            raise

    results = await asyncio.gather(*(watched(n, r) for n, r in zip(names, recorders)), return_exceptions=True)
    if failed := [r for r in results if isinstance(r, BaseException)]:
        raise failed[0]
