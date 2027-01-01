"""WebSocket 录制。先落原始帧，再更新连续性状态。

生产与 Demo 必须给出已证明只读的客户端；地址与签名都由它产生，本模块不接触密钥。
只发送 subscribe 与 update_subscription 两种命令，没有任何交易命令。
"""

import asyncio
import io
import json
import logging
import os
import random
import select
import ssl
import sys
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException

from kqr.ingest.rest import Endpoint, ReadClient, RequestRefused
from kqr.ingest.segments import SegmentStore
from kqr.standard.continuity import DETERMINATIONS, SEEN_LIMIT, Continuity, loads, whole


class _NoRedirect(connect):
    """库默认跟随重定向，跨源时只剥离 Authorization 与 Cookie，不认识交易所的签名头，因此整体关掉。"""

    def process_redirect(self, exc):
        return exc


# websockets 在 DEBUG 级别会记下握手请求头，其中有签名。固定级别，不受全局日志配置影响
_quiet = logging.getLogger("kqr.ws")
_quiet.setLevel(logging.WARNING)

TEND_S = 0.05  # 连续有帧到达时，隔多久检查一次期限、快照与重试
MAX_RETRY_AFTER_S = 900.0
NOTICE_AFTER = 5  # 连续这么多次连不上才提示，避免每次短暂断线都打扰

# 重试可能成功的错误：处理失败、频道错误、超时、缓冲溢出、请求过多。其余视为配置错误，重试无意义。
TRANSIENT = {1, 10, 18, 25, 27}
ALREADY_SUBSCRIBED = 6  # 现行文档已不再使用：重复订阅改为回 ok。仍可能遇到，按无法判明处理
LIFECYCLE = "market_lifecycle_v2"
MAX_DEGRADED_RETRY_S = 600.0  # 部分市场或辅助频道降级后，重试间隔逐次加倍的上限


class CaptureStopped(RuntimeError):
    """需要人工处理，录制已停止。原因也已写入段文件。"""


class _EndSession(Exception):
    def __init__(self, reason: str, *, stop: bool = False):
        super().__init__(reason)
        self.stop = stop


def _refused(e: InvalidStatus) -> tuple[_EndSession | None, float]:
    """握手被拒。限流与服务端故障按要求等待后重试；重定向立即停采；其余（含 401、403）计入协议失败，达到上限停采。"""
    status = e.response.status_code
    if status == 429 or status >= 500:
        try:
            asked = float(e.response.headers.get("Retry-After") or 0)
        except ValueError:
            asked = 0.0
        return None, min(max(asked, 0.0), MAX_RETRY_AFTER_S) if asked == asked else 0.0
    hint = "，请核对密钥是否仍有效、本机时钟误差是否在 30 秒内" if status in (401, 403) else ""
    return _EndSession(f"handshake_{status}{hint}", stop=300 <= status < 400), 0.0


def _listed(msg: object, command: int | None) -> bool:
    """是否为该 list_subscriptions 命令的回复：现有订阅的数组，或带整数错误码的错误。两者都排在此前发出的行情之后，形状不符的不算。"""
    try:
        found, kind, body = msg["id"], msg["type"], msg["msg"]
    except (KeyError, TypeError):
        return False
    return whole(found) and found == command and (kind == "ok" and isinstance(body, list) or kind == "error" and isinstance(body, dict) and whole(body.get("code")))


class Recorder:
    """网络断开时无限次重试，间隔有上限。协议层连续失败（无确认、无快照、被拒）达到上限即停采。"""

    def __init__(self, store: SegmentStore, markets: list[str], *, port: int | None = None, client: ReadClient | None = None, flush_interval_s=0.2, ack_timeout_s=10.0, snapshot_timeout_s=10.0,
                 max_snapshot_requests=3, max_protocol_failures=10, records_per_segment=50_000, snapshot_interval_s=60.0, base_delay_s=0.5, max_delay_s=30.0, close_timeout_s=2.0, clock=time.time_ns, degraded_retry_s=30.0, subscription_id: str, shared_lifecycle: bool = False):
        """subscription_id 标识逻辑订阅，重启后须保持不变。同一标识的新连接取代旧连接；有意并行的冗余录制须用不同标识。

        shared_lifecycle 表示生命周期消息由别处的 LifecycleFeed 统一接收并经 relay 转来，本连接不再各收一整份。
        """
        if not isinstance(subscription_id, str) or not subscription_id.strip() or subscription_id != subscription_id.strip():
            raise ValueError("逻辑订阅标识须为非空白字符串，首尾不含空白")
        if (port is None) == (client is None):
            raise ValueError("port 与 client 必须恰好给出一个")
        if client is None and store.environment != "synthetic":
            raise RequestRefused("行情频道需要认证，拒绝以公开模式冒充")
        if client is not None:
            if client.endpoint.environment != store.environment:
                raise ValueError("客户端与存储的环境不一致")
            client.websocket()  # 权限未证明时在启动前就拒绝
        self.subscription_id = subscription_id
        self.store, self.markets, self.clock = store, markets, clock
        self.client, self._loopback = client, None if port is None else Endpoint("synthetic", port).websocket_url()
        self.flush_interval_s, self.ack_timeout_s, self.snapshot_timeout_s = flush_interval_s, ack_timeout_s, snapshot_timeout_s
        self.max_snapshot_requests, self.max_protocol_failures = max_snapshot_requests, max_protocol_failures
        self.snapshot_interval_s, self.close_timeout_s = snapshot_interval_s, close_timeout_s
        self.records_per_segment, self.base_delay_s, self.max_delay_s = records_per_segment, base_delay_s, max_delay_s
        self.state = Continuity(markets, clock())
        self.degraded_retry_s = degraded_retry_s
        self._command = 0
        self._recovered = False
        self._connected = False
        self._paused: float | None = None  # 本连接停读的起点，读完积下的内容才清除
        self._marker: int | None = None  # 恢复读取后发出的命令，读到它的回复即已读完
        self._marked = 0.0  # 上述命令发出的时刻
        self._shared_lifecycle = shared_lifecycle
        self._connection: str | None = None  # 已写下打开记录、尚未关闭的连接
        self._relays: deque[dict] = deque()  # 等有连接时再记下的判定

    def covers(self, market: str) -> bool:
        """此刻连接在，且该市场有可信的盘口或已经收盘。"""
        m = self.state.markets.get(market)
        return self._connected and m is not None and (m.closed or m.book is not None)

    def _record(self, kind: str, connection: str, **extra) -> None:
        rec = self.store.append({"kind": kind, "source": "kalshi_ws", "connection_instance_id": connection, "received_at_ns": self.clock(), **extra})
        self.state.feed({**rec, "raw_ref": f"live:{rec['ingest_seq']}"})

    def relay(self, *notes: dict) -> None:
        """记下别的连接收到的判定，只取本路的市场。没有连接时留到下次连上再记：断开期间的记录不属于任何连接。"""
        self._relays.extend(n for n in notes if n["market_ticker"] in self.state.markets)
        while self._relays and self._connection:
            self._record("ws_event", self._connection, event="lifecycle_relayed", **self._relays.popleft())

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
        failures = protocol_failures = noticed = n = 0
        while max_connections is None or n < max_connections:
            n += 1
            self._recovered = False
            ended, wait_s = None, 0.0
            url, headers = self.client.websocket() if self.client else (self._loopback, None)
            try:
                async with _NoRedirect(url, additional_headers=headers, logger=_quiet, proxy=None, compression=None, max_size=32 * 2**20, open_timeout=10, close_timeout=self.close_timeout_s) as ws:
                    ended = await self._session(ws)
            except ssl.SSLCertVerificationError:
                ended = _EndSession("certificate_rejected", stop=True)
            except InvalidStatus as e:
                ended, wait_s = _refused(e)
            except (OSError, WebSocketException, TimeoutError):
                pass  # 断线原因已记入 ws_close；建连失败时缺口本来就开着
            self.store.seal()
            failures = 0 if self._recovered else failures + 1
            protocol_failures = 0 if self._recovered else protocol_failures + (ended is not None)
            if ended and (ended.stop or protocol_failures >= self.max_protocol_failures):
                raise CaptureStopped(f"停止录制：{ended}，连续协议失败 {protocol_failures} 次")
            if failures == NOTICE_AFTER:
                _notice("capture_interrupted", self.subscription_id, f"连续 {failures} 次未能恢复，仍在重试；{ended or '无法建立或保持连接'}")
            elif failures == 0 and noticed >= NOTICE_AFTER:
                _notice("capture_resumed", self.subscription_id, "已恢复")
            noticed = failures
            if max_connections is None or n < max_connections:
                await asyncio.sleep(max(wait_s, self._backoff(failures)))

    async def _send(self, ws, cmd: str, params: dict) -> int:
        self._command += 1
        await ws.send(json.dumps({"id": self._command, "cmd": cmd, "params": params}))
        return self._command

    async def _session(self, ws) -> _EndSession | None:
        connection = str(uuid.uuid4())
        params = self._opened(connection)
        reason, self._connected, self._connection = "cancelled", True, connection
        try:
            self.relay()
            await self._pump(ws, connection, params)
        except ConnectionClosed as e:
            reason = f"closed_{e.rcvd.code if e.rcvd else 'abnormal'}"
            raise
        except _EndSession as e:
            reason = str(e)
            return e  # 不向外抛，连接按正常方式关闭
        finally:
            self._connected, self._connection = False, None
            if self._paused is not None:
                self._paused = None
                self.store.release(connection, resumed=False)
            if not self.store.failed:
                self._record("ws_close", connection, reason=reason)
                self.store.flush()

    def _opened(self, connection: str) -> dict:
        """写下连接的打开，给出订阅参数。"""
        params = {"channels": ["orderbook_delta"], "market_tickers": self.markets, "use_yes_price": True}
        self._record("ws_open", connection, subscription=params, subscription_id=self.subscription_id, book_command_id=self._command + 1)
        return params

    async def _halt(self, connection: str) -> float:
        """待写内容过多：只暂停读取，事件循环照常运转，仍可停止、告警与发现写盘失败。给出停了多久。"""
        now = asyncio.get_running_loop().time
        since = now()
        if self._paused is None:  # 起止记在本连接名下，由实际停读与恢复处写入，再短也不漏；中途断开或取消则没有终点
            self._paused = since
            self._record("ws_event", connection, event="receive_paused", state="started")
            self.store.hold(connection)
        while self.store.draining:
            await asyncio.sleep(0.05)
            self.store.flush()
        self._marker, self._marked = None, float("-inf")
        return now() - since

    async def _probe(self, ws) -> None:
        """服务端的回复与行情同在一条有序的数据流里：读到这条命令的回复，即证明停读期间积下的都已读完。没有回复则停读一直未结束，到期再问。"""
        now = asyncio.get_running_loop().time
        if self._paused is not None and now() - self._marked > self.ack_timeout_s:
            self._marker, self._marked = await self._send(ws, "list_subscriptions", {}), now()

    def _caught_up(self, connection: str, msg: object) -> None:
        if self._paused is not None and _listed(msg, self._marker):
            lasted, self._paused = asyncio.get_running_loop().time() - self._paused, None
            self._record("ws_event", connection, event="receive_paused", state="ended", lasted_ms=round(lasted * 1000))
            self.store.release(connection, resumed=True)

    async def _pump(self, ws, connection: str, params: dict) -> None:
        now = asyncio.get_running_loop().time
        pending = {}  # 命令 ID → (频道, 确认期限)
        channels = {
            "orderbook_delta": params,
            "trade": {"channels": ["trade"], "market_tickers": self.markets},
        }
        if not self._shared_lifecycle:
            channels[LIFECYCLE] = {"channels": [LIFECYCLE]}  # 该频道不支持市场过滤
        self._down: dict[str, _Down] = {}  # 本连接中降级的辅助频道
        self._sids: dict[str, int] = {}  # 本连接中已确认的辅助频道 → 订阅标识
        self._unsure, self._listing = False, None  # 重复订阅的回应判明不了归属，须列出现有订阅核对；及其命令 ID
        for channel, p in channels.items():
            pending[await self._send(ws, "subscribe", p)] = (channel, now() + self.ack_timeout_s)
        flushed = checked = now()
        requests, asked, abandoned = 0, None, False
        missing: _Down | None = None  # 放弃等待快照的市场，慢速重试
        while True:
            if self.store.full:
                paused = await self._halt(connection)  # 其间到达的回复还没有读，期限顺延
                pending = {c: (channel, deadline + paused) for c, (channel, deadline) in pending.items()}
                asked = None if asked is None else asked + paused
            await self._probe(ws)
            try:
                until = None
                async with asyncio.timeout(self.flush_interval_s) as tick:  # 一次限时读多帧。到期只在等待下一帧时中断，已读出的帧不会丢
                    while True:
                        raw = await ws.recv()
                        self._record("ws_frame", connection, raw=raw if isinstance(raw, str) else raw.decode("utf-8", "backslashreplace"))
                        msg = self.state.message
                        self._answer(msg, pending, connection)
                        self._caught_up(connection, msg)
                        if until is None:  # 首帧之后至多 TEND_S，其后不再有帧也一样；一直没有帧则等满刷盘间隔
                            until = now() + TEND_S
                            tick.reschedule(until)
                        # 平稳时连续读，至多隔 TEND_S 做一次下面的检查；有事要办或须停读的立即去办
                        if pending or not self._recovered or self._unsure or self.state.need_snapshot or self.state.need_reconnect or self.store.full or self.store.unsealed >= self.records_per_segment or now() >= until:
                            break
            except TimeoutError:
                pass
            # 以下检查不依赖是否有帧到达：其他频道持续推送时同样生效
            if now() - flushed >= self.flush_interval_s:
                self.store.flush(unless_within_s=self.flush_interval_s)
                flushed = now()
            for command, (channel, deadline) in list(pending.items()):
                if now() > deadline:
                    del pending[command]
                    self._channel_failed(channel, "ack_timeout", connection)
            for channel, down in self._down.items():
                if down.due(now()) and all(c != channel for c, _ in pending.values()):
                    down.next(now(), self.degraded_retry_s)
                    pending[await self._send(ws, "subscribe", channels[channel])] = (channel, now() + self.ack_timeout_s)
            if self._unsure:
                self._unsure, self._listing = False, await self._send(ws, "list_subscriptions", {})
            if self.state.need_reconnect:
                raise _EndSession("subscription_ended")
            if self.store.unsealed >= self.records_per_segment:
                self.store.seal()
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
            if missing and (back := [m for m in missing.names if m not in waiting]):
                self._regained("snapshot_recovered", connection, missing, back)
                missing = missing if missing.names else None
            if missing and missing.due(now()):
                missing.next(now(), self.degraded_retry_s)
                await self._send(ws, "update_subscription", {"sids": [self.state.sid], "action": "get_snapshot", "market_tickers": missing.names})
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
                if fresh := [m for m in waiting if missing is None or m not in missing.names]:
                    _notice("markets_degraded", self.subscription_id, f"{len(fresh)} 个市场没有快照，记为缺口，其余照常录制；继续重试：{', '.join(fresh)}")
                    missing = _Down(sorted({*fresh, *(missing.names if missing else [])}), missing.since if missing else now(), now() + self.degraded_retry_s)

    def _answer(self, msg: object, pending: dict, connection: str) -> None:
        """按命令 ID 关联确认与错误。没有 ID 的错误在盘口尚未确认时归给盘口。

        形状不合格的确认与错误同样要有结论。确认须带整数订阅标识，且各频道互不相同，不论确认先后；命令 ID 可以省略，给出（包括空值）则须是整数且与命令相符；
        不合格的不算确认，该频道照常等到期限。错误的命令 ID 不可读等于没有；错误码不可读时无从判断能否重试，按可重试处理，次数由连续协议失败上限约束。
        """
        try:
            kind, body = msg["type"], msg.get("msg")
        except (KeyError, TypeError, AttributeError):
            return
        if kind == "ok":
            return self._confirmed(msg, body, pending, connection)
        if kind not in ("subscribed", "error"):
            return
        body = body if isinstance(body, dict) else {}
        if kind == "subscribed" and body.get("channel") == "orderbook_delta":
            if self.state.sid is not None:  # 是否有效由状态机判定，与重算同一规则
                for c in [c for c, (channel, _) in pending.items() if channel == "orderbook_delta"]:
                    del pending[c]
                for name in [name for name, sid in self._sids.items() if sid == self.state.sid]:  # 辅助频道的确认先到，此时才看出冲突
                    del self._sids[name]
                    self._channel_failed(name, "sid_conflict", connection)
            return
        command = msg.get("id")
        if kind == "subscribed" and (not self._auxiliary(body.get("channel"), body.get("sid")) or "id" in msg and not whole(command)):
            return
        if not whole(command):
            wanted = body.get("channel") if kind == "subscribed" else "orderbook_delta"
            command = next((c for c, (channel, _) in pending.items() if channel == wanted), None)
        if command not in pending:
            return
        channel, _ = pending[command]
        if kind == "error" and channel != "orderbook_delta" and whole(body.get("code")) and body["code"] == ALREADY_SUBSCRIBED:
            self._unsure = True
        elif kind == "error":
            del pending[command]
            code = body.get("code")
            self._channel_failed(channel, f"rejected_{code if whole(code) else 'unreadable'}", connection, stop=whole(code) and code not in TRANSIENT)
        elif body.get("channel") == channel:
            self._established(command, body["sid"], pending, connection)

    def _auxiliary(self, channel: object, sid: object) -> bool:
        """可以是该辅助频道的订阅标识：真正的整数，且不是盘口或另一辅助频道的那一个。盘口后确认的，由盘口确认时回查。"""
        return whole(sid) and sid != self.state.sid and all(other == channel or sid != used for other, used in self._sids.items())

    def _established(self, command: int, sid: int, pending: dict, connection: str) -> None:
        channel, _ = pending.pop(command)
        self._sids[channel] = sid
        if channel in self._down:
            self._regained("channel_recovered", connection, self._down.pop(channel), [channel])

    def _confirmed(self, msg: dict, body: object, pending: dict, connection: str) -> None:
        """服务端已有该频道的订阅时（首次确认丢失后重试即是），重复订阅回 ok 而不是 subscribed，且可以不带订阅标识。

        命令 ID 相符且带有合格的标识才算；命令相符而标识缺失或不合格的，列出现有订阅再定。判明之前保持降级，照常到期重试。
        """
        command = msg.get("id")
        if not whole(command):
            return
        if command == self._listing and isinstance(body, list):
            self._listing = None
            present = {x["channel"]: x.get("sid") for x in body if isinstance(x, dict) and isinstance(x.get("channel"), str)}
            for c, (channel, _) in list(pending.items()):
                if channel != "orderbook_delta" and self._auxiliary(channel, present.get(channel)):
                    self._established(c, present[channel], pending, connection)
        elif command in pending and pending[command][0] != "orderbook_delta":
            if self._auxiliary(pending[command][0], msg.get("sid")):
                self._established(command, msg["sid"], pending, connection)
            else:
                self._unsure = True

    def _channel_failed(self, channel: str, why: str, connection: str, *, stop: bool = False) -> None:
        """盘口失败则结束连接；其他频道失败只降级、留痕并慢速重试。"""
        if channel == "orderbook_delta":
            raise _EndSession(f"subscribe_{why}", stop=stop)
        self._record("ws_event", connection, event="channel_degraded", channel=channel, reason=why)
        if channel not in self._down:
            at = asyncio.get_running_loop().time()
            self._down[channel] = _Down([channel], at, at + self.degraded_retry_s)
            _notice("channel_degraded", self.subscription_id, f"频道 {channel} 未能订阅（{why}），盘口照常录制；继续重试")

    def _regained(self, event: str, connection: str, down: "_Down", names: list[str]) -> None:
        lasted = round(asyncio.get_running_loop().time() - down.since, 1)
        down.names = [m for m in down.names if m not in names]
        self._record("ws_event", connection, event=event, markets=[] if event == "channel_recovered" else names, channel=names[0] if event == "channel_recovered" else None, lasted_s=lasted)
        _notice(event, self.subscription_id, f"已恢复，持续 {lasted} 秒：{', '.join(names)}")


class LifecycleFeed(Recorder):
    """只收全市场生命周期消息的一条连接，原帧照录。

    该频道不能按市场过滤，每条盘口连接各订一份时，同一批消息要收、解析、写盘几十遍。这里只收一份，其中的判定经 tell 转给各路盘口。
    打开、关闭与事件记为 feed_open、feed_close、feed_event，不算一路盘口；帧仍是 ws_frame。
    """

    def __init__(self, store: SegmentStore, *, tell: Callable[[dict], None], **options):
        super().__init__(store, [], **options)
        self._tell = tell

    def _record(self, kind: str, connection: str, **extra) -> dict:
        kind = kind if kind == "ws_frame" else kind.replace("ws_", "feed_")
        return self.store.append({"kind": kind, "source": "kalshi_ws", "connection_instance_id": connection, "received_at_ns": self.clock(), **extra})

    def _opened(self, connection: str) -> dict:
        params = {"channels": [LIFECYCLE]}
        self._record("ws_open", connection, subscription=params, subscription_id=self.subscription_id, command_id=self._command + 1)
        return params

    async def _pump(self, ws, connection: str, params: dict) -> None:
        now = asyncio.get_running_loop().time
        command, deadline = await self._send(ws, "subscribe", params), now() + self.ack_timeout_s
        self._seen: OrderedDict = OrderedDict()  # 本连接的 (sid, seq) → (摘要, 被其判定的市场)
        flushed = now()
        while True:
            if self.store.full:
                deadline += await self._halt(connection)
            await self._probe(ws)
            try:
                async with asyncio.timeout(self.flush_interval_s):
                    until = now() + TEND_S
                    while True:
                        raw = await ws.recv()
                        rec = self._record("ws_frame", connection, raw=raw if isinstance(raw, str) else raw.decode("utf-8", "backslashreplace"))
                        try:
                            msg = loads(rec["raw"])
                        except ValueError:
                            msg = None
                        if isinstance(msg, dict):
                            self._read(msg, rec, command, connection)
                            self._caught_up(connection, msg)
                        if self.store.full or self.store.unsealed >= self.records_per_segment or now() >= until:
                            break
            except TimeoutError:
                pass
            if now() - flushed >= self.flush_interval_s:
                self.store.flush(unless_within_s=self.flush_interval_s)
                flushed = now()
            if not self._recovered and now() > deadline:
                raise _EndSession("subscribe_ack_timeout")
            if self.store.unsealed >= self.records_per_segment:
                self.store.seal()

    def _read(self, msg: dict, rec: dict, command: int, connection: str) -> None:
        kind, body = msg.get("type"), msg.get("msg")
        body = body if isinstance(body, dict) else {}
        if kind == "subscribed" and msg.get("id", command) == command and body.get("channel") == LIFECYCLE and whole(body.get("sid")):
            self._recovered = True
        elif kind == "unsubscribed":
            raise _EndSession("subscription_ended")
        elif kind == "error" and not _listed(msg, self._marker):  # 本连接只有这一个订阅，其余错误都与它有关
            code = body.get("code")
            raise _EndSession(f"subscribe_rejected_{code if whole(code) else 'unreadable'}", stop=not self._recovered and whole(code) and code not in TRANSIENT)
        elif kind == LIFECYCLE:
            self._heard(msg, body, rec, connection)

    def _heard(self, msg: dict, body: dict, rec: dict, connection: str) -> None:
        """与盘口连接自己收到时同一规则：原样重复的不算，同键不同内容的双方都不能作证。"""
        sid, seq, name = msg.get("sid"), msg.get("seq"), body.get("market_ticker")
        if not all(x is None or whole(x) for x in (sid, seq)):
            return
        name = name if isinstance(name, str) and name.strip() and body.get("event_type") in DETERMINATIONS else None
        origin = {"connection_instance_id": connection, "sid": sid, "seq": seq, "ingest_seq": rec["ingest_seq"]}
        names, state = {name}, "said"
        if sid is not None and seq is not None:
            if first := self._seen.get((sid, seq)):
                if first[0] == rec["raw_sha256"]:
                    return
                names, state = {name, first[1]}, "withdrawn"
            else:
                self._seen[sid, seq] = rec["raw_sha256"], name
                if len(self._seen) > SEEN_LIMIT:
                    self._seen.popitem(last=False)
        for market in sorted(names - {None}):
            self._tell({"market_ticker": market, "state": state, "origin": origin})


@dataclass
class _Down:
    """一项部分降级：范围、起始时刻与下次重试。间隔逐次加倍。"""

    names: list[str]
    since: float
    retry_at: float
    tries: int = 0

    def due(self, now: float) -> bool:
        return now >= self.retry_at

    def next(self, now: float, base: float) -> None:
        self.tries = min(self.tries + 1, 16)  # 降级可以持续数月，次数不封顶时 2 的幂会超出浮点范围而终止录制
        self.retry_at = now + min(MAX_DEGRADED_RETRY_S, base * 2**self.tries)


BACKLOG = 500
DELIVER_S = 0.05
_backlog: deque = deque()  # 没能写出的提示 [流, 剩余内容]。日志写满、对端不读都不能影响录制，之后补报
_dropped = 0  # 积压超过上限而舍弃的条数
_emitting = threading.Lock()  # 只护住队列本身，持有它时从不写日志
_delivering = threading.Lock()  # 同一时刻只有一处在写日志；别处遇到它被占用即返回，不等待
_courier: "Courier | None" = None


def _emit(stream: str, text: str) -> None:
    global _dropped
    with _emitting:
        if len(_backlog) >= BACKLOG:
            del _backlog[1]  # 首条可能已写出一半，留着；从次早的舍弃
            _dropped += 1
        _backlog.append([stream, text + "\n"])
    deliver()


def deliver() -> None:
    """按次序写出积压的提示，写不动就留待下次。从不抛出写入错误。

    有专门线程时只唤醒它，调用者不碰日志：普通文件总是报告可写，磁盘忙时写入照样会卡住。没有专门线程时在此写出，不等待管道对端，至多占用 DELIVER_S。
    """
    courier = _courier
    if courier is None:
        _deliver()
    else:
        courier.wake.set()


def _deliver() -> None:
    global _dropped
    if not _delivering.acquire(blocking=False):
        return
    try:
        end = time.monotonic() + DELIVER_S
        while time.monotonic() < end:
            with _emitting:
                if not _backlog:
                    return
                item = _backlog[0]
            try:
                rest = _write(getattr(sys, item[0]), item[1])
            except (OSError, ValueError):
                return
            if rest:
                if rest == item[1]:
                    return
                item[1] = rest  # 已写出的部分不再重写
                continue
            with _emitting:
                _backlog.popleft()
                if _dropped:
                    _backlog.appendleft(["stderr", _row("notices_dropped", "", f"提示积压过多，舍弃了较早的 {_dropped} 条") + "\n"])
                    _dropped = 0
    finally:
        _delivering.release()


class Courier:
    """录制期间由固定的一个线程写出全部提示，日志所在的磁盘再慢也不影响接收。结束时至多等 LAST_S，写不完的放弃。"""

    LAST_S = 2.0

    def __init__(self):
        self.wake, self._stop = threading.Event(), False
        self._thread = threading.Thread(target=self._work, name="kqr-notices", daemon=True)

    def _work(self) -> None:
        while not self._stop:
            self.wake.wait(1.0)
            self.wake.clear()
            _deliver()
        end = time.monotonic() + self.LAST_S
        while _backlog and time.monotonic() < end:
            _deliver()
            time.sleep(0.01)

    def __enter__(self) -> "Courier":
        global _courier
        _courier = self
        self._thread.start()
        return self

    def __exit__(self, *_) -> None:
        global _courier
        self._stop = True
        self.wake.set()
        self._thread.join(self.LAST_S)
        _courier = None


def _write(stream, text: str | bytes) -> bytes:
    """写出一段，返回没写出的部分。绕过缓冲：经缓冲写失败时，内容会滞留其中，此后每次写入与进程退出时都再次报错。

    先问能否写，再写不超过 PIPE_BUF 的一段；可写的管道保证容得下这么多，因此不会卡住事件循环。
    以 python -u 运行时没有缓冲层，buffer 本身就是直接写文件的那一层；其余凡有文件描述符的也都走同一条路，只有内存中的流才直接写。
    """
    buffer = getattr(stream, "buffer", None)
    raw = buffer if isinstance(buffer, io.RawIOBase) else getattr(buffer, "raw", None)
    if raw is None:
        try:
            fd = stream.fileno()
        except (OSError, ValueError, AttributeError):
            print(text if isinstance(text, str) else text.decode(), end="", file=stream, flush=True)
            return b""
    data = text.encode() if isinstance(text, str) else text
    if not _writable(stream if raw is None else raw):
        return data
    part = data[: select.PIPE_BUF]
    return data[(os.write(fd, part) if raw is None else raw.write(part)) or 0 :]


def _writable(raw) -> bool:
    try:
        poll = select.poll()
        poll.register(raw.fileno(), select.POLLOUT)
        return bool(poll.poll(0))
    except (OSError, ValueError, AttributeError):  # 不是真实文件
        return True


def _row(alert: str, name: str, reason: str) -> str:
    row = {"alert": alert, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "subscription_id": name, "reason": reason}
    return json.dumps(row, ensure_ascii=False)


def _notice(alert: str, name: str, reason: str) -> None:
    _emit("stderr", _row(alert, name, reason))


def _announce(name: str, error: BaseException) -> None:
    _notice("capture_stopped", name, f"{type(error).__name__}: {error}")


async def record_all(store: SegmentStore, jobs: list[tuple[str, list[str]]], *, port: int | None = None, client: ReadClient | None = None, max_connections: int | None = None, on_stop: Callable[[str, BaseException], None] = _announce, **options) -> None:
    """多路录制入口。jobs 为 (逻辑订阅标识, 市场)；同一任务重启须沿用标识，冗余录制须另起标识。

    任一路停采不影响其余各路：停采后即在独立线程中调用 on_stop(标识, 原因)，不等其余各路；全部结束后再报错。
    停采到回调之间有关闭握手（至多 close_timeout_s）与一次封段。回调阻塞不影响录制；回调抛错写入标准错误，原始故障照常保留。
    """
    names = [name for name, _ in jobs]
    if len(set(names)) != len(names):
        raise ValueError("逻辑订阅标识重复")
    recorders = [Recorder(store, markets, port=port, client=client, subscription_id=name, **options) for name, markets in jobs]

    async def watched(name: str, recorder: Recorder) -> None:
        try:
            await recorder.run(max_connections=max_connections)
        except Exception as e:  # 取消不是停采
            try:
                await asyncio.to_thread(on_stop, name, e)
            except Exception as failed:
                _announce(name, e)
                _notice("on_stop_failed", name, f"{type(failed).__name__}: {failed}")
            raise

    results = await asyncio.gather(*(watched(n, r) for n, r in zip(names, recorders)), return_exceptions=True)
    if failed := [r for r in results if isinstance(r, BaseException)]:
        raise failed[0]
