"""WebSocket 录制。先落原始帧，再更新连续性状态。

认证连接尚未实现：生产与 Demo 的行情频道需要密钥，因此本模块目前只接受本机模拟服务器。
"""

import asyncio
import json
import random
import time
import uuid

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, WebSocketException

from kqr.ingest.rest import RequestRefused
from kqr.ingest.segments import SegmentStore
from kqr.standard.continuity import Continuity


class _NoRedirect(connect):
    """库默认跟随重定向，跨源时只剥离 Authorization 与 Cookie，不认识交易所的签名头，因此整体关掉。"""

    def process_redirect(self, exc):
        return exc


def synthetic_url(port: int) -> str:
    return f"ws://127.0.0.1:{int(port)}/trade-api/ws/v2"


class Recorder:
    def __init__(self, store: SegmentStore, markets: list[str], *, port: int, flush_interval_s=0.2, snapshot_timeout_s=10.0,
                 records_per_segment=50_000, base_delay_s=0.5, max_delay_s=30.0, clock=time.time_ns):
        if store.environment != "synthetic":
            raise RequestRefused("认证录制尚未实现，拒绝以公开模式冒充")
        self.store, self.markets, self.url, self.clock = store, markets, synthetic_url(port), clock
        self.flush_interval_s, self.snapshot_timeout_s = flush_interval_s, snapshot_timeout_s
        self.records_per_segment, self.base_delay_s, self.max_delay_s = records_per_segment, base_delay_s, max_delay_s
        self.state = Continuity(markets, clock())
        self._since_seal = 0
        self._command = 0

    def _record(self, kind: str, connection: str, **extra) -> None:
        rec = self.store.append({"kind": kind, "source": "kalshi_ws", "connection_instance_id": connection, "received_at_ns": self.clock(), **extra})
        self.state.feed({**rec, "raw_ref": f"live:{rec['ingest_seq']}"})
        self._since_seal += 1

    async def run(self, *, max_connections: int | None = None) -> None:
        failures = n = 0
        while max_connections is None or n < max_connections:
            n += 1
            before = self._since_seal
            try:
                async with _NoRedirect(self.url, proxy=None, max_size=32 * 2**20, open_timeout=10) as ws:
                    await self._session(ws)
            except (OSError, WebSocketException, TimeoutError):
                pass  # 断线原因已记入 ws_close；建连失败时缺口本来就开着
            self.store.seal()
            failures = 0 if self._since_seal > before + 2 else failures + 1
            self._since_seal = 0
            if max_connections is None or n < max_connections:
                await asyncio.sleep(min(self.max_delay_s, self.base_delay_s * 2**failures) * random.uniform(0.5, 1))

    async def _send(self, ws, cmd: str, params: dict) -> None:
        self._command += 1
        await ws.send(json.dumps({"id": self._command, "cmd": cmd, "params": params}))

    async def _session(self, ws) -> None:
        connection = str(uuid.uuid4())
        params = {"channels": ["orderbook_delta"], "market_tickers": self.markets, "use_yes_price": True}
        self._record("ws_open", connection, subscription=params)
        reason = "cancelled"
        loop = asyncio.get_running_loop()
        flushed, asked = loop.time(), None
        try:
            await self._send(ws, "subscribe", params)
            await self._send(ws, "subscribe", {"channels": ["trade"], "market_tickers": self.markets})
            await self._send(ws, "subscribe", {"channels": ["market_lifecycle_v2"]})  # 该频道不支持市场过滤
            asked = loop.time()
            while True:
                try:
                    raw = await asyncio.wait_for(ws.recv(), self.flush_interval_s)
                    self._record("ws_frame", connection, raw=raw if isinstance(raw, str) else raw.decode("utf-8", "backslashreplace"))
                except TimeoutError:
                    pass
                now = loop.time()
                if now - flushed >= self.flush_interval_s:
                    self.store.flush()
                    flushed = now
                if self.state.need_reconnect:
                    reason = "subscription_ended"
                    return
                waiting = [name for name, m in self.state.markets.items() if not m.closed and m.book is None]
                if waiting and self.state.sid is not None and (self.state.need_snapshot or now - asked > self.snapshot_timeout_s):
                    self.state.need_snapshot = False
                    asked = now
                    await self._send(ws, "update_subscription", {"sids": [self.state.sid], "action": "get_snapshot", "market_tickers": waiting})
                if self._since_seal >= self.records_per_segment:
                    self.store.seal()
                    self._since_seal = 0
        except ConnectionClosed as e:
            reason = f"closed_{e.rcvd.code if e.rcvd else 'abnormal'}"
            raise
        finally:
            if not self.store.failed:
                self._record("ws_close", connection, reason=reason)
                self.store.flush()
