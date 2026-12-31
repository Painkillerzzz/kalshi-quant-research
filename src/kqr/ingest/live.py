"""认证录制入口：python -m kqr.ingest.live --environment prod --config live.json --key-dir <目录> --data-dir <目录>

按系列定时查询公开目录，每个事件各开录制连接，换约时自动接续，收盘后保留一段时间再结束。
密钥只用于启动时证明权限与行情握手；目录与抽检都用不带签名的公开请求。
"""

import argparse
import asyncio
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path

from kqr.catalog.markets import PageError, market_rows
from kqr.core.canonical import utc_ns
from kqr.ingest.auth import inside_repository, load_signer
from kqr.ingest.rest import Endpoint, PaginationError, ReadClient, RequestFailed, RequestRefused, paginate
from kqr.ingest.segments import SegmentStore, StoreFailed
from kqr.ingest.spot import spot_check
from kqr.ingest.ws import CaptureStopped, Recorder, _announce, _NoRedirect, _notice, _quiet

NS = 10**9


@dataclass(frozen=True)
class LiveConfig:
    series: tuple[str, ...]
    copies: int = 2  # 每个事件的冗余连接数
    lead_s: float = 60  # 开盘前多久建立连接
    linger_s: float = 180  # 收盘后保留多久。须长于快照核对间隔，否则收盘前的安静时段没有连续性证据
    discovery_interval_s: float = 30
    snapshot_interval_s: float = 60
    spot_interval_s: float = 60
    retry_stopped_s: float = 300  # 一路停采后多久重新尝试
    min_free_gb: float = 15  # 磁盘剩余低于此值时提醒，每小时一次；不停止录制

    @classmethod
    def from_dict(cls, d) -> "LiveConfig":
        names = {f.name for f in fields(cls)}
        if not isinstance(d, dict) or "series" not in d or set(d) - names:
            raise ValueError(f"配置须为对象，含 series，且只用这些键：{', '.join(sorted(names))}")
        series = d["series"]
        if not isinstance(series, list) or not series or not all(isinstance(s, str) and s for s in series) or len(set(series)) != len(series):
            raise ValueError("series 须为不重复的非空字符串列表")
        numbers = {k: v for k, v in d.items() if k != "series"}
        if any(isinstance(v, bool) or not isinstance(v, int | float) or not 0 < v < 86_400 for v in numbers.values()):
            raise ValueError("各数值须为正数，时长须小于一天")
        c = cls(tuple(series), **numbers)
        if not isinstance(c.copies, int) or c.copies > 4:
            raise ValueError("copies 须为 1 至 4 的整数")
        if c.linger_s <= c.snapshot_interval_s:
            raise ValueError("linger_s 须大于 snapshot_interval_s")
        return c


def due(rows: list[dict], now_ns: int, config: LiveConfig) -> dict[str, list[str]]:
    """此刻应当录制的 {事件: [市场]}。只看开收盘时间，不看状态字段：目录有缓存，状态会滞后。"""
    out = {}
    for r in rows:
        try:
            event, opens, closes = r["event_ticker"], utc_ns(r["open_time"]), utc_ns(r["close_time"])
        except (KeyError, TypeError, ValueError):
            raise PageError("有市场缺少事件或开收盘时间") from None
        if not isinstance(event, str) or not event:
            raise PageError("有市场缺少事件或开收盘时间")
        if opens - config.lead_s * NS <= now_ns < closes + config.linger_s * NS:
            out.setdefault(event, []).append(r["ticker"])
    return {e: sorted(set(m)) for e, m in out.items()}


FULL_BYTES = 64 * 10**6  # 剩余低于此值时，写盘失败按磁盘写满处理
REMIND_S = 3600
RESUME_BYTES = 256 * 10**6  # 有这么多空间才重新开始，避免刚恢复又写满
RETRY_FULL_S = 30.0


class Live:
    def __init__(self, store: SegmentStore, public: ReadClient, client: ReadClient, config: LiveConfig, *, chores: Callable[[], None] = lambda: None, **recorder_options):
        if public.signer is not None:
            raise RequestRefused("公开查询不得携带签名身份")
        if public.endpoint != client.endpoint:
            raise ValueError("公开客户端与认证客户端的端点不一致")
        client.websocket()
        self.store, self.public, self.client, self.config = store, public, client, config
        self.options = {"snapshot_interval_s": config.snapshot_interval_s, **recorder_options}
        self.lanes: dict[str, tuple[str, list[str], asyncio.Task]] = {}  # 标识 → (系列, 市场, 任务)
        self._resting: dict[str, float] = {}
        self._spot: list[str] = []
        self._shape: dict[str, tuple] = {}
        self._fatal: asyncio.Future | None = None
        self._reminded = float("-inf")
        self._chores = chores  # 每轮查询目录前调用一次

    async def run(self, *, rounds: int | None = None) -> None:
        """一直运行到被取消，或写盘失败、权限失效等无法继续的错误。单路停采只提示，过一段时间重试。"""
        self._fatal = asyncio.get_running_loop().create_future()
        spot = asyncio.create_task(self._vital(spot_check(self.store, self.public, self._spot, interval_s=self.config.spot_interval_s)))
        try:
            n = 0
            while rounds is None or n < rounds:
                n += 1
                self._watch_space()
                self._chores()
                for series in self.config.series:
                    await self._refresh(series)
                await asyncio.wait([self._fatal], timeout=self.config.discovery_interval_s)
                if self._fatal.done():
                    self._fatal.result()
        finally:
            tasks = [spot, *(t for *_, t in self.lanes.values())]
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if self._fatal.done() and not self._fatal.cancelled():
                self._fatal.exception()  # 已在上面抛出，或正在因别的原因退出

    def _watch_space(self) -> None:
        free = shutil.disk_usage(self.store.root).free / 1e9
        if free >= self.config.min_free_gb:
            self._reminded = float("-inf")
        elif time.monotonic() - self._reminded >= REMIND_S:
            self._reminded = time.monotonic()
            _notice("disk_low", "", f"磁盘剩余 {free:.1f} GB，低于提醒线 {self.config.min_free_gb:g} GB，请清理；录制仍在继续")

    async def _vital(self, work) -> None:
        try:
            await work
        except Exception as e:
            if not self._fatal.done():
                self._fatal.set_exception(e)

    def _list(self, series: str) -> list:
        floor = int(self.public.clock() // NS - self.config.linger_s)
        return list(paginate(self.public, "/markets", {"series_ticker": series, "min_close_ts": floor, "limit": 1000}, items="markets", key="ticker"))

    async def _refresh(self, series: str) -> None:
        """查询失败时保持现有各路不变：没有新证据，不结束也不新开。"""
        try:
            pages = await asyncio.to_thread(self._list, series)
            rows = [r for p in pages for r in market_rows(p.response.text)[0]]
            wanted = due(rows, self.public.clock(), self.config)
        except (RequestFailed, PaginationError, PageError) as e:
            _notice("discovery_failed", series, str(e))
            return
        # 价格每次都变，只在市场集合、状态或时间改变时留存，否则目录页会远多于行情
        shape = tuple(sorted((r["ticker"], str(r.get("status")), r["open_time"], r["close_time"]) for r in rows))
        if shape != self._shape.get(series):
            for p in pages:
                r = p.response
                self.store.append({"kind": "rest_page", "source": "kalshi_rest", "path": r.path, "params": r.params, "received_at_ns": r.received_at_ns, "raw": r.text})
            self._shape[series] = shape
        await self._reconcile(series, wanted)

    async def _reconcile(self, series: str, wanted: dict[str, list[str]]) -> None:
        now = asyncio.get_running_loop().time
        active = {m for markets in wanted.values() for m in markets}
        for name, (owner, markets, task) in list(self.lanes.items()):
            if task.done():
                del self.lanes[name]
            elif owner == series and active.isdisjoint(markets):
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                del self.lanes[name]
        for event, markets in wanted.items():
            for copy in "abcd"[: self.config.copies]:
                held = {m for name, (_, ms, _) in self.lanes.items() if name.endswith(f"#{copy}") for m in ms}
                new = [m for m in markets if m not in held]
                if not new:
                    continue
                # 事件中途新增市场时另开一路，不为它打断已在录制的各路
                name = f"{event}#{copy}" if len(new) == len(markets) else f"{event}+{new[0]}#{copy}"
                if self._resting.get(name, 0) > now():
                    continue
                self.lanes[name] = (series, new, asyncio.create_task(self._lane(name, new)))
                await asyncio.sleep(0.1)  # 错开建连，过密会被限流
        self._spot[:] = sorted({m for _, ms, _ in self.lanes.values() for m in ms})

    async def _lane(self, name: str, markets: list[str]) -> None:
        async def record():
            try:
                await Recorder(self.store, markets, client=self.client, subscription_id=name, **self.options).run()
            except CaptureStopped as e:
                self._resting[name] = asyncio.get_running_loop().time() + self.config.retry_stopped_s
                _announce(name, e)

        await self._vital(record())


def _keep_awake() -> None:
    """macOS 空闲会睡眠。caffeinate 随本进程结束而退出；它挡不住合盖。"""
    if sys.platform == "darwin":
        subprocess.Popen(["/usr/bin/caffeinate", "-i", "-s", "-w", str(os.getpid())], stdin=subprocess.DEVNULL)


async def _check(client: ReadClient, public: ReadClient, config: LiveConfig, out: Callable[[str], None]) -> None:
    url, headers = client.websocket()
    async with _NoRedirect(url, additional_headers=headers, logger=_quiet, proxy=None, open_timeout=10):
        out("行情连接：握手成功")
    for series in config.series:
        rows = [r for p in paginate(public, "/markets", {"series_ticker": series, "min_close_ts": public.clock() // NS, "limit": 1000}, items="markets", key="ticker") for r in p.items]
        wanted = due(rows, public.clock(), config)
        out(f"{series}：此刻应录 {len(wanted)} 个事件、{sum(map(len, wanted.values()))} 个市场")


async def _until_signal(live: Live) -> None:
    task = asyncio.ensure_future(live.run())
    loop = asyncio.get_running_loop()
    for s in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(s, task.cancel)
    try:
        await task
    except asyncio.CancelledError:
        pass  # 正常停止


class Compactor:
    """在独立的低优先级进程里压缩已封段，不占用录制进程。它意外退出时重新启动。"""

    def __init__(self, root: Path):
        self.root, self.process = root, None

    def ensure(self) -> None:
        if self.process and self.process.poll() is None:
            return
        if self.process:
            _notice("compactor_restarted", "", f"压缩进程退出，代码 {self.process.returncode}；录制不受影响")
        self.process = subprocess.Popen([sys.executable, "-m", "kqr.ingest.compact", "--data-dir", str(self.root), "--watch"], stdin=subprocess.DEVNULL)

    def stop(self) -> None:
        """随时终止都安全：原文只在压缩结果核对并落盘之后才删除。"""
        if self.process:
            self.process.terminate()
            self.process.wait()


def _record(root: Path, environment: str, raw: dict, public: ReadClient, client: ReadClient, config: LiveConfig) -> None:
    """录到收到停止信号为止。磁盘写满时已落盘的数据不受影响，等到有空间后自动接续；其间是缺口。其他写盘失败照常退出。"""
    compactor = Compactor(root)
    try:
        _record_through_full_disk(root, environment, raw, public, client, config, compactor)
    finally:
        compactor.stop()


def _record_through_full_disk(root: Path, environment: str, raw: dict, public: ReadClient, client: ReadClient, config: LiveConfig, compactor: Compactor) -> None:
    full = False
    while True:
        try:
            with SegmentStore(root, environment=environment, config={"live": raw}) as store:
                if store.damages:
                    print(f"警告：{len(store.damages)} 个段中部损坏，已移入 damaged/，相应时段不可认证", file=sys.stderr)
                if full:
                    _notice("disk_recovered", "", "已有空间，恢复录制")
                    full = False
                print("开始录制", flush=True)
                asyncio.run(_until_signal(Live(store, public, client, config, chores=compactor.ensure)))
                return
        except (StoreFailed, OSError, sqlite3.Error):
            if shutil.disk_usage(root).free >= FULL_BYTES:
                raise
        _notice("disk_full", "", "磁盘已满，录制中断；已落盘的数据完好，清理后自动恢复")
        full = True
        time.sleep(RETRY_FULL_S)
        while shutil.disk_usage(root).free < RESUME_BYTES:
            time.sleep(RETRY_FULL_S)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="用只读密钥录制行情")
    p.add_argument("--environment", required=True, choices=["prod", "demo", "synthetic"])
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--key-dir", required=True, type=Path)
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--check", action="store_true", help="只核对密钥权限、行情握手与目录，不录制，不写数据")
    p.add_argument("--loopback-port", type=int, help="仅用于 synthetic")
    a = p.parse_args(argv)
    try:
        if inside_repository(a.data_dir):
            raise RequestRefused("数据目录位于代码仓库内，请移到仓库之外")
        raw = json.loads(a.config.read_text(encoding="utf-8"))
        config = LiveConfig.from_dict(raw)
        endpoint = Endpoint(a.environment, a.loopback_port)
        client, public = ReadClient(endpoint, load_signer(a.key_dir)), ReadClient(endpoint)
        client.require_read_only()
        print("密钥权限：恰为 read", flush=True)
        if a.check:
            asyncio.run(_check(client, public, config, lambda s: print(s, flush=True)))
            return 0
        _keep_awake()
        _record(a.data_dir, a.environment, raw, public, client, config)
    except Exception as e:  # 一律只报类型与原因，不输出栈
        print(f"录制中止：{type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
