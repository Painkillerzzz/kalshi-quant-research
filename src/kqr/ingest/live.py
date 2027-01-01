"""认证录制入口：python -m kqr.ingest.live --environment prod --config live.json --key-dir <目录> --data-dir <目录>

按系列定时查询公开目录，每个事件各开录制连接，换约时自动接续，收盘后保留一段时间再结束。
密钥只用于启动时证明权限与行情握手；目录与抽检都用不带签名的公开请求。
"""

import argparse
import asyncio
import contextlib
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path

import kqr
from kqr.catalog.markets import PageError, market_rows, source_definition
from kqr.core.canonical import digest, utc_ns
from kqr.core.durable import out_of_space
from kqr.ingest.auth import inside_repository, load_signer
from kqr.ingest.rest import Endpoint, PaginationError, ReadClient, RequestFailed, RequestRefused, paginate
from kqr.ingest.segments import SegmentStore, StoreFailed
from kqr.ingest.spot import spot_check
from kqr.ingest.writer import BackgroundStore
from kqr.ingest.ws import CaptureStopped, Courier, LifecycleFeed, Recorder, _announce, _emit, _NoRedirect, _notice, _quiet, deliver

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
    pending_mb: float = 512  # 内存中待写内容达到此值即暂停接收，直到降下来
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


REMIND_S = 3600
TERMS_EVERY_S = 600.0  # 同一系列仅因定义字段变化而留存目录页的最短间隔
DISCOVERY_REMIND_S = 600
RESUME_BYTES = 256 * 10**6  # 有这么多空间才尝试恢复，避免刚恢复又写满。只是重试条件，是否写满由错误码判定
RETRY_FULL_S = 30.0
COVER_TICK_S = 0.25
UNCOVERED_S = 1.0  # 一个市场的各路同时失去盘口超过此值即告警
FIRST_COVER_S = 20.0  # 刚开始录的市场，首次取得盘口的宽限


class Live:
    def __init__(self, store: SegmentStore | BackgroundStore, public: ReadClient, client: ReadClient, config: LiveConfig, *, resuming: bool = False, chores: Callable[[], None] = lambda: None, **recorder_options):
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
        self._wanted: dict[str, set[str]] = {}  # 系列 → 此刻应录的市场
        self._shape: dict[str, tuple] = {}
        self._fatal: asyncio.Future | None = None
        self._reminded = float("-inf")
        self._chores = chores  # 每轮查询目录前调用一次，在另一线程中
        self._housekeeping: threading.Thread | None = None
        self._known: dict[str, dict[str, dict]] = {}  # 系列 → {市场: 最近一次目录给出的时间}，过期即删
        self._absent: dict[str, frozenset] = {}
        self._torn: dict[str, frozenset] = {}  # 系列 → 最近一次目录中时间或归组自相矛盾的市场
        self._skipping: dict[str, dict] = {}  # 正在跳过的系列 → 其间失败的次数与最后原因
        self._failing: dict[str, float] = {}  # 查询持续失败的系列 → 上次提示的时刻
        self._recorders: dict[str, Recorder] = {}
        self._notes: dict[str, list[dict]] = {}  # 已知市场 → 收到过的判定，供之后才开的一路使用
        self._resuming = resuming  # 刚从写满中恢复：存储已恢复，等首路收到快照后再报告行情恢复

    async def run(self, *, rounds: int | None = None) -> None:
        """一直运行到被取消，或写盘失败、权限失效等无法继续的错误。单路停采只提示，过一段时间重试。"""
        self._fatal = asyncio.get_running_loop().create_future()
        spot = asyncio.create_task(self._vital(spot_check(self.store, self.public, self._spot, interval_s=self.config.spot_interval_s)))
        watch = [asyncio.create_task(self._vital(self._cover()))]
        if isinstance(self.store, BackgroundStore):
            watch.append(asyncio.create_task(self._vital(self.store.watch())))
        watch += [asyncio.create_task(self._vital(self._listen(f"lifecycle#{c}"))) for c in "abcd"[: self.config.copies]]
        try:
            n = 0
            while rounds is None or n < rounds:
                n += 1
                deliver()
                self._housekeep()
                for series in self.config.series:
                    await self._refresh(series)
                if self._resuming and any(r._recovered for r in self._recorders.values()):
                    self._resuming = False
                    _notice("feed_recovered", "", "已重新收到盘口快照；中断期间记为缺口")
                await asyncio.wait([self._fatal], timeout=self.config.discovery_interval_s)
                if self._fatal.done():
                    self._fatal.result()
        finally:
            if self._housekeeping:
                self._housekeeping.join(1)
            tasks = [spot, *watch, *(t for *_, t in self.lanes.values())]
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if self._fatal.done() and not self._fatal.cancelled():
                self._fatal.exception()  # 已在上面抛出，或正在因别的原因退出

    def _housekeep(self) -> None:
        """查剩余空间、启动压缩进程都要碰磁盘，放在另一线程。上一轮还没结束就跳过本轮。"""
        if self._housekeeping and self._housekeeping.is_alive():
            return

        def work():
            self._watch_space()
            self._chores()

        self._housekeeping = threading.Thread(target=work, name="kqr-chores", daemon=True)
        self._housekeeping.start()

    def _watch_space(self) -> None:
        free = shutil.disk_usage(self.store.root).free / 1e9
        if free >= self.config.min_free_gb:
            self._reminded = float("-inf")
        elif time.monotonic() - self._reminded >= REMIND_S:
            self._reminded = time.monotonic()
            _notice("disk_low", "", f"磁盘剩余 {free:.1f} GB，低于提醒线 {self.config.min_free_gb:g} GB，请清理；录制仍在继续")

    async def _cover(self) -> None:
        """逐个市场看是否至少有一路正在提供可信盘口。全部同时断开时告警并写入段内，恢复时给出时长；只断一路不是缺口，照常重连。"""
        now = time.monotonic
        since: dict[str, float] = {}  # 市场 → 失去全部盘口的时刻
        lost: set[str] = set()  # 已告警的
        held: set[str] = set()  # 曾经有过盘口的
        while True:
            await asyncio.sleep(COVER_TICK_S)
            wanted = {m for ms in self._wanted.values() for m in ms}
            covered = {m for m in wanted if any(r.covers(m) for r in self._recorders.values())}
            if back := sorted(covered & lost):
                lasted = max(now() - since[m] for m in back)
                self._coverage("coverage_restored", back, f"已恢复，各路同时中断约 {lasted:.1f} 秒", lasted_ms=round(lasted * 1000))
            held = held & wanted | covered
            lost &= wanted - covered
            since = {m: since.get(m, now()) for m in wanted - covered}
            if fresh := sorted(m for m, at in since.items() if m not in lost and now() - at >= (UNCOVERED_S if m in held else FIRST_COVER_S)):
                lost |= set(fresh)
                self._coverage("coverage_lost", fresh, "各路都没有盘口，正在形成缺口；自动重连")

    def _coverage(self, event: str, markets: list[str], reason: str, **detail) -> None:
        self.store.append({"kind": "storage_event", "source": "recorder", "event": event, "markets": markets, **detail, "received_at_ns": time.time_ns()})
        _notice(event, "", f"{reason}：{', '.join(markets[:5])}{f' 等 {len(markets)} 个市场' if len(markets) > 5 else ''}")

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
        """取目录并据此增减各路。任何一次坏目录（失败、截断、空页、骤减）都不影响仍应录制的各路。

        每个市场以最近一次目录给出的时间为准，录到收盘后的保留期结束；从目录中消失不算收盘。
        待写内容过多时，取回的目录既不留存也不采用：选取总有当时的原页为证。现有各路照常录到已知的收盘，跳过的起止写入段内；
        其间查询失败同样算跳过。直到有一次完整取回、留存并采用，跳过才结束。
        """
        asked = time.time_ns()
        try:
            pages = await asyncio.to_thread(self._list, series)
            rows = [r for p in pages for r in market_rows(p.response.text)[0]]
            due(rows, self.public.clock(), self.config)  # 有一行不完整即整次不用
            terms = digest(sorted(([r["ticker"], source_definition(r)] for r in rows), key=lambda x: x[0]))
        except Exception as e:  # 只含网络与解析；落盘在下面，其错误照常终止录制
            now = time.monotonic()
            reason = str(e) if isinstance(e, RequestFailed | RequestRefused | PaginationError | PageError) else type(e).__name__
            if self.store.full:  # 逐次写入会加重积压，只记开始，其后的次数在结束时给出
                self._skip(series, asked, reason)
            else:
                self.store.append({"kind": "rest_event", "source": "kalshi_rest", "path": "/markets", "event": "discovery_failed", "series": series, "reason": reason, "raw_kept": False, "requested_at_ns": asked, "received_at_ns": time.time_ns()})
            if now - self._failing.get(series, float("-inf")) >= DISCOVERY_REMIND_S:
                self._failing[series] = now
                _notice("discovery_failed", series, reason)
        else:
            skipping = self.store.full
            if skipping:
                self._skip(series, asked, None)
            if self._failing.pop(series, None) is not None:
                _notice("discovery_recovered", series, "目录查询已恢复")
            # 价格每次都变，只在市场集合、分组、状态、时间或定义改变时留存，否则目录页会远多于行情。
            # 未知字段一律算定义，其中可能有频繁变化的，因此仅定义改变时限频；未到时刻的留待下次比较，最终状态不会漏
            shape = tuple(sorted((r["ticker"], r["event_ticker"], str(r.get("status")), r["open_time"], r["close_time"]) for r in rows))
            last_shape, last_terms, at, kept = self._shape.get(series, (None, None, 0.0, []))
            changed = shape != last_shape or terms != last_terms and time.monotonic() - at >= TERMS_EVERY_S
            if changed and not skipping:
                kept, last_terms = [], terms
                for r in (p.response for p in pages):
                    kept.append(self.store.append({"kind": "rest_page", "source": "kalshi_rest", "path": r.path, "params": r.params, "requested_at_ns": r.requested_at_ns, "received_at_ns": r.received_at_ns, "raw": r.text})["ingest_seq"])
                self._shape[series] = shape, terms, time.monotonic(), kept
            if not skipping:
                # 每次完整取回都在末尾留一条：没有另存时，分得清“没有变化”与“没有查到”；另存时，证明各页已写全，写到一半中断的没有这一条
                facts = {}
                for r in rows:  # 翻页期间目录变动，同一市场可能列出两次
                    facts.setdefault(r["ticker"], set()).add(digest([r["event_ticker"], str(r.get("status")), r["open_time"], r["close_time"], source_definition(r)]))
                self.store.append({
                    "kind": "rest_event", "source": "kalshi_rest", "path": "/markets", "event": "discovery_checked", "series": series, "saved": changed, "pages": len(pages), "rows": len(rows), "markets": len(facts), "conflicts": sorted(m for m, f in facts.items() if len(f) > 1), "min_close_ts": pages[0].response.params["min_close_ts"],
                    "requested_at_ns": pages[0].response.requested_at_ns, "received_at_ns": pages[-1].response.received_at_ns,
                    "markets_sha256": digest([list(x) for x in shape]), "terms_sha256": terms, "kept_terms_sha256": last_terms, "kept_ingest_seqs": kept,
                })  # fmt: skip
                self._merge(series, rows)
                if series in self._skipping:
                    self.store.append({"kind": "storage_event", "source": "recorder", "event": "discovery_skipped", "state": "ended", "series": series, **self._skipping.pop(series), "received_at_ns": time.time_ns()})
        now = self.public.clock()
        known = self._known.get(series, {})
        for m in [m for m, r in known.items() if now >= utc_ns(r["close_time"]) + self.config.linger_s * NS]:
            del known[m]
            self._notes.pop(m, None)
        await self._reconcile(series, due(list(known.values()), now, self.config))

    def _skip(self, series: str, asked: int, failed: str | None) -> None:
        """待写内容过多，这一次查询不留存也不采用。首次写入段内，failed 为查询本身失败的原因。"""
        if series not in self._skipping:
            self._skipping[series] = {"failures": 0, "last_reason": None}
            self.store.append({"kind": "storage_event", "source": "recorder", "event": "discovery_skipped", "state": "started", "series": series, "since_ns": asked, "reason": failed, "raw_kept": False, "received_at_ns": time.time_ns()})
        if failed:
            self._skipping[series]["failures"] += 1
            self._skipping[series]["last_reason"] = failed

    def _merge(self, series: str, rows: list[dict]) -> None:
        known = self._known.setdefault(series, {})
        listed = {r["ticker"] for r in rows}
        # 查询条件本身会排除保留期已过的市场，刚好在边界上的不算异常
        soon = self.public.clock() + 5 * NS
        absent = frozenset(m for m, r in known.items() if m not in listed and soon < utc_ns(r["close_time"]) + self.config.linger_s * NS)
        if absent - self._absent.get(series, frozenset()):
            _notice("discovery_shrunk", series, f"目录少了 {len(absent)} 个尚未收盘的市场，继续录制到其原定收盘")
        self._absent[series] = absent
        by_market: dict[str, list[dict]] = {}
        for r in rows:
            by_market.setdefault(r["ticker"], []).append({k: r[k] for k in ("ticker", "event_ticker", "open_time", "close_time")})
        torn = set()
        for m, versions in by_market.items():
            if any(v != versions[0] for v in versions):
                # 翻页期间变动，同一市场列出两种时间或归组，说不清哪个是现在的。取最早开盘与最晚收盘，宁可多录，与先后次序无关；
                # 其中也计入此前采用的一份，因此不会据此提前停录。下一次没有冲突的目录照常取代它
                torn.add(m)
                versions = versions + ([known[m]] if m in known else [])
                event = known[m]["event_ticker"] if m in known else min(v["event_ticker"] for v in versions)
                known[m] = {"ticker": m, "event_ticker": event, "open_time": min((v["open_time"] for v in versions), key=utc_ns), "close_time": max((v["close_time"] for v in versions), key=utc_ns)}
            else:
                known[m] = versions[0]
        if torn - self._torn.get(series, frozenset()):
            _notice("discovery_conflict", series, f"目录把 {len(torn)} 个市场列出两次而时间或归组不同，按最早开盘与最晚收盘录制，等下一次目录确认")
        self._torn[series] = frozenset(torn)

    async def _reconcile(self, series: str, wanted: dict[str, list[str]]) -> None:
        now = asyncio.get_running_loop().time
        self._wanted[series] = active = {m for markets in wanted.values() for m in markets}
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
                # 事件中途新增市场时另开一路，不为它打断已在录制的各路。市场可能换组：原先那一路仍在录别的事件的市场时，也不能顶掉它。
                # 后一种名字不会与在录的重复：每路都录着自己名字里的市场，而 new 里的都没有人在录
                name = f"{event}#{copy}"
                if len(new) < len(markets) or name in self.lanes:
                    name = f"{event}+{new[0]}#{copy}"
                if self._resting.get(name, 0) > now():
                    continue
                self.lanes[name] = (series, new, asyncio.create_task(self._lane(name, new)))
                await asyncio.sleep(0.1)  # 错开建连，过密会被限流
        self._spot[:] = sorted({m for _, ms, _ in self.lanes.values() for m in ms})

    async def _listen(self, name: str) -> None:
        """全市场的生命周期消息每份副本只收一次，判定转给各路盘口。停采只提示，过一段时间重试，不影响盘口。"""
        while True:
            try:
                await LifecycleFeed(self.store, tell=self._tell, keep=self._cares, client=self.client, subscription_id=name, **self.options).run()
            except CaptureStopped as e:
                _announce(name, e)
            await asyncio.sleep(self.config.retry_stopped_s)

    def _cares(self, market: str) -> bool:
        return any(market in known for known in self._known.values())

    def _tell(self, note: dict) -> None:
        if self._cares(note["market_ticker"]):
            self._notes.setdefault(note["market_ticker"], []).append(note)
        for r in self._recorders.values():
            r.relay(note)

    async def _lane(self, name: str, markets: list[str]) -> None:
        async def record():
            self._recorders[name] = recorder = Recorder(self.store, markets, client=self.client, subscription_id=name, shared_lifecycle=True, **self.options)
            recorder.relay(*(n for m in markets for n in self._notes.get(m, ())))
            try:
                await recorder.run()
            except CaptureStopped as e:
                self._resting[name] = asyncio.get_running_loop().time() + self.config.retry_stopped_s
                _announce(name, e)
            finally:
                if self._recorders.get(name) is recorder:
                    del self._recorders[name]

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
    """在独立的低优先级进程里压缩已封段，不占用录制进程。它启动不了或意外退出都不影响录制，隔一段时间再试，间隔逐次加倍。"""

    def __init__(self, root: Path, grace_s: float = 5.0):
        self.root, self.process, self.grace_s = root, None, grace_s
        self._failures, self._retry_at, self._started, self._told = 0, 0.0, 0.0, float("-inf")

    def ensure(self) -> None:
        """从不抛出异常，也不阻塞。"""
        now = time.monotonic()
        if self.process and self.process.poll() is None:
            return
        if self.process:
            code, self.process = self.process.returncode, None
            self._failures = 0 if now - self._started > 600 else self._failures + 1
            self._retry_at = now + self._wait() if self._failures > 1 else now
            self._tell(now, "compactor_restarted", f"压缩进程退出，代码 {code}")
        if now < self._retry_at:
            return
        try:
            self.process = subprocess.Popen([sys.executable, "-m", "kqr.ingest.compact", "--data-dir", str(self.root), "--watch"], stdin=subprocess.DEVNULL, env={**os.environ, "PYTHONPATH": str(Path(kqr.__file__).parents[1])})
            self._started = now
        except Exception as e:  # 进程数、内存或文件句柄不足等
            self._failures += 1
            self._retry_at = now + self._wait()
            self._tell(now, "compactor_unavailable", f"压缩进程未能启动：{type(e).__name__}: {e}")

    def _wait(self) -> float:
        return min(600.0, 30.0 * 2 ** min(self._failures - 1, 10))

    def _tell(self, now: float, alert: str, reason: str) -> None:
        if now - self._told >= 600:
            self._told = now
            _notice(alert, "", f"{reason}；录制不受影响，自动重试，期间数据不压缩")

    def stop(self) -> None:
        """随时终止都安全：原文只在压缩结果核对并落盘之后才删除。至多等 grace_s 秒，之后强杀。"""
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(self.grace_s)
            except subprocess.TimeoutExpired:
                self.process.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):  # 卡在磁盘上的进程要等读写返回才会消失，不为它拖住退出
                    self.process.wait(self.grace_s)


def _handle(stop: threading.Event) -> None:
    """事件循环之外的时间（打开目录、等待空间）也能正常停止。asyncio 用完会还原成默认处理，因此每轮重装。"""
    if threading.current_thread() is threading.main_thread():
        for s in (signal.SIGTERM, signal.SIGINT):
            signal.signal(s, lambda *_: stop.set())


def _pause(stop: threading.Event, seconds: float) -> None:
    stop.wait(seconds)


def _prove(store: SegmentStore, since_ns: int, reason: str, unconfirmed_ns: int) -> None:
    """since_ns 是发现写不进去的时刻，unconfirmed_ns 是未确认落盘的各条记录中最早的收到时刻。

    写满之后，核对中断前最后封存的几段（含刚接管的未封段）仍可读，再写入一条记录并封段。做到了才算存储已恢复。"""
    for (name,) in store.db.execute("SELECT sha256 FROM raw_segments ORDER BY first_ingest_seq DESC LIMIT 3").fetchall():
        store.verify(name)
    store.append({"kind": "storage_event", "source": "recorder", "event": "recovered", "interrupted_at_ns": since_ns, "unconfirmed_since_ns": unconfirmed_ns, "reason": reason, "received_at_ns": time.time_ns()})
    store.seal()


def _record(root: Path, environment: str, raw: dict, public: ReadClient, client: ReadClient, config: LiveConfig, stop: threading.Event | None = None) -> None:
    compactor = Compactor(root)
    try:
        with Courier():
            _record_until(stop or threading.Event(), compactor, root, environment, raw, public, client, config)
    finally:
        compactor.stop()


def _record_until(stop: threading.Event, compactor: Compactor, root: Path, environment: str, raw: dict, public: ReadClient, client: ReadClient, config: LiveConfig) -> None:
    """录到收到停止信号为止。空间、配额或 inode 用尽时，已落盘的数据不受影响，等到能写入后自动接续；其间是缺口。其他写盘失败照常退出。"""
    outage, reminded = None, 0.0
    while not stop.is_set():
        _handle(stop)
        queued = None
        try:
            with SegmentStore(root, environment=environment, config={"live": raw}) as store:
                if store.damages:
                    _emit("stderr", f"警告：{len(store.damages)} 个段中部损坏，已移入 damaged/，相应时段不可认证")
                resuming = outage is not None
                if outage:
                    _prove(store, *outage)
                    outage = None
                    _notice("disk_recovered", "", "存储已恢复：中断前的数据核对无误，新记录已落盘；正在重新连接行情")
                if stop.is_set():
                    return
                _emit("stdout", "开始录制")
                with BackgroundStore(store, lambda alert, reason: _notice(alert, "", reason), limit_bytes=int(config.pending_mb * 1e6)) as queued:
                    asyncio.run(_until_signal(Live(queued, public, client, config, resuming=resuming, chores=compactor.ensure)))
                stop.set()
        except (StoreFailed, OSError, sqlite3.Error) as e:
            if not out_of_space(e):
                raise
            if outage is None:
                now = time.time_ns()
                lost = queued.lost_since_ns if queued else None
                outage, reminded = (now, str(e), now if lost is None else min(lost, now)), float("-inf")
        if outage and time.monotonic() - reminded >= REMIND_S:
            reminded = time.monotonic()
            _notice("disk_full", "", f"没有空间可写，录制中断；已落盘的数据不受影响，清理后自动恢复。原因：{outage[1]}")
        while outage and not stop.is_set():
            _pause(stop, RETRY_FULL_S)
            deliver()
            if shutil.disk_usage(root).free >= RESUME_BYTES:
                break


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
        _emit("stdout", "密钥权限：恰为 read")
        if a.check:
            asyncio.run(_check(client, public, config, lambda s: _emit("stdout", s)))
            return 0
        _keep_awake()
        _record(a.data_dir, a.environment, raw, public, client, config)
    except Exception as e:  # 一律只报类型与原因，不输出栈
        _emit("stderr", f"录制中止：{type(e).__name__}: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
