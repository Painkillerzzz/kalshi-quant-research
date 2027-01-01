"""写盘线程：接收只把记录放进内存，写入、刷盘、封段与登记都在另一个线程按同一次序进行。

磁盘再慢也不拖住接收，收到时刻因此仍是真正收到的时刻。段内容、次序与持久化边界不变，仍以 fsync 返回为准：
进程或主机中断时，尚在内存中的记录丢失，读回的是一段没有空洞的前缀，其后照常记为缺口。
"""

import asyncio
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path

from kqr.ingest.segments import SegmentStore, StoreFailed

SEAL = None  # 队列中的封段标记
TICK_S = 0.25
REMIND_S = 600.0


class BackgroundStore:
    """供录制使用的 SegmentStore 外壳。写盘期间内层存储只归写盘线程使用，须先退出本对象再关闭内层。"""

    def __init__(self, store: SegmentStore, notice: Callable[[str, str], None], *, flush_interval_s: float = 0.2, late_s: float = 5.0, stall_s: float = 1.0, limit_bytes: int = 512 * 2**20, stop_s: float = 30.0, clock=time.time_ns):
        """notice(名称, 说明) 在事件循环中调用，须立即返回，不得写盘（见 ws.Courier）。

        最早一条未落盘的记录超过 late_s 即告警并写入段内；事件循环停顿超过 stall_s 即写入段内，超过 late_s 另告警。
        待写内容达到 limit_bytes 后 full 为真，录制端暂停读取直到降下来，不丢弃也不停止。这是触发暂停的门槛，不是进程内存的硬上限。
        退出时等全部落盘；连续 stop_s 没有任何进展即放弃并报错，不假装已保存。
        """
        self._store, self._notice, self._clock = store, notice, clock
        self.flush_interval_s, self.late_s, self.stall_s, self.limit_bytes, self.stop_s = flush_interval_s, late_s, stall_s, limit_bytes, stop_s
        self._queue: deque = deque()  # (入队时刻, 序号, 一行) 或封段标记
        self._bytes = 0  # 尚未写入文件的字节数
        self._oldest: float | None = None  # 已取走而未落盘的最早一条的入队时刻
        self._more = threading.Condition()
        self._closing = False
        self._error: BaseException | None = None  # 写盘线程因存储以外的原因退出
        self._backlog: dict | None = None
        self._paused: float | None = None
        self._told = {}
        self._progress = 0  # 写入与刷盘每完成一次即加一
        self.lost_since_ns: int | None = None  # 写盘失败时，最早一条未落盘记录的收到时刻
        self._thread = threading.Thread(target=self._work, name="kqr-writer", daemon=True)

    # ---- 录制端使用的接口，与 SegmentStore 同名同义 ----

    @property
    def root(self) -> Path:
        return self._store.root

    @property
    def environment(self) -> str:
        return self._store.environment

    @property
    def claims(self) -> set[str]:
        return self._store.claims

    @property
    def failed(self) -> bool:
        return self._store.failed or self._error is not None

    def check(self) -> None:
        self._store.check()
        if self._error is not None:
            raise StoreFailed(f"写盘线程意外退出: {type(self._error).__name__}") from self._error

    def append(self, record: dict) -> dict:
        """返回后记录已编号入队，尚未落盘。从不等待写盘。写盘失败由其后的任一次调用报出。"""
        with self._more:
            self.check()
            rec, line = self._store.prepare(record)
            self._queue.append((time.monotonic(), rec["ingest_seq"], line))
            self._bytes += len(line)
            self._more.notify_all()
        return rec

    def flush(self, *, unless_within_s: float = 0.0) -> None:
        """不等待。写盘线程自行按间隔刷盘，写盘慢时一次刷盘带走其间积下的全部记录。"""
        self.check()

    def seal(self) -> None:
        """此前的记录封为一段，其后的写入新段。不等待。"""
        with self._more:
            self.check()
            self._queue.append(SEAL)
            self._more.notify_all()

    @property
    def full(self) -> bool:
        return self._bytes >= self.limit_bytes and not self.failed

    def pending(self) -> tuple[float, int]:
        """最早一条未落盘的记录已等了多久（秒），以及待写入文件的字节数。"""
        with self._more:
            first = self._oldest if self._oldest is not None else next((x[0] for x in self._queue if x is not SEAL), None)
            return 0.0 if first is None else time.monotonic() - first, self._bytes

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, kind, error, trace) -> None:
        """等全部记录落盘，只要仍有进展就一直等。写盘失败或放弃而没有别的错误在外抛时，由此报出。"""
        with self._more:
            self._closing = True
            self._more.notify_all()
        seen, since = self._progress, time.monotonic()
        while self._thread.is_alive():
            self._thread.join(min(0.5, self.stop_s))
            if self._progress != seen:
                seen, since = self._progress, time.monotonic()
            elif self._thread.is_alive() and time.monotonic() - since >= self.stop_s:
                late, size = self.pending()
                self._store.abandon(f"写盘 {self.stop_s:g} 秒没有进展，放弃等待；最近 {late:.0f} 秒收到的记录未确认落盘（待写 {size} 字节）")
                break
        if error is None:
            self.check()

    # ---- 写盘线程 ----

    def _work(self) -> None:
        try:
            synced = float("-inf")
            while True:
                with self._more:
                    while not self._queue and not self._closing:
                        if self._oldest is None:
                            self._more.wait()
                        elif not self._more.wait(max(0.0, synced + self.flush_interval_s - time.monotonic())):
                            break
                    batch, sealing = [], False
                    while self._queue and not sealing:
                        x = self._queue.popleft()
                        if x is SEAL:
                            sealing = True
                        else:
                            batch.append(x)
                    if batch and self._oldest is None:
                        self._oldest = batch[0][0]
                    last = self._closing and not self._queue
                for _, seq, line in batch:
                    self._store.write(seq, line)
                    self._progress += 1
                with self._more:
                    self._bytes -= sum(len(line) for *_, line in batch)
                    self._more.notify_all()
                if sealing:
                    self._store.seal()
                elif last or time.monotonic() - synced >= self.flush_interval_s:
                    self._store.flush()
                else:
                    continue
                synced = time.monotonic()
                self._progress += 1
                with self._more:
                    self._oldest = None
                if last:
                    return
        except BaseException as e:
            self.lost_since_ns = self._clock() - int(self.pending()[0] * 1e9)
            if not self._store.failed:
                self._error = e
        finally:
            with self._more:
                self._more.notify_all()

    # ---- 监视，在事件循环中运行 ----

    async def watch(self) -> None:
        """记录写盘积压与接收停顿的起止和程度，写进段内。写盘失败时抛出，安静时段也能及时发现。"""
        due = time.monotonic() + TICK_S
        while True:
            await asyncio.sleep(max(0.0, due - time.monotonic()))
            stalled = time.monotonic() - due
            self.check()
            if stalled >= self.stall_s:
                self._event("receive_stalled", lasted_ms=round(stalled * 1000))
                if stalled >= self.late_s:
                    self._tell("receive_stalled", f"接收停顿 {stalled:.1f} 秒，其间到达的行情收到时刻偏晚")
            self._weigh(*self.pending())
            self._pausing()
            due = time.monotonic() + TICK_S

    def _weigh(self, late: float, size: int) -> None:
        if self._backlog is None:
            if late < self.late_s:
                return
            self._backlog = {"late": late, "bytes": size}
            self._event("write_backlog", state="started", late_ms=round(late * 1000), pending_bytes=size)
        else:
            self._backlog = {"late": max(late, self._backlog["late"]), "bytes": max(size, self._backlog["bytes"])}
        if late >= self.late_s:
            self._tell("write_backlogged", f"写盘跟不上，最早一条已等 {late:.1f} 秒，待写 {size / 1e6:.1f} MB；未落盘的部分在进程中断时会丢失")
        elif late < self.stall_s:
            worst, self._backlog = self._backlog, None
            self._event("write_backlog", state="ended", late_ms=round(worst["late"] * 1000), pending_bytes=worst["bytes"])
            self._tell("write_caught_up", f"写盘已追上，最长一条等了 {worst['late']:.1f} 秒")

    def _pausing(self) -> None:
        """待写内容过多而暂停读取的起止。起始在暂停时即入队，不等恢复。"""
        if self.full:
            if self._paused is None:
                self._paused = time.monotonic()
                self._event("receive_paused", state="started")
            self._tell("receive_paused", f"待写内容达到 {self.limit_bytes / 1e6:.0f} MB，暂停接收，其间到达的行情收到时刻偏晚；请尽快处理磁盘")
        elif self._paused is not None:
            lasted, self._paused = time.monotonic() - self._paused, None
            self._event("receive_paused", state="ended", lasted_ms=round(lasted * 1000))
            self._tell("receive_continued", f"已恢复接收，暂停了 {lasted:.1f} 秒")

    def _event(self, event: str, **detail) -> None:
        self.append({"kind": "storage_event", "source": "recorder", "event": event, **detail, "received_at_ns": self._clock()})

    def _tell(self, alert: str, reason: str) -> None:
        """同一种提示至多每 REMIND_S 一次。"""
        now = time.monotonic()
        if now - self._told.get(alert, float("-inf")) >= REMIND_S:
            self._told[alert] = now
            self._notice(alert, reason)
