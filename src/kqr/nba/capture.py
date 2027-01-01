"""NBA 单场胜负合约的轻量留存：最优报价、合约定义、赛程修订与结算结果。只发公开 GET，不需要密钥。

赛程何时改期、报价何时可见，事后都取不回，所以须长期运行。只有最优一档，完整深度由盘口录制负责。
须使用独立的数据目录：一个目录只允许一个写进程。

公开接口按来源地址限流，同一台机器上的其他录制共用额度。所以每次实际请求都经同一个节流器：目录翻页、系列页、条款文件、赛程与失败重试合并计数。
赛程分摊到各轮；遇 429 或服务端要求等待，即停下本轮，到期之前一次请求也不发，跨轮次有效。

    PYTHONPATH=src python -m kqr.nba.capture --environment prod --data-dir <目录>
"""

import argparse
import signal
import sys
import threading
import time
from collections import deque
from pathlib import Path

from kqr.catalog.markets import PageError
from kqr.core.canonical import loads, utc_ns
from kqr.ingest.live import Compactor
from kqr.ingest.reference import TermsClient
from kqr.ingest.rest import Endpoint, PaginationError, ReadClient, RequestFailed, RequestRefused, paginate
from kqr.ingest.segments import SegmentStore, StoreFailed
from kqr.nba.fixtures import SERIES, check_fixture_page, series_page

NS = 10**9


GAP_S = 3.0  # 相邻两次请求的发出时刻至少相隔
WINDOW_S, WINDOW_MAX = 60.0, 11  # 任意 60 秒内至多发出几次
BATCH = 8  # 每轮至多取几场赛程。默认每轮一分钟，40 场在五轮内取完
MAX_PAUSE_S = 600
RESULTS_DAYS = 7  # 平时每次取最近几天结算的市场，只是本地的查询窗口，与历史接口的分界无关。重复收到的同一结果不算新内容
CUTOFF = "/historical/cutoff"


class Stopped(Exception):
    """等待中途被叫停，不再发出请求。"""


class Throttle:
    """每次实际发出请求之前调用。相邻至少隔 GAP_S，任意 WINDOW_S 内至多 WINDOW_MAX 次，hold 所定的时刻之前不发；都跨轮次有效。"""

    def __init__(self, clock=time.monotonic, sleep=time.sleep):
        self.clock, self.sleep, self._sent, self._until = clock, sleep, deque(maxlen=WINDOW_MAX), float("-inf")

    def hold(self, seconds: float) -> None:
        """自此刻起至少等这么久。只会延后，不会提前。"""
        self._until = max(self._until, self.clock() + seconds)

    def remaining(self) -> float:
        return max(0.0, self._until - self.clock())

    def __call__(self) -> None:
        due = max(self._until, self._sent[-1] + GAP_S if self._sent else float("-inf"), self._sent[0] + WINDOW_S if len(self._sent) == WINDOW_MAX else float("-inf"))
        if (wait := due - self.clock()) > 0:
            self.sleep(wait + 0.001)  # 略多等一点，免得时钟取整后不足
            if self.clock() < due:
                raise Stopped
        self._sent.append(self.clock())


def _cutoff(raw: str) -> int:
    page = loads(raw)
    at = page.get("market_settled_ts") if isinstance(page, dict) else None
    if not isinstance(at, str):
        raise ValueError(f"{CUTOFF} 缺少 market_settled_ts")
    return utc_ns(at)


class _Kept:
    """收到即留存，早于任何结构或分页检查，恰好一次。"""

    def __init__(self, client: ReadClient, save):
        self.client, self.save = client, save

    def get(self, path: str, params: dict | None = None):
        r = self.client.get(path, params)
        self.save(r)
        return r


class Capture:
    """每轮取一次市场目录页；每场赛程、系列页与条款各隔 fixtures_s 取一次，已结算市场隔 results_s，为空不取。单项失败留痕后继续，被限流则本轮到此为止，写盘失败向外抛出。"""

    def __init__(self, store: SegmentStore, client: ReadClient, terms: TermsClient, *, interval_s: int = 60, fixtures_s: int = 600, batch: int | None = BATCH, results_s: int | None = None, throttle: Throttle | None = None):
        if client.endpoint.environment != store.environment or (terms.loopback_port is None) != (store.environment != "synthetic"):
            raise ValueError("客户端与存储的环境不一致")
        self.throttle = client.pace = throttle or Throttle()  # 重试也经过它
        client.sleep = self.throttle.hold  # 重试前的等待记在节流器上，由下一次发出前真正等；中途叫停就不再发
        self.interval_s = self._backoff = interval_s
        self.store, self.client, self.terms, self.fixtures_s, self.batch, self.results_s = store, _Kept(client, self._save), terms, fixtures_s, batch, results_s
        self.clock, self.now_ns = self.throttle.clock, client.clock
        self._series_at = self._results_at = float("-inf")
        self._seen: dict[str, float] = {}  # 比赛 → 上次取得完整赛程页的时刻
        self._tried: dict[str, float] = {}  # 比赛 → 上次尝试的时刻，越早越先取，反复失败的不挤占其他场次
        self.limited = False  # 最近一轮是否被限流或被要求等待
        self.skipped = False  # 最近一轮是否因仍在等待期内而一次也没发

    def _save(self, r) -> None:
        self.store.append({"kind": "rest_page", "source": "kalshi_rest", "path": r.path, "params": r.params, "requested_at_ns": r.requested_at_ns, "received_at_ns": r.received_at_ns, "raw": r.text})

    def _attempt(self, job: str, action, failed: list[str]) -> bool:
        if self.limited:
            return False
        try:
            action()
            return True
        except (RequestFailed, RequestRefused, PaginationError, PageError, ValueError) as e:
            failed.append(job)
            if isinstance(e, RequestFailed) and (e.status == 429 or e.retry_after_s):
                self.limited = True
                if e.status == 429:  # 没给等待时长的也要退避，连续被限逐轮加倍
                    self._backoff = min(self._backoff * 2, max(MAX_PAUSE_S, self.interval_s))
                self.throttle.hold(max(e.retry_after_s or 0.0, self._backoff if e.status == 429 else 0.0))  # 服务端要求的时长不受本地上限约束
            self.store.append({"kind": "schedule_event", "source": "nba", "job": f"nba:{job}", "event": "failed", "reason": str(e), "received_at_ns": self.now_ns()})
            return False

    def _markets(self, events: set[str]) -> None:
        for page in paginate(self.client, "/markets", {"series_ticker": SERIES, "min_close_ts": self.now_ns() // NS, "limit": 1000}, items="markets", key="ticker"):
            events |= {e for m in page.items if isinstance(e := m.get("event_ticker"), str)}

    def _results(self) -> None:
        """已结算的市场收盘时刻已过，不会再出现在 _markets 的页里。

        启动后第一次，或距上次取全已超过窗口的，改由交易所当时的历史分界取起，停录再久，仍在现行端点上的都补得到。早于分界的须另由历史接口回补，这里不取。
        """
        window = RESULTS_DAYS * 86_400
        if self.clock() - self._results_at < window:
            since = self.now_ns() // NS - window
        else:
            since = _cutoff(self.client.get(CUTOFF).text) // NS
        for _ in paginate(self.client, "/markets", {"series_ticker": SERIES, "min_settled_ts": since, "limit": 1000}, items="markets", key="ticker"):
            pass

    def _series(self) -> None:
        _, url = series_page(loads(self.client.get(f"/series/{SERIES}").text))
        self.throttle()
        got = self.terms.fetch(url)
        data, problem = got.pop("data"), got.pop("problem")
        row = {"source": "kalshi_terms", "url": url, "blob_sha256": self.store.put_blob(data), "size_bytes": len(data), **got}
        self.store.append({"kind": "contract_terms_rejected", "reason": problem, **row} if problem else {"kind": "contract_terms", "checked": "structure", **row})
        if problem:
            raise ValueError(f"条款文件不可用：{problem}")  # 已留痕；不算刷新成功，下一轮重取

    def _fixture(self, event: str) -> None:
        check_fixture_page(self.client.get("/milestones", {"related_event_ticker": event, "limit": 100}).text, event)

    def round(self) -> list[str]:
        """返回本轮失败的项目。中途被叫停时已取得的照样落盘。"""
        failed: list[str] = []
        self.skipped = self.throttle.remaining() > 0
        if self.skipped:
            return failed
        try:
            self._round(failed)
            if not self.limited:
                self._backoff = self.interval_s
        except Stopped:
            pass
        self.store.flush()
        return failed

    def pause_s(self, elapsed_s: float) -> float:
        """到下一轮还要等多久。等待期较长时至多等一个间隔就返回，好让封段照常进行。"""
        held = min(self.throttle.remaining(), self.interval_s)
        return held if self.skipped else max(0.0, self.interval_s - elapsed_s, held)

    def _round(self, failed: list[str]) -> None:
        events, now, self.limited = set(), self.clock(), False
        if now - self._series_at >= self.fixtures_s:
            if self._attempt("series", self._series, failed):  # 先于目录页，规则文本才有结算源可对
                self._series_at = now
        if self.results_s is not None and now - self._results_at >= self.results_s:
            if self._attempt("results", self._results, failed):  # 先于目录页：这页若读不出，紧接着的目录页会重新给出在售各场
                self._results_at = now
        if self._attempt("markets", lambda: self._markets(events), failed):
            self._seen = {e: at for e, at in self._seen.items() if e in events}
            self._tried = {e: at for e, at in self._tried.items() if e in events}
        due = sorted((self._tried.get(e, float("-inf")), e) for e in events if now - self._seen.get(e, float("-inf")) >= self.fixtures_s)
        for _, event in due[: self.batch]:
            if self.limited:
                break
            self._tried[event] = self.clock()
            if self._attempt(f"fixture:{event}", lambda event=event: self._fixture(event), failed):
                self._seen[event] = now


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="定时留存 NBA 单场胜负合约的最优报价、定义与赛程修订，不需要密钥")
    p.add_argument("--environment", required=True, choices=["prod", "synthetic"])
    p.add_argument("--data-dir", required=True, type=Path, help="须与其他录制分开：一个目录只允许一个写进程")
    p.add_argument("--interval-s", type=int, default=60)
    p.add_argument("--fixtures-s", type=int, default=600)
    p.add_argument("--results-s", type=int, default=3600, help="每隔多久取一次新近结算的市场")
    p.add_argument("--seal-s", type=int, default=3600)
    p.add_argument("--once", action="store_true", help="只取一轮，含全部赛程；有任一项失败时返回 2")
    p.add_argument("--loopback-port", type=int, help="仅用于 synthetic")
    a = p.parse_args(argv)
    if a.interval_s < 30 or a.fixtures_s < a.interval_s or a.results_s < a.interval_s or a.seal_s < a.interval_s:
        p.error("间隔不得少于 30 秒，赛程、结算与封段间隔不得小于它")
    stop = threading.Event()
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stop.set())
    compactor, failed = None if a.once else Compactor(a.data_dir), []
    try:
        config = {"nba": {"interval_s": a.interval_s, "fixtures_s": a.fixtures_s, "results_s": a.results_s, "results_window_days": RESULTS_DAYS}}
        with SegmentStore(a.data_dir, environment=a.environment, config=config) as store:
            if a.environment == "synthetic":  # 本机模拟不真等，用虚拟时钟
                passed = [0.0]
                throttle = Throttle(lambda: passed[0], lambda s: passed.__setitem__(0, passed[0] + s))
            else:
                throttle = Throttle(sleep=stop.wait)
            client = ReadClient(Endpoint(a.environment, a.loopback_port), max_attempts=3, base_delay_s=5.0)
            capture = Capture(store, client, TermsClient(a.loopback_port), interval_s=a.interval_s, fixtures_s=a.fixtures_s, batch=None if a.once else BATCH, results_s=a.results_s, throttle=throttle)
            sealed = time.monotonic()
            while not stop.is_set():
                began = time.monotonic()
                if failed := capture.round():
                    print(f"本轮 {len(failed)} 项失败：{'、'.join(failed)}", file=sys.stderr, flush=True)
                if a.once:
                    break
                if time.monotonic() - sealed >= a.seal_s:
                    store.seal()
                    sealed = time.monotonic()
                compactor.ensure()
                stop.wait(capture.pause_s(time.monotonic() - began))
            store.seal()
    except (RequestRefused, StoreFailed, ValueError, OSError) as e:
        print(f"采集中止：{type(e).__name__}: {e}", file=sys.stderr)
        return 1
    finally:
        if compactor:
            compactor.stop()
    return 2 if a.once and failed else 0


if __name__ == "__main__":
    sys.exit(main())
