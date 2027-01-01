"""NBA 单场胜负合约的轻量留存：最优报价、合约定义与赛程修订。只发公开 GET，不需要密钥。

赛程何时改期、报价何时可见，事后都取不回，所以须长期运行。只有最优一档，完整深度由盘口录制负责。
须使用独立的数据目录：一个目录只允许一个写进程。

    PYTHONPATH=src python -m kqr.nba.capture --environment prod --data-dir <目录>
"""

import argparse
import signal
import sys
import threading
import time
from pathlib import Path

from kqr.catalog.markets import PageError, market_rows
from kqr.core.canonical import loads
from kqr.ingest.live import Compactor
from kqr.ingest.reference import TermsClient
from kqr.ingest.rest import Endpoint, PaginationError, ReadClient, RequestFailed, RequestRefused, paginate
from kqr.ingest.segments import SegmentStore, StoreFailed
from kqr.nba.fixtures import SERIES

NS = 10**9


class Capture:
    """每轮取一次市场目录页；每 fixtures_s 另取系列页、条款与各场赛程。单项失败留痕后继续，写盘失败向外抛出。"""

    def __init__(self, store: SegmentStore, client: ReadClient, terms: TermsClient, *, fixtures_s: int = 600):
        if client.endpoint.environment != store.environment or (terms.loopback_port is None) != (store.environment != "synthetic"):
            raise ValueError("客户端与存储的环境不一致")
        self.store, self.client, self.terms, self.fixtures_s = store, client, terms, fixtures_s
        self._fixtures_at = float("-inf")
        self._seen: set[str] = set()  # 上次已取过赛程的比赛。新上市的不等下一个周期

    def _save(self, r) -> None:
        self.store.append({"kind": "rest_page", "source": "kalshi_rest", "path": r.path, "params": r.params, "requested_at_ns": r.requested_at_ns, "received_at_ns": r.received_at_ns, "raw": r.text})

    def _attempt(self, job: str, action, failed: list[str]) -> bool:
        try:
            action()
            return True
        except (RequestFailed, RequestRefused, PaginationError, PageError, ValueError) as e:
            failed.append(job)
            self.store.append({"kind": "schedule_event", "source": "nba", "job": f"nba:{job}", "event": "failed", "reason": str(e), "received_at_ns": self.client.clock()})
            return False

    def _markets(self, events: set[str]) -> None:
        for page in paginate(self.client, "/markets", {"series_ticker": SERIES, "min_close_ts": self.client.clock() // NS, "limit": 1000}, items="markets", key="ticker"):
            self._save(page.response)
            events |= {e for m in market_rows(page.response.text)[0] if isinstance(e := m.get("event_ticker"), str)}

    def _series(self) -> None:
        r = self.client.get(f"/series/{SERIES}")
        self._save(r)
        url = loads(r.text)["series"].get("contract_terms_url")
        got = self.terms.fetch(url)
        data, problem = got.pop("data"), got.pop("problem")
        row = {"source": "kalshi_terms", "url": url, "blob_sha256": self.store.put_blob(data), "size_bytes": len(data), **got}
        self.store.append({"kind": "contract_terms_rejected", "reason": problem, **row} if problem else {"kind": "contract_terms", "checked": "structure", **row})

    def round(self) -> list[str]:
        """返回本轮失败的项目。"""
        failed, events, now = [], set(), time.monotonic()
        full = now - self._fixtures_at >= self.fixtures_s
        if full:
            self._attempt("series", self._series, failed)  # 先于目录页，规则文本才有结算源可对
        listed = self._attempt("markets", lambda: self._markets(events), failed)
        for event in sorted(events if full else events - self._seen):
            if self._attempt(f"fixture:{event}", lambda event=event: self._save(self.client.get("/milestones", {"related_event_ticker": event, "limit": 100})), failed):
                self._seen.add(event)
            else:
                self._seen.discard(event)
        if full and listed:
            self._fixtures_at = now
            self._seen &= events
        self.store.flush()
        return failed


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="定时留存 NBA 单场胜负合约的最优报价、定义与赛程修订，不需要密钥")
    p.add_argument("--environment", required=True, choices=["prod", "synthetic"])
    p.add_argument("--data-dir", required=True, type=Path, help="须与其他录制分开：一个目录只允许一个写进程")
    p.add_argument("--interval-s", type=int, default=60)
    p.add_argument("--fixtures-s", type=int, default=600)
    p.add_argument("--seal-s", type=int, default=3600)
    p.add_argument("--once", action="store_true", help="只取一轮；有任一项失败时返回 2")
    p.add_argument("--loopback-port", type=int, help="仅用于 synthetic")
    a = p.parse_args(argv)
    if a.interval_s < 30 or a.fixtures_s < a.interval_s or a.seal_s < a.interval_s:
        p.error("间隔不得少于 30 秒，赛程与封段间隔不得小于它")
    stop = threading.Event()
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stop.set())
    compactor, failed = None if a.once else Compactor(a.data_dir), []
    try:
        config = {"nba": {"interval_s": a.interval_s, "fixtures_s": a.fixtures_s}}
        with SegmentStore(a.data_dir, environment=a.environment, config=config) as store:
            capture = Capture(store, ReadClient(Endpoint(a.environment, a.loopback_port)), TermsClient(a.loopback_port), fixtures_s=a.fixtures_s)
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
                stop.wait(max(0.0, a.interval_s - (time.monotonic() - began)))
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
