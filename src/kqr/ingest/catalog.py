"""公开目录采集。先查实时再查历史：市场只会从实时迁往历史，此顺序不会漏掉迁移中的市场。"""

from kqr.ingest.rest import ReadClient, paginate
from kqr.ingest.segments import SegmentStore


def _page_record(r, **extra) -> dict:
    return {"kind": "rest_page", "source": "kalshi_rest", "path": r.path, "params": r.params, "received_at_ns": r.received_at_ns, "raw": r.text, **extra}


def capture_series(store: SegmentStore, client: ReadClient, series: str, *, pages_per_segment: int = 20, limit: int = 1000) -> int:
    if client.endpoint.environment != store.environment:
        raise ValueError("客户端与存储的环境不一致")
    total = 0
    store.append(_page_record(client.get("/historical/cutoff")))
    for path in ("/markets", "/historical/markets"):
        stream = f"{path}?series_ticker={series}"
        state = store.checkpoint(stream)
        resume = state if state and not state.get("done") else None
        for n, page in enumerate(paginate(client, path, {"series_ticker": series, "limit": limit}, items="markets", key="ticker", resume=resume), 1):
            store.append(_page_record(page.response))
            total += len(page.items)
            if n % pages_per_segment == 0:
                store.seal({stream: page.checkpoint})
        store.seal({stream: {"done": True}})
    store.append(_page_record(client.get("/historical/cutoff")))
    store.seal()
    return total
