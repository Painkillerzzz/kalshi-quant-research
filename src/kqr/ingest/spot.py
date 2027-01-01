"""周期性 REST 盘口抽检。每次只问一个市场，轮流进行；结果只落盘，核对在离线重算时完成。"""

import asyncio

from kqr.ingest.rest import ReadClient, RequestFailed, RequestRefused
from kqr.ingest.segments import SegmentStore


async def spot_check(store: SegmentStore, client: ReadClient, markets: list[str], *, interval_s: float = 60.0, rounds: int | None = None) -> None:
    """与录制器共用一个事件循环：请求在线程中进行，写入仍只在本线程。失败留痕后继续，不影响录制。"""
    endpoint = client.endpoint
    if endpoint.environment != store.environment:
        raise ValueError("客户端与存储的环境不一致")
    n = 0
    while rounds is None or n < rounds:
        n += 1
        if not markets or store.full:  # 列表由调用方随换约增减，可以暂时为空；待写内容过多时不再添加
            await asyncio.sleep(interval_s)
            continue
        market = markets[(n - 1) % len(markets)]
        path = f"/markets/{market}/orderbook"
        try:
            r = await asyncio.to_thread(client.get, path)
        except RequestFailed as e:
            store.append({"kind": "rest_event", "source": "kalshi_rest", "path": path, "event": "spot_check_failed", "reason": str(e), "received_at_ns": client.clock()})
        else:
            if r.endpoint != endpoint:
                raise RequestRefused("抽检途中端点被更换，响应未落盘")
            store.append({"kind": "rest_page", "source": "kalshi_rest", "path": r.path, "params": r.params, "requested_at_ns": r.requested_at_ns,
                          "received_at_ns": r.received_at_ns, "raw": r.text})  # fmt: skip
        if rounds is None or n < rounds:
            await asyncio.sleep(interval_s)
