"""公开目录采集。

一次采集先走完实时侧，再走历史侧。市场只会从实时迁往历史，所以开始时已存在的市场至少会被看到一次，
无论切点在途中如何移动。续传只在同一次采集之内进行：已完成的实时侧不重走，历史侧从断点继续。
"""

import json
import uuid

from kqr.core.canonical import loads
from kqr.ingest.rest import PaginationError, ReadClient, RequestRefused, paginate
from kqr.ingest.segments import SegmentStore

SIDES = ("/markets", "/historical/markets")
CUTOFF = "/historical/cutoff"


def capture_series(store: SegmentStore, client: ReadClient, series: str, *, pages_per_segment: int = 20, limit: int = 1000) -> int:
    endpoint = client.endpoint  # 整次采集固定。途中更换端点时，异源响应在落盘之前被拒绝
    if endpoint.environment != store.environment:
        raise ValueError("客户端与存储的环境不一致")
    stream = f"catalog:{series}"
    state = store.checkpoint(stream)
    if not state or state["finished"] or state["limit"] != limit:
        state = {"run_id": str(uuid.uuid4()), "limit": limit, "side": 0, "page": None, "finished": False}
    run = {"run_id": state["run_id"], "series": series}

    def save(r) -> None:
        if r.endpoint != endpoint:
            raise RequestRefused("采集途中端点被更换，响应未落盘")
        store.append({"kind": "rest_page", "source": "kalshi_rest", "path": r.path, "params": r.params, "received_at_ns": r.received_at_ns, "raw": r.text, **run})

    try:
        return _walk(store, client, series, state, stream, save, pages_per_segment, limit)
    except PaginationError:
        # 游标不可信时放弃本次采集，下次从头开始；否则失效的断点会让之后每次续传都失败
        store.seal({stream: {**state, "finished": True}})
        raise


def _walk(store, client, series, state, stream, save, pages_per_segment, limit) -> int:
    total = 0
    save(client.get(CUTOFF))
    for side in range(state["side"], len(SIDES)):
        params = {"series_ticker": series, "limit": limit}
        for n, page in enumerate(paginate(client, SIDES[side], params, items="markets", key="ticker", resume=state["page"]), 1):
            save(page.response)
            total += len(page.items)
            if n % pages_per_segment == 0:
                store.seal({stream: {**state, "side": side, "page": page.checkpoint}})
        state = {**state, "side": side + 1, "page": None}
        store.seal({stream: state})
    save(client.get(CUTOFF))
    store.seal({stream: {**state, "finished": True}})
    return total


def verify_runs(records) -> dict[str, dict]:
    """由已封记录证明每次采集是否覆盖完整，不信任检查点。

    problems 为空才算完整：两侧游标链各自从头连到尾，历史侧在实时侧走完之后开始，切点没有倒退。
    """
    runs = {}
    for rec in records:
        if rec["kind"] != "rest_page" or "run_id" not in rec:
            continue
        run = runs.setdefault(rec["run_id"], {"series": rec["series"], "cutoffs": [], "tickers": set(), **{s: {} for s in SIDES}})
        body = loads(rec["raw"])
        if rec["path"] == CUTOFF:
            run["cutoffs"].append((rec["ingest_seq"], body.get("market_settled_ts")))
        elif rec["path"] in SIDES:
            # 重放同一页时以最后一次为准
            run[rec["path"]][rec["params"].get("cursor")] = (rec["ingest_seq"], body.get("cursor") or None)
            run["tickers"] |= {m["ticker"] for m in body["markets"]}
    out = {}
    for run_id, run in runs.items():
        problems, walked = [], {}
        for side in SIDES:
            cursor, seqs = None, []
            while cursor in run[side] and len(seqs) <= len(run[side]):
                seq, cursor = run[side][cursor]
                seqs.append(seq)
                if cursor is None:
                    break
            walked[side] = seqs
            if not seqs or cursor is not None:
                problems.append(f"incomplete:{side}")
        live, past = walked[SIDES[0]], [seq for seq, _ in run[SIDES[1]].values()]
        if live and past and min(past) < max(live):
            problems.append("historical_before_live_finished")
        times = [t for _, t in run["cutoffs"]]
        last_page = max((seq for s in SIDES for seq, _ in run[s].values()), default=-1)
        if len(times) < 2 or run["cutoffs"][-1][0] < last_page or None in times:
            problems.append("cutoff_not_bracketed")
        elif any(b < a for a, b in zip(times, times[1:])):
            problems.append("cutoff_moved_back")
        out[run_id] = {"series": run["series"], "problems": problems, "tickers": sorted(run["tickers"]), "cutoff_moved": len(set(map(json.dumps, times))) > 1}
    return out
