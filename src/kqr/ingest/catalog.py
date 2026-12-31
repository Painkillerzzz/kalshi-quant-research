"""公开目录采集。

一次采集先走完实时侧，再走历史侧。市场只会从实时迁往历史，所以开始时已存在的市场至少会被看到一次，
无论切点在途中如何移动。续传只在同一次采集之内进行：已完成的实时侧不重走，历史侧从断点继续。
"""

import json
import uuid

from kqr.catalog.markets import PageError, market_rows
from kqr.core.canonical import loads, utc_ns
from kqr.ingest.rest import PaginationError, ReadClient, RequestRefused, next_cursor, paginate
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
        store.append({"kind": "rest_page", "source": "kalshi_rest", "path": r.path, "params": r.params, "requested_at_ns": r.requested_at_ns, "received_at_ns": r.received_at_ns, "raw": r.text, **run})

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
    """由已封记录证明每次采集走完了一条真实发生的链，不信任检查点。

    按采集序号重放：接在链尾的页延长链，重取链中某页则丢弃其后的旧分支，两者都不是即为断链。
    problems 为空时 chain_complete 为真，含义是：开始时已存在的市场至少出现一次。这依赖两条假设：
    市场只从实时迁往历史；游标翻页期间，未迁移的市场不会从未读部分移到已读部分。
    pages 为两侧最终有效的页，按翻页顺序；续传重取之后被丢弃的旧页不在其中。使用市场内容时只能读这些页。
    began_at_ns 是最终所用各次请求中已知的最早发出时刻；早期数据没有记发出时刻，有一次缺失则 start_proven 为假，received_from_ns 只说明最早何时收到。
    分页不是静态快照，因此 universe_verified 恒为假，市场全集须另行独立核对。
    """
    runs = {}
    for rec in records:
        if rec["kind"] != "rest_page" or "run_id" not in rec:
            continue
        run = runs.setdefault(rec["run_id"], {"series": rec["series"], "filters": set(), "steps": []})
        params = {k: v for k, v in rec["params"].items() if v is not None}
        if rec["path"] == CUTOFF:
            run["steps"].append((rec["ingest_seq"], CUTOFF, None, _settled(rec["raw"]), (), _source(rec)))
        elif rec["path"] in SIDES:
            cursor = params.pop("cursor", None)
            run["filters"].add((rec["series"], json.dumps(params, sort_keys=True)))
            run["steps"].append((rec["ingest_seq"], rec["path"], cursor, *_page(rec["raw"]), _source(rec)))
    return {run_id: _prove(run) for run_id, run in runs.items()}


def _source(rec: dict) -> tuple:
    return rec.get("raw_ref"), rec.get("requested_at_ns"), rec.get("received_at_ns")


def _settled(raw: str) -> str | None:
    try:
        return loads(raw)["market_settled_ts"]
    except (ValueError, KeyError, TypeError):
        return None


def _page(raw: str) -> tuple:
    """(下一游标, 市场)。None 表示明确结束，False 表示坏页：既没有后续，也不能证明结束。"""
    try:
        rows, body = market_rows(raw)
    except PageError:
        return False, ()
    tickers = tuple(m["ticker"] for m in rows)
    try:
        return next_cursor(body), tickers
    except PaginationError:
        return False, tickers


def _prove(run: dict) -> dict:
    problems, chains, cutoffs, observed, timed = [], {s: [] for s in SIDES}, [], set(), []
    for step in sorted(run["steps"], key=lambda s: s[0]):
        seq, path, cursor, following, tickers, source = step
        if path == CUTOFF:
            cutoffs.append((seq, following))
            timed.append(source)
            continue
        observed.update(tickers)
        chain = chains[path]
        if cursor is None:
            chain[:] = [step]
        elif chain and chain[-1][3] == cursor:
            chain.append(step)
        elif at := next((i for i, s in enumerate(chain) if s[2] == cursor), None):
            chain[at:] = [step]
        else:
            problems.append(f"broken_chain:{path}")
            continue
        if len(chain) > 1 and chain[0][4] and chain[0][4][0] in tickers:
            problems.append(f"cursor_ignored:{path}")  # 服务端会把失效游标静默当成第一页
    filters = [(series, json.loads(params)) for series, params in run["filters"]]
    if len(filters) > 1 or any(set(p) != {"series_ticker", "limit"} or p["series_ticker"] != run["series"] or s != run["series"] for s, p in filters):
        problems.append("filter_changed")
    problems += [f"incomplete:{s}" for s in SIDES if not chains[s] or chains[s][-1][3] is not None]
    problems += [f"no_end_evidence:{s}" for s in SIDES if chains[s] and chains[s][-1][3] is False]
    live, past = chains[SIDES[0]], chains[SIDES[1]]
    if live and past and past[0][0] < live[-1][0]:
        problems.append("historical_before_live_finished")
    pages = [s[0] for s in (*live, *past)]
    if not pages or not cutoffs or cutoffs[0][0] > min(pages) or cutoffs[-1][0] < max(pages):
        problems.append("cutoff_not_bracketed")
    try:
        times = [utc_ns(t) for _, t in cutoffs]
    except (ValueError, TypeError, AttributeError):
        times = []
        problems.append("cutoff_unreadable")
    if any(b < a for a, b in zip(times, times[1:])):
        problems.append("cutoff_moved_back")
    problems = sorted(set(problems))
    timed += [s[5] for s in (*live, *past)]
    asked = [t[1] for t in timed]
    return {
        "series": run["series"], "problems": problems, "chain_complete": not problems, "universe_verified": False, "cutoff_moved": len(set(times)) > 1,
        "tickers": sorted({t for s in (*live, *past) for t in s[4]}), "observed": sorted(observed),
        "pages": {side: [s[5][0] for s in chain] for side, chain in chains.items()}, "cutoffs": [t for _, t in cutoffs],
        "began_at_ns": min((a for a in asked if a is not None), default=None), "start_proven": bool(asked) and None not in asked, "received_from_ns": min((t[2] for t in timed if t[2] is not None), default=None),
    }  # fmt: skip
