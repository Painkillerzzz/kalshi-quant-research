"""核对例行维护时段确实没有挂牌：向目录之外的两个事件接口取证，离线判定。只用公开数据，不需要密钥。

市场目录走到末页，只说明没有见到某份合约，不证明它不存在。这里另取两种独立证据：
1. 逐一点查。15 分钟系列的事件代码由收盘时刻唯一确定，按代码查 /events/{代码}，没有分页，也就没有漏页。官方说明该接口能查到全部事件，不受历史切点影响。
2. 事件枚举。/events 按系列列出全部事件，与市场目录是不同的接口，用来核对代码规则在整个范围内成立，并与市场目录互相对照。

用法（范围按收盘时刻，含终点、不含起点；只查落在例行维护内的刻钟及每段两侧各一个对照）：
  python -m kqr.ingest.absence --environment prod --series KXBTC15M --data-dir <独立目录> --from 2030-01-01T00:00:00Z --to 2030-01-20T00:00:00Z
"""

import argparse
import math
import re
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from kqr.core.canonical import loads, utc_ns
from kqr.ingest.rest import Endpoint, PaginationError, ReadClient, RequestFailed, RequestRefused, next_cursor, paginate
from kqr.ingest.segments import SegmentStore, StoreFailed
from kqr.plan import ET, maintenance

QUARTER, NS = 900, 10**9
MARGIN = 3600  # 收盘后至少隔这么久才取证，远长于接口的缓存时间
LIMIT = 200


def event_name(series: str, close_s: int) -> str:
    """事件代码：系列加美东的收盘日期与时分。是否成立由 prove 用实际枚举到的事件逐一核对，不当作已知。"""
    return f"{series}-{datetime.fromtimestamp(close_s, UTC).astimezone(ET):%y%b%d%H%M}".upper()


def paused(first: int, last: int) -> set[int]:
    """收盘在 (first, last] 内、开盘到收盘整段处于例行维护的刻钟，以收盘时刻表示。"""
    spans = maintenance((first - 86400) * NS, (last + 86400) * NS)  # 放宽一天，免得维护时段被范围裁短
    return {q for q in range(first + QUARTER, last + 1, QUARTER) if any(a <= (q - QUARTER) * NS and q * NS <= b for a, b in spans)}


def controls(quiet: set[int]) -> set[int]:
    """每段候选两侧紧邻的刻钟，照常应有合约。点查它们须能查到，才说明同一办法查不到的确实没有。"""
    return {c for q in quiet for c in (q - QUARTER, q + QUARTER)} - quiet


def capture(store: SegmentStore, client: ReadClient, series: str, quiet: set[int]) -> None:
    """一次取证：先枚举全部事件，再逐一点查。中断即作废，重新运行，不续传。"""
    if not quiet:
        raise ValueError("范围内没有整段处于例行维护的刻钟")
    if client.endpoint.environment != store.environment:
        raise ValueError("客户端与存储的环境不一致")
    if client.clock() < (max(quiet) + MARGIN) * NS:
        raise ValueError("最后一个候选刻钟收盘未满一小时，稍后再取证")
    run = {"source": "kalshi_rest", "run_id": str(uuid.uuid4()), "series": series}

    def save(r) -> None:
        store.append({"kind": "rest_page", "path": r.path, "params": r.params, "requested_at_ns": r.requested_at_ns, "received_at_ns": r.received_at_ns, "raw": r.text, **run})

    for page in paginate(client, "/events", {"series_ticker": series, "limit": LIMIT}, items="events", key="event_ticker"):
        save(page.response)
    for close in sorted(quiet | controls(quiet)):
        path, asked = f"/events/{event_name(series, close)}", client.clock()
        try:
            save(client.get(path))
        except RequestFailed as e:
            if e.status != 404:
                raise
            store.append({"kind": "rest_event", "event": "not_found", "path": path, "status": 404, "requested_at_ns": asked, "received_at_ns": client.clock(), **run})


def prove(records, series: str, quiet: set[int], closes: dict[str, int], first: int, last: int) -> tuple[set[int], list[str]]:
    """(quiet 中证实没有挂牌的刻钟, 没有通过的原因)。closes 为市场目录在 (first, last] 内见到的全部事件代码与收盘时刻。

    同一次取证须全部成立：枚举从首页接到末页；范围内每个事件的代码都符合 event_name；枚举与市场目录的事件恰好相同，收盘也相同。
    逐个刻钟还须：点查为 404；同次点查两侧对照都查到；枚举各页、该点查与对照都在收盘一小时之后才请求。
    见到过的优先于没有见到：任何一条记录提到某个候选，不论所在的那次取证是否成立、先后如何，它都不算证实。
    """
    runs: dict[str, list[dict]] = {}
    proven, problems, contradicted = set(), set(), set()
    for rec in records:
        contradicted |= _mentioned(rec, series, quiet)
        if rec.get("series") == series and "run_id" in rec:
            runs.setdefault(rec["run_id"], []).append(rec)
    for recs in runs.values():
        listed, began, found, gone, why = _read(sorted(recs, key=lambda r: r["ingest_seq"]), series)
        inside = {e: c for e, c in listed.items() if c is None or first < c <= last}
        if any(c is None or event_name(series, c) != e for e, c in (*inside.items(), *((e, c) for e, (c, _) in found.items()))):
            why.add("event_name_unproven")
        if inside != closes:
            why.add("events_disagree_with_markets")
        problems |= why
        if why:
            continue
        for q in quiet:
            at, sides = gone.get(event_name(series, q)), [(c, found.get(event_name(series, c))) for c in controls(_block(q, quiet))]
            if at is None:
                problems.add("not_looked_up")
            elif any(f is None or f[0] != c for c, f in sides):
                problems.add("control_not_found")
            elif min(at, began, *(f[1] for _, f in sides)) < (q + MARGIN) * NS:
                problems.add("asked_too_early")
            else:
                proven.add(q)
    if not runs:
        problems.add("no_evidence")
    if contradicted:
        problems.add("event_exists")
    return proven - contradicted, sorted(problems)


def _mentioned(rec: dict, series: str, quiet: set[int]) -> set[int]:
    """一条记录所提到的候选刻钟。代码相符或时间落入都算，另一项缺失、读不出或对不上也算。本系列的事件若代码与时间都说不清，可能是任何一个。"""
    path, names = str(rec.get("path")), {event_name(series, q): q for q in quiet}
    if rec["kind"] != "rest_page" or not path.startswith("/events"):
        return set()
    out = {q for name, q in names.items() if path == f"/events/{name}"}  # 点查有了答复，内容读不出也不能算没有
    try:
        body = loads(rec["raw"])
    except (ValueError, TypeError, KeyError):
        return out
    rows = [body.get("event"), *(body["events"] if isinstance(body.get("events"), list) else [])] if isinstance(body, dict) else []
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = row.get("event_ticker")
        name = name if isinstance(name, str) else ""
        if row.get("series_ticker") != series and not name.startswith(f"{series}-"):
            continue
        try:
            at = utc_ns(row["strike_date"])
        except (ValueError, TypeError, KeyError, OverflowError, AttributeError):
            at = None
        out |= {q for q in quiet if name == event_name(series, q) or at is not None and (q - QUARTER) * NS < at <= q * NS}
        if at is None and not re.fullmatch(re.escape(series) + r"-\d\d[A-Z]{3}\d{6}", name):
            return set(quiet)
    return out


def _block(q: int, quiet: set[int]) -> set[int]:
    out = {q}
    for step in (-QUARTER, QUARTER):
        at = q + step
        while at in quiet:
            out.add(at)
            at += step
    return out


def _read(recs: list[dict], series: str) -> tuple[dict, int, dict, dict, set]:
    """一次取证的内容：(枚举到的事件与收盘, 枚举各页最早的请求时刻, 点查到的事件与（收盘, 请求时刻）, 点查为 404 的与请求时刻, 不成立的原因)。"""
    listed, found, gone, why, asked_at, used, following, first_key, ended = {}, {}, {}, set(), [], set(), None, None, False
    for n, rec in enumerate(recs):
        asked, received, path = rec.get("requested_at_ns"), rec.get("received_at_ns"), rec.get("path")
        if type(asked) is not int or type(received) is not int or asked > received:
            why.add("request_time_unusable")
            continue
        params = {k: v for k, v in rec["params"].items() if v is not None} if isinstance(rec.get("params"), dict) else {}
        name = path.removeprefix("/events/") if isinstance(path, str) and path.startswith("/events/") else None
        if rec["kind"] == "rest_event" and rec.get("event") == "not_found" and type(rec.get("status")) is int and rec["status"] == 404 and name:
            gone[name] = min(asked, gone.get(name, asked))
            continue
        try:
            if rec["kind"] != "rest_page" or path != "/events" and (not name or params):
                raise ValueError
            body = loads(rec["raw"])
            rows = [body["event"]] if name else body["events"]
            events = {r["event_ticker"]: _instant(r.get("strike_date")) for r in rows}
            if len(events) != len(rows) or any(r["series_ticker"] != series for r in rows) or not all(isinstance(e, str) and e for e in events):
                raise ValueError
            if name:
                if list(events) != [name] or name in found:
                    raise ValueError
                found[name] = events[name], asked
                continue
            after = next_cursor(body)
        except (ValueError, KeyError, TypeError, AttributeError, PaginationError):
            why.add("unreadable_evidence")
            continue
        cursor, limit = params.pop("cursor", None), params.get("limit")
        asked_at.append(asked)
        first_key = first_key or next(iter(events), None)
        if set(params) != {"series_ticker", "limit"} or params["series_ticker"] != series or type(limit) is not int or limit < 1:
            why.add("filtered")
        if cursor != following or (n and cursor is None) or cursor in used or cursor and (first_key in events or not events.keys() - listed.keys() and events):
            why.add("enumeration_broken")
        if any(listed.get(e, c) != c for e, c in events.items()):
            why.add("enumeration_conflict")  # 同一代码两种收盘
        used.add(cursor)
        listed |= events
        following = after
        ended = after is None
    if not ended:
        why.add("enumeration_incomplete")
    return listed, min(asked_at, default=0), found, gone, why


def _instant(text) -> int | None:
    try:
        ns = utc_ns(text)
    except (ValueError, TypeError, OverflowError, AttributeError):
        return None
    return None if ns % NS else ns // NS


def _pause(text: str) -> float:
    value = float(text)
    if not 0 <= value < math.inf:  # 非数也不满足
        raise argparse.ArgumentTypeError("须为非负的有限秒数")
    return value


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="核对例行维护时段没有挂牌，只读公开接口，不需要密钥")
    p.add_argument("--environment", required=True, choices=["prod", "demo", "synthetic"])
    p.add_argument("--series", required=True)
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--from", dest="first", required=True)
    p.add_argument("--to", dest="last", required=True)
    p.add_argument("--pause-s", type=_pause, default=2, help="每次请求之前等待的秒数。只管本进程；限额可能与同机的其他采集共用，不要调小")
    p.add_argument("--loopback-port", type=int, help="仅用于 synthetic")
    a = p.parse_args(argv)
    first, last = _instant(a.first), _instant(a.last)
    if first is None or last is None or first % QUARTER or last % QUARTER or first >= last:
        p.error("--from 与 --to 须为整刻钟且先后有序")
    quiet = paused(first, last)
    try:
        client = _Paced(Endpoint(a.environment, a.loopback_port), pause_s=a.pause_s)
        with SegmentStore(a.data_dir, environment=a.environment, config={"series": [a.series]}) as store:
            capture(store, client, a.series, quiet)
    except (RequestRefused, RequestFailed, PaginationError, StoreFailed, ValueError) as e:
        print(f"取证中止：{e}", file=sys.stderr)
        return 1
    print(f"已取证：候选刻钟 {len(quiet)} 个，对照 {len(controls(quiet))} 个")  # 是否挂牌由复算工具判定，此处不报
    return 0


class _Paced(ReadClient):
    def __init__(self, endpoint: Endpoint, pause_s: float):
        super().__init__(endpoint)
        self._pause_s = pause_s

    def get(self, path: str, params: dict | None = None):
        time.sleep(self._pause_s)
        return super().get(path, params)


if __name__ == "__main__":
    sys.exit(main())
