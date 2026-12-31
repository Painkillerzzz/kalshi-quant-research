"""结算指数历史回补：python -m kqr.external.cfbench_history --environment prod --key-dir <目录> 加以下之一

  --probe                                  探测覆盖范围与点的间隔，不写数据，不显示数值
  --from <整点> --to <整点> --data-dir <目录>   逐小时抓取，原文留存；已取得的小时不重取，可随时中断后重跑
另有离线的 --report <目录> [--live <前向录制目录>]，不需要密钥，输出不含数值。

回补没有当时可读的证据，一律标为 V3：只供事后复算与探索，不得当作实时可见。它可能是修订后的值，因此与前向录制分目录存放。
"""

import argparse
import json
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from kqr.core.canonical import loads, utc_ns
from kqr.external.cfbench import HISTORY_PATH, INDEX, IndexClient, _claim, quote
from kqr.external.cfbench_report import read as read_live
from kqr.ingest.auth import inside_repository, load_signer
from kqr.ingest.rest import Endpoint, RequestFailed, RequestRefused
from kqr.ingest.segments import SegmentReader, SegmentStore, StoreFailed
from kqr.standard.continuity import whole

HOUR, DAY = 3600, 86_400
SETTLE_S = HOUR  # 官方说明：数据至多在该时段结束一小时后齐全
MAX_BACK_DAYS = 4096
MAX_CONSECUTIVE_FAILURES = 5
CONFIG = {"cfbench_history": {"index_id": INDEX, "timespan": "HOUR"}}


def now_s() -> int:
    return int(time.time())


def iso(s: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(s))


def points(text: str, start_s: int) -> tuple[list[tuple[int, str]], int, dict[str, int]]:
    """一小时响应里的 (按源时间升序的 (毫秒, 数值原文), 读不出的条数, 附加字段计数)。

    同一毫秒的多个值全部给出，不合并。整页不可用时抛 ValueError：结构不符、为空，或含有所问时段以外的点。
    """
    try:
        rows = loads(text)["data"]["payload"]
    except (KeyError, TypeError) as e:
        raise ValueError("响应结构不符") from e
    if not isinstance(rows, list):
        raise ValueError("响应结构不符")
    if not rows:
        raise ValueError("没有数据")
    out, unreadable, extra = [], 0, Counter()
    for row in rows:
        try:
            at, value = row["time"], quote(row["value"])
            if not whole(at):
                raise ValueError("源时间不合格")
        except (KeyError, TypeError, ValueError):
            unreadable += 1
            continue
        if not start_s * 1000 <= at < (start_s + HOUR) * 1000:
            raise ValueError("含有所问时段以外的点")
        extra.update(set(row) - {"time", "value"})
        out.append((at, value))
    if not out:
        raise ValueError("没有可读的点")
    return sorted(out, key=lambda p: p[0]), unreadable, dict(extra)


@dataclass(frozen=True)
class Page:
    start_s: int  # 所问时段 [start_s, start_s + 一小时)
    raw_sha256: str
    backfilled_at_ns: int
    points: list[tuple[int, str]] | None  # 空表示抓取过但整页不可用，原因见 problem
    unreadable: int = 0
    extra: dict | None = None
    problem: str | None = None


def _page(record: dict) -> Page:
    start = record["period_start_s"]
    head = (start, record["raw_sha256"], record["backfilled_at_ns"])
    try:
        return Page(*head, *points(record["raw"], start))
    except ValueError as e:
        return Page(*head, None, problem=str(e))


def read(root: Path) -> Iterator[Page]:
    """按时段升序，每小时一页。没有出现的小时就是没有抓取。同一小时抓过多次时取首个可用的，都不可用则取最后一次。"""
    source, where = SegmentReader(root), {}
    for name in source.segments:
        for r in source.segment(name):
            if r["kind"] == "rest_page" and r["path"] == HISTORY_PATH:
                where.setdefault(r["period_start_s"], []).append((name, r["ingest_seq"]))
    for start in sorted(where):
        for name, seq in where[start]:
            page = next(_page(r) for r in source.segment(name) if r.get("ingest_seq") == seq)
            if page.points is not None:
                break
        yield page


def backfill(store: SegmentStore, client: IndexClient, start_s: int, end_s: int, *, pause_s: float, out: Callable[[str], None]) -> list[int]:
    """抓取 [start_s, end_s) 内尚未取得的各小时，返回未能取得的小时。每小时封段并记检查点，中断后重跑只补缺的。"""
    failed, streak = [], 0
    for hour in range(start_s, end_s, HOUR):
        key = f"cfbench_history/{INDEX}/{hour}"
        if store.checkpoint(key):
            continue
        try:
            r = client.history(INDEX, hour)
        except RequestFailed as e:
            problem = f"请求失败（{e.status or '无响应'}）"
            if e.status in (401, 403):
                raise
            store.append({"kind": "rest_event", "source": "kalshi_rest", "path": HISTORY_PATH, "event": "history_failed", "period_start_s": hour, "reason": problem, "received_at_ns": client.clock()})
            store.seal()
        else:
            record = store.append({"kind": "rest_page", "source": "kalshi_rest", "path": r.path, "params": r.params, "period_start_s": hour, "requested_at_ns": r.requested_at_ns, "received_at_ns": r.received_at_ns,
                                   "backfilled_at_ns": r.received_at_ns, "visibility_tier": "V3", "raw": r.text})  # fmt: skip
            page = _page(record)
            problem = page.problem
            store.seal(None if problem else {key: {"points": len(page.points), "raw_sha256": page.raw_sha256}})
        if problem:
            failed.append(hour)
            streak += 1
            out(f"{iso(hour)}：{problem}")
            if streak >= MAX_CONSECUTIVE_FAILURES:
                out(f"连续 {streak} 小时未能取得，停止")
                break
        else:
            streak = 0
        time.sleep(pause_s)
    return failed


def _spacing(times: list[int]) -> Counter:
    return Counter(str(b - a) for a, b in zip(times, times[1:]))


def probe(client: IndexClient, *, pause_s: float) -> dict:
    """取一个样本小时说明点的时间规律，再二分最早有数据的日期（假定从某日起连续可得）。"""

    def available(day: int) -> bool:
        time.sleep(pause_s)
        try:
            points(client.history(INDEX, day * DAY).text, day * DAY)
        except RequestFailed as e:
            if e.status not in (400, 404):
                raise
            return False
        except ValueError:
            return False
        return True

    hour = now_s() // HOUR * HOUR - 2 * DAY
    text = client.history(INDEX, hour).text
    got, unreadable, extra = points(text, hour)
    times = [t for t, _ in got]
    sample = {
        "hour": iso(hour), "points": len(got), "unreadable": unreadable, "extra_fields": extra, "bytes": len(text.encode()),
        "first_offset_ms": times[0] - hour * 1000, "last_offset_ms": times[-1] - hour * 1000,
        "spacing_ms": dict(_spacing(times).most_common(5)), "decimals": dict(Counter(str(len(v.partition(".")[2])) for _, v in got)),
    }  # fmt: skip
    today = now_s() // DAY
    good, back = today - 2, 4
    while back <= MAX_BACK_DAYS and available(today - back):
        good, back = today - back, back * 2
    bad = today - back
    if back <= MAX_BACK_DAYS:
        while good - bad > 1:
            middle = (good + bad) // 2
            good, bad = (middle, bad) if available(middle) else (good, middle)
    return {"sample": sample, "earliest_day": iso(good * DAY)[:10], "earliest_day_is_limit_of_search": back > MAX_BACK_DAYS}


def report(root: Path, live: Path | None = None) -> dict:
    """逐小时读取，内存不随天数增长；只有前向录制的值整体留在内存。"""
    forward = {}
    if live:
        for kind, x in read_live(live):
            if kind == "tick":
                forward.setdefault(x.source_ms, set()).add(Fraction(x.value))
    fetched, empty, unusable = [], [], {}
    n = Counter(points=0, unreadable=0, conflicts=0, seconds_without_whole_second_point=0)
    spacing, decimals, extra, compared = Counter(), Counter(), Counter(), Counter(compared=0, equal=0, different=0, absent_from_history=0)
    for page in read(root):
        fetched.append(page.start_s)
        if page.points is None:
            if page.problem == "没有数据":
                empty.append(page.start_s)
            else:
                unusable[iso(page.start_s)] = page.problem
            continue
        values = {}
        for at, value in page.points:
            values.setdefault(at, set()).add(Fraction(value))
            decimals[str(len(value.partition(".")[2]))] += 1
        n.update(points=len(page.points), unreadable=page.unreadable, conflicts=sum(len(v) > 1 for v in values.values()),
                 seconds_without_whole_second_point=sum((page.start_s + s) * 1000 not in values for s in range(HOUR)))  # fmt: skip
        spacing += _spacing(sorted(values))
        extra.update(page.extra)
        for at in [t for t in forward if page.start_s * 1000 <= t < (page.start_s + HOUR) * 1000]:
            compared["compared"] += 1
            compared["absent_from_history" if at not in values else "equal" if values[at] == forward[at] else "different"] += 1
    whole_range = range(fetched[0], fetched[-1] + 1, HOUR) if fetched else []
    out = {
        "first_hour": iso(fetched[0]) if fetched else None, "last_hour": iso(fetched[-1]) if fetched else None, "hours": len(fetched) - len(empty) - len(unusable),
        "hours_without_data": empty, "hours_unusable": unusable, "hours_not_fetched": sorted(set(whole_range) - set(fetched)), **n,
        "spacing_ms": dict(spacing.most_common(10)), "decimals": dict(sorted(decimals.items())), "extra_fields": dict(sorted(extra.items())),
    }  # fmt: skip
    return out | ({"live": dict(compared)} if live else {})


def _range(first: str | None, last: str | None) -> tuple[int, int]:
    if not first or not last:
        raise RequestRefused("回补须给出 --from 与 --to")
    start, end = (utc_ns(x) // 10**9 for x in (first, last))
    if start % HOUR or end % HOUR or start >= end:
        raise RequestRefused("--from 与 --to 须为整点，且前者早于后者")
    return start, end


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="结算指数的只读历史回补")
    p.add_argument("--environment", choices=["prod", "demo", "synthetic"])
    p.add_argument("--key-dir", type=Path)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--from", dest="first", help="起始整点，带时区，例如 2030-01-01T00:00:00Z")
    p.add_argument("--to", dest="last", help="结束整点，不含")
    p.add_argument("--pause-s", type=float, default=1.0, help="两次请求之间的间隔")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--report", type=Path)
    p.add_argument("--live", type=Path, help="与 --report 同用：前向录制目录，核对历史值是否被修订")
    p.add_argument("--loopback-port", type=int, help="仅用于 synthetic")
    a = p.parse_args(argv)
    try:
        if a.report:
            print(json.dumps(report(a.report, a.live), ensure_ascii=False, indent=1))
            return 0
        if not a.environment or not a.key_dir or not a.probe and not a.data_dir:
            raise RequestRefused("须给出 --environment、--key-dir，以及 --probe 或 --data-dir")
        if a.data_dir and inside_repository(a.data_dir):
            raise RequestRefused("数据目录位于代码仓库内，请移到仓库之外")
        start, end = (0, 0) if a.probe else _range(a.first, a.last)
        client = IndexClient(Endpoint(a.environment, a.loopback_port), load_signer(a.key_dir), timeout_s=60.0, max_attempts=4)
        client.require_read_only()
        if a.probe:
            print(json.dumps(probe(client, pause_s=a.pause_s), ensure_ascii=False, indent=1))
            return 0
        ready = (now_s() - SETTLE_S) // HOUR * HOUR
        if end > ready:
            print(f"{iso(ready)} 起的数据可能尚未齐全，本次不取", file=sys.stderr)
        with SegmentStore(a.data_dir, environment=a.environment, config=CONFIG) as store:
            _claim(store, CONFIG)
            failed = backfill(store, client, start, min(end, ready), pause_s=a.pause_s, out=lambda s: print(s, file=sys.stderr))
        print(f"完成，未能取得 {len(failed)} 小时")
        return 1 if failed else 0
    except (RequestRefused, RequestFailed, StoreFailed, ValueError, RuntimeError, OSError) as e:
        print(f"回补中止：{type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
