"""混合负载全流程基准：python tools/bench_pipeline.py --deltas 300000

合成一整天。各路录制观测同一组市场事件，连接时刻、延迟与丢失各自不同；另有逐笔、快照核对、REST 抽检、目录、天气、
三次崩溃留下的损坏段，以及注入的重复与冲突。后半天边录制边全量备份。随后测重建、备份、恢复与停采告警。

期望值由生成时的台账独立算出，只看最终可读的记录，与重建结果逐市场、逐小时、逐区间比较，不调用被测代码。
输出耗时、峰值内存、读写字节与停顿分位数；只核对正确性，不对任何耗时设门槛。
"""

import argparse
import asyncio
import contextlib
import heapq
import itertools
import json
import logging
import lzma
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from helpers import market  # noqa: E402
from websockets.asyncio.server import serve  # noqa: E402

from kqr.build import build  # noqa: E402
from kqr.core.canonical import digest, sha256  # noqa: E402
from kqr.external import gfs, weather  # noqa: E402
from kqr.external.capture import register_plan  # noqa: E402
from kqr.ingest.backup import backup, restore  # noqa: E402
from kqr.ingest.live import Compactor  # noqa: E402
from kqr.ingest.segments import SegmentReader, SegmentStore  # noqa: E402
from kqr.ingest.ws import record_all  # noqa: E402
from kqr.standard.continuity import Continuity, rebuild  # noqa: E402
from kqr.standard.quality import quality_report  # noqa: E402

S, MIN, HOUR, DAY = 10**9, 60, 3600, 86400
T0 = 1893456000  # 2030-01-01T00:00:00Z
CRASHES = (6 * HOUR + 7, 12 * HOUR + 43, 17 * HOUR + 2)  # 第二次打断目录采集，第三次打断天气批次
WEATHER = [f"SYN-W{n:02}" for n in range(12)]
CONFIG = {"hours": [6, 12, 18, 24], "fields": [["TMP", "2 m above ground"], ["TMAX", "2 m above ground"]], "stations": ["KNYC", "KMDW"], "climate_locations": ["NYC"]}
TOLERANCE = 2 * S  # REST 抽检的容差，见数据合同

# (首次时刻, 市场, 其后各次的 (时刻, 内容是否相同))。写在第二路，都不改变深度
RESENDS = [
    (3 * HOUR - 5, "SYN-W03", [(3 * HOUR + 5, True)]),  # 跨小时
    (4 * HOUR + 5, "SYN-OUT", [(4 * HOUR + 6, True), (4 * HOUR + 7, False)]),  # 计划外市场
    (4 * HOUR + 15, None, [(4 * HOUR + 16, True)]),  # 没有市场名
    (4 * HOUR + 25, "", [(4 * HOUR + 26, True)]),  # 空市场名
    (6 * HOUR - 100, "SYN-W03", [(6 * HOUR + 3, True)]),  # 第二份落在损坏段：只余一份，不算重复
    (12 * HOUR - 100, "SYN-W03", [(12 * HOUR - 90, True), (12 * HOUR + 5, False)]),  # 不同的一份落在损坏段：只余重复
    (17 * HOUR + 1.2, "SYN-W03", [(17 * HOUR + 1.4, True)]),  # 整组落在损坏段
]


def ns(t: float) -> int:
    return int((T0 + t) * S)


def iso(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(T0 + t))


# ---- 负载 ----


def tape(markets: list[str], start: float, end: float, rate: float):
    """市场上真实发生的事：(时刻, 市场, 深度变化, [(trade_id, 毫秒)])。各路观测的都是它。"""
    depth = dict.fromkeys(markets, 10)
    for i in range(int((end - start) * rate)):
        t, m = start + i / rate, markets[i % len(markets)]
        step = 1 if depth[m] <= 10 or i % 3 == 0 and depth[m] < 20 else -1
        depth[m] += step
        ms = T0 * 1000 + int(t * 1000)
        ids = [f"{markets[0]}-{i}"] if i % 5 == 0 else []
        yield t, m, step, ids + [f"{x}-twin" for x in ids if i % 35 == 0], ms  # 同价同量同毫秒的另一笔


def lane(name: str, sessions: list[tuple], events, delay: float, check_every: float, fault_every: int = 0):
    """一路录制：(相对秒, 记录, 台账条目)。sessions 为 (开始, 结束, 市场)，结束恰为崩溃时刻的没有关闭记录。fault_every 非零时注入故障。"""
    events, depth, k, j, group = iter(events), {}, 0, 0, 0
    held = next(events, None)
    resends = [x for g, (t0, m, later) in enumerate(RESENDS) for x in ((t0, g, "first", m), *((t, g, same, m) for t, same in later))] if fault_every else []
    resends.sort(key=lambda x: x[0])
    sent = {}
    for start, end, markets in sessions:
        conn = f"{name}-{start}"
        seq = {1: 0, 2: 0, 3: 0}

        def rec(kind, c=conn, **kw):
            return {"kind": kind, "source": "kalshi_ws", "connection_instance_id": c, **kw}

        def frame(kind, sid, body, *, n=None, seq=seq):
            if n is None:
                seq[sid] += 1
            return rec("ws_frame", raw=json.dumps({"type": kind, "sid": sid, "seq": n or seq[sid], "msg": body}, separators=(",", ":")))

        def book(kind, m=None, name=name, c=conn):
            return "book", name, c, kind, m

        def snapshots(t):
            for m in markets:
                yield t, frame("orderbook_snapshot", 1, {"market_ticker": m, "yes_dollars_fp": [["0.4000", f"{depth.get(m, 10)}.00"]]}), [book("snap", m)]

        def due(until):
            """到期的指定重送。第一份取新序号，其后各份沿用。"""
            while resends and resends[0][0] < until:
                t, g, how, m = resends.pop(0)
                named = {} if m is None else {"market_ticker": m}
                if how == "first":
                    kind, sid = ("orderbook_delta", 1) if m in markets else ("ticker", 3)
                    body = {**named, "price_dollars": "0.4000", "delta_fp": "0.00", "side": "yes", "ts_ms": T0 * 1000 + int(t * 1000)}
                    x = frame(kind, sid, body)
                    sent[g] = kind, sid, seq[sid], body
                    yield t, x, [("copy", f"r{g}", m, x["raw"]), *([book("delta")] if sid == 1 else [])]
                else:
                    kind, sid, n, body = sent[g]
                    x = frame(kind, sid, body if how else {**body, "delta_fp": "7.00"}, n=n)
                    yield t, x, [("copy", f"r{g}", m, x["raw"])]

        while held and held[0] + delay < start + 0.5:
            depth[held[1]] = depth.get(held[1], 10) + held[2]
            held = next(events, None)
        yield start, rec("ws_open", subscription={"market_tickers": markets}, subscription_id=name), []
        yield start, rec("ws_frame", raw='{"type":"subscribed","msg":{"channel":"orderbook_delta","sid":1}}'), []
        yield from snapshots(start + 0.5)
        checked = start
        while held and held[0] + delay < end - 1:
            (at, m, step, trades, ms), t = held, held[0] + delay
            held = next(events, None)
            yield from due(t)
            if t - checked >= check_every:
                checked = t
                yield t, rec("ws_event", event="snapshot_check", markets=markets, command_id=k), []
                yield from snapshots(t)
            k += 1
            depth[m] = depth.get(m, 10) + step
            body = {"market_ticker": m, "price_dollars": "0.4000", "delta_fp": f"{step}.00", "side": "yes", "ts_ms": ms}
            fault = next((f for f, every in (("same", fault_every), ("other", fault_every * 7 // 5), ("lost", fault_every * 2 + 1)) if fault_every and k % every == 0), None)
            x = frame("orderbook_delta", 1, body)
            if fault == "lost":
                yield t, None, [book("break")]
            elif fault:
                group += 1
                y = x if fault == "same" else frame("orderbook_delta", 1, {**body, "delta_fp": "7.00"}, n=seq[1])
                yield t, x, [("copy", f"f{group}", m, x["raw"]), book("delta" if fault == "same" else "break")]
                yield t, y, [("copy", f"f{group}", m, y["raw"])]
            else:
                yield t, x, [book("delta")]
            for trade in trades:
                j += 1
                count = "9.00" if fault_every and j % 50 == 3 else "1.00"  # 两路同 ID 而内容不同
                x = frame("trade", 2, {"trade_id": trade, "market_ticker": m, "yes_price_dollars": "0.4000", "count_fp": count, "taker_outcome_side": "yes", "ts_ms": ms})
                if not (fault_every and j % 40 == 7):  # 只有这一路漏收
                    yield t, x, [("trade", trade, m, int(count[0]) * 100, ms)]
        yield from due(end - 0.55)
        if end not in CRASHES:
            yield end - 0.5, rec("ws_close", reason="closed_1001"), []


def cut(start: int, end: int, every: int, offset: int) -> list[tuple[int, int]]:
    edges = sorted({start, end, *(c for c in CRASHES if start < c < end), *range(start + offset, end, every)})
    return list(zip(edges, edges[1:]))


def spots(events):
    """REST 反映同一组事件在收到前 50 毫秒的状态；每 97 次有一次给出错误的簿。"""
    depth, held = dict.fromkeys(WEATHER, 10), next(events, None)
    for i, t in enumerate(sorted([*range(30, DAY, MIN), *(c + 1.5 for c in CRASHES)])):  # 崩溃刚过时抽检，容差窗与损坏段相交
        while held and held[0] <= t - 0.05:
            depth[held[1]] += held[2]
            held = next(events, None)
        m, wrong = WEATHER[i % 12], i % 97 == 96
        yield t, {"kind": "rest_page", "source": "kalshi_rest", "path": f"/markets/{m}/orderbook", "params": {}, "requested_at_ns": ns(t) - S // 10,
                  "raw": json.dumps({"orderbook_fp": {"yes_dollars": [["0.4000", "99.00" if wrong else f"{depth[m]}.00"]], "no_dollars": []}})}, [("spot", m, wrong)]  # fmt: skip


def catalog():
    for hour in range(24):
        for series in ("SYNA", "SYNB"):
            run = {"run_id": f"{series}-{hour}", "series": series}
            settled = {"market_settled_ts": "2029-12-01T00:00:00Z"}
            pages = [("/historical/cutoff", settled, {})]
            for side in ("/markets", "/historical/markets"):
                for k in range(5):
                    rows = [market(f"{series}{side[1]}-{k}-{n}") for n in range(200)]
                    pages.append((side, {"markets": rows, "cursor": f"{k + 1}" if k < 4 else ""}, {"series_ticker": series, "limit": 200, **({"cursor": str(k)} if k else {})}))
            for n, (path, body, params) in enumerate([*pages, pages[0]]):
                t = hour * HOUR + (40 if series == "SYNA" else 50) + n / 2
                yield t, {"kind": "rest_page", "source": "kalshi_rest", "path": path, "params": params, "raw": json.dumps(body), **run}, [("page", run["run_id"], len(pages) + 1)]


def _text(path, body):
    return {"kind": "external_text", "source": "nws", "path": path, "retrieval_mode": "forward", "issued_at": None, "backfilled_at_ns": None, "raw": json.dumps(body)}


def observations():
    for n, t in enumerate(range(20, DAY, 5 * MIN)):
        for s in CONFIG["stations"]:
            value = None if n % 10 == 0 else 5 + t // HOUR / 10
            yield t, _text(weather.STATION_PATH.format(s), {"properties": {"timestamp": iso(t // HOUR * HOUR - 9 * MIN), "station": f"https://x/stations/{s}", "temperature": {"unitCode": "wmoUnit:degC", "value": value}}}), [("obs", s, value is not None)]


def listings():
    for t in range(25, DAY, 15 * MIN):
        yield t, _text(weather.LISTING_PATH.format("NYC"), {"@graph": []}), [("listing",)]


def batches(size: int):
    """报文内容各不相同，避免摘要去重低估对象数量。"""
    fields = [tuple(f) for f in CONFIG["fields"]]
    for run in gfs.runs(ns(0), ns(DAY)):
        t = gfs.run_ns(run) // S - T0 + 5 * HOUR + 1
        indexes = {h: "".join(f"{i + 1}:{i * size}:d={run}:{v}:{lev}:{h} hour fcst:\n" for i, (v, lev) in enumerate([*fields, ("END", "surface")])) for h in CONFIG["hours"]}
        plan = gfs.plan("synthetic", run, CONFIG["hours"], fields, indexes)
        yield t, (plan, [(i, b"GRIB\0\0\0\x02" + size.to_bytes(8, "big") + f"{run}{i.name}".encode().ljust(size - 20, b"\0") + b"7777") for i in plan.inputs]), []


class LiveBackups:
    """录制期间不断做全量备份：一次结束即开始下一次。"""

    def __init__(self, work: Path):
        self.work, self.running, self.results = work, None, []

    def poll(self) -> None:
        if self.running and self.running.poll() is not None:
            self._collect()
        if self.running is None:
            self.running = subprocess.Popen(command("backup_live", self.work), stdout=subprocess.PIPE, text=True)

    def _collect(self) -> None:
        out, _ = self.running.communicate()
        self.results.append({"code": self.running.returncode, **(json.loads(out) if self.running.returncode == 0 else {})})
        self.running = None

    def finish(self) -> list[dict]:
        if self.running:
            self._collect()
        return self.results


def quantiles(values: list[float]) -> dict:
    v = sorted(values)
    return {"n": len(v), "p50_ms": round(v[len(v) // 2] * 1000, 3), "p99_ms": round(v[len(v) * 99 // 100] * 1000, 3), "max_ms": round(v[-1] * 1000, 3)}


class Metered(SegmentStore):
    """照原样写入，另记每次真正发布的段（含清单登记、关闭时隐式的封段，不含空封）与每条真正写入的记录。"""

    def __init__(self, *a, published: list, written: list, **kw):
        self._published, self._written = published, written
        super().__init__(*a, **kw)

    def _promote(self, *a, **kw):
        name = super()._promote(*a, **kw)
        self._published.append((name, time.monotonic()))
        return name

    def append(self, *a, **kw):
        out = super().append(*a, **kw)
        self._written[0] += 1
        return out


def written_bytes(root: Path) -> int:
    total = 0
    for d in ("sealed", "damaged", "blobs"):
        for p in (root / d).iterdir():
            with contextlib.suppress(FileNotFoundError):  # 压缩可能恰好换下原文
                total += p.stat().st_size
    return total


def generate(root: Path, deltas: int, blob_bytes: int, *, check_every: float = MIN, fault_every: int = 5000, live: LiveBackups | None = None, chores=lambda: None) -> dict:
    """写出一整天，并返回计划、期望值与写入端的停顿。"""
    rate = deltas / DAY / 3
    quarters = [(q * 15 * MIN, (q + 1) * 15 * MIN, [f"SYN-B{q:02}-{k}" for k in "ab"]) for q in range(96)]
    btc = [(a, b, ms) for start, end, ms in quarters for a, b in cut(start, end, 10 * MIN, 5 * MIN)]
    truth = lambda: tape(WEATHER, 0, DAY, rate)  # noqa: E731
    streams = [
        lane("weather-a", [(a, b, WEATHER) for a, b in cut(0, DAY, 10 * MIN, 10 * MIN)], truth(), 0.02, check_every),
        lane("weather-b", [(a, b, WEATHER) for a, b in cut(0, DAY, 10 * MIN, 5 * MIN)], truth(), 0.2, check_every, fault_every),
        lane("btc", btc, (e for a, b, ms in quarters for e in tape(ms, a, b, rate)), 0.02, check_every),
        spots(truth()), catalog(), observations(), listings(), batches(blob_bytes), [(c - 0.001, "crash", []) for c in CRASHES],
    ]  # fmt: skip
    now, last = [0], float("-inf")
    published, written = [], [0]
    opened = lambda: Metered(root, environment="synthetic", clock=lambda: now[0], published=published, written=written)  # noqa: E731
    store, ledger = opened(), Ledger()
    pauses, records, segment = {False: [], True: []}, {False: 0, True: 0}, 0
    started = time.perf_counter()

    def seal():
        nonlocal segment
        store.seal()
        ledger.sealed()
        segment = 0

    for t, rec, entries in heapq.merge(*streams, key=lambda x: x[0]):
        if t < last:
            raise AssertionError(f"混合流时间倒退：{last} → {t}")
        last, now[0] = t, ns(t)
        busy = live is not None and t >= DAY / 2
        if busy and segment % 100 == 0:
            live.poll()
            chores()
        if rec is None:
            ledger.add(now[0], entries, stored=False)  # 这一帧没有收到，写入端没有动作
            continue
        began, before = time.perf_counter(), written[0]
        if rec == "crash":  # 进程被杀，未封段中部损坏
            store.flush()
            path = store._path
            for x in (store._file, store.db, store._lock):
                x.close()
            lines = path.read_bytes().split(b"\n")
            if len(lines) < 5:
                raise AssertionError("崩溃时未封段太短，构造不出中部损坏")
            lines[len(lines) // 2] = b"\0" * 64
            path.write_bytes(b"\n".join(lines))
            store, segment = opened(), 0
            ledger.damaged()
        elif isinstance(rec, tuple):
            plan, objects = rec
            seal()
            register_plan(store, plan)
            for n, (item, data) in enumerate(objects):
                if n == 3:
                    seal()  # 第三次崩溃因此只损失该批次的一部分
                store.append({"kind": "external_object", "source": plan.source, "plan_id": plan.plan_id, **item.as_dict(), "retrieval_mode": "forward", "blob_sha256": store.put_blob(data),
                              "size_bytes": len(data), "format_ok": True, "declared_size_bytes": len(data), "served_range": list(item.byte_range), "object_size_bytes": 10**9, "last_modified_ns": None,
                              "object_version": None, "etag": f'"{plan.run_id}"', "received_at_ns": now[0], "backfilled_at_ns": None, "processed_at_ns": now[0]})  # fmt: skip
                ledger.add(now[0], [("object", plan.run_id, len(objects))])
                segment += 1
        else:
            store.append({**rec, "received_at_ns": now[0]})
            ledger.add(now[0], entries)
            segment += 1
            if rec["kind"] == "ws_close" or segment >= 50_000:
                seal()
        pauses[busy].append(time.perf_counter() - began)
        records[busy] += written[0] - before
    store.close()
    wall = time.perf_counter() - started
    ledger.sealed()
    markets = {m: [[ns(0), ns(DAY)]] for m in WEATHER} | {m: [[ns(a), ns(b)]] for a, b, ms in quarters for m in ms}
    plan = {"start_ns": ns(0), "end_ns": ns(DAY), "markets": markets, "weather": {"environment": "synthetic", "config": CONFIG}}
    # n 是写入端动作数：一次动作可能写一条、写一整批对象，或只是崩溃重开。吞吐只按真正写入的记录计，分别除以动作耗时与端到端墙钟
    writer = {("with_backup" if k else "alone"): {**quantiles(v), "records": records[k], "busy_s": round(sum(v), 2), "records_per_busy_s": int(records[k] / sum(v))} for k, v in pauses.items() if v}
    writer |= {"records_written": written[0], "wall_s": round(wall, 2), "records_per_wall_s": int(written[0] / wall)}
    return {"plan": plan, "expected": ledger.expected(plan), "faults": ledger.faults(), "records": store._seq, "writer": writer, "published": published,
            "bytes": written_bytes(root)}  # fmt: skip


# ---- 独立期望 ----


class Ledger:
    """生成时逐条登记，按最终可读的记录计算期望。损坏段整段不可读。"""

    def __init__(self):
        self.current, self.kept, self.lost, self.windows, self.open_window = [], [], [], [], None
        self.first = self.last = None

    def add(self, at: int, entries: list, stored: bool = True) -> None:
        if stored:
            if self.open_window is not None and at > self.open_window[1]:  # 损坏段之后第一条可读记录
                self.windows.append((self.open_window[0], at))
                self.open_window = None
            self.first, self.last = self.first or at, at
        self.current += [(at, *e) for e in entries]

    def sealed(self) -> None:
        self.kept += self.current
        self.current, self.first = [], None

    def damaged(self) -> None:
        self.lost += self.current
        self.open_window = self.first, self.last
        self.current, self.first = [], None

    def _anomalies(self, rows: list) -> dict:
        groups, out = {}, {}
        for at, kind, *e in rows:
            if kind == "copy":
                groups.setdefault(e[0], []).append((at, e[1] or "", e[2]))
        for copies in groups.values():
            same = len({raw for *_, raw in copies}) == 1
            for at, m, _ in copies[1:] if same else copies if len(copies) > 1 else []:
                out.setdefault(m, {}).setdefault(str(at // (HOUR * S) * HOUR * S), [0, 0])[not same] += 1
        return out

    def faults(self) -> dict:
        """注入、随损坏段隔离、最终可判定的 [重复, 冲突] 帧数。"""
        total = lambda rows: [sum(n[i] for hours in self._anomalies(rows).values() for n in hours.values()) for i in (0, 1)]  # noqa: E731
        made = sorted(self.kept + self.lost, key=lambda x: x[0])
        return {"injected": total(made), "copies_quarantined": sum(e[1] == "copy" for e in self.lost), "judgeable": total(self.kept)}

    def _lane_spans(self) -> dict:
        """市场 → {一路: [可信时段]}。自快照起，至断开前最后一帧、或漏帧与冲突之前的一帧为止。"""
        out, good, since = {}, {}, {}

        def stop(conn, lane):
            for m, start in since.pop(conn, {}).items():
                if start < good[conn]:
                    out.setdefault(m, {}).setdefault(lane, []).append((start, good[conn]))

        lanes = {}
        for at, kind, *e in self.kept:
            if kind != "book":
                continue
            lane, conn, what, m = e
            lanes[conn] = lane
            if what == "break":
                stop(conn, lane)
                continue
            good[conn] = at
            if what == "snap":
                since.setdefault(conn, {}).setdefault(m, at)
        for conn, lane in lanes.items():
            stop(conn, lane)
        return out

    def expected(self, plan: dict) -> dict:
        spans, trades, evidence = self._lane_spans(), {}, 0
        rest, pages, objects, obs = {m: [0, 0, 0] for m in plan["markets"]}, {}, {}, {s: [set(), set()] for s in CONFIG["stations"]}
        for at, kind, *e in self.kept:
            if kind == "trade":
                evidence += 1
                trades.setdefault(e[0], []).append(tuple(e[1:]))
            elif kind == "spot":
                a, b = at - S // 10 - TOLERANCE, at + TOLERANCE
                sure = not any(x <= b and y > a for x, y in self.windows) and any(x <= a and y > b for rows in spans.get(e[0], {}).values() for x, y in rows)
                rest[e[0]][(1 if e[1] else 0) if sure else 2] += 1
            elif kind == "page":
                pages.setdefault(e[0], [0, e[1]])[0] += 1
            elif kind == "object":
                objects.setdefault(e[0], [0, e[1]])[0] += 1
            elif kind == "obs":
                slot = at // (5 * MIN * S)
                obs[e[0]][0].add(slot)
                if e[1]:
                    obs[e[0]][1].add(slot)
        facts = {
            k: {"ticker": v[0][0], "yes_price_e4": 4000, "count_e2": v[0][1], "taker_outcome_side": "yes", "is_block_trade": False, "trade_time_ms": v[0][2]}
            for k, v in trades.items() if len(set(v)) == 1
        }  # fmt: skip
        valid = {}
        for m, opened in plan["markets"].items():
            rows = _union(x for lane in spans.get(m, {}).values() for x in lane)
            for a, b in self.windows:
                rows = [p for x, y in rows for p in ((x, min(y, a)), (max(x, b), y)) if p[0] < p[1]]
            valid[m] = [[max(x, a), min(y, b)] for a, b in opened for x, y in rows if max(x, a) < min(y, b)]
        return {
            "trades_sha256": digest([[["kalshi", "synthetic", k], v] for k, v in sorted(facts.items())]), "trades": len(facts), "trade_evidence": evidence,
            "trade_conflicts": sum(len(v) for v in trades.values() if len(set(v)) > 1), "rejected": 0, "unknown_gap_ns": 0, "damaged": len(self.windows),
            "anomalies": self._anomalies(self.kept), "valid": valid, "rest": rest,
            "catalog": {k: n == whole for k, (n, whole) in pages.items()},
            "batches": {run: "absent" if run not in objects else "usable" if objects[run][0] == objects[run][1] else "incomplete" for run in gfs.runs(ns(0), ns(DAY))},
            "observations": {s: [len(a), len(b)] for s, (a, b) in obs.items()},
        }  # fmt: skip


def _union(spans) -> list[tuple[int, int]]:
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1] = out[-1][0], max(b, out[-1][1])
        else:
            out.append((a, b))
    return out


def observed(r: dict) -> dict:
    """把重建结果整理成与期望相同的形状。"""
    q = r["quality"]
    anomalies = {m: v["frame_anomalies"] for m, v in q["markets"].items()} | q["other_frame_anomalies"]
    return {
        "trades_sha256": r["tables_sha256"]["trades"], "trades": r["counts"]["trades"], "trade_evidence": r["counts"]["trade_evidence"], "trade_conflicts": r["counts"]["trade_conflicts"],
        "rejected": len(r["rejected_records"]), "unknown_gap_ns": q["total"]["unknown_gap_ns"], "damaged": len(r["damaged"]),
        "anomalies": {m: {str(x["hour_ns"]): [x["duplicates"], x["conflicts"]] for x in rows} for m, rows in anomalies.items() if rows},
        "valid": {m: [list(x) for x in _union((s["start_ns"], s["end_ns"]) for s in v["intervals"] if s["state"] == "valid")] for m, v in q["markets"].items()},
        "rest": {m: [v["snapshot_checks"]["rest"][k] for k in ("agreed", "differed", "incomparable")] for m, v in q["markets"].items()},
        "catalog": {k: v["chain_complete"] for k, v in r["catalog_runs"].items()},
        "batches": {b["batch"][-1]: b["status"] for b in r["external"]["batches"]},
        "observations": {o["station"]: [o["answered"], o["with_temperature"]] for o in r["external"]["observations"]},
    }  # fmt: skip


def mismatches(expected: dict, actual: dict) -> list[str]:
    """逐项比较，字典逐键列出，不只比总数。"""
    out = []
    for k in expected.keys() | actual.keys():
        a, b = expected.get(k), actual.get(k)
        if isinstance(a, dict) and isinstance(b, dict):
            out += [f"{k}/{x}: 期望 {str(a.get(x))[:120]}，实得 {str(b.get(x))[:120]}" for x in a.keys() | b.keys() if a.get(x) != b.get(x)]
        elif a != b:
            out.append(f"{k}: 期望 {str(a)[:120]}，实得 {str(b)[:120]}")
    return sorted(out)


# ---- 备份边界 ----


def originals(root: Path) -> dict[str, tuple[Path, bytes]]:
    """{段名: (文件, 原文)}。压缩段在此另写一遍还原规则，不用被测的读取代码；每份存放都按段名核对，两种并存时都查。"""
    out = {}
    for p in sorted((root / "sealed").iterdir()):
        name, data = p.name.partition(".")[0], p.read_bytes()
        if p.name.endswith(".jsonl.xz"):
            head, *lines = lzma.decompress(data).split(b"\n")
            assert head == b'{"encoding":"sealed-xz/1"}'
            empty = b'"raw_sha256":""}'
            data = b"\n".join(x.removesuffix(empty) + b'"raw_sha256":"%s"}' % sha256(json.loads(x)["raw"]).encode() if x.endswith(empty) else x for x in lines)
        elif data == b'{"kind":"header","format":"requires:sealed-xz/1"}\n':
            continue  # 供早期版本识别的标记，不是段
        assert sha256(data) == name, p.name
        out.setdefault(name, (p, data))
    return out


def boundary(root: Path, files: dict) -> dict:
    """以备份中最后一个段为界，由最终目录独立推出应有的成员：该段及之前的全部段、此前的损坏段，以及它们引用的对象。

    恰在边界之后产生的损坏段可有可无：备份列目录时它可能刚好出现。
    """
    order = sorted((json.loads(data.split(b"\n", 2)[1])["ingest_seq"], name, data) for name, (_, data) in originals(root).items())
    count = sum(k.startswith("sealed/") for k in files)
    chosen = [(f"sealed/{name}.jsonl", data) for _, name, data in order[:count]]
    following = json.loads(chosen[-1][1].splitlines()[-1])["ingest_seq"] + 1
    for p in (root / "damaged").iterdir():
        first = int(p.stem.rsplit("-", 1)[1])
        if first < following or first == following and f"damaged/{p.name}" in files:
            chosen.append((f"damaged/{p.name}", p.read_bytes()))
    out = {}
    for member, data in chosen:
        out[member] = sha256(data)
        for line in data.splitlines():
            if b'"blob_sha256"' in line:
                name = json.loads(line)["blob_sha256"]
                out[f"blobs/{name}"] = sha256((root / "blobs" / name).read_bytes())
    return out


def assemble(root: Path, target: Path, files: dict) -> None:
    """不经备份代码，直接由最终目录拼出同一边界的数据目录；清单由段文件重建。"""
    for d in ("open", "sealed", "adopted", "damaged", "blobs"):
        (target / d).mkdir(parents=True)
    stored = originals(root)
    for name in files:
        source = stored[name[7:-6]][0] if name.startswith("sealed/") else root / name
        shutil.copyfile(source, target / source.relative_to(root))  # 不用硬链接：与别处共享的文件会被数据目录拒绝
    SegmentStore(target, environment="synthetic").close()


# ---- 停采 ----


async def stop_while_recording(work: Path, stops: int, seconds: float) -> dict:
    """一路持续收增量，另有 stops 路先后被拒停采；同时频繁封段并反复备份。最后一次停采之后健康路继续录一段再结束。"""
    logging.getLogger("quiet").setLevel(logging.CRITICAL)
    refused, alerts, started = {}, {}, time.monotonic()
    done = asyncio.Event()

    async def good(ws):
        await ws.send(json.dumps({"type": "orderbook_snapshot", "sid": 1, "seq": 1, "msg": {"market_ticker": "GOOD", "yes_dollars_fp": [["0.4000", "1.00"]]}}))
        for n in range(2, 10**9):
            await ws.send(json.dumps({"type": "orderbook_delta", "sid": 1, "seq": n, "msg": {"market_ticker": "GOOD", "price_dollars": "0.4000", "delta_fp": "1.00", "side": "yes"}}))
            await asyncio.sleep(0.001)

    async def handler(ws):
        feeding = None
        try:
            async for text in ws:
                m = json.loads(text)
                channel = m["params"].get("channels", [""])[0]
                name = m["params"].get("market_tickers", [""])[0]
                if channel == "orderbook_delta" and name != "GOOD":
                    await asyncio.sleep(0.5 + seconds * int(name[3:]) / stops)
                    refused[name] = time.monotonic()
                    await ws.send(json.dumps({"id": m["id"], "type": "error", "msg": {"code": 9}}))
                elif channel == "orderbook_delta":
                    await ws.send(json.dumps({"id": m["id"], "type": "subscribed", "msg": {"channel": channel, "sid": 1}}))
                    feeding = asyncio.ensure_future(good(ws))
                elif channel:
                    await ws.send(json.dumps({"id": m["id"], "type": "subscribed", "msg": {"channel": channel, "sid": 2 + m["id"]}}))
        finally:
            if feeding:
                feeding.cancel()

    loop = asyncio.get_running_loop()

    def on_stop(name, error):
        alerts[name] = time.monotonic(), time.time_ns(), type(error).__name__
        if len(alerts) == stops:
            loop.call_soon_threadsafe(done.set)

    copies = LiveBackups(work)
    with SegmentStore(work / "d", environment="synthetic") as store:
        async with serve(handler, "127.0.0.1", 0, logger=logging.getLogger("quiet")) as srv:
            jobs = [("good", ["GOOD"]), *((f"BAD{n}", [f"BAD{n}"]) for n in range(stops))]
            task = asyncio.ensure_future(record_all(store, jobs, port=srv.sockets[0].getsockname()[1], on_stop=on_stop, records_per_segment=500, snapshot_interval_s=10**6))

            async def copying():
                while True:
                    if store.db.execute("SELECT 1 FROM raw_segments").fetchone():
                        copies.poll()
                    await asyncio.sleep(0.05)

            helper = asyncio.ensure_future(copying())
            await asyncio.wait_for(done.wait(), seconds + 60)
            await asyncio.sleep(1)
            for x in (task, helper):
                x.cancel()
            await asyncio.gather(task, helper, return_exceptions=True)
    results = copies.finish()
    rows = [r for r in SegmentReader(work / "d").records() if r["kind"] == "ws_frame" and '"GOOD"' in r["raw"]]
    seqs, times = [json.loads(r["raw"])["seq"] for r in rows], [r["received_at_ns"] for r in rows]
    after = sum(t > max(a[1] for a in alerts.values()) for t in times)
    q = quality_report(SegmentReader(work / "d").records, {"start_ns": times[0], "end_ns": times[-1], "markets": {"GOOD": [[times[0], times[-1]]]}})
    ok = {
        "全部停采均告警": len(alerts) == stops and {a[2] for a in alerts.values()} == {"CaptureStopped"},
        "停采后健康路继续落盘": after > 0,
        "健康路序号连续": seqs == list(range(1, len(seqs) + 1)),
        "健康路重建后全程有效": q["total"]["coverage_ppm"] == 1_000_000,
        "期间备份均成功": bool(results) and not any(r["code"] for r in results),
    }
    gaps = [(b - a) / S for a, b in zip(times, times[1:])]
    return {"checks": ok, "refusal_to_callback": quantiles([alerts[n][0] - refused[n] for n in alerts]), "healthy_gap": quantiles(gaps), "healthy_frames": len(rows), "frames_after_last_stop": after,
            "backups": len(results), "segments": len(SegmentReader(work / "d").segments), "seconds": round(time.monotonic() - started, 1)}  # fmt: skip


# ---- 各阶段 ----


def io() -> tuple[int, int]:
    """经系统调用读写的字节，含页缓存命中。"""
    rows = dict(x.split(": ") for x in Path("/proc/self/io").read_text().splitlines())
    return int(rows["rchar"]), int(rows["wchar"])


def peak_mib() -> int:
    """本进程自身的峰值。ru_maxrss 会带上启动它的父进程的内存，不能用。"""
    return next(int(x.split()[1]) for x in Path("/proc/self/status").read_text().splitlines() if x.startswith("VmHWM")) >> 10


def differences(count: int, levels: int, live: bool) -> dict:
    """每份快照都与本地簿不同的最坏情形。"""

    def source():
        rows = [{"kind": "ws_open", "subscription": {"market_tickers": ["M"]}, "subscription_id": "a"}, {"kind": "ws_frame", "raw": '{"type":"subscribed","msg":{"channel":"orderbook_delta","sid":1}}'}]
        frames = (
            {"kind": "ws_frame", "raw": json.dumps({"type": "orderbook_snapshot", "sid": 1, "seq": n, "msg": {"market_ticker": "M", "yes_dollars_fp": [[f"0.{1000 + i}", f"{1 + (n + i) % 9}.00"] for i in range(levels)]}})}
            for n in range(1, count + 1)
        )
        for n, r in enumerate(itertools.chain(rows, frames)):
            yield {"source": "kalshi_ws", "environment": "synthetic", "connection_instance_id": "c", "received_at_ns": n * S, "ingest_seq": n, "raw_ref": f"x:{n}", "raw_sha256": str(n), **r}

    if live:
        c = Continuity(["M"], 0)
        for r in source():
            c.feed(r)
    else:
        _, c = rebuild(source, ["M"], 0, (count + 2) * S)
    return {"kept": len(c.differences), "found": c.checks["M"]["differed"]}


def metered_backup(work: Path) -> dict:
    """一次备份，另记每个真正复制的成员的起止时刻与复用的个数。"""
    copies, reused = [], 0

    def member(name, copied, began, ended):
        nonlocal reused
        if copied:
            copies.append((began, ended))
        else:
            reused += 1

    began_at = time.monotonic()
    path = backup(work / "d", work / "live", member)
    return {"path": str(path), "from": began_at, "to": time.monotonic(), "copies": copies, "reused": reused}


def stage(name: str, work: Path, arg: int) -> dict:
    began, (r0, w0), out = time.perf_counter(), io(), {}
    if name.startswith("build:"):
        target = name.removeprefix("build:")
        r = build(work / target, json.loads((work / "plan.json").read_text()))
        (work / f"observed-{target}.json").write_text(json.dumps(observed(r)))
        out = {"build_sha256": r["build_sha256"], "coverage_ppm": r["quality"]["total"]["coverage_ppm"], "trades": r["counts"]["trades"]}
    elif name == "backup_live":
        out = metered_backup(work)
    elif name.startswith("backup"):
        out = {"path": str(backup(work / "d", work / "b"))}
    elif name == "restore":
        restore(max((work / "b").glob("backup-*.json")), work / "restored")
    elif name == "restore_live":
        restore(max((work / "live").glob("backup-*.json")), work / "restored_live")
    elif name.startswith("differences"):
        out = differences(arg, 20, name.endswith("live"))
    took, (r1, w1) = time.perf_counter() - began, io()
    return {**out, "seconds": round(took, 2), "peak_rss_mib": peak_mib(), "read_mib": (r1 - r0) >> 20, "written_mib": (w1 - w0) >> 20}


def command(name: str, work: Path, arg: int = 0) -> list[str]:
    return [sys.executable, "-B", __file__, "--stage", name, "--work", str(work), "--deltas", str(arg)]


def run(work: Path, name: str, arg: int = 0) -> dict:
    p = subprocess.run(command(name, work, arg), capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"{name} 失败\n{p.stderr[-3000:]}")
    out = json.loads(p.stdout)
    print(name, json.dumps({k: v for k, v in out.items() if k != "path"}), flush=True)
    return out


def members(path) -> dict:
    return json.loads(Path(path).read_text())["files"]


# 每次运行都必须逐项给出结论。没有执行到的记为未完成，与失败同样返回非零
REQUIRED = (
    "登记的封段与目录逐段相符", "边录制边备份：均成功，复制期间有新段封存", "边录制边备份：成员与同一边界逐项相符", "边界核对能发现换掉的成员",
    "边录制边备份：恢复后与同一边界重建一致", "重建结果与独立期望逐项相符", "注入的故障部分被隔离、部分可判定", "两次静态备份成员与摘要相同", "恢复后重建一致",
    "差异：离线全部保留，在线保留最近一千条", "停采：全部停采均告警", "停采：停采后健康路继续落盘", "停采：健康路序号连续", "停采：健康路重建后全程有效", "停采：期间备份均成功",
)  # fmt: skip


def verdict(checks: dict) -> tuple[list[str], int]:
    """验收项集合固定，多一项少一项都不算通过。"""
    if extra := checks.keys() - set(REQUIRED):
        raise AssertionError(f"未登记的验收项: {sorted(extra)}")
    lines = [f"{'PASS' if checks[k] else 'FAIL'} {k}" if k in checks else f"MISSING {k}" for k in REQUIRED]
    return lines, 0 if all(checks.get(k) for k in REQUIRED) else 1


def live_copies(work: Path, published: list, copies: list[dict]) -> tuple[dict, list[str]]:
    """边录制边备份的各项核对。没有一次成功时只给出失败项，依赖备份结果的项留待判为未完成。"""
    checks, root = {}, work / "d"
    good = [c for c in copies if c["code"] == 0]
    # 只有真正写成员的那几段时间里发布的段才算重叠；核对证据、命中已有成员、写目录清单时发布的都不算
    during = [sum(any(x <= t <= y for x, y in c["copies"]) for _, t in published) for c in good]
    whole = [sum(c["from"] <= t <= c["to"] for _, t in published) for c in good]
    print("backup_while_recording", json.dumps({
        "runs": len(copies), "failed": len(copies) - len(good), "backup_s": [round(c["to"] - c["from"], 2) for c in good], "copy_s": [round(sum(y - x for x, y in c["copies"]), 2) for c in good],
        "copied": [len(c["copies"]) for c in good], "reused": [c["reused"] for c in good], "sealed_during_backup": whole, "sealed_while_copying": during,
    }), flush=True)  # fmt: skip
    checks["边录制边备份：均成功，复制期间有新段封存"] = bool(good) and len(good) == len(copies) and sum(during) > 0
    # 取除最后一段外的边界，总有一段在界外可供替换，不受最后一次备份是否已含全部段影响。数量不变、换掉一个成员，核对必须失败
    order = [f"sealed/{n}.jsonl" for n in SegmentReader(root).segments]
    print("stored", json.dumps({x: len(list((root / "sealed").glob(f"*{x}"))) for x in (".jsonl", ".jsonl.xz")}), flush=True)
    inner = boundary(root, dict.fromkeys(order[:-1]))
    swapped = {**{k: v for k, v in inner.items() if k != order[0]}, order[-1]: order[-1][7:-6]}
    checks["边界核对能发现换掉的成员"] = len(swapped) == len(inner) and not mismatches({"files": boundary(root, inner)}, {"files": inner}) and bool(mismatches({"files": boundary(root, swapped)}, {"files": swapped}))
    if not good:
        return checks, []
    exact = [mismatches({"files": boundary(root, members(c["path"]))}, {"files": members(c["path"])}) for c in good]
    checks["边录制边备份：成员与同一边界逐项相符"] = not any(exact)
    run(work, "restore_live")
    assemble(root, work / "same_boundary", members(good[-1]["path"]))
    checks["边录制边备份：恢复后与同一边界重建一致"] = run(work, "build:restored_live")["build_sha256"] == run(work, "build:same_boundary")["build_sha256"]
    return checks, [x for rows in exact for x in rows]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--deltas", type=int, default=300_000, help="全天增量帧总数的近似值")
    p.add_argument("--blob-kib", type=int, default=256)
    p.add_argument("--differences", type=int, default=20_000)
    p.add_argument("--stops", type=int, default=20, help="停采次数")
    p.add_argument("--compact", action="store_true", help="录制期间同时压缩已封段，与录制入口相同")
    p.add_argument("--stage", help=argparse.SUPPRESS)
    p.add_argument("--work", type=Path, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.stage:
        print(json.dumps(stage(a.stage, a.work, a.deltas)))
        return 0
    checks, problems = {}, []
    with tempfile.TemporaryDirectory(prefix="kqr-pipeline-") as d:
        work, began = Path(d), time.perf_counter()
        busy = LiveBackups(work)
        compactor = Compactor(work / "d")
        try:
            made = generate(work / "d", a.deltas, a.blob_kib << 10, live=busy, chores=compactor.ensure if a.compact else lambda: None)
            copies = busy.finish()
        finally:
            compactor.stop()
        if a.compact and not list((work / "d" / "sealed").glob("*.jsonl.xz")):
            raise SystemExit("压缩进程没有压缩任何段，本次运行不能说明边录边压")
        (work / "plan.json").write_text(json.dumps(made["plan"]))
        expected = json.loads(json.dumps(made["expected"]))
        shown = {k: made[k] for k in ("records", "faults", "writer")}
        print("load", json.dumps({**shown, "segments": len(made["published"]), "bytes_mib": made["bytes"] >> 20, "wall_s": round(time.perf_counter() - began, 1)}), flush=True)
        checks["登记的封段与目录逐段相符"] = sorted(n for n, _ in made["published"]) == sorted(originals(work / "d"))
        found, differing = live_copies(work, made["published"], copies)
        checks |= found
        problems += differing

        first = run(work, "build:d")
        wrong = mismatches(expected, json.loads((work / "observed-d.json").read_text()))
        problems += wrong
        checks["重建结果与独立期望逐项相符"] = not wrong
        checks["注入的故障部分被隔离、部分可判定"] = made["faults"]["copies_quarantined"] > 0 and min(made["faults"]["judgeable"]) > 0
        whole, again = run(work, "backup"), run(work, "backup_again")
        checks["两次静态备份成员与摘要相同"] = members(whole["path"]) == members(again["path"]) == boundary(work / "d", members(whole["path"]))
        run(work, "restore")
        checks["恢复后重建一致"] = run(work, "build:restored")["build_sha256"] == first["build_sha256"]
        offline, live = run(work, "differences_offline", a.differences), run(work, "differences_live", a.differences)
        checks["差异：离线全部保留，在线保留最近一千条"] = (offline["kept"], live["kept"]) == (a.differences - 1, min(1000, a.differences - 1)) and offline["found"] == live["found"] == a.differences - 1
        (work / "stop").mkdir()
        stop = asyncio.run(stop_while_recording(work / "stop", a.stops, 3))
        checks |= {f"停采：{k}": v for k, v in stop.pop("checks").items()}
        print("stop_while_recording", json.dumps(stop), flush=True)
        print("capacity", json.dumps({"build_records_per_s": int(made["records"] / first["seconds"])}))
    for x in problems[:20]:
        print("DIFF", x)
    lines, code = verdict(checks)
    print("\n".join(lines))
    return code


if __name__ == "__main__":
    with contextlib.suppress(BrokenPipeError):
        sys.exit(main())
