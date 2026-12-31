"""混合负载全流程基准：python tools/bench_pipeline.py --deltas 100000

合成一整天：两路冗余录制（12 个市场，每 10 分钟重连）、每 15 分钟换约的一路、逐笔、每分钟快照核对与 REST 抽检、
目录、天气批次与文本、三次崩溃留下的损坏段，以及注入的重复帧与冲突帧。依次测量重建、备份、再次备份、恢复与恢复后重建。
每个阶段在独立子进程中执行，输出耗时、峰值内存与读写字节。结论只核对正确性，不对耗时设门槛：机器不同，数字不可比。
"""

import argparse
import asyncio
import heapq
import json
import logging
import resource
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
from kqr.external import gfs, weather  # noqa: E402
from kqr.external.capture import register_plan  # noqa: E402
from kqr.ingest.backup import backup, restore  # noqa: E402
from kqr.ingest.segments import SegmentReader, SegmentStore  # noqa: E402
from kqr.ingest.ws import CaptureStopped, record_all  # noqa: E402
from kqr.standard.continuity import Continuity, rebuild  # noqa: E402

S, MIN, HOUR, DAY = 10**9, 60, 3600, 86400
T0 = 1893456000  # 2030-01-01T00:00:00Z
CRASHES = (6 * HOUR + 7, 12 * HOUR + 7, 18 * HOUR + 7)
WEATHER = [f"SYN-W{n:02}" for n in range(12)]
CONFIG = {"hours": [6, 12, 18, 24], "fields": [["TMP", "2 m above ground"], ["TMAX", "2 m above ground"]], "stations": ["KNYC", "KMDW"], "climate_locations": ["NYC"]}


def iso(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(T0 + t))


def lane(name: str, sessions: list[tuple], rate: float, faults: dict | None):
    """一路录制的记录流 (相对秒, 记录)。sessions 为 (开始, 结束, 市场)；结束恰为崩溃时刻的没有关闭记录。"""
    n = trade = 0
    for start, end, markets in sessions:
        conn = f"{name}-{start}"
        seq, tseq, depth = 0, 0, dict.fromkeys(markets, 10)

        def rec(kind, c=conn, **kw):
            return {"kind": kind, "source": "kalshi_ws", "connection_instance_id": c, **kw}

        def frame(kind, sid, seq, body):
            return rec("ws_frame", raw=json.dumps({"type": kind, "sid": sid, "seq": seq, "msg": body}, separators=(",", ":")))

        def snaps(seq):
            return [frame("orderbook_snapshot", 1, seq + i, {"market_ticker": m, "yes_dollars_fp": [["0.4000", f"{depth[m]}.00"]]}) for i, m in enumerate(markets, 1)]

        yield start, rec("ws_open", subscription={"market_tickers": markets}, subscription_id=name)
        yield start, rec("ws_frame", raw='{"type":"subscribed","msg":{"channel":"orderbook_delta","sid":1}}')
        for x in snaps(seq):
            yield start + 0.5, x
        seq += len(markets)
        count = max(1, int((end - start - 2) * rate))
        checked = start
        for i in range(count):
            t = start + 1 + (end - start - 2) * i / count
            if t - checked >= MIN:
                checked = t
                yield t, rec("ws_event", event="snapshot_check", markets=markets, command_id=i)
                for x in snaps(seq):
                    yield t, x
                seq += len(markets)
            n += 1
            m = markets[n % len(markets)]
            step = 1 if depth[m] <= 10 else -1
            seq += 1
            body = {"market_ticker": m, "price_dollars": "0.4000", "delta_fp": f"{step}.00", "side": "yes"}
            depth[m] += step
            yield t, (x := frame("orderbook_delta", 1, seq, body))
            if faults is not None and n % 5000 == 0:
                faults["duplicates"] += 1
                yield t, x
            elif faults is not None and n % 7001 == 0:
                faults["conflicts"] += 2
                yield t, frame("orderbook_delta", 1, seq, {**body, "delta_fp": "7.00"})
            if n % 5 == 0:  # 冗余两路收到同一笔成交
                tseq += 1
                trade = int(t * 1000)
                yield t, frame("trade", 2, tseq, {"trade_id": f"{m}-{trade}-{name.split('-')[0]}", "market_ticker": m, "yes_price_dollars": "0.4000", "count_fp": "1.00", "taker_outcome_side": "yes", "ts_ms": T0 * 1000 + trade})
        if end not in CRASHES:
            yield end - 0.5, rec("ws_close", reason="closed_1001")


def cut(start: int, end: int, every: int, offset: int) -> list[tuple[int, int]]:
    edges = sorted({start, end, *(c for c in CRASHES if start < c < end), *range(start + offset, end, every)})
    return list(zip(edges, edges[1:]))


def spots():
    for i, t in enumerate(range(30, DAY, MIN)):
        m = WEATHER[i % 12]
        yield t, {"kind": "rest_page", "source": "kalshi_rest", "path": f"/markets/{m}/orderbook", "params": {}, "requested_at_ns": (T0 + t) * S - S // 10,
                  "raw": json.dumps({"orderbook_fp": {"yes_dollars": [["0.4000", f"{10 + i % 2}.00"]], "no_dollars": []}})}  # fmt: skip


def catalog():
    for hour in range(24):
        for series in ("SYNA", "SYNB"):
            t, run = hour * HOUR + 40, {"run_id": f"{series}-{hour}", "series": series}
            page = lambda path, body, **p: {"kind": "rest_page", "source": "kalshi_rest", "path": path, "params": p, "raw": json.dumps(body), **run}  # noqa: B023, E731
            settled = {"market_settled_ts": "2029-12-01T00:00:00Z"}
            yield t, page("/historical/cutoff", settled)
            for side in ("/markets", "/historical/markets"):
                for k in range(5):
                    rows = [market(f"{series}{side[1]}-{k}-{j}", status="active") for j in range(200)]
                    yield t, page(side, {"markets": rows, "cursor": f"{k + 1}" if k < 4 else ""}, series_ticker=series, limit=200, **({"cursor": str(k)} if k else {}))
            yield t, page("/historical/cutoff", settled)


def texts():
    def text(path, body, **kw):
        return {"kind": "external_text", "source": "nws", "path": path, "retrieval_mode": "forward", "issued_at": None, "backfilled_at_ns": None, "raw": json.dumps(body), **kw}

    for t in range(20, DAY, 5 * MIN):
        for s in CONFIG["stations"]:
            yield t, text(weather.STATION_PATH.format(s), {"properties": {"timestamp": iso(t // HOUR * HOUR - 9 * MIN), "station": f"https://x/stations/{s}", "temperature": {"unitCode": "wmoUnit:degC", "value": 5 + t // HOUR / 10}}})
    for t in range(25, DAY, 15 * MIN):
        yield t, text(weather.LISTING_PATH.format("NYC"), {"@graph": []})


def batches(size: int):
    """报文内容各不相同，避免摘要去重低估对象数量。"""
    fields = [tuple(f) for f in CONFIG["fields"]]
    for run in gfs.runs(T0 * S, (T0 + DAY) * S):
        t = (gfs.run_ns(run) // S - T0) + 5 * HOUR
        indexes = {h: "".join(f"{i + 1}:{i * size}:d={run}:{v}:{lev}:{h} hour fcst:\n" for i, (v, lev) in enumerate([*fields, ("END", "surface")])) for h in CONFIG["hours"]}
        plan = gfs.plan("synthetic", run, CONFIG["hours"], fields, indexes)
        yield min(t, DAY - 60), (plan, [(i, b"GRIB\0\0\0\x02" + size.to_bytes(8, "big") + f"{run}{i.name}".encode().ljust(size - 20, b"\0") + b"7777") for i in plan.inputs])


class LiveBackups:
    """录制期间不断做全量备份：一次结束即开始下一次，与写进程同时进行。"""

    def __init__(self, work: Path):
        self.work, self.running, self.codes = work, None, []

    def poll(self) -> bool:
        if self.running and self.running.poll() is not None:
            self.codes.append(self.running.returncode)
            self.running = None
        if self.running is None:
            self.running = subprocess.Popen([sys.executable, "-B", __file__, "--stage", "backup_live", "--work", str(self.work)], stdout=subprocess.DEVNULL)
        return True

    def finish(self) -> dict:
        if self.running:
            self.codes.append(self.running.wait())
        return {"runs": len(self.codes), "failed": sum(map(bool, self.codes))}


def generate(root: Path, deltas: int, blob_bytes: int, live: LiveBackups | None = None) -> dict:
    rate, faults = deltas / DAY / 3, {"duplicates": 0, "conflicts": 0}
    btc = [(a, b, [f"SYN-B{q:02}-{k}" for k in "ab"]) for q in range(96) for a, b in cut(q * 15 * MIN, (q + 1) * 15 * MIN, 10 * MIN, 5 * MIN)]
    streams = [
        lane("weather-a", [(a, b, WEATHER) for a, b in cut(0, DAY, 10 * MIN, 10 * MIN)], rate, None),
        lane("weather-b", [(a, b, WEATHER) for a, b in cut(0, DAY, 10 * MIN, 5 * MIN)], rate, faults),
        lane("btc", btc, rate, None),
        spots(), catalog(), texts(), batches(blob_bytes), [(c - 0.001, None) for c in CRASHES],
    ]  # fmt: skip
    now, seals = [0], []
    opened = lambda: SegmentStore(root, environment="synthetic", clock=lambda: now[0])  # noqa: E731
    store, held = opened(), 0

    def seal():
        nonlocal held
        began = time.perf_counter()
        store.seal()
        seals.append((time.perf_counter() - began, held))
        held = 0

    for t, rec in heapq.merge(*streams, key=lambda x: x[0]):
        now[0] = int((T0 + t) * S)
        if live and t > HOUR and store._seq % 200 == 0:
            live.poll()
        if rec is None:  # 进程被杀，未封段中部损坏
            store.flush()
            path = store._path
            for x in (store._file, store.db, store._lock):
                x.close()
            lines = path.read_bytes().split(b"\n")
            lines[len(lines) // 2] = b"\0" * 64
            path.write_bytes(b"\n".join(lines))
            store, held = opened(), 0
        elif isinstance(rec, tuple):
            plan, objects = rec
            register_plan(store, plan)
            for item, data in objects:
                store.append({"kind": "external_object", "source": plan.source, "plan_id": plan.plan_id, **item.as_dict(), "retrieval_mode": "forward", "blob_sha256": store.put_blob(data),
                              "size_bytes": len(data), "format_ok": True, "declared_size_bytes": len(data), "served_range": list(item.byte_range), "object_size_bytes": 10**9, "last_modified_ns": None,
                              "object_version": None, "etag": f'"{plan.run_id}"', "received_at_ns": now[0], "backfilled_at_ns": None, "processed_at_ns": now[0]})  # fmt: skip
        else:
            store.append({**rec, "received_at_ns": now[0]})
            held += 1
            if rec["kind"] == "ws_close" or held >= 50_000:
                seal()
    store.close()
    markets = {m: [[T0 * S, (T0 + DAY) * S]] for m in WEATHER}
    markets |= {f"SYN-B{q:02}-{k}": [[(T0 + q * 15 * MIN) * S, (T0 + (q + 1) * 15 * MIN) * S]] for q in range(96) for k in "ab"}
    plan = {"start_ns": T0 * S, "end_ns": (T0 + DAY) * S, "markets": markets, "weather": {"environment": "synthetic", "config": CONFIG}}
    return {"plan": plan, "faults": faults, "records": store._seq, "segments": len(list((root / "sealed").iterdir())), "damaged": len(list((root / "damaged").iterdir())),
            "bytes": sum(p.stat().st_size for d in ("sealed", "damaged", "blobs") for p in (root / d).iterdir()), "longest_seal": max(seals)}  # fmt: skip


def io() -> tuple[int, int]:
    """经系统调用读写的字节，含页缓存命中。"""
    rows = dict(x.split(": ") for x in Path("/proc/self/io").read_text().splitlines())
    return int(rows["rchar"]), int(rows["wchar"])


def differing(count: int, levels: int):
    """每份快照都与本地簿不同的最坏情形。"""
    yield {"kind": "ws_open", "subscription": {"market_tickers": ["M"]}, "subscription_id": "a"}
    yield {"kind": "ws_frame", "raw": '{"type":"subscribed","msg":{"channel":"orderbook_delta","sid":1}}'}
    for n in range(1, count + 1):
        book = [[f"0.{1000 + i}", f"{1 + (n + i) % 9}.00"] for i in range(levels)]
        yield {"kind": "ws_frame", "raw": json.dumps({"type": "orderbook_snapshot", "sid": 1, "seq": n, "msg": {"market_ticker": "M", "yes_dollars_fp": book}})}


def differences(count: int, levels: int, live: bool) -> dict:
    def source():
        for n, r in enumerate(differing(count, levels)):
            yield {"source": "kalshi_ws", "environment": "synthetic", "connection_instance_id": "c", "received_at_ns": n * S, "ingest_seq": n, "raw_ref": f"x:{n}", "raw_sha256": str(n), **r}

    if live:
        c = Continuity(["M"], 0)
        for r in source():
            c.feed(r)
    else:
        _, c = rebuild(source, ["M"], 0, (count + 2) * S)
    return {"kept": len(c.differences), "found": c.checks["M"]["differed"]}


async def alert_latency(root: Path) -> dict:
    """一路被拒停采、另一路长期健康：从停采到告警的时间。"""
    logging.getLogger("quiet").setLevel(logging.CRITICAL)
    stopped = {}

    async def handler(ws):
        n = 0
        async for text in ws:
            m = json.loads(text)
            channel = m["params"].get("channels", [""])[0]
            if channel == "orderbook_delta" and m["params"]["market_tickers"] == ["BAD"]:
                stopped["at"] = time.perf_counter()
                await ws.send(json.dumps({"id": m["id"], "type": "error", "msg": {"code": 9}}))
            elif channel:
                n += 1
                await ws.send(json.dumps({"id": m["id"], "type": "subscribed", "msg": {"channel": channel, "sid": n}}))
                if channel == "orderbook_delta":
                    await ws.send(json.dumps({"type": "orderbook_snapshot", "sid": n, "seq": 1, "msg": {"market_ticker": "GOOD", "yes_dollars_fp": [["0.4000", "1.00"]]}}))

    heard = asyncio.Event()

    def alert(name, error):
        stopped.update(name=name, type=type(error).__name__, latency_s=round(time.perf_counter() - stopped["at"], 3))
        heard.set()

    with SegmentStore(root, environment="synthetic") as store:
        async with serve(handler, "127.0.0.1", 0, logger=logging.getLogger("quiet")) as srv:
            task = asyncio.ensure_future(record_all(store, [("bad", ["BAD"]), ("good", ["GOOD"])], port=srv.sockets[0].getsockname()[1], on_stop=alert))
            await asyncio.wait_for(heard.wait(), 10)
            alive = not task.done()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    return {"stopped": stopped["name"], "error": stopped["type"], "latency_s": stopped["latency_s"], "others_alive": alive}


def stage(name: str, work: Path, arg: int) -> dict:
    began, (r0, w0) = time.perf_counter(), io()
    out = {}
    if name in ("build", "rebuild_restored"):
        plan = json.loads((work / "plan.json").read_text())
        r = build(work / ("d" if name == "build" else "restored"), plan)
        q, weather_ = r["quality"], r["external"]
        frames = [x for m in q["markets"].values() for x in m["frame_anomalies"]]
        out = {"build_sha256": r["build_sha256"], "coverage_ppm": q["total"]["coverage_ppm"], "unknown_gap_ns": q["total"]["unknown_gap_ns"], "lost_ns": q["total"]["lost_ns"],
               "trades": r["counts"]["trades"], "trade_conflicts": r["counts"]["trade_conflicts"], "rejected": len(r["rejected_records"]), "damaged": len(r["damaged"]),
               "duplicates": sum(x["duplicates"] for x in frames), "conflicts": sum(x["conflicts"] for x in frames), "anomaly_rows": len(frames),
               "rest": {k: sum(m["snapshot_checks"]["rest"][k] for m in q["markets"].values()) for k in ("agreed", "differed", "incomparable")},
               "batches": [b["status"] for b in weather_["batches"]], "with_temperature": [o["with_temperature"] for o in weather_["observations"]],
               "catalog_complete": sum(c["chain_complete"] for c in r["catalog_runs"].values())}  # fmt: skip
    elif name.startswith("backup"):
        out = {"files": len(json.loads(backup(work / "d", work / ("live" if name == "backup_live" else "b")).read_text())["files"])}
    elif name == "restore":
        restore(max((work / "b").glob("backup-*.json")), work / "restored")
    elif name == "restore_live":  # 恢复时逐件核对；其内容是录制途中某一刻的完整前缀
        restore(max((work / "live").glob("backup-*.json")), work / "restored_live")
        ours, whole = SegmentReader(work / "restored_live").segments, SegmentReader(work / "d").segments
        out = {"segments": len(ours), "prefix": ours == whole[: len(ours)]}
    elif name.startswith("differences"):
        out = differences(arg, 20, name.endswith("live"))
    elif name == "seal_full":  # 封段是同步操作，期间其他各路与告警都要等它
        with SegmentStore(work / "seal", environment="synthetic") as store:
            for n in range(arg):
                store.append({"kind": "ws_frame", "received_at_ns": n, "raw": '{"type":"ticker","sid":2,"seq":%d,"msg":{"market_ticker":"SYN-M1"}}' % n})
            t = time.perf_counter()
            store.seal()
            out = {"records": arg, "seal_s": round(time.perf_counter() - t, 3)}
    took, (r1, w1) = time.perf_counter() - began, io()
    return {**out, "seconds": round(took, 2), "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, "read_mib": (r1 - r0) >> 20, "written_mib": (w1 - w0) >> 20}


def run(work: Path, name: str, arg: int = 0) -> dict:
    p = subprocess.run([sys.executable, "-B", __file__, "--stage", name, "--work", str(work), "--deltas", str(arg)], capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"{name} 失败\n{p.stderr[-3000:]}")
    out = json.loads(p.stdout)
    print(name, json.dumps(out), flush=True)
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--deltas", type=int, default=100_000, help="全天增量帧总数")
    p.add_argument("--blob-kib", type=int, default=256)
    p.add_argument("--differences", type=int, default=20_000)
    p.add_argument("--stage", help=argparse.SUPPRESS)
    p.add_argument("--work", type=Path, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.stage:
        print(json.dumps(stage(a.stage, a.work, a.deltas)))
        return 0
    with tempfile.TemporaryDirectory(prefix="kqr-pipeline-") as d:
        work = Path(d)
        began = time.perf_counter()
        made = generate(work / "d", a.deltas, a.blob_kib << 10)
        (work / "plan.json").write_text(json.dumps(made.pop("plan")))
        print("load", json.dumps({**made, "bytes_mib": made.pop("bytes") >> 20, "generate_s": round(time.perf_counter() - began, 1)}), flush=True)
        (work / "load2").mkdir()
        busy = LiveBackups(work / "load2")
        again_made = generate(work / "load2" / "d", a.deltas, a.blob_kib << 10, busy)
        during = {**busy.finish(), "longest_seal_s": round(again_made["longest_seal"][0], 3), "longest_seal_alone_s": round(made["longest_seal"][0], 3)}
        print("backup_while_recording", json.dumps(during), flush=True)
        mid = run(work / "load2", "restore_live")
        first = run(work, "build")
        whole = run(work, "backup")
        again = run(work, "backup_again")
        run(work, "restore")
        second = run(work, "rebuild_restored")
        offline, live = run(work, "differences_offline", a.differences), run(work, "differences_live", a.differences)
        run(work, "seal_full", 50_000)
        alert = asyncio.run(alert_latency(work / "alert"))
        print("alert", json.dumps(alert))
    print("capacity", json.dumps({"build_records_per_s": int(made["records"] / first["seconds"]), "build_records_per_hour": int(made["records"] / first["seconds"] * HOUR)}))
    checks = {
        "恢复后重建一致": first["build_sha256"] == second["build_sha256"],
        "两次备份成员相同": whole["files"] == again["files"],
        "录制期间备份可恢复": during["runs"] > 0 and during["failed"] == 0 and mid["prefix"] and mid["segments"] > 0,
        "未知缺口为零": first["unknown_gap_ns"] == 0,
        "重复与冲突按市场归集": (first["duplicates"], first["conflicts"]) == (made["faults"]["duplicates"], made["faults"]["conflicts"]),
        "损坏段计入": first["damaged"] == made["damaged"] == len(CRASHES),
        "目录链完整": first["catalog_complete"] >= 48 - len(CRASHES) * 2,
        "成交无冲突、无拒收": first["trade_conflicts"] == first["rejected"] == 0,
        "差异计数完整": offline["found"] == live["found"] == a.differences - 1,
        "停采即时告警": alert["stopped"] == "bad" and alert["error"] == CaptureStopped.__name__ and alert["others_alive"] and alert["latency_s"] < 1,
    }
    for k, ok in checks.items():
        print("PASS" if ok else "FAIL", k)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
