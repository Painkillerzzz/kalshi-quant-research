"""大样本重算：python tools/bench_rebuild.py --frames 210000

固定合成输入，跨多个段。比较三组：无重送、早期帧原样重送、早期帧同键异内容重送。
每组在独立子进程中重算，输出耗时与峰值内存。原样重送必须与无重送完全一致；异内容必须保留冲突并产生缺口。
"""

import argparse
import json
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from helpers import delta, snapshot  # noqa: E402

from kqr.core.canonical import digest  # noqa: E402
from kqr.ingest.segments import SegmentReader, SegmentStore  # noqa: E402
from kqr.standard.continuity import rebuild  # noqa: E402

M, S = "SYN-M1", 10**9


def generate(root: Path, frames: int, variant: str) -> None:
    with SegmentStore(root, environment="synthetic", clock=lambda: 0) as s:

        def add(t, kind="ws_frame", **kw):
            s.append({"kind": kind, "source": "kalshi_ws", "connection_instance_id": "c1", "received_at_ns": int(t * S), **kw})

        add(0, "ws_open", subscription={"market_tickers": [M]})
        early = delta(2, M)
        for msg in ({"type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": 1}}, snapshot(1, M), early):
            add(1, raw=json.dumps(msg))
        for n in range(1, frames + 1):
            add(1 + 98 * n / frames, raw='{"type":"ticker","sid":2,"seq":%d,"msg":{"market_ticker":"%s"}}' % (n, M))
            if n % 50_000 == 0:
                s.seal()
        if variant != "base":
            add(99, raw=json.dumps(early if variant == "same" else delta(2, M, d="7.00")))
        add(100, raw=json.dumps(delta(3, M)))


def measure(root: Path) -> dict:
    reader, began = SegmentReader(root), time.perf_counter()
    spans, c = rebuild(reader.records, [M], 0, 100 * S)
    took = time.perf_counter() - began
    plain = [[s["state"], s["start_ns"], s["end_ns"]] for s in spans]
    book = sorted([*k, v] for k, v in c.markets[M].book.items()) if c.markets[M].book is not None else None
    return {"segments": len(reader.segments), "valid_s": sum(b - a for st, a, b in plain if st == "valid") / S, "result_sha256": digest([plain, book]),
            "conflicts": len(c.quarantine), "seconds": round(took, 2), "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024}  # fmt: skip


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=int, default=210_000)
    p.add_argument("--measure", type=Path, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.measure:
        print(json.dumps(measure(a.measure)))
        return 0
    out = {}
    with tempfile.TemporaryDirectory(prefix="kqr-bench-") as d:
        for v in ("base", "same", "different"):
            generate(Path(d) / v, a.frames, v)
            out[v] = json.loads(subprocess.run([sys.executable, "-B", __file__, "--measure", str(Path(d) / v)], check=True, capture_output=True, text=True).stdout)
            print(v, json.dumps(out[v]))
    ok = out["base"]["result_sha256"] == out["same"]["result_sha256"] and out["base"]["valid_s"] == 99 and out["different"]["conflicts"] == 2 and out["different"]["valid_s"] < 99
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
