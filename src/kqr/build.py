"""离线重建：python -m kqr.build --data-dir <目录> --plan plan.json --out report.json

只读原始段，不联网，不需要密钥。相同的段与计划得到逐字节相同的输出。
"""

import argparse
import json
import sys
from pathlib import Path

from kqr.catalog.markets import merge_markets
from kqr.core.canonical import digest
from kqr.external.batches import assess, plan_from_record
from kqr.ingest.catalog import verify_runs
from kqr.ingest.segments import SegmentReader, StoreFailed
from kqr.standard.quality import quality_report
from kqr.standard.trades import merge_trades


def build(reader: SegmentReader, plan: dict) -> dict:
    definitions, observations = merge_markets(reader.records())
    trades = merge_trades(reader.records)
    external = [r for r in reader.records() if r["kind"] in ("batch_plan", "external_object")]
    batches = [
        {"batch": list(key), "tier": b.visibility_tier, "available_at_ns": b.available_at_ns, "missing": list(b.missing), "blocked": b.blocked,
         "inputs": [i["blob_sha256"] for i in b.inputs], "rejected": [[why, r["raw_ref"]] for why, r in b.rejected]}
        for key in sorted({plan_from_record(r).batch for r in external if r["kind"] == "batch_plan"}) for b in assess(external, key)
    ]  # fmt: skip
    pairs = lambda d: [[list(k), v] for k, v in sorted(d.items())]  # noqa: E731
    out = {
        "segments": reader.segments,
        "unsealed_segments": reader.unsealed,
        "damaged": reader.damaged_spans(),
        "tables_sha256": {
            "definitions": digest(pairs(definitions)),
            "observations": digest([{**o, "key": list(o["key"])} for o in observations]),
            "trades": digest(pairs(trades.facts)),
            "trade_evidence": digest([{**e, "key": list(e["key"])} for e in trades.evidence]),
            "trade_conflicts": digest([{**e, "key": list(e["key"])} for e in trades.conflicts]),
            "batches": digest(batches),
        },
        "counts": {"definitions": len(definitions), "trades": len(trades.facts), "trade_conflicts": len(trades.conflicts), "batches": len(batches)},
        "catalog_runs": {k: {"series": v["series"], "problems": v["problems"], "markets": len(v["tickers"])} for k, v in sorted(verify_runs(reader.records()).items())},
        "quality": quality_report(reader.records, plan, reader.damaged_spans()),
    }
    return {**out, "build_sha256": digest(out)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="由原始段重建标准层摘要与质量报告")
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)
    try:
        result = build(SegmentReader(a.data_dir), json.loads(a.plan.read_text()))
    except (StoreFailed, ValueError) as e:
        print(f"重建中止：{e}", file=sys.stderr)
        return 1
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    t = result["quality"]["total"]
    print(f"build_sha256={result['build_sha256']} coverage_ppm={t['coverage_ppm']} unknown_gap_ns={t['unknown_gap_ns']} damaged={len(result['damaged'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
