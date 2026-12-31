"""离线重建：PYTHONPATH=src python -m kqr.build --data-dir <目录> --plan plan.json --out report.json

只读原始段，不联网，不需要密钥。相同的段与计划得到逐字节相同的输出。
重建前核对全部原始证据，缺段或缺对象时拒绝产出报告。
结构不合法的目录页与逐笔记录整条隔离，列入 rejected_records，相关采集不签发完整链。
"""

import argparse
import gzip
import heapq
import json
import os
import sys
import tempfile
import uuid
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

from kqr.catalog.markets import merge_markets
from kqr.core.canonical import ListDigest, digest
from kqr.core.durable import sync
from kqr.external.batches import assess, plan_from_record
from kqr.external.coverage import weather_coverage
from kqr.ingest.catalog import verify_runs
from kqr.ingest.evidence import verify_evidence
from kqr.ingest.segments import StoreFailed
from kqr.parallel import Pool, Scan
from kqr.standard.quality import quality_report
from kqr.standard.trades import merge_trades


class _Extract:
    """第一遍抽出的一部分记录，存成临时文件，写完后可反复读取。真实录制中推送帧以外的记录不到百分之一，成交也只占少数，各处重读时不必再过一遍全部帧。"""

    def __init__(self, path: Path):
        self._path = path
        self._file = gzip.open(path, "xt", compresslevel=1, encoding="ascii")

    def __enter__(self):
        return self

    def __exit__(self, *_) -> None:
        self._file.close()

    def add(self, rec: dict) -> None:
        self._file.write(json.dumps(rec) + "\n")

    def records(self):
        with gzip.open(self._path, "rt", encoding="ascii") as f:
            yield from map(json.loads, f)


def _plan_source(plan: dict, reader) -> dict:
    """计划的摘要与来源写进报告。带来源的计划必须带摘要且与内容相符；目录与录制来自不同环境的也拒绝。手写的计划没有来源，如实为空。

    这只防意外改动；来源是否真实，要用原目录独立复算。

    报告中的 catalog_runs 是录制目录自己的目录页，不能证明分母的来源。
    """
    body = {k: v for k, v in plan.items() if k not in ("plan_sha256", "weather")}  # 天气要求在生成计划之后另给
    source = plan.get("source")
    if "source" in plan and "plan_sha256" not in plan:
        raise ValueError("计划带有来源却没有摘要，无法核对是否改动过")
    if plan.get("plan_sha256", digest(body)) != digest(body):
        raise ValueError("计划与其摘要不符，生成后被改动过")
    recorded = next((r["environment"] for r in reader.records()), None)
    if source and recorded and source["environment"] != recorded:
        raise ValueError(f"计划的目录来自 {source['environment']}，录制数据来自 {recorded}")
    return {"sha256": digest(body), "source": source, "universe_verified": False}


def build(root: Path, plan: dict, *, batch: int = 200_000, jobs: int = 1, effort=None) -> dict:
    """batch 为逐笔归并在内存中的条数，jobs 为进程数，都只影响耗时、内存与临时文件，不影响结果。effort 接收已封段的整段读取量。出错时不留临时文件。"""
    with tempfile.TemporaryDirectory(prefix="kqr-build-") as scratch, Pool(jobs) as pool:
        return _build(root, plan, batch, Path(scratch), pool, effort)


def _build(root: Path, plan: dict, batch: int, scratch: Path, pool: Pool, effort) -> dict:
    scans = []

    def first_pass(reader):
        scans.append(scan := Scan(pool, reader, plan["start_ns"], plan["end_ns"], others.add, frames.add))
        return scan.evidence()

    with _Extract(scratch / "others.gz") as others, _Extract(scratch / "trades.gz") as frames:
        evidence = verify_evidence(root, scan=first_pass)
    reader, scan = evidence.reader, scans[0]
    origin = _plan_source(plan, reader)
    damaged = [d for d in reader.damaged_spans() if f"damaged/{d['name']}" in evidence.files]  # 与已核对的快照同一边界
    bad_pages = []
    definitions, observations = merge_markets(others.records(), bad_pages)
    verdicts = scan.verdicts()
    candidates = lambda: heapq.merge(others.records(), frames.records(), key=lambda r: r["ingest_seq"])  # noqa: E731
    facts = ListDigest()
    with merge_trades(candidates, verdicts, batch) as trades:
        for key, fact in trades.facts():
            facts.add([list(key), fact])
    external = [r for r in others.records() if r["kind"] in ("batch_plan", "external_object")]
    judged = [(key, b) for key in sorted({plan_from_record(r).batch for r in external if r["kind"] == "batch_plan"}) for b in assess(external, key)]
    batches = [
        {"batch": list(key), "tier": b.visibility_tier, "available_at_ns": b.available_at_ns, "missing": list(b.missing), "blocked": b.blocked,
         "inputs": [i["blob_sha256"] for i in b.inputs], "rejected": [[why, r["raw_ref"]] for why, r in b.rejected]}
        for key, b in judged
    ]  # fmt: skip
    pairs = lambda d: [[list(k), v] for k, v in sorted(d.items())]  # noqa: E731
    out = {
        "plan": origin,
        "segments": reader.segments,
        "evidence_sha256": digest(evidence.files),
        "damaged": damaged,
        "tables_sha256": {
            "definitions": digest(pairs(definitions)),
            "observations": digest([{**o, "key": list(o["key"])} for o in observations]),
            "trades": facts.hexdigest(),
            "trade_evidence": trades.evidence_sha256,
            "trade_conflicts": digest([{**e, "key": list(e["key"])} for e in trades.conflicts]),
            "batches": digest(batches),
        },
        "counts": {"definitions": len(definitions), "trades": facts.count, "trade_evidence": trades.evidence_count, "trade_conflicts": len(trades.conflicts), "batches": len(batches)},
        "rejected_records": bad_pages + trades.rejected,
        "external": weather_coverage(others.records, judged, plan.get("weather"), plan["start_ns"], plan["end_ns"]),
        "catalog_runs": {k: {**v, "tickers": len(v["tickers"]), "observed": len(v["observed"]), "pages": {s: len(p) for s, p in v["pages"].items()}} for k, v in sorted(verify_runs(others.records()).items())},
        "quality": quality_report(reader.records, plan, damaged, verdicts, others.records, scan),
    }
    if effort:
        effort(scan.effort())
    return {**out, "build_sha256": digest(out)}


def _safe_output(out: Path, data_dir: Path) -> None:
    """报告只能新建，且不能落在采集目录或其任一子目录的真实位置之内。"""
    if os.path.lexists(out):
        raise ValueError("输出文件已存在，不覆盖")
    guarded = [data_dir, *(p for p in data_dir.iterdir() if p.is_dir())]
    if any(parent.samefile(g) for parent in out.absolute().parent.resolve(strict=True).joinpath("x").parents for g in guarded):
        raise ValueError("报告不能写入采集目录")


def _publish(out: Path, text: str) -> None:
    """先写临时文件再以硬链接发布：目标已存在则失败，中断不会留下半份报告。"""
    tmp = out.with_name(f".{uuid.uuid4()}.tmp")
    try:
        with open(tmp, "x") as f:
            f.write(text)
            f.flush()
            sync(f.fileno())
        os.link(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="由原始段重建标准层摘要与质量报告")
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--weather-config", type=Path, help="天气采集所用的同一份配置；给出后报告会列出应有而没有的数据")
    p.add_argument("--environment", choices=["prod", "synthetic"], help="与 --weather-config 同时给出")
    p.add_argument("--jobs", type=int, default=1, help="读取原始段的进程数，不影响结果。与录制同机运行时须给录制留出处理器")
    a = p.parse_args(argv)
    if (a.weather_config is None) != (a.environment is None):
        p.error("--weather-config 与 --environment 必须同时给出")
    try:
        _safe_output(a.out, a.data_dir)
        plan = json.loads(a.plan.read_text())
        if a.weather_config:
            plan["weather"] = {"environment": a.environment, "config": json.loads(a.weather_config.read_text())}
        efforts = []
        result = build(a.data_dir, plan, jobs=a.jobs, effort=efforts.append)
        _publish(a.out, json.dumps(result, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    except (StoreFailed, BrokenProcessPool, ValueError, KeyError, TypeError, OSError) as e:
        print(f"重建中止：{type(e).__name__}: {e}", file=sys.stderr)
        return 1
    if unlisted := result["external"].get("unlisted_products"):
        print(f"警告：{len(unlisted)} 份日报没有对应的产品列表，可能由早期版本采集，该目录的日报覆盖未知", file=sys.stderr)
    print(f"已封段整段读取量（不含段头预读、对象与损坏文件的核对，非物理磁盘读取量）：{json.dumps(efforts[0])}", file=sys.stderr)
    t = result["quality"]["total"]
    print(f"build_sha256={result['build_sha256']} coverage_ppm={t['coverage_ppm']} unknown_gap_ns={t['unknown_gap_ns']} damaged={len(result['damaged'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
