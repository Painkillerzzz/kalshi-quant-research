"""把决策切片写成可重复构建的 Parquet 目录，并给出清单与覆盖表。

目录（按收盘所在 UTC 日分区）：
  universe/   计划内的每个刻钟，含未观测到挂牌的
  features/   每份合约七行，宽表；每个特征另有 __reason、__available_at_ns、__tier、__evidence 四列
  sequences/  同一 sample_id 的指数、盘口、逐笔序列，按 manifest.json 的 shapes 还原成数组
  posterior/  事后核对，不得进入特征
  labels/     交易所终态，单独存放；训练方在切分之后才按 entity 连接
  coverage.json、manifest.json

相同输入、口径与代码得到逐字节相同的文件。目录已存在时拒绝写入，重跑请换目录或先自行删除。
"""

import json
import shutil
import subprocess
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, fields
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from kqr.core.canonical import sha256
from kqr.models.btc15m.inputs import SECOND
from kqr.samples.btc15m.slices import LENGTH_S, REMAINING_S, TASK, Planned, Posterior, Sequences, Slice, Source, Spec, audit, build, feature_specs

SCHEMA = "btc15m-dataset/1"
I, T, B = pa.int64(), pa.string(), pa.bool_()
KEY = {"sample_id": T, "environment": T, "entity": T, "group_id": T, "ticker": T, "close_ns": I, "remaining_s": I, "decision_ns": I}
SCALAR = {"trades_dropped"}


def _schema(**columns) -> pa.Schema:
    return pa.schema([pa.field(k, v) for k, v in columns.items()])


def schemas(spec: Spec) -> dict[str, pa.Schema]:
    cells = {}
    for f in feature_specs(spec):
        cells |= {f.name: I, f"{f.name}__reason": T, f"{f.name}__available_at_ns": I, f"{f.name}__tier": T, f"{f.name}__evidence": pa.list_(T)}
    series = {f.name: I if f.name in SCALAR else pa.list_(T if f.name == "book_reason" else I) for f in fields(Sequences)}
    return {
        "universe": _schema(environment=T, entity=T, ticker=T, close_ns=I, status=T, in_maintenance=B, absence_evidence=T),
        "features": _schema(**KEY, abandoned=T, **cells),
        "sequences": _schema(**KEY, **series),
        "posterior": _schema(close_ns=I, **{f.name: T if f.name in ("sample_id", "scope") else I for f in fields(Posterior)}),
        "labels": _schema(environment=T, entity=T, ticker=T, close_ns=I, status=T, result=T, value_e2=I, settled_ns=I, known_at_ns=I, evidence_id=T),
    }


def _key(s: Slice) -> dict:
    return {k: getattr(s, k) for k in KEY}


def feature_row(s: Slice) -> dict:
    row = _key(s) | {"abandoned": s.abandoned}
    for name, c in s.cells.items():
        row |= {name: c.value, f"{name}__reason": c.reason, f"{name}__available_at_ns": c.available_at_ns, f"{name}__tier": c.tier, f"{name}__evidence": list(c.evidence_ids)}
    return row


def sequence_row(s: Slice) -> dict:
    return _key(s) | {k: list(v) if isinstance(v, tuple) else v for k, v in vars(s.sequences).items()}


def label_rows(environment: str, plan: Sequence[Planned], results: Iterable) -> list[dict]:
    """每个已挂牌的刻钟一行。没有终态的写 unsettled，不省略。"""
    found = {}
    for r in results:
        if found.setdefault(r.ticker, r) != r:
            raise ValueError(f"{r.ticker} 有两份不同的结果")
    rows = []
    for p in plan:
        if p.ticker is None:
            continue
        r = found.pop(p.ticker, None)
        settled = r is not None and r.result is not None
        if settled and not (r.evidence_id and r.known_at_ns >= r.settled_ns >= 0):
            raise ValueError(f"{p.ticker} 的结果缺少证据或时刻倒置")
        rows.append({"environment": environment, "entity": p.entity, "ticker": p.ticker, "close_ns": p.close_ns, "status": "settled" if settled else "unsettled",
                     "result": r.result if settled else None, "value_e2": r.value_e2 if settled else None, "settled_ns": r.settled_ns if settled else None,
                     "known_at_ns": r.known_at_ns if settled else None, "evidence_id": r.evidence_id if settled else None})  # fmt: skip
    if found:
        raise ValueError(f"有 {len(found)} 份结果不属于计划内的合约")
    return rows


def coverage(plan: Sequence[Planned], slices: Sequence[Slice], audits: Sequence[Posterior], labels: Sequence[dict]) -> dict:
    """分母是计划内的全部样本。没有样本时写明证据不足，不给出零。"""
    at = {d: [s for s in slices if s.remaining_s == d] for d in REMAINING_S}
    remaining = {s.sample_id: s.remaining_s for s in slices}
    later: dict = defaultdict(Counter)
    for a in audits:
        later[f"{a.scope}:{remaining[a.sample_id]}"].update({k: getattr(a, k) for k in ("visible", "conflict", "late", "never", "unproven", "not_due")})
    return {
        "quarters": {"planned": len(plan), **dict(sorted(Counter(p.status for p in plan).items())), "in_maintenance": sum(p.in_maintenance for p in plan)},
        "labels": dict(sorted(Counter(x["status"] for x in labels).items())),
        "samples": len(slices),
        "independent_groups": len({s.group_id for s in slices}),
        "evidence": "sufficient_to_describe" if any(s.abandoned is None for s in slices) else "insufficient",
        "by_remaining_s": {
            str(d): {
                "expected": len(rows), "abandoned": dict(sorted(Counter(s.abandoned for s in rows if s.abandoned).items())),
                "missing": {n: dict(sorted(c.items())) for n in (rows[0].cells if rows else ()) if (c := Counter(s.cells[n].reason for s in rows if s.cells[n].reason))},
            }
            for d, rows in at.items()
        },
        "index_seconds_after_the_fact": {k: dict(v) for k, v in later.items()},
    }  # fmt: skip


def write(out: Path, source: Source, plan: Sequence[Planned], results: Iterable, spec: Spec, *, origin: dict) -> dict:
    """origin 记录输入来源、许可、版本与种子，原样写入清单。全部写完才改名到位，中断不会留下看似完整的目录。"""
    if out.exists():
        raise FileExistsError(f"{out} 已存在")
    slices = build(source, plan, spec)
    audits = [a for s in slices for a in audit(source, s, spec)]
    labels = label_rows(source.environment, plan, results)
    close = {s.sample_id: s.close_ns for s in slices}
    rows = {
        "universe": [{"environment": source.environment, "entity": p.entity, "ticker": p.ticker, "close_ns": p.close_ns, "status": p.status, "in_maintenance": p.in_maintenance, "absence_evidence": p.absence_evidence} for p in plan],
        "features": [feature_row(s) for s in slices],
        "sequences": [sequence_row(s) for s in slices],
        "posterior": [{"close_ns": close[a.sample_id], **asdict(a)} for a in audits],
        "labels": labels,
    }
    report = coverage(plan, slices, audits, labels)
    temporary = out.with_name(out.name + ".partial")
    if temporary.exists():
        raise FileExistsError(f"上次构建中断，请核对后删除 {temporary}")
    temporary.mkdir(parents=True)
    try:
        files = {}
        for table, schema in schemas(spec).items():
            days = defaultdict(list)
            for r in rows[table]:
                days[datetime.fromtimestamp((r["close_ns"] - 1) // SECOND, UTC).date().isoformat()].append(r)
            for day, part in sorted(days.items()):
                name = f"{table}/day={day}/part-0.parquet"
                (temporary / name).parent.mkdir(parents=True)
                pq.write_table(pa.Table.from_pylist(part, schema), temporary / name, compression="zstd")
                files[name] = {"rows": len(part), "sha256": sha256((temporary / name).read_bytes())}
        _json(temporary / "coverage.json", report)
        files["coverage.json"] = {"rows": None, "sha256": sha256((temporary / "coverage.json").read_bytes())}
        manifest = {
            "schema": SCHEMA, "task": TASK, "environment": source.environment, "code": code_version(), "origin": origin,
            "closes_ns": [plan[0].close_ns, plan[-1].close_ns] if plan else None, "contract_length_s": LENGTH_S, "remaining_s": list(REMAINING_S),
            "spec": asdict(spec), "definition": spec.version, "positive_class": "yes：结算均值不低于目标价",
            "features": [asdict(f) for f in feature_specs(spec)],
            "shapes": {"index_*": [spec.index_steps], "book_reason": [spec.book_steps], "book_levels": [spec.book_steps, 2],
                       "book_price_e4": [spec.book_steps, 2, spec.levels], "book_count_e2": [spec.book_steps, 2, spec.levels], "trade_*": ["变长"]},
            "axes": {"side": ["bid", "ask"], "index_state": ["missing", "observed", "conflict"]},
            "files": files,
        }  # fmt: skip
        _json(temporary / "manifest.json", manifest)
        temporary.rename(out)
    except BaseException:
        shutil.rmtree(temporary)
        raise
    return json.loads((out / "manifest.json").read_text())


def _json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")


def code_version() -> dict:
    """提交号，以及样本与模型两个包的源文件摘要：工作区有未提交改动时，仅凭提交号不能确定代码。"""
    here = Path(__file__).parent
    done = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True)
    sources = sorted([*here.glob("*.py"), *(here.parents[1] / "models/btc15m").glob("*.py")])
    return {"commit": done.stdout.strip() if done.returncode == 0 else None, "source_sha256": sha256("".join(f"{p.parent.parent.name}/{p.name}:{sha256(p.read_bytes())}\n" for p in sources))}


def verify(root: Path) -> dict:
    """逐个文件核对摘要，返回清单。"""
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["schema"] != SCHEMA:
        raise ValueError(f"不支持的版本 {manifest['schema']}")
    present = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} - {"manifest.json"}
    if present != set(manifest["files"]):
        raise ValueError("文件与清单不一致")
    if bad := [n for n, f in manifest["files"].items() if sha256((root / n).read_bytes()) != f["sha256"]]:
        raise ValueError(f"摘要不符: {bad}")
    return manifest


def read(root: Path, table: str, columns: list[str] | None = None) -> pa.Table:
    """一张表的全部分区。labels 与 posterior 须由调用方显式点名。"""
    parts = sorted((root / table).glob("day=*/part-0.parquet"))
    if not parts:
        raise ValueError(f"{table} 没有数据")
    return pa.concat_tables([pq.ParquetFile(p).read(columns) for p in parts])
