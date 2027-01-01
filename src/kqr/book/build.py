"""由原始段重建盘口标准层：PYTHONPATH=src python -m kqr.book.build --data-dir <目录> --out <新目录>

只读原始段，不联网，不需要密钥。相同的段、代码与 pyarrow 版本得到逐字节相同的输出。
输出含真实行情，只能放在所有者控制的机器上，不得提交到仓库。
"""

import argparse
import copy
import hashlib
import json
import marshal
import os
import shutil
import sys
import uuid
from pathlib import Path

import pyarrow

import kqr
from kqr.book.rebuild import rebuild_rows
from kqr.book.rules import BUILDER_SHA256
from kqr.book.tables import SCHEMA_VERSION, TableWriter
from kqr.build import _safe_output
from kqr.core.canonical import digest, sha256
from kqr.core.durable import sync
from kqr.ingest.evidence import verify_evidence
from kqr.ingest.segments import _fsync_dir


INPUT_FIELDS = {"segments", "evidence_sha256"}  # 其余清单字段都由构建得出


def code_sha256() -> str:
    root = Path(kqr.__file__).parent
    return digest({str(p.relative_to(root)): sha256(p.read_bytes()) for p in sorted(root.rglob("*.py"))})


def _checked(records):
    """逐条核对环境，并核对每一轮读到的内容相同。返回 (来源, 已见环境, 已见的最晚接收时刻, 收尾核对)。"""
    seen, through, rounds, started = set(), [None], [], []

    def source():
        started.append(1)
        content = hashlib.sha256()
        for r in records() if callable(records) else sorted(records, key=lambda r: r["ingest_seq"]):
            seen.add(r["environment"])
            if len(seen) > 1:
                raise ValueError(f"记录混有多个环境：{', '.join(sorted(seen))}")
            through[0] = r["received_at_ns"] if through[0] is None else max(through[0], r["received_at_ns"])
            content.update(marshal.dumps(r, 2))  # 版本 2 不含对象引用，字节只取决于内容；比转成文本快数倍
            yield r
        if rounds and content.digest() != rounds[0]:
            raise ValueError("数据源各轮给出的记录不同，无法确定盘口与截止时刻出自同一份输入")
        rounds.append(content.digest())  # 只计与首轮一致的，读取方吞掉上面的异常也不能发布

    def settle():
        if len(rounds) != len(started):
            raise ValueError("有一轮没有读到末尾或内容不同，未与首轮比对一致，不能发布")

    return source, seen, through, settle


def write_books(records, out: Path, damages=(), inputs: dict | None = None) -> dict:
    """重建并发布到新目录，返回清单。先写在旁边的临时目录，全部成功后改名；失败不留半份输出。"""
    if os.path.lexists(out):
        raise ValueError("输出目录已存在，不覆盖")
    # 先取副本再核对。读取记录会执行调用方的代码，此后不再碰调用方手里的对象
    given, damages = copy.deepcopy(dict(inputs or {})), copy.deepcopy(list(damages))
    if extra := set(given) - INPUT_FIELDS:
        raise ValueError(f"输入清单不能给出这些字段：{', '.join(sorted(extra))}")
    source, environments, through, settle = _checked(records)
    tmp = out.with_name(f".{uuid.uuid4()}.partial")
    tmp.mkdir(mode=0o700)
    writer, rows, places = TableWriter(tmp), {}, {}
    try:
        for table, row in rebuild_rows(source, damages):
            part = writer.add(table, row)
            rows[table] = rows.get(table, 0) + 1
            for kind in ("market", "lane"):
                if kind in row:
                    places.setdefault(kind, {}).setdefault(row[kind], set()).add(part)
        settle()
        manifest = {
            "schema_version": SCHEMA_VERSION, "environment": next(iter(environments), None), "records_through_ns": through[0], "segments": [], **given, "damaged": damages,
            "code_sha256": code_sha256(), "builder_sha256": BUILDER_SHA256, "pyarrow": pyarrow.__version__, "rows": dict(sorted(rows.items())), "files": writer.close(),
            **{f"{kind}s": {k: sorted(v) for k, v in sorted(places.get(kind, {}).items())} for kind in ("market", "lane")},
        }  # fmt: skip
        manifest["books_sha256"] = digest(manifest)
        with open(tmp / "manifest.json", "x") as f:
            f.write(json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
            f.flush()
            sync(f.fileno())
        for d in (*(p for p in tmp.rglob("*") if p.is_dir()), tmp):
            _fsync_dir(d)
        os.rename(tmp, out)
        _fsync_dir(out.parent)
    except BaseException:
        try:
            writer.abandon()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        raise
    return manifest


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="由原始段重建盘口标准层")
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="只能新建，不覆盖")
    a = p.parse_args(argv)
    try:
        _safe_output(a.out, a.data_dir)
        evidence = verify_evidence(a.data_dir)
        damaged = [d for d in evidence.reader.damaged_spans() if f"damaged/{d['name']}" in evidence.files]
        m = write_books(evidence.reader.records, a.out, damaged, {"segments": evidence.reader.segments, "evidence_sha256": digest(evidence.files)})
    except Exception as e:
        print(f"重建中止：{type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"books_sha256={m['books_sha256']} markets={len(m['markets'])} rows={sum(m['rows'].values())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
