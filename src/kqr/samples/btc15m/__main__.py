"""KXBTC15M 研究样本的命令行。目前只接合成输入；真实输入须在授权环境另接，不在公开仓库。

  PYTHONPATH=src python -m kqr.samples.btc15m build --out <新目录> [--quarters 12] [--days 1] [--seed 1] [--clean]
  PYTHONPATH=src python -m kqr.data report <样本目录>/dataset        核对摘要并给出覆盖报告

build 写出 dataset（决策侧）与 labels（标签），二者应分开授权，另有 coverage.json（含事后核对，不得作为特征）。
退出码：0 完成；1 输入或目录不可用。
"""

import argparse
import json
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path
from uuid import uuid4

from kqr.data.report import coverage
from kqr.data.store import Dataset, publish, write
from kqr.data.vault import write_labels
from kqr.data.view import build
from kqr.samples.btc15m import synthetic
from kqr.samples.btc15m.slices import Btc15m, audit_summary, index_facts, label_rows, universe


def _parser() -> argparse.ArgumentParser:
    a = argparse.ArgumentParser(prog="python -m kqr.samples.btc15m", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = a.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="构建合成样本")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--quarters", type=int, default=len(synthetic.SCENARIOS), help="每天的刻钟数")
    b.add_argument("--days", type=int, default=1)
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--jobs", type=int, default=1)
    b.add_argument("--clean", action="store_true", help="不加入任何异常，用于核对校准")
    return a


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        _say(make(args.out, quarters=args.quarters, seed=args.seed, days=args.days, scenarios=("normal",) if args.clean else synthetic.SCENARIOS, jobs=args.jobs))
    except (OSError, ValueError) as e:
        print(f"失败: {e}", file=sys.stderr)
        return 1
    return 0


def make(out: Path, *, jobs: int = 1, **params) -> dict:
    """由合成环境写出样本、标签与覆盖报告。三者一批发布，任何一步失败都不留下目录。"""
    if out.exists():
        raise FileExistsError(f"{out} 已存在，不覆盖")
    w = synthetic.world(**params)
    rows, m = universe(synthetic.ENVIRONMENT, w.plan, w.contracts()), synthetic.manifest(w, seed=params.get("seed", 1), commit=_commit())
    labels = label_rows(synthetic.ENVIRONMENT, w.plan, w.contracts(), w.results)
    tmp = out.with_name(f".{out.name}.{uuid4().hex}.tmp")
    tmp.mkdir(parents=True)
    try:
        write(tmp / "dataset", m, Btc15m().features, rows, build(rows, partial(_open, params), m.snapshot_id, jobs=jobs))
        write_labels(tmp / "labels", labels)
        d = Dataset(tmp / "dataset")
        report = coverage(d) | {"index_seconds_after_the_fact": audit_summary(d.slices(columns=()), index_facts(w.ticks, synthetic.ENVIRONMENT))}
        (tmp / "coverage.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        publish(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return {k: report[k] for k in ("snapshot_id", "samples", "selected", "excluded", "groups", "utc_days")}


def _open(params: dict):
    return synthetic.world(**params).open()


def _commit() -> str:
    done = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else "unknown"


def _say(value) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.exit(main())
