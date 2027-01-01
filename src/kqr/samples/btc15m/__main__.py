"""KXBTC15M 研究样本的命令行。目前只接合成输入；真实输入须在授权环境另接，不在公开仓库。

  PYTHONPATH=src python -m kqr.samples.btc15m build --out <新目录> [--quarters 12] [--days 1] [--seed 1] [--clean] [--proposed]
  PYTHONPATH=src python -m kqr.data report <样本目录>/dataset        核对摘要并给出覆盖报告
  PYTHONPATH=src python -m kqr.samples.btc15m compare --root <样本目录，至少 14 天> --out <新目录>

build 写出 dataset（决策侧）与 labels（标签），二者应分开授权，另有 coverage.json（含事后核对，不得作为特征）。
另有 synthetic.json，写明如何重建同一个合成环境。
compare 写出逐样本预测 predictions.parquet、概率报告 report.json 与执行后报告 execution.json，两份报告互不引用。映射待核准的样本只比较概率，不回放。
退出码：0 完成；1 输入或目录不可用；3 比较完成，但样本不足以给出区间。
"""

import argparse
import json
import sys
from functools import partial
from pathlib import Path
from uuid import uuid4

from kqr.data.report import coverage
from kqr.data.store import Dataset, discard, publish, write
from kqr.data.view import build
from kqr.samples.btc15m import develop, synthetic
from kqr.samples.btc15m.labels import RULES, write_rules, write_settled
from kqr.samples.btc15m.slices import Btc15m, audit_summary, index_facts, label_rows, mapping_counts, universe

WORLD = "synthetic.json"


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
    b.add_argument("--proposed", action="store_true", help="假定规则映射尚待核准：只生成探索样本，逐行带映射状态")
    d = sub.add_parser("compare", help="三个模型的同样本对照：概率与执行后指标")
    d.add_argument("--root", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--seed", type=int, default=1)
    d.add_argument("--table", action="store_true", help="另加表格基线，须先按 requirements-ml.txt 安装可选依赖")
    return a


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "compare":
            return _compared(develop.run(args.root, args.out, seed=args.seed, world=_world(args.root), table=args.table))
        _say(make(args.out, quarters=args.quarters, seed=args.seed, days=args.days, scenarios=("normal",) if args.clean else synthetic.SCENARIOS, jobs=args.jobs, **({"mapping": "proposed"} if args.proposed else {})))
    except (ImportError, OSError, ValueError) as e:
        print(f"失败: {e}", file=sys.stderr)
        return 1
    return 0


def make(out: Path, *, jobs: int = 1, **params) -> dict:
    """由合成环境写出样本、标签与覆盖报告。三者一批发布，任何一步失败都不留下目录。"""
    if out.exists():
        raise FileExistsError(f"{out} 已存在，不覆盖")
    w = synthetic.world(**params)
    rows, m = universe(synthetic.ENVIRONMENT, w.plan, w.contracts(), exploratory=w.exploratory), synthetic.manifest(w, seed=params.get("seed", 1), commit=develop.code_version())
    labels = label_rows(synthetic.ENVIRONMENT, w.plan, w.contracts(), w.results, exploratory=w.exploratory)
    tmp = out.with_name(f".{out.name}.{uuid4().hex}.tmp")
    tmp.mkdir(parents=True)
    try:
        write(tmp / "dataset", m, Btc15m(exploratory=w.exploratory).features, rows, build(rows, partial(synthetic.opened, params), m.snapshot_id, exploratory=w.exploratory, jobs=jobs))
        write_rules(tmp / RULES, w.rules())
        write_settled(tmp / "labels", m.snapshot_id, labels, w.contracts(), exploratory=w.exploratory)
        d = Dataset(tmp / "dataset")
        report = coverage(d) | {"index_seconds_after_the_fact": audit_summary(d.slices(columns=()), index_facts(w.ticks, synthetic.ENVIRONMENT)), "mapping_status": mapping_counts(d)}
        (tmp / "coverage.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        (tmp / WORLD).write_text(json.dumps(params) + "\n", encoding="utf-8")
        publish(tmp, out)
    except BaseException as e:
        discard(tmp, e)
        raise
    return {k: report[k] for k in ("snapshot_id", "samples", "selected", "excluded", "groups", "utc_days")}


def _world(root: Path) -> synthetic.World | None:
    """重建构建样本时的合成环境，供回放。没有说明文件的只比较概率。"""
    path = root / WORLD
    if not path.exists():
        return None
    params = json.loads(path.read_text(encoding="utf-8"))
    return synthetic.world(**params | {"scenarios": tuple(params.get("scenarios", synthetic.SCENARIOS))})


def _compared(report: dict) -> int:
    short = {n: r.get("log_loss", {}).get("mean") for n, r in report["models"].items()}
    _say({k: report[k] for k in ("status", "note", "universe", "withheld")} | {"log_loss": short})
    return 0 if all(x is not None for x in short.values()) and short else 3


def _say(value) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.exit(main())
