"""天气研究线的命令。只读采集目录，不联网，不需要密钥。

    PYTHONPATH=src python -m kqr.weather synthetic --out <目录>
    PYTHONPATH=src python -m kqr.weather build --weather-dir <目录> --catalog-dir <目录> --config study.json --out <数据集>
    PYTHONPATH=src python -m kqr.weather trace --dataset <数据集> --sample <样本编号>

退出码: 0 完成；2 输入不合格，没有产出；3 已产出，但没有任何样本得到分桶概率，证据不足。
"""

import argparse
import json
import sys
import time
from pathlib import Path

from kqr.catalog.mappings import APPROVALS
from kqr.ingest.segments import StoreFailed
from kqr.weather import config, dataset, output, sources, story, synthetic


def _synthetic(a) -> int:
    if a.out.exists():
        raise sources.InputRejected("输出目录已存在，不覆盖")
    study = synthetic.write(a.out)
    (a.out / "study.json").write_text(json.dumps(study, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"已写出合成数据: {a.out}")
    return 0


def _build(a) -> int:
    s = config.parse(json.loads(a.config.read_text(encoding="utf-8")))
    if s.environment != "synthetic" and time.time_ns() < s.data_until_ns:
        raise sources.InputRejected("data_until 尚未到，记录还在到达，同一配置稍后重跑会得到不同结果")
    out = output.target(a.out, s.environment, [a.weather_dir, *a.catalog_dir])
    approvals = synthetic.approvals() if s.environment == "synthetic" else APPROVALS
    src = sources.load(a.weather_dir, a.catalog_dir, s, approvals)
    tables = dataset.build(s, src)
    manifest = output.write(out, s, src.inputs, tables)
    done = manifest["data_state"]["usable_for_prediction"]
    print(json.dumps({"out": str(out), "samples": len(tables["universe"]), "predicted": done, "past_cutoff": {i["role"]: i["past_cutoff"] for i in src.inputs}, "tables": {k: v["sha256"][:16] for k, v in manifest["tables"].items()}}, ensure_ascii=False))
    return 0 if sum(done.values()) else 3


def _trace(a) -> int:
    data = output.Dataset(a.dataset)
    rows = [{r["sample_id"]: r for r in data.table(t)} for t in ("universe", "traces")]
    if a.sample not in rows[0]:
        raise sources.InputRejected(f"没有样本 {a.sample}。编号形如 {next(iter(rows[0]), '（数据集为空）')}")
    print(story.render(*(r[a.sample] for r in rows)), end="")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="kqr.weather", description="天气研究线：重建站日样本、滚动预测与追溯")
    sub = p.add_subparsers(required=True)
    q = sub.add_parser("synthetic", help="写出合成采集目录与配置")
    q.add_argument("--out", required=True, type=Path)
    q.set_defaults(run=_synthetic)
    q = sub.add_parser("build", help="由采集目录重建数据集")
    q.add_argument("--weather-dir", required=True, type=Path)
    q.add_argument("--catalog-dir", required=True, type=Path, action="append", help="含目录页、系列页、条款的采集目录，可多次给出")
    q.add_argument("--config", required=True, type=Path)
    q.add_argument("--out", required=True, type=Path, help="新目录")
    q.set_defaults(run=_build)
    q = sub.add_parser("trace", help="打印一个样本从原始批次到概率的全过程")
    q.add_argument("--dataset", required=True, type=Path)
    q.add_argument("--sample", required=True)
    q.set_defaults(run=_trace)
    a = p.parse_args(argv)
    try:
        return a.run(a)
    except (sources.InputRejected, StoreFailed, ValueError, OSError) as e:
        print(f"输入不合格: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
