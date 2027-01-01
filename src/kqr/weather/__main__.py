"""天气研究线的命令。只读采集目录，不联网，不需要密钥。

    PYTHONPATH=src python -m kqr.weather synthetic --out <目录>
    PYTHONPATH=src python -m kqr.weather build --weather-dir <目录> --catalog-dir <目录> --config study.json --out <数据集>
    PYTHONPATH=src python -m kqr.weather trace --dataset <数据集或其中的 prediction 目录> --sample <样本编号>
    PYTHONPATH=src python -m kqr.weather slices --weather-dir <目录> --catalog-dir <目录> --config study.json --commit <完整提交> --out <目录>    写成共享数据入口的数据集与标签，需要 pyarrow
    PYTHONPATH=src python -m kqr.weather evaluate --shared <slices 的输出> --weather-dir <目录> --catalog-dir <目录> --study study.json --books <盘口标准层> --config evaluation.json --registry <登记目录> --out <报告>    需要 pyarrow

退出码: 0 完成；2 输入不合格，没有产出；3 已产出，但证据不足：没有样本得到分桶概率，或没有足够的同样本结果可比较。
"""

import argparse
import json
import re
import sys
import time
import uuid
from pathlib import Path

from kqr.catalog.mappings import APPROVALS
from kqr.ingest.segments import StoreFailed
from kqr.weather import config, dataset, output, sources, story, synthetic


def _synthetic(a) -> int:
    if a.out.exists():
        raise sources.InputRejected("输出目录已存在，不覆盖")
    study = synthetic.write(a.out)
    (a.out / "study.json").write_text(json.dumps(study, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (a.out / "evaluation.json").write_text(json.dumps(synthetic.evaluation(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"已写出合成数据: {a.out}")
    return 0


def _ended(s: config.Study) -> None:
    if s.environment != "synthetic" and time.time_ns() < s.data_until_ns:
        raise sources.InputRejected("data_until 尚未到，记录还在到达，同一配置稍后重跑会得到不同结果")


def _approvals(s: config.Study):
    return synthetic.approvals() if s.environment == "synthetic" else APPROVALS


def _build(a) -> int:
    s = config.parse(json.loads(a.config.read_text(encoding="utf-8")))
    _ended(s)
    out = output.target(a.out, s.environment, [a.weather_dir, *a.catalog_dir])
    src = sources.load(a.weather_dir, a.catalog_dir, s, _approvals(s))
    tables = dataset.build(s, src)
    manifest = output.write(out, s, src.inputs, tables)
    done = manifest["prediction"]["usable_for_prediction"]
    print(json.dumps({"out": str(out), "samples": len(tables["universe"]), "predicted": done, "past_cutoff": {i["role"]: i["past_cutoff"] for i in src.inputs}, "tables": {k: v["sha256"][:16] for side in manifest.values() for k, v in side["tables"].items()}}, ensure_ascii=False))
    return 0 if sum(done.values()) else 3


def _trace(a) -> int:
    data = output.Dataset(a.dataset / "prediction" if (a.dataset / "prediction").is_dir() else a.dataset)
    rows = [{r["sample_id"]: r for r in data.table(t)} for t in ("universe", "traces")]
    if a.sample not in rows[0]:
        raise sources.InputRejected(f"没有样本 {a.sample}。编号形如 {next(iter(rows[0]), '（数据集为空）')}")
    print(story.render(*(r[a.sample] for r in rows)), end="")
    return 0


def _licenses(path: Path | None) -> dict:
    from kqr.data.manifest import License

    return {k: License(**v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()} if path else {}


def _slices(a) -> int:
    from kqr.data.manifest import USES, License, keeping  # 读写需要 pyarrow，其余命令不需要
    from kqr.data.store import discard, publish, write
    from kqr.data.vault import write_labels
    from kqr.data.view import build
    from kqr.weather import labels, slices

    s = config.parse(json.loads(a.config.read_text(encoding="utf-8")))
    _ended(s)
    if s.environment != "synthetic" and not re.fullmatch("[0-9a-f]{40}", a.commit):
        raise sources.InputRejected("须给出完整提交")
    out = output.target(a.out, s.environment, [a.weather_dir, *a.catalog_dir])
    if s.environment == "synthetic":
        licenses, current = {n: License(**dict.fromkeys(USES, "allowed"), basis="合成数据") for n in slices.SOURCES}, None
    else:
        licenses, current = _licenses(a.licenses), lambda: _licenses(a.licenses)  # 写的途中登记可能改变，每次核对都重新读取
    permit = keeping([s.environment], {*slices.SOURCES, *labels.SOURCES}, current)
    permit()
    src = sources.load(a.weather_dir, a.catalog_dir, s, _approvals(s))
    samples = dataset.collect(s, src)
    universe = slices.universe(s, src, samples)
    if not universe:
        print("截止之前没有任何决策，证据不足", file=sys.stderr)
        return 3
    m, extractor = slices.manifest(s, src, universe, a.commit, licenses), slices.WeatherExtractor(s)
    tmp = out.with_name(f".{out.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.mkdir()
        made = write(tmp / "dataset", m, extractor.features, universe, build(universe, lambda: (extractor, slices.tables(src)), m.snapshot_id), partition_ns=30 * 24 * sources.H, licenses=current)
        found = write_labels(tmp / "labels", *labels.rows(s, src, samples), sources=labels.SOURCES, licenses=current)
        (tmp / "held.json").write_text(json.dumps(labels.held(s, src, samples), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        permit()  # 两侧写完期间任一来源都可能被撤回，到位之前全部重新核对
        publish(tmp, out)
    except BaseException as e:
        discard(tmp, e)
        raise
    print(json.dumps({"out": str(out), "samples": made["samples"], "slices": made["slices"], "snapshot_id": m.snapshot_id, **found}, ensure_ascii=False))
    return 0 if made["slices"] else 3


def _evaluate(a) -> int:
    from kqr.research.registry import Registry
    from kqr.weather import evaluate

    s = config.parse(json.loads(a.study.read_text(encoding="utf-8")))
    plan = evaluate.parse(json.loads(a.config.read_text(encoding="utf-8")), s)
    out = output.target(a.out, s.environment, [a.weather_dir, *a.catalog_dir, a.shared, *([a.books] if a.books else [])])
    output.outside_git(a.registry.absolute(), s.environment)
    books = evaluate.open_books(a.books, s.environment)
    src = sources.load(a.weather_dir, a.catalog_dir, s, _approvals(s))
    snapshot, vault = evaluate.opened(a.shared, s, src, None if s.environment == "synthetic" else lambda: _licenses(a.licenses))
    a.registry.mkdir(parents=True, exist_ok=True)
    with Registry(a.registry / "registry.sqlite", sealed=a.registry / "sealed") as registry:
        report, rows = evaluate.run(s, src, vault, plan, registry, books, seed=a.seed, code=output.code_sha256(output.EVALUATION))
    about = {
        "schema_version": evaluate.VERSION, "environment": s.environment, "experiment_id": plan.experiment.experiment_id, "params": plan.params, "seed": a.seed, "inputs": src.inputs,
        "snapshot_id": snapshot, "books_sha256": books.manifest["books_sha256"] if books else None,
    }  # fmt: skip
    output.write_evaluation(out, report, rows, about)
    enough, universe = evaluate.sufficient(report), report["probability"]["universe"]
    print(json.dumps({"out": str(out), "samples": len(rows), "market_decisions": universe["market_decisions"], "common_scored": universe.get("common_scored", 0), "sufficient": enough}, ensure_ascii=False))
    return 0 if enough else 3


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
    q = sub.add_parser("slices", help="写成共享数据入口的数据集与标签")
    q.add_argument("--weather-dir", required=True, type=Path)
    q.add_argument("--catalog-dir", required=True, type=Path, action="append")
    q.add_argument("--config", required=True, type=Path)
    q.add_argument("--commit", required=True, help="生成代码的完整提交，写进快照标识")
    q.add_argument("--licenses", type=Path, help="许可登记，JSON：来源到各用途状态与依据。真实数据必给：任一来源不准许本地使用与留存即不写出")
    q.add_argument("--out", required=True, type=Path, help="新目录，其中 dataset 为决策侧内容，labels 为标签")
    q.set_defaults(run=_slices)
    q = sub.add_parser("trace", help="打印一个样本从原始批次到概率的全过程")
    q.add_argument("--dataset", required=True, type=Path)
    q.add_argument("--sample", required=True)
    q.set_defaults(run=_trace)
    q = sub.add_parser("evaluate", help="与简单预报、市场中价在同一批样本上比较")
    q.add_argument("--shared", required=True, type=Path, help="slices 的输出目录")
    q.add_argument("--study", required=True, type=Path, help="生成它所用的配置")
    q.add_argument("--licenses", type=Path, help="现行许可登记，真实数据必须给出。拟合属于训练，任一来源不准许即拒绝")
    q.add_argument("--weather-dir", required=True, type=Path)
    q.add_argument("--catalog-dir", required=True, type=Path, action="append")
    q.add_argument("--books", type=Path, help="盘口标准层，由 kqr.book.build 生成。不给出时市场中价一律放弃")
    q.add_argument("--config", required=True, type=Path)
    q.add_argument("--registry", required=True, type=Path, help="实验登记目录，不存在则新建。反复运行须用同一个，否则尝试次数会少计")
    q.add_argument("--out", required=True, type=Path, help="新目录")
    q.add_argument("--seed", type=int, default=0)
    q.set_defaults(run=_evaluate)
    a = p.parse_args(argv)
    try:
        return a.run(a)
    except (sources.InputRejected, StoreFailed, ValueError, OSError) as e:
        print("\n".join([f"输入不合格: {e}", *getattr(e, "__notes__", ())]), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
