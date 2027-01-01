"""数据集的写出与读回。

prediction/ 只含决策时可知的内容，可单独交给预测端；evaluation/ 含标签、覆盖报告与输入摘要，都是事后信息，只给评估端。
"""

import json
import os
import shutil
import uuid
from pathlib import Path

import kqr
from kqr.core.canonical import digest, sha256
from kqr.core.durable import sync
from kqr.weather.config import Study
from kqr.weather.sources import InputRejected

PREDICTION = {"universe": ("sample_id",), "features": ("sample_id",), "predictions": ("sample_id", "model"), "traces": ("sample_id",)}
LABELS = {"labels": ("group_id",)}
CODE = ("core", "external", "catalog", "ingest", "standard/relay.py", "models/interface.py", "models/weather_high", "weather")


SHARED = (*CODE, "data")
EVALUATION = (*(c for c in SHARED if c != "models/interface.py" and c != "models/weather_high"), "models", "research", "book")


def sources(parts: tuple[str, ...] = CODE) -> list[Path]:
    """参与计算的全部源文件。"""
    root = Path(kqr.__file__).parent
    return [p for part in parts for p in ([root / part] if part.endswith(".py") else sorted((root / part).rglob("*.py")))]


def code_sha256(parts: tuple[str, ...] = CODE) -> str:
    """同一输入换了代码，结果可能不同，因此写进清单。"""
    root = Path(kqr.__file__).parent
    return digest({str(p.relative_to(root)): sha256(p.read_bytes()) for p in sources(parts)})


def target(out: Path, environment: str, guarded: list[Path]) -> Path:
    if os.path.lexists(out):
        raise InputRejected("输出目录已存在，不覆盖")
    parent = out.absolute().parent.resolve(strict=True)
    above = (parent, *parent.parents)
    if any(p.samefile(g) for p in above for g in guarded):
        raise InputRejected("输出不能写入采集目录")
    outside_git(parent, environment)
    return parent / out.name


def outside_git(path: Path, environment: str) -> None:
    if environment != "synthetic" and any((p / ".git").exists() for p in (path, *path.parents)):
        raise InputRejected("非合成数据的输出不能写进 Git 工作区")


def write(out: Path, s: Study, inputs: list[dict], tables: dict) -> dict:
    """先写临时目录再改名发布，中断不留下半份。返回清单。"""
    tmp = out.with_name(f".{uuid.uuid4()}.tmp")
    try:
        prediction = _prediction(s, tables, _tables(tmp / "prediction", PREDICTION, tables))
        sealed = _put(tmp / "prediction/manifest.json", _pretty(prediction), 1)["sha256"]
        files = _tables(tmp / "evaluation", LABELS, tables)
        files["coverage"] = _put(tmp / "evaluation/coverage.json", _line(tables["coverage"]) + "\n", 1)
        evaluation = _evaluation(s, inputs, tables, files, sealed, prediction["usable_for_prediction"])
        _put(tmp / "evaluation/manifest.json", _pretty(evaluation), 1)
        os.rename(tmp, out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"prediction": prediction, "evaluation": evaluation}


def _tables(folder: Path, keys: dict, tables: dict) -> dict:
    files = {}
    for name, key in keys.items():
        rows = tables[name]
        if len({tuple(r[k] for k in key) for r in rows}) != len(rows):
            raise ValueError(f"{name} 主键重复")
        files[name] = _put(folder / f"{name}.jsonl", "".join(_line(r) + "\n" for r in rows), len(rows))
    return files


def _pretty(d: dict) -> str:
    return json.dumps(d, ensure_ascii=False, indent=1, sort_keys=True) + "\n"


def write_evaluation(out: Path, report: dict, rows: list[dict], about: dict) -> dict:
    """报告与逐样本结果。逐样本结果含标签，只供事后核对，不得作为预测输入。"""
    tmp = out.with_name(f".{uuid.uuid4()}.tmp")
    try:
        files = {
            "report": _put(tmp / "report.json", json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True, allow_nan=False) + "\n", 1),
            "samples": _put(tmp / "samples.jsonl", "".join(_line(r) + "\n" for r in rows), len(rows)),
        }
        manifest = {**about, "code_sha256": code_sha256(EVALUATION), "files": files}
        _put(tmp / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True) + "\n", 1)
        os.rename(tmp, out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return manifest


def _line(row) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _put(path: Path, text: str, rows: int) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        sync(f.fileno())
    return {"rows": rows, "sha256": sha256(text)}


def _prediction(s: Study, tables: dict, files: dict) -> dict:
    """不写输入摘要：它随截止之前的结算而变，会把事后信息带给预测端。"""
    layer = {x["sample_id"]: x["layer"] for x in tables["universe"]}
    done = [layer[r["sample_id"]] for r in tables["predictions"] if r["status"] == "predicted"]
    return {
        "schema_version": s.schema_version, "environment": s.environment, "config": s.raw, "config_sha256": digest(s.raw), "code_sha256": code_sha256(), "tables": files,
        "primary_keys": {k: list(v) for k, v in PREDICTION.items()}, "usable_for_prediction": {k: done.count(k) for k in sorted(set(layer.values()))},
    }  # fmt: skip


def _evaluation(s: Study, inputs: list[dict], tables: dict, files: dict, sealed: str, usable: dict) -> dict:
    """inputs 随采集目录增长而变；各表只取决于截止时刻之前的记录、配置与代码。"""
    return {
        "schema_version": s.schema_version, "environment": s.environment, "prediction_manifest_sha256": sealed, "inputs": inputs, "tables": files, "primary_keys": {k: list(v) for k, v in LABELS.items()},
        "data_state": {
            "deployed": "unknown",  # 录制是否在运行，数据集本身无从得知
            "recorded_batches": sum(b["status"] == "usable" for b in tables["coverage"]["recorded"]["batches"]),
            "rebuildable": True,
            "usable_for_prediction": usable,
            "usable_for_fill_simulation": "unknown",  # 本数据集不含盘口
        },
    }  # fmt: skip


class _Side:
    """读回一侧并按清单核对。root 为该侧目录，另一侧不在也能读。"""

    def __init__(self, root: Path):
        self.root = root
        try:
            self.sealed = (root / "manifest.json").read_bytes()
            self.manifest = json.loads(self.sealed)
            self._files = self.manifest["tables"]
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise InputRejected(f"数据集清单不可读: {type(e).__name__}") from None

    def _text(self, file: str, name: str) -> str:
        try:
            text = (self.root / file).read_text(encoding="utf-8")
        except (OSError, ValueError):
            raise InputRejected(f"{name} 不可读") from None
        if name not in self._files or sha256(text) != self._files[name]["sha256"]:
            raise InputRejected(f"{name} 与清单不符，生成后被改动过")
        return text

    def _rows(self, name: str) -> list[dict]:
        return [json.loads(x) for x in self._text(f"{name}.jsonl", name).splitlines()]


class Dataset(_Side):
    """预测端。只认 prediction 目录里列明的几张表。"""

    def table(self, name: str) -> list[dict]:
        if name not in PREDICTION:
            raise InputRejected(f"{name} 不是预测一侧的表")
        return self._rows(name)


class Evaluation(_Side):
    """评估端。须与对应的 prediction 目录配套，否则拒绝。"""

    def __init__(self, root: Path, data: Dataset):
        super().__init__(root)
        if self.manifest.get("prediction_manifest_sha256") != sha256(data.sealed):
            raise InputRejected("评估目录与预测目录不是同一次生成")

    def labels(self) -> list[dict]:
        return self._rows("labels")

    def coverage(self) -> dict:
        return json.loads(self._text("coverage.json", "coverage"))
