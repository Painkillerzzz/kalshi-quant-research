"""数据集的写出与读回。标签单独成目录，预测一侧的读取函数不接触它。"""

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

KEYS = {"universe": ("sample_id",), "features": ("sample_id",), "predictions": ("sample_id", "model"), "traces": ("sample_id",), "labels": ("group_id",)}
CODE = ("core", "external", "catalog", "ingest", "standard/relay.py", "models/interface.py", "models/weather_high", "weather")


def sources() -> list[Path]:
    """参与重建的全部源文件。"""
    root = Path(kqr.__file__).parent
    return [p for part in CODE for p in ([root / part] if part.endswith(".py") else sorted((root / part).rglob("*.py")))]


def code_sha256() -> str:
    """同一输入换了代码，结果可能不同，因此写进清单。"""
    root = Path(kqr.__file__).parent
    return digest({str(p.relative_to(root)): sha256(p.read_bytes()) for p in sources()})


def target(out: Path, environment: str, guarded: list[Path]) -> Path:
    if os.path.lexists(out):
        raise InputRejected("输出目录已存在，不覆盖")
    parent = out.absolute().parent.resolve(strict=True)
    above = (parent, *parent.parents)
    if any(p.samefile(g) for p in above for g in guarded):
        raise InputRejected("输出不能写入采集目录")
    if environment != "synthetic" and any((p / ".git").exists() for p in above):
        raise InputRejected("非合成数据的输出不能写进 Git 工作区")
    return parent / out.name


def write(out: Path, s: Study, inputs: list[dict], tables: dict) -> dict:
    """先写临时目录再改名发布，中断不留下半份。返回清单。"""
    tmp, files = out.with_name(f".{uuid.uuid4()}.tmp"), {}
    try:
        for name, key in KEYS.items():
            rows = tables[name]
            if len({tuple(r[k] for k in key) for r in rows}) != len(rows):
                raise ValueError(f"{name} 主键重复")
            files[name] = _put(tmp / ("labels" if name == "labels" else "") / f"{name}.jsonl", "".join(_line(r) + "\n" for r in rows), len(rows))
        files["coverage"] = _put(tmp / "coverage.json", _line(tables["coverage"]) + "\n", 1)
        manifest = _manifest(s, inputs, tables, files)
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


def _manifest(s: Study, inputs: list[dict], tables: dict, files: dict) -> dict:
    """inputs 随采集目录增长而变；tables 只取决于截止时刻之前的记录、配置与代码。"""
    done = [r for r in tables["predictions"] if r["status"] == "predicted"]
    layer = {x["sample_id"]: x["layer"] for x in tables["universe"]}
    return {
        "schema_version": s.schema_version, "environment": s.environment, "config": s.raw, "config_sha256": digest(s.raw), "code_sha256": code_sha256(), "inputs": inputs, "tables": files,
        "primary_keys": {k: list(v) for k, v in KEYS.items()},
        "data_state": {
            "deployed": "unknown",  # 录制是否在运行，数据集本身无从得知
            "recorded_batches": sum(b["status"] == "usable" for b in tables["coverage"]["recorded"]["batches"]),
            "rebuildable": True,
            "usable_for_prediction": {k: sum(layer[r["sample_id"]] == k for r in done) for k in sorted(set(layer.values()))},
            "usable_for_fill_simulation": "unknown",  # 本数据集不含盘口
        },
    }  # fmt: skip


class Dataset:
    """读回并按清单核对。labels 只在评估时显式调用。"""

    def __init__(self, root: Path):
        self.root = root
        try:
            self.manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            self._files = self.manifest["tables"]
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise InputRejected(f"数据集清单不可读: {type(e).__name__}") from None

    def table(self, name: str) -> list[dict]:
        if name not in KEYS or name == "labels":
            raise InputRejected(f"{name} 不是预测一侧的表")
        return self._rows(self.root / f"{name}.jsonl", name)

    def labels(self) -> list[dict]:
        return self._rows(self.root / "labels" / "labels.jsonl", "labels")

    def _rows(self, path: Path, name: str) -> list[dict]:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            raise InputRejected(f"{name} 不可读") from None
        if sha256(text) != self._files[name]["sha256"]:
            raise InputRejected(f"{name} 与清单不符，生成后被改动过")
        return [json.loads(x) for x in text.splitlines()]
