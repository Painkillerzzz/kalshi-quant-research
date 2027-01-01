"""训练产物：权重、预处理器与来源写进一个目录，重新装载时核对摘要。

权重一律是 NumPy 数组，不用 pickle，因此装载不会执行代码，也不绑定训练框架。摘要防误改，不防有意伪造。
"""

import io
import json
import platform
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from importlib import metadata
from pathlib import Path

import numpy as np

from kqr.core.canonical import digest, sha256
from kqr.learn.fixed import Arrays, fixed
from kqr.learn.training import Source, plain
from kqr.models.interface import ModelCard


def runtime() -> dict[str, str]:
    """影响数值结果的运行环境。"""
    out = {"python": platform.python_version(), "machine": platform.machine(), "system": platform.system()}
    for name in ("numpy", "torch"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


@dataclass(frozen=True)
class Artifact:
    model_id: str
    output: str  # 预测对象，与 PredictionRow.output 相同
    states: tuple[str, ...]  # 分类输出各列的含义与次序，首项约定为二元任务的正类；数值输出为空
    unit: str  # 数值输出的单位
    feature_version: str
    fold: int
    cutoff_ns: int  # 训练信息的截止时刻
    scope_sha256: str
    training_digest: str  # 样本键与目标
    training_samples: int
    snapshot_id: str
    seed: int
    config: Mapping[str, object]
    preps: Mapping[str, object]  # 各预处理器的 to_json，须含与模型相同的 scope_sha256、snapshot_id 与 feature_version
    arrays: Mapping[str, np.ndarray]
    code: str  # 训练所用提交
    environment: Mapping[str, str]
    ready_at_ns: int  # 程序实际训练完的时刻，与 cutoff_ns 是两回事
    exploratory: bool
    intake: Mapping[str, object] = field(default_factory=dict)  # 取样记录：实际样本与遍数、剔除原因、标签与输入的摘要。由开发集入口填写，为空即没有核对过

    def __post_init__(self):
        if any(not isinstance(a, np.ndarray) or a.dtype.kind not in "fiub" for a in self.arrays.values()):
            raise ValueError("权重须为数值数组")
        if bool(self.states) == bool(self.unit):
            raise ValueError("须恰有状态表与数值单位之一")
        if self.ready_at_ns < self.cutoff_ns:
            raise ValueError("训练完成早于信息截止")
        Source.of(self).require({f"预处理器 {k} ": p for k, p in self.preps.items()})
        for k in ("config", "preps", "environment", "intake"):  # 版本由内容算出，登记之后不能再变
            object.__setattr__(self, k, fixed(getattr(self, k)))
        object.__setattr__(self, "arrays", Arrays(self.arrays))

    def _meta(self) -> dict:
        row = {f.name: getattr(self, f.name) for f in fields(self)}
        arrays = {k: sha256(f"{a.dtype.str}{a.shape}".encode() + np.ascontiguousarray(a).tobytes()) for k, a in sorted(self.arrays.items())}
        return json.loads(json.dumps(row | {"arrays": arrays}, default=dict))

    @property
    def version(self) -> str:
        """不含完成时刻：同样的输入重跑得到同一版本号。"""
        return digest(plain({k: v for k, v in self._meta().items() if k != "ready_at_ns"}))

    def card(self) -> ModelCard:
        return ModelCard(
            self.model_id, self.version, "raw", self.feature_version, self.cutoff_ns, params_digest=digest(self._meta()["arrays"]),
            training_digest=self.training_digest, training_samples=self.training_samples, exploratory=self.exploratory,
        )  # fmt: skip

    def save(self, root: Path) -> None:
        root = Path(root)
        root.mkdir(parents=True, exist_ok=False)
        buffer = io.BytesIO()
        np.savez(buffer, **self.arrays)
        (root / "arrays.npz").write_bytes(buffer.getvalue())
        meta = self._meta()
        (root / "model.json").write_text(json.dumps(meta | {"sha256": digest(plain(meta))}, ensure_ascii=False, indent=1))

    @classmethod
    def load(cls, root: Path) -> "Artifact":
        meta = json.loads((Path(root) / "model.json").read_text())
        expected = meta.pop("sha256")
        with np.load(Path(root) / "arrays.npz", allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        out = cls(**meta | {"states": tuple(meta["states"]), "arrays": arrays})
        if digest(plain(out._meta())) != expected:
            raise ValueError("模型目录与其摘要不符")
        return out
