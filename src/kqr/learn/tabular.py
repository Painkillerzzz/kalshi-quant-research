"""决策切片到特征矩阵。预处理只在训练段拟合，结果与行序、分批无关，可保存并核对摘要。

两种写法：linear 填补中位数、标准化、独热，并另列缺失指示；tree 保留 NaN 与类别编号，交给树模型自行处理。
不在词表内的类别走“未知”，不与缺失混同。
"""

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

import numpy as np

from kqr.core.canonical import digest
from kqr.core.strict import strict
from kqr.data.types import FeatureSet, Slice
from kqr.learn.training import Scope, group_weights, only, plain, roster

__all__ = ["ColumnFit", "TabularBatch", "TabularPrep", "group_weights"]


@dataclass(frozen=True)
class TabularBatch:
    """特征矩阵与样本键、分组、时刻分开。目标不在这里，键与时刻也不在 x 里。"""

    ids: tuple[str, ...]
    groups: tuple[str, ...]
    decision_time_ns: np.ndarray
    names: tuple[str, ...]
    x: np.ndarray  # [样本, 特征]，float64
    reasons: np.ndarray  # [样本, 原始特征]，有值处为空；只供诊断，不入模

    def take(self, ids: Sequence[str]) -> "TabularBatch":
        at = {s: i for i, s in enumerate(self.ids)}
        rows = [at[s] for s in ids]
        return TabularBatch(tuple(ids), tuple(self.groups[i] for i in rows), self.decision_time_ns[rows], self.names, self.x[rows], self.reasons[rows])

    def to_arrow(self):
        """Parquet、pandas 与 Polars 都可由此转换：to_pandas()、polars.from_arrow()。"""
        import pyarrow as pa

        return pa.table({"sample_id": list(self.ids)} | {n: self.x[:, i] for i, n in enumerate(self.names)})


@dataclass(frozen=True)
@strict
class ColumnFit:
    name: str
    dtype: str
    places: int
    fill: float = 0.0
    mean: float = 0.0
    std: float = 1.0
    vocabulary: tuple[str, ...] = ()


@dataclass(frozen=True)
@strict
class TabularPrep:
    style: str
    feature_version: str
    scope_sha256: str
    snapshot_id: str  # 拟合所用的快照。推理可用于别的快照
    samples_sha256: str  # 实际拟合的样本名单
    cutoff_ns: int
    columns: tuple[ColumnFit, ...]

    @classmethod
    def fit(cls, features: FeatureSet, slices: Iterable[Slice], scope: Scope, *, style: str = "linear") -> "TabularPrep":
        if style not in ("linear", "tree"):
            raise ValueError("预处理写法未知")
        seen: dict[str, list] = {f.name: [] for f in features.features}
        snapshots, ids = set(), []
        for s in slices:
            scope.require(s)
            ids.append(s.sample.sample_id)
            snapshots.add(s.snapshot_id)
            for name, v in zip(seen, _values(s, features.feature_version, seen), strict=True):
                if v.value is not None:
                    seen[name].append(v.value)
        if not snapshots:
            raise ValueError("训练段为空")
        fits = []
        for f in features.features:
            fit = ColumnFit(f.name, f.dtype, f.places)
            if f.dtype == "category":
                fit = ColumnFit(f.name, f.dtype, 0, vocabulary=f.categories or tuple(sorted(set(seen[f.name]))))
            elif f.dtype != "bool" and seen[f.name]:
                x = np.array([_number(v, f.places) for v in sorted(seen[f.name])])  # 先排序，浮点求和才与行序无关
                fit = ColumnFit(f.name, f.dtype, f.places, float(np.median(x)), float(x.mean()), float(x.std()) or 1.0)
            fits.append(fit)
        return cls(style, features.feature_version, scope.digest(), only("快照", snapshots), roster(ids), scope.cutoff_ns, tuple(fits))

    @property
    def names(self) -> tuple[str, ...]:
        if self.style == "tree":
            return tuple(c.name for c in self.columns)
        out = []
        for c in self.columns:
            out += [*(f"{c.name}={v}" for v in c.vocabulary), f"{c.name}?unknown"] if c.dtype == "category" else [c.name]
            out.append(f"{c.name}?missing")
        return tuple(out)

    def transform(self, slices: Sequence[Slice]) -> TabularBatch:
        names = [c.name for c in self.columns]
        rows = [_values(s, self.feature_version, names) for s in slices]
        parts = [p for k, c in enumerate(self.columns) for p in self._column(c, [r[k].value for r in rows])]
        x = np.stack(parts, axis=1).astype(np.float64) if parts else np.empty((len(rows), 0))
        reasons = np.array([[v.reason for v in r] for r in rows], dtype=object).reshape(len(rows), len(names))
        return TabularBatch(tuple(s.sample.sample_id for s in slices), tuple(s.group_id for s in slices), np.array([s.sample.decision_time_ns for s in slices], np.int64), self.names, x, reasons)

    def _column(self, c: ColumnFit, values: list) -> list[np.ndarray]:
        if c.dtype == "category":
            code = {v: i + 1 for i, v in enumerate(c.vocabulary)}
            return self.encoded(c, np.array([-1 if v is None else code.get(v, 0) for v in values]))
        return self.scaled(c, np.array([np.nan if v is None else _number(v, c.places) for v in values]))

    def encoded(self, c: ColumnFit, codes: np.ndarray) -> list[np.ndarray]:
        """codes 为词表编号，从 1 起；0 为未知，-1 为缺失。"""
        return [codes] if self.style == "tree" else [codes == k for k in (*range(1, len(c.vocabulary) + 1), 0, -1)]

    def scaled(self, c: ColumnFit, x: np.ndarray) -> list[np.ndarray]:
        """x 已按位数换算，缺失为 NaN。"""
        if self.style == "tree":
            return [x]
        gone = np.isnan(x)
        return [(np.where(gone, c.fill, x) - c.mean) / c.std, gone]

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, row: dict) -> "TabularPrep":
        return cls(**row | {"columns": tuple(ColumnFit(**c | {"vocabulary": tuple(c["vocabulary"])}) for c in row["columns"])})

    def digest(self) -> str:
        return digest(plain(self.to_json()))


def _number(value: int | float | bool, places: int) -> float:
    return value / 10**places


def _values(s: Slice, feature_version: str, names: Iterable[str]) -> list:
    if s.feature_version != feature_version:
        raise ValueError(f"特征版本 {s.feature_version} 与 {feature_version} 不符")
    by_name = {v.name: v for v in s.values}
    if missing := [n for n in names if n not in by_name]:
        raise ValueError(f"切片缺少特征 {missing}")
    return [by_name[n] for n in names]
