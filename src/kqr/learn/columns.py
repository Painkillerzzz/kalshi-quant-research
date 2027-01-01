"""按列的一批样本（kqr.data.columnar.Batch）直接成批，结果与逐个切片的 Collator 逐位相同，只是不建逐个对象。"""

import math
from collections.abc import Collection, Iterator
from dataclasses import fields

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from kqr.data.columnar import Batch, Series
from kqr.learn.sequences import CODES, Collator, ModelBatch, SeriesPrep, Steps
from kqr.learn.tabular import TabularBatch
from kqr.learn.training import Permit, Scope, Source, for_training

_EXACT = 2**53  # 更大的整数先转浮点会多舍入一次


def _numbers(a: pa.Array, places: int) -> np.ndarray:
    """缺失处为零，由调用方另行标出。"""
    filled = a.fill_null(False if pa.types.is_boolean(a.type) else 0)
    x = filled.to_numpy(zero_copy_only=False)
    if x.dtype.kind == "i" and len(x) and max(-int(x.min()), int(x.max())) > _EXACT:
        return np.array([v / 10**places for v in x.tolist()], np.float64)
    return x.astype(np.float64) / 10**places


def _where(a: pa.Array, known: tuple[str, ...], absent: int, unknown: int, first: int) -> np.ndarray:
    """文本在 known 中的编号，从 first 起；空为 absent，不在其中为 unknown。"""
    at = pc.index_in(a, value_set=pa.array(known, a.type)).cast(pa.int64()).fill_null(unknown - first).to_numpy(zero_copy_only=False) + first
    return np.where(_gone(a), absent, at)


def _gone(a: pa.Array) -> np.ndarray:
    return a.is_null().to_numpy(zero_copy_only=False)


def collate(join: Collator, b: Batch, feature_version: str) -> ModelBatch:
    static, at = join.static, b.decision_time_ns.to_numpy(zero_copy_only=False).astype(np.int64)
    if {static.feature_version, join.series.feature_version} != {feature_version}:
        raise ValueError(f"特征版本 {feature_version} 与预处理器不符")
    if missing := [c.name for c in static.columns if c.name not in b.values] + [n for n in join.series.shapes if n not in b.series]:
        raise ValueError(f"批次缺少特征或序列 {missing}")
    ids, groups, parts = tuple(b.sample_ids.to_pylist()), tuple(b.group_ids.to_pylist()), []
    for c in static.columns:
        a = b.values[c.name]
        if c.dtype == "category":
            parts += static.encoded(c, _where(a, c.vocabulary, -1, 0, 1))
        else:
            parts += static.scaled(c, np.where(_gone(a), np.nan, _numbers(a, c.places)))
    x = np.stack(parts, axis=1).astype(np.float64) if parts else np.empty((len(ids), 0))
    reasons = np.empty((len(ids), len(static.columns)), dtype=object)
    for k, c in enumerate(static.columns):
        reasons[:, k] = b.reasons[c.name].to_pylist()
    return ModelBatch(ids, groups, TabularBatch(ids, groups, at, static.names, x, reasons), {n: _steps(join.series, n, b.series[n], at) for n in join.series.shapes})


def _steps(prep: SeriesPrep, name: str, s: Series, at: np.ndarray) -> Steps:
    take, shape, channels = prep.take.get(name), prep.shapes[name], prep.channels[name]
    have = s.length.to_numpy(zero_copy_only=False).astype(np.int64)
    kept = np.minimum(-(-have // take.stride), take.steps) if take else have
    size = (len(have), prep.width(name, kept))
    row = np.repeat(np.arange(len(have)), kept)
    t = np.arange(len(row)) - np.repeat(np.cumsum(kept) - kept, kept)
    source = np.cumsum(have)[row] - 1 - (kept[row] - 1 - t) * (take.stride if take else 1)
    x, code = np.zeros((*size, *shape), np.float64), np.zeros((*size, *shape), np.uint8)
    cells = (-1, math.prod(shape[:-1]))
    for k, c in enumerate(channels):
        a = s.values[c.name]
        v = _where(a, c.vocabulary, 0, 0, 1) if c.dtype == "category" else _numbers(a, c.places)
        x[row, t, ..., k] = v.reshape(cells)[source].reshape(-1, *shape[:-1])
        code[row, t, ..., k] = _where(s.reasons[c.name], CODES, 1, -1, 0).reshape(cells)[source].reshape(-1, *shape[:-1])
    offset, age = np.zeros(size, np.int64), np.full(size, -1, np.int64)
    offset[row, t] = s.at_ns.to_numpy(zero_copy_only=False)[source] - at[row]
    seen = np.where(_gone(s.visible_at_ns), -1, np.repeat(at, have) - s.visible_at_ns.fill_null(0).to_numpy(zero_copy_only=False))
    age[row, t] = seen[source]
    return prep.standardized(name, x, code, kept, offset, age)


def _picked(join: Collator, b: ModelBatch, rows: np.ndarray) -> ModelBatch:
    ids, groups, s = tuple(b.ids[i] for i in rows), tuple(b.groups[i] for i in rows), b.static
    series = {}
    for n, q in b.series.items():
        width = join.series.width(n, q.length[rows])
        series[n] = Steps(*(v[rows] if f.name == "length" else v[rows, :width] for f in fields(Steps) for v in [getattr(q, f.name)]))
    return ModelBatch(ids, groups, TabularBatch(ids, groups, s.decision_time_ns[rows], s.names, s.x[rows], s.reasons[rows]), series)


def segment(batch_size: int, buffer: int) -> int:
    """打乱时每段实际读入的样本数：不超过 buffer 的最大整批倍数。"""
    if buffer < batch_size:
        raise ValueError("buffer 须不小于每批的样本数")
    return buffer // batch_size * batch_size


def stream(
    access, join: Collator, *, sample_ids: Collection[str] | None = None, batch_size: int = 256, shard: tuple[int, int] = (0, 1), shuffle: tuple[int, Scope] | None = None, buffer: int = 4096,
) -> Iterator[ModelBatch]:  # fmt: skip
    """同 sequences.stream，但直接给出批次。打乱以连续的 segment(batch_size, buffer) 个样本为一段，段内随机、段间不混，次序与逐个读取的不同。

    读取对象在读第一段之前核对；现行许可在读入每段之前与交出每个小批之前各核对一次，用途在途中改变即停。已交出的批次无法收回。
    """
    permit = Permit(access)
    permit()
    version = access.features.feature_version
    if not shuffle:
        for b in permit.reading(access.batches(batch_size, sample_ids=sample_ids, shard=shard)):
            permit()
            yield collate(join, b, version)
        return
    if sample_ids is None or set(sample_ids) - shuffle[1].ids:
        raise ValueError("只有训练段内部可以打乱")
    for_training(access)
    join.fitted_on(Source(shuffle[1].digest(), access.snapshot_id, version))
    rng = np.random.default_rng([shuffle[0], *shard])
    for b in permit.reading(access.batches(segment(batch_size, buffer), sample_ids=sample_ids, shard=shard)):
        whole = collate(join, b, version)
        order = rng.permutation(len(whole.ids))
        for k in range(0, len(order), batch_size):
            permit()
            yield _picked(join, whole, order[k : k + batch_size])
