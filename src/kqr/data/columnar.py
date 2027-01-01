"""按列的一批样本，供训练与批量推理。内容与同样条件的切片逐格相同，只是不还原成逐个对象。

不含证据编号与合约条款；需要它们时，以及写出预测时，按样本键另取完整切片。
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass

import pyarrow as pa
import pyarrow.compute as pc

from kqr.data.types import FeatureSpec, SequenceSpec


@dataclass(frozen=True)
class Series:
    """各样本的步首尾相接。第 i 个样本占 length[i] 步，没有填充。"""

    length: pa.Array  # 每样本
    at_ns: pa.Array  # 每步
    visible_at_ns: pa.Array  # 每步，没有证据的为空
    values: Mapping[str, pa.Array]  # 通道 → 每步 × 各轴，次序与 Step.values 相同，缺失为空
    reasons: Mapping[str, pa.Array]  # 通道 → 缺失原因，有值的为空
    reason: pa.Array  # 每样本，一步也没有时的原因
    truncated: pa.Array  # 每样本


@dataclass(frozen=True)
class Batch:
    sample_ids: pa.Array
    group_ids: pa.Array
    decision_time_ns: pa.Array
    exploratory: pa.Array
    values: Mapping[str, pa.Array]  # 特征 → 取值，定点为整数，位数见清单
    reasons: Mapping[str, pa.Array]
    series: Mapping[str, Series]


def rebatched(tables: Iterable[pa.Table], size: int) -> Iterator[pa.Table]:
    """重新分批，每批恰为 size 行，末批除外。"""
    held, n = [], 0  # 凑够一批才拼接，分区再碎也不反复整理已持有的块
    for t in tables:
        while n + t.num_rows >= size:
            take = size - n
            yield pa.concat_tables([*held, t.slice(0, take)]).combine_chunks()
            held, n, t = [], 0, t.slice(take)
        if t.num_rows:
            held.append(t)
            n += t.num_rows
    if held:
        yield pa.concat_tables(held).combine_chunks()


def _visible(stamp: pa.Array) -> pa.Array:
    return pc.coalesce(pc.struct_field(stamp, "available_at_ns"), pc.struct_field(stamp, "assumed_at_ns"))


def batch_of(t: pa.Table, features: Iterable[FeatureSpec], sequences: Iterable[SequenceSpec]) -> Batch:
    """t 为特征表的列，另有每个序列一列（名称前加 ##），内为该序列表的各列。"""
    col = lambda name: t[name].combine_chunks()  # noqa: E731
    return Batch(
        col("#sample_id"), col("#group_id"), col("#decision_time_ns"), col("#exploratory"), {f.name: col(f.name) for f in features},
        {f.name: pc.struct_field(col(f"{f.name}#"), "reason") for f in features}, {q.name: _series(t[f"##{q.name}"].combine_chunks(), q) for q in sequences},
    )  # fmt: skip


def _series(rows: pa.StructArray, spec: SequenceSpec) -> Series:
    part = lambda name: pc.struct_field(rows, [name])  # noqa: E731
    steps = part("#steps")
    flat = steps.flatten()
    return Series(pc.list_value_length(steps).cast(pa.int64()), pc.struct_field(flat, "at_ns"), _visible(pc.struct_field(flat, "stamp")),
                  {c.name: part(c.name).flatten() for c in spec.channels}, {c.name: part(f"{c.name}#").flatten() for c in spec.channels}, part("#reason"), part("#truncated"))  # fmt: skip
