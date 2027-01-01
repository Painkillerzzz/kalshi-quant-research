"""PyTorch 适配。网络结构、损失与训练循环都由研究者控制，这里只负责把批次变成张量。

用法：DataLoader(SliceDataset(...), batch_size=None, num_workers=n)。每个进程按样本键取自己的一份，合起来恰为全部。
"""

from collections.abc import Collection, Iterator, Mapping

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from kqr.data.types import DataAccess
from kqr.learn.sequences import Collator, ModelBatch, stream
from kqr.learn.training import Scope, Source, Targets, for_training

SERIES = ("x", "observed", "code", "length", "offset_ns", "age_ns")


def tensors(batch: ModelBatch, targets: Mapping[str, tuple[int | float, float]] | None = None) -> dict:
    out = {
        "sample_id": list(batch.ids), "group_id": list(batch.groups), "static": torch.from_numpy(batch.static.x.astype(np.float32)),
        "series": {name: {k: torch.from_numpy(getattr(s, k)) for k in SERIES} for name, s in batch.series.items()},
    }  # fmt: skip
    if targets is not None:
        y = [targets[i][0] for i in batch.ids]
        out["y"] = torch.tensor(y, dtype=torch.int64 if type(y[0]) is int else torch.float32)
        out["weight"] = torch.tensor([targets[i][1] for i in batch.ids], dtype=torch.float32)
    return out


class SliceDataset(IterableDataset):
    """不给 targets 即为推理，批次里没有目标。给出时只读有目标的训练样本，access 须以训练用途打开。"""

    def __init__(
        self, access: DataAccess, collate: Collator, *, batch_size: int, sample_ids: Collection[str] | None = None, targets: Targets | None = None,
        shuffle: tuple[int, Scope] | None = None, shard: tuple[int, int] = (0, 1), buffer: int = 4096, columnar: bool = False,
    ):  # fmt: skip
        self.access, self.collate, self.batch_size, self.shuffle, self.shard, self.buffer = access, collate, batch_size, shuffle, shard, buffer
        self.columnar = columnar  # 为真时按列读取，access 须有 batches；批次内容相同，打乱的次序不同
        self.sample_ids = sample_ids if targets is None else frozenset(targets.ids if sample_ids is None else set(targets.ids) & set(sample_ids))
        self.source = None  # 训练时，目标与两个预处理器须出自它；推理时为空
        if targets is not None or shuffle:
            self.source = Source(shuffle[1].digest() if shuffle else targets.scope_sha256, access.snapshot_id, access.features.feature_version)
            self.source.require({} if targets is None else {"目标": targets})
        self.targets, self.epoch = targets and targets.lookup(), 0

    def set_epoch(self, epoch: int) -> None:
        """每轮换一种打乱次序，同一轮可重复。须在建立迭代器之前调用。"""
        self.epoch = epoch

    def config(self) -> dict:
        """决定批次内容与次序的全部设置，写进 Artifact.config。另受读取进程数影响，由调用方一并记录。"""
        out = {"batch_size": self.batch_size, "columnar": self.columnar, "shuffle_seed": self.shuffle and self.shuffle[0], "buffer": self.buffer if self.shuffle else None, "shard": list(self.shard)}
        if self.shuffle and self.columnar:
            from kqr.learn.columns import segment

            out["segment"] = segment(self.batch_size, self.buffer)
        return out

    def __iter__(self) -> Iterator[dict]:
        if self.targets is not None:
            for_training(self.access)
        if self.source:
            self.collate.fitted_on(self.source)
        info = get_worker_info()
        k, n = (info.id, info.num_workers) if info else (0, 1)
        shuffle = self.shuffle and (self.shuffle[0] * 1_000_003 + self.epoch, self.shuffle[1])
        shard = (self.shard[0] + self.shard[1] * k, self.shard[1] * n)
        how = {"sample_ids": self.sample_ids, "batch_size": self.batch_size, "shard": shard, "shuffle": shuffle, "buffer": self.buffer}
        if self.columnar:
            from kqr.learn import columns  # 只有按列读取才需要 pyarrow

            for batch in columns.stream(self.access, self.collate, **how):
                yield tensors(batch, self.targets)
            return
        for rows in stream(self.access, **how):
            if self.source and any(s.snapshot_id != self.source.snapshot_id for s in rows):
                raise ValueError("读到的切片与数据集声明的快照不符")
            yield tensors(self.collate(rows), self.targets)


def arrays_of(module: torch.nn.Module) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy().copy() for k, v in module.state_dict().items()}


def load_arrays(module: torch.nn.Module, arrays: Mapping[str, np.ndarray]) -> torch.nn.Module:
    module.load_state_dict({k: torch.from_numpy(np.array(v)) for k, v in arrays.items()})
    return module
