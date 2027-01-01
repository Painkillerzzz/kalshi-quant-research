"""演示用小网络：每条序列过一个 GRU，取最后有效步，与静态特征拼接后分类。只在 CPU 上验证接入。"""

from collections.abc import Mapping

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader

from kqr.data.types import DataAccess
from kqr.learn.sequences import CODES, Collator, ModelBatch
from kqr.learn.torchdata import SliceDataset, arrays_of, load_arrays, tensors
from kqr.learn.training import Scope, Tally, Targets

WIDTH = 8
OBSERVED = CODES.index("observed")


def _steps(s: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """每步的输入：取值、是否观测、是否因停牌等原因缺失，以及两种时间差。"""
    gone = (s["code"] > OBSERVED).float()
    clock = torch.stack([s["offset_ns"], s["age_ns"]], -1).double() / 3.6e12
    clock = (clock.sign() * clock.abs().log1p()).float()
    return torch.cat([s["x"].flatten(2), s["observed"].float().flatten(2), gone.flatten(2), clock], -1)


class Net(torch.nn.Module):
    def __init__(self, static: int, series: Mapping[str, int], classes: int):
        super().__init__()
        self.gru = torch.nn.ModuleDict({k: torch.nn.GRU(n, WIDTH, batch_first=True) for k, n in series.items()})
        self.head = torch.nn.Sequential(torch.nn.Linear(static + WIDTH * len(series), 16), torch.nn.ReLU(), torch.nn.Linear(16, classes))

    def forward(self, batch: dict) -> torch.Tensor:
        parts = [batch["static"]]
        for name, gru in self.gru.items():
            s = batch["series"][name]
            h, _ = gru(_steps(s))
            n = s["length"]
            last = h[torch.arange(len(n)), (n - 1).clamp(min=0)]
            parts.append(torch.where((n > 0)[:, None], last, 0.0))  # 空序列不读填充步
        return self.head(torch.cat(parts, -1))


def _net(batch: dict, classes: int) -> Net:
    return Net(batch["static"].shape[1], {k: _steps(s).shape[-1] for k, s in batch["series"].items()}, classes)


def loader(access: DataAccess, collate: Collator, targets: Targets, scope: Scope, *, seed: int) -> SliceDataset:
    return SliceDataset(access, collate, batch_size=32, targets=targets, shuffle=(seed, scope))


def fit(access: DataAccess, collate: Collator, targets: Targets, scope: Scope, classes: int, *, seed: int, epochs: int, tally: Tally | None = None) -> dict[str, np.ndarray]:
    torch.manual_seed(seed)
    tally = tally or Tally(targets.lookup())
    data = loader(access, collate, targets, scope, seed=seed)
    net = _net(next(iter(data)), classes)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    for epoch in range(epochs):
        data.set_epoch(epoch)
        for b in tally.passing(DataLoader(data, batch_size=None)):
            loss = (cross_entropy(net(b), b["y"], reduction="none") * b["weight"]).sum() / b["weight"].sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return arrays_of(net)


def predict(arrays: Mapping[str, np.ndarray], batch: ModelBatch, classes: int) -> np.ndarray:
    b = tensors(batch)
    net = load_arrays(_net(b, classes), arrays).eval()
    with torch.inference_mode():
        return net(b).double().softmax(-1).numpy()
