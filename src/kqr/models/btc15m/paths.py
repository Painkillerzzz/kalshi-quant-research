"""候选模型：用历史逐秒收益的分块重采样模拟剩余路径，再按当前波动率缩放。

与随机游走的差别只有增量分布：保留厚尾与块内自相关。收益先去均值，不外推漂移。
"""

import math
import random
from dataclasses import dataclass
from itertools import accumulate

from kqr.models.btc15m.forward import IndexModel, Missing, Remaining, check_volatility_config, realised_variance
from kqr.models.btc15m.settlement import DEFAULT, Convention


def block_sums(segments: list[list[float]], weights, block: int, paths: int, rng: random.Random) -> list[float]:
    """每条路径的 Σ w_k·z_k。块只取自连续片段内部，不跨缺口。weights 不增；权重恒定的块用前缀和。"""
    starts = [(i, j) for i, seg in enumerate(segments) for j in range(len(seg) - block + 1)]
    if not starts:
        raise Missing("insufficient_history")
    prefix = [[0.0, *accumulate(seg)] for seg in segments]
    plan = []
    for k in range(0, len(weights), block):
        part = weights[k:k + block]
        plan.append((part[0], len(part), None if part[0] == part[-1] else part))
    out = []
    for _ in range(paths):
        total = 0.0
        for weight, length, varying in plan:
            i, j = starts[rng.randrange(len(starts))]
            if varying is None:
                total += weight * (prefix[i][j + length] - prefix[i][j])
            else:
                total += sum(w * z for w, z in zip(varying, segments[i][j:j + length]))
        out.append(total)
    return out


@dataclass(frozen=True)
class PathSimulation(IndexModel):
    vol_window_s: int
    history_s: int
    block_s: int
    paths: int
    vol_step_s: int = 1
    max_age_s: int = 5
    seed: int = 0
    convention: Convention = DEFAULT

    def __post_init__(self):
        check_volatility_config(self.vol_window_s, self.vol_step_s, self.max_age_s)
        if self.paths <= 0 or not self.vol_step_s <= self.block_s <= self.history_s or self.history_s % self.vol_step_s:
            raise ValueError("块长须不短于波动率步长、不长于历史窗口，历史窗口须为步长的整数倍")

    @property
    def lookback_s(self) -> int:
        return max(self.vol_window_s, self.history_s) + self.max_age_s

    def solver(self, values: dict, last: int, seed: str):
        # 历史与当前波动用同一估计量标准化；否则步长大于 1 秒时，自相关会被计入两次
        variance, _ = realised_variance(values, last, self.history_s, self.vol_step_s)
        segments, current = [], []
        for s in range(last - self.history_s + 1, last + 1):
            if s in values and s - 1 in values:
                current.append(float(values[s]) / float(values[s - 1]) - 1)
            elif current:
                segments.append(current)
                current = []
        segments.append(current)
        flat = [r for seg in segments for r in seg]
        if not flat:
            raise Missing("insufficient_history")
        mean, unit = sum(flat) / len(flat), math.sqrt(variance)
        standard = [[(r - mean) / unit for r in seg] for seg in segments]
        cache = {}

        def solve(r: Remaining, sigma: float) -> float:
            if r.weights not in cache:
                cache[r.weights] = block_sums(standard, r.weights, self.block_s, self.paths, random.Random(seed))
            hits = sum(r.distance + r.scale * sigma * x >= 0 for x in cache[r.weights])
            # 样本未走完就不输出 0 或 1：有限次模拟无法证明不可能
            return (hits + 1) / (self.paths + 2)
        return solve
