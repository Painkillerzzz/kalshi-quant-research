"""统计工具。只用标准库，结果由种子完全确定。"""

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate
from statistics import NormalDist

MAX_RESAMPLES = 200_000


def required_blocks(min_effect: float, sd: float, *, alpha: float, power: float, attempts: int = 1) -> int:
    """单侧检验所需的独立块数。sd 为块级标准差；attempts 按 Bonferroni 收紧显著性水平。"""
    if min_effect <= 0 or sd <= 0 or attempts < 1:
        raise ValueError("效应、标准差与尝试次数须为正")
    z = NormalDist().inv_cdf
    return math.ceil(((z(1 - alpha / attempts) + z(power)) * sd / min_effect) ** 2)


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm 逐步校正后的 p 值，对任意相关结构有效。"""
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    out, worst = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(order):
        worst = max(worst, min(1.0, (len(p_values) - rank) * p_values[i]))
        out[i] = worst
    return out


class TooFewBlocks(ValueError):
    """样本不足两块，算不出区间。"""


@dataclass(frozen=True)
class Interval:
    mean: float
    lower: float  # 单侧水平 alpha / attempts 的下界
    upper: float  # 同一水平的上界
    se: float
    attempts: int  # 界限按多少次尝试校正
    n: int
    effective: float  # 有效独立样本数，不超过 n；序列无变化时为零
    percentile_resolved: bool  # 为假时校正后的水平低于重采样分辨率，界限只由 t 法给出


def mean_interval(num: Sequence[float], den: Sequence[float] | None = None, *, block: int, resamples: int, seed: int, alpha: float, attempts: int = 1) -> Interval:
    """循环分块自助法估计 Σnum/Σden 的界限。输入按时间排列，每项一天；den 省略时即普通均值。

    界限取百分位法与 t 法中较宽的一个。小样本时百分位法偏窄；样本中没有出现过的罕见大亏，两种方法都看不到。
    """
    n = len(num)
    den = [1.0] * n if den is None else den
    blocks = math.ceil(n / block)
    if len(den) != n or n < 2 * block or blocks < 2:
        raise TooFewBlocks("至少需要两块样本，且分子分母等长")
    if min(den) < 0 or sum(den) <= 0 or not 0 < alpha < 1 or attempts < 1:
        raise ValueError("分母、显著性水平或尝试次数不合法")
    level = alpha / attempts
    mean = math.fsum(num) / math.fsum(den)

    # 以残差重采样，避免大数相减损失精度
    residual = [a - mean * b for a, b in zip(num, den)]
    block_res, block_den = _circular_sums(residual, block), _circular_sums(den, block)
    need = math.ceil(10 / level)
    resolved = need <= MAX_RESAMPLES
    draws = max(resamples, need) if resolved else resamples
    rng, offsets = random.Random(seed), []
    if min(den) == max(den):
        total = blocks * block_den[0]
        offsets = [sum(rng.choices(block_res, k=blocks)) / total for _ in range(draws)]
    pairs = list(zip(block_res, block_den))
    while len(offsets) < draws:
        picked = rng.choices(pairs, k=blocks)
        total = sum(d for _, d in picked)
        if total > 0:
            offsets.append(sum(r for r, _ in picked) / total)
    centre = math.fsum(offsets) / draws
    se = math.sqrt(math.fsum((x - centre) ** 2 for x in offsets) / (draws - 1) * blocks / (blocks - 1))
    margin = t_quantile(1 - level, blocks - 1) * se
    lower, upper = mean - margin, mean + margin
    if resolved:
        offsets.sort()
        cut = int(level * draws)
        lower, upper = min(lower, mean + offsets[cut]), max(upper, mean + offsets[-1 - cut])
    naive = math.fsum(r * r for r in residual) / (n - 1) / (math.fsum(den) / n) ** 2
    effective = min(float(n), naive / se**2) if se > 1e-12 * max(1.0, abs(mean)) else 0.0
    return Interval(mean, lower, upper, se, attempts, n, effective, resolved)


def _circular_sums(x: Sequence[float], block: int) -> list[float]:
    if block == 1:
        return list(x)
    c = [0.0, *accumulate([*x, *x[: block - 1]])]
    return [c[i + block] - c[i] for i in range(len(x))]


def t_quantile(p: float, df: float) -> float:
    if not 0 < p < 1 or df <= 0:
        raise ValueError("概率或自由度不合法")
    if p < 0.5:
        return -t_quantile(1 - p, df)
    low, high = 0.0, 1.0
    while _t_tail(high, df) > 1 - p:
        high *= 2
    for _ in range(200):
        mid = (low + high) / 2
        if mid in (low, high):
            break
        low, high = (mid, high) if _t_tail(mid, df) > 1 - p else (low, mid)
    return high


def _t_tail(t: float, df: float) -> float:
    return _beta_inc(df / 2, 0.5, df / (df + t * t)) / 2


def _beta_inc(a: float, b: float, x: float) -> float:
    """正则化不完全贝塔函数，连分式展开（Lentz 法）。"""
    if x <= 0 or x >= 1:
        return float(x >= 1)
    if x > (a + 1) / (a + b + 2):
        return 1 - _beta_inc(b, a, 1 - x)
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)) / a
    tiny = 1e-300
    c, d = 1.0, 1 / ((1 - (a + b) * x / (a + 1)) or tiny)
    f = d
    for m in range(1, 1000):
        for k in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)), -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1 / ((1 + k * d) or tiny)
            c = (1 + k / c) or tiny
            f *= c * d
        if abs(c * d - 1) < 1e-15:
            break
    return front * f
