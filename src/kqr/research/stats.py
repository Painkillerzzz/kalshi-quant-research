"""统计工具。只用标准库，结果由种子完全确定。"""

import math
from statistics import NormalDist


def required_blocks(min_effect: float, sd: float, *, alpha: float, power: float, attempts: int = 1) -> int:
    """单侧检验所需的独立块数。sd 为块级标准差；attempts 按 Bonferroni 收紧显著性水平。"""
    if min_effect <= 0 or sd <= 0 or attempts < 1:
        raise ValueError("效应、标准差与尝试次数须为正")
    z = NormalDist().inv_cdf
    return math.ceil(((z(1 - alpha / attempts) + z(power)) * sd / min_effect) ** 2)
