"""报告分层。剩余时间按固定边界；波动档位的分界由训练集给出并冻结，不在评估集上重算。"""

from bisect import bisect_right


def remaining_bucket(remaining_s: float) -> str:
    if remaining_s <= 60:
        return "final-60s"
    if remaining_s <= 300:
        return "1-5m"
    return "5-10m" if remaining_s <= 600 else "10-15m"


def volatility_bucket(sigma: float, cuts: tuple[float, ...]) -> str:
    return f"v{bisect_right(cuts, sigma)}"
