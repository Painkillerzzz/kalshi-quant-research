"""从决策时刻可见的指数样本，推出剩余路径问题。随机游走与路径模拟共用。

最终均值 = (已实现样本之和 + 剩余样本之和) / 60。设最近可见样本为 S，之后第 k 秒的相对增量为 r_k，
剩余样本之和 = m·S + S·Σ w_k·r_k，其中 m 是剩余样本数，w_k 是第 k 秒及以后的剩余样本数。
增量按 S 线性化，15 分钟内忽略的复利项远小于一个标准差。
"""

import hashlib
import math
from dataclasses import dataclass
from fractions import Fraction

from kqr.models.btc15m.inputs import SECOND, IndexTick, Estimate, Window15m, config_version
from kqr.models.btc15m.settlement import CONVENTIONS, SAMPLES, DEFAULT, Convention, require_settlement_index, threshold, window_seconds

Z90 = 1.6448536269514722
MIN_COVERAGE = 0.9


class Missing(Exception):
    """缺少作出预测所需的可见输入。参数即原因代码。"""


@dataclass(frozen=True)
class Remaining:
    """某一口径下尚未确定的部分。"""
    distance: float  # 剩余增量为零时，均值比界高多少美元
    certain: bool | None  # 样本已全部实现时的结论，否则为空
    scale: float  # S / 60
    weights: tuple[int, ...]


def visible_values(ticks: list[IndexTick], t_ns: int, since_s: int) -> tuple[dict, dict]:
    """先按可见性过滤，再核对来源：此后才可见或没有可见证据的记录，不能影响这一刻的结果。"""
    visible = [x for x in ticks if x.available_at_ns is not None and x.available_at_ns <= t_ns]
    require_settlement_index(visible)
    values, ids = {}, {}
    for x in visible:
        if not since_s <= x.second <= t_ns // SECOND:
            continue
        if values.setdefault(x.second, x.value) != x.value:
            raise Missing("index_conflict")
        # 同值的重复观测取标识较小者，使结果与输入顺序无关
        ids[x.second] = min(ids.get(x.second, x.evidence_id), x.evidence_id)
    return values, ids


def remaining(values: dict, last: int, close_s: int, strike_e2: int, c: Convention) -> Remaining:
    window = window_seconds(close_s, c.endpoint)
    done = [s for s in window if s <= last]
    if any(s not in values for s in done):
        raise Missing("index_gap_in_window")
    left = [s for s in window if s > last]
    limit, inclusive = threshold(strike_e2, c.rounding)
    current = Fraction(values[last])
    mean = (sum((Fraction(values[s]) for s in done), Fraction(0)) + len(left) * current) / SAMPLES
    certain = None if left else mean > limit or (inclusive and mean == limit)
    steps = range(last + 1, window[-1] + 1)
    return Remaining(float(mean - limit), certain, float(current / SAMPLES), tuple(min(len(left), window[-1] - k + 1) for k in steps))


def realised_variance(values: dict, last: int, window_s: int, step_s: int) -> tuple[float, float]:
    """每秒相对方差及其相对标准误。用互不重叠的 step 秒收益，零均值，不估计漂移。

    标准误取正态理论与样本四阶矩两者中较大的，厚尾时区间自动放宽。
    """
    count = window_s // step_s
    pairs = ((last - (j + 1) * step_s, last - j * step_s) for j in range(count))
    squares = [(float(values[b]) / float(values[a]) - 1) ** 2 for a, b in pairs if a in values and b in values]
    if len(squares) < MIN_COVERAGE * count:
        raise Missing("insufficient_history")
    mean = sum(squares) / len(squares)
    if mean == 0:
        raise Missing("zero_volatility")
    fourth = sum(q * q for q in squares) / len(squares)
    relative = max(2.0, fourth / mean**2 - 1) / len(squares)
    return mean / step_s, math.sqrt(relative)


def check_volatility_config(window_s: int, step_s: int, max_age_s: int) -> None:
    if window_s <= 0 or step_s <= 0 or window_s % step_s or max_age_s <= 0:
        raise ValueError("窗口、步长与时限须为正，且窗口是步长的整数倍")


class IndexModel:
    """子类提供 lookback_s 与 solver(values, last)，后者返回 (Remaining, sigma) → 概率 的函数。"""

    convention: Convention = DEFAULT

    @property
    def version(self) -> str:
        return config_version(self)

    def predict(self, market: Window15m, ticks: list[IndexTick], decision_ns: int) -> Estimate:
        base = {"ticker": market.ticker, "decision_ns": decision_ns, "model": type(self).__name__, "version": self.version}
        try:
            return Estimate(**base, **self._solve(market, ticks, decision_ns))
        except Missing as e:
            return Estimate(**base, reason=str(e))

    def _solve(self, market: Window15m, ticks: list[IndexTick], t_ns: int) -> dict:
        if t_ns < market.open_ns:
            raise Missing("not_open")
        if t_ns >= market.close_ns:
            raise Missing("closed")
        if market.strike is None or market.strike.available_at_ns > t_ns:
            raise Missing("strike_not_visible")
        values, ids = visible_values(ticks, t_ns, t_ns // SECOND - self.lookback_s - SAMPLES)
        if not values:
            raise Missing("index_not_visible")
        last = max(values)
        if t_ns - last * SECOND > self.max_age_s * SECOND:
            raise Missing("index_stale")
        close_s, strike = market.close_ns // SECOND, market.strike.value_e2
        cases = {c: remaining(values, last, close_s, strike, c) for c in CONVENTIONS}
        variance, error = realised_variance(values, last, self.vol_window_s, self.vol_step_s)
        digest = hashlib.sha256(repr((market, sorted((s, str(v)) for s, v in values.items()))).encode()).hexdigest()
        solve = self.solver(values, last, f"{self.version}|{t_ns}|{digest}")
        sigmas = [math.sqrt(variance * math.exp(k * Z90 * error)) for k in (-1, 0, 1)]

        def p(c, sigma):
            return float(cases[c].certain) if cases[c].certain is not None else solve(cases[c], sigma)

        # 区间含波动率估计误差与未核实的结算口径，不含模型形式错误
        middle = p(self.convention, sigmas[1])
        spread = [middle, *(p(c, s) for c in CONVENTIONS for s in sigmas)]
        return {"probability": middle, "low": min(spread), "high": max(spread), "sigma_per_sqrt_s": sigmas[1],
                "evidence_ids": (market.strike.evidence_id, ids[last]), "input_digest": digest}
