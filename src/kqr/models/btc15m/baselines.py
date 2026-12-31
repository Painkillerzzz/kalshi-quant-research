"""两个基准：市场中价、滚动波动率随机游走。中价只作预测基准，不是可成交价。"""

import math
from dataclasses import dataclass

from kqr.models.btc15m.forward import IndexModel, Remaining, check_volatility_config
from kqr.models.btc15m.inputs import Estimate, Window15m, config_version
from kqr.models.btc15m.settlement import DEFAULT, Convention


@dataclass(frozen=True)
class Quote:
    """YES 轴最优买卖价，单位 0.0001 美元。valid 来自盘口重建的连续性判定。"""
    bid_e4: int | None
    ask_e4: int | None
    valid: bool
    available_at_ns: int
    evidence_id: str


@dataclass(frozen=True)
class MarketMid:
    max_age_ns: int

    @property
    def version(self) -> str:
        return config_version(self)

    def predict(self, market: Window15m, quote: Quote | None, decision_ns: int) -> Estimate:
        base = {"ticker": market.ticker, "decision_ns": decision_ns, "model": "MarketMid", "version": self.version}
        if reason := self._missing(market, quote, decision_ns):
            return Estimate(**base, reason=reason)
        return Estimate(**base, probability=(quote.bid_e4 + quote.ask_e4) / 20_000, low=quote.bid_e4 / 10_000,
                          high=quote.ask_e4 / 10_000, evidence_ids=(quote.evidence_id,))

    def _missing(self, market: Window15m, quote: Quote | None, t_ns: int) -> str | None:
        if t_ns < market.open_ns:
            return "not_open"
        if t_ns >= market.close_ns:
            return "closed"
        if quote is None or quote.available_at_ns > t_ns:
            return "quote_not_visible"
        if not quote.valid:
            return "invalid_book"
        if t_ns - quote.available_at_ns > self.max_age_ns:
            return "quote_stale"
        if quote.bid_e4 is None or quote.ask_e4 is None:
            return "one_sided_book"
        return "crossed_book" if quote.bid_e4 >= quote.ask_e4 else None


@dataclass(frozen=True)
class RandomWalk(IndexModel):
    """高斯随机游走，最终均值服从正态分布，有解析解，不需要模拟。"""
    vol_window_s: int
    vol_step_s: int = 1
    max_age_s: int = 5
    convention: Convention = DEFAULT

    def __post_init__(self):
        check_volatility_config(self.vol_window_s, self.vol_step_s, self.max_age_s)

    @property
    def lookback_s(self) -> int:
        return self.vol_window_s + self.max_age_s

    def solver(self, values: dict, last: int, seed: str):
        def solve(r: Remaining, sigma: float) -> float:
            deviation = r.scale * sigma * math.sqrt(sum(w * w for w in r.weights))
            return 0.5 * math.erfc(-r.distance / (deviation * math.sqrt(2)))
        return solve
