"""把 KXBTC15M 的模型接到统一概率模型接口。这里只做转换，不含数学。

每个可见的指数秒值是一项特征，名为 brti:<秒>。这样请求摘要覆盖全部输入，每个值各有证据与可用时刻，
由接口逐项核对没有越过决策时刻。浮点特征经最短十进制文本还原，15 位有效数字以内无损。
"""

import json
from dataclasses import asdict, dataclass
from decimal import Decimal

from kqr.core.canonical import digest, fixed
from kqr.models.btc15m.baselines import MarketMid, Quote
from kqr.models.btc15m.forward import IndexModel
from kqr.models.btc15m.inputs import SECOND, SETTLEMENT_INDEX, IndexTick, Strike, Window15m
from kqr.models.btc15m.settlement import SAMPLES, require_settlement_index
from kqr.models.btc15m.strata import volatility_bucket
from kqr.models.interface import Abstention, Feature, MarketTerms, ModelCard, Prediction, PredictionRequest, State

FEATURE_VERSION = "btc15m/1"
PREFIX = "brti:"
LENGTH_NS = 900 * SECOND


def index_features(ticks: list[IndexTick], decision_ns: int, lookback_s: int, tier: str) -> tuple[Feature, ...]:
    """决策时可见的指数秒值。同秒两个不同值给出冲突，不挑其中一个。"""
    visible = [x for x in ticks if x.available_at_ns is not None and x.available_at_ns <= decision_ns]
    require_settlement_index(visible)
    since, seen = decision_ns // SECOND - lookback_s - SAMPLES, {}
    for x in visible:
        if since <= x.second <= decision_ns // SECOND:
            seen.setdefault(x.second, []).append(x)
    out = []
    for second, same in sorted(seen.items()):
        if len({x.value for x in same}) > 1:
            ids = tuple(sorted({x.evidence_id for x in same}))
            out.append(Feature(f"{PREFIX}{second}", None, "conflict", ids, max(x.available_at_ns for x in same), tier))
            continue
        first = min(same, key=lambda x: (x.available_at_ns, x.evidence_id))
        if Decimal(repr(float(first.value))) != first.value:
            raise ValueError(f"第 {second} 秒的指数值无法无损写成特征")
        out.append(Feature(f"{PREFIX}{second}", float(first.value), None, (first.evidence_id,), first.available_at_ns, tier))
    return tuple(out)


def quote_features(quote: Quote | None, decision_ns: int, tier: str) -> tuple[Feature, ...]:
    if quote is None or quote.available_at_ns > decision_ns:
        return tuple(Feature(name, None, "quote_not_visible") for name in ("yes_bid_e4", "yes_ask_e4"))
    evidence = (quote.evidence_id,), quote.available_at_ns, tier

    def side(name: str, price: int | None) -> Feature:
        if not quote.valid or price is None:
            return Feature(name, None, "one_sided_book" if quote.valid else "invalid_book", *evidence)
        return Feature(name, float(price), None, *evidence)

    return side("yes_bid_e4", quote.bid_e4), side("yes_ask_e4", quote.ask_e4)


def _visible_at(f: Feature | MarketTerms) -> int:
    """V3 只能出现在探索请求里，用其假定时刻。"""
    return f.assumed_at_ns if f.tier == "V3" else f.available_at_ns


def _window(request: PredictionRequest) -> Window15m | str:
    """合约条款转为模型输入；不支持的条款返回原因。目标价的可用时刻即该定义的可用时刻。"""
    if len(request.markets) != 1:
        return "unsupported_terms"
    m = request.markets[0]
    if m.strike_type != "greater_or_equal" or m.strike_unit != "USD" or m.cap_strike_raw is not None:
        return "unsupported_terms"
    if m.floor_strike_raw is None:
        return "strike_not_visible"
    try:
        strike = Strike(fixed(m.floor_strike_raw, 2), _visible_at(m), "metadata", m.evidence_id)
        return Window15m(m.ticker, m.close_time_ns - LENGTH_NS, m.close_time_ns, strike)
    except ValueError:
        return "unsupported_terms"


def _card(model_id: str, params: dict, fit_time_ns: int) -> ModelCard:
    # 参数含浮点分界，先写成文本再取摘要
    params_digest = digest({"params": json.dumps(params, sort_keys=True)})
    return ModelCard(model_id, params_digest[:16], "raw", FEATURE_VERSION, fit_time_ns, params_digest)


@dataclass(frozen=True)
class IndexProbability:
    """随机游走或路径模拟。fit_time_ns 是选定参数与波动分界所用信息的截止时刻。

    指数缺失时规则判 NO，写成单独的普通状态；其概率由调用方给出，默认零，即不对缺失率作任何断言。
    """
    core: IndexModel
    fit_time_ns: int
    outage_probability: str = "0"
    volatility_cuts: tuple[float, ...] = ()

    @property
    def card(self) -> ModelCard:
        params = {"core": asdict(self.core), "outage": self.outage_probability, "cuts": self.volatility_cuts}
        return _card(f"btc15m-{type(self.core).__name__}", params, self.fit_time_ns)

    def predict(self, request: PredictionRequest) -> Prediction | Abstention:
        window = _window(request)
        if isinstance(window, str):
            return Abstention.answer(request, window)
        features = [f for f in request.features if f.name.startswith(PREFIX)]
        if bad := [f for f in features if f.value is None]:
            return Abstention.answer(request, "index_" + bad[0].reason, bad[0].evidence_ids)
        ticks = [IndexTick(SETTLEMENT_INDEX, int(f.name[len(PREFIX):]), Decimal(repr(f.value)), _visible_at(f), f.evidence_ids[0]) for f in features]
        e = self.core.predict(window, ticks, request.decision_time_ns)
        if e.reason:
            return Abstention.answer(request, e.reason)
        outage = float(self.outage_probability)
        complete = 1 - outage
        states = (State("yes", complete * e.probability, (window.ticker,)), State("no", complete * (1 - e.probability)),
                  State("index_unavailable", outage), State("abnormal", 0.0, abnormal=True))
        strata = {"volatility": volatility_bucket(e.sigma_per_sqrt_s, self.volatility_cuts)} if self.volatility_cuts else {}
        return Prediction.answer(request, card=self.card, states=states, interval_level="0.9", evidence_ids=e.evidence_ids, strata=strata,
                                 intervals={window.ticker: (complete * e.low, complete * e.high)})


@dataclass(frozen=True)
class MidProbability:
    """市场中价基准。区间是买卖价差，没有名义覆盖率。"""
    core: MarketMid
    fit_time_ns: int

    @property
    def card(self) -> ModelCard:
        return _card("btc15m-MarketMid", asdict(self.core), self.fit_time_ns)

    def predict(self, request: PredictionRequest) -> Prediction | Abstention:
        window = _window(request)
        if isinstance(window, str):
            return Abstention.answer(request, window)
        bid, ask = request.feature("yes_bid_e4"), request.feature("yes_ask_e4")
        if reason := bid.reason or ask.reason:
            return Abstention.answer(request, reason)
        # 两侧须出自同一份快照：较新的一侧不能刷新过期的另一侧，也不能拼出从未同时存在的盘口
        if (bid.evidence_ids, bid.tier, _visible_at(bid)) != (ask.evidence_ids, ask.tier, _visible_at(ask)):
            return Abstention.answer(request, "quote_sides_differ", bid.evidence_ids + ask.evidence_ids)
        if any(not f.value.is_integer() or not 0 < f.value < 10_000 for f in (bid, ask)):
            return Abstention.answer(request, "invalid_quote_price", bid.evidence_ids)
        quote = Quote(int(bid.value), int(ask.value), True, _visible_at(bid), bid.evidence_ids[0])
        e = self.core.predict(window, quote, request.decision_time_ns)
        if e.reason:
            return Abstention.answer(request, e.reason)
        states = (State("yes", e.probability, (window.ticker,)), State("no", 1 - e.probability), State("abnormal", 0.0, abnormal=True))
        return Prediction.answer(request, card=self.card, states=states, intervals={window.ticker: (e.low, e.high)}, interval_level=None,
                                 evidence_ids=e.evidence_ids)
