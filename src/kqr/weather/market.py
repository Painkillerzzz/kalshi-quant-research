"""市场中价对照：把决策时可见的各桶最优买卖价换成一组分桶概率。只作预测对照，不是可成交价。

盘口取自标准层的按时点查询，只含决策时已收到、当时判定连续的内容。任一桶没有可用报价，整个决策即放弃，不用其余各桶拼凑。
一侧没有挂单时以支付上下限 0 与 1 顶替，并作标记；两侧都没有，或价差超过登记的上限，视为没有报价。
各桶中价之和通常不为一，按比例归一后才能与模型比较；归一前的买卖价随逐样本结果给出。桶间空隙与异常支付在报价中看不出来，概率记零。
"""

from dataclasses import dataclass
from decimal import Decimal

from kqr.book.store import BookStore
from kqr.models.interface import Abstention, ModelCard, Prediction, PredictionRequest, State

NAME = "market_mid"
UNIT = 10_000


@dataclass(frozen=True)
class Quote:
    ticker: str
    bid_e4: int | None  # 没有买盘为空
    ask_e4: int | None
    reason: str | None  # 不可用的原因
    changed_at_ns: int | None = None
    evidence_id: str | None = None


class MarketMid:
    def __init__(self, books: BookStore | None, max_age_ns: int, max_spread: str):
        self._books, self._age, self._spread = books, max_age_ns, int(Decimal(max_spread) * UNIT)
        if max_age_ns < 0 or not 0 < self._spread <= UNIT:
            raise ValueError("市场中价的龄期上限不能为负，价差上限须在 0 与 1 之间")

    def quotes(self, request: PredictionRequest) -> list[Quote]:
        return [self._quote(request.environment, m.ticker, m.close_time_ns, request.decision_time_ns) for m in sorted(request.markets, key=lambda m: m.ticker)]

    def _quote(self, environment: str, ticker: str, close_ns: int, at: int) -> Quote:
        if at >= close_ns:
            return Quote(ticker, None, None, "market_closed")
        if self._books is None:
            return Quote(ticker, None, None, "no_book_data")
        a = self._books.as_of((environment, "book", ticker), at, max_age_ns=self._age)
        if not a.ok:
            return Quote(ticker, None, None, ":".join(filter(None, (a.reason, a.detail))), a.available_at_ns, a.evidence_id)
        bid, ask = (side[0][0] if side else None for side in (a.value.bids, a.value.asks))
        reason = "empty_book" if bid is None and ask is None else "wide_spread" if (UNIT if ask is None else ask) - (bid or 0) > self._spread else None
        return Quote(ticker, bid, ask, reason, a.value.changed_at_ns, a.evidence_id)

    def predict(self, request: PredictionRequest, quotes: list[Quote], fit_time_ns: int) -> Prediction | Abstention:
        """证据只随逐样本结果给出：应答只能引用请求自身的证据，而请求不含盘口。"""
        if bad := next((q.reason for q in quotes if q.reason), None):
            return Abstention.answer(request, bad)
        sides = {q.ticker: ((q.bid_e4 or 0) / UNIT, 1.0 if q.ask_e4 is None else q.ask_e4 / UNIT) for q in quotes}
        total = sum(a + b for a, b in sides.values())
        p = {t: (a + b) / total for t, (a, b) in sides.items()}
        return Prediction.answer(
            request, card=ModelCard(NAME, "1", "raw", request.feature_version, fit_time_ns), states=(*(State(t, x, (t,)) for t, x in p.items()), State("between_buckets", 0.0), State("abnormal", 0.0, abnormal=True)),
            intervals={t: (min(a, p[t]), max(b, p[t])) for t, (a, b) in sides.items()}, interval_level=None, evidence_ids=(),
            quality_flags=("one_sided_quote",) if any(None in (q.bid_e4, q.ask_e4) for q in quotes) else (),
        )  # fmt: skip
