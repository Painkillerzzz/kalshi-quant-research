"""预测评分的全集：哪些市场、在哪些决策时刻须作答。

全集由评估口径给出，在回放之前取定，不由策略或模型提供。双方对其中每一项都须给出概率或写明原因的放弃，
漏答与多答都拒绝，因此共同避开难题也会留在覆盖率分母里。
全集本身再与回放的事件核对：有盘口可看的市场，在其有盘口之后、收盘或出结果之前的每个决策时刻都须列入；标签须与回放中的结算一致。
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from kqr.core.strict import strict
from kqr.models.interface import Abstention, Label, MarketTerms, Prediction, TrainingExample
from kqr.replay.api import Event, Kind
from kqr.research.experiment import Scope


@dataclass(frozen=True)
@strict
class Case:
    """一个事件的一次决策。"""

    series_ticker: str
    event_ticker: str
    markets: tuple[MarketTerms, ...]  # 该事件的全部市场
    decision_time_ns: int
    group_id: str
    labels: tuple[Label, ...]  # 评估终点之前仍无结果的写空；计入分母，不作答
    excluded: str | None = None  # 排除的原因，须是登记过的；计入分母，不作答

    @property
    def key(self) -> tuple[str, int]:
        return self.event_ticker, self.decision_time_ns

    @property
    def answerable(self) -> bool:
        return self.excluded is None and bool(self.labels)


def fixed(cases: Iterable[Case], scope: Scope, decisions: range, end_ns: int) -> tuple[Case, ...]:
    """核对全集与登记相符，按时刻与事件排列。"""
    cases, seen = sorted(cases, key=lambda c: (c.decision_time_ns, c.event_ticker)), set()
    if not cases:
        raise ValueError("预测全集为空")
    for c in cases:
        if c.series_ticker not in scope.series:
            raise ValueError(f"预测全集含登记之外的系列: {c.series_ticker}")
        if c.decision_time_ns not in decisions:
            raise ValueError(f"{c.event_ticker} 的决策时刻不在登记的决策表上")
        if c.excluded is not None and c.excluded not in scope.exclusions:
            raise ValueError(f"排除原因没有登记: {c.excluded}")
        tickers = [m.ticker for m in c.markets]
        if not tickers or not c.group_id or c.labels and sorted(x.ticker for x in c.labels) != sorted(tickers):
            raise ValueError(f"{c.event_ticker} 缺少市场或分组，或标签与市场不是一一对应")
        if any(x.known_at_ns(exploratory=True) >= end_ns for x in c.labels):
            raise ValueError(f"{c.event_ticker} 的标签在评估终点之后才可知")
        for t in tickers:
            if (t, c.decision_time_ns) in seen:
                raise ValueError(f"{t} 的同一次决策重复列入全集")
            seen.add((t, c.decision_time_ns))
    return tuple(cases)


def check_replay(cases: Sequence[Case], events: Iterable[Event], decisions: range) -> None:
    """全集不得漏掉回放中看得到的市场与时刻，标签不得与回放中的结算不同。"""
    opened, ended, results = {}, {}, {}
    for e in events:
        ticker, at = e.entity[1], e.exchange_at_ns if e.available_at_ns is None else e.available_at_ns
        if e.kind is Kind.BOOK:
            opened[ticker] = min(at, opened.get(ticker, at))
        elif e.kind in (Kind.MARKET_CLOSE, Kind.RESULT):
            ended[ticker] = min(at, ended.get(ticker, at))
        if e.kind in (Kind.RESULT, Kind.RESULT_CORRECTION) and e.payload.revision >= results.get(ticker, (-1,))[0]:
            results[ticker] = e.payload.revision, {10_000: "yes", 0: "no"}.get(e.payload.yes_value_e4, "scalar")
    listed: dict[str, set[int]] = {}
    closes: dict[str, int] = {}
    for c in cases:
        for m in c.markets:
            listed.setdefault(m.ticker, set()).add(c.decision_time_ns)
            closes[m.ticker] = max(m.close_time_ns, closes.get(m.ticker, m.close_time_ns))
        found = {m.ticker: results[m.ticker][1] for m in c.markets if m.ticker in results}
        if c.excluded is None and (found != {x.ticker: x.result for x in c.labels} if c.labels else len(found) == len(c.markets)):
            raise ValueError(f"{c.event_ticker} 的标签与回放中的结算不符")
    for ticker, since in sorted(opened.items()):
        until = ended.get(ticker, closes.get(ticker, decisions.stop))
        if missed := [t for t in decisions if since <= t < until and t not in listed.get(ticker, ())]:
            raise ValueError(f"预测全集漏掉了 {ticker} 的 {len(missed)} 个决策时刻，最早为 {missed[0]}")


def check_answers(cases: Sequence[Case], side: str, environment: str, pairs: Sequence[tuple[TrainingExample, Prediction | Abstention]]) -> None:
    """一方须对全集逐项作答，且所答的市场、标签与分组就是全集所列。"""
    wanted = {c.key: c for c in cases if c.answerable}
    given = [(x.request.event_ticker, x.request.decision_time_ns) for x, _ in pairs]
    if extra := set(given) - set(wanted):
        raise ValueError(f"{side} 回答了全集之外的决策: {min(extra)}")
    if missing := set(wanted) - set(given):
        raise ValueError(f"{side} 漏答 {len(missing)} 项，例如 {min(missing)}。不能给出概率的须写明放弃的原因")
    if len(given) != len(wanted):
        raise ValueError(f"{side} 对同一次决策重复作答")
    for (x, _), key in zip(pairs, given, strict=True):
        c, r = wanted[key], x.request
        if (r.environment, r.series_ticker, _sorted(r.markets), _sorted(x.labels), x.group_id) != (environment, c.series_ticker, _sorted(c.markets), _sorted(c.labels), c.group_id):
            raise ValueError(f"{side} 对 {key} 的作答与全集所列的市场、标签或分组不符")


def _sorted(items):
    return sorted(items, key=lambda x: x.ticker)
