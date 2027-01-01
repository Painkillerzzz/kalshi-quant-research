"""预测评分的全集：哪些市场、在哪些决策时刻须作答。

全集由评估口径给出，在回放之前取定，不由策略或模型提供。双方对其中每一项都须给出概率或写明原因的放弃，
漏答与多答都拒绝，因此共同避开难题也会留在覆盖率分母里。
全集本身再与回放的事件核对：有盘口可看的市场，在其有盘口之后、收盘或出结果之前的每个决策时刻都须列入；标签须就是回放中的结算；已收盘或已出结果的时刻不得作答。
"""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from kqr.core.strict import strict
from kqr.models.interface import Abstention, Label, MarketTerms, Prediction, TrainingExample
from kqr.replay.api import Event, Kind
from kqr.research.experiment import Scope
from kqr.research.forecast import Row, ScoreSet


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


def fixed(cases: Iterable[Case], scope: Scope, group_rule: str, decisions: range, end_ns: int) -> tuple[Case, ...]:
    """核对全集与登记相符，按时刻与事件排列。一个事件的一次决策只能是一项，且含该事件当时已有定义的全部市场。"""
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
    if len({c.key for c in cases}) != len(cases):
        raise ValueError("同一事件的同一次决策拆成了几项，须合为一项")
    events: dict[str, tuple[str, str]] = {}
    owner: dict[str, str] = {}
    known: dict[str, dict[str, int]] = {}  # 事件 → 市场 → 最早何时已有定义
    for c in cases:
        if events.setdefault(c.event_ticker, (c.series_ticker, c.group_id)) != (c.series_ticker, c.group_id):
            raise ValueError(f"{c.event_ticker} 的系列或分组前后不一")
        for m in c.markets:
            if owner.setdefault(m.ticker, c.event_ticker) != c.event_ticker:
                raise ValueError(f"{m.ticker} 列在两个事件下")
            since = decisions.start if m.available_at_ns is None else m.available_at_ns
            known.setdefault(c.event_ticker, {})[m.ticker] = min(since, known.get(c.event_ticker, {}).get(m.ticker, since))
    if group_rule == "event" and len({g for _, g in events.values()}) != len(events):
        raise ValueError("按事件分组时，不同事件不得同组")
    for c in cases:
        if absent := {t for t, since in known[c.event_ticker].items() if since <= c.decision_time_ns} - {m.ticker for m in c.markets}:
            raise ValueError(f"{c.key} 缺少该事件的市场: {sorted(absent)}")
    return tuple(cases)


def check_replay(cases: Sequence[Case], events: Iterable[Event], decisions: range) -> tuple[Case, ...]:
    """全集不得漏掉回放中看得到的市场与时刻，标签须就是回放中最新一版结算。返回可以作答的各项。

    可以作答的须在事件的每个市场都已有盘口或开市、且都未收盘也未出结果之时；其余留在分母里，双方都不得作答。
    收盘与结果取首次公布的时刻，来源时刻与本方可见时刻中较早的为准；之后的改判不会重新打开预测区间。
    """
    opened, quoted, ended, results = {}, {}, {}, {}
    for e in events:
        ticker, seen = e.entity[1], e.exchange_at_ns if e.available_at_ns is None else e.available_at_ns
        if e.kind in (Kind.BOOK, Kind.MARKET_OPEN):
            opened[ticker] = min(seen, opened.get(ticker, seen))
        if e.kind is Kind.BOOK:
            quoted[ticker] = min(seen, quoted.get(ticker, seen))
        elif e.kind in (Kind.MARKET_CLOSE, Kind.RESULT, Kind.RESULT_CORRECTION):
            first = min(t for t in (e.earliest_ns, e.exchange_at_ns, e.available_at_ns) if t is not None)
            ended[ticker] = min(first, ended.get(ticker, first))
        if e.kind in (Kind.RESULT, Kind.RESULT_CORRECTION):
            value = {10_000: "yes", 0: "no"}.get(e.payload.yes_value_e4, "scalar")
            results.setdefault(ticker, {}).setdefault(e.payload.revision, []).append((value, e.available_at_ns, {e.evidence_id, e.payload.evidence_id}))
    listed: dict[str, set[int]] = {}
    for c in cases:
        for m in c.markets:
            listed.setdefault(m.ticker, set()).add(c.decision_time_ns)
        if c.excluded is not None:
            continue
        if not c.labels and all(m.ticker in results for m in c.markets):
            raise ValueError(f"{c.event_ticker} 的标签与回放中的结算不符：已有结果，全集却写作没有")
        for x in c.labels:
            final = results[x.ticker][max(results[x.ticker])] if x.ticker in results else []
            if not any((x.result, x.available_at_ns) == (value, at) and x.evidence_id in ids for value, at, ids in final):
                raise ValueError(f"{x.ticker} 的标签与回放中的结算不符：结果、可见时刻与证据须取自最新一版")
    for ticker, since in sorted(quoted.items()):
        if missed := [t for t in decisions if since <= t < ended.get(ticker, decisions.stop) and t not in listed.get(ticker, ())]:
            raise ValueError(f"预测全集漏掉了 {ticker} 的 {len(missed)} 个决策时刻，最早为 {missed[0]}")

    def live(m: MarketTerms, t: int) -> bool:
        return m.ticker in opened and opened[m.ticker] <= t < min(m.close_time_ns, ended.get(m.ticker, m.close_time_ns))
    return tuple(c for c in cases if c.excluded is None and c.labels and all(live(m, c.decision_time_ns) for m in c.markets))


def mid_scores(cases: Sequence[Case], environment: str, mids: Mapping[tuple[str, int], tuple[int | None, dict]]) -> ScoreSet:
    """市场中价基准的分数。概率就是决策时可见盘口的中价，各市场分别取，不归一；没有中价的按原因计为未打分。"""
    rows, skipped, exploratory = [], Counter(), False
    for c in cases:
        results = {x.ticker: x for x in c.labels}
        for m in c.markets:
            double, basis = mids[m.ticker, c.decision_time_ns]
            exploratory |= "V3" in (results[m.ticker].tier, m.tier, basis.get("tier"))
            if double is None:
                skipped[f"abstained:{basis['basis']}"] += 1
            elif results[m.ticker].result == "scalar":
                skipped["abnormal_settlement"] += 1
            else:
                rows.append(Row(m.ticker, c.group_id, c.decision_time_ns, m.close_time_ns - c.decision_time_ns, double / 20_000, int(results[m.ticker].result == "yes"), ()))
    rows.sort(key=lambda r: (r.decision_time_ns, r.ticker))
    return ScoreSet(environment, tuple(rows), len(rows) + skipped.total(), skipped, exploratory)


def check_answers(answerable: Sequence[Case], side: str, environment: str, fit_cutoff_ns: int, pairs: Sequence[tuple[TrainingExample, Prediction | Abstention]]) -> None:
    """一方须对可以作答的各项逐一作答，所答的市场、标签与分组就是全集所列，所用模型的拟合截止不晚于 fit_cutoff_ns。"""
    wanted = {c.key: c for c in answerable}
    given = [(x.request.event_ticker, x.request.decision_time_ns) for x, _ in pairs]
    if extra := set(given) - set(wanted):
        raise ValueError(f"{side} 回答了全集之外或不可作答（未开市、已收盘、已出结果）的决策: {min(extra)}")
    if missing := set(wanted) - set(given):
        raise ValueError(f"{side} 漏答 {len(missing)} 项，例如 {min(missing)}。不能给出概率的须写明放弃的原因")
    if len(given) != len(wanted):
        raise ValueError(f"{side} 对同一次决策重复作答")
    for (x, answer), key in zip(pairs, given, strict=True):
        c, r = wanted[key], x.request
        if (r.environment, r.series_ticker, _sorted(r.markets), _sorted(x.labels), x.group_id) != (environment, c.series_ticker, _sorted(c.markets), _sorted(c.labels), c.group_id):
            raise ValueError(f"{side} 对 {key} 的作答与全集所列的市场、标签或分组不符")
        if isinstance(answer, Prediction) and answer.card.fit_time_ns > fit_cutoff_ns:
            raise ValueError(f"{side} 对 {key} 的预测所用模型在训练截止之后才拟合")


def _sorted(items):
    return sorted(items, key=lambda x: x.ticker)
