"""预测评估：Brier、对数损失、可靠性、分层与成对比较。

只在正常结算的样本上打分，用的是以正常结算为条件的概率。放弃与异常结算不打分，但留在覆盖率分母里。
同一分组的全部决策归入该组最早决策所在的那一天，重采样以天为单位，因此重复决策不会缩小区间。
"""

import math
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date

from kqr.models.interface import Abstention, Prediction, TrainingExample
from kqr.research.experiment import Resampling
from kqr.research.stats import Interval, mean_interval

DAY = 86_400 * 10**9
HOUR = 3_600 * 10**9
CLIP = 1e-6  # 对数损失的概率下限，对所有模型相同；截断次数随报告给出
BINS = 10


@dataclass(frozen=True)
class Row:
    ticker: str
    group_id: str
    decision_time_ns: int
    remaining_ns: int
    p: float
    outcome: int
    labels: tuple[str, ...]  # 模型给出的分层与质量标记

    @property
    def brier(self) -> float:
        return (self.p - self.outcome) ** 2

    @property
    def assigned(self) -> float:
        """赋予实际结果的概率。"""
        return self.p if self.outcome else 1 - self.p

    @property
    def log_loss(self) -> float:
        return -math.log(max(self.assigned, CLIP))


@dataclass(frozen=True)
class ScoreSet:
    environment: str  # 不同环境的 ticker 与时刻可以相同，因此一份分数只含一个环境
    rows: tuple[Row, ...]
    total: int  # 应答的市场数，含放弃与异常结算
    skipped: Mapping[str, int]
    exploratory: bool  # 任一请求的输入或任一标签没有时间证据


def score(pairs: Iterable[tuple[TrainingExample, Prediction | Abstention]]) -> ScoreSet:
    rows, skipped, seen, exploratory, environments = [], Counter(), set(), False, set()
    for example, answer in pairs:
        request = example.request
        answer.check(request)
        environments.add(request.environment)
        exploratory |= request.exploratory or any(x.tier == "V3" for x in example.labels)
        results = {x.ticker: x.result for x in example.labels}
        for m in request.markets:
            key = (m.ticker, request.decision_time_ns)
            if len(environments) > 1:
                raise ValueError(f"不同环境不能一起打分: {sorted(environments)}")
            if key in seen:
                raise ValueError(f"{m.ticker} 的同一次决策重复打分")
            seen.add(key)
            if isinstance(answer, Abstention):
                skipped[f"abstained:{answer.reason}"] += 1
            elif results[m.ticker] == "scalar":
                skipped["abnormal_settlement"] += 1
            elif answer.p_abnormal == 1:
                skipped["predicted_abnormal"] += 1
            else:
                labels = (*(f"{k}:{v}" for k, v in sorted(answer.strata.items())), *(f"flag:{f}" for f in answer.quality_flags))
                p = min(1.0, answer.p_yes_given_normal(m.ticker))
                rows.append(Row(m.ticker, example.group_id, request.decision_time_ns, m.close_time_ns - request.decision_time_ns, p, int(results[m.ticker] == "yes"), labels))
    if not environments:
        raise ValueError("没有可打分的样本")
    rows.sort(key=lambda r: (r.decision_time_ns, r.ticker))  # 结果与输入顺序无关
    return ScoreSet(environments.pop(), tuple(rows), len(seen), skipped, exploratory)


@dataclass(frozen=True)
class EventRow:
    """一个事件一次决策的整组分布。类别是“哪些市场为 YES”，分桶之间的空隙即没有市场为 YES，也是一类。"""

    event_ticker: str
    group_id: str
    decision_time_ns: int
    assigned: float  # 赋予实际类别的概率，以正常结算为条件
    brier: float  # 各类别概率与结果之差的平方和，取值 0 至 2

    @property
    def log_loss(self) -> float:
        return -math.log(max(self.assigned, CLIP))


def score_events(pairs: Iterable[tuple[TrainingExample, Prediction | Abstention]]) -> tuple[EventRow, ...]:
    """整组打分。放弃、任一市场异常结算、或异常概率为一的事件不打分，由调用方计入分母。"""
    rows, seen = [], set()
    for example, answer in pairs:
        r = example.request
        answer.check(r)
        if (key := (r.event_ticker, r.decision_time_ns)) in seen:
            raise ValueError(f"{r.event_ticker} 的同一次决策重复打分")
        seen.add(key)
        if isinstance(answer, Abstention) or answer.p_abnormal == 1 or any(x.result == "scalar" for x in example.labels):
            continue
        classes: dict[frozenset[str], list[float]] = {}
        for s in answer.states:
            if not s.abnormal:
                classes.setdefault(frozenset(s.yes_markets), []).append(s.probability)
        normal = math.fsum(p for ps in classes.values() for p in ps)
        share = {c: min(1.0, math.fsum(ps) / normal) for c, ps in classes.items()}
        actual = frozenset(x.ticker for x in example.labels if x.result == "yes")
        hit = share.get(actual, 0.0)  # 模型没有列出的结果即概率为零
        rows.append(EventRow(r.event_ticker, example.group_id, r.decision_time_ns, hit, math.fsum(p * p for c, p in share.items() if c != actual) + (1 - hit) ** 2))
    return tuple(sorted(rows, key=lambda x: (x.decision_time_ns, x.event_ticker)))


@dataclass(frozen=True)
class Bin:
    low: float
    high: float
    n: int
    mean_predicted: float | None
    observed: float | None


@dataclass(frozen=True)
class Stratum:
    n: int
    groups: int
    brier: float
    log_loss: float


@dataclass(frozen=True)
class ForecastReport:
    n: int
    groups: int
    days: int
    coverage: float  # 打分市场数除以应答市场数
    skipped: Mapping[str, int]
    exploratory: bool
    brier: Interval
    log_loss: Interval
    clipped: int
    reliability: tuple[Bin, ...]
    strata: Mapping[str, Stratum]  # 分层只供诊断，不作多重校正


def evaluate(scores: ScoreSet, resampling: Resampling, *, alpha: float, attempts: int = 1, remaining_edges_ns: Sequence[int] = (), days: Mapping[str, int] | None = None) -> ForecastReport:
    rows = scores.rows
    strata: dict[str, list[Row]] = {}
    for r in rows:
        for name in (*([_remaining(r.remaining_ns, remaining_edges_ns)] if remaining_edges_ns else []), *r.labels):
            strata.setdefault(name, []).append(r)
    daily = Days(rows, resampling, alpha, attempts, days)
    return ForecastReport(
        n=len(rows), groups=len({r.group_id for r in rows}), days=daily.count,
        coverage=len(rows) / scores.total if scores.total else 0.0, skipped=scores.skipped, exploratory=scores.exploratory,
        brier=daily.interval([r.brier for r in rows]), log_loss=daily.interval([r.log_loss for r in rows]), clipped=sum(r.assigned < CLIP for r in rows),
        reliability=_reliability(rows),
        strata={k: Stratum(len(v), len({r.group_id for r in v}), _mean([r.brier for r in v]), _mean([r.log_loss for r in v])) for k, v in sorted(strata.items())},
    )  # fmt: skip


@dataclass(frozen=True)
class Comparison:
    """模型减基准，负值表示模型更好。只在双方都打分的决策上比较；各自独有的数量一并报告。"""

    n: int
    only_model: int
    only_baseline: int
    exploratory: bool
    brier_diff: Interval
    log_loss_diff: Interval


def compare(model: ScoreSet, baseline: ScoreSet, resampling: Resampling, *, alpha: float, attempts: int = 1, exploratory: bool = False, days: Mapping[str, int] | None = None) -> Comparison:
    """任一方含未证实的输入或标签时，须显式声明探索，否则拒绝比较。"""
    if model.environment != baseline.environment:
        raise ValueError("双方来自不同环境")
    if (model.exploratory or baseline.exploratory) and not exploratory:
        raise ValueError("含未证实输入或标签的分数只能用于探索")
    a, b = ({(r.ticker, r.decision_time_ns): r for r in s.rows} for s in (model, baseline))
    keys = [k for k in a if k in b]
    if any((a[k].outcome, a[k].group_id) != (b[k].outcome, b[k].group_id) for k in keys):
        raise ValueError("双方的结果或分组不一致，不是同一批样本")
    daily = Days([a[k] for k in keys], resampling, alpha, attempts, days)
    return Comparison(
        n=len(keys), only_model=len(a) - len(keys), only_baseline=len(b) - len(keys), exploratory=model.exploratory or baseline.exploratory,
        brier_diff=daily.interval([a[k].brier - b[k].brier for k in keys]), log_loss_diff=daily.interval([a[k].log_loss - b[k].log_loss for k in keys]),
    )  # fmt: skip


def group_days(rows: Iterable, resampling: Resampling, named: Mapping[str, str] | None = None) -> dict[str, int]:
    """各组归入哪一天：点名的用给定日期（例如气候日），否则取组内最早决策所在的日。两种不得混用。"""
    first: dict[str, int] = {}
    for r in rows:
        first[r.group_id] = min(r.decision_time_ns, first.get(r.group_id, r.decision_time_ns))
    if not named:
        return {g: (t - resampling.day_offset_ns) // DAY for g, t in first.items()}
    if absent := first.keys() - named.keys():
        raise ValueError(f"部分分组没有给出重采样日，例如 {min(absent)}")
    return {g: date.fromisoformat(named[g]).toordinal() for g in first}


def named_days(rows: Iterable) -> dict[str, str]:
    """样本自带的重采样日。同组须相同，全部给出或全部不给。"""
    rows, out = list(rows), {}
    if len({r.resample_day is None for r in rows}) > 1:
        raise ValueError("重采样日须全部给出或全部不给")
    for r in rows:
        if r.resample_day is not None and out.setdefault(r.group_id, r.resample_day) != r.resample_day:
            raise ValueError(f"分组 {r.group_id} 的重采样日前后不一")
    return out


class Days:
    """`days` 为 分组 → 日，由样本全集事先定好；不给时按这些行里各组最早的决策归日，此时放弃早先的决策会挪动日期。"""

    def __init__(self, rows: Sequence[Row], resampling: Resampling, alpha: float, attempts: int, days: Mapping[str, int] | None = None):
        days = group_days(rows, resampling) if days is None else days
        self._day = [days[r.group_id] for r in rows]
        self._order = {d: i for i, d in enumerate(sorted(set(self._day)))}
        self._rs, self._alpha, self._attempts = resampling, alpha, attempts

    @property
    def count(self) -> int:
        return len(self._order)

    def interval(self, losses: Sequence[float]) -> Interval:
        num, den = [0.0] * self.count, [0] * self.count
        for d, x in zip(self._day, losses, strict=True):
            num[self._order[d]] += x
            den[self._order[d]] += 1
        return mean_interval(num, den, block=self._rs.block_days, resamples=self._rs.resamples, seed=self._rs.seed, alpha=self._alpha, attempts=self._attempts)


def _mean(x: Sequence[float]) -> float:
    return math.fsum(x) / len(x)


def _remaining(ns: int, edges: Sequence[int]) -> str:
    """收盘后的决策单列：天气市场有一段交易发生在最高温已确定之后。"""
    if ns < 0:
        return "remaining:after_close"
    i = bisect_right(edges, ns)
    if i == 0:
        return f"remaining:<{_hours(edges[0])}"
    return f"remaining:>={_hours(edges[-1])}" if i == len(edges) else f"remaining:{_hours(edges[i - 1])}-{_hours(edges[i])}"


def _hours(ns: int) -> str:
    return f"{ns // HOUR}h" if ns % HOUR == 0 else f"{ns / 1e9:g}s"


def _reliability(rows: Sequence[Row]) -> tuple[Bin, ...]:
    bins: list[list[Row]] = [[] for _ in range(BINS)]
    for r in rows:
        bins[min(BINS - 1, int(r.p * BINS))].append(r)
    return tuple(Bin(i / BINS, (i + 1) / BINS, len(b), _mean([r.p for r in b]) if b else None, _mean([r.outcome for r in b]) if b else None) for i, b in enumerate(bins))
