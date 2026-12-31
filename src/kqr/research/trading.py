"""交易评估。只读账本导出的净值、持仓与订单结果，不自行计算成交价、费用或收益。

净值用可清算价值的下界；缺报价的持仓因此按最坏情形计入，上下界之差单列。
持仓盈亏之和必须与净值变化相等，否则拒绝出报告：有样本被漏掉，或成本被扣了两次。
"""

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

from kqr.core.strict import strict
from kqr.research.experiment import LOWER_BOUND, STRESS_LOSS, Resampling
from kqr.research.stats import Interval, mean_interval
from kqr.research.verdict import ATTEMPTS, EFFECTIVE_BLOCKS

DAY = 86_400 * 10**9


@dataclass(frozen=True)
@strict
class EquityPoint:
    at_ns: int
    equity_low_e6: int
    equity_high_e6: int
    external_flow_e6: int  # 截至此刻的累计外部净流入


@dataclass(frozen=True)
@strict
class PositionOutcome:
    market: str
    group_id: str  # 与切分所用的分组相同
    opened_at_ns: int
    closed_at_ns: int | None  # 资金到账才算结束；仍未结束为空
    cost_e6: int  # 占用的资金，含费用
    net_e6: int  # 已含全部费用；未结束的按可清算下界计


@dataclass(frozen=True)
@strict
class OrderOutcome:
    """每个意图一条，包括被风控拒绝与零成交的。"""

    intent_id: str
    requested_e2: int
    filled_e2: int
    available_e2: int | None  # 到达时限价以内的可见深度，未经折扣；成交不受可见深度约束的机制（例如挂单）写空，表示不可估
    unfilled_reason: str | None

    def __post_init__(self):
        if not 0 <= self.filled_e2 <= self.requested_e2 or self.requested_e2 == 0:
            raise ValueError("成交量须在零与请求量之间")
        if self.available_e2 is not None and not self.filled_e2 <= self.available_e2:
            raise ValueError("成交量超出可见深度")
        if self.filled_e2 == 0 and not self.unfilled_reason:
            raise ValueError("零成交须有原因")


@dataclass(frozen=True)
@strict
class TradingRun:
    ledger_digest: str
    start_ns: int
    end_ns: int
    equity: tuple[EquityPoint, ...]
    positions: tuple[PositionOutcome, ...]
    orders: tuple[OrderOutcome, ...]

    def __post_init__(self):
        if not self.ledger_digest:
            raise ValueError("缺少账本摘要")
        if self.end_ns <= self.start_ns or (self.end_ns - self.start_ns) % DAY:
            raise ValueError("评估时段须为整天")
        times = [p.at_ns for p in self.equity]
        if not times or times[0] != self.start_ns or times != sorted(times) or times[-1] > self.end_ns:
            raise ValueError("净值须从评估起点开始，按时间排列，且不超出时段")
        if any(p.equity_low_e6 > p.equity_high_e6 for p in self.equity):
            raise ValueError("净值下界高于上界")


@dataclass(frozen=True)
class TradingReport:
    daily_net_e6: tuple[int, ...]
    daily_mean: Interval
    net_total_e6: int
    max_drawdown_e6: int
    worst_day_e6: int
    valuation_gap_e6: int  # 期末净值上下界之差
    open_positions: int
    fill_rate: float | None  # 按数量，分母含被拒绝的意图
    unfilled: Mapping[str, int]
    depth_unknown: int  # 可见深度不可估的意图数；不为零时参与率与容量都不给出
    max_participation: float | None
    capacity_e2: int | None  # 各意图按参与率上限可成交的数量合计。忽略自身冲击，且多个意图可能重复计入同一深度，是上界
    mean_occupied_e6: float
    peak_occupied_e6: int
    return_on_occupied_capital: float | None  # 整个时段，不年化
    mean_holding_ns: float | None
    top_group_share: float | None
    net_without_top_group_e6: int | None  # 去掉盈利最多的一组之后


def evaluate(run: TradingRun, resampling: Resampling, *, alpha: float, attempts: int, max_participation: str) -> TradingReport:
    if (run.start_ns - resampling.day_offset_ns) % DAY:
        raise ValueError("评估起点须与登记的每日分界对齐")
    net = [(p.at_ns, p.equity_low_e6 - p.external_flow_e6) for p in run.equity]
    total = net[-1][1] - net[0][1]
    if sum(p.net_e6 for p in run.positions) != total:
        raise ValueError("持仓盈亏之和与净值变化不符")
    daily = _daily(run, net)
    peak = drawdown = 0
    for _, x in net:
        gain = x - net[0][1]
        peak = max(peak, gain)
        drawdown = max(drawdown, peak - gain)

    groups: dict[str, int] = defaultdict(int)
    for p in run.positions:
        groups[p.group_id] += p.net_e6
    gross = sum(map(abs, groups.values()))
    requested = sum(o.requested_e2 for o in run.orders)
    unknown = sum(o.available_e2 is None for o in run.orders)
    mean_occupied, peak_occupied = _occupancy(run)
    closed = [p.closed_at_ns - p.opened_at_ns for p in run.positions if p.closed_at_ns is not None]
    return TradingReport(
        daily_net_e6=daily,
        daily_mean=mean_interval(daily, block=resampling.block_days, resamples=resampling.resamples, seed=resampling.seed, alpha=alpha, attempts=attempts),
        net_total_e6=total, max_drawdown_e6=drawdown, worst_day_e6=min(daily),
        valuation_gap_e6=run.equity[-1].equity_high_e6 - run.equity[-1].equity_low_e6,
        open_positions=sum(p.closed_at_ns is None for p in run.positions),
        fill_rate=sum(o.filled_e2 for o in run.orders) / requested if requested else None,
        unfilled=Counter(o.unfilled_reason for o in run.orders if o.unfilled_reason),
        depth_unknown=unknown,
        max_participation=None if unknown else max((o.filled_e2 / o.available_e2 for o in run.orders if o.available_e2), default=None),
        capacity_e2=None if unknown else sum(int(Fraction(max_participation) * o.available_e2) for o in run.orders),
        mean_occupied_e6=mean_occupied, peak_occupied_e6=peak_occupied,
        return_on_occupied_capital=total / mean_occupied if mean_occupied else None,
        mean_holding_ns=sum(closed) / len(closed) if closed else None,
        top_group_share=max(map(abs, groups.values())) / gross if gross else None,
        net_without_top_group_e6=total - max(0, *groups.values()) if groups else None,
    )  # fmt: skip


def metrics(report: TradingReport) -> dict[str, str]:
    """供判定使用的十进制文本。算不出的指标不给出，判定因此为证据不足，而不是按零处理。"""
    values = {
        LOWER_BOUND: report.daily_mean.lower,
        ATTEMPTS: report.daily_mean.attempts,
        "net_daily_mean_e6": report.daily_mean.mean,
        EFFECTIVE_BLOCKS: report.daily_mean.effective,
        "net_total_e6": report.net_total_e6,
        "worst_day_e6": report.worst_day_e6,
        "max_drawdown_e6": report.max_drawdown_e6,
        STRESS_LOSS: report.max_drawdown_e6,  # 回撤自期初起算，已不小于累计亏损与最差日
        "fill_rate": report.fill_rate,
        "return_on_occupied_capital": report.return_on_occupied_capital,
        "top_group_share": report.top_group_share,
        "net_without_top_group_e6": report.net_without_top_group_e6,
    }
    return {k: text(v) for k, v in values.items() if v is not None}


def text(value: int | float) -> str:
    return str(value) if isinstance(value, int) else f"{value:.12f}"


def _daily(run: TradingRun, net: list[tuple[int, int]]) -> tuple[int, ...]:
    """每日净变动。日末没有新记录时沿用上一条，没有交易的日子为零。"""
    out, i, last = [], 0, net[0][1]
    for end in range(run.start_ns + DAY, run.end_ns + 1, DAY):
        now = last
        while i < len(net) and (net[i][0] < end or end == run.end_ns):
            now = net[i][1]
            i += 1
        out.append(now - last)
        last = now
    return tuple(out)


def _occupancy(run: TradingRun) -> tuple[float, int]:
    changes: dict[int, int] = defaultdict(int)
    for p in run.positions:
        closed = run.end_ns if p.closed_at_ns is None else p.closed_at_ns
        if not run.start_ns <= p.opened_at_ns <= closed <= run.end_ns:
            raise ValueError(f"{p.market} 的持仓时间超出评估时段")
        changes[p.opened_at_ns] += p.cost_e6
        changes[closed] -= p.cost_e6
    held = area = peak = 0
    before = run.start_ns
    for t in sorted(changes):
        area += held * (t - before)
        held, before = held + changes[t], t
        peak = max(peak, held)
    return area / (run.end_ns - run.start_ns), peak
