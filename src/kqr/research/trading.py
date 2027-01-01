"""交易评估。只读账本导出的净值、持仓与订单结果，不自行计算成交价、费用或收益。

净值用可清算价值的下界；缺报价的持仓因此按最坏情形计入，上下界之差单列。
持仓盈亏之和必须与净值变化相等，否则拒绝出报告：有样本被漏掉，或成本被扣了两次。
"""

from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction

from kqr.core.canonical import digest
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
    market: str
    side: str  # 做多哪一边
    book_id: str | None  # 到达时所见的盘口；没有可用盘口时为空
    requested_e2: int
    filled_e2: int
    visible: tuple[tuple[int, int], ...] | None  # 到达时限价以内的公开各档 (价位, 数量)，未经折扣；成交不受可见深度约束的机制（例如挂单）写空，表示不可估
    takes: tuple[tuple[int, int, int], ...]  # 撮合实际消耗的各档 (公开价位, 数量, 此前已被本方消耗的数量)，含回报丢失、尚未入账的
    unfilled_reason: str | None

    def __post_init__(self):
        if not 0 <= self.filled_e2 <= self.requested_e2 or self.requested_e2 == 0:
            raise ValueError("成交量须在零与请求量之间")
        if self.side not in ("yes", "no"):
            raise ValueError(f"方向不合法: {self.side}")
        if self.visible is not None and (len(dict(self.visible)) != len(self.visible) or any(n <= 0 for _, n in self.visible)):
            raise ValueError("可见深度的价位须唯一，数量为正")
        if self.visible and self.book_id is None:
            raise ValueError("有可见深度须写明盘口")
        if self.visible is not None:
            depth = dict(self.visible)
            for price, count, before in self.takes:
                if count <= 0 or before < 0 or before + count > depth.get(price, 0):
                    raise ValueError(f"{self.intent_id} 在价位 {price} 消耗 {before} + {count}，超出可见深度 {depth.get(price, 0)}")
            if len({t[0] for t in self.takes}) != len(self.takes) or self.filled_e2 > sum(t[1] for t in self.takes):
                raise ValueError("成交量超出逐档消耗合计，或同一价位重复列出")
        if self.filled_e2 == 0 and not self.unfilled_reason:
            raise ValueError("零成交须有原因")

    @property
    def available_e2(self) -> int | None:
        return None if self.visible is None else sum(n for _, n in self.visible)


@dataclass(frozen=True)
@strict
class Valuation:
    """一次估值中某个持仓的依据。没有可用报价时下界为零，并写明原因。"""

    at_ns: int
    market: str
    low_e6: int
    high_e6: int
    basis: str  # quote 可平仓报价；result 已公布的结果；其余为缺报价的原因
    evidence_id: str | None = None  # 以下仅报价有
    available_at_ns: int | None = None
    tier: str | None = None
    fee_version_id: str | None = None
    fee_status: str | None = None
    fee_evidence_id: str | None = None
    fee_available_at_ns: int | None = None
    fee_tier: str | None = None

    def __post_init__(self):
        if self.basis == "quote":
            fee = self.fee_version_id, self.fee_status, self.fee_evidence_id, self.fee_available_at_ns, self.fee_tier
            if None in (self.evidence_id, self.available_at_ns, self.tier, *fee):
                raise ValueError("报价估值须写明报价与费率各自的证据、可用时刻与版本")
            if max(self.available_at_ns, self.fee_available_at_ns) > self.at_ns:
                raise ValueError("估值使用了当时尚不可见的报价或费率")


@dataclass(frozen=True)
@strict
class FillPoint:
    """一笔成交入账。时刻为送达本方、计入净值的时刻。"""

    at_ns: int
    market: str
    count_e2: int

    def __post_init__(self):
        if self.count_e2 <= 0:
            raise ValueError("成交数量须为正")


@dataclass(frozen=True)
@strict
class TradingRun:
    ledger_digest: str  # 只覆盖账本事实
    input_digest: str  # 覆盖评估的全部输入：事实、回放清单与记录、撮合记录、估值时刻与依据、分组
    start_ns: int
    end_ns: int
    equity: tuple[EquityPoint, ...]
    positions: tuple[PositionOutcome, ...]
    orders: tuple[OrderOutcome, ...]  # 按到达先后，未到达的在后
    valuations: tuple[Valuation, ...]
    issues: tuple[str, ...]  # 使本次结果不可认证的事项，来自账本与撮合；为空才可认证
    fills: tuple[FillPoint, ...] = ()  # 按入账先后；省略时不能扣除其他成本
    venue_coverage: Mapping[str, tuple[tuple[int, int, str | None], ...]] = field(default_factory=dict)  # 导出时重跑交易所线所得，各市场逐次决策时撮合能否成交，收样据此核对同源记录

    def __post_init__(self):
        if not self.ledger_digest or not self.input_digest:
            raise ValueError("缺少账本摘要或评估输入摘要")
        if self.end_ns <= self.start_ns or (self.end_ns - self.start_ns) % DAY:
            raise ValueError("评估时段须为整天")
        times = [p.at_ns for p in self.equity]
        if not times or times[0] != self.start_ns or times != sorted(times) or times[-1] > self.end_ns:
            raise ValueError("净值须从评估起点开始，按时间排列，且不超出时段")
        if any(p.equity_low_e6 > p.equity_high_e6 for p in self.equity):
            raise ValueError("净值下界高于上界")
        if self.fills:
            booked = [f.at_ns for f in self.fills]
            if booked != sorted(booked) or booked[0] < self.start_ns or booked[-1] > self.end_ns:
                raise ValueError("成交须按入账先后排列，且不超出时段")
            filled: Counter = Counter()
            for o in self.orders:
                filled[o.market] += o.filled_e2
            for f in self.fills:
                filled[f.market] -= f.count_e2
            if any(filled.values()):
                raise ValueError("逐笔成交与各意图的成交量不符")
        _shared_depth(self.orders)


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
    max_participation: float | None  # 逐档计算，含此前仍占用该价位的本方消耗
    capacity_e2: int | None  # 按参与率上限可成交的数量。同一市场同一方向的同一价位在整个时段只计一次，取所见最大值，不计补量；忽略自身冲击
    mean_occupied_e6: float
    peak_occupied_e6: int
    return_on_occupied_capital: float | None  # 整个时段，不年化
    mean_holding_ns: float | None
    top_group_share: float | None
    net_without_top_group_e6: int | None  # 去掉盈利最多的一组之后
    input_digest: str
    issues: tuple[str, ...]

    @property
    def certifiable(self) -> bool:
        """为假时本报告只作工程核对，不给出晋级所需的置信下界。"""
        return not self.issues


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
        max_participation=None if unknown else max(((before + count) / dict(o.visible)[price] for o in run.orders for price, count, before in o.takes), default=None),
        capacity_e2=None if unknown else _capacity(run.orders, Fraction(max_participation)),
        mean_occupied_e6=mean_occupied, peak_occupied_e6=peak_occupied,
        return_on_occupied_capital=total / mean_occupied if mean_occupied else None,
        mean_holding_ns=sum(closed) / len(closed) if closed else None,
        top_group_share=max(map(abs, groups.values())) / gross if gross else None,
        net_without_top_group_e6=total - max(0, *groups.values()) if groups else None,
        input_digest=run.input_digest, issues=run.issues,
    )  # fmt: skip


def with_extra_cost(run: TradingRun, extra_cost_e6: int) -> TradingRun:
    """扣除登记的、账本没有记入的每张其他成本。随每笔成交入账时扣，之后的成交不影响此前的净值。

    同一市场按累计数量向上取整到 1e-6 美元，每笔扣增量，各笔之和因此等于期末累计应扣数。
    """
    if type(extra_cost_e6) is not int or extra_cost_e6 < 0:
        raise ValueError("其他成本须为非负整数")
    if not extra_cost_e6:
        return run
    counts: dict[str, int] = defaultdict(int)
    charges: list[tuple[int, int]] = []  # (入账时刻, 至此累计扣款)
    due = lambda n: -(-extra_cost_e6 * n // 100)  # noqa: E731
    total = 0
    for f in run.fills:
        total += due(counts[f.market] + f.count_e2) - due(counts[f.market])
        counts[f.market] += f.count_e2
        charges.append((f.at_ns, total))
    if set(counts) != {p.market for p in run.positions}:
        raise ValueError("有成交的市场与持仓不一致")

    def taken(at_ns: int) -> int:
        i = bisect_right(charges, at_ns, key=lambda c: c[0])
        return charges[i - 1][1] if i else 0

    return replace(
        run, input_digest=digest([run.input_digest, "extra_cost_e6", extra_cost_e6]),
        # 期初净值先于起点时刻的成交，不扣
        equity=tuple(p if i == 0 else replace(p, equity_low_e6=p.equity_low_e6 - taken(p.at_ns), equity_high_e6=p.equity_high_e6 - taken(p.at_ns)) for i, p in enumerate(run.equity)),
        positions=tuple(replace(p, net_e6=p.net_e6 - due(counts[p.market])) for p in run.positions),
    )  # fmt: skip


def metrics(report: TradingReport) -> dict[str, str]:
    """供判定使用的十进制文本。算不出的指标不给出，判定因此为证据不足，而不是按零处理。

    存在不可认证事项时不给出置信下界，因此不能晋级；其余指标照常给出，否决标准仍然有效。
    """
    values = {
        LOWER_BOUND: report.daily_mean.lower if report.certifiable else None,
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


def _shared_depth(orders: tuple[OrderOutcome, ...]) -> None:
    """同一份盘口的每个价位由全部意图共用：后到的须承认先到的消耗，对同一价位所见的公开量也须相同。"""
    public: dict[tuple, int] = {}
    used: dict[tuple, int] = {}
    for o in orders:
        for price, count in o.visible or ():
            key = o.market, o.side, o.book_id, price
            if public.setdefault(key, count) != count:
                raise ValueError(f"{o.market} 盘口 {o.book_id} 价位 {price} 的可见深度前后不一")
        for price, count, before in o.takes:
            key = o.market, o.side, o.book_id, price
            if before < used.get(key, 0):
                raise ValueError(f"{o.market} {o.side} 盘口 {o.book_id} 价位 {price} 的深度重复使用: 已消耗 {used[key]}，{o.intent_id} 只计 {before}")
            used[key] = before + count


def _capacity(orders: tuple[OrderOutcome, ...], share: Fraction) -> int:
    levels: dict[tuple, int] = {}
    for o in orders:
        for price, count in o.visible or ():
            key = o.market, o.side, price
            levels[key] = max(levels.get(key, 0), count)
    return sum(int(share * n) for n in levels.values())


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
