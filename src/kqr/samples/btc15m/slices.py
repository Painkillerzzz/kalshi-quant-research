"""KXBTC15M 决策切片：每份计划内的合约在固定的七个剩余时刻各有一行，只含当时可见的内容。

三件事分开存放，互不引用：
- Slice 是决策输入。数值为定点整数，缺失写原因，不以零或 0.5 填充。以后才到的数据与从未收到的数据，在这里是同一个原因；
- Posterior 是事后核对，说明当时缺的那一秒后来到了没有，只供覆盖率报告，不得作为特征；
- 标签不在本模块，切片的构造函数也不接收标签。
"""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property

from kqr.book.types import BookView, taker_volume_e2
from kqr.catalog.types import ContractQuery
from kqr.core.canonical import digest, fixed
from kqr.models.btc15m.forward import Missing, realised_variance
from kqr.models.btc15m.inputs import SECOND, IndexTick
from kqr.models.btc15m.settlement import DEFAULT, Convention, require_settlement_index, window_seconds

SERIES, TASK = "KXBTC15M", "btc15m-up"
REMAINING_S = (840, 600, 300, 120, 60, 30, 10)
LENGTH_S = 900
MISSING, OBSERVED, CONFLICT = 0, 1, 2  # 指数序列逐秒的状态


@dataclass(frozen=True)
class Spec:
    """样本与特征的全部口径。任何一项改变都会改变 version，从而改变样本键。"""

    vol_windows_s: tuple[int, ...] = (60, 600)
    index_steps: int = 600
    index_max_age_s: int = 5
    book_steps: int = 60  # 每秒一步；同时是逐笔统计的窗口
    levels: int = 5
    book_max_age_s: int = 30
    max_trades: int = 256
    definition_max_age_s: int | None = None
    convention: Convention = DEFAULT

    def __post_init__(self):
        if min(*self.vol_windows_s, self.index_steps, self.index_max_age_s, self.book_steps, self.levels, self.book_max_age_s, self.max_trades) <= 0:
            raise ValueError("窗口、步数与时限须为正")

    @cached_property
    def version(self) -> str:
        c = self.convention
        row = {k: list(v) if isinstance(v, tuple) else v for k, v in vars(self).items() if k in self.__dataclass_fields__ and k != "convention"}
        return digest({"schema": "btc15m-slice/1", "remaining_s": list(REMAINING_S), "convention": [c.rounding, c.endpoint], **row})[:16]


@dataclass(frozen=True)
class Planned:
    """计划时段内的一个刻钟，由日历枚举，不从收到的行情推断。"""

    close_ns: int
    ticker: str | None  # 为空即没有观测到挂牌
    absence_evidence: str | None = None  # 证明当时确未挂牌的证据。维护日历只能提出候选，不能填在这里
    in_maintenance: bool = False  # 只作标注，不改变去留

    def __post_init__(self):
        if self.close_ns % (LENGTH_S * SECOND):
            raise ValueError("收盘须落在刻钟上")
        if self.ticker and self.absence_evidence:
            raise ValueError("已挂牌的刻钟不能同时证明未挂牌")

    @property
    def entity(self) -> str:
        """不含 ticker：代码后来才补上时，样本键不变。"""
        return f"{SERIES}@{self.close_ns // SECOND}"

    @property
    def status(self) -> str:
        return "listed" if self.ticker else "verified_absent" if self.absence_evidence else "unobserved"


def planned(start_ns: int, end_ns: int, tickers: dict[int, str], *, absent: dict[int, str] | None = None, maintenance: Iterable[tuple[int, int]] = ()) -> tuple[Planned, ...]:
    """收盘在 (start_ns, end_ns] 内的全部刻钟。"""
    step, spans = LENGTH_S * SECOND, tuple(maintenance)
    grid = range((start_ns // step + 1) * step, end_ns + 1, step)
    if stray := (set(tickers) | set(absent or {})) - set(grid):
        raise ValueError(f"有 {len(stray)} 个收盘时刻不在计划的刻钟上")
    return tuple(Planned(c, tickers.get(c), (absent or {}).get(c), any(a < c and c - step < b for a, b in spans)) for c in grid)


@dataclass(frozen=True)
class Cell:
    """一个特征。value 与 reason 恰居其一。"""

    value: int | None
    reason: str | None = None
    evidence_ids: tuple[str, ...] = ()
    available_at_ns: int | None = None
    tier: str | None = None

    def __post_init__(self):
        if (self.value is None) == (self.reason is None):
            raise ValueError("特征须恰有取值与缺失原因之一")
        if self.value is not None and (type(self.value) is not int or self.available_at_ns is None):
            raise ValueError("取值须为整数，并带有可用时刻")


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    unit: str
    scale: int  # 实际值 = 整数 / 10**scale
    source: str
    window_s: int | None = None
    max_age_s: int | None = None


def feature_specs(spec: Spec) -> tuple[FeatureSpec, ...]:
    f, idx, age = FeatureSpec, spec.index_max_age_s, spec.book_max_age_s
    return (
        f("strike_e2", "USD", 2, "contract"),
        f("strike_first_visible_ns", "ns", 0, "contract"),
        f("visible_close_ns", "ns", 0, "contract"),
        f("index_last_e8", "USD", 8, "index", max_age_s=idx),
        f("index_source_ns", "ns", 0, "index"),
        f("index_received_ns", "ns", 0, "index"),
        f("index_age_ns", "ns", 0, "index"),
        f("distance_e8", "USD", 8, "index+contract", max_age_s=idx),
        *(f(f"volatility_{w}s_e12", "1/sqrt(s)", 12, "index", w, idx) for w in spec.vol_windows_s),
        f("settle_known_count", "samples", 0, "index", 60),
        f("settle_known_sum_e8", "USD", 8, "index", 60),
        f("settle_gap_count", "samples", 0, "index", 60),
        f("settle_awaited_count", "samples", 0, "index", 60),
        f("bid_e4", "USD", 4, "book", max_age_s=age),
        f("ask_e4", "USD", 4, "book", max_age_s=age),
        f("bid_size_e2", "contracts", 2, "book", max_age_s=age),
        f("ask_size_e2", "contracts", 2, "book", max_age_s=age),
        f("spread_e4", "USD", 4, "book", max_age_s=age),
        f("bid_depth_e2", "contracts", 2, "book", max_age_s=age),
        f("ask_depth_e2", "contracts", 2, "book", max_age_s=age),
        f("book_age_ns", "ns", 0, "book", max_age_s=age),
        f("book_change_age_ns", "ns", 0, "book", max_age_s=age),
        f("taker_yes_e2", "contracts", 2, "trades", spec.book_steps, age),
        f("taker_no_e2", "contracts", 2, "trades", spec.book_steps, age),
        f("trade_count", "trades", 0, "trades", spec.book_steps, age),
    )


@dataclass(frozen=True)
class Sequences:
    """与框架无关的整数序列，时间从早到晚，末步即决策时刻。填充处为 0，真假只看状态与掩码。"""

    index_state: tuple[int, ...]  # [步]，MISSING / OBSERVED / CONFLICT
    index_e8: tuple[int, ...]
    index_offset_ns: tuple[int, ...]  # 源时刻减决策时刻，不大于 0
    index_received_offset_ns: tuple[int, ...]  # 收到时刻减决策时刻
    book_reason: tuple[str | None, ...]  # [步]，为空即该步盘口可用
    book_levels: tuple[int, ...]  # [步 × 买卖]，实有档数，不超过 levels
    book_price_e4: tuple[int, ...]  # [步 × 买卖 × 档]
    book_count_e2: tuple[int, ...]
    trade_offset_ns: tuple[int, ...]  # [笔]，可见时刻减决策时刻
    trade_price_e4: tuple[int, ...]
    trade_count_e2: tuple[int, ...]
    trade_taker_yes: tuple[int, ...]
    trade_is_block: tuple[int, ...]
    trades_dropped: int  # 超出 max_trades 而略去的较早笔数


@dataclass(frozen=True)
class Slice:
    sample_id: str
    environment: str
    entity: str
    ticker: str | None
    close_ns: int
    remaining_s: int
    decision_ns: int
    abandoned: str | None  # 这一行不能用来预测的原因；行仍保留在分母里
    cells: dict[str, Cell]
    sequences: Sequences

    @property
    def group_id(self) -> str:
        """同一份合约的七个时刻同组，切分时不得拆开。"""
        return self.entity


@dataclass(frozen=True)
class Posterior:
    """事后核对。三种缺失在决策时无从区分，只能在这里分开。"""

    sample_id: str
    scope: str  # lookback 或 settlement
    visible: int
    conflict: int
    late: int  # 已发生，决策之后才到
    never: int  # 已发生，本地始终没有收到
    unproven: int  # 已发生，只有没有可见时刻的回补
    not_due: int  # 决策时尚未发生
    max_delay_ns: int | None  # late 中最长的到达延迟


class Source:
    """一个环境的三类输入。只读；ticks 可含未来内容，由切片按可见时刻过滤。"""

    def __init__(self, environment: str, contracts: ContractQuery, books: BookView, ticks: Iterable[IndexTick]):
        self.environment, self.contracts, self.books = environment, contracts, books
        self._seconds: dict[int, list[IndexTick]] = {}
        for x in ticks:
            self._seconds.setdefault(x.second, []).append(x)

    def ticks(self, first_s: int, last_s: int) -> list[IndexTick]:
        return [x for s in range(first_s, last_s + 1) for x in self._seconds.get(s, ())]


def sample_id(environment: str, entity: str, decision_ns: int, spec: Spec) -> str:
    return digest({"environment": environment, "task": TASK, "entity": entity, "decision_ns": decision_ns, "definition": spec.version})[:32]


def build(source: Source, plan: Sequence[Planned], spec: Spec) -> tuple[Slice, ...]:
    return tuple(slice_at(source, p, d, spec) for p in plan if p.status != "verified_absent" for d in REMAINING_S)


def slice_at(source: Source, p: Planned, remaining_s: int, spec: Spec) -> Slice:
    t = p.close_ns - remaining_s * SECOND
    contract, close_ns, abandoned = _contract(source, p, t, spec)
    index = _Index(source, t, spec)
    book, steps = _book(source, p.ticker, t, spec)
    trades = source.books.trades_as_of(p.ticker, t, since_ns=t - spec.book_steps * SECOND + 1) if p.ticker else ()
    cells = contract | index.cells(contract["strike_e2"], close_ns) | book | _flow(steps, trades, t)
    names = [f.name for f in feature_specs(spec)]
    if set(names) != set(cells):
        raise AssertionError("特征与登记的清单不符")
    seq = Sequences(*index.sequence(), *_ladder(steps, spec), *_tape(trades, t, spec))
    return Slice(sample_id(source.environment, p.entity, t, spec), source.environment, p.entity, p.ticker, p.close_ns, remaining_s, t, abandoned,
                 {n: cells[n] for n in names}, seq)


def _contract(source: Source, p: Planned, t: int, spec: Spec) -> tuple[dict[str, Cell], int, str | None]:
    """目标价取决策时可见的定义。返回特征、结算窗口所依据的收盘时刻与放弃原因。"""
    names = ("strike_e2", "strike_first_visible_ns", "visible_close_ns")
    if p.ticker is None:
        return {n: Cell(None, "unobserved_listing") for n in names}, p.close_ns, "unobserved_listing"
    age = None if spec.definition_max_age_s is None else spec.definition_max_age_s * SECOND
    ask = lambda at: source.contracts.contract_as_of(source.environment, p.ticker, at, max_age_ns=age)  # noqa: E731
    a = ask(t)
    seen = tuple(x for x in (a.evidence_id, *a.related_evidence) if x)
    if not a.ok:
        return {n: Cell(None, a.reason, seen, a.available_at_ns, a.tier) for n in names}, p.close_ns, a.reason
    d = a.value.definition
    at = (seen, a.available_at_ns, a.tier)
    close = Cell(d.close_time_ns, None, *at)
    abandoned = "closed_early" if d.close_time_ns <= t else None
    if d.strike_status != "known" or d.floor_strike is None:
        return {names[0]: Cell(None, "strike_pending", *at), names[1]: Cell(None, "strike_pending", *at), names[2]: close}, d.close_time_ns, abandoned or "strike_pending"
    if a.value.comparison != "greater_or_equal" or d.strike_unit != "USD":
        return {n: Cell(None, "unsupported_terms", *at) for n in names}, d.close_time_ns, "unsupported_terms"
    first = _first_visible(ask, d.floor_strike, p.close_ns - LENGTH_S * SECOND, a.available_at_ns)
    return {names[0]: Cell(fixed(d.floor_strike, 2), None, *at), names[1]: Cell(first, None, *at), names[2]: close}, d.close_time_ns, abandoned


def _first_visible(ask, strike: str, open_ns: int, latest_ns: int) -> int:
    """现值最早在哪次观测可见。沿观测逐次回退，中间变过或断过就停在变化之后。"""
    first = latest_ns
    while True:
        a = ask(first - 1)
        if not a.ok or a.value.definition.floor_strike != strike or a.available_at_ns >= first:
            return first
        first = a.available_at_ns


class _Index:
    def __init__(self, source: Source, t: int, spec: Spec):
        self.t, self.now, self.spec = t, t // SECOND, spec
        self.first = self.now - max(*(w + spec.index_max_age_s for w in spec.vol_windows_s), spec.index_steps, 60 + spec.index_max_age_s)
        visible = [x for x in source.ticks(self.first, self.now) if x.available_at_ns is not None and x.available_at_ns <= t]
        require_settlement_index(visible)
        self.at: dict[int, tuple[int, int, str, str]] = {}  # 秒 → 状态、定点值、收到时刻、证据
        for x in sorted(visible, key=lambda x: (x.second, x.available_at_ns, x.evidence_id)):
            value, known = fixed(format(x.value, "f"), 8), self.at.get(x.second)
            if known is None:
                self.at[x.second] = (OBSERVED, value, x.available_at_ns, x.evidence_id)
            elif known[0] == OBSERVED and known[1] != value:
                self.at[x.second] = (CONFLICT, 0, x.available_at_ns, x.evidence_id)
        self.last = max(self.at, default=None)

    def cells(self, strike: Cell, close_ns: int) -> dict[str, Cell]:
        settle = self._settlement(close_ns)
        vols = [f"volatility_{w}s_e12" for w in self.spec.vol_windows_s]
        timing, valued = ("index_source_ns", "index_received_ns", "index_age_ns"), ("index_last_e8", "distance_e8", *vols)
        if self.last is None:
            return {n: Cell(None, "index_not_visible") for n in timing + valued} | settle
        state, value, got, evidence = self.at[self.last]
        at = ((evidence,), got, "V2")
        source_ns = self.last * SECOND
        out = {"index_source_ns": Cell(source_ns, None, *at), "index_received_ns": Cell(got, None, *at), "index_age_ns": Cell(self.t - source_ns, None, *at)}
        reason = "conflict" if state == CONFLICT else "stale" if self.t - source_ns > self.spec.index_max_age_s * SECOND else None
        if reason:
            return out | {n: Cell(None, reason, *at) for n in valued} | settle
        out["index_last_e8"] = Cell(value, None, *at)
        if strike.value is None:
            out["distance_e8"] = Cell(None, strike.reason, strike.evidence_ids, strike.available_at_ns, strike.tier)
        else:
            out["distance_e8"] = Cell(value - strike.value * 10**6, None, strike.evidence_ids + (evidence,), max(got, strike.available_at_ns), max(strike.tier, "V2"))
        return out | {n: self._volatility(w) for n, w in zip(vols, self.spec.vol_windows_s, strict=True)} | settle

    def _volatility(self, window_s: int) -> Cell:
        rows = {s: self.at[s] for s in range(self.last - window_s, self.last + 1) if s in self.at}
        at = ((self.at[self.last][3],), max(r[2] for r in rows.values()), "V2")
        if any(r[0] == CONFLICT for r in rows.values()):
            return Cell(None, "conflict", *at)
        try:
            variance, _ = realised_variance({s: r[1] for s, r in rows.items()}, self.last, window_s, 1)
        except Missing as e:
            if str(e) == "zero_volatility":  # 真实的零，不是缺失
                return Cell(0, None, *at)
            return Cell(None, str(e), *at)
        return Cell(round(math.sqrt(variance) * 10**12), None, *at)

    def _settlement(self, close_ns: int) -> dict[str, Cell]:
        """结算窗口内已知的样本。gap 是最新可见秒之前缺的，awaited 是之后到决策时刻还没到的；两者都不断言以后会不会到。"""
        names = ("settle_known_count", "settle_known_sum_e8", "settle_gap_count", "settle_awaited_count")
        window = window_seconds(close_ns // SECOND, self.spec.convention.endpoint)
        due = [s for s in window if s <= self.now]
        known = [self.at[s] for s in due if s in self.at]
        at = (tuple(r[3] for r in known[-1:]), max((r[2] for r in known), default=self.t), "V2")
        if any(r[0] == CONFLICT for r in known):
            return {n: Cell(None, "conflict", *at) for n in names}
        absent = [s for s in due if s not in self.at]
        gap = sum(self.last is not None and s < self.last for s in absent)
        return {n: Cell(v, None, *at) for n, v in zip(names, (len(known), sum(r[1] for r in known), gap, len(absent) - gap), strict=True)}

    def sequence(self) -> tuple[tuple, ...]:
        rows = []
        for s in range(self.now - self.spec.index_steps + 1, self.now + 1):
            state, value, got, _ = self.at.get(s, (MISSING, 0, self.t, ""))
            rows.append((state, value, s * SECOND - self.t, got - self.t))
        return tuple(zip(*rows, strict=True))


BOOK_CELLS = ("bid_e4", "ask_e4", "bid_size_e2", "ask_size_e2", "spread_e4", "bid_depth_e2", "ask_depth_e2", "book_age_ns", "book_change_age_ns")


def _book(source: Source, ticker: str | None, t: int, spec: Spec) -> tuple[dict[str, Cell], list]:
    """决策时刻的盘口，以及窗口内逐秒的历史。每一步都按那一刻当时可见的内容取，不用后来的簿改写。"""
    if ticker is None:
        return {n: Cell(None, "unobserved_listing") for n in BOOK_CELLS}, [None] * spec.book_steps
    entity = (source.environment, "book", ticker)
    steps = [source.books.as_of(entity, t - k * SECOND, max_age_ns=spec.book_max_age_s * SECOND) for k in reversed(range(spec.book_steps))]
    a = steps[-1]
    seen = tuple(x for x in (a.evidence_id, *a.related_evidence) if x)
    at = (seen, a.available_at_ns, a.tier)
    if not a.ok:
        return {n: Cell(None, a.reason, *at) for n in BOOK_CELLS}, steps
    b = a.value
    at = (seen, a.available_at_ns if a.available_at_ns is not None else b.changed_at_ns, a.tier)
    bid, ask = (side[0] if side else None for side in (b.bids, b.asks))
    some = lambda v: Cell(None, "one_sided_book", *at) if v is None else Cell(v, None, *at)  # noqa: E731
    return {
        "bid_e4": some(bid and bid[0]), "ask_e4": some(ask and ask[0]), "bid_size_e2": some(bid and bid[1]), "ask_size_e2": some(ask and ask[1]),
        "spread_e4": some(ask[0] - bid[0] if bid and ask else None),
        # 空的一侧是合法状态，深度为真实的零
        "bid_depth_e2": some(sum(c for _, c in b.bids[: spec.levels])), "ask_depth_e2": some(sum(c for _, c in b.asks[: spec.levels])),
        "book_age_ns": some(t - b.proved_at_ns), "book_change_age_ns": some(t - b.changed_at_ns),
    }, steps  # fmt: skip


def _flow(steps: list, trades: Sequence, t: int) -> dict[str, Cell]:
    """主动成交量。没收到逐笔不能证明没有成交，所以只有窗口内每一步盘口都可用、即订阅连续时，才把没有成交记为真实的零。"""
    names = ("taker_yes_e2", "taker_no_e2", "trade_count")
    bad = next((a for a in steps if a is None or not a.ok), steps[-1])
    if bad is None or not bad.ok:
        reason = "unobserved_listing" if bad is None else "trade_window_unproven"
        return {n: Cell(None, reason) for n in names}
    last = steps[-1]
    at = (tuple(x.evidence_id for x in trades[-1:]) or (last.evidence_id,), max((x.available_at_ns for x in trades), default=t), "V2")
    volume = taker_volume_e2(trades)
    return {n: Cell(v, None, *at) for n, v in zip(names, (volume["yes"], volume["no"], len(trades)), strict=True)}


def _ladder(steps: list, spec: Spec) -> tuple[tuple, ...]:
    reasons, counts, prices, sizes = [], [], [], []
    for a in steps:
        reasons.append("unobserved_listing" if a is None else a.reason)
        for side in (a.value.bids, a.value.asks) if a is not None and a.ok else ((), ()):
            top = side[: spec.levels]
            pad = (0,) * (spec.levels - len(top))
            counts.append(len(top))
            prices += [x[0] for x in top] + [*pad]
            sizes += [x[1] for x in top] + [*pad]
    return tuple(reasons), tuple(counts), tuple(prices), tuple(sizes)


def _tape(trades: Sequence, t: int, spec: Spec) -> tuple:
    kept = trades[-spec.max_trades :]
    columns = ([x.available_at_ns - t for x in kept], [x.yes_price_e4 for x in kept], [x.count_e2 for x in kept], [int(x.taker_outcome_side == "yes") for x in kept], [int(x.is_block_trade) for x in kept])
    return *map(tuple, columns), len(trades) - len(kept)


def audit(source: Source, s: Slice, spec: Spec) -> tuple[Posterior, ...]:
    """事后逐秒核对。读取决策之后才到的数据，输出不得进入特征。"""
    now = s.decision_ns // SECOND
    end = s.cells["visible_close_ns"].value or s.close_ns
    scopes = {"lookback": range(now - spec.index_steps + 1, now + 1), "settlement": window_seconds(end // SECOND, spec.convention.endpoint)}
    out = []
    for scope, seconds in scopes.items():
        n, delays = dict.fromkeys(("visible", "conflict", "late", "never", "unproven", "not_due"), 0), []
        for second in seconds:
            rows = source.ticks(second, second)
            timed = [x for x in rows if x.available_at_ns is not None]
            seen = [x for x in timed if x.available_at_ns <= s.decision_ns]
            if second > now:
                n["not_due"] += 1
            elif seen:
                n["visible" if len({x.value for x in seen}) == 1 else "conflict"] += 1
            elif timed:
                n["late"] += 1
                delays.append(min(x.available_at_ns for x in timed) - second * SECOND)
            else:
                n["unproven" if rows else "never"] += 1
        out.append(Posterior(s.sample_id, scope, **n, max_delay_ns=max(delays, default=None)))
    return tuple(out)
