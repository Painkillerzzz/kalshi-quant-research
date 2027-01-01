"""KXBTC15M 接入共享数据入口：样本全集与特征构建。切片、落盘、标签存取与覆盖报告用 kqr.data 的。

每份计划内的合约在固定的七个剩余时刻各有一个样本。取数只经绑定决策时刻的 DecisionView，以后才到的与从未收到的
在这里是同一个原因；两者只在 audit 里事后分开，其结果不得作为特征。
"""

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from kqr.book.types import BookView, taker_volume_e2
from kqr.catalog.types import Contract, ContractQuery, ExploratoryContract
from kqr.core.canonical import fixed
from kqr.core.visibility import Answer, Fact, FactTable
from kqr.data.hindsight import LabelRow
from kqr.data.store import Dataset
from kqr.data.types import EXPLORATION_ONLY, Axis, DecisionView, FeatureSet, FeatureSpec, Sample, SequenceSpec, Stamp, Step, UniverseRow, Value
from kqr.data.types import Sequence as Series
from kqr.data.types import Slice as Piece
from kqr.data.view import Facts, merged, stamp_of
from kqr.models.btc15m.forward import Missing, realised_variance
from kqr.models.btc15m.inputs import SECOND, SETTLEMENT_INDEX, IndexTick
from kqr.models.btc15m.settlement import DEFAULT, Convention, require_settlement_index, window_seconds
from kqr.models.interface import MarketTerms

SERIES, TASK, DEFINITION = "KXBTC15M", "btc15m", "btc15m-7/1"
REMAINING_S = (840, 600, 300, 120, 60, 30, 10)
PAYS_E4 = {"yes": 10_000, "no": 0}  # YES 每张所得，标签与回放共用
LENGTH_S = 900
CLOCK_SLACK_S = 5  # 容许本地时钟慢于交易所的秒数。逐笔的收到时刻早于成交时刻超过它，覆盖证明作废
SOURCES = ("book", "contract", "index", "trade")
QUERIES = ("contract_as_of", "explore_as_of")  # 正式、探索两种合约查询，写进样本与标签的清单


def contract_at(contracts: ContractQuery, environment: str, ticker: str, at_ns: int, *, exploratory: bool, max_age_ns: int | None = None, min_tier: str = "V2") -> Answer:
    """本域查合约只经这里。正式只认已核准的映射；探索另问 explore_as_of，答案带映射状态，只供探索、模拟与诊断。"""
    a = (contracts.explore_as_of if exploratory else contracts.contract_as_of)(environment, ticker, at_ns, max_age_ns=max_age_ns, min_tier=min_tier)
    return _of_kind(a, ticker, exploratory)


def _of_kind(a: Answer, ticker: str, exploratory: bool) -> Answer:
    want = ExploratoryContract if exploratory else Contract
    if a.ok and type(a.value) is not want:
        raise TypeError(f"{ticker} 应得到 {want.__name__}，实为 {type(a.value).__name__}")
    return a


# ---- 样本全集 ----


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


def checked(plan: Iterable[Planned]) -> tuple[Planned, ...]:
    """每个刻钟一项，每份合约只属于一个刻钟。"""
    plan = tuple(plan)
    for what, keys in (("刻钟", [p.close_ns for p in plan]), ("合约", [p.ticker for p in plan if p.ticker])):
        if again := [k for k, n in Counter(keys).items() if n > 1]:
            raise ValueError(f"计划内{what}重复: {again[0]}")
    return plan


def universe(environment: str, plan: Iterable[Planned], contracts: ContractQuery, *, exploratory: bool = False) -> tuple[UniverseRow, ...]:
    """计划内的每个刻钟七行。有证据确认未挂牌的除外。放弃原因只用决策时已知的。映射待核准的，只有 exploratory 时才入选。"""
    out = []
    for p in checked(plan):
        if p.status == "verified_absent":
            continue
        for left in REMAINING_S:
            t = p.close_ns - left * SECOND
            known, why = _listing(contracts, environment, p, t, exploratory)
            gone = {} if why is None else {"excluded": why, "excluded_known_at_ns": t}
            sample = Sample(environment, TASK, ("slot", SERIES, str(p.close_ns // SECOND)), t, DEFINITION)
            out.append(UniverseRow(sample, SERIES, known[:1], known[1:], p.entity, SOURCES, **gone))
    return tuple(out)


def _listing(contracts: ContractQuery, environment: str, p: Planned, t: int, exploratory: bool) -> tuple[tuple[str, ...], str | None]:
    """(事件, 市场) 与放弃原因。目标价未公布不放弃，由模型自行处理。"""
    if p.ticker is None:
        return (), "unobserved_listing"
    a = contract_at(contracts, environment, p.ticker, t, exploratory=exploratory)
    if not a.ok:
        return (), a.reason
    d = a.value.definition
    if (d.series_ticker, d.ticker) != (SERIES, p.ticker) or not _in_slot(d.close_time_ns, p):
        raise ValueError(f"{p.ticker} 的定义不属于收盘为 {p.close_ns} 的刻钟")
    wrong = d.strike_status == "known" and (a.value.comparison != "greater_or_equal" or d.strike_unit != "USD" or d.floor_strike is None)
    return (d.event_ticker, d.ticker), "closed_early" if d.close_time_ns <= t else "unsupported_terms" if wrong else None


def _in_slot(close_ns: int, p: Planned) -> bool:
    """收盘恰为计划时刻，或在本刻钟之内提早。"""
    return p.close_ns - LENGTH_S * SECOND < close_ns <= p.close_ns


# ---- 数据源 ----


@dataclass(frozen=True)
class Definitions:
    """把合约查询接成按实体分派的数据源。"""

    contracts: ContractQuery
    exploratory: bool = False

    def as_of(self, entity, decision_time_ns, *, max_age_ns, min_tier="V2") -> Answer:
        return contract_at(self.contracts, entity[0], entity[2], decision_time_ns, exploratory=self.exploratory, max_age_ns=max_age_ns, min_tier=min_tier)


@dataclass(frozen=True)
class Strikes:
    """现行目标价最早可见的那次观测。沿观测逐次回退，中间变过或断过就停在变化之后。"""

    contracts: ContractQuery
    exploratory: bool = False

    def as_of(self, entity, decision_time_ns, *, max_age_ns, min_tier="V2") -> Answer:
        ask = lambda at: contract_at(self.contracts, entity[0], entity[2], at, exploratory=self.exploratory, max_age_ns=max_age_ns, min_tier=min_tier)  # noqa: E731
        now = ask(decision_time_ns)
        if not now.ok:
            return now
        strike = now.value.definition.floor_strike
        if strike is None:
            return Answer(reason="not_yet_available")
        while (a := ask(now.available_at_ns - 1)).ok and a.value.definition.floor_strike == strike:
            now = a
        return replace(now, value=strike)


def index_facts(ticks: Iterable[IndexTick], environment: str) -> tuple[Fact, ...]:
    """结算指数的逐秒记录。其他现货价格一律拒绝，不能代替 BRTI。取值为美元的 10^8 倍。"""
    ticks = list(ticks)
    require_settlement_index(ticks)
    entity = environment, "index", SETTLEMENT_INDEX
    return tuple(Fact(entity, (x.second,), fixed(format(x.value, "f"), 8), x.evidence_id, x.available_at_ns, "V3" if x.available_at_ns is None else "V1", x.second * SECOND) for x in ticks)


@dataclass(frozen=True)
class TradeFeed:
    """逐笔订阅的覆盖证明：成交时刻在 [since, proved) 内的非大宗逐笔已全部收到。须由逐笔频道自己的确认与序号得出，盘口连续证明不了它。

    作为事实登记在 (环境, "trade_feed", 市场) 下，取值为空即自此中断。
    """

    since_ns: int
    proved_ns: int

    def __post_init__(self):
        if self.since_ns > self.proved_ns:
            raise ValueError("覆盖的起点晚于终点")


@dataclass(frozen=True)
class TradeProofs:
    """把盘口库逐笔频道的覆盖证明（trade_coverage_as_of）接成 trade_feed 数据源，答案原样交出。龄期由特征构建按 proved_ns 判断。"""

    store: object

    def as_of(self, entity, decision_time_ns, *, max_age_ns, min_tier="V2") -> Answer:
        if max_age_ns is not None:
            raise ValueError("覆盖证明不在这里限龄期")
        if entity[0] != self.store.environment:
            raise ValueError(f"本库为 {self.store.environment}，不回答 {entity[0]}")
        return self.store.trade_coverage_as_of(entity[2], decision_time_ns)


def sources(contracts: ContractQuery, books: BookView, feeds: Facts | None, ticks: Iterable[IndexTick], environment: str, *, exploratory: bool = False) -> Mapping[str, Facts]:
    """feeds 为逐笔订阅的覆盖证明，须与 books 出自同一个盘口库：经 TradeProofs(books) 接入。没有就传空，逐笔统计随之一律写 window_unproven。

    拿甲库的证明配乙库的逐笔，会把乙库漏收的成交写成确定的零。写成事实表的证明无从核对出处，只供合成环境。
    """
    if isinstance(feeds, TradeProofs):
        if feeds.store is not books:
            raise ValueError("覆盖证明与逐笔须出自同一个盘口库")
        if feeds.store.environment != environment:
            raise ValueError("盘口库属于另一个环境")
    elif feeds is not None and environment != "synthetic":
        raise ValueError("事实表形式的覆盖证明只供合成环境，真实数据须经 TradeProofs 接入")
    feeds = FactTable(()) if feeds is None else feeds
    return {"trade_feed": feeds, "contract": Definitions(contracts, exploratory), "strike": Strikes(contracts, exploratory), "book": books, "index": FactTable(index_facts(ticks, environment))}


# ---- 特征 ----


@dataclass(frozen=True)
class Spec:
    """窗口、步数与时限。任何一项改变都会改变特征版本，不改变样本键。"""

    vol_windows_s: tuple[int, ...] = (60, 600)
    index_steps: int = 600
    index_max_age_s: int = 5
    book_steps: int = 60  # 每秒一步
    trade_window_s: int = 60
    levels: int = 5
    book_max_age_s: int = 30
    trade_proof_age_s: int = 30  # 逐笔覆盖证明的龄期上限
    max_trades: int = 256
    convention: Convention = DEFAULT

    def __post_init__(self):
        if min(*self.vol_windows_s, self.index_steps, self.index_max_age_s, self.book_steps, self.levels, self.book_max_age_s, self.trade_window_s, self.trade_proof_age_s, self.max_trades) <= 0:
            raise ValueError("窗口、步数与时限须为正")


def feature_set(s: Spec, *, exploratory: bool = False) -> FeatureSet:
    """探索样本另有一列映射状态，特征版本随之不同，按正式版本登记的模型不收。该列只用来标明用途，不应喂给模型。"""
    f = lambda name, unit, places, what, source, window=None, age=None: FeatureSpec(name, "fixed", unit, what, source, places, window_ns=window and window * SECOND, max_age_ns=age and age * SECOND)  # noqa: E731
    idx, book, con, tape, ia, ba, ta = ("index",), ("book",), ("contract",), ("trade",), s.index_max_age_s, s.book_max_age_s, s.trade_proof_age_s
    settle = f"收盘前 60 个结算样本（{s.convention.endpoint}）中"
    flag = lambda name, what: FeatureSpec(name, "bool", "", what, tape)  # noqa: E731
    return FeatureSet(
        "btc15m", "1",
        (
            *((FeatureSpec("mapping_status", "category", "", "决策时规则映射的状态，只供标明用途", con, categories=("mapped", "proposed")),) if exploratory else ()),
            f("strike", "USD", 2, "决策时可见的目标价", con),
            f("strike_age", "ns", 0, "现行目标价首次可见至今", con),
            f("remaining", "ns", 0, "按当时可见的收盘时刻计的剩余时间", con),
            f("index_last", "USD", 8, "最新可见的指数秒值", idx, age=ia),
            f("index_age", "ns", 0, "最新秒值的源时刻至今", idx),
            f("index_delay", "ns", 0, "最新秒值由源时刻到收到", idx),
            f("distance", "USD", 8, "最新指数减目标价", ("index", "contract"), age=ia),
            *(f(f"volatility_{w}s", "1/sqrt(s)", 12, "逐秒相对收益的均方根", idx, w, ia) for w in s.vol_windows_s),
            f("settle_known", "sample", 0, settle + "已知的个数", ("index", "contract"), 60),
            f("settle_sum", "USD", 8, settle + "已知值之和", ("index", "contract"), 60),
            f("settle_gap", "sample", 0, settle + "最新可见秒之前缺的个数", ("index", "contract"), 60),
            f("settle_awaited", "sample", 0, settle + "最新可见秒之后、决策之前还没到的个数", ("index", "contract"), 60),
            f("bid", "USD", 4, "YES 最优买价", book, age=ba),
            f("ask", "USD", 4, "YES 最优卖价", book, age=ba),
            f("bid_size", "contract", 2, "最优买价数量", book, age=ba),
            f("ask_size", "contract", 2, "最优卖价数量", book, age=ba),
            f("spread", "USD", 4, "最优卖价减最优买价", book, age=ba),
            f("bid_depth", "contract", 2, f"买方前 {s.levels} 档数量", book, age=ba),
            f("ask_depth", "contract", 2, f"卖方前 {s.levels} 档数量", book, age=ba),
            f("book_age", "ns", 0, "订阅最后被证明连续至今", book, age=ba),
            f("book_change_age", "ns", 0, "盘口最后变动至今", book, age=ba),
            # 逐笔窗口按成交时刻取，止于订阅最后被证明连续的时刻，不止于决策时刻
            f("taker_yes", "contract", 2, "主动方得到 YES 的成交量，不含大宗", tape, s.trade_window_s, ta),
            f("taker_no", "contract", 2, "主动方得到 NO 的成交量，不含大宗", tape, s.trade_window_s, ta),
            f("trade_count", "trade", 0, "逐笔条数，不含大宗", tape, s.trade_window_s, ta),
            f("trade_window_age", "ns", 0, "逐笔窗口的终点至今", tape, age=ta),
        ),
        (
            SequenceSpec("index_path", "grid", s.index_steps * SECOND, s.index_steps, (f("index", "USD", 8, "指数秒值", idx), f("delay", "ns", 0, "该秒由源时刻到收到", idx)), step_ns=SECOND),
            SequenceSpec("book_levels", "grid", s.book_steps * SECOND, s.book_steps, (f("price", "USD", 4, "价格", book, age=ba), f("size", "contract", 2, "数量", book, age=ba)), step_ns=SECOND,
                         axes=(Axis("side", ("bid", "ask")), Axis("level", tuple(map(str, range(s.levels)))))),
            SequenceSpec("trades", "visible", s.trade_window_s * SECOND, s.max_trades, (f("trade_price", "USD", 4, "YES 成交价", tape), f("trade_size", "contract", 2, "数量", tape), flag("taker_is_yes", "主动方得到 YES"), flag("is_block", "场外大宗"))),
            SequenceSpec("trade_feed", "grid", s.trade_window_s * SECOND, s.trade_window_s, (flag("covered", "成交时刻在该步之前一秒内的非大宗逐笔已证明收全；缺失即 trades 里这一秒的成交可能不全"),), step_ns=SECOND),
        ),
    )  # fmt: skip


def _mapping(status: str, seen: Stamp) -> Value:
    """经探索查询得来的一律带标记，已核准的也一样：漏传探索标志时，写不成正式切片。"""
    return Value("mapping_status", status, None, seen, quality_flags=(EXPLORATION_ONLY,))


@dataclass(frozen=True)
class Btc15m:
    spec: Spec = Spec()
    exploratory: bool = False  # 须与数据源、build 的同名参数一致
    features: FeatureSet = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "features", feature_set(self.spec, exploratory=self.exploratory))

    def extract(self, row: UniverseRow, view: DecisionView) -> tuple[tuple[MarketTerms, ...], tuple[Value, ...], tuple[Series, ...]]:
        env, ticker, t = row.sample.environment, row.tickers[0], view.now_ns
        a = _of_kind(view.as_of((env, "contract", ticker), max_age_ns=None), ticker, self.exploratory)
        if not a.ok:
            raise ValueError(f"{ticker} 在决策时没有可用定义，不应入选: {a.reason}")
        d, seen = a.value.definition, stamp_of(a)
        terms = MarketTerms(ticker, d.definition_sha256, a.value.comparison or "pending", d.floor_strike, d.cap_strike, d.strike_unit, d.close_time_ns, seen.evidence_ids[0], seen.tier, seen.available_at_ns)
        pending = d.strike_status != "known" or d.floor_strike is None
        first = None if pending else view.as_of((env, "strike", ticker), max_age_ns=None)
        contract = (
            Value("strike", None if pending else fixed(d.floor_strike, 2), "strike_pending" if pending else None, seen),
            Value("strike_age", None, "strike_pending", seen) if pending else Value("strike_age", t - first.available_at_ns, None, stamp_of(first)),
            Value("remaining", d.close_time_ns - t, None, seen),
        )
        index = _Index(view, env, self.spec)
        steps = [view.book_at(ticker, t - k * SECOND, max_age_ns=self.spec.book_max_age_s * SECOND) for k in reversed(range(self.spec.book_steps))]
        tape = _Tape(view, env, ticker, self.spec, seen)
        mapping = (_mapping(a.value.mapping_status, seen),) if self.exploratory else ()
        values = (*mapping, *contract, *index.values(contract[0]), *index.settlement(d.close_time_ns, seen), *_book(steps[-1], t, self.spec.levels), *tape.values())
        return (terms,), values, (index.sequence(), self._ladder(steps, t), *tape.sequences())

    def _ladder(self, steps: list[Answer], t: int) -> Series:
        out, n = [], self.spec.levels
        for k, a in enumerate(steps, 1 - len(steps)):
            if not a.ok:
                cells, why = (None,) * (4 * n), (a.reason,) * (4 * n)
            else:
                cells = tuple(v for side in (a.value.bids, a.value.asks) for i in range(n) for v in (side[i] if i < len(side) else (None, None)))
                why = tuple("no_level" if v is None else None for v in cells)
            out.append(Step(t + k * SECOND, cells, why, stamp_of(a)))
        return Series("book_levels", tuple(out))


def _trade_stamp(x, seq: int = 0) -> Stamp:
    return Stamp((x.evidence_id,), "V1", x.available_at_ns, source_time_ns=x.trade_time_ms * 10**6, seq=seq, basis="query")


def _over(stamps: Sequence[Stamp], age_from_ns: int | None = None) -> Stamp:
    """整段窗口的证据只列最后一条，可见时刻取全部的最晚。逐秒证据在 index_path。"""
    return replace(merged(stamps, age_from_ns=age_from_ns), evidence_ids=stamps[-1].evidence_ids)


class _Index:
    def __init__(self, view: DecisionView, environment: str, spec: Spec):
        self.t, self.now, self.spec = view.now_ns, view.now_ns // SECOND, spec
        since = self.now - max(*(w + spec.index_max_age_s for w in spec.vol_windows_s), spec.index_steps, 60 + spec.index_max_age_s)
        self.at = dict(view.each_as_of((environment, "index", SETTLEMENT_INDEX), since=since, until=self.now + 1))
        self.last = max(self.at, default=None)

    def _stamp(self, second: int) -> Stamp:
        return stamp_of(self.at[second], source_time_ns=second * SECOND)

    def values(self, strike: Value) -> tuple[Value, ...]:
        vols = [(f"volatility_{w}s", w) for w in self.spec.vol_windows_s]
        if self.last is None:
            return tuple(Value(n, None, "not_yet_available") for n in ("index_last", "index_age", "index_delay", "distance", *(n for n, _ in vols)))
        a, at, age = self.at[self.last], self._stamp(self.last), self.t - self.last * SECOND
        timing = Value("index_age", age, None, at), Value("index_delay", a.available_at_ns - self.last * SECOND, None, at)
        if reason := a.reason or ("stale" if age > self.spec.index_max_age_s * SECOND else None):
            return Value("index_last", None, reason, at), *timing, *(Value(n, None, reason, at) for n in ("distance", *(n for n, _ in vols)))
        far = Value("distance", None, strike.reason, strike.stamp) if strike.value is None else Value("distance", a.value - strike.value * 10**6, None, merged((strike.stamp, at), age_from_ns=at.age_from_ns))
        return Value("index_last", a.value, None, at), *timing, far, *(self._volatility(n, w) for n, w in vols)

    def _volatility(self, name: str, window_s: int) -> Value:
        rows = {s: self.at[s] for s in range(self.last - window_s, self.last + 1) if s in self.at}
        at = _over([self._stamp(s) for s in rows], self.last * SECOND)
        if not all(a.ok for a in rows.values()):
            return Value(name, None, "conflict", at)
        try:
            variance, _ = realised_variance({s: a.value for s, a in rows.items()}, self.last, window_s, 1)
        except Missing as e:
            return Value(name, 0, None, at) if str(e) == "zero_volatility" else Value(name, None, str(e), at)  # 真实的零，不是缺失
        return Value(name, round(math.sqrt(variance) * 10**12), None, at)

    def settlement(self, close_ns: int, contract: Stamp) -> tuple[Value, ...]:
        """gap 是最新可见秒之前缺的，awaited 是之后到决策时刻还没到的；两者都不断言以后会不会到。窗口由合约定义而来，所以定义也是证据。"""
        names = ("settle_known", "settle_sum", "settle_gap", "settle_awaited")
        due = [s for s in window_seconds(close_ns // SECOND, self.spec.convention.endpoint) if s <= self.now]
        known = [s for s in due if s in self.at]
        at = merged((contract, _over([self._stamp(s) for s in known]))) if known else contract
        if not all(self.at[s].ok for s in known):
            return tuple(Value(n, None, "conflict", at) for n in names)
        gap = sum(self.last is not None and s < self.last for s in due if s not in self.at)
        numbers = len(known), sum(self.at[s].value for s in known), gap, len(due) - len(known) - gap
        return tuple(Value(n, v, None, at) for n, v in zip(names, numbers, strict=True))

    def sequence(self) -> Series:
        out = []
        for s in range(self.now - self.spec.index_steps + 1, self.now + 1):
            a = self.at.get(s)
            if a is None:
                out.append(Step(s * SECOND, (None, None), ("not_yet_available",) * 2, None))
            else:
                out.append(Step(s * SECOND, (a.value, a.available_at_ns - s * SECOND if a.ok else None), (a.reason,) * 2, self._stamp(s)))
        return Series("index_path", tuple(out))


def _book(a: Answer, t: int, levels: int) -> tuple[Value, ...]:
    names, at = ("bid", "ask", "bid_size", "ask_size", "spread", "bid_depth", "ask_depth", "book_age", "book_change_age"), stamp_of(a)
    if not a.ok:
        return tuple(Value(n, None, a.reason, at) for n in names)
    b = a.value
    bid, ask = (side[0] if side else (None, None) for side in (b.bids, b.asks))
    numbers = (
        bid[0], ask[0], bid[1], ask[1], ask[0] - bid[0] if b.bids and b.asks else None,
        sum(c for _, c in b.bids[:levels]), sum(c for _, c in b.asks[:levels]),  # 空的一侧是合法状态，深度为真实的零
        t - b.proved_at_ns, t - b.changed_at_ns,
    )  # fmt: skip
    return tuple(Value(n, v, "no_level" if v is None else None, at) for n, v in zip(names, numbers, strict=True))


class _Tape:
    """逐笔与其覆盖证明。没收到逐笔不能证明没有成交；已见的照给，但未经证明的区间不给统计，也不给零。"""

    def __init__(self, view: DecisionView, environment: str, ticker: str, spec: Spec, contract: Stamp):
        self.t, self.spec, width = view.now_ns, spec, spec.trade_window_s * SECOND
        a = view.as_of((environment, "trade_feed", ticker), max_age_ns=None)
        fresh = a.ok and a.value is not None and self.t - a.value.proved_ns <= spec.trade_proof_age_s * SECOND
        self.feed: TradeFeed | None = a.value if fresh else None
        self.stamp = stamp_of(a) or contract  # 从未有过证明时，依据是合约已知而没有订阅记录
        self.trades = view.trades(ticker)  # 不按收到时刻设下限，否则窗口内的成交可能查不到而被算成零
        if self.feed:
            since = self.feed.proved_ns - width
            early = [x for x in self.trades if x.trade_time_ms * 10**6 >= max(since, x.available_at_ns + CLOCK_SLACK_S * SECOND + 1)]
            if early:  # 作废的依据是最先收到的那一笔，连同原证明一起留下
                self.feed, self.stamp = None, merged([self.stamp, _trade_stamp(min(early, key=lambda x: (x.available_at_ns, x.trade_id)))])

    def values(self) -> tuple[Value, ...]:
        names, width = ("taker_yes", "taker_no", "trade_count", "trade_window_age"), self.spec.trade_window_s * SECOND
        if self.feed is None or self.feed.since_ns > self.feed.proved_ns - width:
            return tuple(Value(n, None, "window_unproven", self.stamp) for n in names)
        end = self.feed.proved_ns
        inside = [x for x in self.trades if not x.is_block_trade and end - width <= x.trade_time_ms * 10**6 < end]
        # 可见时刻含覆盖证明，不能只取最后一笔的时刻
        at = merged([*([_over([_trade_stamp(x) for x in inside])] if inside else []), self.stamp], age_from_ns=end)
        volume = taker_volume_e2(inside)
        return tuple(Value(n, v, None, at) for n, v in zip(names, (volume["yes"], volume["no"], len(inside), self.t - end), strict=True))

    def sequences(self) -> tuple[Series, Series]:
        n, width, feed = self.spec.max_trades, self.spec.trade_window_s, self.feed
        seen = [x for x in self.trades if x.available_at_ns > self.t - width * SECOND]
        rows = tuple(Step(x.available_at_ns, (x.yes_price_e4, x.count_e2, x.taker_outcome_side == "yes", x.is_block_trade), (None,) * 4, _trade_stamp(x, i)) for i, x in enumerate(seen))
        grid = [self.t - k * SECOND for k in reversed(range(width))]
        known = [feed is not None and feed.since_ns <= at - SECOND and at <= feed.proved_ns for at in grid]
        covered = tuple(Step(at, (True if ok else None,), (None if ok else "window_unproven",), self.stamp) for at, ok in zip(grid, known, strict=True))
        empty = "not_yet_available" if any(known) else "window_unproven"
        tape = Series("trades", rows[-n:], truncated=len(rows) > n) if rows else Series("trades", (), empty, stamp=self.stamp)
        return tape, Series("trade_feed", covered)


# ---- 事后核对与标签 ----


def audit(piece: Piece, facts: Iterable[Fact] | Mapping[int, list[Fact]], spec: Spec = Spec()) -> dict[str, dict]:
    """事后逐秒核对：回看窗口与结算窗口里，决策时缺的那些秒后来到了没有。读取决策之后的数据，只供覆盖率报告。"""
    seconds, t = facts if isinstance(facts, Mapping) else by_second(facts), piece.sample.decision_time_ns
    now, out = t // SECOND, {}
    scopes = {"lookback": range(now - spec.index_steps + 1, now + 1), "settlement": window_seconds(piece.terms[0].close_time_ns // SECOND, spec.convention.endpoint)}
    for scope, span in scopes.items():
        n, delays = dict.fromkeys(("visible", "conflict", "late", "never", "unproven", "not_due"), 0), []
        for second in span:
            rows = seconds.get(second, ())
            timed = [f for f in rows if f.available_at_ns is not None]
            seen = [f for f in timed if f.available_at_ns <= t]
            if second > now:
                n["not_due"] += 1
            elif seen:
                n["visible" if len({f.value for f in seen}) == 1 else "conflict"] += 1
            elif timed:
                n["late"] += 1
                delays.append(min(f.available_at_ns for f in timed) - second * SECOND)
            else:
                n["unproven" if rows else "never"] += 1
        out[scope] = n | {"max_delay_ns": max(delays, default=None)}
    return out


def audit_summary(pieces: Iterable[Piece], facts: Iterable[Fact], spec: Spec = Spec()) -> dict[str, dict[str, int]]:
    """按剩余时间汇总，键为 范围:剩余秒数。"""
    seconds, out = by_second(facts), defaultdict(Counter)
    for p in pieces:
        left = int(p.sample.entity[2]) - p.sample.decision_time_ns // SECOND
        for scope, n in audit(p, seconds, spec).items():
            out[f"{scope}:{left}"].update({k: v for k, v in n.items() if k != "max_delay_ns"})
    return {k: dict(v) for k, v in out.items()}


def _query(stated: str, what: str) -> bool:
    if stated not in QUERIES:
        raise ValueError(f"{what}写的合约查询方式不认识: {stated}")
    return stated == QUERIES[True]


def mode(d: Dataset) -> tuple[bool, dict[Sample, str]]:
    """这份样本是否经探索查询得来，以及入选样本的规则映射状态。

    探索与否取自构建清单，特征清单与每份切片的探索标志须与之一致，任一方向矛盾都报错。状态只用于分层，不用来推断探索与否：
    探索查询也可以全部已核准，或只有被排除的行待核准。正式样本没有状态一列，它们只来自已核准的映射。
    """
    explored = _query(d.manifest["manifest"]["config"].get("contracts", QUERIES[False]), "样本清单")
    column = "mapping_status"
    if explored != (column in {f.name for f in d.features.features}):
        raise ValueError("样本清单的合约查询方式与特征清单不一致")
    pieces = list(d.slices(columns=(column,) if explored else ()))
    if bad := [p.sample.sample_id for p in pieces if p.exploratory != explored]:
        raise ValueError(f"{len(bad)} 份切片的探索标志与样本清单不一致，例如 {bad[0]}")
    return explored, {p.sample: next((v.value for v in p.values if v.name == column), "mapped") for p in pieces}


def mapping_counts(d: Dataset) -> dict[str, dict[str, int]]:
    """按映射状态计入选样本与合约。同一份合约前后状态不同的，各计一次。分母是入选样本，共同评分数另见对照报告。"""
    _, seen = mode(d)
    return {"contracts": dict(sorted(Counter(m for m, _ in {(m, s.entity) for s, m in seen.items()}).items())), "samples": dict(sorted(Counter(seen.values()).items()))}


def by_second(facts: Iterable[Fact]) -> dict[int, list[Fact]]:
    out: dict[int, list[Fact]] = {}
    for f in facts:
        out.setdefault(f.order[0], []).append(f)
    return out


def label_rows(environment: str, plan: Iterable[Planned], contracts: ContractQuery, results: Iterable, regime: str = "brti-60s-average", *, exploratory: bool = False) -> tuple[LabelRow, ...]:
    """已公布的终态。尚未结算的不写行，读取方见到的是没有标签，而不是 NO。

    结果须与计划的刻钟和合约都对得上，事件须与公布时可见的合约定义一致。实际收盘可以早于计划，但须在本刻钟之内。
    """
    listed, seen, out = {p.ticker: p for p in checked(plan) if p.ticker}, set(), []
    for r in results:
        p = listed.get(r.ticker)
        if p is None or r.close_ns != p.close_ns:
            raise ValueError(f"{r.ticker} 的结果与计划内的合约或刻钟不符")
        if r.ticker in seen:
            raise ValueError(f"{r.ticker} 有多份结果")
        seen.add(r.ticker)
        if r.result is None:
            continue
        if not _in_slot(r.closed_ns, p):
            raise ValueError(f"{r.ticker} 的实际收盘不在本刻钟之内")
        if not r.evidence_id or not r.closed_ns <= r.settled_ns <= r.known_at_ns:
            raise ValueError(f"{r.ticker} 的结果缺少证据或时刻倒置")
        known = contract_at(contracts, environment, r.ticker, r.known_at_ns, exploratory=exploratory)
        if not known.ok:
            raise ValueError(f"{r.ticker} 没有可核对的合约定义: {known.reason}")
        if r.event_ticker != known.value.definition.event_ticker:
            raise ValueError(f"{r.ticker} 的结果所属事件与合约定义不符")
        out.append(LabelRow(environment, r.event_ticker, r.ticker, 0, regime, r.result, PAYS_E4[r.result], f"{r.value_e2 // 100}.{r.value_e2 % 100:02d}", r.settled_ns, (r.evidence_id,), r.tier, r.known_at_ns))
    return tuple(out)
