"""把同一份样本上的概率送进正式的回放、撮合、风控与账本，得到执行后指标。只接受合成环境。

三个预测者套用同一条规则、同一组占位参数；时段、延迟、撮合假设与费率由 kqr.research.outofsample 决定，盈亏全部由账本给出。
合成盘口与指数无关，所以这里的盈亏没有任何市场含义，只核对链路与口径。
"""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from kqr.catalog.types import FeeVersion
from kqr.core.canonical import digest
from kqr.core.visibility import Answer, Fact, FactTable
from kqr.ledger.fees import ROUNDING_RULE
from kqr.ledger.types import Determination, Intent, MarketRef, SettlementPaid
from kqr.models.btc15m.inputs import SECOND
from kqr.models.interface import Prediction
from kqr.oms.ports import Scopes
from kqr.oms.replay_account import ReplayAccount
from kqr.oms.risk import LIMITS, RiskConfig
from kqr.replay.api import Decision, Event, Kind, Tier
from kqr.replay.baselines import NeverTrade
from kqr.replay.engine import ReplayConfig, replay
from kqr.research.devset import Sample
from kqr.research.experiment import Experiment
from kqr.research.export import Source
from kqr.research.outofsample import NO_TRADE, Completed, OutOfSample, Protocol, Setup
from kqr.research.registry import Registry
from kqr.samples.btc15m.slices import PAYS_E4, REMAINING_S, SERIES, contract_at
from kqr.samples.btc15m.synthetic import ENVIRONMENT, World
from kqr.sim.evidence import Grade
from kqr.sim.taker import PriceGrid
from kqr.sim.venue import MarketRules, SimVenue

TICK = 100  # 合成合约的价格步长
HOUR = 3_600 * SECOND
DAY = 24 * HOUR
CASH_E6 = 1_000 * 10**6
RULE = {"min_edge_e4": "200", "count_e2": "100"}  # 占位值，不是交易参数
TAKER, FEE_VERSION = "0.07", "synthetic-fee"
EXTRA = ("fee=1.5", "fee=2")
BOOK_AGE = 30 * SECOND
STEP_NS = 10 * SECOND  # 回放的决策间隔。各剩余时刻须都落在格点上
TAIL_NS = HOUR  # 每个测试段末尾只等结算、不再决策的时长
PREDICTORS = ("path_simulation", "random_walk", "market_mid")


class SyntheticFees:
    """自始已知、永不变化的合成费率。"""

    sha256 = digest(["synthetic-fee", TAKER])

    def fee_as_of(self, environment, series, event, trade_ns, known_ns) -> Answer:
        v = FeeVersion(FEE_VERSION, "series", series, "quadratic", "1", TAKER, "0", "1", 0, None, ROUNDING_RULE, None, "https://example.invalid/fees", "verified", None)
        return Answer(v, None, "synthetic-fee", 0, "V1")


@dataclass(frozen=True)
class Signal:
    """一个样本在决策时刻的概率，或没有概率的原因。"""

    sample_id: str
    market: MarketRef | None
    p_yes: float | None
    reason: str | None


class ThresholdTaker:
    """净优势超过门槛才吃单，每份合约至多一单。净优势为概率减去成交价与估算费用，买 YES 与买 NO 取大者。

    概率只按当前时刻取用，盘口经回放给出的可见状态查询。`seen` 记下每个样本去了哪里。
    """

    strategy_id, version = "threshold_taker", "1"

    def __init__(self, table: Mapping[int, Sequence[Signal]], *, fit_cutoff_ns: int, params: Mapping[str, str], basis: Mapping[str, str] | None = None):
        self.table, self.seen, self._ordered = table, {}, set()
        self.edge, self.count = int(params["min_edge_e4"]), int(params["count_e2"])
        rows = [[t, s.sample_id, s.p_yes, s.reason] for t in sorted(table) for s in table[t]]
        self.config = {"fit_cutoff_ns": fit_cutoff_ns, "remaining_s": list(REMAINING_S), "taker_rate": TAKER, "book_max_age_ns": BOOK_AGE, **(basis or {}),
                       "signals_sha256": digest([[*r[:2], None if r[2] is None else repr(r[2]), r[3]] for r in rows])}

    def decide(self, clock, state, account, params) -> Decision:
        if clock.now_ns not in self.table:
            return Decision.abstain("not_scheduled")
        out = []
        for s in self.table[clock.now_ns]:
            got = self._one(s, clock.now_ns, state)
            if isinstance(got, Intent):
                out.append(got)
                self._ordered.add(s.market.ticker)
            self.seen[s.sample_id] = f"intent:{got.intent_id}" if isinstance(got, Intent) else got
        return Decision.submit(*out) if out else Decision.abstain("no_order")

    def _one(self, s: Signal, now: int, state) -> Intent | str:
        if s.p_yes is None:
            return s.reason
        if s.market.ticker in self._ordered:
            return "already_ordered"
        a = state.as_of((ENVIRONMENT, "book", s.market.ticker), max_age_ns=BOOK_AGE)
        if not a.ok or a.value is None:
            return f"book:{a.reason or 'invalid_book'}"
        sides = [(edge, side, price) for side, levels in (("yes", a.value.asks), ("no", a.value.bids)) if levels for price, edge in [(levels[0][0], _edge(s.p_yes, side, levels[0][0]))]]
        edge, side, price = max(sides, default=(0.0, "", 0))
        if not sides:
            return "book:no_level"
        if edge <= self.edge:
            return "below_threshold"
        step = TICK if side == "yes" else -TICK
        while 0 < price + step < 10_000 and _edge(s.p_yes, side, price + step) > self.edge:
            price += step  # 限价放到净优势仍超过门槛的最差一档，成交价恶化时仍可能成交
        return Intent(ENVIRONMENT, s.sample_id, self.strategy_id, s.market, side, price, self.count, "ioc", now, now + 10 * SECOND, (a.evidence_id,), int(edge * 100))


def _edge(p_yes: float, side: str, price_e4: int) -> float:
    """每张的估计净优势，单位万分之一美元。价格一律是 YES 一侧的。"""
    c = price_e4 / 10_000
    return 10_000 * ((p_yes - c if side == "yes" else c - p_yes) - float(TAKER) * c * (1 - c))


def signals(rows: Sequence[Sample], answers: Mapping[str, object]) -> dict[int, tuple[Signal, ...]]:
    """决策时刻 → 该时刻的全部样本。没有作答的也列出，留在分母。"""
    out = defaultdict(list)
    for s in rows:
        a, market = answers.get(s.sample_id), MarketRef(s.tickers[0], s.event_ticker, SERIES, 0, 1, "binary_1usd") if s.tickers else None
        known = isinstance(a, Prediction)
        out[s.decision_time_ns].append(Signal(s.sample_id, market, a.p_yes(market.ticker) if known else None, None if known else f"excluded:{s.excluded}" if s.excluded else f"abstained:{a.reason}"))
    return {t: tuple(sorted(x, key=lambda s: s.sample_id)) for t, x in out.items()}


def events(w: World, start_ns: int, end_ns: int) -> list[Event]:
    """合成盘口、收盘与结算写成回放事件。开始之前与结束之后的一概不取，也不读其中的结果。"""
    out, seq = [], Counter()

    def add(stream, kind, ticker, at, seen, evidence, payload=None):
        if start_ns <= seen < end_ns:
            seq[stream] += 1
            out.append(Event(stream, seq[stream], kind, (ENVIRONMENT, ticker), at, 1, seen, Tier.V1, evidence, payload))

    for f in sorted(w.books, key=lambda f: f.available_at_ns):
        ticker = f.entity[2]
        add(f"book-{ticker}", Kind.BOOK if f.value else Kind.BOOK_INVALID, ticker, f.available_at_ns - SECOND // 20, f.available_at_ns, f.evidence_id, f.value)
    for f in sorted(w.definitions, key=lambda f: f.available_at_ns):
        add(f"rules-{f.entity[2]}", Kind.MARKET_RULES, f.entity[2], f.available_at_ns, f.available_at_ns, f.evidence_id)
    for r in w.results:
        add(f"life-{r.ticker}", Kind.MARKET_CLOSE, r.ticker, r.closed_ns, r.closed_ns, f"close-{r.ticker}")
        if r.known_at_ns is not None and start_ns <= r.known_at_ns < end_ns and r.result:
            add(f"life-{r.ticker}", Kind.RESULT, r.ticker, r.settled_ns, r.known_at_ns, r.evidence_id, Determination(ENVIRONMENT, r.ticker, 0, PAYS_E4[r.result], r.settled_ns, r.evidence_id))
            add(f"life-{r.ticker}", Kind.FUNDS_AVAILABLE, r.ticker, r.known_at_ns, r.known_at_ns, f"{r.evidence_id}-paid", SettlementPaid(ENVIRONMENT, r.ticker, 0, r.known_at_ns, f"{r.evidence_id}-paid"))
    return out


class Desk:
    """按入口给定的设定回放一次。`tables` 为 (预测者, 评估起点) → 信号表。"""

    def __init__(self, w: World, tables: Mapping[tuple[str, int], Mapping[int, Sequence[Signal]]], basis: Mapping[str, str] | None = None):
        """basis 为应一同留在运行清单里的摘要，例如结算依据。策略不使用。"""
        self.w, self.tables, self.basis, self.funnels = w, tables, basis, {}
        self._contracts, self._cache = w.contracts(), {}

    def _rules(self, ticker: str, at_ns: int) -> MarketRules | None:
        a = contract_at(self._contracts, ENVIRONMENT, ticker, at_ns, exploratory=False)
        if not a.ok:
            return None
        d = a.value.definition
        return MarketRules(PriceGrid(tuple((r.start_e4, r.end_e4, r.step_e4) for r in d.price_ranges)), d.count_step_e2, d.open_time_ns, d.close_time_ns)

    def _inputs(self, start_ns: int, end_ns: int):
        if (start_ns, end_ns) not in self._cache:
            rows = events(self.w, start_ns, end_ns)
            books = FactTable(Fact((*e.entity[:1], "book", *e.entity[1:]), (e.source_seq,), e.payload, e.evidence_id, e.available_at_ns, "V1", e.available_at_ns) for e in rows if e.kind in (Kind.BOOK, Kind.BOOK_INVALID))
            self._cache = {(start_ns, end_ns): (rows, books)}  # 各情景共用，换轮即弃
        return self._cache[start_ns, end_ns]

    def __call__(self, s: Setup) -> Completed:
        rows, books = self._inputs(s.start_ns, s.end_ns)
        config = ReplayConfig(s.environment, s.start_ns, s.decision_end_ns, s.step_ns, s.latency, s.tie_policy, s.seed, s.params, s.inputs, s.code_version)
        table = self.tables[s.params["predictor"], s.start_ns]
        strategy = NeverTrade() if s.role == NO_TRADE else ThresholdTaker(table, fit_cutoff_ns=s.fit_cutoff_ns, params=s.params, basis=self.basis)
        venue = lambda: SimVenue(data_environment=s.environment, rules=self._rules, grade=_grade, model=s.fill)  # noqa: E731
        with TemporaryDirectory() as tmp:
            account = ReplayAccount(
                Path(tmp) / "oms.sqlite", environment=s.environment, account="SYN", cash_e6={0: s.opening_cash_e6}, fees=s.fees, fee_environment=s.environment, precision_e6=100, precision_verified=True,
                sources={"fees": FEE_VERSION, "scopes": "event/1"}, scopes=lambda t: Scopes(t, None, "BRTI"), start_ns=s.start_ns,
                risk=RiskConfig.load({"accounts": ["SYN"], "environments": [s.environment], "risk_day_timezone": "UTC", "limits": {**dict.fromkeys(LIMITS, s.opening_cash_e6), "inflight_orders": 100}}),
            )  # fmt: skip
            try:
                result = replay(config, rows, {"book": books}, strategy, venue(), account)
                facts, book = account.facts(), account.ledger
            finally:
                account.close()
        if s.role != NO_TRADE:
            self.funnels[s.params["predictor"], s.scenario, s.start_ns] = _funnel(table, strategy.seen, result.trace)
        return Completed(book, facts, Source(result, config, tuple(rows), venue(), _grade, s.fees))


def _grade(ticker: str, at_ns: int) -> Grade:
    return Grade.C


def _funnel(table, seen: Mapping[str, str], trace: Sequence[Mapping]) -> dict[str, int]:
    """每个样本恰有一个去处，合计等于全集。"""
    refused, filled = {}, set()
    for t in trace:
        if t["type"] == "gate":
            refused |= {i: why for i, why in t["rejections"]}
        elif t["type"] == "report" and t["report"]["kind"] == "fill":
            filled.add(t["report"]["body"]["intent_id"])
    out = Counter()
    for rows in table.values():
        for s in rows:
            at = seen.get(s.sample_id) or (s.reason if (s.reason or "").startswith("excluded:") else None)
            if at is None:
                raise ValueError(f"{s.sample_id} 有信号却没有决策，两个实验的决策范围不同")
            out["filled" if s.sample_id in filled else f"refused:{refused[s.sample_id]}" if s.sample_id in refused else "unfilled" if at.startswith("intent:") else at] += 1
    return dict(sorted(out.items()))


# ---- 登记与运行 ----


def experiment(split: Mapping, seed: int) -> Experiment:
    """执行后实验的登记。切分与概率实验逐字段相同，成本、门槛与先导方差都是占位值。

    合成盘口在决策后 0.25 秒变动：基准延迟下委托先到，延迟加倍后到，这一压力因此看得出差别。
    """
    lower = [{"metric": "net_daily_mean_lower_e6", "op": "gt", "threshold": "0", "effect": "promote", "scenario": x} for x in ("base", "latency_x2", "visible_size_half", "worse_one_tick")]
    return Experiment.from_dict({
        "schema_version": "experiment/1", "kind": "trading", "family_id": "SYN-BTC15M", "title": "合成：同一规则套用三个预测者的执行后对照",
        "hypothesis": {"edge_source": "合成：无，只核对链路", "counterparty": "合成：无", "valid_when": "不适用", "invalid_when": "合成盘口与指数无关",
                       "predictions": [{"statement": "以市场中价为概率时，扣除半个价差与费用后没有委托", "metric": "fill_rate", "expected": "为空"}]},
        "scope": {"environment": ENVIRONMENT, "series": [SERIES], "universe_rule": "计划内的全部刻钟", "exclusions": ["未观测到挂牌", "决策时已收盘", "合约规则不可用"],
                  "decision_interval_ns": STEP_NS, "evidence_levels": ["C"], "exploratory": False},
        "split": dict(split), "baselines": ["no_trade", "market_mid", "random_walk"], "grid": [{"name": "predictor", "values": list(PREDICTORS)}, *({"name": k, "values": [v]} for k, v in RULE.items())],
        "criteria": [*lower, {"metric": "worst_loss_e6", "op": "le", "threshold": "50000000", "effect": "promote", "scenario": "joint"},
                     {"metric": "net_total_e6", "op": "lt", "threshold": "-50000000", "effect": "reject", "scenario": "base"}],
        "resampling": {"day_offset_ns": 0, "block_days": 1, "resamples": 2000, "seed": seed},
        "costs": {"fee_version_ids": [FEE_VERSION], "decision_latency_ns": SECOND // 10, "order_latency_ns": SECOND // 10, "report_latency_ns": SECOND // 5, "depth_discount": "0.5", "max_participation": "0.5", "extra_cost_e6": 0},
        "power": {"min_effect_e6": 10**6, "pilot_sd_e6": 10**6, "pilot_source": "占位值，没有先导样本", "alpha": "0.05", "power": "0.8", "required_blocks": 1_000},
        "loss_budget_e6": 50_000_000, "supersedes": None,
    })  # fmt: skip


def run(registry: Registry, e: Experiment, w: World, tables, *, book_sha256: str, seed: int, code_commit: str, basis: Mapping[str, str] | None = None) -> dict:
    """三个预测者各跑全部轮次与情景。返回值只描述这次合成试跑，不含任何结论。"""
    desk, rows = Desk(w, tables, basis), []
    entry = OutOfSample(registry, e.experiment_id, desk, fees=SyntheticFees(), inputs={"book": book_sha256},
                        protocol=Protocol(CASH_E6, BOOK_AGE, lambda m: m.event_ticker, "event/1", extra_scenarios=EXTRA, settlement_tail_ns=TAIL_NS))  # fmt: skip
    starts = sorted({start for _, start in tables})
    for name in PREDICTORS:
        for o in entry.rolling("test", {"predictor": name, **RULE}, seed=seed, code_commit=code_commit):
            r = o.report
            rows.append({"predictor": name, "fold": o.fold, "scenario": o.scenario, "metrics": dict(o.metrics), "daily_net_e6": list(r.daily_net_e6), "open_positions": r.open_positions, "issues": list(r.issues),
                         "samples": desk.funnels[name, o.scenario, starts[o.fold]]})  # fmt: skip
    return {"schema": "btc15m-execution/1", "status": "synthetic_only", "experiment_id": e.experiment_id, "rule": RULE, "costs": e.as_dict()["costs"], "scenarios": list(entry.scenarios), "no_trade": "入口另跑的永不交易对照，每个预测者每轮一次，零委托、零盈亏，否则整批作废。市场中价零委托是对规则的预期，与它无关",
            "counted_at": {"open_positions": "各轮测试段结束时", "attempts": "三个预测者全部跑完时"},
            "attempts": registry.multiplicity(e.family_id), "runs": rows, "note": "合成盘口与指数无关，盈亏没有市场含义，也不是样本外结果"}  # fmt: skip
