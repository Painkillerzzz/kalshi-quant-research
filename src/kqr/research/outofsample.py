"""样本外检验的执行入口：按登记的切分、成本与情景运行，逐次登记，盲测只返回结论。

本模块决定时段、延迟、成交假设、费率与校正次数，`launch` 只负责按给定设定做一次正式回放。
回来的结果逐项与设定核对，任何一项不同即作废并登记为失败：
- 只用时段内的输入，拟合截止不晚于该轮训练段末，期初一次入金，中途不得增减；
- 各情景之间只有延迟、成交假设与费率不同；
- 同一输入下永不交易的运行须没有委托、没有盈亏，否则记账或估值本身在制造收益。

能力边界：策略可见的数据由 `launch` 提供，这里只能核对清单与事件，不能证明策略没有另读数据。
收样核对（sample.py）经 PM 认可之前只接受合成环境。
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace

from kqr.book.origin import Origin
from kqr.catalog.types import ContractQuery, FeeQuery
from kqr.core.canonical import digest, is_sha256
from kqr.ledger.book import Book
from kqr.ledger.types import FillBooking, MarketRef, Reserve
from kqr.replay.api import LatencyModel, Tier, TiePolicy, frozen
from kqr.replay.baselines import NeverTrade
from kqr.replay.provenance import Unverified, ledger_row
from kqr.replay.record import plain
from kqr.research.experiment import BASE, BOOK_COVERAGE, COUNTED, COVERAGE, RELATIVE, Trial, number, required_scenarios, rivals
from kqr.research.export import Source, export_run, visible_mids
from kqr.research.forecast import compare, score
from kqr.research.registry import Registry, Scored
from kqr.research.sample import SampleRule, measure, trade_reads
from kqr.research.settlements import Settlements, reconcile
from kqr.research.splits import Window, folds
from kqr.research.stats import TooFewBlocks
from kqr.research.stress import Stress
from kqr.research.trading import DAY, TradingReport, evaluate, metrics, text, with_extra_cost
from kqr.research.universe import Case, Roll, Roster, check_answers, check_replay, fixed, mid_scores, recover, roster
from kqr.research.verdict import Verdict
from kqr.sim.taker import FillModel

NO_TRADE = "no_trade"
CANDIDATE = "candidate"
MARKET_MID = "market_mid"  # 由入口从决策时可见的盘口复算，不接受外来的概率
PHASES = ("validation", "test")


@dataclass(frozen=True)
class Setup:
    """一次运行的全部设定。`launch` 须原样采用。"""

    role: str  # candidate 为待检验策略；no_trade 须改用 NeverTrade，其余不变
    scenario: str
    environment: str
    start_ns: int  # 决策与评估从此开始，此前的事件只供预热
    decision_end_ns: int  # 不含。决策恰到此刻为止，不得提前结束
    end_ns: int  # 评估终点。此刻及以后的事件不得传入
    step_ns: int
    fit_cutoff_ns: int  # 策略与模型只能用此刻之前已知的数据拟合
    params: Mapping[str, str]
    seed: int
    code_version: str
    inputs: Mapping[str, str]
    tie_policy: TiePolicy
    latency: LatencyModel
    fill: FillModel
    fees: FeeQuery  # 已按情景放大
    opening_cash_e6: int


@dataclass(frozen=True)
class Completed:
    """一次回放的产物。`forecasts` 为 {"model": 行, 基准名: 行}，行是 (TrainingExample, 应答)，只在登记了预测类标准时需要。市场中价由入口复算，不在此列。"""

    book: Book
    facts: list[tuple[object, int]]
    source: Source
    forecasts: Mapping[str, list] = field(default_factory=dict)
    record: Mapping | None = None  # replay_from_books 给出的同源记录；登记了收样口径时必填


@dataclass(frozen=True)
class Protocol:
    """评估口径。连同期初资金在运行前写入每次尝试的摘要，看到结果后不能再改。"""

    opening_cash_e6: int
    max_quote_age_ns: int
    group_of: Callable[[MarketRef], str]
    group_rule: str  # group_of 的名称与版本，写入摘要
    extra_scenarios: tuple[str, ...] = ()  # 登记标准之外另跑的压力情景，只供诊断
    tie_policy: TiePolicy = TiePolicy.ADVERSE_FIRST
    settlement_tail_ns: int = 0  # 时段末尾只等结算、不再决策的时长
    universe: Callable[[range, int], Iterable[Case]] | None = None  # 由决策时刻与评估终点给出预测全集；设了相对预测标准时必填
    universe_id: str | None = None  # universe 的名称与版本，写入摘要
    max_listing_age_ns: int | None = None  # 核对全集所用的目录最多可以多旧；用到目录时必填
    sample: SampleRule | None = None  # 正式样本的收样口径；给出即强制核对每次运行的盘口来源与覆盖

    def __post_init__(self):
        if type(self.opening_cash_e6) is not int or self.opening_cash_e6 <= 0 or not self.group_rule:
            raise ValueError("期初资金须为正整数，并写明分组规则")
        if type(self.settlement_tail_ns) is not int or self.settlement_tail_ns < 0:
            raise ValueError("只等结算的时长须为非负整数")
        if (self.universe is None) != (not self.universe_id):
            raise ValueError("预测全集须连同名称与版本一起给出")
        if self.max_listing_age_ns is not None and (type(self.max_listing_age_ns) is not int or self.max_listing_age_ns <= 0):
            raise ValueError("目录的龄期上限须为正整数")

    @property
    def digest(self) -> str:
        """口径的身份。加跑的情景只供诊断，不改变任何登记情景的结果，不计入；输入数据的版本另写在每次运行的摘要里。"""
        return digest({"opening_cash_e6": self.opening_cash_e6, "max_quote_age_ns": self.max_quote_age_ns, "group_rule": self.group_rule, "tie_policy": str(self.tie_policy), "settlement_tail_ns": self.settlement_tail_ns, "universe_id": self.universe_id, "max_listing_age_ns": self.max_listing_age_ns, "sample": self.sample and asdict(self.sample)})


@dataclass(frozen=True)
class Outcome:
    fold: int
    scenario: str
    report: TradingReport
    metrics: Mapping[str, str]


@dataclass(frozen=True)
class _Cell:
    report: TradingReport
    metrics: dict[str, str]
    evidence: dict[str, str]
    manifest: dict
    universe: str


class OutOfSample:
    def __init__(self, registry: Registry, experiment_id: str, launch: Callable[[Setup], Completed], *, fees: FeeQuery, inputs: Mapping[str, str], protocol: Protocol, catalog: ContractQuery | None = None, origin: Origin | None = None, labels: Settlements | None = None):
        e = registry.experiment(experiment_id)
        if e.kind != "trading":
            raise ValueError("只有交易实验经此运行")
        if e.scope.environment != "synthetic":
            raise ValueError("同源核对接入之前只接受合成环境")
        c = e.costs
        if not c.decision_latency_ns + c.order_latency_ns + c.report_latency_ns:
            raise ValueError("登记的延迟全为零，延迟加倍没有意义")
        if any(rivals(e, s) for s in required_scenarios(e)):
            if protocol.universe is None:
                raise ValueError("设了相对预测标准，评估口径须给出预测全集")
            if catalog is None or protocol.max_listing_age_ns is None:
                raise ValueError("设了相对预测标准，须给出时点目录与目录的龄期上限，以便独立核对预测全集")
        gate = next((c for c in e.criteria if (c.metric, c.scenario) == (BOOK_COVERAGE, BASE)), None)
        if (protocol.sample is None) != (gate is None) or gate and not 0 < number(gate.threshold) <= 1:
            raise ValueError(f"收样口径须与基准情景的 {BOOK_COVERAGE} 门槛一起登记，门槛大于 0 且不超过 1")
        if gate and gate.effect != "reject":
            raise ValueError(f"收样的 {BOOK_COVERAGE} 门槛须登记为否决条件；写成晋级条件时，覆盖不足只算未达到，不算否决")
        if protocol.sample and (catalog is None or protocol.max_listing_age_ns is None or not is_sha256(inputs.get("book"))):
            raise ValueError("收样须给出时点目录、目录的龄期上限，并在输入里登记标准层的摘要（book）")
        if (protocol.sample is None) != (origin is None):
            raise ValueError("收样口径与盘口库的来源（origin）须一并给出")
        if protocol.sample and labels is None:
            raise ValueError("收样须给出标签库（labels），以便逐份核对回放中的结算")
        rule = protocol.sample
        self._books = origin and origin.verified(books_sha256=inputs["book"], evidence_sha256=rule.evidence_sha256, quality_sha256=rule.quality_sha256)
        self._registry, self._e, self._launch = registry, e, launch
        self._fees, self._inputs, self._protocol, self._catalog = fees, dict(inputs), protocol, catalog
        self._labels = labels
        names = dict.fromkeys((*required_scenarios(e), *protocol.extra_scenarios))
        self._rosters: dict[tuple[int, int], Roster] = {}
        self._scenarios = {name: Stress.parse(name) for name in names}
        self._folds = folds(e.split)
        for f in self._folds:
            for phase in PHASES:
                self._days(getattr(f, phase))
        blind = self._blind = Window(e.split.blind_start_ns, e.split.blind_end_ns)
        if self._days(blind) != blind:
            raise ValueError("盲测段须与登记的每日分界对齐，否则开封后才发现天数不足")

    @property
    def scenarios(self) -> tuple[str, ...]:
        return tuple(self._scenarios)

    def rolling(self, phase: str, params: Mapping[str, str], *, seed: int, code_commit: str) -> tuple[Outcome, ...]:
        """逐轮逐情景运行并登记。各轮从同样的期初资金开始，不得首尾相接当作一条资金曲线。"""
        if phase not in PHASES:
            raise ValueError("滚动检验只有 validation 与 test；盲测另经 blind")
        params, out = dict(params), []  # 与调用方的对象脱钩，运行途中改写不影响后面的轮次
        for f in self._folds:
            window = self._days(getattr(f, phase))
            first = None
            for scenario in self._scenarios:
                trial = self._trial(phase, f.index, scenario, params, seed, code_commit, window, f.fit_time_ns)
                attempt = self._registry.begin(trial)
                try:
                    if first is None:
                        idle = self._no_trade(window, f.fit_time_ns, params, seed, code_commit)
                    cell = self._run(CANDIDATE, scenario, window, f.fit_time_ns, params, seed, code_commit, self._registry.multiplicity(self._e.family_id))
                    first = first or cell
                    _same_inputs(first, cell, idle)
                except Exception as err:
                    self._registry.finish(attempt, replace(trial, status="failed", failure=f"{type(err).__name__}: {err}"))
                    raise
                self._registry.finish(attempt, replace(trial, status="completed", metrics=cell.metrics, **_cited(cell, idle)))
                out.append(Outcome(f.index, scenario, cell.report, cell.metrics))
        return tuple(out)

    def blind(self, params: Mapping[str, str], *, seed: int, code_commit: str) -> Verdict:
        """一次性盲测。数字只进封存文件，这里只返回结论。模型以滚动段末为拟合截止。"""
        params, window, cutoff = dict(params), self._blind, self._e.split.end_ns

        def run(terms):
            idle = self._no_trade(window, cutoff, params, seed, code_commit)
            cells = {s: self._run(CANDIDATE, s, window, cutoff, params, seed, code_commit, terms.attempts) for s in self._scenarios}
            for cell in cells.values():
                _same_inputs(cells[BASE], cell, idle)
            return {s: Scored(c.metrics, _evidence(c, idle)) for s, c in cells.items()}

        return self._registry.blind(self._trial("blind", None, BASE, params, seed, code_commit, window, cutoff), run)

    # ---- 内部 ----

    def _days(self, w: Window) -> Window:
        """时段内的整天。隔离期不是整天时，两端的零头不评估。"""
        offset, block = self._e.resampling.day_offset_ns, self._e.resampling.block_days
        start, end = -(-(w.start_ns - offset) // DAY) * DAY + offset, (w.end_ns - offset) // DAY * DAY + offset
        if self._protocol.settlement_tail_ns >= end - start:
            raise ValueError("只等结算的时长占满了整个时段")
        if (end - start) // DAY < 2 * block:
            raise ValueError(f"时段内的整天少于两块（每块 {block} 天），算不出区间")
        return Window(start, end)

    def _setup(self, role, scenario, window, cutoff, params, seed, code_commit) -> Setup:
        s, c = self._scenarios[scenario], self._e.costs
        return Setup(
            role, scenario, self._e.scope.environment, window.start_ns, window.end_ns - self._protocol.settlement_tail_ns, window.end_ns, self._e.scope.decision_interval_ns, cutoff, frozen(params), seed, code_commit,
            frozen(self._inputs), self._protocol.tie_policy, s.latency_model(c), s.fill_model(c), s.fees(self._fees), self._protocol.opening_cash_e6,
        )  # fmt: skip

    def _trial(self, phase, fold, scenario, params, seed, code_commit, window, cutoff) -> Trial:
        setup, p = self._setup(CANDIDATE, scenario, window, cutoff, params, seed, code_commit), self._protocol
        plan = {k: plain(getattr(setup, k)) for k in setup.__dataclass_fields__ if k != "fees"} | {
            "stress": asdict(self._scenarios[scenario]), "max_quote_age_ns": p.max_quote_age_ns, "group_rule": p.group_rule, "scenarios": list(self._scenarios),
        }
        return Trial(self._e.experiment_id, dict(params), phase, fold, scenario, seed, code_commit, digest(plan), "started", self._e.scope.exploratory, protocol_digest=p.digest)

    def _no_trade(self, *args) -> _Cell:
        cell = self._run(NO_TRADE, BASE, *args, attempts=1)
        r = cell.report
        if cell.manifest["strategy"] != _never() or r.net_total_e6 or r.max_drawdown_e6 or any(r.daily_net_e6) or r.open_positions or r.fill_rate is not None or r.peak_occupied_e6:
            raise ValueError("永不交易的对照出现了委托、持仓或盈亏")
        return cell

    def _run(self, role, scenario, window, cutoff, params, seed, code_commit, attempts) -> _Cell:
        e, p = self._e, self._protocol
        # 交给 launch 的一份用后即弃，此后只用运行前另行生成的一份，前者被改写也不影响核对
        given, setup = (self._setup(role, scenario, window, cutoff, params, seed, code_commit) for _ in range(2))
        fees = given.fees
        asked = role == CANDIDATE and any(rivals(self._e, s) for s in required_scenarios(self._e))  # 每个情景都取一次，以便核对彼此相同
        cases = self._cases(setup) if asked else ()
        known = self._roster(setup) if asked or p.sample else None
        roll = recover(cases, known) if asked else Roll(())
        universe = digest(_flat(roll))
        done = self._launch(given)
        run = export_run(
            done.book, done.facts, done.source, start_ns=window.start_ns, end_ns=window.end_ns, group_of=p.group_of, max_quote_age_ns=p.max_quote_age_ns,
            watch=(done.record or {}).get("coverage", ()) if p.sample else (),
        )  # fmt: skip
        self._check(setup, fees, done)  # 导出已核对清单与记录、事件、设定一致，这里再与要求的设定比较
        if any(x.external_flow_e6 != setup.opening_cash_e6 for x in run.equity) or run.equity[0].equity_low_e6 != setup.opening_cash_e6:
            raise ValueError("期初资金与设定不符，或中途另有出入金")
        self._check_fees(setup, done, run)
        report = evaluate(with_extra_cost(run, e.costs.extra_cost_e6), e.resampling, alpha=float(e.power.alpha), attempts=attempts, max_participation=e.costs.max_participation)
        found = metrics(report)
        result = done.source.result
        evidence = {"ledger_digest": run.ledger_digest, "input_digest": report.input_digest, "manifest_sha256": result.manifest_sha256, "trace_sha256": result.trace_sha256}
        if p.sample:  # 对照同样核对，两者的盘口须同样可信
            sample, proof = measure(result, done.record, known, _decisions(setup), p.sample, self._books, done.source.venue, run.venue_coverage)
            if done.record["ledger"] != ledger_row(done.book, done.facts):  # 账本与事实由接入方在运行之后交来，自洽不等于出自这次运行
                raise Unverified("给出的账本事实不是这次运行留下的")
            found |= {BOOK_COVERAGE: text(sample["valid"] / sample["total"])} | {f"{BOOK_COVERAGE}:{k}": str(v) for k, v in sample.items()}
            found |= {k: str(v) for k, v in trade_reads(result, done.record, self._books).items()}
            evidence |= proof
        kinds = None
        if self._labels is not None:
            targets = {m.ticker for s, t in known.members for m in known.due(s, t)} if known else ()
            basis = reconcile(done.source.events, self._labels, setup.environment, targets, setup.start_ns, setup.end_ns)
            evidence["settlements"], kinds = basis.sha256, basis.results
        if role == CANDIDATE:
            scored, cited = self._forecasts(setup, done, roll, attempts, kinds)
            found |= scored
            if cited:
                evidence |= {"forecast_universe": universe} | {f"forecast:{n}": v for n, v in cited.items()}
        return _Cell(report, found, evidence, result.manifest, universe)

    def _check(self, setup: Setup, fees: FeeQuery, done: Completed) -> None:
        source, c = done.source, done.source.config
        wanted = {
            "environment": setup.environment, "start_ns": setup.start_ns, "end_ns": setup.decision_end_ns, "step_ns": setup.step_ns, "latency": setup.latency, "tie_policy": setup.tie_policy, "seed": setup.seed,
            "params": setup.params, "inputs": setup.inputs, "code_version": setup.code_version,
        }  # fmt: skip
        wrong = [k for k, v in wanted.items() if plain(getattr(c, k)) != plain(v)]
        venue = source.result.manifest["venue"]["config"]
        wrong += [k for k, v in asdict(setup.fill).items() if venue.get(k) != v]
        wrong += ["fees"] * (source.fees is not fees)
        if wrong:
            raise ValueError(f"回放没有采用给定的设定: {wrong}")
        if any(t >= setup.end_ns for x in source.events for t in (x.exchange_at_ns, x.available_at_ns) if t is not None):
            raise ValueError("传入了时段结束之后的事件")
        if not self._e.scope.exploratory and any(x.tier is Tier.V3 for x in source.events):
            raise ValueError("含未证实的输入，只能登记为探索实验")
        decisions = [t for t in source.result.trace if t["type"] == "decision"]
        if [t["at_ns"] for t in decisions] != list(c.decision_times()):
            raise ValueError("记录的决策时刻与登记的决策表不符")
        if any((t["reason"] or "").startswith("strategy_error:") for t in decisions):
            raise ValueError("策略运行中出错。出错按放弃处理会漏掉该时刻的盈亏，不能作为结果")
        strategy = source.result.manifest["strategy"]
        if setup.role == CANDIDATE:
            if "fit_cutoff_ns" not in strategy["config"]:
                raise ValueError("策略须在配置中声明拟合截止 fit_cutoff_ns，没有拟合的写空")
            fitted = strategy["config"]["fit_cutoff_ns"]
            if fitted is not None and (type(fitted) is not int or fitted > setup.fit_cutoff_ns):
                raise ValueError("策略的拟合截止晚于该轮训练段末")

    def _check_fees(self, setup: Setup, done: Completed, run) -> None:
        reserves = [f for f, _ in done.facts if isinstance(f, Reserve)]
        if other := {f.intent.market.series_ticker for f in reserves} - set(self._e.scope.series):
            raise ValueError(f"委托涉及登记之外的系列: {sorted(other)}")
        used = {t.fee_version_id for f in reserves for t in f.fees} | {f.fee.fee_version_id for f, _ in done.facts if isinstance(f, FillBooking) and f.fee} | {v.fee_version_id for v in run.valuations if v.fee_version_id}
        if other := used - {self._scenarios[setup.scenario].fee_version(x) for x in self._e.costs.fee_version_ids}:
            raise ValueError(f"使用了登记之外的费率版本: {sorted(other)}")

    def _roster(self, setup: Setup) -> Roster:
        """每个时段的名单只向目录取一次，候选、各压力情景与永不交易的对照共用。目录前后回答不同也不会让各方的分母不同。"""
        key = setup.start_ns, setup.decision_end_ns
        if key not in self._rosters:
            self._rosters[key] = roster(self._catalog, setup.environment, self._e.scope.series, _decisions(setup), self._protocol.max_listing_age_ns)
        return self._rosters[key]

    def _cases(self, setup: Setup) -> tuple[Case, ...]:
        """设了相对预测标准时，在回放之前取定须作答的全集，随后与时点目录核对。"""
        decisions = _decisions(setup)
        return fixed(self._protocol.universe(decisions, setup.end_ns), self._e.scope, self._e.split.group_rule, decisions, setup.end_ns)

    def _forecasts(self, setup: Setup, done: Completed, roll: Roll, attempts: int, kinds: Mapping[tuple[str, int], str] | None) -> tuple[dict[str, str], dict[str, str]]:
        """登记了相对预测标准时，由应答与标签当场打分，不接受算好的分数。分母为事先取定的全集。返回指标，与各方依据的摘要。"""
        e, names, out = self._e, rivals(self._e, setup.scenario), {}
        if not names:
            return out, {}
        if MARKET_MID in done.forecasts:
            raise ValueError("市场中价由入口从回放的盘口复算，不接受外来的概率")
        cases, live = roll.cases, check_replay(roll, done.source.events, _decisions(setup), kinds)
        blocked = set(roll.blocked)
        answerable = tuple(c for c in live if c.key not in blocked)
        given = [side for side in ("model", *names) if side != MARKET_MID]
        for side in given:
            check_answers(answerable, side, setup.environment, setup.fit_cutoff_ns, done.forecasts.get(side) or ())
        cited = {side: digest(_flat(done.forecasts.get(side) or ())) for side in given}
        if MARKET_MID in names:
            mids = visible_mids(done.source, [(m.ticker, c.decision_time_ns) for c in answerable for m in c.markets], self._protocol.max_quote_age_ns)
            cited[MARKET_MID] = digest([[*key, *mid] for key, mid in mids.items()])
        count = lambda rows: sum(len(c.markets) for c in rows)  # noqa: E731
        total = count(cases) + len(roll.unusable)
        out |= {"coverage:total": str(total), "coverage:excluded": str(count(c for c in cases if c.excluded is not None)),
                "coverage:unsettled": str(count(c for c in cases if c.excluded is None and not c.labels)),
                "coverage:closed": str(count(c for c in cases if c.excluded is None and c.labels) - count(live)),
                "coverage:unusable": str(len(roll.unusable) + count(live) - count(answerable))}  # fmt: skip
        if not answerable:
            return out | {COVERAGE: "0", f"{COVERAGE}:{COUNTED[COVERAGE]}": "0"}, cited
        scores = {side: score(done.forecasts[side]) for side in given}
        if MARKET_MID in names:
            scores[MARKET_MID] = mid_scores(answerable, setup.environment, mids)
        out |= {f"coverage:{side}": text(len(s.rows) / total) for side, s in scores.items()}
        shared = []
        for name in names:
            both = {(r.ticker, r.decision_time_ns) for r in scores["model"].rows} & {(r.ticker, r.decision_time_ns) for r in scores[name].rows}
            shared.append(len(both))
            if not both:
                continue
            try:
                c = compare(scores["model"], scores[name], e.resampling, alpha=float(e.power.alpha), attempts=attempts, exploratory=e.scope.exploratory)
            except TooFewBlocks:
                continue  # 可比的决策太少：不给分差即证据不足，覆盖率门槛仍然有效
            for metric, diff in zip((p + name for p in RELATIVE), (c.brier_diff, c.log_loss_diff), strict=True):
                # 只在双方都打分的决策上比较，各自独有的数量一并记下
                out |= {metric: text(diff.mean), f"{metric}:only_model": str(c.only_model), f"{metric}:only_baseline": str(c.only_baseline)}
        return out | {COVERAGE: text(min(shared) / total), f"{COVERAGE}:{COUNTED[COVERAGE]}": str(min(shared))}, cited


def _decisions(setup: Setup) -> range:
    return range(setup.start_ns, setup.decision_end_ns, setup.step_ns)


def _evidence(cell: _Cell, idle: _Cell) -> dict[str, str]:
    return cell.evidence | {f"no_trade:{k}": v for k, v in idle.evidence.items()}


def _cited(cell: _Cell, idle: _Cell) -> dict:
    evidence = _evidence(cell, idle)
    return {"ledger_digest": evidence.pop("ledger_digest"), "evidence": evidence}


def _flat(value):
    """预测与标签转为可求摘要的内容。浮点概率按其最短准确写法记为文本。"""
    if is_dataclass(value):
        return {f.name: _flat(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {k: _flat(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_flat(v) for v in value]
    return repr(value) if isinstance(value, float) else value


def _never() -> dict:
    return {"id": NeverTrade.strategy_id, "version": NeverTrade.version, "config": plain(NeverTrade.config)}


def _same_inputs(first: _Cell, cell: _Cell, idle: _Cell) -> None:
    """情景之间只许延迟、撮合与费率不同（已各自与设定核对），与永不交易的对照只许策略不同。"""
    if first.universe != cell.universe:
        raise ValueError("情景之间的预测全集不同")
    if len({c.evidence.get("settlements") for c in (first, cell, idle)}) > 1:  # 标签库逐次读取，途中可能变化；各自通过核对仍不可比
        raise ValueError("情景或对照之间的结算依据不同")
    own = {"venue": set(FillModel.__dataclass_fields__), "account": {"fees_sha256"}}  # 费率表已由导出与设定逐次核对
    rest = lambda m, *skip: {k: v for k, v in m.items() if k not in skip} | {n: {**m[n], "config": {k: v for k, v in (m[n].get("config") or {}).items() if k not in drop}} for n, drop in own.items()}  # noqa: E731
    for a, b, skip in ((first, cell, ("latency",)), (first, idle, ("latency", "strategy"))):
        x, y = rest(a.manifest, *skip), rest(b.manifest, *skip)
        if wrong := sorted(k for k in x.keys() | y.keys() if x.get(k) != y.get(k)):
            raise ValueError(f"情景或对照之间除规定的设定外还有不同: {wrong}")
