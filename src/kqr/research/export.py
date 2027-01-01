"""把一次回放的账本与运行记录转成 `TradingRun`。只读，不改动传入对象，也不自行计算成交价、费用或收益。

不采信调用方的汇总，一律重新推出再比较，任一不符即拒绝：
- 事实重放到新账本，分录与状态须与原账本相同；
- 用同一回放清单重跑交易所线，请求到达、同刻取舍、回报与结算送达须与原记录相同，撮合记录取自重跑；
- 账户写入记录的费率依据须与费率表重新查得的逐条相同，并挂在实际产生它的那次回调之后，金额相同而公告、时刻或归属不同也拒绝；
- 账户自行撤单须紧跟触发它的送达或决策，撤的是已送出的委托，次数不超过运行配置的上限；
- 估值只用当时已可见的盘口事件与费率公告，内容不由调用方给出。
"""

from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from itertools import accumulate

from kqr.book.types import Book as Shown
from kqr.catalog.types import FeeQuery
from kqr.core.canonical import digest, is_sha256, sha256
from kqr.ledger.book import Book, Result
from kqr.ledger.fees import FeeSegment, fee_segments_as_of
from kqr.ledger.types import CancelRequested, CashMove, Determination, FeeTerms, Fill, FillBooking, Intent, MarketRef, OrderClosed, Reserve, SettlementPaid, encode
from kqr.replay.api import Event, Kind, Report, Submission
from kqr.replay.engine import ARRIVAL, ReplayConfig, ReplayResult, _Run, manifest_problem
from kqr.replay.provenance import VenueLog
from kqr.replay.record import Tally, lines, plain
from kqr.replay.timeline import by_stream
from kqr.research.settlements import check_content
from kqr.research.stress import fee_table_sha256
from kqr.research.trading import DAY, EquityPoint, FillPoint, OrderOutcome, PositionOutcome, TradingRun, Valuation
from kqr.sim.evidence import Grade
from kqr.sim.taker import InvalidBook, check_book
from kqr.sim.venue import OrderRecord, SimVenue

BOOKS = (Kind.BOOK, Kind.BOOK_INVALID)
STATUS = (Kind.MARKET_OPEN, Kind.MARKET_HALT, Kind.MARKET_CLOSE)


@dataclass(frozen=True)
class Source:
    """一次回放及重跑所需的输入。`venue` 须是同样设定、尚未用过的模拟交易所。"""

    result: ReplayResult
    config: ReplayConfig
    events: tuple[Event, ...]
    venue: SimVenue
    grade: Callable[[str, int], Grade]  # 与撮合所用相同，另用于估值时刻
    fees: FeeQuery


def export_run(
    book: Book,
    facts: Iterable[tuple[object, int]],
    source: Source,
    *,
    start_ns: int,
    end_ns: int,
    group_of: Callable[[MarketRef], str],
    max_quote_age_ns: int,
    marks: Iterable[int] = (),
    watch: Iterable[str] = (),
) -> TradingRun:
    """`facts` 为按送达次序的 (事实, 送达时刻)。报价超龄或费率当时未公布的持仓按没有报价处理。

    `marks` 为额外估值时刻；回撤只在估值时刻可见，不是连续路径的上界。
    `watch` 为须在重跑中逐次决策记下撮合能否成交的市场，见 `TradingRun.venue_coverage`。
    """
    facts, marks = list(facts), list(marks)
    if any(type(t) is not int for t in (start_ns, end_ns, max_quote_age_ns, *marks, *(at for _, at in facts))):
        raise ValueError("时刻与时长须为整数纳秒")
    marks = sorted(set(marks))
    _check_manifest(source)
    environment, markets = source.config.environment, _by_market(source.events, source.config.latency.feed_stress_ns)
    refs: dict[str, MarketRef] = {}  # 只由获批的预留按次序绑定，被拒的与后来的都不能改写
    ledger = Book(book.environment, book.precision, book.precision_verified)
    fee_rates: dict[str, tuple] = {}
    points: list[EquityPoint] = []
    valuations: list[Valuation] = []
    reserves: dict[str, tuple[Reserve, Result]] = {}
    fills: dict[str, list[FillBooking]] = defaultdict(list)
    booked_fills: list[FillPoint] = []
    issues: set[str] = set()

    fee_evidence: list[dict] = []
    callbacks = _Callbacks(source.result.trace)
    used: dict[int, list[dict]] = defaultdict(list)  # 产生依据的那条记录的序号 → 账户应写下的费率依据
    tried: set[str] = set()  # 送达时没能入账、搁置待重试的成交

    def uses(seq: int, used_for: str, ref: str, intent_id: str, segments: tuple[FeeSegment, ...]) -> None:
        if segments:
            used[seq] += [plain(s.evidence(used_for, ref, intent_id, environment)) for s in segments]

    def fees_known(purpose: str, ref: MarketRef, first_ns: int, last_ns: int, known_ns: int) -> tuple[FeeSegment, ...]:
        """在 known_ns 时已公布的、覆盖 [first_ns, last_ns] 的费率及公告。查不到为空，答案不合约定则报错。"""
        found = fee_segments_as_of(source.fees, environment, ref.series_ticker, ref.event_ticker, first_ns, last_ns, known_ns, ledger.precision)
        fee_evidence.append({"purpose": purpose, "ticker": ref.ticker, "window": [first_ns, last_ns], "known_ns": known_ns, "segments": [plain(x) for x in found]})
        for x in found:
            _same_rate(fee_rates, x.terms)
        return found

    def mark(at: int) -> None:
        quotes, basis = {}, {}
        for ticker, position in ledger.positions().items():
            if ticker in determined:
                continue  # 已公布结果的由账本按结果计值
            levels, basis[ticker] = _quote(markets.get(ticker), position, at, max_quote_age_ns)
            if levels is not None:
                if fee := fees_known("exit", refs[ticker], at, at, at):
                    quotes[ticker] = levels, fee[0].terms
                    basis[ticker] |= {
                        "fee_version_id": fee[0].terms.fee_version_id, "fee_status": fee[0].terms.status,
                        "fee_evidence_id": fee[0].evidence_id, "fee_available_at_ns": fee[0].available_at_ns, "fee_tier": fee[0].tier,
                    }  # fmt: skip
                else:
                    basis[ticker] = {"basis": "exit_fee_unknown"}
            if source.grade(ticker, at) < Grade.C or ticker in markets and markets[ticker].untimed:
                issues.add(f"valuation_below_c: {ticker}")
        values = ledger.values(quotes)
        for ticker, (low, high) in values.items():
            if ticker in basis or low or high:
                valuations.append(Valuation(at, ticker, low, high, **basis.get(ticker, {"basis": "result"})))
        cash = sum(ledger.cash_totals().values())
        points.append(EquityPoint(at, cash + sum(v[0] for v in values.values()), cash + sum(v[1] for v in values.values()), -ledger.balance("external_flow")))

    # 日界时刻的变化属于次日，所以每天另在日界前一刻估值
    pending = sorted({*marks, *range(start_ns + DAY - 1, end_ns, DAY), end_ns})
    if pending[0] < start_ns or pending[-1] > end_ns:
        raise ValueError("估值时刻须在评估时段内")
    begun, determined, approved = False, set(), {}
    for n, (fact, at) in enumerate(facts):
        funding = isinstance(fact, CashMove)
        if at > end_ns:
            raise ValueError(f"评估终点之后仍有事实: {type(fact).__name__} {at}")
        if not begun and (at > start_ns or not funding):
            if at < start_ns:
                raise ValueError("评估起点之前已有交易，须从没有持仓的账户开始")
            mark(start_ns)  # 起点时刻的成交另记一点，不覆盖期初
            begun = True
        if funding and fact.move_type == "adjustment":
            raise ValueError(f"调整 {fact.move_id} 无法归到市场，不能评估")
        while pending[0] < at:
            mark(pending.pop(0))
        result = ledger.apply(fact, at)
        if isinstance(fact, Reserve):
            if result.status in ("applied", "rejected"):
                i = fact.intent
                reserves[i.intent_id] = fact, result
                if result.status == "applied":
                    if refs.setdefault(i.market.ticker, i.market) != i.market:
                        raise ValueError(f"{i.market.ticker} 的系列、赛事或合约设定前后不一: {refs[i.market.ticker]} / {i.market}")
                    approved[at, i.intent_id] = replace(i, count_e2=result.approved_count_e2)
                    for terms in fact.fees:
                        _same_rate(fee_rates, terms)
                # 冻结与缩量取决于预留时的费率，须与决策时已公布的逐段相同，成交时才公布的不算
                known = fees_known("reserve", i.market, i.decided_at_ns, i.valid_until_ns, i.decided_at_ns)
                uses(callbacks.reserving(at, i), "reserve", fact.evidence_id, i.intent_id, known)
                if tuple(x.terms for x in known) != tuple(sorted(fact.fees, key=lambda t: t.effective_from_ns)):
                    issues.add(f"reserve_fee_unproven: {i.intent_id}")
        elif isinstance(fact, FillBooking) and result.status != "applied":
            callbacks.delivering(at, fact.fill, fact.fill.fill_id in tried)
            tried.add(fact.fill.fill_id)
        elif isinstance(fact, FillBooking):
            fills[fact.fill.intent_id].append(fact)
            booked_fills.append(FillPoint(at, fact.fill.ticker, fact.fill.count_e2))
            _same_rate(fee_rates, fact.fee)
            known = fees_known("fill", refs[fact.fill.ticker], fact.fill.exec_at_ns, fact.fill.exec_at_ns, at)
            uses(callbacks.delivering(at, fact.fill, fact.fill.fill_id in tried), "fill", fact.fill.fill_id, fact.fill.intent_id, known)
            # 生效终点可能后来才公布，不参与比较
            if not known or replace(known[0].terms, effective_to_ns=fact.fee.effective_to_ns) != fact.fee:
                issues.add(f"fee_unproven: {fact.fee.fee_version_id}")
        elif isinstance(fact, Determination) and result.status == "applied":
            determined.add(fact.ticker)
        if begun and (n + 1 == len(facts) or facts[n + 1][1] != at):
            mark(at)
    if not begun:
        mark(start_ns)
    for at in pending:
        if points[-1].at_ns != at or at == start_ns:
            mark(at)
    if ledger.entries != book.entries or ledger.snapshot() != book.snapshot() or ledger.incidents() != book.incidents():
        raise ValueError("由这些事实重放的结果与账本不同，事实有遗漏或改动")
    exchange = _rerun(source, facts, approved, tuple(watch))
    issues |= _check_fee_use(source, dict(used))

    groups = {t: group_of(r) for t, r in sorted(refs.items())}
    final = {v.market: (v.low_e6, v.high_e6) for v in valuations if v.at_ns == end_ns}
    orders, found = _orders(ledger, reserves, exchange, fills, source.grade)
    booked = {digest(encode(f)) for f, _ in facts if isinstance(f, (Determination, SettlementPaid))}
    issues |= {f"settlement_not_booked: {f.ticker}" for at, f in exchange.settled if f.ticker in refs and at <= end_ns and digest(encode(f)) not in booked}
    issues |= {f"scenario_exit_fee: {v.fee_version_id}" for v in valuations if v.fee_status not in (None, "verified")} | found
    ledger_digest = digest([[book.environment, book.precision, book.precision_verified], [[at, encode(f)] for f, at in facts]])
    inputs = {
        "ledger": ledger_digest, "manifest": source.result.manifest_sha256, "trace": source.result.trace_sha256,  # 清单已含全部事件的摘要
        "period": [start_ns, end_ns], "marks": marks, "max_quote_age_ns": max_quote_age_ns, "groups": groups,
        "records": [plain(r) for r in exchange.venue.records()], "valuations": [plain(v) for v in valuations],
        "fees": fee_evidence, "issues": sorted(issues),
    }  # fmt: skip
    return TradingRun(
        ledger_digest, digest(inputs), start_ns, end_ns, tuple(points), _positions(ledger, groups, final), tuple(orders), tuple(valuations),
        (*ledger.certification_issues(), *sorted(issues)), tuple(booked_fills), {m: tuple(map(tuple, rows)) for m, rows in exchange.log_of_venue.rows.items()},
    )  # fmt: skip


# 重跑交易所线

CANCEL = {f.name for f in fields(CancelRequested)}


class _Callbacks:
    """按运行记录还原账户的各次回调，由账本事实反推每条依据是在哪一次里产生的。一次决策或送达在记录中只有一条。"""

    def __init__(self, trace: Sequence[dict]):
        if any(type(t["seq"]) is not int or t["seq"] != n or type(t["at_ns"]) is not int for n, t in enumerate(trace)):
            raise ValueError("记录的序号或时刻不合法")
        self._gates: dict[tuple[int, str], int] = {}  # (时刻, 意图全文) → 风控结果的序号
        self._reports: dict[str, list[tuple[int, int]]] = defaultdict(list)  # 回报内容 → (时刻, 序号)
        self._identified: dict[int, list[int]] = defaultdict(list)  # 时刻 → 各委托首个回报的序号
        decisions = [t["at_ns"] for t in trace if t["type"] == "decision"]
        if any(a >= b for a, b in zip(decisions, decisions[1:])):
            raise ValueError("同一时刻的决策不止一次，或先后颠倒，预留无从归属")
        known = set()
        for before, t in zip((None, *trace), trace):
            if t["type"] == "gate":
                if before is None or (before["type"], before["at_ns"]) != ("decision", t["at_ns"]):
                    raise ValueError("风控结果没有紧跟决策")
                if not before["intents"]:
                    raise ValueError("空决策之后不应有风控结果")
                given = Counter(digest(i) for i in before["intents"])
                self._gates |= {(t["at_ns"], key): t["seq"] for key in given}
                # 新单的内容经预留核对；撤单没有预留，在此逐笔对应决策
                if Counter(digest(s["body"]) for s in t["submissions"] if s["body"].keys() == CANCEL) - given:
                    raise ValueError("发出的撤单不在该次决策中")
            elif t["type"] == "report":
                body = t["report"]["body"]
                self._reports[digest(body)].append((t["at_ns"], t["seq"]))
                if body["intent_id"] not in known:
                    known.add(body["intent_id"])
                    self._identified[t["at_ns"]].append(t["seq"])

    def reserving(self, at: int, intent: Intent) -> int:
        """按意图全文对应，标识相同的撤单或改动过的新单都不算。预留保留缩量前的原始意图，批准后的数量另与发出的请求核对。"""
        if (key := (at, digest(plain(intent)))) not in self._gates:
            raise ValueError(f"{intent.intent_id} 的预留没有对应的决策与风控结果")
        return self._gates[key]

    def delivering(self, at: int, fill: Fill, retried: bool) -> int:
        """成交在哪条回报的回调里入账：平常就是送达它的那条；送达时没能入账的，在此后首次认出另一张委托时重试。"""
        rows = self._reports.get(digest(plain(fill)), [])
        if not retried:
            found = [seq for t, seq in rows if t == at]
        else:
            found = [seq for seq in self._identified.get(at, ()) if rows and seq > rows[0][1]]
        if not found:
            raise ValueError(f"{fill.intent_id} 的成交或终态不在该时刻送达的回报中")
        return found[0]


class _Exchange(_Run):
    """重跑交易所线与送达：请求取自原记录中获批的请求，到达时刻与同刻取舍由调度器按同一清单重新得出。"""

    def __init__(self, source: Source, bodies: dict[str, object], watch: tuple[str, ...]):
        super().__init__(source.config, source.events, (), {}, None, source.venue, None)
        self.log_of_venue = VenueLog(watch, source.venue.untradable)
        self.current: dict = {}  # 市场 → 撮合此刻所见的盘口
        self.shown: dict[str, Shown | None] = {}  # 意图 → 到达时的盘口
        self.settled: list[tuple[int, object]] = []  # 结果与到账实际送达本方的时刻
        index, requested = None, {}  # 委托 → 账本首次记下撤单请求的时刻
        for (at, _), b in bodies.items():
            if isinstance(b, CancelRequested):
                requested[b.intent_id] = min(at, requested.get(b.intent_id, at))
        for n, t in enumerate(source.result.trace):
            if t["type"] == "decision":
                index = t["index"]
            elif t["type"] in ("gate", "guard"):
                own = t["type"] == "guard"  # 账户自行撤单，不经策略
                if own:
                    _check_trigger(source.result.trace, n)
                sent = []
                for s in t["submissions"]:
                    body = bodies.get((t["at_ns"], digest(s["body"])))
                    if body is None and own and requested.get(s["body"].get("intent_id"), t["at_ns"]) < t["at_ns"]:
                        body = CancelRequested(**s["body"])  # 补撤：账本此前已记下撤单请求，不再另记
                    if body is None or own and not isinstance(body, CancelRequested):
                        raise ValueError(f"请求 {s['request_id']} 在账本中没有同一时刻获批的预留或撤单")
                    if own:
                        if body.intent_id not in self.ordered:
                            raise ValueError(f"账户自行撤单 {s['request_id']} 的委托从未送出")
                        self.guarded[body.intent_id] += 1
                        if self.guarded[body.intent_id] > self.c.max_guard_cancels:
                            raise ValueError(f"账户对 {body.intent_id} 自行撤单的次数超过运行配置的上限")
                    sent.append(Submission(s["request_id"], tuple(s["entity"]), body))
                self.match(sent)
                for s in sent:
                    self.push(self.arrival_ns(t["at_ns"], s.request_id, t["at_ns"] if own else index), ARRIVAL, (s, None))

    def decision(self, at_ns, index) -> None:
        self.log_of_venue.ask(index, at_ns)

    def apply(self, at_ns, placed) -> None:
        if placed.event.kind in BOOKS:
            self.current[placed.event.entity] = placed.event.payload if placed.event.kind is Kind.BOOK else None
        super().apply(at_ns, placed)

    def arrival(self, at_ns, item) -> None:
        super().arrival(at_ns, item)
        body = item[0].body
        if not isinstance(body, CancelRequested):
            self.shown.setdefault(body.intent_id, self.current.get(item[0].entity))

    def delivery(self, at_ns, item) -> None:
        if isinstance(item, Report):
            self.log(at_ns, "report", report=plain(item))
        else:
            self.log(at_ns, "account_event", kind=str(item.kind), entity=list(item.entity), evidence_id=item.evidence_id)
            if isinstance(item.payload, (Determination, SettlementPaid)):
                if item.entity[1] != item.payload.ticker:
                    raise ValueError(f"{item.evidence_id} 的市场与内容不符")
                self.settled.append((at_ns, item.payload))


def _check_trigger(trace: Sequence[dict], n: int) -> None:
    """自行撤单记在触发它的那条之后：送达的在其后，中间至多隔着该次送达的费率依据；决策的在其前，因为核对先于策略。"""
    t = trace[n]
    if t["cause"] == "decision":
        near = next((x for x in trace[n + 1 : n + 3] if x["type"] != "evidence"), None)
    else:
        near = next((x for x in reversed(trace[max(n - 2, 0) : n]) if x["type"] != "evidence"), None)
    if t["cause"] not in ("decision", "report", "account_event") or near is None or (near["type"], near["at_ns"]) != (t["cause"], t["at_ns"]):
        raise ValueError("账户自行撤单没有紧邻触发它的送达或决策")


def _outcome(trace) -> str:
    return lines({k: v for k, v in t.items() if k not in ("seq", "decision_quote")} for t in trace if t["type"] in ("arrival", "report", "account_event"))


def _check_manifest(source: Source) -> None:
    r, c = source.result, source.config
    if any(e.entity[0] != c.environment for e in source.events):
        raise ValueError("输入混有其他环境的事件")
    check_content(source.events)
    if problem := manifest_problem(r.manifest):
        raise ValueError(problem)
    expected = {k: plain(getattr(c, k)) for k in c.__dataclass_fields__} | {
        "venue": {"type": f"{type(source.venue).__module__}.{type(source.venue).__qualname__}", "config": plain(source.venue.config)},
        "streams": {name: Tally(rows).row() for name, rows in by_stream(source.events).items()},  # 汇总、总数与次序已随清单结构核对
    }
    if wrong := [k for k, v in expected.items() if lines([r.manifest.get(k)]) != lines([v])]:
        raise ValueError(f"与回放清单不符: {wrong}")
    if (sha256(lines([r.manifest])), sha256(lines(r.trace))) != (r.manifest_sha256, r.trace_sha256):
        raise ValueError("回放清单或记录与其摘要不符")
    if source.venue.records():
        raise ValueError("重跑须用尚未用过的模拟交易所")


def _rerun(source: Source, facts: list[tuple[object, int]], approved: dict[tuple[int, str], Intent], watch: tuple[str, ...]) -> _Exchange:
    """`approved` 为账本重放得出的获批意图，数量已按批准的缩减。发出的请求须与之逐一对应，不多不少。"""
    r = source.result
    bodies = {(at, digest(plain(i))): i for (at, _), i in approved.items()}
    sent = Counter((t["at_ns"], digest(s["body"])) for t in r.trace if t["type"] == "gate" for s in t["submissions"])
    if wrong := [i.intent_id for key, i in bodies.items() if sent[key] != 1]:
        raise ValueError(f"账本批准的意图没有恰好发出一次，或发出的内容、数量与批准的不同: {wrong}")
    bodies |= {(at, digest(plain(f))): f for f, at in facts if isinstance(f, CancelRequested)}
    exchange = _Exchange(source, bodies, watch)
    exchange.go()
    if _outcome(exchange.trace) != _outcome(r.trace):
        raise ValueError("重跑得到的到达、回报与结算送达同原记录不符")

    delivered = {(t["at_ns"], digest(t["report"]["body"])) for t in r.trace if t["type"] == "report"}
    settled = {(at, digest(encode(f))) for at, f in exchange.settled}
    full = _filled_up(r.trace, {i.intent_id: i.count_e2 for i in approved.values()})
    for f, at in facts:  # 成交在重放账本时已逐笔核对
        if isinstance(f, OrderClosed) and (at, digest(plain(f))) not in delivered and not (f.reason == "filled" and (at, f.intent_id, f.filled_count_e2, f.evidence_id) in full):
            raise ValueError(f"{f.intent_id} 的成交或终态不在该时刻送达的回报中")
        if isinstance(f, (Determination, SettlementPaid)) and (at, digest(encode(f))) not in settled:
            raise ValueError(f"{f.ticker} 的结果或到账不在该时刻送达的事件中")
    return exchange


def _filled_up(trace, counts: Mapping[str, int]) -> set[tuple]:
    """使订单恰好全部成交的那笔成交：(送达时刻, 意图, 数量, 证据)。订单管理此时即记终态，以该笔成交为据，不等随后的终态回报。

    同一成交重复送达只计一次。限制：成交曾被搁置、由别的订单的回报带动入账时，终态时刻晚于成交送达，这里对不上，导出拒绝。
    """
    out, got, seen = set(), Counter(), set()
    for t in trace:
        if t["type"] == "report" and t["report"]["kind"] == "fill":
            f = t["report"]["body"]
            if f["fill_id"] in seen:
                continue
            seen.add(f["fill_id"])
            got[f["intent_id"]] += f["count_e2"]
            if got[f["intent_id"]] == counts.get(f["intent_id"]):
                out.add((t["at_ns"], f["intent_id"], got[f["intent_id"]], f["evidence_id"]))
    return out


def _check_fee_use(source: Source, used: dict[int, list[dict]]) -> set[str]:
    """回放时的费率表须与这里所用的是同一张，账户写下的每条依据须与重新查得的相同，且挂在产生它的那次回调之后，不多不少。

    账户或费率表没有给出摘要的，无从证明用的是同一张表，结果不可认证。给出而不是 SHA-256 的直接拒绝。
    """
    ran, table = (source.result.manifest["account"].get("config") or {}).get("fees_sha256"), fee_table_sha256(source.fees)
    if ran is not None and not is_sha256(ran):
        raise ValueError(f"账户清单中费率表的摘要不是 SHA-256: {ran!r}")
    if ran is not None and table is not None and ran != table:
        raise ValueError("回放所用的费率表与导出所用的不同")
    found = {}
    for before, t in zip((None, *source.result.trace), source.result.trace):
        if t["type"] != "evidence":
            continue
        if before is None or (before["type"], before["at_ns"]) != (t["cause"], t["at_ns"]):
            raise ValueError("费率依据没有紧跟它所说明的记录")
        found[before["seq"]] = t["rows"]
    rows = lambda groups: lines([sorted(groups.items())])  # noqa: E731 比较文本，布尔与整数不混同
    if (found or ran is not None) and rows(found) != rows(used):
        raise ValueError("账户记录的费率依据与费率表重新查得的不同，或没有挂在产生它的记录之后")
    return set() if ran is not None and table is not None else {"fee_table_unbound"}


def _same_rate(seen: dict[str, tuple], terms: FeeTerms) -> None:
    """同一费率版本号在预留、入账与估值中须是同一费率。核实状态随公告的时效变化，另按每次使用时的状态认定。"""
    content = terms.taker_rate, terms.maker_rate
    if seen.setdefault(terms.fee_version_id, content) != content:
        raise ValueError(f"费率版本 {terms.fee_version_id} 前后不一: {seen[terms.fee_version_id]} / {content}")


# 估值


class _Market:
    """一个市场送达本方的盘口与状态，用于估值。"""

    def __init__(self, events: list[Event], stress_ns: int):
        if len({e.stream for e in events if e.kind in BOOKS}) > 1:
            raise ValueError(f"{events[0].entity[1]} 的盘口来自多条流，先后不清")
        self.untimed = any(e.available_at_ns is None for e in events)
        rows = sorted(events, key=lambda e: (e.stream, e.source_seq))
        self._book = _delivered([e for e in rows if e.kind in BOOKS], stress_ns)
        status: dict[str, list[Event]] = defaultdict(list)
        for e in rows:
            if e.kind in STATUS:
                status[e.stream].append(e)
        self._status = [_delivered(r, stress_ns) for r in status.values()]

    def at(self, at_ns: int) -> tuple[Event | None, Kind]:
        """当时已送达的最新盘口与市场状态。不同流的状态只在时间上确有先后时才取代，先后不清的按停市或收盘计，与流名无关。"""
        latest = [e for rows in self._status if (e := _latest(rows, at_ns))]
        newest = max((e.exchange_at_ns for e in latest if e.exchange_at_ns is not None), default=None)
        standing = {e.kind for e in latest if newest is None or newest < _happened_before(e)}  # 有来源时间的事件自身总早于自己的上界
        return _latest(self._book, at_ns), next((k for k in (Kind.MARKET_CLOSE, Kind.MARKET_HALT) if k in standing), Kind.MARKET_OPEN)


def _happened_before(e: Event) -> int:
    """事件真实时刻的上界（不含）。没有来源时间的，至迟在可用时刻发生。"""
    return e.available_at_ns + 1 if e.exchange_at_ns is None else e.exchange_at_ns + e.exchange_precision_ns


def _delivered(events: list[Event], stress_ns: int) -> list[tuple[int, Event]]:
    """同一条流的 (送达时刻, 到那时为止次序最后的事件)。送达不早于来源时刻，另加附加延迟。没有可用时刻的不参与估值。"""
    rows = sorted((max(e.available_at_ns, e.exchange_at_ns or e.available_at_ns) + stress_ns, i) for i, e in enumerate(events) if e.available_at_ns is not None)
    latest = accumulate((i for _, i in rows), max)
    return [(at, events[i]) for (at, _), i in zip(rows, latest, strict=True)]


def _latest(rows: list[tuple[int, Event]], at_ns: int) -> Event | None:
    return rows[i - 1][1] if (i := bisect_right(rows, at_ns, key=lambda r: r[0])) else None


def _by_market(events: Iterable[Event], stress_ns: int) -> dict[str, _Market]:
    rows: dict[str, list[Event]] = defaultdict(list)
    for e in events:
        if e.kind in BOOKS + STATUS:
            rows[e.entity[1]].append(e)
    return {t: _Market(r, stress_ns) for t, r in rows.items()}


def _shown(market: _Market | None, at: int, max_age: int) -> tuple[Event | None, dict]:
    """当时本方看得到、没有过期且市场仍开放的盘口，以及依据。"""
    shown, status = market.at(at) if market else (None, Kind.MARKET_OPEN)
    if shown is None:
        return None, {"basis": "no_quote"}
    if status is not Kind.MARKET_OPEN:
        return None, {"basis": str(status)}
    if shown.kind is Kind.BOOK_INVALID:
        return None, {"basis": "book_invalid"}
    try:
        check_book(shown.payload.bids, shown.payload.asks)
    except InvalidBook as e:
        return None, {"basis": e.cause}
    if at - shown.available_at_ns > max_age:
        return None, {"basis": "quote_stale"}
    return shown, {"basis": "quote", "evidence_id": shown.evidence_id, "available_at_ns": shown.available_at_ns, "tier": str(shown.tier)}


def _quote(market: _Market | None, position: int, at: int, max_age: int) -> tuple[tuple | None, dict]:
    """当时可用于平仓的对侧各档，以及依据。"""
    shown, basis = _shown(market, at, max_age)
    return None if shown is None else shown.payload.bids if position > 0 else shown.payload.asks, basis


def visible_mids(source: Source, wanted: Iterable[tuple[str, int]], max_age_ns: int) -> dict[tuple[str, int], tuple[int | None, dict]]:
    """(市场, 时刻) → (最优买卖价之和，即中价 e4 的两倍；依据)。口径与估值相同，任一侧没有报价即没有中价。"""
    markets, out = _by_market(source.events, source.config.latency.feed_stress_ns), {}
    for ticker, at in wanted:
        shown, basis = _shown(markets.get(ticker), at, max_age_ns)
        if shown is not None and not (shown.payload.bids and shown.payload.asks):
            shown, basis = None, basis | {"basis": "one_sided"}
        out[ticker, at] = None if shown is None else shown.payload.bids[0][0] + shown.payload.asks[0][0], basis
    return out


# 持仓与订单


def _positions(ledger: Book, groups: dict[str, str], values: dict[str, tuple[int, int]]) -> tuple[PositionOutcome, ...]:
    """每个市场一条。占用取累计净流出的最大值，不含成交前的冻结；中途平仓再开的，间隔期间也按占用计。"""
    postings, owner = ledger.postings(), {}
    flows: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for e in ledger.entries:
        if e.cause_type not in ("fill", "settlement", "correction"):
            continue  # 预留与释放只在现金内部转移，外部资金不属于任何市场
        ticker = owner[e.entry_id] = owner[e.reverses] if e.reverses else postings[e.cause_id].ticker if e.cause_type == "fill" else e.cause_id.rsplit("#", 1)[0]
        flows[ticker][e.at_ns] += sum(v for account, v in e.legs if account in ("cash_available", "cash_reserved"))
    held, out = ledger.positions(), []
    for ticker, by_time in flows.items():
        still_open = ticker in held or any(values.get(ticker, (0, 0)))
        out.append(PositionOutcome(
            ticker, groups[ticker], min(by_time), None if still_open else max(by_time),
            max(0, *(-x for x in accumulate(by_time.values()))), sum(by_time.values()) + values.get(ticker, (0, 0))[0],
        ))  # fmt: skip
    return tuple(out)


def _orders(ledger, reserves, exchange: _Exchange, fills, grade) -> tuple[list[OrderOutcome], set[str]]:
    arrived, issues = {}, set()
    for r in exchange.venue.records():
        name = r.intent.intent_id
        fact, result = reserves.get(name, (None, None))
        if fact is None or result.status != "applied" or r.intent != replace(fact.intent, count_e2=result.approved_count_e2):
            raise ValueError(f"{name} 的请求与账本批准的不符")
        if grade(r.intent.market.ticker, r.arrived_at_ns) != r.grade:
            raise ValueError(f"{name} 的证据等级与撮合所用不符")
        arrived[name] = _arrived(ledger, fact, r, fills.get(name, ()), exchange.shown[name])
        if r.grade < Grade.C:
            issues.add(f"evidence_below_c: {name}")
        if r.maker_unmodeled:
            issues.add(f"maker_unmodeled: {name}")
    out = list(arrived.values())
    for name, (fact, result) in reserves.items():
        if name not in arrived:
            i, reason = fact.intent, f"ledger:{result.reason}"  # 获批的都已核对到达；被拒的没有可用深度，仍计入成交率分母
            out.append(OrderOutcome(name, i.market.ticker, i.outcome_side, None, i.count_e2, 0, (), (), reason))
    return out, issues


def _arrived(ledger: Book, fact: Reserve, r: OrderRecord, booked: Sequence[FillBooking], shown: Shown | None) -> OrderOutcome:
    i = fact.intent
    filled = _match_fills(ledger, r, [b.fill for b in booked])
    book_id, visible = None, ()  # 被拒绝或盘口不可用时没有可用深度
    if r.book_evidence_id is not None and _tradable(r) and (levels := _levels(shown, r)):
        book_id, visible = r.book_evidence_id, levels
    if r.maker_unmodeled:
        visible = None
    if filled < r.filled_e2:
        reason = "fill_not_booked"
    elif r.result.unfilled_e2:
        reason = r.cause or ("fill_model" if r.unfilled_model_e2 else "insufficient_depth")
    else:
        reason = "reduced" if filled < i.count_e2 else None
    takes = tuple((t.level_price_e4, t.count_e2, t.level_consumed_before_e2) for t in r.result.takes)
    return OrderOutcome(i.intent_id, i.market.ticker, i.outcome_side, book_id, i.count_e2, filled, visible, takes, reason)


def _match_fills(ledger: Book, r: OrderRecord, fills: Sequence[Fill]) -> int:
    """每笔入账成交对应一次逐档消耗：价、量、时刻、证据都须相同，且一档至多一笔。费用由账本重放核对。"""
    left = {(t.yes_price_e4, t.count_e2) for t in r.result.takes}
    for f in fills:
        if (f.yes_price_e4, f.count_e2) not in left or (f.exec_at_ns, f.evidence_id, f.role) != (r.arrived_at_ns, r.book_evidence_id, "taker"):
            raise ValueError(f"成交 {f.fill_id} 在 {r.intent.intent_id} 的撮合记录中没有对应的一档")
        left.remove((f.yes_price_e4, f.count_e2))
    filled = sum(f.count_e2 for f in fills)
    if filled != ledger.order(r.intent.intent_id).booked_e2:
        raise ValueError(f"{r.intent.intent_id} 的入账数量与成交不符")
    return filled


def _tradable(r: OrderRecord) -> bool:
    """到达时盘口可用且未被拒绝。零成交并当场关闭的，除自成交保护外，原因都在盘口或市场状态。"""
    return r.cause in (None, "self_trade_prevented") or r.closed_at_ns != r.arrived_at_ns


def _levels(book: Shown, r: OrderRecord) -> tuple[tuple[int, int], ...]:
    """限价以内的公开各档。"""
    limit = r.intent.limit_yes_e4
    if r.intent.outcome_side == "yes":
        return tuple(x for x in book.asks if x[0] <= limit)
    return tuple(x for x in book.bids if x[0] >= limit)
