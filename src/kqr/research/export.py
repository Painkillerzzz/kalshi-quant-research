"""把一次运行的账本与撮合记录转成 `TradingRun`。只读，不改动传入对象，也不自行计算成交价、费用或收益。

三处都重新核对，不采信调用方的汇总：
- 事实重放到新账本，结果须与原账本逐条相同；
- 沿盘口路径重放本方消耗，每笔成交须与撮合记录、盘口各档一一对应；
- 估值只用当时已可见的盘口事件，报价内容不由调用方给出。
"""

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from itertools import accumulate

from kqr.book.types import Book as Shown
from kqr.core.canonical import digest
from kqr.ledger.book import Book, Result
from kqr.ledger.types import CashMove, FeeTerms, Fill, FillBooking, MarketRef, Reserve, encode
from kqr.replay.api import Event, Kind
from kqr.replay.engine import plain
from kqr.research.trading import DAY, EquityPoint, OrderOutcome, PositionOutcome, TradingRun, Valuation
from kqr.sim.evidence import Grade
from kqr.sim.taker import Consumed, InvalidBook, check_book
from kqr.sim.venue import OrderRecord, book_digest

BOOKS = (Kind.BOOK, Kind.BOOK_INVALID)
STATUS = (Kind.MARKET_OPEN, Kind.MARKET_HALT, Kind.MARKET_CLOSE)


def export_run(
    book: Book,
    facts: Iterable[tuple[object, int]],
    *,
    start_ns: int,
    end_ns: int,
    group_of: Callable[[MarketRef], str],
    events: Iterable[Event],
    records: Sequence[OrderRecord],
    exit_fee: Callable[[str, int], FeeTerms | None],
    max_quote_age_ns: int,
    marks: Iterable[int] = (),
) -> TradingRun:
    """`facts` 为按送达次序的 (事实, 送达时刻)；`events` 为撮合所用的盘口与市场状态事件；`records` 按到达先后。

    `exit_fee` 给出某时刻适用的费率，未知为空，该持仓按没有报价处理。报价超龄同样如此。
    `marks` 为额外估值时刻；回撤只在估值时刻可见，不是连续路径的上界。
    """
    facts, records, marks = list(facts), list(records), sorted(set(marks))
    ledger = Book(book.environment, book.precision, book.precision_verified)
    markets = _by_market(events)
    fee_rates: dict[str, tuple] = {}
    points: list[EquityPoint] = []
    valuations: list[Valuation] = []
    reserves: dict[str, tuple[Reserve, Result]] = {}
    fills: dict[str, list[FillBooking]] = defaultdict(list)

    def mark(at: int) -> None:
        quotes, basis = {}, {}
        for ticker, position in ledger.positions().items():
            quote, basis[ticker] = _quote(markets.get(ticker), position, at, max_quote_age_ns, exit_fee(ticker, at))
            if quote:
                quotes[ticker] = quote
                _same_rate(fee_rates, quote[1])
        values = ledger.values(quotes)
        for ticker, (low, high) in values.items():
            found = basis.get(ticker, {})
            # 已公布结果的市场由账本按结果计值，不看报价；报价费率因此也与结论无关
            why = {"basis": "result"} if ticker in determined else found
            if ticker in ledger.positions() or low or high:
                valuations.append(Valuation(at, ticker, low, high, **why))
        cash = sum(ledger.cash_totals().values())
        points.append(EquityPoint(at, cash + sum(v[0] for v in values.values()), cash + sum(v[1] for v in values.values()), -ledger.balance("external_flow")))

    # 日界时刻的变化属于次日，所以每天另在日界前一刻估值
    pending = sorted({*marks, *range(start_ns + DAY - 1, end_ns, DAY), end_ns})
    if pending[0] < start_ns or pending[-1] > end_ns:
        raise ValueError("估值时刻须在评估时段内")
    begun, determined = False, set()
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
            for terms in fact.fees:
                _same_rate(fee_rates, terms)
            if result.status in ("applied", "rejected"):
                reserves[fact.intent.intent_id] = fact, result
        elif isinstance(fact, FillBooking) and result.status == "applied":
            fills[fact.fill.intent_id].append(fact)
        elif type(fact).__name__ == "Determination" and result.status == "applied":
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

    refs = {f.intent.market.ticker: f.intent.market for f, _ in reserves.values()}
    groups = {t: group_of(r) for t, r in sorted(refs.items())}
    final = {v.market: (v.low_e6, v.high_e6) for v in valuations if v.at_ns == end_ns}
    orders, issues = _orders(ledger, reserves, records, fills, markets)
    issues = ledger.certification_issues() + issues
    issues += sorted({f"scenario_exit_fee: {v.fee_version_id}" for v in valuations if v.fee_status not in (None, "verified")})
    header = [book.environment, book.precision, book.precision_verified]
    ledger_digest = digest([header, [[at, encode(f)] for f, at in facts]])
    # 费率取自逐次估值的实际所用，回调本身无法求摘要
    inputs = {
        "ledger": ledger_digest, "period": [start_ns, end_ns], "marks": marks, "max_quote_age_ns": max_quote_age_ns, "groups": groups,
        "events": [plain(e) for _, m in sorted(markets.items()) for e in m.events], "records": [plain(r) for r in records],
        "valuations": [plain(v) for v in valuations], "rates": {k: list(v) for k, v in fee_rates.items()},
    }  # fmt: skip
    return TradingRun(ledger_digest, digest(inputs), start_ns, end_ns, tuple(points), _positions(ledger, groups, final), tuple(orders), tuple(valuations), tuple(issues))


def _same_rate(seen: dict[str, tuple], terms: FeeTerms) -> None:
    """同一费率版本的内容与核实状态在预留、入账与估值中须一致，不能借已核实的版本号换费率。"""
    content = terms.taker_rate, terms.maker_rate, terms.status
    if seen.setdefault(terms.fee_version_id, content) != content:
        raise ValueError(f"费率版本 {terms.fee_version_id} 前后不一: {seen[terms.fee_version_id]} / {content}")


# 估值


class _Market:
    """一个市场的事件：交易所次序用于核对撮合消耗，可见次序用于估值。"""

    def __init__(self, events: list[Event]):
        if len({e.stream for e in events if e.kind in BOOKS}) > 1:
            raise ValueError(f"{events[0].entity[1]} 的盘口来自多条流，先后不清")
        self.events = sorted(events, key=lambda e: (e.stream, e.source_seq))
        self.books = [e for e in self.events if e.kind in BOOKS]
        self._book, self._status = _visible(self.books), _visible([e for e in self.events if e.kind in STATUS])

    def at(self, at_ns: int) -> tuple[Event | None, Event | None]:
        return tuple(rows[i - 1][1] if (i := bisect_right(rows, at_ns, key=lambda r: r[0])) else None for rows in (self._book, self._status))


def _visible(events: list[Event]) -> list[tuple[int, Event]]:
    """(可用时刻, 到那时为止次序最后的事件)。没有可用时刻的不参与估值。"""
    rows = sorted((e.available_at_ns, i) for i, e in enumerate(events) if e.available_at_ns is not None)
    latest = accumulate((i for _, i in rows), max)
    return [(at, events[i]) for (at, _), i in zip(rows, latest, strict=True)]


def _by_market(events: Iterable[Event]) -> dict[str, _Market]:
    rows: dict[str, list[Event]] = defaultdict(list)
    for e in events:
        if e.kind in BOOKS + STATUS:
            rows[e.entity[1]].append(e)
    return {t: _Market(r) for t, r in rows.items()}


def _quote(market: _Market | None, position: int, at: int, max_age: int, fee: FeeTerms | None) -> tuple[tuple | None, dict]:
    """当时可用于平仓的对侧各档与费率，以及依据。"""
    shown, status = market.at(at) if market else (None, None)
    if shown is None:
        return None, {"basis": "no_quote"}
    if status and status.kind is not Kind.MARKET_OPEN:
        return None, {"basis": str(status.kind)}
    if shown.kind is Kind.BOOK_INVALID:
        return None, {"basis": "book_invalid"}
    try:
        check_book(shown.payload.bids, shown.payload.asks)
    except InvalidBook as e:
        return None, {"basis": e.cause}
    if at - shown.available_at_ns > max_age:
        return None, {"basis": "quote_stale"}
    if fee is None or not fee.covers(at):
        return None, {"basis": "exit_fee_unknown"}
    levels = shown.payload.bids if position > 0 else shown.payload.asks
    return (levels, fee), {
        "basis": "quote", "evidence_id": shown.evidence_id, "available_at_ns": shown.available_at_ns, "tier": str(shown.tier),
        "fee_version_id": fee.fee_version_id, "fee_status": fee.status,
    }  # fmt: skip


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


def _orders(ledger, reserves, records, fills, markets) -> tuple[list[OrderOutcome], list[str]]:
    paths = {t: _Path(m) for t, m in markets.items()}
    arrived, issues = {}, []
    for r in records:
        name = r.intent.intent_id
        fact, result = reserves.get(name, (None, None))
        if fact is None or name in arrived or result.status != "applied" or r.intent != replace(fact.intent, count_e2=result.approved_count_e2):
            raise ValueError(f"{name} 的撮合记录与账本不符")
        arrived[name] = _arrived(ledger, fact, r, fills.get(name, ()), paths.get(r.intent.market.ticker))
        issues += [f"evidence_below_c: {name}"] * (r.grade < Grade.C) + [f"maker_unmodeled: {name}"] * r.maker_unmodeled
    out = list(arrived.values())
    for name, (fact, result) in reserves.items():
        if name not in arrived:
            if name in fills:
                raise ValueError(f"{name} 有成交入账，但没有撮合记录")
            i, reason = fact.intent, "not_arrived" if result.status == "applied" else f"ledger:{result.reason}"
            # 没有到达的意图没有可用深度，仍计入成交率分母
            out.append(OrderOutcome(name, i.market.ticker, i.outcome_side, None, i.count_e2, 0, (), (), reason))
    return out, issues


class _Path:
    """沿一个市场的盘口变化重放本方消耗，规则与撮合相同：公开量降到消耗以下时消耗随之收缩，只有新增部分可再用。"""

    def __init__(self, market: _Market):
        self.books, self.next, self.now, self.consumed = market.books, 0, None, Consumed()

    def at(self, r: OrderRecord) -> Shown:
        while not (self.now and (self.now.evidence_id, book_digest(self.now.payload)) == (r.book_evidence_id, r.book_digest)):
            if self.next == len(self.books):
                raise ValueError(f"{r.intent.intent_id} 到达时的盘口 {r.book_evidence_id} 查不到，或内容、先后与记录不符")
            event, self.next = self.books[self.next], self.next + 1
            if event.kind is Kind.BOOK:
                self.now = event
                try:
                    self.consumed.observe(event.payload.bids, event.payload.asks)
                except InvalidBook:
                    pass  # 撮合此时同样保留原消耗
        return self.now.payload

    def take(self, r: OrderRecord, levels: Sequence[tuple[int, int]]) -> None:
        public, side = dict(levels), r.intent.outcome_side
        for t in r.result.takes:
            before = self.consumed.get(side, t.level_price_e4)
            if (public.get(t.level_price_e4), before) != (t.level_public_e2, t.level_consumed_before_e2) or before + t.count_e2 > t.level_public_e2:
                raise ValueError(f"{r.intent.intent_id} 在价位 {t.level_price_e4} 的消耗与盘口路径不符: 公开 {public.get(t.level_price_e4)}，此前已用 {before}，记录为 {t}")
        self.consumed.record(side, r.result, r.intent.intent_id)


def _arrived(ledger: Book, fact: Reserve, r: OrderRecord, booked: Sequence[FillBooking], path: _Path | None) -> OrderOutcome:
    i = fact.intent
    filled = _match_fills(ledger, r, [b.fill for b in booked])
    book_id, visible = None, ()  # 被拒绝或盘口不可用时没有可用深度
    if r.book_evidence_id is not None:
        if path is None:
            raise ValueError(f"{i.intent_id} 到达时的盘口 {r.book_evidence_id} 查不到")
        levels = _levels(path.at(r), r)
        path.take(r, levels)
        if _tradable(r) and levels:
            book_id, visible = r.book_evidence_id, levels
    elif r.result.takes:
        raise ValueError(f"{i.intent_id} 没有盘口却有成交")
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
