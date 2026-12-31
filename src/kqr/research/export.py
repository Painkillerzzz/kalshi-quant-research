"""把一次运行的账本与撮合记录转成 `TradingRun`。只读，不改动传入对象，也不自行计算成交价、费用或收益。

把送入账本的事实重放到一个新账本，在各时刻取净值；重放结果须与原账本逐条相同，因此遗漏或改动任何事实都会被拒绝。
"""

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from itertools import accumulate

from kqr.book.types import Book as Shown
from kqr.core.canonical import digest
from kqr.ledger.book import Book, Result
from kqr.ledger.types import CashMove, FeeTerms, MarketRef, Reserve, encode
from kqr.research.trading import DAY, EquityPoint, OrderOutcome, PositionOutcome, TradingRun
from kqr.sim.evidence import Grade
from kqr.sim.venue import OrderRecord

Quote = tuple[Sequence[tuple[int, int]], FeeTerms]


def export_run(
    book: Book,
    facts: Iterable[tuple[object, int]],
    *,
    start_ns: int,
    end_ns: int,
    group_of: Callable[[MarketRef], str],
    quotes: Callable[[str, int], Quote | None],
    record: Callable[[str], OrderRecord | None],
    shown: Callable[[str], Shown | None],
    marks: Iterable[int] = (),
) -> TradingRun:
    """`facts` 为按送达次序的 (事实, 送达时刻)。`quotes` 给出某时刻可用于平仓的对侧各档与费率，没有则为空，该持仓按最坏情形计。

    `record` 按意图查撮合记录，`shown` 按证据号查当时的公开盘口。`marks` 为额外估值时刻；日内回撤只在估值时刻可见。
    """
    facts = list(facts)
    ledger = Book(book.environment, book.precision, book.precision_verified)
    points: dict[int, EquityPoint] = {}
    reserves: dict[str, tuple[Reserve, Result]] = {}

    def value(at: int) -> dict[str, tuple[int, int]]:
        return ledger.values({t: q for t in ledger.positions() if (q := quotes(t, at)) is not None})

    def mark(at: int) -> None:
        cash, held = sum(ledger.cash_totals().values()), value(at).values()
        points[at] = EquityPoint(at, cash + sum(v[0] for v in held), cash + sum(v[1] for v in held), -ledger.balance("external_flow"))

    # 日界时刻的变化属于次日，所以每天另在日界前一刻估值
    extra = sorted({*marks, *range(start_ns + DAY - 1, end_ns, DAY), end_ns})
    if extra[0] < start_ns or extra[-1] > end_ns:
        raise ValueError("估值时刻须在评估时段内")
    begun = False
    for n, (fact, at) in enumerate(facts):
        funding = isinstance(fact, CashMove)
        if at > end_ns:
            raise ValueError(f"评估终点之后仍有事实: {type(fact).__name__} {at}")
        if not begun and (at > start_ns or not funding):
            if at < start_ns:
                raise ValueError("评估起点之前已有交易，须从没有持仓的账户开始")
            mark(start_ns)
            begun = True
        if funding and fact.move_type == "adjustment":
            raise ValueError(f"调整 {fact.move_id} 无法归到市场，不能评估")
        while extra and extra[0] < at:
            mark(extra.pop(0))
        result = ledger.apply(fact, at)
        if isinstance(fact, Reserve) and result.status in ("applied", "rejected"):
            reserves[fact.intent.intent_id] = fact, result
        if begun and (n + 1 == len(facts) or facts[n + 1][1] != at):
            mark(at)
    for at in (() if begun else (start_ns,)) + tuple(extra):
        mark(at)
    if ledger.entries != book.entries or ledger.snapshot() != book.snapshot() or ledger.incidents() != book.incidents():
        raise ValueError("由这些事实重放的结果与账本不同，事实有遗漏或改动")

    orders, issues = [], ledger.certification_issues()
    for name, (fact, result) in reserves.items():
        found = record(name) if result.status == "applied" else None
        orders.append(_order(ledger, fact, result, found, shown))
        if found and found.grade < Grade.C:
            issues.append(f"evidence_below_c: {name}")
        if found and found.maker_unmodeled:
            issues.append(f"maker_unmodeled: {name}")
    return TradingRun(
        digest([book.environment, book.precision, book.precision_verified, [[at, encode(f)] for f, at in facts]]),
        start_ns, end_ns, tuple(p for _, p in sorted(points.items())),
        _positions(ledger, {f.intent.market.ticker: f.intent.market for f, _ in reserves.values()}, value(end_ns), group_of),
        tuple(orders), tuple(issues),
    )  # fmt: skip


def _positions(ledger: Book, markets: dict[str, MarketRef], values: dict[str, tuple[int, int]], group_of) -> tuple[PositionOutcome, ...]:
    """每个市场一条。占用取累计净流出的最大值；中途平仓再开的，间隔期间也按占用计。"""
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
            ticker, group_of(markets[ticker]), min(by_time), None if still_open else max(by_time),
            max(0, *(-x for x in accumulate(by_time.values()))), sum(by_time.values()) + values.get(ticker, (0, 0))[0],
        ))  # fmt: skip
    return tuple(out)


def _order(ledger: Book, fact: Reserve, result: Result, found: OrderRecord | None, shown) -> OrderOutcome:
    i = fact.intent
    view = ledger.order(i.intent_id)
    booked = view.booked_e2 if view else 0
    book_id, visible = None, ()  # 没有到达、被拒绝或盘口不可用的意图没有可用深度，仍计入成交率分母
    if result.status == "rejected":
        reason = f"ledger:{result.reason}"
    elif found is None:
        if booked:
            raise ValueError(f"{i.intent_id} 有成交入账，但没有撮合记录")
        reason = "not_arrived"
    else:
        if found.intent != replace(i, count_e2=result.approved_count_e2) or booked > found.filled_e2:
            raise ValueError(f"{i.intent_id} 的撮合记录与账本不符")
        if booked < found.filled_e2:
            reason = "fill_not_booked"
        elif found.result.unfilled_e2:
            reason = found.cause or ("fill_model" if found.unfilled_model_e2 else "insufficient_depth")
        else:
            reason = "reduced" if booked < i.count_e2 else None
        if found.maker_unmodeled:
            visible = None
        elif _tradable(found):
            visible = _levels(found, shown)
            book_id = found.book_evidence_id if visible else None
    return OrderOutcome(i.intent_id, i.market.ticker, i.outcome_side, book_id, i.count_e2, booked, visible, reason)


def _tradable(r: OrderRecord) -> bool:
    """到达时盘口可用且未被拒绝。零成交并当场关闭的，除自成交保护外，原因都在盘口或市场状态。"""
    refused = r.cause not in (None, "self_trade_prevented") and r.closed_at_ns == r.arrived_at_ns
    return r.book_evidence_id is not None and not refused


def _levels(r: OrderRecord, shown) -> tuple[tuple[int, int], ...]:
    book, yes = shown(r.book_evidence_id), r.intent.outcome_side == "yes"
    if book is None or (next(iter(book.bids), None), next(iter(book.asks), None)) != (r.arrival_bid, r.arrival_ask):
        raise ValueError(f"{r.intent.intent_id} 到达时的盘口 {r.book_evidence_id} 查不到或与记录不符")
    side, limit = book.asks if yes else book.bids, r.intent.limit_yes_e4
    return side[: bisect_right(side, 0, key=lambda x: x[0] - limit if yes else limit - x[0])]
