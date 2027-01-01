"""回放测试用的替身：最小的盘口撮合与现金账户。正式实现由撮合与账户模块提供，这里只求行为可手算。"""

from dataclasses import dataclass, field

from kqr.book.types import Book
from kqr.core.visibility import Fact, FactTable
from kqr.replay.api import Event, GateResult, Kind, Report, Submission, Tier

MS = 1_000_000
ENV = "synthetic"
MARKET = (ENV, "KXSYN-A")


def book(*asks, bids=((4000, 1000),)):
    return Book(tuple(bids), tuple(asks), 0, 0, None, "s", "lane")


def ev(seq, ms, payload=None, *, kind=None, seen=None, stream="ws", entity=MARKET, precision=MS, tier=Tier.V1, **kw):
    """ms 为来源时间；seen 为可见时刻，默认晚 50 毫秒。"""
    at = None if ms is None else ms * MS
    seen = (None if tier is Tier.V3 else at + 50 * MS) if seen is None else seen * MS
    kind = kind or (Kind.BOOK if payload is not None else Kind.BOOK_INVALID)
    return Event(stream, seq, kind, entity, at, precision, seen, tier, f"{stream}:{seq}", payload, **kw)


def visible_books(events):
    return FactTable(
        Fact((e.entity[0], "book", e.entity[1]), (e.source_seq,), e.payload, e.evidence_id, e.available_at_ns, str(e.tier), e.available_at_ns)
        for e in events
        if e.kind is Kind.BOOK and e.available_at_ns is not None
    )


class StubRules:
    """替身撮合不查规则，只声明覆盖哪些市场，没有变更事件。"""

    environment, edge, contracts, changes_sha256 = ENV, "late", None, "0" * 64

    def __init__(self, *tickers):
        self.tickers = tickers

    def events(self):
        return []


@dataclass
class StubVenue:
    """买 YES，IOC，不计自身消耗。"""

    books: dict = field(default_factory=dict)
    calls: list = field(default_factory=list)
    config: dict = field(default_factory=dict)
    rule_source: object = field(default_factory=lambda: StubRules("SYN-M1", "SYN-M2", "SYN-NEVER", "KXSYN-A"))

    def untradable(self, ticker, at_ns):
        return None

    def _match(self, b, body):
        left, cost = body["count_e2"], 0
        for price, size in b.asks if b else ():
            if price > body["limit_e4"] or not left:
                break
            take = min(left, size)
            left, cost = left - take, cost + take * price
        return body["count_e2"] - left, cost

    def on_event(self, event, at_ns):
        self.calls.append((at_ns, event.evidence_id))
        self.books[event.entity] = event.payload if event.kind is Kind.BOOK else None
        return ()

    def on_submission(self, s, at_ns):
        self.calls.append((at_ns, s.request_id))
        filled, cost = self._match(self.books.get(s.entity), s.body)
        return (Report(f"{s.request_id}/1", s.request_id, s.entity, at_ns, "fill" if filled else "canceled", {"count_e2": filled, "cost_e6": cost}),)

    def next_deadline_ns(self):
        return None

    def on_time(self, at_ns):
        return ()

    def preview(self, s, events, at_ns):
        states = [self.books.get(s.entity), *(e.payload if e.kind is Kind.BOOK else None for e in events)]
        return [(n, -c) for n, c in (self._match(b, s.body) for b in states)]


@dataclass
class StubAccount:
    cash_e6: int = 10_000_000
    log: list = field(default_factory=list)

    def __post_init__(self):
        self.config = {"initial_cash_e6": self.cash_e6}

    def view(self, now_ns):
        return self.cash_e6

    def on_intents(self, intents, now_ns):
        self.log.append((now_ns, "intents", tuple(i["intent_id"] for i in intents)))
        return GateResult(tuple(Submission(i["intent_id"], (ENV, i["ticker"]), i) for i in intents))

    def on_report(self, report, now_ns):
        self.log.append((now_ns, report.kind, report.report_id))
        self.cash_e6 -= report.body["cost_e6"]

    def on_account_event(self, event, now_ns):
        self.log.append((now_ns, str(event.kind), event.evidence_id))


def buy(intent_id="i1", limit=6000, count=100, ticker=MARKET[1]):
    return {"environment": ENV, "intent_id": intent_id, "ticker": ticker, "limit_e4": limit, "count_e2": count}
