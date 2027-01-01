"""模拟交易所：把交易所线上的事件与到达的请求变成回报，实现 `kqr.replay.api.Venue`。

延迟、排序由回放负责，费用与预留由账本负责，这里都不处理。只有 taker 成交；挂单永远不产生成交。
"""

import heapq
from collections.abc import Callable, Mapping, Sequence
from copy import copy
from dataclasses import asdict, dataclass, field, replace

from kqr.book.types import Book, Level, PublicTrade
from kqr.ledger.types import CancelRequested, Fill, Intent, OrderClosed
from kqr.replay.api import Event, Kind, Report, Submission
from kqr.sim.evidence import Grade
from kqr.sim.taker import Consumed, FillModel, InvalidBook, Match, Order, PriceGrid, check_book, check_grid, match

ORDER_ENVIRONMENTS = ("replay", "paper", "synthetic")
NO_FILL = (0, 0)


@dataclass(frozen=True)
class MarketRules:
    """某一时刻的合约定义中撮合要用的部分。"""

    grid: PriceGrid
    count_step_e2: int
    open_ns: int
    close_ns: int

    def __post_init__(self):
        if not (isinstance(self.grid, PriceGrid) and all(type(v) is int for v in (self.count_step_e2, self.open_ns, self.close_ns))
                and self.count_step_e2 > 0 and self.open_ns < self.close_ns):
            raise ValueError(f"市场规则不合法: {self}")


@dataclass(frozen=True)
class Note:
    """不影响预留的回报正文：受理、挂单、重复、撤单被拒。"""

    intent_id: str
    cause: str | None = None


@dataclass(frozen=True)
class OrderRecord:
    """一张委托的完整经过，供归因与反查。报价为到达时的公开最优价，未扣模拟消耗。"""

    intent: Intent
    arrived_at_ns: int
    grade: Grade
    arrival_bid: Level | None
    arrival_ask: Level | None
    book_evidence_id: str | None
    result: Match
    cause: str | None = None
    """未受理、零成交或提前关闭的原因；仅因深度或成交假设而未成交时为空，见 `result`。"""
    open_e2: int = 0
    maker_unmodeled: bool = False
    """挂单期间行情触及限价或盘口断档：真实交易所可能已成交，此处未计，据此得出的损益不可认证。"""
    closed_reason: str | None = None
    closed_at_ns: int | None = None

    @property
    def filled_e2(self) -> int:
        return self.result.filled_e2

    @property
    def unfilled_depth_e2(self) -> int:
        return self.result.unfilled_depth_e2

    @property
    def unfilled_model_e2(self) -> int:
        return self.result.unfilled_model_e2


@dataclass
class _Market:
    book: Book | None = None
    book_at_ns: int = 0
    evidence_id: str | None = None
    invalid: str | None = "no_book"
    status: Kind = Kind.MARKET_OPEN
    consumed: Consumed = field(default_factory=Consumed)
    resting: dict[str, Intent] = field(default_factory=dict)
    ended: dict[str, tuple[Intent, int]] = field(default_factory=dict)
    """已终结的挂单与最后有效时刻。其后才处理的行情可能发生在此之前。"""
    ended_until_ns: int = -1
    """`ended` 中最晚的有效时刻。能证明更晚的行情不必逐单核对。"""
    floors: dict[str, int] = field(default_factory=dict)
    """各来源最近一条行情真实时刻的下界，没有则无从证明。处理时刻是上界，不能用在这里；不同来源之间先后未知。"""
    due_ns: int | None = None
    """最早一张挂单的终结时刻，按该市场最近一次被调用时查得的规则。"""

    def copy(self) -> "_Market":
        other = copy(self)
        other.consumed, other.resting = self.consumed.copy(), dict(self.resting)
        return other

    def apply(self, event: Event, at_ns: int) -> str | None:
        """返回使全部挂单关闭的原因。"""
        if event.kind is Kind.BOOK:
            self.book, self.book_at_ns, self.evidence_id = event.payload, at_ns, event.evidence_id
            try:
                check_book(self.book.bids, self.book.asks)
                self.consumed.observe(self.book.bids, self.book.asks)
                self.invalid = None
            except InvalidBook as e:
                self.invalid = e.cause
        elif event.kind is Kind.BOOK_INVALID:
            self.invalid = "book_invalid"
        elif event.kind in (Kind.MARKET_OPEN, Kind.MARKET_HALT, Kind.MARKET_CLOSE):
            before, self.status = self.status, event.kind
            if event.kind is Kind.MARKET_CLOSE:
                return "market_closed"
            if event.kind is Kind.MARKET_OPEN and before is Kind.MARKET_HALT:
                return "market_resumed"  # 交易所在恢复交易时撤销全部挂单
        return None

    def touched(self, event: Event) -> list[str]:
        """这一事件后，无法断定未成交的挂单，含终结前可能已遇到该事件的。"""
        orders, earliest = self.resting, self.floors.get(event.stream)
        if earliest is None or earliest <= self.ended_until_ns:
            orders = orders | {i: o for i, (o, last_ns) in self.ended.items() if earliest is None or earliest <= last_ns}
        if self.invalid and event.kind in (Kind.BOOK, Kind.BOOK_INVALID):
            return list(orders)
        if event.kind is Kind.TRADE and isinstance(event.payload, PublicTrade) and not event.payload.is_block_trade:
            low = high = event.payload.yes_price_e4
        elif event.kind is Kind.BOOK:
            low = self.book.asks[0][0] if self.book.asks else None
            high = self.book.bids[0][0] if self.book.bids else None
        else:
            return []
        return [i for i, o in orders.items()
                if (low is not None and low <= o.limit_yes_e4 if o.outcome_side == "yes" else high is not None and high >= o.limit_yes_e4)]

    def barrier(self, side: str) -> int | None:
        prices = [o.limit_yes_e4 for o in self.resting.values() if o.outcome_side != side]
        return (min if side == "yes" else max)(prices) if prices else None


@dataclass(frozen=True)
class _Outcome:
    grade: Grade
    result: Match
    cause: str | None = None
    refused: bool = False


class SimVenue:
    """`rules` 与 `grade` 按 (ticker, 时刻) 查询合约定义与证据等级；没有定义的市场一律拒单。

    `gtc="reject"` 为默认（决策 D-16）。`"rest"` 时余量挂单并占用预留，但不产生成交。
    到期与收盘由调度器按 `next_deadline_ns` 到时调用 `on_time` 处理；在此之前该市场若有别的调用，也会先核对。
    规则只在该市场被调用或到时才查询，所以规则改变须给出 MARKET_RULES 事件，否则提前的收盘会晚被发现。
    """

    def __init__(self, *, data_environment: str, rules: Callable[[str, int], MarketRules | None], grade: Callable[[str, int], Grade],
                 model: FillModel = FillModel(), gtc: str = "reject", max_snapshot_age_ns: int | None = None):
        if gtc not in ("reject", "rest"):
            raise ValueError(f"未知的 GTC 处理方式: {gtc}")
        if max_snapshot_age_ns is not None and not (type(max_snapshot_age_ns) is int and max_snapshot_age_ns >= 0):
            raise ValueError(f"快照龄期须为空或非负整数: {max_snapshot_age_ns!r}")
        if not (isinstance(data_environment, str) and data_environment and isinstance(model, FillModel)):
            raise ValueError("缺少数据环境或成交假设")
        self._env, self._rules, self._grade, self._model = data_environment, rules, grade, model
        self.rule_source = None
        """规则的来源，只由 from_contracts 写入。回放入口从中取变更事件；为空的运行不得收入正式样本。"""
        self._gtc, self._max_age = gtc, max_snapshot_age_ns
        self.config: Mapping = asdict(model) | {
            "gtc": gtc, "max_snapshot_age_ns": max_snapshot_age_ns, "data_environment": data_environment}
        self._markets: dict[str, _Market] = {}
        self._records: dict[str, OrderRecord] = {}
        self._request_of: dict[str, str] = {}
        self._report_count: dict[str, int] = {}
        self._exec_seq: dict[str, int] = {}
        self._now = None
        self._deadlines: list[tuple[int, str]] = []  # 堆；与该市场 due_ns 不符的已失效，遇到再丢弃

    @classmethod
    def from_contracts(cls, source, grade: Callable[[str, int], Grade], **options) -> "SimVenue":
        """规则与降级后的等级都取自 source（`kqr.sim.contracts.ExchangeRules`），并记住它，使撮合与变更事件不会各用一份。"""
        venue = cls(data_environment=source.environment, rules=source.rules, grade=source.graded(grade), **options)
        venue.rule_source = source
        return venue

    # 查询

    def untradable(self, ticker: str, at_ns: int) -> str | None:
        """以目前已应用的事件为准，此刻到达的任何委托都不能成交的原因，可能成交时为空。与成交用同一套判断，不改变状态；委托本身的问题不在此列。"""
        market, rules, grade = self._markets.get(ticker) or _Market(), self._rules_at(ticker, at_ns), self._grade_at(ticker, at_ns)
        if rules is None and self.rule_source is not None:
            return self.rule_source.unusable(ticker, at_ns) or "unknown_market"
        return self._shut(market, rules, at_ns) or ("evidence_below_b" if grade < Grade.B else self._book_problem(market, rules, grade, at_ns))

    def record(self, intent_id: str) -> OrderRecord | None:
        """查单，用于丢失回报后的核对与归因。"""
        return self._records.get(intent_id)

    def records(self) -> tuple[OrderRecord, ...]:
        """全部委托，按到达先后。"""
        return tuple(self._records.values())

    # Venue

    def on_event(self, event: Event, at_ns: int) -> Sequence[Report]:
        self._check_time(at_ns)
        ticker = self._check_event(event)
        market = self._markets.get(ticker) or _Market()
        rules = self._rules_at(ticker, at_ns) if market.resting else None
        self._now, self._markets[ticker] = at_ns, market
        out = self._sweep(market, rules, at_ns)
        cause = market.apply(event, at_ns)
        if cause:
            out += [self._close(i, "cancelled", at_ns, cause) for i in list(market.resting)]
        if event.exchange_at_ns is not None:
            market.floors[event.stream] = event.exchange_at_ns  # 没有来源时间的不早于同源前一条，下界不变
        for intent_id in market.touched(event):
            self._records[intent_id] = replace(self._records[intent_id], maker_unmodeled=True)
            market.ended.pop(intent_id, None)
        self._schedule(ticker, market, rules, at_ns)
        return tuple(out)

    def on_submission(self, submission: Submission, at_ns: int) -> Sequence[Report]:
        ticker, body = self._ticker(submission.entity), submission.body
        self._check(submission, at_ns)
        market = self._markets.get(ticker) or _Market()
        rules, grade = self._terms(submission, market, at_ns)
        self._now, self._markets[ticker] = at_ns, market
        out = self._sweep(market, rules, at_ns)
        if isinstance(body, CancelRequested):
            if body.intent_id in market.resting:
                out.append(self._close(body.intent_id, "cancelled", at_ns, "user"))
            else:
                known = body.intent_id in self._records
                out.append(self._report(submission.request_id, submission.entity, at_ns, "cancel_rejected",
                                        Note(body.intent_id, "already_closed" if known else "unknown_order")))
        elif grade is None:
            # 重复请求。不给终态：否则重发会让账本误释放原委托的预留
            out.append(self._report(submission.request_id, submission.entity, at_ns, "duplicate",
                                    Note(body.intent_id, None if body == self._records[body.intent_id].intent else "content_differs")))
        else:
            out += self._execute(submission, market, rules, grade, at_ns)
        self._schedule(ticker, market, rules, at_ns)
        return tuple(out)

    def next_deadline_ns(self) -> int | None:
        while self._deadlines and self._markets[self._deadlines[0][1]].due_ns != self._deadlines[0][0]:
            heapq.heappop(self._deadlines)
        return self._deadlines[0][0] if self._deadlines else None

    def on_time(self, at_ns: int) -> Sequence[Report]:
        """只处理到时的市场，按代码排列。先查完它们的规则再改状态：一处非法，其他市场也不先终结。"""
        self._check_time(at_ns)
        due = sorted({t for due_ns, t in self._deadlines if due_ns <= at_ns and self._markets[t].due_ns == due_ns})
        waiting = [(t, self._markets[t], self._rules_at(t, at_ns)) for t in due]
        self._now, out = at_ns, []
        for ticker, market, rules in waiting:
            out += self._sweep(market, rules, at_ns)
            self._schedule(ticker, market, rules, at_ns)
        return tuple(out)

    def preview(self, submission: Submission, events: Sequence[Event], at_ns: int) -> Sequence[tuple[int, ...]]:
        """分数为（成交数量, −YES 轴成本）；做多 NO 时价越高越有利，成本取负。核对与提交相同，但不推进时钟。"""
        self._check(submission, at_ns)
        for event in events:
            self._check_event(event)
        body = submission.body
        market = (self._markets.get(self._ticker(submission.entity)) or _Market()).copy()
        rules, grade = self._terms(submission, market, at_ns)
        if grade is None:
            return (NO_FILL,) * (len(events) + 1)
        for intent_id, _ in self._due(market, rules, at_ns):
            del market.resting[intent_id]
        scores = [self._score(body, market, rules, grade, at_ns)]
        for event in events:
            if event.entity == submission.entity:
                if market.apply(event, at_ns):
                    market.resting.clear()
                scores.append(self._score(body, market, rules, grade, at_ns))
            else:
                scores.append(scores[-1])
        return tuple(scores)

    # 内部

    def _ticker(self, entity: tuple[str, ...]) -> str:
        if len(entity) != 2 or entity[0] != self._env:
            raise ValueError(f"实体不属于本次运行的数据环境: {entity}")
        return entity[1]

    def _check(self, submission: Submission, at_ns: int) -> None:
        """接入错误直接报错，不改变任何状态；市场规则导致的拒单另给回报。"""
        self._check_time(at_ns)
        body, ticker = submission.body, self._ticker(submission.entity)
        if not isinstance(body, (Intent, CancelRequested)):
            raise ValueError(f"不支持的请求: {type(body).__name__}")
        if body.environment not in ORDER_ENVIRONMENTS:
            raise ValueError(f"模拟交易所不接受 {body.environment} 环境的请求")
        known = self._records.get(body.intent_id)
        if isinstance(body, Intent) and body.market.ticker != ticker or known and known.intent.market.ticker != ticker:
            raise ValueError("请求的市场与委托不一致")
        if known and known.intent.environment != body.environment:
            raise ValueError(f"请求的账户环境 {body.environment} 与原委托的环境 {known.intent.environment} 不一致")
        if isinstance(body, Intent) and at_ns < body.decided_at_ns:
            raise ValueError(f"委托在决策之前到达: {at_ns} < {body.decided_at_ns}")

    def _check_time(self, at_ns: int) -> None:
        if type(at_ns) is not int:
            raise ValueError(f"时刻须为整数: {at_ns!r}")
        if self._now is not None and at_ns < self._now:
            raise ValueError(f"时间倒退: {at_ns} < {self._now}")

    def _check_event(self, event: Event) -> str:
        if event.kind is Kind.BOOK and not isinstance(event.payload, Book):
            raise ValueError("BOOK 事件须携带完整盘口")
        return self._ticker(event.entity)

    def _terms(self, submission: Submission, market: _Market, at_ns: int) -> tuple[MarketRules | None, Grade | None]:
        """撮合所需的规则与等级。撤单与重复请求不撮合：等级为空，规则只在有挂单待核对到期时查询。"""
        ticker, body = self._ticker(submission.entity), submission.body
        if isinstance(body, Intent) and body.intent_id not in self._records:
            return self._rules_at(ticker, at_ns), self._grade_at(ticker, at_ns)
        return self._rules_at(ticker, at_ns) if market.resting else None, None

    def _rules_at(self, ticker: str, at_ns: int) -> MarketRules | None:
        rules = self._rules(ticker, at_ns)
        if rules is not None and not isinstance(rules, MarketRules):
            raise ValueError(f"市场规则类型不合法: {rules!r}")
        return rules

    def _grade_at(self, ticker: str, at_ns: int) -> Grade:
        grade = self._grade(ticker, at_ns)
        if not isinstance(grade, Grade):
            raise ValueError(f"证据等级类型不合法: {grade!r}")
        return grade

    def _schedule(self, ticker: str, market: _Market, rules: MarketRules | None, at_ns: int) -> None:
        """有挂单时 rules 必已查得：挂上时、此后每次调用时都查过。"""
        due_ns = None
        if market.resting:
            due_ns = min(rules.close_ns if rules else at_ns, min(o.valid_until_ns for o in market.resting.values()) + 1)
        if due_ns != market.due_ns:
            market.due_ns = due_ns
            if due_ns is not None:
                heapq.heappush(self._deadlines, (due_ns, ticker))
                if len(self._deadlines) > 2 * len(self._markets) + 16:  # 过期项过半才重建，均摊为常数
                    self._deadlines = [(m.due_ns, t) for t, m in self._markets.items() if m.due_ns is not None]
                    heapq.heapify(self._deadlines)

    @staticmethod
    def _due(market: _Market, rules: MarketRules | None, at_ns: int) -> list[tuple[str, str]]:
        close_ns = rules.close_ns if rules else at_ns
        return [(i, "market_closed" if close_ns <= o.valid_until_ns else "expired")
                for i, o in market.resting.items() if at_ns >= close_ns or at_ns > o.valid_until_ns]

    def _sweep(self, market: _Market, rules: MarketRules | None, at_ns: int) -> list[Report]:
        close_ns = rules.close_ns if rules else at_ns
        return [self._close(i, "expired" if cause == "expired" else "cancelled", at_ns, cause,
                            last_ns=min(close_ns - 1, market.resting[i].valid_until_ns))
                for i, cause in self._due(market, rules, at_ns)]

    def _evaluate(self, intent: Intent, market: _Market, rules: MarketRules | None, grade: Grade, at_ns: int) -> _Outcome:
        nothing = Match((), 0, intent.count_e2)
        refusal = self._shut(market, rules, at_ns) or (
            "expired" if at_ns > intent.valid_until_ns
            else "invalid_price" if not rules.grid.contains(intent.limit_yes_e4)
            else "invalid_count" if intent.count_e2 % rules.count_step_e2
            else "gtc_disabled" if intent.tif == "gtc" and self._gtc == "reject"
            else "evidence_below_b" if grade < Grade.B
            else None)
        if refusal:
            return _Outcome(grade, nothing, refusal, refused=True)
        if problem := self._book_problem(market, rules, grade, at_ns):
            return _Outcome(grade, nothing, problem)
        order = Order(intent.outcome_side, intent.limit_yes_e4, intent.count_e2, intent.tif)
        barrier = market.barrier(order.side)
        result = match(order, market.book.bids, market.book.asks, market.consumed, rules.grid, rules.count_step_e2, self._model, barrier)
        crosses = barrier is not None and (barrier <= order.limit_yes_e4 if order.side == "yes" else barrier >= order.limit_yes_e4)
        return _Outcome(grade, result, "self_trade_prevented" if crosses and result.unfilled_e2 else None)

    @staticmethod
    def _shut(market: _Market, rules: MarketRules | None, at_ns: int) -> str | None:
        """市场此刻不接受任何委托的原因。"""
        return ("unknown_market" if rules is None
                else "market_closed" if market.status is Kind.MARKET_CLOSE or at_ns >= rules.close_ns
                else "market_not_open" if at_ns < rules.open_ns
                else "market_halted" if market.status is Kind.MARKET_HALT
                else None)

    def _book_problem(self, market: _Market, rules: MarketRules, grade: Grade, at_ns: int) -> str | None:
        """整份盘口不可用于撮合的原因，与委托无关。每次按当时的网格重判，只有规则改变时也不会沿用旧结论。"""
        if market.invalid:
            return market.invalid
        if grade is Grade.B and self._max_age is not None and at_ns - market.book_at_ns > self._max_age:
            return "book_stale"
        try:
            check_grid(market.book.bids, market.book.asks, rules.grid)
        except InvalidBook as e:
            return e.cause
        return None

    def _score(self, intent: Intent, market: _Market, rules: MarketRules | None, grade: Grade, at_ns: int) -> tuple[int, int]:
        takes = self._evaluate(intent, market, rules, grade, at_ns).result.takes
        value = sum(t.yes_price_e4 * t.count_e2 for t in takes)
        return sum(t.count_e2 for t in takes), -value if intent.outcome_side == "yes" else value

    def _execute(self, submission: Submission, market: _Market, rules: MarketRules | None, grade: Grade, at_ns: int) -> list[Report]:
        intent, request = submission.body, submission.request_id
        outcome = self._evaluate(intent, market, rules, grade, at_ns)
        result, book = outcome.result, None if market.invalid else market.book
        self._request_of[intent.intent_id] = request
        self._records[intent.intent_id] = OrderRecord(
            intent, at_ns, outcome.grade, book.bids[0] if book and book.bids else None, book.asks[0] if book and book.asks else None,
            market.evidence_id if book else None, result, outcome.cause)
        if outcome.refused:
            reason = "expired" if outcome.cause == "expired" else "rejected"
            return [self._close(intent.intent_id, reason, at_ns, outcome.cause, "rejected")]
        out = [self._report(request, submission.entity, at_ns, "accepted", Note(intent.intent_id))]
        market.consumed.record(intent.outcome_side, result, intent.intent_id)
        for t in result.takes:
            seq = self._exec_seq[intent.market.ticker] = self._exec_seq.get(intent.market.ticker, 0) + 1
            fill_id = self._next_id(request)
            out.append(Report(fill_id, request, submission.entity, at_ns, "fill", Fill(
                intent.environment, fill_id, intent.intent_id, intent.market.ticker, intent.outcome_side, t.yes_price_e4,
                t.count_e2, "taker", at_ns, seq, market.evidence_id, intent.subaccount)))
        if not result.unfilled_e2:
            reason = "filled"
        elif intent.tif == "gtc" and outcome.cause is None:
            market.resting[intent.intent_id] = intent
            self._records[intent.intent_id] = replace(self._records[intent.intent_id], open_e2=result.unfilled_e2)
            return [*out, self._report(request, submission.entity, at_ns, "rested", Note(intent.intent_id))]
        else:
            reason = {"ioc": "ioc_remainder", "fok": "fok_unfilled", "gtc": "cancelled"}[intent.tif]
        return [*out, self._close(intent.intent_id, reason, at_ns, outcome.cause)]

    def _close(self, intent_id: str, reason: str, at_ns: int, cause: str | None, kind: str = "closed",
               last_ns: int | None = None) -> Report:
        record = self._records[intent_id]
        ticker = record.intent.market.ticker
        market = self._markets[ticker]
        if market.resting.pop(intent_id, None):
            last_ns = at_ns if last_ns is None else last_ns
            market.ended[intent_id] = record.intent, last_ns
            market.ended_until_ns = max(market.ended_until_ns, last_ns)
        self._records[intent_id] = replace(record, cause=cause, open_e2=0, closed_reason=reason, closed_at_ns=at_ns)
        report_id = self._next_id(self._request_of[intent_id])
        return Report(report_id, self._request_of[intent_id], (self._env, ticker), at_ns, kind,
                      OrderClosed(record.intent.environment, intent_id, record.filled_e2, reason, report_id))

    def _report(self, request: str, entity: tuple[str, ...], at_ns: int, kind: str, body: Note) -> Report:
        return Report(self._next_id(request), request, entity, at_ns, kind, body)

    def _next_id(self, request: str) -> str:
        n = self._report_count[request] = self._report_count.get(request, 0) + 1
        return f"{request}:{n}"
