"""账本：唯一记账入口。

做法：每个市场保存已接受的事实，成交按交易所先后排成一列，持仓、费用与入账明细都由这一列推出。
新成交排在末尾时只推进一步；排在中间时重算该市场，凡结果有变的成交先冲销再补记，旧分录不改。
因此最终账只取决于被接受的事实，与它们的到达次序和重复无关。
"""

from collections import defaultdict, deque
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from math import ceil

from ..core.canonical import digest
from .fees import FeeUnknown, charge, covers_window, model_fee, rate
from .types import (
    ENVIRONMENTS, ONE_E4, CancelRequested, CashMove, CloseCorrected, Determination, Fill, FillBooking, FillPosting, Intent, LedgerEntry,
    OrderClosed, Reserve, Reviewed, SettlementPaid, Statement, encode, own_price_e4,
)

PRECISIONS_E6 = (100, 10_000)  # 直接会员、非直接会员


class BookFailed(RuntimeError):
    """恒等式不成立。该次运行作废，不再接受事实，也不给出收益。"""


@dataclass(frozen=True)
class Result:
    status: str  # applied | duplicate | rejected | quarantined
    reason: str | None = None
    approved_count_e2: int = 0
    entries: tuple[LedgerEntry, ...] = ()


@dataclass(frozen=True)
class Incident:
    incident_id: str
    code: str
    detail: str
    at_ns: int


@dataclass(frozen=True)
class Shard:
    available_e6: int
    reserved_e6: int


@dataclass(frozen=True)
class OrderView:
    intent_id: str
    approved_e2: int
    booked_e2: int
    reserved_e6: int
    cancel_requested: bool
    final_e2: int | None  # 对方声明的累计成交；空表示尚无终态
    fill_ids: frozenset[str]


class _Order:
    def __init__(self, request: Reserve, approved: int, seq: int = 0):
        self.seq = seq  # 提交次序，决定平仓额度的分配
        intent = request.intent
        self.intent, self.approved = intent, approved
        roles = ("taker", "maker") if intent.tif == "gtc" else ("taker",)
        self.fees = request.fees
        self.rate = max((rate(t, r) for t in request.fees for r in roles), default=Fraction(0))
        self.own_limit = own_price_e4(intent.outcome_side, intent.limit_yes_e4)
        self.reserved, self.booked, self.final, self.cancel_requested = 0, 0, None, False
        self.revision = 0  # 终态更正的修订号
        self.fill_ids: set[str] = set()

    @property
    def total(self) -> int:
        return self.approved if self.final is None else self.final

    @property
    def remaining(self) -> int:
        return max(self.total - self.booked, 0)


class _Fold:
    """把一列成交推进到底后的状态。"""

    def __init__(self):
        self.lots: deque[list[int]] = deque()  # [自己的成本价 e4, 数量 e2]，先进先出
        self.position = 0  # YES 为正
        self.per_order = defaultdict(lambda: (0, Fraction(0)))  # 累积器；已收费用高出模型的部分
        self.paid = {"yes": 0, "no": 0}
        self.count = {"yes": 0, "no": 0}
        self.net_fees = 0

    def step(self, booking: FillBooking, precision: int) -> tuple[FillPosting, tuple]:
        f = booking.fill
        own, sign = own_price_e4(f.outcome_side, f.yes_price_e4), 1 if f.outcome_side == "yes" else -1
        closing = min(f.count_e2, max(-sign * self.position, 0))
        opening, relieved, left = f.count_e2 - closing, 0, closing
        while left:
            lot = self.lots[0]
            used = min(left, lot[1])
            relieved, left, lot[1] = relieved + used * lot[0], left - used, lot[1] - used
            if not lot[1]:
                self.lots.popleft()
        if opening:
            self.lots.append([own, opening])
        proceeds, cost = closing * (ONE_E4 - own), opening * own
        acc, excess = self.per_order[f.intent_id]
        fee = charge(booking.fee, f.role, f.yes_price_e4, f.count_e2, proceeds - cost, acc, precision)
        self.per_order[f.intent_id] = fee.accumulator_e6, excess + fee.trade_fee_e6 - fee.model_fee_e6
        self.position += sign * f.count_e2
        self.paid[f.outcome_side] += own * f.count_e2
        self.count[f.outcome_side] += f.count_e2
        self.net_fees += fee.net_fee_e6
        posting = FillPosting(
            f.fill_id, f.intent_id, f.ticker, "-", closing, opening, fee.trade_fee_e6, fee.rounding_e6, fee.rebate_e6,
            fee.cash_e6, proceeds - relieved, booking.fee.fee_version_id,
        )
        # 开仓与转出的成本分列两腿：平一半开一半且费用为零时，合并后会一腿不剩
        return posting, (
            ("position_cost", cost), ("position_cost", -relieved), ("fees", fee.net_fee_e6),
            ("realized_pnl", relieved - proceeds), ("cash_available", fee.cash_e6),
        )

    @property
    def cost(self) -> int:
        return sum(p * c for p, c in self.lots)

    @property
    def cash_e6(self) -> int:
        """不看逐笔入账的另一种算法：两边各付全价，配成一对得 1 美元，再减净费用。"""
        return min(self.count.values()) * ONE_E4 - sum(self.paid.values()) - self.net_fees


class _Outcome:
    """某市场的结果与到账，可以早于或完全没有本人的交易。"""

    def __init__(self):
        self.known: dict[int, Determination] = {}
        self.paid: dict[int, SettlementPaid] = {}


class _Market:
    def __init__(self, ref, outcome: _Outcome):
        self.ref = ref
        self.known, self.paid = outcome.known, outcome.paid
        self.fills: list[FillBooking] = []
        self.fold = _Fold()
        self.orders: list[_Order] = []  # 尚有余量的订单，按提交次序
        self.booked: dict[str, tuple[FillPosting, tuple]] = {}
        self.settled: tuple[str, str, tuple] | None = None  # 分录号、结算标识、金额

    @property
    def paid_revision(self) -> int | None:
        return max(self.known.keys() & self.paid.keys(), default=None)

    def value_of(self, revision: int, position: int | None = None) -> int:
        """持仓按该版结果应得的金额，未对齐精度。"""
        v, position = self.known[revision].yes_value_e4, self.fold.position if position is None else position
        return abs(position) * (v if position > 0 else ONE_E4 - v)

    def reserves(self, precision: int, extra: _Order | None = None) -> dict[str, int]:
        """每张未了结订单应占用的现金。

        各式都满足：占用加该单已造成的现金流出，随成交单调不增，且结算到账时的增加不超过结算款。
        所以预留时够用，此后任何到达次序都不会透支。推导见 docs/replay-and-ledger.md 第 5 节。
        """
        live = [o for o in (*self.orders, *([extra] if extra else [])) if o.remaining]
        position, revision, out = self.fold.position, self.paid_revision, {}

        def paid_out(p: int) -> int:
            return 0 if revision is None else self.value_of(revision, p) // precision * precision

        closable = {"yes": max(-position, 0), "no": max(position, 0)}
        for n, o in enumerate(live):
            side = o.intent.outcome_side
            closing = min(o.remaining, closable[side])
            closable[side] -= closing
            opening = o.remaining - closing
            acc, excess = self.fold.per_order.get(o.intent.intent_id, (0, Fraction(0)))
            if revision is None:
                worst = opening * o.own_limit + model_fee(o.rate, o.intent.limit_yes_e4, opening)
            else:
                # 已到账：迟到成交付出限价与费用，换得自己这边的结算值，开仓平仓相同
                v = self.known[revision].yes_value_e4
                gain = v if side == "yes" else ONE_E4 - v
                worst = max(o.remaining * (o.own_limit - gain) + model_fee(o.rate, o.intent.limit_yes_e4, o.remaining), 0)
            spare = (o.total // o.intent.market.count_step_e2 + 1) * precision
            if not n and revision is not None:
                spare -= self.value_of(revision) - paid_out(position)  # 结算对齐已少收的部分
            hold = ceil(worst + spare - acc - excess)
            if len(live) == 1 and not opening:
                # 唯一订单且只会平仓：成交本身不净流出，最多退回这部分持仓已到账的结算款
                left = position - o.remaining if position > 0 else position + o.remaining
                hold = min(hold, paid_out(position) - paid_out(left))
            out[o.intent.intent_id] = hold
        return out

    def opening_of(self, order: _Order) -> int:
        side, position = order.intent.outcome_side, self.fold.position
        closable = max(-position if side == "yes" else position, 0)
        return max(order.remaining - max(closable - sum(o.remaining for o in self.orders if o.intent.outcome_side == side), 0), 0)


def _order_key(b: FillBooking):
    # 末位只为结果确定，不代表真实先后；同刻同序的情况列入认证问题
    return b.fill.exec_at_ns, b.fill.exec_seq, b.fill.fill_id


def _rates_of(terms) -> tuple:
    return Fraction(terms.taker_rate), None if terms.maker_rate is None else Fraction(terms.maker_rate)


def _content(fact) -> str:
    """同一事实可由不同传输送达，比较时不看证据号。费率是本方查得的，不属于成交内容。"""
    row = encode(fact)
    row = row["fill"] if isinstance(fact, FillBooking) else row
    row.pop("evidence_id")
    return digest(row)


def _identity(fact) -> tuple[str, str]:
    match fact:
        case Reserve():
            key = fact.intent.intent_id
        case FillBooking():
            key = fact.fill.fill_id
        case CancelRequested() | OrderClosed():
            key = fact.intent_id
        case CloseCorrected():
            key = f"{fact.intent_id}#{fact.revision}"
        case Determination() | SettlementPaid():
            key = f"{fact.ticker}#{fact.revision}"
        case CashMove():
            key = fact.move_id
        case Statement():
            key = fact.statement_id
        case Reviewed():
            key = fact.review_id
        case _:
            raise ValueError(f"不是账本事实: {type(fact).__name__}")
    return type(fact).__name__, key


class _Isolate(Exception):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(code)
        self.code, self.detail = code, detail


class Book:
    """一个环境、主子账户、按分片分户的账本。只在内存中；持久化见 store.py。"""

    def __init__(self, environment: str, precision_e6: int, precision_verified: bool):
        if type(environment) is not str or environment not in ENVIRONMENTS:
            raise ValueError(f"环境未指明: {environment!r}")
        if type(precision_e6) is not int or precision_e6 not in PRECISIONS_E6:
            raise ValueError(f"账户精度不合法: {precision_e6!r}")
        if type(precision_verified) is not bool:
            raise ValueError(f"精度是否已核实须为布尔值: {precision_verified!r}")
        self.environment, self.precision, self.precision_verified = environment, precision_e6, precision_verified
        self.entries: list[LedgerEntry] = []
        self.failed: str | None = None
        self.last_at_ns = 0
        self._balances: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._expected: dict[int, int] = defaultdict(int)  # 由事实另算的应有总现金
        self._markets: dict[str, _Market] = {}
        self._outcomes: dict[str, _Outcome] = defaultdict(_Outcome)
        self._orders: dict[str, _Order] = {}
        self._seen: dict[tuple[str, str], tuple[str, Result]] = {}
        self._incidents: dict[str, Incident] = {}
        self._reviewed: set[str] = set()
        self._scenario: set[str] = set()
        self._rates: dict[str, tuple] = {}  # 费率版本号 → 首次所见的费率

    # 写入

    def apply(self, fact, at_ns: int) -> Result:
        """记入一条事实。`at_ns` 是送达账本的时刻，不得倒退。"""
        self._usable()
        identity = _identity(fact)
        env = {Reserve: lambda: fact.intent, FillBooking: lambda: fact.fill}.get(type(fact), lambda: fact)().environment
        if env != self.environment:
            raise ValueError(f"环境不符: {env} 不能记入 {self.environment}")
        if type(at_ns) is not int or at_ns < self.last_at_ns:
            raise ValueError(f"送达时刻倒退: {at_ns} < {self.last_at_ns}")
        if isinstance(fact, CashMove) and fact.amount_e6 % self.precision:
            raise ValueError(f"金额 {fact.amount_e6} 不在账户精度 {self.precision} 上")
        content = _content(fact)
        if (seen := self._seen.get(identity)) and seen[0] == content:
            return replace(seen[1], status="duplicate", entries=())
        start = len(self.entries)
        try:
            if seen:
                raise _Isolate("conflicting_repeat", f"{identity[0]} {identity[1]} 同标识不同内容")
            result = getattr(self, "_on_" + type(fact).__name__)(fact, at_ns)
        except _Isolate as e:
            if not self._report(e.code, f"{identity[0]}:{identity[1]}", content, e.detail, at_ns):
                return Result("duplicate", e.code)
            self.last_at_ns = at_ns
            return Result("quarantined", e.code)
        except BookFailed as e:
            self.failed = str(e)
            raise
        self.last_at_ns = at_ns
        result = replace(result, entries=tuple(self.entries[start:]))
        self._seen[identity] = content, result
        return result

    def _report(self, code: str, subject: str, content: str, detail: str, at_ns: int) -> bool:
        incident_id = f"{code}:{subject}:{content[:12]}"
        if incident_id in self._incidents:
            return False
        self._incidents[incident_id] = Incident(incident_id, code, detail, at_ns)
        return True

    def _on_CashMove(self, m: CashMove, at: int) -> Result:
        self._post(m.move_type, m.move_id, m.evidence_id, m.exchange_index, at, (("cash_available", m.amount_e6), (m.move_type, -m.amount_e6)))
        self._expected[m.exchange_index] += m.amount_e6
        self._check(m.exchange_index)
        return Result("applied")

    def _on_Reserve(self, r: Reserve, at: int) -> Result:
        i, ref = r.intent, r.intent.market
        market = self._markets.get(ref.ticker) or _Market(ref, self._outcomes[ref.ticker])
        if i.subaccount:
            return Result("rejected", "unsupported_subaccount")
        if ref.payout_model != "binary_1usd":
            return Result("rejected", "unsupported_payout")
        if market.ref.exchange_index != ref.exchange_index:
            return Result("rejected", "market_changed_shard")
        if market.known:
            return Result("rejected", "market_determined")
        if not i.decided_at_ns <= at <= i.valid_until_ns:
            return Result("rejected", "outside_validity")
        try:
            if not covers_window(r.fees, i.decided_at_ns, i.valid_until_ns):
                return Result("rejected", "unknown_fee")
            order = _Order(r, i.count_e2, len(self._orders))
        except FeeUnknown:
            return Result("rejected", "unknown_fee")
        self._same_rates(r.fees)
        if self.blocked and market.opening_of(order):
            return Result("rejected", "blocked")
        free = self.shard(ref.exchange_index).available_e6
        if self._extra(market, order) > free:
            low, high = 0, i.count_e2 // ref.count_step_e2 if r.allow_reduce else 1
            while high - low > 1:
                order.approved = (low + high) // 2 * ref.count_step_e2
                low, high = ((low + high) // 2, high) if self._extra(market, order) <= free else (low, (low + high) // 2)
            if not low:
                return Result("rejected", "insufficient_shard_cash")
            order.approved = low * ref.count_step_e2
        self._markets[ref.ticker] = market
        self._orders[i.intent_id] = order
        market.orders.append(order)
        self._remember(r.fees)
        self._commit(market, at, r.evidence_id)
        return Result("applied", None if order.approved == i.count_e2 else "reduced", order.approved)

    def _on_CancelRequested(self, c: CancelRequested, at: int) -> Result:
        self._order_of(c.intent_id).cancel_requested = True
        return Result("applied")

    def _on_FillBooking(self, b: FillBooking, at: int) -> Result:
        f = b.fill
        if f.subaccount:
            raise _Isolate("unsupported_subaccount", f.fill_id)
        o = self._order_of(f.intent_id)
        i = o.intent
        if (f.ticker, f.outcome_side) != (i.market.ticker, i.outcome_side) or f.count_e2 % i.market.count_step_e2 or f.role == "maker" and i.tif != "gtc":
            raise _Isolate("order_mismatch", f.fill_id)
        if own_price_e4(f.outcome_side, f.yes_price_e4) > o.own_limit:
            raise _Isolate("worse_than_limit", f.fill_id)
        if f.count_e2 > o.remaining:
            raise _Isolate("overfill", f"{f.fill_id}: {o.booked} + {f.count_e2} > {o.total}")
        try:
            if b.fee is None or not b.fee.covers(f.exec_at_ns):
                raise FeeUnknown
            above = rate(b.fee, f.role) > o.rate
        except FeeUnknown:
            raise _Isolate("unknown_fee", f.fill_id) from None
        self._same_rates((b.fee,))
        # 以下情况钱已经动了，必须入账，同时报告下单时的前提不成立
        planned = next((t.fee_version_id for t in o.fees if t.covers(f.exec_at_ns)), None)
        for code, wrong in (
            ("fee_above_reserved", above),
            ("fee_version_changed", not above and planned not in (None, b.fee.fee_version_id)),
            ("filled_before_decision", f.exec_at_ns < i.decided_at_ns),
            ("filled_after_validity", f.exec_at_ns > i.valid_until_ns),
        ):
            if wrong:
                self._report(code, f"Fill:{f.fill_id}", _content(b), f"{f.intent_id} {b.fee.fee_version_id}", at)
        self._remember((b.fee,))
        market = self._markets[f.ticker]
        o.booked += f.count_e2
        o.fill_ids.add(f.fill_id)
        self._insert(market, b, at)
        return Result("applied")

    def _on_OrderClosed(self, c: OrderClosed, at: int) -> Result:
        o = self._order_of(c.intent_id)
        n = c.filled_count_e2
        if c.reason == "filled" and n != o.approved or c.reason in ("rejected", "fok_unfilled") and n:
            raise _Isolate("closed_count_invalid", f"{c.intent_id}: {c.reason} {n} / {o.approved}")
        return self._finish(o, c, at)

    def _on_CloseCorrected(self, c: CloseCorrected, at: int) -> Result:
        o = self._order_of(c.intent_id)
        if o.final is None:
            raise _Isolate("order_not_final", c.intent_id)
        if c.revision < o.revision:
            return Result("applied", "superseded")
        result = self._finish(o, c, at)
        o.revision = c.revision
        return result

    def _finish(self, o: _Order, c, at: int) -> Result:
        n = c.filled_count_e2
        if n < o.booked:
            raise _Isolate("closed_below_booked", f"{c.intent_id}: {n} < {o.booked}")
        if n > o.approved or n % o.intent.market.count_step_e2 or o.intent.tif == "fok" and n not in (0, o.approved):
            raise _Isolate("closed_count_invalid", f"{c.intent_id}: {n} / {o.approved}")
        o.final = n
        market = self._markets[o.intent.market.ticker]
        if o not in market.orders:
            market.orders = sorted([*market.orders, o], key=lambda x: x.seq)  # 曾因到齐移出，上调后重新占用
        self._commit(market, at, c.evidence_id)
        return Result("applied")

    def _on_Determination(self, d: Determination, at: int) -> Result:
        self._outcomes[d.ticker].known[d.revision] = d
        return self._outcome_changed(d, at)

    def _on_SettlementPaid(self, p: SettlementPaid, at: int) -> Result:
        self._outcomes[p.ticker].paid[p.revision] = p
        return self._outcome_changed(p, at)

    def _outcome_changed(self, fact, at: int) -> Result:
        if fact.ticker in self._markets:
            self._commit(self._markets[fact.ticker], at, fact.evidence_id)
        return Result("applied")

    def _on_Statement(self, s: Statement, at: int) -> Result:
        have = self.cash_totals().get(s.exchange_index, 0)
        mine = {t: n for t, n in self.positions().items() if self._markets[t].ref.exchange_index == s.exchange_index}
        theirs = {t: n for t, n in s.positions if n}
        wrong = [f"现金 {have} / {s.cash_total_e6}"] if have != s.cash_total_e6 else []
        wrong += [f"{t} {mine.get(t, 0)} / {theirs.get(t, 0)}" for t in sorted(mine.keys() | theirs.keys()) if mine.get(t) != theirs.get(t)]
        if wrong:
            raise _Isolate("statement_mismatch", "；".join(wrong))
        return Result("applied")

    def _on_Reviewed(self, r: Reviewed, at: int) -> Result:
        if r.incident_id not in self._incidents:
            return Result("rejected", "unknown_incident")
        self._reviewed.add(r.incident_id)
        return Result("applied")

    def _order_of(self, intent_id: str) -> _Order:
        if intent_id not in self._orders:
            raise _Isolate("unknown_order", intent_id)
        return self._orders[intent_id]

    def _same_rates(self, terms) -> None:
        """同一版本号只能有一种费率。历史记录与本批各段一并核对，不写入。"""
        seen: dict[str, tuple] = {}
        for t in terms:
            kept = self._rates.get(t.fee_version_id) or seen.setdefault(t.fee_version_id, _rates_of(t))
            if kept != _rates_of(t):
                raise _Isolate("fee_version_conflict", f"{t.fee_version_id}: {kept} / {_rates_of(t)}")

    def _remember(self, terms) -> None:
        self._rates |= {t.fee_version_id: _rates_of(t) for t in terms}
        self._scenario |= {t.fee_version_id for t in terms if t.status != "verified"}

    def _extra(self, market: _Market, order: _Order) -> int:
        """接受该单后，本市场总占用会增加多少，含同侧其他订单因此要补的缓冲。"""
        return sum(market.reserves(self.precision, order).values()) - sum(o.reserved for o in market.orders)

    def _insert(self, m: _Market, b: FillBooking, at: int) -> None:
        old_cash = m.fold.cash_e6
        undo, redo = [], []
        if not m.fills or _order_key(b) > _order_key(m.fills[-1]):
            m.fills.append(b)
            redo.append((b, *m.fold.step(b, self.precision)))
        else:
            m.fills.append(b)
            m.fills.sort(key=_order_key)
            m.fold = _Fold()
            for x in m.fills:
                posting, legs = m.fold.step(x, self.precision)
                had = m.booked.get(x.fill.fill_id)
                if had and replace(had[0], entry_id="-") == posting:
                    continue
                if had:
                    undo.append((x.fill.fill_id, had[0].entry_id, had[1]))
                redo.append((x, posting, legs))
        self._expected[m.ref.exchange_index] += m.fold.cash_e6 - old_cash
        self._commit(m, at, b.fill.evidence_id, undo, redo)

    def _commit(self, m: _Market, at: int, evidence: str, undo=(), redo=()) -> None:
        """一条事实引起的全部分录：先放出预留，再冲销、补记，最后增加预留。"""
        shard = m.ref.exchange_index
        target = m.reserves(self.precision)
        moves = [(o, target.get(o.intent.intent_id, 0) - o.reserved) for o in m.orders]
        for o, change in moves:
            if change < 0:
                self._hold(o, change, evidence, at)
        for cause, entry_id, legs in undo:
            self._post("correction", cause, evidence, shard, at, tuple((a, -v) for a, v in legs), entry_id)
        for b, posting, legs in redo:
            entry_id = self._post("fill", b.fill.fill_id, b.fill.evidence_id, shard, at, legs)
            m.booked[b.fill.fill_id] = replace(posting, entry_id=entry_id), legs
        self._settle(m, at, evidence)
        for o, change in moves:
            if change > 0:
                self._hold(o, change, evidence, at)
        m.orders = [o for o in m.orders if o.remaining]  # 到齐的订单不会再有占用
        self._check(shard)

    def _hold(self, o: _Order, change: int, evidence: str, at: int) -> None:
        kind = "reserve" if change > 0 else "release"
        self._post(kind, o.intent.intent_id, evidence, o.intent.market.exchange_index, at, (("cash_reserved", change), ("cash_available", -change)))
        o.reserved += change

    def _settle(self, m: _Market, at: int, evidence: str) -> None:
        revision, want = m.paid_revision, None
        if revision is not None and m.fold.position:
            gross, cost = m.value_of(revision), m.fold.cost
            cash = gross // self.precision * self.precision
            want = f"{m.ref.ticker}#{revision}", (
                ("cash_available", cash), ("fees", gross - cash), ("position_cost", -cost), ("realized_pnl", cost - gross),
            )
        if m.settled and want != m.settled[1:]:
            entry_id, cause, legs = m.settled
            self._post("correction", cause, evidence, m.ref.exchange_index, at, tuple((a, -v) for a, v in legs), entry_id)
            self._expected[m.ref.exchange_index] -= dict(legs)["cash_available"]
            m.settled = None
        if want and not m.settled:
            cause, legs = want
            paid = m.paid[revision].evidence_id
            m.settled = self._post("settlement", cause, paid, m.ref.exchange_index, at, legs), cause, legs
            self._expected[m.ref.exchange_index] += dict(legs)["cash_available"]

    def _post(self, cause_type, cause_id, evidence, shard, at, legs, reverses=None) -> str:
        entry_id = f"E{len(self.entries) + 1:010d}"
        try:
            entry = LedgerEntry(entry_id, cause_type, cause_id, evidence, shard, at, tuple((a, v) for a, v in legs if v), reverses)
        except ValueError as e:
            raise BookFailed(str(e)) from e
        self.entries.append(entry)
        for account, value in entry.legs:
            self._balances[shard][account] += value
        return entry_id

    def _check(self, shard: int) -> None:
        b = self._balances[shard]
        if b["cash_available"] < 0:
            self._fail(f"分户 {shard} 可用现金为负: {b['cash_available']}")
        if b["cash_reserved"] < 0:
            self._fail(f"分户 {shard} 冻结为负: {b['cash_reserved']}")
        if b["cash_available"] + b["cash_reserved"] != self._expected[shard]:
            self._fail(f"分户 {shard} 总现金 {b['cash_available'] + b['cash_reserved']} 与应有 {self._expected[shard]} 不符")

    # 只读

    def _usable(self) -> None:
        if self.failed:
            raise BookFailed(f"账本已作废: {self.failed}")

    @property
    def blocked(self) -> bool:
        """有未复核的异常时禁止加仓，仍可减仓。"""
        return bool(self._incidents.keys() - self._reviewed)

    def incidents(self) -> list[Incident]:
        return list(self._incidents.values())

    def quote(self, intent: Intent, fees) -> int:
        """接受该意图会新增的占用，与实际冻结同一算法，不写入。费率未知时报错。"""
        self._usable()
        fees = tuple(fees)  # 只读一次：迭代器读完后再读会被当成没有费用
        if not covers_window(fees, intent.decided_at_ns, intent.valid_until_ns):
            raise FeeUnknown(intent.intent_id)
        try:
            self._same_rates(fees)
        except _Isolate as e:
            raise FeeUnknown(e.detail) from None
        market = self._markets.get(intent.market.ticker) or _Market(intent.market, _Outcome())
        return self._extra(market, _Order(Reserve(intent, fees, False, "-"), intent.count_e2))

    def shard(self, exchange_index: int) -> Shard:
        self._usable()
        b = self._balances.get(exchange_index, {})
        return Shard(b.get("cash_available", 0), b.get("cash_reserved", 0))

    def cash_totals(self) -> dict[int, int]:
        """各分户总现金，含冻结。"""
        self._usable()
        return {s: b["cash_available"] + b["cash_reserved"] for s, b in sorted(self._balances.items())}

    def balance(self, account: str) -> int:
        """科目借方余额，全部分户合计。"""
        self._usable()
        return sum(b.get(account, 0) for b in self._balances.values())

    def net_pnl_e6(self) -> int:
        """已实现净损益：已实现损益加调整减费用。未到期持仓不计。"""
        return -self.balance("realized_pnl") - self.balance("adjustment") - self.balance("fees")

    def _open(self) -> dict[str, _Market]:
        self._usable()
        return {t: m for t, m in sorted(self._markets.items()) if m.fold.position and not m.settled}

    def positions(self) -> dict[str, int]:
        """未到账市场的净持仓，YES 为正。"""
        return {t: m.fold.position for t, m in self._open().items()}

    def max_loss(self) -> dict[str, int]:
        """现有持仓最多还能亏多少，即剩余成本。"""
        return {t: m.fold.cost for t, m in self._open().items()}

    def order(self, intent_id: str) -> OrderView | None:
        self._usable()
        o = self._orders.get(intent_id)
        return o and OrderView(intent_id, o.approved, o.booked, o.reserved, o.cancel_requested, o.final, frozenset(o.fill_ids))

    def postings(self) -> dict[str, FillPosting]:
        self._usable()
        return {k: p for _, m in sorted(self._markets.items()) for k, (p, _) in sorted(m.booked.items())}

    def values(self, quotes: dict) -> dict[str, tuple[int, int]]:
        """各市场尚未计入现金的可清算价值上下界，零持仓不列。

        `quotes[ticker] = (对侧各档, 费率)`，各档为 (YES 价, 数量)，持 YES 用买盘、持 NO 用卖盘，由优到劣。
        深度覆盖的部分按成交价扣退出费用，其余每张界为 [0, 1]。已公布结果的按最新公布值计，
        并减去已到账的现金：更正未到账时可能为负，到账且无差额时为零。
        """
        self._usable()
        out = {}
        for ticker, m in sorted(self._markets.items()):
            if not m.fold.position:
                continue
            if m.known:
                # 已到账的按到账版本计入现金，这里只补上最新公布值与它的差
                value = m.value_of(max(m.known)) // self.precision * self.precision
                value -= dict(m.settled[2])["cash_available"] if m.settled else 0
                out[ticker] = value, value
                continue
            low = high = acc = 0
            left = abs(m.fold.position)
            levels, fee = quotes.get(ticker, ((), None))
            for price, count in levels:
                if type(price) is not int or type(count) is not int or not 0 < price < ONE_E4 or count < 0:
                    raise ValueError(f"{ticker} 深度不合法: {price!r}, {count!r}")
                used = min(left, count)
                if not used:
                    break
                got = price if m.fold.position > 0 else ONE_E4 - price
                c = charge(fee, "taker", price, used, got * used, acc, self.precision)
                left, acc, low, high = left - used, c.accumulator_e6, low + c.cash_e6, high + c.cash_e6
            out[ticker] = low, high + left * ONE_E4
        return out

    def equity(self, quotes: dict) -> tuple[int, int]:
        """总现金加各市场可清算价值的上下界。`quotes` 见 `values`。"""
        cash, values = sum(self.cash_totals().values()), self.values(quotes).values()
        return cash + sum(low for low, _ in values), cash + sum(high for _, high in values)

    def certification_issues(self) -> list[str]:
        """为空才可用于认证。异常即使已复核也列出。"""
        if self.failed:
            return [f"failed: {self.failed}"]
        out = [] if self.precision_verified else ["account_precision_unverified"]
        out += [f"scenario_fee: {v}" for v in sorted(self._scenario)]
        out += [f"incident: {i}" for i in sorted(self._incidents)]
        for name, o in sorted(self._orders.items()):
            if o.final is None:
                out.append(f"order_not_final: {name}")
            elif o.remaining:
                out.append(f"missing_fills: {name}")
            if o.revision:
                out.append(f"close_corrected: {name}")
        for t, m in sorted(self._markets.items()):
            if any(_order_key(a)[:2] == _order_key(b)[:2] for a, b in zip(m.fills, m.fills[1:])):
                out.append(f"ambiguous_execution_order: {t}")
            if m.paid.keys() - m.known.keys():
                out.append(f"paid_without_result: {t}")
            if m.fold.position and m.known and max(m.known) != m.paid_revision:
                out.append(f"{'settlement_unpaid' if m.paid_revision is None else 'settlement_correction_unpaid'}: {t}")
        return out

    def snapshot(self) -> dict:
        """与到达次序无关的最终状态，用于比较两次运行。"""
        self._usable()
        return {
            "balances": {s: {a: v for a, v in sorted(b.items()) if v} for s, b in sorted(self._balances.items()) if any(b.values())},
            "lots": {t: (m.fold.position, [tuple(x) for x in m.fold.lots]) for t, m in self._open().items()},
            "settled": {t: m.settled[1:] for t, m in sorted(self._markets.items()) if m.settled},
            "orders": {k: asdict(self.order(k)) for k in sorted(self._orders)},
            "fills": {k: replace(p, entry_id="-") for k, p in self.postings().items()},
        }

    def outcomes(self) -> dict[str, tuple[tuple[Determination, ...], tuple[SettlementPaid, ...]]]:
        """各市场已接受的（结果, 到账），各按修订号排列，含没有本人交易的市场；被隔离的事实不在其中。

        到账可能先于结果出现，此时不能当作已结算。入账采用两者都有的最大修订号，最新公布值是结果的最大修订号，二者可能不同。
        """
        self._usable()
        return {t: tuple(tuple(v for _, v in sorted(rows.items())) for rows in (o.known, o.paid)) for t, o in sorted(self._outcomes.items()) if o.known or o.paid}

    def accepted_fills(self) -> dict[str, tuple[Fill, FillPosting]]:
        """已入账的成交原文与它当前有效的入账明细。更正重记后明细换新，原文不变；被隔离的不在其中。"""
        self._usable()
        return {b.fill.fill_id: (b.fill, m.booked[b.fill.fill_id][0]) for _, m in sorted(self._markets.items()) for b in m.fills}

    def intents(self) -> dict[str, Intent]:
        """已预留过的委托原文，数量为申请数量；批准数量见 `order()`。"""
        self._usable()
        return {k: o.intent for k, o in sorted(self._orders.items())}

    def audit(self) -> None:
        """从头读一遍分录，独立于运行中的累计值核对全部恒等式。不符即作废。"""
        self._usable()
        balances: dict = defaultdict(lambda: defaultdict(int))
        live = {}
        for e in self.entries:
            for a, v in e.legs:
                balances[e.exchange_index][a] += v
            if e.reverses:
                target = live.pop(e.reverses, None)
                if target is None or target.legs != tuple((a, -v) for a, v in e.legs):
                    self._fail(f"{e.entry_id} 冲销的不是一条有效分录的原金额")
            elif e.cause_type in ("fill", "settlement"):
                live[e.entry_id] = e
        causes = [(e.cause_type, e.cause_id if e.cause_type == "fill" else e.cause_id.rsplit("#", 1)[0]) for e in live.values()]
        if len(causes) != len(set(causes)):
            self._fail("同一成交或同一市场有多条有效分录")
        if {k for t, k in causes if t == "fill"} != {f.fill.fill_id for m in self._markets.values() for f in m.fills}:
            self._fail("有效成交分录与已接受成交不一致")
        for s in balances.keys() | self._balances.keys():
            have, kept = balances[s], self._balances[s]
            if any(have[a] != kept[a] for a in have.keys() | kept.keys()):
                self._fail(f"分户 {s} 余额与分录合计不符")
            mine = [m for m in self._markets.values() if m.ref.exchange_index == s]
            if have["position_cost"] != sum(m.fold.cost for m in mine if not m.settled):
                self._fail(f"分户 {s} 持仓成本与剩余批次不符")
            if have["cash_reserved"] != sum(sum(m.reserves(self.precision).values()) for m in mine):
                self._fail(f"分户 {s} 冻结与未了结订单不符")
            self._check(s)

    def _fail(self, reason: str) -> None:
        self.failed = reason
        raise BookFailed(reason)
