"""回放结束后的双端对账。只读。

一边是模拟交易所自己的委托记录，另一边是订单状态机与账本。持仓与现金由交易所一侧的成交重新计算，不取账本的累计值；
费用、结算与外部资金在没有独立凭据时取自账本，那时两边会同错，查不出来；给出对方的凭据 `Receipts` 才能逐项定位。逐笔分录的恒等式由 `Book.audit()` 核对。
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields, replace
from typing import Any, Protocol

from kqr.ledger.book import Book, OrderView
from kqr.ledger.types import ONE_E4, Intent
from kqr.oms.engine import LIVE, Order
from kqr.oms.replay_account import ReplayAccount

MOVE_TYPES = ("external_flow", "adjustment")  # 出入金不算损益，调整算损益


class VenueRecord(Protocol):
    """交易所一侧的一张委托，即 `kqr.sim.venue.OrderRecord`。此处只列用到的字段，OMS 不依赖撮合实现。"""

    intent: Intent  # 实际收到的条款，数量为批准发送的数量
    closed_reason: str | None  # 仍在场时为空
    filled_e2: int
    open_e2: int
    result: Any  # `takes` 为逐笔成交，各有 `yes_price_e4` 与 `count_e2`


def _ints(row: object, size: int) -> bool:
    return type(row) is tuple and len(row) == size and all(type(v) is int for v in row)


@dataclass(frozen=True)
class Receipts:
    """对方出具的资金凭据，须独立于本方账本取得（账单或离线夹具）。金额单位为百万分之一美元。"""

    fees: Mapping[str, tuple[int, int]]  # 成交标识 → (分户, 净费用)
    settlements: Mapping[str, tuple[int, int]]  # 已到账市场 → (修订号, YES 结算价)
    moves: Mapping[str, tuple[str | None, int, int]]  # 标识 → (种类, 分户, 金额)；对方没有给出种类时为 None，按无法核验报差异

    def __post_init__(self):
        # bool 与 float 会和整数判为相等，所以按类型严格核对；费用可为负（返还），金额可为负（出金）
        for key, row in self.fees.items():
            if not _ints(row, 2) or row[0] < 0:
                raise ValueError(f"费用凭据 {key} 须为（分户, 净费用）")
        for key, row in self.settlements.items():
            if not _ints(row, 2) or row[0] < 0 or not 0 <= row[1] <= ONE_E4:
                raise ValueError(f"结算凭据 {key} 须为（修订号, 0 至 {ONE_E4} 的 YES 结算价）")
        for key, row in self.moves.items():
            if type(row) is not tuple or not _ints(row[1:], 2) or row[0] not in (*MOVE_TYPES, None) or row[1] < 0:
                raise ValueError(f"资金凭据 {key} 须为（种类, 分户, 金额）")


def _own(ledger: Book, intents: Mapping[str, Intent]) -> Receipts:
    settlements = {}
    for ticker, (known, paid) in ledger.outcomes().items():
        if done := {d.revision: d.yes_value_e4 for d in known if d.revision in {p.revision for p in paid}}:
            settlements[ticker] = max(done), done[max(done)]
    return Receipts(
        {p.fill_id: (intents[p.intent_id].market.exchange_index, p.net_fee_e6) for p in ledger.postings().values()}, settlements,
        {e.cause_id: (e.cause_type, e.exchange_index, sum(v for name, v in e.legs if name == "cash_available")) for e in ledger.entries if e.cause_type in MOVE_TYPES},
    )  # fmt: skip


def reconcile(records: Iterable[VenueRecord], account: ReplayAccount, receipts: Receipts | None = None) -> tuple[str, ...]:
    """返回全部差异，格式为“种类:对象”；空即两端一致。须在运行结束、全部回报都已送达之后调用。

    给出 `receipts` 时另逐项核对费用、结算、外部资金及其种类，金额差异末尾附“本方减对方”，现金也改按凭据重算。
    结算只核对有成交的市场；对方另有到账凭据而双方都没有成交的，报 `settlement_outside`。范围见 `settlement_scope`。
    """
    ledger, records = account.ledger, list(records)
    intents, theirs = ledger.intents(), defaultdict(list)
    for r in records:
        if r not in theirs[r.intent.intent_id]:  # 互相矛盾的几份都保留并逐份比对，不取其一
            theirs[r.intent.intent_id].append(r)
    ours = {o.intent.intent_id: o for o in account.oms.orders() if o.sent_at_ns is not None}
    booked = defaultdict(list)
    for fill, _ in ledger.accepted_fills().values():
        booked[fill.intent_id].append((fill.yes_price_e4, fill.count_e2))

    diffs = [f"alert:{kind}" for kind in sorted({a["kind"] for a in account.oms.alerts().values()})]
    diffs += [f"duplicate:{i}" for i, n in sorted(Counter(r.intent.intent_id for r in records).items()) if n > 1]
    diffs += [f"not_at_venue:{i}" for i in sorted(ours.keys() - theirs.keys())]
    diffs += [f"unknown_here:{i}" for i in sorted(theirs.keys() - ours.keys())]
    for i in sorted(ours.keys() & theirs.keys()):
        found = {d for record in theirs[i] for d in _compare(ours[i], record, ledger.order(i), intents[i], booked[i])}
        diffs += [f"{name}:{i}" for name in sorted(found)]

    own = _own(ledger, intents)
    traded = [r for group in theirs.values() for r in group]
    if receipts is not None:
        scope = settlement_scope(records, account, receipts)
        diffs += _compare_receipts(own, receipts, _nets(traded), scope, ledger.precision)
    positions, cash = _recompute(traded, receipts or own, ledger.precision)
    for name, mine, other in (("position", ledger.positions(), positions), ("cash", ledger.cash_totals(), cash)):
        diffs += [f"{name}:{k}" for k in sorted(mine.keys() | other.keys()) if mine.get(k, 0) != other.get(k, 0)]
    return tuple(diffs)


def settlement_scope(records: Iterable[VenueRecord], account: ReplayAccount, receipts: Receipts) -> dict[str, tuple[str, ...]]:
    """任何一方有结算记录的市场，分为核对过金额的（audited）与没有成交、未核对的（outside），后者不得说成一致。"""
    ledger = account.ledger
    settled = _own(ledger, ledger.intents()).settlements.keys() | receipts.settlements.keys()
    filled = {ticker for _, ticker in _nets(records)} | {f.ticker for f, _ in ledger.accepted_fills().values()}
    return {"audited": tuple(sorted(settled & filled)), "outside": tuple(sorted(settled - filled))}


def _terms(a: Intent, b: Intent) -> list[str]:
    return [f.name for f in fields(Intent) if getattr(a, f.name) != getattr(b, f.name)]


def _compare(order: Order, record: VenueRecord, booking: OrderView, booked: Intent, fills: list[tuple[int, int]]) -> list[str]:
    """一张委托在三处的差异。零成交的委托对持仓与现金没有影响，只有逐项核对条款才能发现不是同一张。"""
    resting, live = record.closed_reason is None, order.state in LIVE - {"CLOSING"}
    checks = {
        "approved": booking.approved_e2 == order.count_e2,
        "state": live == resting and order.state != "CLOSING",
        "reason": live or order.closed_reason == order.ledger_reason == record.closed_reason,
        "filled": order.booked_e2 == record.filled_e2,
        "open": record.open_e2 == (order.count_e2 - record.filled_e2 if resting else 0),
        "fills": sorted(fills) == sorted((t.yes_price_e4, t.count_e2) for t in record.result.takes),
        "reserved": (booking.reserved_e6 > 0) == resting,
    }
    return [
        *(f"terms.{name}" for name in _terms(replace(order.intent, count_e2=order.count_e2), record.intent)),
        *(f"ledger_terms.{name}" for name in _terms(order.intent, booked) if name != "count_e2"),  # 账本记的是风控缩量后的申请量
        *(name for name, same in checks.items() if not same),
    ]


def _nets(records: Iterable[VenueRecord]) -> dict[tuple[int, str], tuple[int, int]]:
    """有成交的 (分户, 市场) → (净持仓, 成对数量)。"""
    sides = defaultdict(lambda: {"yes": 0, "no": 0})
    for r in records:
        for t in r.result.takes:
            sides[r.intent.market.exchange_index, r.intent.market.ticker][r.intent.outcome_side] += t.count_e2
    return {k: (n["yes"] - n["no"], min(n.values())) for k, n in sides.items()}


def _payout(net: int, settlement: tuple[int, int] | None, precision: int) -> int:
    if settlement is None:
        return 0
    return abs(net) * (settlement[1] if net > 0 else ONE_E4 - settlement[1]) // precision * precision


def _compare_receipts(own: Receipts, theirs: Receipts, nets: Mapping[tuple[int, str], tuple[int, int]], scope: Mapping[str, tuple[str, ...]],
                      precision: int) -> list[str]:  # fmt: skip
    diffs = []
    for name, a, b in (("fee", own.fees, theirs.fees), ("move", *({k: row[1:] for k, row in side.moves.items()} for side in (own, theirs)))):
        diffs += [f"{name}:{k}:{a.get(k, (0, 0))[1] - b.get(k, (0, 0))[1]:+d}" for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)]
    for k in sorted(theirs.moves):  # 种类不影响现金，却决定是否算损益；金额对得上也要核对
        ours, told = own.moves.get(k, theirs.moves[k])[0], theirs.moves[k][0]
        if told is None or ours != told:
            diffs.append(f"move_type:{k}:{ours or 'unknown'}/{told or 'unknown'}")
    for ticker in scope["audited"]:
        a, b = own.settlements.get(ticker), theirs.settlements.get(ticker)
        if a != b:
            gap = sum(_payout(net, a, precision) - _payout(net, b, precision) for (_, t), (net, _) in nets.items() if t == ticker)
            diffs.append(f"settlement:{ticker}:{gap:+d}")
    diffs += [f"settlement_outside:{t}" for t in scope["outside"] if t in theirs.settlements and theirs.settlements[t] != own.settlements.get(t)]
    return diffs


def _recompute(records: Iterable[VenueRecord], receipts: Receipts, precision: int) -> tuple[dict[str, int], dict[int, int]]:
    """由交易所一侧的成交与资金凭据算出（未到账持仓，各分户总现金）。YES 与 NO 成对的部分每张按 1 美元收回。"""
    positions, cash = {}, defaultdict(int)
    for _, shard, amount in receipts.moves.values():
        cash[shard] += amount
    for shard, fee in receipts.fees.values():
        cash[shard] -= fee
    for r in records:
        for t in r.result.takes:
            cash[r.intent.market.exchange_index] -= t.count_e2 * (t.yes_price_e4 if r.intent.outcome_side == "yes" else ONE_E4 - t.yes_price_e4)
    for (shard, ticker), (net, paired) in _nets(records).items():
        cash[shard] += paired * ONE_E4
        if (settlement := receipts.settlements.get(ticker)) is not None:
            cash[shard] += _payout(net, settlement, precision)
        elif net:
            positions[ticker] = positions.get(ticker, 0) + net
    return positions, dict(cash)
