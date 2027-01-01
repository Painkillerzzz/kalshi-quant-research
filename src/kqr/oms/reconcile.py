"""回放结束后的双端对账。只读。

一边是模拟交易所自己的委托记录，另一边是订单状态机与账本。持仓与现金由交易所一侧的成交重新计算，不取账本的累计值；
费用只有账本会算，直接采用，所以这里查不出费率本身的错误。逐笔分录的恒等式由 `Book.audit()` 核对。
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import fields, replace
from typing import Any, Protocol

from kqr.ledger.book import Book, OrderView
from kqr.ledger.types import ONE_E4, Intent
from kqr.oms.engine import LIVE, Order
from kqr.oms.replay_account import ReplayAccount


class VenueRecord(Protocol):
    """交易所一侧的一张委托，即 `kqr.sim.venue.OrderRecord`。此处只列用到的字段，OMS 不依赖撮合实现。"""

    intent: Intent  # 实际收到的条款，数量为批准发送的数量
    closed_reason: str | None  # 仍在场时为空
    filled_e2: int
    open_e2: int
    result: Any  # `takes` 为逐笔成交，各有 `yes_price_e4` 与 `count_e2`


def reconcile(records: Iterable[VenueRecord], account: ReplayAccount) -> tuple[str, ...]:
    """返回全部差异，格式为“种类:对象”；空即两端一致。须在运行结束、全部回报都已送达之后调用。"""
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

    positions, cash = _recompute([r for group in theirs.values() for r in group], ledger, intents)
    for name, mine, other in (("position", ledger.positions(), positions), ("cash", ledger.cash_totals(), cash)):
        diffs += [f"{name}:{k}" for k in sorted(mine.keys() | other.keys()) if mine.get(k, 0) != other.get(k, 0)]
    return tuple(diffs)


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


def _recompute(records: Iterable[VenueRecord], ledger: Book, intents: Mapping[str, Intent]) -> tuple[dict[str, int], dict[int, int]]:
    """由交易所一侧的成交算出（未到账持仓，各分户总现金）。YES 与 NO 成对的部分每张按 1 美元收回。"""
    sides = defaultdict(lambda: {"yes": 0, "no": 0})
    cash = defaultdict(int)
    for entry in ledger.entries:  # 外部资金与调整不经过撮合，只能取自账本
        cash[entry.exchange_index] -= sum(v for name, v in entry.legs if name in ("external_flow", "adjustment"))
    for r in records:
        market, side = r.intent.market, r.intent.outcome_side
        for t in r.result.takes:
            sides[market.exchange_index, market.ticker][side] += t.count_e2
            cash[market.exchange_index] -= t.count_e2 * (t.yes_price_e4 if side == "yes" else ONE_E4 - t.yes_price_e4)
    for posting in ledger.postings().values():
        cash[intents[posting.intent_id].market.exchange_index] -= posting.net_fee_e6
    positions, outcomes = {}, ledger.outcomes()
    for (shard, ticker), n in sides.items():
        net = n["yes"] - n["no"]
        cash[shard] += min(n.values()) * ONE_E4
        known, paid = outcomes.get(ticker, ((), ()))
        done = {d.revision: d for d in known if d.revision in {p.revision for p in paid}}
        if done:
            value = done[max(done)].yes_value_e4
            payout = abs(net) * (value if net > 0 else ONE_E4 - value)
            cash[shard] += payout // ledger.precision * ledger.precision
        elif net:
            positions[ticker] = positions.get(ticker, 0) + net
    return positions, dict(cash)
