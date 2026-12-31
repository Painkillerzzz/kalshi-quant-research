"""账户内核：预留、净额、结算与更正。金额均为手算，单位 e6 美元。"""

import random
from collections import defaultdict
from dataclasses import replace
from fractions import Fraction
from math import ceil

import pytest

from kqr.ledger.book import Book, BookFailed
from kqr.ledger.fees import FeeUnknown
from kqr.ledger.types import (
    CancelRequested, CashMove, CloseCorrected, Determination, FeeTerms, Fill, FillBooking, Intent, MarketRef, OrderClosed, Reserve,
    Reviewed, SettlementPaid, Statement,
)

ENV = "synthetic"
FEES = FeeTerms("FV", "0.07", "0.0175", 0, None, "verified")
USD = 1_000_000


def market(name="SYN-A", shard=2, step=1, payout="binary_1usd"):
    return MarketRef(name, "SYN-EV", "SYN", shard, step, payout)


def reserve(oid, side="yes", limit=5500, count=400, m=None, fees=(FEES,), reduce=False, tif="ioc", valid=1_000, **kw):
    intent = Intent(ENV, oid, "S", m or market(), side, limit, count, tif, 1, valid, ("sig",), None, **kw)
    return Reserve(intent, fees, reduce, f"ev-{oid}")


def fill(fid, oid, price=5400, count=200, side="yes", at=100, seq=None, ticker="SYN-A", fee=FEES, role="taker", **kw):
    seq = int("".join(filter(str.isdigit, fid)) or 0) if seq is None else seq
    return FillBooking(Fill(ENV, fid, oid, ticker, side, price, count, role, at, seq, f"ev-{fid}", **kw), fee)


def closed(oid, filled, reason="ioc_remainder"):
    return OrderClosed(ENV, oid, filled, reason, f"ev-close-{oid}")


def settle(value, rev=0, ticker="SYN-A"):
    return Determination(ENV, ticker, rev, value, 5_000, "ev-label"), SettlementPaid(ENV, ticker, rev, 6_000, "ev-paid")


def deposit(amount=100 * USD, shard=2, mid="D0"):
    return CashMove(ENV, mid, "external_flow", shard, amount, "ev-dep")


def book(*facts, precision=100, verified=True):
    b = Book(ENV, precision, verified)
    feed(b, *facts)
    return b


def feed(b, *facts):
    return [b.apply(f, b.last_at_ns + 1) for f in facts]


def cash(b, shard=2):
    s = b.shard(shard)
    return s.available_e6, s.reserved_e6


# 预留


def test_reserve_covers_limit_fee_and_rounding_buffer():
    b = book(deposit())
    r = feed(b, reserve("O1"))[0]
    # 4 × 0.55 = 2.2；费 0.07 × 4 × 0.2475 = 0.0693；缓冲 (400 + 1) 步 × 0.0001 = 0.0401
    assert (r.status, r.approved_count_e2, cash(b)) == ("applied", 400, (97_690_600, 2_309_400))


def test_quote_equals_what_reserve_freezes_and_writes_nothing():
    b = book(deposit(), reserve("O0"), fill("F1", "O0"))
    before, r = b.snapshot(), reserve("O1", "no", 6000, 500)
    quoted = b.quote(r.intent, r.fees)
    assert b.snapshot() == before
    held = cash(b)[1]
    feed(b, r)
    assert cash(b)[1] - held == quoted


def test_quote_is_monotone_in_count():
    b = book(deposit(), reserve("O0", count=300), fill("F1", "O0", 5500, 300), closed("O0", 300))
    got = [b.quote(reserve("X", "no", 6000, c).intent, (FEES,)) for c in range(1, 700, 7)]
    assert got == sorted(got)


def test_f4_two_strategies_cannot_overspend():
    b = book(deposit(3 * USD))
    first, second, third = feed(b, reserve("A"), reserve("B"), reserve("C", reduce=True))
    assert (first.status, second.status, second.reason) == ("applied", "rejected", "insufficient_shard_cash")
    # 余 0.6906；每张 0.55 + 0.017325 + 0.01 = 0.577325，另加 0.0001，最多 1.19 张
    assert (third.status, third.approved_count_e2) == ("applied", 119)
    assert cash(b)[0] >= 0 and sum(cash(b)) == 3 * USD
    assert b.order("B") is None


def test_reduction_respects_market_step():
    b = book(deposit(3 * USD), reserve("A"))
    assert feed(b, reserve("C", reduce=True, m=market("SYN-B", step=100), count=300))[0].approved_count_e2 == 100


def test_n9_cash_on_another_shard_is_not_usable():
    b = book(deposit(shard=0))
    before = b.snapshot()
    r = feed(b, reserve("O1"))[0]
    assert (r.status, r.reason) == ("rejected", "insufficient_shard_cash")
    assert b.snapshot() == before and b.cash_totals() == {0: 100 * USD}


@pytest.mark.parametrize("fact,reason", [
    (reserve("X", subaccount=1), "unsupported_subaccount"),  # N16
    (reserve("X", fees=()), "unknown_fee"),
    (reserve("X", fees=(replace(FEES, effective_to_ns=1_000),)), "unknown_fee"),
    (reserve("X", fees=(replace(FEES, effective_to_ns=500), replace(FEES, effective_from_ns=501))), "unknown_fee"),
    (reserve("X", m=market("SYN-B", payout="floor")), "unsupported_payout"),
    (reserve("X", m=market(shard=0)), "market_changed_shard"),
    (reserve("X", valid=3), "outside_validity"),
])
def test_reserve_refusals_leave_balances_alone(fact, reason):
    b = book(deposit(), deposit(shard=0, mid="D1"), reserve("O1"))
    before = b.snapshot()
    r = feed(b, fact)[0]
    assert (r.status, r.reason, r.entries) == ("rejected", reason, ())
    assert b.snapshot() == before


def test_reserve_uses_highest_rate_within_validity():
    low, high = replace(FEES, effective_to_ns=500), replace(FEES, fee_version_id="HIGH", taker_rate="0.14", effective_from_ns=500)
    b = book(deposit(), reserve("O1", fees=(low, high)))
    assert cash(b)[1] == 2_200_000 + 138_600 + 40_100


def test_repeat_reserve_returns_first_decision():
    b = book(deposit(), reserve("O1"))
    before = b.snapshot()
    r = feed(b, reserve("O1"))[0]
    assert (r.status, r.approved_count_e2, b.snapshot()) == ("duplicate", 400, before)


def test_same_intent_id_with_different_content_is_an_incident():
    b = book(deposit(), reserve("O1"))
    r = feed(b, reserve("O1", count=300))[0]
    assert (r.status, r.reason, cash(b)[1]) == ("quarantined", "conflicting_repeat", 2_309_400)


# 成交与净额


def test_f1_fill_then_ioc_remainder_released():
    b = book(deposit(), reserve("O1"), fill("F1", "O1"))
    assert cash(b)[1] > 0
    feed(b, closed("O1", 200))
    assert cash(b) == (98_885_200, 0)
    p = b.postings()["F1"]
    assert (p.trade_fee_e6, p.rounding_e6, p.rebate_e6, p.net_fee_e6) == (34_776, 24, 0, 34_800)


def test_fok_unfilled_releases_everything():
    b = book(deposit(), reserve("O1"), closed("O1", 0, "fok_unfilled"))
    assert (cash(b), b.positions(), b.postings()) == ((100 * USD, 0), {}, {})


def test_f3_n14_partial_fills_share_accumulator_but_orders_do_not():
    one = book(deposit(), reserve("O1", count=300), *(fill(f"F{i}", "O1", 5500, 100) for i in range(3)), closed("O1", 300))
    assert cash(one) == (100 * USD - 1_650_000 - 52_000, 0)
    split = book(deposit())
    for i in range(3):
        feed(split, reserve(f"O{i}", count=100), fill(f"F{i}", f"O{i}", 5500, 100), closed(f"O{i}", 100))
    assert cash(split) == (100 * USD - 1_650_000 - 52_200, 0)
    assert [p.net_fee_e6 for p in split.postings().values()] == [17_400] * 3


def test_buying_no_records_own_cost():
    b = book(deposit(), reserve("O1", "no", 6300, 100), fill("F1", "O1", 6300, 100, "no"), closed("O1", 100))
    # 付 0.37，费 0.07 × 0.63 × 0.37 = 0.016317，对齐后现金 −0.3864
    assert cash(b) == (100 * USD - 386_400, 0)
    assert (b.positions(), b.max_loss()) == ({"SYN-A": -100}, {"SYN-A": 370_000})


def test_crossing_through_zero_closes_first_then_opens():
    b = book(deposit(), reserve("O1", count=300), fill("F1", "O1", 5500, 300), closed("O1", 300))
    r = reserve("O2", "no", 6000, 500)
    # 平 3 不占现金，只有新开的 2 张占 0.4 × 2 + 0.0336，缓冲按 501 步
    assert b.quote(r.intent, r.fees) == 800_000 + 33_600 + 50_100
    feed(b, r, fill("F2", "O2", 6000, 500, "no"), closed("O2", 500))
    p = b.postings()["F2"]
    assert (p.closed_e2, p.opened_e2, p.realized_pnl_e6, p.cash_e6) == (300, 200, 150_000, 916_000)
    assert (cash(b), b.positions(), b.max_loss()) == ((99_214_000, 0), {"SYN-A": -200}, {"SYN-A": 800_000})
    feed(b, *settle(0))
    assert (cash(b), b.net_pnl_e6(), b.positions()) == ((101_214_000, 0), 1_214_000, {})


def test_fifo_cost_relief():
    b = book(deposit(), reserve("O1", limit=6000, count=300), fill("F1", "O1", 4000, 100), fill("F2", "O1", 6000, 200))
    feed(b, closed("O1", 300), reserve("O2", "no", 5000, 200), fill("F3", "O2", 5000, 200, "no"))
    # 先出 0.40 一张、0.60 一张
    assert (b.postings()["F3"].realized_pnl_e6, b.max_loss()) == (0, {"SYN-A": 600_000})


def test_full_exit_needs_no_cash():
    b = book(deposit(1_702_000), reserve("O1", count=300, reduce=True))
    n = b.order("O1").approved_e2
    feed(b, fill("F1", "O1", 5500, n), closed("O1", n))
    spare = cash(b)[0]
    feed(b, CashMove(ENV, "W", "external_flow", 2, -spare, "ev"))
    assert cash(b) == (0, 0)
    assert feed(b, reserve("O2", "no", 5000, n))[0].status == "applied"
    feed(b, fill("F2", "O2", 5000, n, "no"), closed("O2", n))
    assert b.positions() == {} and cash(b)[0] > 0


def test_same_position_cannot_back_two_closing_orders():
    b = book(deposit(), reserve("O1", count=300), fill("F1", "O1", 5500, 300), closed("O1", 300), reserve("O2", "no", 6000, 300))
    assert cash(b)[1] == 0
    feed(b, reserve("O3", "no", 6000, 300))
    # O3 全额占用；O2 可能被 O3 抢先平仓，须补上自己的缓冲
    assert cash(b)[1] == 1_200_000 + 50_400 + 30_100 + 30_100
    feed(b, fill("F3", "O3", 6000, 300, "no"))
    assert b.positions() == {} and b.order("O2").reserved_e6 == 1_200_000 + 50_400 + 30_100


# O2：撤单、迟到、重复、延迟结算


def test_o2_cancel_race_duplicate_and_delayed_settlement():
    b = book(deposit(), reserve("O1"))
    feed(b, CancelRequested(ENV, "O1", "ev-c"))
    assert cash(b)[1] == 2_309_400 and b.order("O1").cancel_requested
    feed(b, fill("F1", "O1"), closed("O1", 300, "cancelled"))
    # 对方称成交 3，只到了 2：第三张仍占 0.55 + 0.017325 + 0.0301 − 0.000024
    assert cash(b)[1] == 597_401
    assert [r.status for r in feed(b, fill("F1", "O1"))] == ["duplicate"]
    feed(b, fill("F2", "O1", 5500, 100, at=101))
    assert cash(b)[1] == 0 and b.positions() == {"SYN-A": 300}
    before, (known, paid) = cash(b), settle(10_000)
    feed(b, known)
    assert cash(b) == before
    feed(b, paid)
    assert cash(b)[0] == before[0] + 3 * USD


def test_repeat_with_other_evidence_is_still_the_same_fill():
    b = book(deposit(), reserve("O1"), fill("F1", "O1"))
    other = fill("F1", "O1")
    again = replace(other, fill=replace(other.fill, evidence_id="ev-rest"))
    assert feed(b, again)[0].status == "duplicate"


def test_late_earlier_fill_is_rebooked_by_reversal_not_rewrite():
    first, second = fill("F1", "O1", 4000, 100, at=100), fill("F2", "O1", 5500, 100, at=101)
    exit_ = fill("F3", "O2", 5000, 100, "no", at=102)
    head = (deposit(), reserve("O1", count=200))
    tail = (reserve("O2", "no", 5000, 100), exit_)
    ordered, late = book(*head, first, second, *tail), book(*head, second, *tail)
    old = [e.to_row() for e in late.entries]
    r = feed(late, first)[0]
    assert late.snapshot() == ordered.snapshot()
    assert late.postings()["F3"].realized_pnl_e6 == 100_000
    assert [e.to_row() for e in late.entries][:len(old)] == old
    undone = {e.reverses for e in r.entries if e.reverses}
    assert undone and all(e.cause_type == "correction" for e in r.entries if e.reverses)
    late.audit()


@pytest.mark.parametrize("bad,reason", [
    (fill("F2", "O1", subaccount=3), "unsupported_subaccount"),  # N16
    (fill("F2", "NOPE"), "unknown_order"),
    (fill("F2", "O1", side="no"), "order_mismatch"),
    (fill("F2", "O1", ticker="SYN-Z"), "order_mismatch"),
    (fill("F2", "O1", price=5600), "worse_than_limit"),
    (fill("F2", "O1", count=201), "overfill"),
    (fill("F2", "O1", fee=None), "unknown_fee"),
    (fill("F2", "O1", fee=replace(FEES, fee_version_id="LATER", effective_from_ns=101)), "unknown_fee"),
    (fill("F1", "O1", price=5300), "conflicting_repeat"),
    (fill("F2", "O1", role="maker"), "order_mismatch"),  # IOC 不会成为挂单方
    (fill("F2", "O1", fee=replace(FEES, taker_rate="0")), "fee_version_conflict"),
])
def test_unusable_fill_is_isolated_and_blocks_adding(bad, reason):
    b = book(deposit(), reserve("O1"), fill("F1", "O1"))
    before = b.snapshot()
    r = feed(b, bad)[0]
    assert (r.status, r.reason) == ("quarantined", reason)
    assert b.snapshot() == before
    assert feed(b, bad)[0].status == "duplicate"
    assert feed(b, reserve("O9"))[0].reason == "blocked"
    assert any(reason in i for i in b.certification_issues())


def test_overfill_against_declared_final_count():
    b = book(deposit(), reserve("O1"), fill("F1", "O1"), closed("O1", 200))
    assert feed(b, fill("F2", "O1", 5400, 100))[0].reason == "overfill"
    b = book(deposit(), reserve("O1"), fill("F1", "O1"))
    assert feed(b, closed("O1", 100))[0].reason == "closed_below_booked"
    assert cash(b)[1] > 0


def test_blocked_book_may_still_reduce_and_review_unblocks():
    b = book(deposit(), reserve("O1"), fill("F1", "O1"), closed("O1", 200), fill("F9", "NOPE"))
    assert feed(b, reserve("O2", "no", 5000, 200))[0].status == "applied"
    assert feed(b, reserve("O3", "no", 5000, 100))[0].reason == "blocked"
    incident = b.incidents()[0].incident_id
    feed(b, Reviewed(ENV, "R1", incident, "人工核对", "ev"))
    assert feed(b, reserve("O4", "no", 5000, 100))[0].status == "applied"
    assert b.certification_issues()  # 复核不抹掉异常


# 结算


def test_n5_scalar_pays_by_value_and_rounds_down_to_precision():
    b = book(deposit(), reserve("O1"), fill("F1", "O1"), closed("O1", 200), *settle(9900))
    assert cash(b)[0] == 98_885_200 + 1_980_000
    # 官方样例：100.01 张、0.3060，应付 30.60306，直接会员到账 30.6030，余数记费用
    b = book(deposit(), reserve("O1", limit=1000, count=10_001), fill("F1", "O1", 1000, 10_001), closed("O1", 10_001))
    before, fees = cash(b)[0], b.balance("fees")
    feed(b, *settle(3060))
    assert (cash(b)[0] - before, b.balance("fees") - fees) == (30_603_000, 60)


def test_losing_settlement_books_loss_without_cash():
    b = book(deposit(), reserve("O1"), fill("F1", "O1"), closed("O1", 200), *settle(0))
    assert (cash(b), b.net_pnl_e6(), b.balance("position_cost")) == ((98_885_200, 0), -1_114_800, 0)


def test_correction_reverses_and_rebooks():
    b = book(deposit(), reserve("O1"), fill("F1", "O1"), closed("O1", 200), *settle(10_000))
    n, (known, paid) = len(b.entries), settle(0, rev=1)
    feed(b, known)
    assert cash(b)[0] == 100_885_200 and "settlement_correction_unpaid: SYN-A" in b.certification_issues()
    feed(b, paid)
    assert cash(b)[0] == 98_885_200
    undo, redo = b.entries[n:]
    assert (undo.cause_type, undo.reverses, undo.cause_id) == ("correction", b.entries[n - 1].entry_id, "SYN-A#0")
    assert (redo.cause_type, redo.cause_id) == ("settlement", "SYN-A#1")
    # 旧版迟到不改结果
    assert [r.status for r in feed(b, *settle(10_000))] == ["duplicate"] * 2
    b.audit()


def test_fill_arriving_after_settlement_is_included():
    head = deposit(), reserve("O1"), fill("F1", "O1")
    late = book(*head, closed("O1", 300), *settle(10_000), fill("F2", "O1", 5500, 100))
    assert late.snapshot() == book(*head, fill("F2", "O1", 5500, 100), closed("O1", 300), *settle(10_000)).snapshot()


def test_determined_market_takes_no_new_orders():
    b = book(deposit(), reserve("O1"), settle(10_000)[0])
    assert feed(b, reserve("O2"))[0].reason == "market_determined"


def test_clawback_beyond_cash_fails_the_run():
    b = book(deposit(2_309_400), reserve("O1"), fill("F1", "O1", 5500, 400), closed("O1", 400), *settle(10_000))
    feed(b, reserve("O2", m=market("SYN-B"), limit=9000, count=430))
    feed(b, settle(0, rev=1)[0])
    with pytest.raises(BookFailed, match="可用现金为负"):
        feed(b, settle(0, rev=1)[1])
    with pytest.raises(BookFailed):
        feed(b, deposit(mid="D9"))
    with pytest.raises(BookFailed):
        b.net_pnl_e6()
    assert b.certification_issues()


# 权益、对账、认证


def test_equity_uses_executable_depth_and_bounds_missing_quotes():
    b = book(deposit(), reserve("O1"), fill("F1", "O1"), closed("O1", 200))
    assert b.equity({}) == (98_885_200, 98_885_200 + 2 * USD)
    # 1 张可在 0.50 卖出，费 0.0175；另 1 张无深度，界为 [0, 1]
    q = {"SYN-A": (((5000, 100),), FEES)}
    assert b.equity(q) == (98_885_200 + 482_500, 98_885_200 + 482_500 + USD)
    feed(b, settle(10_000)[0])
    assert b.equity({}) == (100_885_200, 100_885_200)
    feed(b, settle(10_000)[1])
    assert b.equity({}) == (100_885_200, 100_885_200)


def test_equity_of_no_position_buys_yes_offers():
    b = book(deposit(), reserve("O1", "no", 6300, 100), fill("F1", "O1", 6300, 100, "no"), closed("O1", 100))
    # 以 0.60 买 YES 平掉 NO，得 0.40，费 0.0168
    assert b.equity({"SYN-A": (((6000, 500),), FEES)}) == (100 * USD - 386_400 + 383_200,) * 2


def test_statement_mismatch_blocks_adding():
    b = book(deposit(), reserve("O1"), fill("F1", "O1"), closed("O1", 200))
    good = Statement(ENV, "S1", 2, 98_885_200, (("SYN-A", 200),), "ev")
    assert feed(b, good)[0].status == "applied"
    r = feed(b, replace(good, statement_id="S2", cash_total_e6=98_885_100, positions=()))[0]
    assert (r.status, r.reason) == ("quarantined", "statement_mismatch")
    assert feed(b, reserve("O2"))[0].reason == "blocked"


def test_certification_requires_verified_fee_precision_and_complete_reports():
    facts = deposit(), reserve("O1"), fill("F1", "O1"), closed("O1", 200)
    assert book(*facts).certification_issues() == []
    assert book(*facts, verified=False).certification_issues() == ["account_precision_unverified"]
    guess = replace(FEES, status="scenario")
    assert book(deposit(), reserve("O1", fees=(guess,)), closed("O1", 0)).certification_issues() == ["scenario_fee: FV"]
    assert book(*facts[:3]).certification_issues() == ["order_not_final: O1"]
    assert book(*facts[:3], closed("O1", 300)).certification_issues() == ["missing_fills: O1"]
    tie = book(deposit(), reserve("O1"), fill("F1", "O1", count=100, seq=1), fill("F2", "O1", count=100, seq=1), closed("O1", 200))
    assert tie.certification_issues() == ["ambiguous_execution_order: SYN-A"]


def test_environment_and_clock_are_enforced():
    b = book(deposit())
    with pytest.raises(ValueError, match="环境"):
        b.apply(replace(deposit(mid="D1"), environment="demo"), 50)
    with pytest.raises(ValueError, match="倒退"):
        b.apply(deposit(mid="D1"), 0)
    with pytest.raises(ValueError, match="精度"):
        b.apply(deposit(50, mid="D1"), 50)
    with pytest.raises(ValueError):
        Book(ENV, 1_000, True)
    assert cash(b) == (100 * USD, 0)


def test_tiny_fills_at_cent_precision_each_cost_a_full_cent():
    """非直接会员、0.01 张一笔：返还因净费非负一直推后，每笔都付满 0.01，缓冲不能按一笔成交估。"""
    b = book(deposit(), reserve("O1", count=100), precision=10_000)
    held = cash(b)[1]
    for i in range(100):
        feed(b, fill(f"F{i}", "O1", 5500, 1))
        assert cash(b)[0] >= 100 * USD - held
    assert cash(b) == (99 * USD, 0)


# 随机序列：到达顺序不改最终账；与独立算法一致；余额从不为负


def scenario(rng, precision):
    """两市场、两分片，正反方向混合，含部分成交、撤单与结算更正。"""
    b, orders, fills = Book(ENV, precision, True), [], []
    base = [deposit(rng.choice((3, 8, 60)) * USD), deposit(rng.choice((3, 60)) * USD, 0, "D1")]
    feed(b, *base)
    for i in range(14):
        m = market(*rng.choice((("SYN-A", 2), ("SYN-B", 0))), step=rng.choice((1,)))
        r = reserve(f"O{i}", rng.choice(("yes", "no")), rng.randrange(100, 9900), rng.randrange(1, 500), m, reduce=True)
        got = feed(b, r)[0]
        base.append(r)
        if got.status != "applied":
            continue
        left, done = got.approved_count_e2, 0
        for _ in range(rng.randrange(4)):
            c = rng.randint(0, left)
            if c:
                worse = r.intent.limit_yes_e4
                p = rng.randint(max(1, worse - 900), worse) if r.intent.outcome_side == "yes" else rng.randint(worse, min(9999, worse + 900))
                n = len(fills)
                f = fill(f"F{n}", r.intent.intent_id, p, c, r.intent.outcome_side, 100 + n // 3, n, m.ticker)
                fills.append(f)
                feed(b, f)
                base.append(f)
                left, done = left - c, done + c
        orders.append(closed(r.intent.intent_id, done, "cancelled"))
        if rng.random() < 0.7:
            feed(b, orders[-1])
            base.append(orders[-1])
    tail = [c for c in orders if c not in base]
    for t in ("SYN-A", "SYN-B"):
        tail += [*settle(rng.choice((0, 10_000, 3333)), 0, t)]
    feed(b, *tail)
    return b, base + tail, fills


def oracle_cash(facts, precision):
    """不跟踪持仓：两边各付全价，每配成一对得 1 美元，净余按结算值支付，费用逐单累积。"""
    total, paid, counts, acc, value = 0, 0, defaultdict(lambda: [0, 0]), defaultdict(int), {}
    fills = sorted((f.fill for f in facts if type(f) is FillBooking), key=lambda f: (f.exec_at_ns, f.exec_seq))
    for f in fills:
        own = f.yes_price_e4 if f.outcome_side == "yes" else 10_000 - f.yes_price_e4
        counts[f.ticker][f.outcome_side == "no"] += f.count_e2
        gross = own * f.count_e2
        fee = ceil(Fraction(7, 100) * f.count_e2 * f.yes_price_e4 * (10_000 - f.yes_price_e4) / 10_000)
        out = -(-(gross + fee) // precision) * precision
        acc[f.intent_id] += out - gross - fee
        back = min(acc[f.intent_id], out - gross) // precision * precision
        acc[f.intent_id] -= back
        paid += out - back
    for f in facts:
        if type(f) is CashMove:
            total += f.amount_e6
        elif type(f) is Determination:
            value[f.ticker] = f.yes_value_e4
    for t, (y, n) in counts.items():
        total += min(y, n) * 10_000 + (max(y - n, 0) * value[t] + max(n - y, 0) * (10_000 - value[t])) // precision * precision
    return total - paid


@pytest.mark.parametrize("precision", [100, 10_000])
def test_random_sequences_match_oracle_in_any_arrival_order(precision):
    booked = 0
    for seed in range(60):
        rng = random.Random(seed)
        b, facts, fills = scenario(rng, precision)
        booked += len(fills)
        b.audit()
        assert not b.incidents()
        assert sum(cash(b)) + sum(cash(b, 0)) == oracle_cash(facts, precision), seed
        assert cash(b)[1] == cash(b, 0)[1] == 0
        # 意图按原次序，其余任意次序到达并各重复一次。缩量依赖当时现金，这里固定为已批准数量
        first = [f for f in facts if type(f) is CashMove]
        for f in facts:
            if type(f) is Reserve and (o := b.order(f.intent.intent_id)):
                first.append(replace(f, intent=replace(f.intent, count_e2=o.approved_e2), allow_reduce=False))
        rest = [f for f in facts if type(f) not in (CashMove, Reserve)] * 2
        rng.shuffle(rest)
        rich = [replace(f, amount_e6=f.amount_e6 + 5_000 * USD) if type(f) is CashMove else f for f in first]
        want, got = book(*rich, *(f for f in facts if type(f) not in (CashMove, Reserve)), precision=precision), book(*rich, *rest, precision=precision)
        assert got.snapshot() == want.snapshot(), seed
        got.audit()
    assert booked > 500


def test_same_facts_give_identical_journal():
    _, facts, _ = scenario(random.Random(7), 100)
    a, b = book(*facts), book(*facts)
    assert [e.to_row() for e in a.entries] == [e.to_row() for e in b.entries]


@pytest.mark.parametrize("precision", [100, 10_000])
def test_reserves_are_sufficient_with_no_spare_cash_in_any_order(precision):
    """预留后把可用现金全部转走，成交与终态以任意次序到达，可用现金始终不为负。"""
    crossed = 0
    for seed in range(400):
        rng = random.Random(seed)
        b, rest, n = book(deposit(50 * USD), precision=precision), [], 0
        for i in range(rng.randrange(2, 6)):
            side, limit = rng.choice(("yes", "no")), rng.randrange(1, 10_000)
            r = reserve(f"O{i}", side, limit, rng.randrange(1, 300))
            if feed(b, r)[0].status != "applied":
                continue
            left = r.intent.count_e2
            total = 0
            while left and rng.random() < 0.8:
                c = rng.choice((1, rng.randint(1, left)))
                p = limit if rng.random() < 0.5 else rng.randint(1, limit) if side == "yes" else rng.randint(limit, 9999)
                rest.append(fill(f"F{n}", f"O{i}", p, c, side, rng.randrange(20, 60), n))
                n, left, total = n + 1, left - c, total + c
            rest.append(closed(f"O{i}", total))
        rest += settle(rng.choice((0, 10_000, 3333, 9_999)))
        crossed += len({f.fill.outcome_side for f in rest if type(f) is FillBooking}) == 2
        if b.shard(2).available_e6:
            feed(b, CashMove(ENV, "W", "external_flow", 2, -(b.shard(2).available_e6 // precision * precision), "ev"))
        rng.shuffle(rest)
        for k, f in enumerate(rest):
            feed(b, f)
            if spare := b.shard(2).available_e6 // precision * precision:  # 每一步都把新得的余款转走
                feed(b, CashMove(ENV, f"W{k}", "external_flow", 2, -spare, "ev"))
        b.audit()
        assert b.shard(2).reserved_e6 == 0
    assert crossed > 50


def test_results_for_markets_never_traded_are_harmless_but_remembered():
    b = book(deposit(), *settle(10_000))
    assert not b.blocked and b.certification_issues() == []
    assert feed(b, reserve("O1"))[0].reason == "market_determined"


# 独立复查发现的缺陷与薄弱处


def held_long():
    return deposit(), reserve("O1", count=300), fill("F1", "O1", 5500, 300), closed("O1", 300)


def test_settlement_cash_is_held_while_an_exit_may_still_have_filled():
    """平仓单未终态时结算到账：它若早已成交，这笔结算款就不属于自己。"""
    b = book(deposit(1_800_000), *held_long()[1:], reserve("N", "no", 6000, 300))
    assert b.order("N").reserved_e6 == 0
    feed(b, *settle(10_000))
    assert b.order("N").reserved_e6 == 1_280_500  # 3 × (0.4 + 0.0168) + 0.0301，NO 的结算值为 0
    assert feed(b, reserve("B", m=market("SYN-B"), limit=9000, count=330))[0].reason == "insufficient_shard_cash"
    feed(b, fill("F2", "N", 6000, 300, "no", at=150), closed("N", 300))
    assert (b.positions(), cash(b)) == ({}, (1_800_000 - 1_702_000 + 1_749_600, 0))


def test_break_even_flip_with_zero_fee_is_booked():
    free = replace(FEES, fee_version_id="ZERO", taker_rate="0")
    b = book(deposit(), reserve("O1", limit=5000, count=100, fees=(free,)), fill("F1", "O1", 5000, 100, fee=free))
    r = feed(b, reserve("O2", "no", 5000, 200, fees=(free,)), fill("F2", "O2", 5000, 200, "no", fee=free))[1]
    assert (r.status, b.positions(), b.balance("position_cost")) == ("applied", {"SYN-A": -100}, 500_000)
    b.audit()


def test_reserve_with_other_rates_under_a_known_version_is_isolated():
    b = book(deposit(), reserve("O1"))
    assert feed(b, reserve("O2", fees=(replace(FEES, taker_rate="0.01"),)))[0].reason == "fee_version_conflict"
    assert b.order("O2") is None and b.blocked


def test_later_known_end_of_a_fee_version_is_not_a_conflict():
    ended = replace(FEES, effective_to_ns=900)
    b = book(deposit(), reserve("O1"), fill("F1", "O1", fee=ended))
    assert b.postings() and not b.incidents()
    # 重复回报另查到的费率不同，仍是同一笔成交
    assert [r.status for r in feed(b, fill("F1", "O1"), fill("F1", "O1", fee=None))] == ["duplicate"] * 2


def test_fee_other_than_reserved_is_booked_and_reported():
    for taker, code in (("0.14", "fee_above_reserved"), ("0.05", "fee_version_changed")):
        b = book(deposit(), reserve("O1"), fill("F1", "O1", fee=replace(FEES, fee_version_id="NEW", taker_rate=taker)))
        assert [i.code for i in b.incidents()] == [code] and b.postings() and b.blocked


@pytest.mark.parametrize("at,code", [(0, "filled_before_decision"), (1_001, "filled_after_validity")])
def test_fill_outside_the_order_lifetime_is_booked_and_reported(at, code):
    b = book(deposit(), reserve("O1"), fill("F1", "O1", at=at))
    assert [i.code for i in b.incidents()] == [code] and b.postings() and b.blocked


@pytest.mark.parametrize("tif,close", [
    ("fok", closed("O1", 200, "cancelled")), ("fok", closed("O1", 200, "fok_unfilled")), ("ioc", closed("O1", 200, "rejected")),
    ("ioc", closed("O1", 200, "filled")), ("ioc", closed("O1", 401, "filled")),
])
def test_final_report_that_contradicts_itself_keeps_the_reserve(tif, close):
    b = book(deposit(), reserve("O1", tif=tif), fill("F1", "O1"))
    held = cash(b)[1]
    assert feed(b, close)[0].reason == "closed_count_invalid"
    assert (cash(b)[1], b.order("O1").final_e2) == (held, None)


def test_count_must_follow_market_step():
    b = book(deposit(), reserve("O1", m=market(step=100)))
    assert feed(b, fill("F1", "O1", count=150))[0].reason == "order_mismatch"
    assert feed(b, closed("O1", 150))[0].reason == "closed_count_invalid"


def test_resting_order_reserves_at_the_higher_of_both_roles():
    dear = replace(FEES, fee_version_id="M", maker_rate="0.2")
    b = book(deposit(), reserve("O1", tif="gtc", fees=(dear,)))
    assert cash(b)[1] == 2_200_000 + 198_000 + 40_100
    assert feed(b, reserve("O2", tif="gtc", fees=(replace(dear, fee_version_id="N", maker_rate=None),)))[0].reason == "unknown_fee"


def test_scenario_fee_seen_only_on_the_fill_is_reported():
    guess = replace(FEES, fee_version_id="GUESS", status="scenario")
    assert "scenario_fee: GUESS" in book(deposit(), reserve("O1"), fill("F1", "O1", fee=guess)).certification_issues()


def test_unfinished_settlement_is_never_certifiable():
    known, paid = settle(10_000)
    assert book(*held_long(), paid).certification_issues() == ["paid_without_result: SYN-A"]
    assert book(*held_long(), known).certification_issues() == ["settlement_unpaid: SYN-A"]
    assert book(*held_long(), known, paid).certification_issues() == []
    assert book(*held_long(), known, paid, settle(0, rev=1)[1]).certification_issues() == ["paid_without_result: SYN-A"]
    assert book(*held_long(), known, paid, settle(0, rev=1)[0]).certification_issues() == ["settlement_correction_unpaid: SYN-A"]
    assert book(*held_long(), known, paid, *settle(0, rev=1)).certification_issues() == []


def test_equity_reflects_announced_correction_before_payment():
    b = book(*held_long(), *settle(10_000), settle(0, rev=1)[0])
    assert b.equity({}) == (98_298_000, 98_298_000)
    feed(b, settle(0, rev=1)[1])
    assert b.equity({}) == (98_298_000, 98_298_000)


def test_equity_exit_fee_accumulates_across_levels():
    b = book(*held_long())
    # 0.55 逐档各 1 张：费 0.0174、0.0173、0.0173，与一次卖出 3 张相同
    assert b.equity({"SYN-A": (((5500, 100),) * 3, FEES)}) == (98_298_000 + 1_650_000 - 52_000,) * 2


@pytest.mark.parametrize("patch", [
    {"cash_total_e6": 98_298_100}, {"positions": ()}, {"positions": (("SYN-A", -300),)},
    {"positions": (("SYN-A", 300), ("SYN-Z", 1))},
])
def test_each_statement_difference_is_caught(patch):
    good = Statement(ENV, "S1", 2, 98_298_000, (("SYN-A", 300),), "ev")
    assert feed(book(*held_long()), good)[0].status == "applied"
    assert feed(book(*held_long()), replace(good, **patch))[0].status == "quarantined"


def test_review_of_unknown_incident_does_nothing():
    b = book(deposit(), fill("F9", "NOPE"))
    assert feed(b, Reviewed(ENV, "R1", "other", "n", "ev"))[0].reason == "unknown_incident" and b.blocked


def test_adjustment_counts_as_profit_but_deposit_does_not():
    assert book(deposit(), CashMove(ENV, "A1", "adjustment", 2, 500, "ev")).net_pnl_e6() == 500


def test_duplicates_do_not_advance_the_clock():
    b = book(deposit(), fill("F9", "NOPE"))
    at = b.last_at_ns
    b.apply(fill("F9", "NOPE"), 10**6)
    b.apply(deposit(), 10**6)
    assert b.last_at_ns == at


@pytest.mark.parametrize("damage,match", [
    (lambda b: b.entries.append(b.entries[0]), "余额与分录"),
    (lambda b: b.entries.append(replace(next(e for e in b.entries if e.cause_type == "fill"), entry_id="E0000000999")), "多条有效分录"),
    (lambda b: b.entries.append(replace(b.entries[0], reverses="E0000000999")), "冲销"),
    (lambda b: b._markets["SYN-A"].fills.pop(), "已接受成交"),
    (lambda b: b._markets["SYN-A"].fold.lots.pop(), "剩余批次"),
    (lambda b: b._expected.__setitem__(2, 1), "应有"),
    (lambda b: b._markets["SYN-A"].orders.append(b._orders["O1"]) or setattr(b._orders["O1"], "final", 400), "冻结"),
])
def test_audit_catches_each_kind_of_damage(damage, match):
    b = book(*held_long())
    b.audit()
    damage(b)
    with pytest.raises(BookFailed, match=match):
        b.audit()
    assert b.failed


def test_running_cash_check_is_independent_of_entries():
    b = book(*held_long())
    b._balances[2]["cash_available"] += 1
    with pytest.raises(BookFailed, match="应有"):
        feed(b, deposit(mid="D9"))


BAD_ACCOUNTS = [
    (ENV, 100, "false"), (ENV, 100, "true"), (ENV, 100, 1), (ENV, 100, 0), (ENV, 100, None),  # 不得按真假转换
    (ENV, 10_000.0, True), (ENV, 100.0, False), (ENV, "100", True), (ENV, True, True), (None, 100, True), ("", 100, True),
]


@pytest.mark.parametrize("config", BAD_ACCOUNTS, ids=str)
def test_account_settings_are_not_coerced(config):
    with pytest.raises(ValueError):
        Book(*config)


@pytest.mark.parametrize("level", [(5000.0, 100), (5000, 100.0), (True, 100), (5000, -1), (0, 100), (10_000, 100)], ids=str)
def test_equity_rejects_malformed_depth(level):
    with pytest.raises(ValueError):
        book(*held_long()).equity({"SYN-A": ((level,), FEES)})


def recount(n, rev=1, oid="O1"):
    return CloseCorrected(ENV, oid, rev, n, "人工查单后更正", "ev-review")


def test_order_wrongly_declared_unfilled_can_be_corrected_with_review_evidence():
    b = book(deposit(), reserve("O1"), closed("O1", 0, "rejected"))
    assert feed(b, fill("F1", "O1"))[0].reason == "overfill"
    feed(b, recount(200))
    # 2 × 0.55 + 0.03465 + 201 步缓冲
    assert (cash(b)[1], b.order("O1").final_e2) == (1_100_000 + 34_650 + 20_100, 200)
    assert feed(b, fill("F1", "O1"))[0].status == "applied"
    assert (cash(b), b.positions()) == ((98_885_200, 0), {"SYN-A": 200})
    assert "close_corrected: O1" in b.certification_issues() and b.blocked  # 原异常仍须单独复核
    b.audit()


def test_overstated_count_can_be_lowered_to_release_the_reserve():
    b = book(deposit(), reserve("O1"), fill("F1", "O1"), closed("O1", 300))
    assert cash(b)[1] > 0
    feed(b, recount(200))
    assert cash(b)[1] == 0 and not any("missing" in i for i in b.certification_issues())


def test_latest_correction_wins_in_any_order():
    head = deposit(), reserve("O1"), fill("F1", "O1"), closed("O1", 200)
    a, b = book(*head, recount(300), recount(400, 2)), book(*head, recount(400, 2), recount(300))
    assert a.snapshot() == b.snapshot() and a.order("O1").final_e2 == 400
    assert feed(a, recount(300))[0].status == "duplicate"


@pytest.mark.parametrize("facts,n,reason", [
    ((), 200, "order_not_final"),
    ((fill("F1", "O1"), closed("O1", 300)), 100, "closed_below_booked"),
    ((closed("O1", 0),), 401, "closed_count_invalid"),
])
def test_unfounded_correction_is_isolated(facts, n, reason):
    b = book(deposit(), reserve("O1"), *facts)
    before = b.snapshot()
    assert feed(b, recount(n))[0].reason == reason and b.snapshot() == before


def test_correction_respects_step_and_fok():
    assert feed(book(deposit(), reserve("O1", m=market(step=100)), closed("O1", 0)), recount(150))[0].reason == "closed_count_invalid"
    assert feed(book(deposit(), reserve("O1", tif="fok"), closed("O1", 0)), recount(200))[0].reason == "closed_count_invalid"


def test_correction_without_cash_left_voids_the_run():
    """已释放的预留若已花掉，补回时现金不足，不能装作没有发生。"""
    b = book(deposit(2_309_400), reserve("O1"), closed("O1", 0), CashMove(ENV, "W", "external_flow", 2, -2_309_400, "ev"))
    with pytest.raises(BookFailed, match="可用现金为负"):
        feed(b, recount(200))


def test_reopened_order_keeps_its_place_in_the_closing_queue():
    b = book(*held_long(), reserve("A", "no", 6000, 300), closed("A", 0), reserve("B", "no", 6000, 300))
    feed(b, recount(300, oid="A"))
    # A 提交在先，平仓额度仍归 A，只占缓冲；B 改为全额占用
    assert (b.order("A").reserved_e6, b.order("B").reserved_e6) == (30_100, 1_280_500)


EARLY, LATE = replace(FEES, effective_to_ns=500), replace(FEES, taker_rate="0.01", effective_from_ns=500)


@pytest.mark.parametrize("fees", [(EARLY, LATE), (LATE, EARLY)], ids=["正序", "反序"])
def test_one_request_cannot_carry_two_rates_under_one_version(fees):
    b = book(deposit())
    before, r = b.snapshot(), reserve("O1", fees=fees)
    assert feed(b, r)[0].reason == "fee_version_conflict"
    assert b.snapshot() == before and b.order("O1") is None and b.blocked
    with pytest.raises(FeeUnknown):
        b.quote(r.intent, fees)
    # 被拒的请求不留下费率，正确的版本照常可用
    feed(b, Reviewed(ENV, "R1", b.incidents()[0].incident_id, "n", "ev"))
    assert [x.status for x in feed(b, reserve("O2"), fill("F1", "O2"))] == ["applied"] * 2


def test_same_rate_in_adjacent_intervals_of_one_version_is_accepted():
    b = book(deposit(), reserve("O1", fees=(EARLY, replace(FEES, taker_rate="0.070", effective_from_ns=500))))
    assert b.order("O1") and not b.incidents()


def test_overlapping_versions_are_ambiguous_and_refused():
    other = replace(FEES, fee_version_id="B", effective_from_ns=400)
    for fees in ((EARLY, other), (other, EARLY)):
        assert feed(book(deposit()), reserve("O1", fees=fees))[0].reason == "unknown_fee"


def rates(first_ends, second_starts, second_rate):
    return replace(FEES, effective_to_ns=first_ends), replace(FEES, fee_version_id="NEXT", taker_rate=second_rate, effective_from_ns=second_starts)


@pytest.mark.parametrize("fees", [
    rates(500, 501, "0.14"),  # 中间缺 1 纳秒
    rates(1_000, 1_001, "0.14"),  # 只缺有效期最后一刻
    rates(1_000, 1_000, "0.14")[:1],
    rates(501, 500, "0.14"),  # 重叠 1 纳秒
    (replace(FEES, effective_from_ns=2),),  # 决策时刻早于生效 1 纳秒
])
def test_one_nanosecond_of_unknown_fee_freezes_nothing(fees):
    b = book(deposit(), reserve("O0", m=market("SYN-B")))
    before, r = b.snapshot(), reserve("O1", fees=fees)
    with pytest.raises(FeeUnknown):
        b.quote(r.intent, fees)
    assert feed(b, r)[0].reason == "unknown_fee" and b.snapshot() == before


@pytest.mark.parametrize("ends", [
    2, 500,
    1_000,  # 恰在最后一刻换费率，该刻仍可能成交
    1_001,  # 有效期后才换：调用方多给的段也按最高费率占用，宁多勿少
])
def test_quote_and_reserve_agree_when_the_rate_changes_at_the_edge(ends):
    fees = rates(ends, ends, "0.14")
    alone = book(deposit(), reserve("O1", fees=(replace(FEES, taker_rate="0.14"),))).order("O1").reserved_e6
    for order in (fees, fees[::-1]):
        b, r = book(deposit()), reserve("O1", fees=order)
        quoted = b.quote(r.intent, order)
        assert feed(b, r)[0].status == "applied" and quoted == b.order("O1").reserved_e6 == alone


ONCE = {"元组": tuple, "列表": list, "迭代器": iter, "生成器": lambda x: (t for t in x)}


@pytest.mark.parametrize("wrap", ONCE.values(), ids=ONCE)
@pytest.mark.parametrize("fees", [(FEES,), (EARLY, replace(LATE, fee_version_id="NEXT", taker_rate="0.14"))], ids=["单段", "跨版本"])
def test_quote_reads_the_fees_once_and_equals_the_reserve(fees, wrap):
    """只能读一次的输入不得被当成零费率（G3-LED-05）。"""
    b, r = book(deposit()), reserve("O1", fees=fees)
    before = b.snapshot()
    quoted = b.quote(r.intent, wrap(fees))
    assert b.snapshot() == before
    feed(b, r)
    # 本金 4 × 0.55 与缓冲 401 步之外必须含费用
    assert quoted == b.order("O1").reserved_e6 > 2_200_000 + 40_100


@pytest.mark.parametrize("wrap", ONCE.values(), ids=ONCE)
@pytest.mark.parametrize("fees", [(EARLY, LATE), (LATE, EARLY), ()], ids=["正序冲突", "反序冲突", "空"])
def test_quote_refuses_bad_fees_however_they_are_passed(fees, wrap):
    b = book(deposit(), reserve("O0", m=market("SYN-B")))
    before = b.snapshot()
    with pytest.raises(FeeUnknown):
        b.quote(reserve("O1").intent, wrap(fees))
    assert b.snapshot() == before


# 逐市场估值


def test_values_add_up_to_equity_and_keep_negative_corrections():
    b = book(deposit())
    for name in "ABCD":
        m = market(f"SYN-{name}")
        feed(b, reserve(name, m=m, count=200), fill(f"F{ord(name)}", name, ticker=m.ticker), closed(name, 200, "filled"))
    feed(b, settle(10_000, ticker="SYN-A")[0])  # 公布未到账
    feed(b, *settle(10_000, ticker="SYN-B"), settle(0, 1, "SYN-B")[0])  # 到账 2 美元后更正为 0，尚未收回
    feed(b, *settle(10_000, ticker="SYN-C"))  # 到账且无差额
    free = FeeTerms("F0", "0", "0", 0, None, "verified")
    quotes = {"SYN-D": (((5000, 150),), free)}  # 深度只够 1.5 张，余 0.5 张界为 [0, 0.5]
    got = b.values(quotes)
    assert got == {"SYN-A": (2 * USD, 2 * USD), "SYN-B": (-2 * USD, -2 * USD), "SYN-C": (0, 0), "SYN-D": (750_000, 1_250_000)}
    total = sum(b.cash_totals().values())
    assert b.equity(quotes) == (total + 750_000, total + 1_250_000)


def test_values_of_a_failed_book_are_refused():
    b = book(deposit())
    b.failed = "x"
    for read in (b.values, b.equity):
        with pytest.raises(BookFailed):
            read({})
