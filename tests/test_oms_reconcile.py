"""双端对账：模拟交易所自己的委托记录，与订单状态机、账本逐单逐笔比对。金额由交易所一侧的成交独立重算。"""

import dataclasses

import pytest
from replay_stubs import ENV, MS
from test_oms_ledger import CASH, TICKER, Fixed, chain_intent, event, make, market, run  # noqa: F401 夹具

from kqr.ledger.types import CancelRequested, CashMove, Fill, OrderClosed
from kqr.oms.reconcile import Receipts, reconcile, settlement_scope
from kqr.oms.replay_account import ReplayAccount
from kqr.replay.api import Kind


def gtc(**patch):
    return dataclasses.replace(chain_intent(tif="gtc"), valid_until_ns=4900 * MS, **patch)


def cancel(at=3000, name="i1"):
    return {at * MS: (CancelRequested(ENV, name, "user"),)}


@pytest.mark.parametrize("intents, later, gtc_mode", [
    ((chain_intent(),), None, "reject"),
    ((gtc(),), cancel(), "rest"),
    ((gtc(),), None, "rest"),  # 到期
    ((gtc(),), None, "reject"),  # 拒收
    ((dataclasses.replace(chain_intent(), limit_yes_e4=5000),), None, "reject"),  # 零成交
    ((dataclasses.replace(chain_intent(), intent_id="a", count_e2=200), dataclasses.replace(chain_intent(), intent_id="b", outcome_side="no", limit_yes_e4=5500, count_e2=100)), None, "reject"),
])  # fmt: skip
@pytest.mark.parametrize("until", [1, 3])
def test_both_sides_agree(make, intents, later, gtc_mode, until):  # noqa: F811
    """分别停在未结算与已到账。资金含一笔途中入金与一笔调整。"""
    account = make()
    moves = [event(n, 1500, 1500, Kind.FUNDS_AVAILABLE, CashMove(ENV, kind, kind, 0, amount, "x"), "cash")
             for n, (kind, amount) in enumerate([("external_flow", 7_000_000), ("adjustment", -3_000)])]  # fmt: skip
    _, venue = run([*market()[:until], *moves], *intents, later=later, gtc=gtc_mode, account=account)
    assert venue.records() and reconcile(venue.records(), account) == ()


def test_refused_order_is_not_expected_at_the_venue(make):  # noqa: F811
    account = make(order_e6=1)
    _, venue = run(market(), chain_intent(), account=account)
    assert venue.records() == () and reconcile((), account) == ()


def lossy(drop=None, change=lambda r: r):
    def watch(self, report, now_ns):
        if not (drop and drop(report)):
            ReplayAccount.on_report(self, change(report), now_ns)
    return watch


def test_lost_close_keeps_the_order_open_here(make):  # noqa: F811
    account = make(lossy(lambda r: isinstance(r.body, OrderClosed)))
    _, venue = run(market(), chain_intent(), account=account)
    assert reconcile(venue.records(), account) == ("reserved:i1", "state:i1")


def test_lost_fill_shows_in_count_fills_position_and_cash(make):  # noqa: F811
    account = make(lossy(lambda r: isinstance(r.body, Fill)))
    _, venue = run(market()[:1], chain_intent(), account=account)
    assert reconcile(venue.records(), account) == ("filled:i1", "fills:i1", "reserved:i1", "state:i1", f"position:{TICKER}", "cash:0")


def test_wrong_price_and_wrong_reason_are_found(make):  # noqa: F811
    def change(r):
        if isinstance(r.body, Fill):
            return dataclasses.replace(r, body=dataclasses.replace(r.body, yes_price_e4=5300))
        return dataclasses.replace(r, body=dataclasses.replace(r.body, reason="cancelled")) if isinstance(r.body, OrderClosed) else r

    account = make(lossy(change=change))
    _, venue = run(market(), chain_intent(), account=account)
    assert reconcile(venue.records(), account) == ("fills:i1", "reason:i1", "cash:0")


def test_order_known_to_one_side_only(make):  # noqa: F811
    account = make()
    _, venue = run(market(), chain_intent(), account=account)
    (record,) = venue.records()
    stranger = dataclasses.replace(record, intent=dataclasses.replace(record.intent, intent_id="zz"))
    assert "not_at_venue:i1" in reconcile((), account)
    assert "unknown_here:zz" in reconcile((record, stranger), account)


def unfilled(name="i1", **patch):
    return dataclasses.replace(chain_intent(), intent_id=name, limit_yes_e4=5000, **patch)


@pytest.mark.parametrize("field, value", [
    ("environment", "replay"), ("outcome_side", "no"), ("limit_yes_e4", 4900), ("tif", "fok"), ("valid_until_ns", 2001 * MS), ("count_e2", 300),
    ("subaccount", 1), ("market", {"ticker": "KXSYN-B"}), ("market", {"exchange_index": 1}), ("market", {"event_ticker": "OTHER"}),
])  # fmt: skip
def test_same_id_with_other_terms_is_found_even_without_any_fill(make, field, value):  # noqa: F811
    """G6-OMS-18：零成交、正常了结，持仓与现金都一样，只有条款不同。"""
    account = make()
    _, venue = run(market(), unfilled(), account=account)
    (record,) = venue.records()
    assert record.filled_e2 == 0 and reconcile([record], account) == ()
    value = dataclasses.replace(record.intent.market, **value) if field == "market" else value
    other = dataclasses.replace(record, intent=dataclasses.replace(record.intent, **{field: value}))
    assert reconcile([other], account) == (f"terms.{field}:i1",)
    for pair in ([record, other], [other, record]):  # 后一份不得覆盖前一份
        assert reconcile(pair, account) == ("duplicate:i1", f"terms.{field}:i1")


def test_terms_kept_by_the_ledger_are_checked_too(make, monkeypatch):  # noqa: F811
    account = make()
    _, venue = run(market(), unfilled(), account=account)
    real = account.ledger.intents()
    monkeypatch.setattr(type(account.ledger), "intents", lambda self: {i: dataclasses.replace(x, limit_yes_e4=4900) for i, x in real.items()})
    assert reconcile(venue.records(), account) == ("ledger_terms.limit_yes_e4:i1",)


def test_repeated_record_is_reported(make):  # noqa: F811
    account = make()
    _, venue = run(market(), chain_intent(), account=account)
    assert reconcile(venue.records() * 2, account) == ("duplicate:i1",)


def test_shrunk_order_is_compared_by_the_approved_count(make):  # noqa: F811
    account = make(order_e6=1_200_000)
    account._allow_reduce = True
    _, venue = run(market(), chain_intent(), account=account)
    order = account.oms.order("i1")
    assert venue.record("i1").intent.count_e2 == order.count_e2 < order.intent.count_e2 == 400 and reconcile(venue.records(), account) == ()


def test_open_quantity_is_compared(make):  # noqa: F811
    account = make(lossy(lambda r: isinstance(r.body, OrderClosed)))
    _, venue = run(market(), gtc(), gtc="rest", account=account)
    (record,) = venue.records()
    resting = dataclasses.replace(record, closed_reason=None, open_e2=200)
    assert reconcile([resting], account) == ()
    assert reconcile([dataclasses.replace(resting, open_e2=100)], account) == ("open:i1",)


def test_intents_are_indexed_once(make, monkeypatch):  # noqa: F811
    """G6-OMS-20：逐笔复制全部委托会使大批量对账成平方增长。"""
    account = make(inflight_orders=100)
    _, venue = run(market(), *(dataclasses.replace(chain_intent(), intent_id=f"i{n}", count_e2=1) for n in range(40)), account=account)
    calls, real = [], type(account.ledger).intents
    monkeypatch.setattr(type(account.ledger), "intents", lambda self: calls.append(1) or real(self))
    assert len(account.ledger.accepted_fills()) == 40 and reconcile(venue.records(), account) == () and calls == [1]


def test_open_alert_is_a_difference(make):  # noqa: F811
    account = make()
    _, venue = run(market(), chain_intent(), account=account)
    with account.oms._tx():
        account.oms._alert("daily_loss", "oms:pnl")
    assert reconcile(venue.records(), account) == ("alert:daily_loss",)


# ---- 独立凭据（G6-OMS-21）----

T = TICKER
HAND = Receipts(  # 手算：2 张，成交价 0.54，费率 0.07；0.07×2×0.54×0.46=0.034776，按 0.0001 向上取整为 0.0348
    fees={"i1:2": (0, 34_800)}, settlements={T: (0, 10_000)}, moves={"initial:0": ("external_flow", 0, CASH)},
)  # fmt: skip


def settled(account, events=None):
    _, venue = run(market() if events is None else events, chain_intent(), account=account)
    return venue.records()


def test_independent_receipts_agree_with_hand_calculation(make):  # noqa: F811
    account = make()
    assert reconcile(settled(account), account, HAND) == ()


def test_wrong_fee_rate_here_is_located_only_by_receipts(make, monkeypatch):  # noqa: F811
    """本方费率错成 0.08：0.039744 取整为 0.0398，多收 5,000。没有凭据时两边同错，查不出来。"""
    monkeypatch.setattr("test_oms_ledger.Fixed", lambda _: Fixed("0.08"))
    account = make()
    records = settled(account)
    assert reconcile(records, account) == () and reconcile(records, account, HAND) == ("fee:i1:2:+5000", "cash:0")


def test_missed_settlement_correction_is_located_only_by_receipts(make):  # noqa: F811
    """对方把结果由 1 更正为 0，本方没有收到：多记 2 张共 2 美元。"""
    account = make()
    records, theirs = settled(account), dataclasses.replace(HAND, settlements={T: (1, 0)})
    assert reconcile(records, account) == () and reconcile(records, account, theirs) == (f"settlement:{T}:+2000000", "cash:0")


def test_correction_with_the_same_value_is_still_a_difference(make):  # noqa: F811
    account = make()
    assert reconcile(settled(account), account, dataclasses.replace(HAND, settlements={T: (1, 10_000)})) == (f"settlement:{T}:+0",)


def test_payment_we_have_not_booked_is_found(make):  # noqa: F811
    account = make()
    assert reconcile(settled(account, market()[:2]), account, HAND) == (f"settlement:{T}:-2000000", f"position:{T}", "cash:0")


@pytest.mark.parametrize("theirs, expected", [
    ({"fees": {}}, ("fee:i1:2:+34800", "cash:0")),
    ({"fees": {**HAND.fees, "other": (0, 100)}}, ("fee:other:-100", "cash:0")),
    ({"fees": {"i1:2": (1, 34_800)}}, ("fee:i1:2:+0", "cash:0", "cash:1")),
    ({"moves": {"initial:0": ("external_flow", 0, CASH - 100)}}, ("move:initial:0:+100", "cash:0")),
    ({"moves": {**HAND.moves, "fee-refund": ("adjustment", 0, 100)}}, ("move:fee-refund:-100", "cash:0")),
])  # fmt: skip
def test_each_single_tampered_receipt_is_located(make, theirs, expected):  # noqa: F811
    account = make()
    assert reconcile(settled(account), account, dataclasses.replace(HAND, **theirs)) == expected


def test_offsetting_errors_do_not_hide_each_other(make):  # noqa: F811
    """费用多 100、入金也多 100，总现金恰好相同，仍须逐项报出。"""
    account = make()
    theirs = dataclasses.replace(HAND, fees={"i1:2": (0, 34_900)}, moves={"initial:0": ("external_flow", 0, CASH + 100)})
    assert reconcile(settled(account), account, theirs) == ("fee:i1:2:-100", "move:initial:0:-100")


def funded(account, **moves):
    """途中另有几笔资金，按本方所记的种类与金额入账。"""
    extra = [event(n, 1500, 1500, Kind.FUNDS_AVAILABLE, CashMove(ENV, name, kind, 0, amount, "x"), "cash") for n, (name, (kind, amount)) in enumerate(moves.items())]
    records = settled(account, [*market(), *extra])
    return records, account.external_flow_e6 - CASH, account.ledger.net_pnl_e6()


def told(**moves):
    return dataclasses.replace(HAND, moves={**HAND.moves, **{name: (kind, 0, amount) for name, (kind, amount) in moves.items()}})


FLOW, ADJUST, M, TRADED = "external_flow", "adjustment", 1_000_000, 2_000_000 - 1_114_800


@pytest.mark.parametrize("ours, theirs, diffs, inflow, pnl", [
    ({"a": (FLOW, M)}, {"a": (FLOW, M)}, (), M, TRADED),
    ({"a": (ADJUST, M)}, {"a": (ADJUST, M)}, (), 0, TRADED + M),
    ({"a": (ADJUST, M)}, {"a": (FLOW, M)}, ("move_type:a:adjustment/external_flow",), 0, TRADED + M),
    ({"a": (FLOW, M)}, {"a": (ADJUST, M)}, ("move_type:a:external_flow/adjustment",), M, TRADED),
    ({"a": (ADJUST, M), "b": (FLOW, M)}, {"a": (FLOW, M), "b": (ADJUST, M)},
     ("move_type:a:adjustment/external_flow", "move_type:b:external_flow/adjustment"), M, TRADED + M),
    ({"a": (ADJUST, M)}, {"a": (FLOW, M + 100)}, ("move:a:-100", "move_type:a:adjustment/external_flow", "cash:0"), 0, TRADED + M),
])  # fmt: skip
def test_kind_of_money_is_compared_even_when_cash_agrees(make, ours, theirs, diffs, inflow, pnl):  # noqa: F811
    """G6-OMS-22：入金误记为调整，现金不变而损益高估；两笔互相错分时，合计也完全相同。"""
    account = make()
    records, *totals = funded(account, **ours)
    assert reconcile(records, account, told(**theirs)) == diffs and totals == [inflow, pnl]


def test_receipt_without_a_kind_is_unverified_not_equal(make):  # noqa: F811
    account = make()
    old = dataclasses.replace(HAND, moves={"initial:0": (None, 0, CASH)})
    assert reconcile(settled(account), account, old) == ("move_type:initial:0:external_flow/unknown",)


@pytest.mark.parametrize("field, bad", [
    *(("moves", row) for row in [(0, CASH), ("deposit", 0, CASH), ("external_flow", 0, 1.5), ("external_flow", False, CASH), ("external_flow", -1, CASH), None]),
    *(("fees", row) for row in [(0,), (0, 34_800, 0), (0, 34_800.0), (0, True), (False, 34_800), (-1, 34_800), "ab", [0, 34_800], None]),
    *(("settlements", row) for row in [(1,), (False, 10_000), (0, 10_000.0), (0, True), (-1, 10_000), (0, -1), (0, 10_001), None]),
])  # fmt: skip
def test_malformed_receipt_is_refused(field, bad):
    """G6-OMS-24：False 等于 0、34800.0 等于 34800，不先校验就会被当作一致。"""
    with pytest.raises(ValueError, match="凭据 x "):
        Receipts(**{"fees": {}, "settlements": {}, "moves": {}, field: {"x": bad}})


def test_refund_zero_price_and_withdrawal_are_valid_receipts():
    Receipts({"refund": (0, -100), "free": (1, 0)}, {"no": (0, 0), "yes": (3, 10_000)}, {"out": ("external_flow", 0, -100)})


FLAT = dataclasses.replace(chain_intent(), intent_id="a", count_e2=100), dataclasses.replace(chain_intent(), intent_id="b", outcome_side="no", limit_yes_e4=5000, count_e2=100)


@pytest.mark.parametrize("intents, scope, diff", [
    ((), "outside", f"settlement_outside:{T}"),
    ((unfilled(),), "outside", f"settlement_outside:{T}"),
    (FLAT, "audited", f"settlement:{T}:+0"),
    ((chain_intent(),), "audited", f"settlement:{T}:-2000000"),
], ids=["no-order", "no-fill", "flat", "holding"])  # fmt: skip
def test_settlement_only_they_have_is_never_silent(make, intents, scope, diff):  # noqa: F811
    """G6-OMS-23：同一份单边到账凭据。没有成交的市场不在金额核对范围内，单列而不当作一致。"""
    account = make()
    _, venue = run(market()[:1], *intents, account=account)
    own_fees = {k: (0, p.net_fee_e6) for k, p in account.ledger.postings().items()}
    theirs = Receipts(own_fees, {T: (0, 10_000)}, HAND.moves)
    found = [d for d in reconcile(venue.records(), account, theirs) if d.startswith("settlement")]
    assert found == [diff] and settlement_scope(venue.records(), account, theirs) == {"audited": (), "outside": (), scope: (T,)}


def test_public_result_for_a_market_never_traded_is_listed_as_outside(make):  # noqa: F811
    """公开结果不是本账户的到账，对方没有凭据属正常：不算差异，但列在范围外。"""
    account = make()
    _, venue = run(market(), unfilled(), account=account)
    theirs = Receipts({}, {}, HAND.moves)
    assert reconcile(venue.records(), account, theirs) == () and settlement_scope(venue.records(), account, theirs) == {"audited": (), "outside": (T,)}
