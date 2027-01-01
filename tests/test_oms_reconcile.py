"""双端对账：模拟交易所自己的委托记录，与订单状态机、账本逐单逐笔比对。金额由交易所一侧的成交独立重算。"""

import dataclasses

import pytest
from replay_stubs import ENV, MS
from test_oms_ledger import CASH, TICKER, chain_intent, event, make, market, run  # noqa: F401 夹具

from kqr.ledger.types import CancelRequested, CashMove, Fill, OrderClosed
from kqr.oms.reconcile import reconcile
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
