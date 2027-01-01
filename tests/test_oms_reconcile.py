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
    assert reconcile(venue.records(), account) == ("state:i1", "reserved:i1")


def test_lost_fill_shows_in_count_fills_position_and_cash(make):  # noqa: F811
    account = make(lossy(lambda r: isinstance(r.body, Fill)))
    _, venue = run(market()[:1], chain_intent(), account=account)
    assert reconcile(venue.records(), account) == ("state:i1", "filled:i1", "fills:i1", "reserved:i1", f"position:{TICKER}", "cash:0")


def test_wrong_price_and_wrong_reason_are_found(make):  # noqa: F811
    def change(r):
        if isinstance(r.body, Fill):
            return dataclasses.replace(r, body=dataclasses.replace(r.body, yes_price_e4=5300))
        return dataclasses.replace(r, body=dataclasses.replace(r.body, reason="cancelled")) if isinstance(r.body, OrderClosed) else r

    account = make(lossy(change=change))
    _, venue = run(market(), chain_intent(), account=account)
    assert reconcile(venue.records(), account) == ("reason:i1", "fills:i1", "cash:0")


def test_order_known_to_one_side_only(make):  # noqa: F811
    account = make()
    _, venue = run(market(), chain_intent(), account=account)
    (record,) = venue.records()
    stranger = dataclasses.replace(record, intent=dataclasses.replace(record.intent, intent_id="zz"))
    assert "not_at_venue:i1" in reconcile((), account)
    assert "unknown_here:zz" in reconcile((record, stranger), account)


def test_open_alert_is_a_difference(make):  # noqa: F811
    account = make()
    _, venue = run(market(), chain_intent(), account=account)
    with account.oms._tx():
        account.oms._alert("daily_loss", "oms:pnl")
    assert reconcile(venue.records(), account) == ("alert:daily_loss",)
