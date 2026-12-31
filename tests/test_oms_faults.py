"""独立复查发现的缺陷，每项一个可复现场景。"""

import ast
import dataclasses
import sqlite3
from pathlib import Path

import pytest

from kqr.oms import engine
from kqr.oms.engine import Refused
from kqr.oms.ports import AccountFailed, VenueFill, VenueOrder, VenueRejected
from kqr.oms.risk import RiskConfig
from kqr.oms.store import Corrupt, Fenced
from oms_fakes import NS, intent
from test_oms import UNIT, World, rest, w  # noqa: F401

BAD = {"role": "unknown"}


def fill(order_id="X1", fill_id="F90", **patch):
    base = dict(fill_id=fill_id, order_id=order_id, exchange_index=0, ticker="SYN-A", outcome_side="yes", yes_price_e4=5000, count_e2=100,
                role="taker", exec_at_ns=1_800_000_000 * NS, exec_seq=1, evidence_id="e")
    return VenueFill(**base | patch)


@pytest.mark.parametrize("patch", [BAD, {"evidence_id": ""}, {"exec_seq": -1}, {"yes_price_e4": 0}, {"count_e2": 0}])
def test_malformed_fill_is_held_and_later_fills_still_book(w, patch):
    rest(w)
    w.oms.on_fills([fill(**patch), w.venue.trade("X1", 400)])
    assert w.alerts() == ["fill_invalid"] and w.oms.order("i1").booked_e2 == 400


def test_ledger_crash_does_not_lose_the_fill(w):
    rest(w)
    good = w.venue.trade("X1", 400)
    w.accounts[-1].book = lambda *a: 1 / 0
    w.oms.on_fills([good])
    assert w.alerts() == ["fill_not_booked"]
    w.start(sync=False)
    w.oms.sync()
    assert w.oms.order("i1").booked_e2 == 400


def test_bad_parked_fill_does_not_stop_halt_cancels(w):
    rest(w)
    w.venue.lose_response = True
    w.oms.submit(intent("i2", tif="gtc"))
    w.oms.on_fills([fill("X2", **BAD)])
    w.oms.halt("stop", "t")
    w.oms.tick()
    assert w.venue.open_orders() == [] and "fill_invalid" in w.alerts()


def resurface(w, wait_ns):
    """挂单已在场但长期查不到，人工认定未下成，之后又出现。"""
    w.venue.depth["SYN-A"] = 0
    w.venue.lose_response = True
    w.venue.freeze_reads()
    w.oms.submit(intent(tif="gtc"))
    w.venue.lose_response = False
    w.now += wait_ns
    w.oms.tick()
    w.oms.resolve_absent("i1", "reviewer", "checked", "t")
    w.venue.frozen = None


def clear_all(w):
    for alert_id in w.oms.alerts():
        w.oms.clear(alert_id, "reviewer", "ok", "t")


def test_resurfaced_order_is_canceled_even_if_cancel_was_asked_before(w):
    resurface(w, 70 * NS)
    w.oms.sync()
    w.oms.tick()
    assert w.venue.open_orders() == [] and w.oms.order("i1").state == "CLOSING"  # 账本仍记为拒收，与对方的撤单不符
    assert w.oms.correct_close("i1", "reviewer", "checked", "t").state == "CANCELED"


def test_resurfaced_order_blocks_clearing_while_live(w):
    resurface(w, 6 * NS)
    w.venue.reject_cancel = "exchange_is_paused"
    w.oms.sync()
    with pytest.raises(Refused):
        clear_all(w)
    w.oms.on_fills([w.venue.trade("X1", 1000)])
    w.oms.sync()
    w.oms.correct_close("i1", "reviewer", "checked", "t")
    order = w.oms.order("i1")
    assert (order.state, order.booked_e2, order.declared_e2) == ("FILLED", 1000, 1000)
    assert w.alerts() == ["fill_not_booked", "order_resurfaced"]


def test_absent_order_that_executed_is_found_by_its_fill(w):
    w.venue.lose_response = True
    w.venue.freeze_reads()
    w.oms.submit(intent())
    w.now += 6 * NS
    w.oms.tick()
    with pytest.raises(Refused):  # 对方已有该市场的成交
        w.oms.resolve_absent("i1", "reviewer", "checked", "t")
    assert w.reserved() == 1000 * UNIT
    w.venue.frozen = None
    w.oms.tick()
    assert w.oms.order("i1").state == "FILLED" and w.accounts[-1].positions() == {"SYN-A": 1000}


def test_late_execution_after_review_is_booked(w):
    w.venue.lose_request = True
    w.oms.submit(intent())
    w.now += 6 * NS
    w.oms.tick()
    w.oms.resolve_absent("i1", "reviewer", "checked", "t")
    w.venue.lose_request = False
    w.venue.submit("i1", intent(), 1000)  # 滞留的请求此时才到达
    w.oms.sync()
    order = w.oms.order("i1")  # 账本已按零成交关闭，更正须由人工发起
    assert (order.state, order.declared_e2, order.ledger_closed_e2, order.booked_e2) == ("CLOSING", 1000, 0, 0)
    assert "order_resurfaced" in w.alerts() and w.accounts[-1].positions() == {}
    with pytest.raises(Refused):
        w.oms.correct_close("i1", " ", "checked", "t")
    assert w.oms.correct_close("i1", "reviewer", "checked", "t").state == "FILLED"
    assert w.accounts[-1].positions() == {"SYN-A": 1000}
    with pytest.raises(Refused):  # 已无可更正
        w.oms.correct_close("i1", "reviewer", "checked", "t")


@pytest.mark.parametrize("error", [TimeoutError(), VenueRejected("market_inactive")])
def test_reports_during_send_are_not_overwritten(w, error):
    w.venue.depth["SYN-A"] = 0

    def submit(cid, i, count):
        LocalVenue.submit(w.venue, cid, i, count)
        w.oms.on_order(w.venue.open_orders()[0])
        w.oms.on_fills([w.venue.trade("X1", 300)])
        raise error

    from oms_fakes import LocalVenue
    w.venue.submit = submit
    order = w.oms.submit(intent(tif="gtc"))
    assert (order.state, order.booked_e2, order.order_id) == ("PARTIAL", 300, "X1") and w.reserved() == 700 * UNIT
    assert w.alerts() == (["order_mismatch"] if isinstance(error, VenueRejected) else [])


def test_database_failure_after_send_blocks_new_orders(w):
    real = w.venue.submit

    def submit(*args):
        reply = real(*args)
        w.oms.store.db.execute("PRAGMA query_only=1")
        return reply

    w.venue.submit = submit
    with pytest.raises(sqlite3.OperationalError):
        w.oms.submit(intent())
    w.oms.store.db.execute("PRAGMA query_only=0")
    w.venue.submit = real
    assert w.oms.submit(intent("i2")).reason == "not_synced"
    w.now += 6 * NS
    w.oms.tick()
    w.oms.sync()
    assert w.oms.order("i1").state == "FILLED"


def test_reservation_is_freed_if_send_never_started(w, monkeypatch):
    monkeypatch.setattr(w.oms, "_send", lambda o: None)
    w.oms.submit(intent())
    w.oms.tick()
    assert w.oms.order("i1").state == "NOT_SENT" and w.reserved() == 0


def test_new_database_ignores_earlier_history(tmp_path):
    world = World(tmp_path)
    world.venue.submit("old", intent(), 100)
    world.venue.submit("old2", intent(outcome_side="no"), 100)  # 历史持仓已平
    world.now += 60 * NS
    world.start(sync=False)
    assert all(not d.startswith("fill_") for d in world.oms.sync())
    world.oms.close()


def test_corrupted_copy_can_be_dismissed_and_replaced(w):
    rest(w)
    good = w.venue.trade("X1", 400)
    w.oms.on_fills([dataclasses.replace(good, yes_price_e4=6000)])
    w.oms.on_fills([good])
    assert w.alerts() == ["fill_conflict", "fill_invalid"]
    with pytest.raises(Refused):
        w.oms.dismiss_fill(0, good.fill_id, "", "bad copy", "t")
    w.oms.dismiss_fill(0, good.fill_id, "reviewer", "bad copy", "t")
    clear_all(w)
    assert w.oms.sync() == [] and w.oms.order("i1").booked_e2 == 400 and w.alerts() == []
    with pytest.raises(Refused):
        w.oms.dismiss_fill(0, good.fill_id, "reviewer", "already booked", "t")
    assert any(e["kind"] == "fill:conflict" and e["body"]["yes_price_e4"] == 5000 for e in w.oms.store.events())


def test_duplicate_external_orders_are_canceled(w):
    w.venue.depth["SYN-A"] = 0
    w.venue.lose_response = True
    w.oms.submit(intent(tif="gtc"))
    w.venue.lose_response = False
    w.venue.db.execute("INSERT INTO orders (body) SELECT body FROM orders")
    w.oms.tick()
    assert w.venue.open_orders() == [] and w.oms.order("i1").state == "CANCELED"
    assert w.alerts() == ["duplicate_external_order"]


def test_sync_is_not_clean_when_an_open_order_cannot_be_verified(w):
    rest(w)
    w.venue.frozen = []
    assert w.oms.sync() == ["absent:i1"]
    w.venue.frozen = None
    w.venue.find_orders = lambda *a: 1 / 0
    assert w.oms.sync() == ["unavailable:i1"]


def test_sync_is_not_clean_while_fills_lag(w):
    rest(w)
    before = w.venue.positions(), w.venue.cash_e6()
    w.venue.trade("X1", 400)
    w.venue.fills = lambda since: []
    w.venue.positions, w.venue.cash_e6 = lambda: before[0], lambda: before[1]
    assert w.oms.sync() == ["fills_behind:i1"]


@pytest.mark.parametrize("status,filled,remaining", [("executed", 0, 0), ("canceled", 0, 1000), ("resting", 0, 900), ("weird", 0, 1000)])
def test_contradictory_report_does_not_release(w, status, filled, remaining):
    rest(w)
    w.oms.on_order(VenueOrder("X1", "i1", "SYN-A", 0, status, filled, remaining, "e"))
    assert w.alerts() == ["order_mismatch"] and w.oms.order("i1").state == "OPEN" and w.reserved() == 1000 * UNIT


def test_more_fills_than_declared_alerts(w):
    rest(w)
    w.oms.on_order(VenueOrder("X1", "i1", "SYN-A", 0, "canceled", 100, 0, "e"))
    w.oms.on_fills([fill(count_e2=600)])
    assert w.alerts() == ["fill_not_booked"]


def test_clock_step_back_does_not_reset_daily_loss(w):
    w.limits["drawdown_e6"] = 10**12
    w.start()
    w.oms.tick()
    w.pnl, w.now = -80_000_000, w.now - 86_400 * NS
    w.oms.tick()
    w.now += 86_400 * NS
    w.pnl = -90_000_000
    w.oms.tick()
    assert w.alerts() == ["daily_loss"]


def test_valuation_error_does_not_stop_halt_cancels(w):
    rest(w)
    w.oms.pnl_e6 = lambda: 1 / 0
    w.oms.halt("stop", "t")
    w.oms.tick()
    assert w.venue.open_orders() == []


def test_one_failing_order_does_not_stop_other_cancels(w):
    rest(w)
    rest(w, "i2")
    w.oms.halt("stop", "t")
    real = w.accounts[-1].cancel_requested
    w.oms.account.cancel_requested = lambda i, *a: 1 / 0 if i == "i1" else real(i, *a)
    with pytest.raises(ZeroDivisionError):
        w.oms.tick()
    assert [o.client_order_id for o in w.venue.open_orders()] == ["i1"]


def test_fill_id_shared_with_ledger_is_not_silently_dropped(w):
    rest(w)
    w.accounts[-1].db.execute("INSERT INTO fa_fills VALUES ('F90','SYN-C','{}')")
    w.oms.account.positions = lambda: {}
    w.oms.on_fills([fill()])
    assert w.alerts() == ["fill_not_booked"] and w.oms.order("i1").booked_e2 == 0


def test_unrelated_transient_differences_need_no_review(w):
    w.venue.initial_cash -= 1
    w.oms.sync()
    w.venue.initial_cash += 1
    w.now += 6 * NS
    w.venue.positions = lambda: {"SYN-C": 1}
    assert w.oms.sync() == ["position:SYN-C"] and w.alerts() == []


def test_account_is_never_asked_to_shrink_fill_or_kill(w):
    seen = []
    real = w.accounts[-1].reserve
    w.oms.account.reserve = lambda i, allow, *a: seen.append(allow) or real(i, allow, *a)
    w.oms.submit(intent(tif="fok"), allow_reduce=True)
    assert seen == [False]


@pytest.mark.parametrize("sql", ["UPDATE oms_alerts SET open=0", "DELETE FROM oms_alerts", "UPDATE oms_fills SET status='dismissed'"])
def test_tampered_state_tables_are_refused(w, sql):
    rest(w)
    w.oms.on_fills([w.venue.trade("X1", 100)])
    w.oms.halt("stop", "t")
    w.oms.store.db.execute(sql)
    with pytest.raises(Corrupt):
        w.start()
    w.oms = None


def test_superseded_instance_sends_no_cancel(w):
    rest(w)
    w.venue.reject_cancel = "exchange_is_paused"
    w.oms.request_cancel("i1", "op")
    w.venue.reject_cancel = None
    w.oms.store.db.execute("UPDATE oms_meta SET value='99' WHERE key='epoch'")
    with pytest.raises(Fenced):
        w.oms.request_cancel("i1", "op")
    assert len(w.venue.open_orders()) == 1


def test_hard_linked_database_is_refused(w):
    w.oms.close()
    (w.path / "other.db").hardlink_to(w.path / "oms.db")
    with pytest.raises(ValueError):
        w.start()
    w.oms = None


@pytest.mark.parametrize("raw", [{"accounts": "AB"}, {"environments": "paper"}, {"accounts": [1]}])
def test_scalar_where_list_expected_is_an_error(raw):
    with pytest.raises(ValueError):
        RiskConfig.load(raw)


def test_ledger_crash_on_parked_fill_does_not_hide_the_order(w):
    w.venue.lose_response = True
    w.oms.submit(intent())
    w.oms.on_fills(w.venue.fills())
    w.oms.account.book = lambda *a: 1 / 0
    w.oms.tick()
    assert w.oms.order("i1").state == "CLOSING" and w.alerts() == ["fill_not_booked"]


def test_failed_ledger_is_committed_and_halts_but_still_cancels(w):
    """账本作废须提交：回滚后重启会看不出这次运行已作废。"""
    rest(w)
    db = w.oms.store.db

    def fail(*_):
        db.execute("INSERT OR IGNORE INTO fa_fills VALUES ('marker','SYN-A','{}')")
        raise AccountFailed("identity broken")

    good = w.venue.trade("X1", 400)
    w.oms.account.book = fail
    w.oms.on_fills([good])
    assert db.execute("SELECT count(*) FROM fa_fills WHERE id='marker'").fetchone() == (1,)
    assert w.alerts() == ["fill_not_booked", "ledger_failed"] and w.oms.order("i1").booked_e2 == 0
    assert w.oms.submit(intent("i2")).state == "REFUSED"

    def broken(*_):
        raise AccountFailed("identity broken")

    for name in ("cancel_requested", "close", "positions", "cash_e6"):
        setattr(w.oms.account, name, broken)
    with pytest.raises(AccountFailed):
        w.oms.tick()
    assert w.venue.open_orders() == []
    for name in ("positions", "cash_e6"):  # 作废后重新打开的账本同样不可读
        setattr(w.oms.account, name, broken)
    assert "ledger_failed" in w.oms.sync()
    with pytest.raises(Refused):
        clear_all(w)


def test_broken_ledger_does_not_cut_reconciliation_short(w):
    """账本作废后，对账仍须查完每一张订单，并报告不属于本账户的挂单。"""
    w.venue.depth["SYN-A"] = 0
    for i in ("i1", "i2"):
        assert w.oms.submit(intent(i, tif="gtc", count_e2=100)).state == "OPEN"
    for order_id in ("X1", "X2"):
        w.venue.cancel(order_id, "SYN-A", 0)
    foreign = w.venue.submit("other", intent("other", tif="gtc", count_e2=100), 100).order_id

    def broken(*_):
        raise AccountFailed("identity broken")

    asked, find = [], w.venue.find_orders
    w.venue.find_orders = lambda i, *a: asked.append(i) or find(i, *a)
    start_account = w.oms._open_account

    def reopen(db):  # 作废是持久的，重新打开后仍然作废
        account = start_account(db)
        account.close = account.positions = account.cash_e6 = broken
        return account

    w.oms._open_account = reopen
    w.oms.account = reopen(w.oms.store.db)
    diffs = w.oms.sync()
    assert asked[:2] == ["i1", "i2"] and diffs.count("ledger_failed") == 1 and f"foreign_order:{foreign}" in diffs
    assert "ledger_failed" in w.alerts() and w.oms.submit(intent("i3")).state == "REFUSED"


@pytest.mark.parametrize("error", [ValueError("rules invalid"), TimeoutError(), VenueRejected("not_found")])
def test_failed_cancel_stops_new_orders_until_the_order_ends(w, error):
    """撤单抛错（例如市场规则失效）后停止下新单并须重新对账；恢复后再撤，终态唯一，预留只释放一次。"""
    rest(w)
    real, sent = w.venue.cancel, []

    def fail(*args):
        sent.append(args)
        raise error

    w.venue.cancel = fail
    w.oms.request_cancel("i1", "op")
    assert w.oms.order("i1").state == "CANCEL_PENDING" and w.reserved() == 1000 * UNIT
    assert w.alerts() == ["cancel_unconfirmed"] and w.oms.submit(intent("i2")).state == "REFUSED"
    with pytest.raises(Refused):  # 只能由查证解除
        clear_all(w)
    w.oms.tick()
    w.start(sync=False)  # 停机状态跨重启保留
    w.oms.sync()
    assert len(sent) == 2 and w.alerts() == ["cancel_unconfirmed"] and w.oms.submit(intent("i3")).state == "REFUSED"

    w.venue.cancel = real
    w.oms.tick()
    assert w.oms.order("i1").state == "CANCELED" and w.reserved() == 0 and w.alerts() == []
    w.oms.on_order(VenueOrder("X1", "i1", "SYN-A", 0, "canceled", 0, 0, "again"))
    assert w.oms.order("i1").state == "CANCELED" and w.reserved() == 0 and w.alerts() == []
    assert w.oms.sync() == [] and w.oms.submit(intent("i4", count_e2=100)).state != "REFUSED"


def test_failed_cancel_requires_a_fresh_sync(w):
    rest(w)
    w.venue.reject_cancel = "exchange_is_paused"
    w.oms.request_cancel("i1", "op")
    w.venue.reject_cancel = None
    w.oms.tick()
    assert w.alerts() == [] and w.oms.submit(intent("i2")).reason == "not_synced"
    assert w.oms.sync() == [] and w.oms.submit(intent("i3", count_e2=100)).state != "REFUSED"


def test_every_alert_kind_is_listed_and_documented():
    """看板按 ALERT_KINDS 核对；源码新增告警而未登记、文档未说明时失败。"""
    source = Path(engine.__file__).read_text()
    calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("_alert", "_hold")]
    used = {c.value for n in calls for a in n.args for c in ast.walk(a) if isinstance(c, ast.Constant) and c.value in engine.ALERT_KINDS}
    literal = {n.args[0].value for n in calls if n.func.attr == "_alert" and isinstance(n.args[0], ast.Constant)}
    table = (Path(__file__).parents[1] / "docs/oms.md").read_text().split("| 告警 |")[1]
    assert literal <= engine.ALERT_KINDS and used | {"daily_loss", "drawdown"} == engine.ALERT_KINDS
    assert engine.SELF_CLOSING < engine.ALERT_KINDS and all(f"`{k}`" in table for k in engine.ALERT_KINDS)
