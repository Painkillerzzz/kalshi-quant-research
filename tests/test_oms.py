"""订单状态机：反例 O1、O2，超时对账、撤单、重启、限额与停机。全部对本地模拟交易所。"""

import ast
import json
import sqlite3
from pathlib import Path

import pytest

from kqr.oms.engine import Conflict, Oms, Refused, Timing
from kqr.oms.ports import VenueOrder
from kqr.oms.risk import LIMITS, RiskConfig
from oms_fakes import NS, FakeAccount, LocalVenue, intent, scopes

UNIT = 5100  # 0.50 加 0.01 费用，乘以数量 e2 即为 e6
LIMIT = {**{k: 90_000_000 for k in LIMITS}, "inflight_orders": 10}


class World:
    def __init__(self, path):
        self.path, self.now, self.pnl = path, 1_800_000_000 * NS, 0
        self.venue = LocalVenue(path / "venue.db")
        self.venue.clock = lambda: self.now
        self.limits, self.accounts = dict(LIMIT), []
        self.oms = None

    def start(self, sync=True):
        if self.oms:
            self.oms.close()

        def account(db):
            self.accounts.append(FakeAccount(db))
            return self.accounts[-1]

        cfg = RiskConfig.load({
            "accounts": ["SYN-ACCOUNT"], "environments": ["synthetic"], "allow_resting": True,
            "risk_day_timezone": "America/New_York", "limits": self.limits,
        })
        self.oms = Oms(self.path / "oms.db", environment="synthetic", account="SYN-ACCOUNT", venue=self.venue, open_account=account,
                       scopes=scopes, risk=cfg, pnl_e6=lambda: self.pnl, clock=lambda: self.now, timing=Timing(settle_ns=5 * NS, unknown_review_ns=60 * NS))
        if sync:
            assert self.oms.sync() == []
        return self.oms

    def reserved(self, intent_id="i1"):
        return self.accounts[-1].reserved_e6(intent_id)

    def external(self):
        return self.venue.db.execute("SELECT count(*) FROM orders").fetchone()[0]

    def alerts(self):
        return sorted(a["kind"] for a in self.oms.alerts().values())


@pytest.fixture
def w(tmp_path):
    world = World(tmp_path)
    world.start()
    yield world
    if world.oms:
        world.oms.close()


def rest(w, intent_id="i1", **patch):
    """挂出一张未成交的单。"""
    w.venue.depth["SYN-A"] = 0
    order = w.oms.submit(intent(intent_id, tif="gtc", **patch))
    assert order.state == "OPEN"
    return order


# ---- 正常路径 ----


def test_filled_order_books_and_releases(w):
    order = w.oms.submit(intent())
    assert order.state == "CLOSING" and w.reserved() == 1000 * UNIT  # 对方称已成交，但成交回报未到，预留不动
    w.oms.on_fills(w.venue.fills())
    assert w.oms.order("i1").state == "FILLED" and w.reserved() == 0
    assert w.accounts[-1].positions() == {"SYN-A": 1000}


def test_ioc_remainder_is_canceled(w):
    w.venue.depth["SYN-A"] = 300
    w.oms.submit(intent())
    w.oms.on_fills(w.venue.fills())
    order = w.oms.order("i1")
    assert (order.state, order.booked_e2) == ("CANCELED", 300) and w.reserved() == 0


def test_unfilled_ioc_releases_at_once(w):
    w.venue.depth["SYN-A"] = 0
    assert w.oms.submit(intent()).state == "CANCELED" and w.reserved() == 0


def test_reservation_and_log_are_durable_before_send(w):
    seen = {}
    real = w.venue.submit

    def spy(*args):
        other = sqlite3.connect(w.path / "oms.db")
        seen["kinds"] = [k for (k,) in other.execute("SELECT kind FROM oms_events WHERE intent_id='i1' ORDER BY seq")]
        seen["reserved"] = other.execute("SELECT count FROM fa_orders WHERE id='i1'").fetchone()
        return real(*args)

    w.venue.submit = spy
    w.oms.submit(intent())
    assert seen == {"kinds": ["risk_decision", "order:reserved", "order:sending"], "reserved": (1000,)}


def test_same_intent_is_sent_once(w):
    first = w.oms.submit(intent())
    assert w.oms.submit(intent()) == first and w.venue.submits == ["i1"]
    with pytest.raises(Conflict):
        w.oms.submit(intent(count_e2=500))
    assert w.venue.submits == ["i1"]


def test_explicit_rejection_releases(w):
    w.venue.reject = "insufficient_balance"
    order = w.oms.submit(intent())
    assert (order.state, order.reason) == ("REJECTED", "insufficient_balance") and w.reserved() == 0


def test_partial_then_filled(w):
    rest(w)
    w.oms.on_fills([w.venue.trade("X1", 400)])
    assert w.oms.order("i1").state == "PARTIAL" and w.reserved() == 600 * UNIT
    w.oms.on_fills([w.venue.trade("X1", 600)])
    assert w.oms.order("i1").state == "FILLED" and w.reserved() == 0


# ---- O1：受理但回报丢失 ----


def test_lost_response_is_looked_up_not_resent(w):
    w.venue.lose_response = True
    order = w.oms.submit(intent())
    assert order.state == "UNKNOWN" and w.reserved() == 1000 * UNIT and w.alerts() == ["unknown_order"]
    refused = w.oms.submit(intent("i2"))
    assert (refused.state, refused.reason) == ("REFUSED", "alert:unknown_order")
    w.now += NS
    w.oms.tick()
    w.oms.on_fills(w.venue.fills())
    assert w.oms.order("i1").state == "FILLED"
    assert w.venue.submits == ["i1"] and w.external() == 1
    (alert,) = w.oms.alerts(only_open=False).values()
    assert alert["closed_at_ns"] == w.now and alert["recovery_evidence_id"].startswith("venue:X1") and alert["market"] == "SYN-A"


@pytest.mark.parametrize("resting", [True, False])
def test_restart_after_lost_response_finds_the_one_order(w, resting):
    """O1。已了结的订单其 client_order_id 可立即重用，盲目重发会真的多出一张单。"""
    w.venue.lose_response = True
    w.venue.depth["SYN-A"] = 0 if resting else 1000
    w.oms.submit(intent(tif="gtc"))
    w.venue.lose_response = False
    w.start(sync=False)
    assert w.oms.submit(intent("i2")).reason == "not_synced,alert:unknown_order"
    assert w.oms.sync() == []
    assert w.oms.order("i1").state == ("OPEN" if resting else "FILLED")
    assert w.venue.submits == ["i1"] and w.external() == 1
    assert w.oms.submit(intent("i3", "SYN-C")).state == "CLOSING"


def test_absent_order_stays_unknown_and_reserved(w):
    w.venue.lose_request = True
    w.oms.submit(intent())
    for _ in range(5):
        w.now += 20 * NS
        w.oms.tick()
    assert w.oms.order("i1").state == "UNKNOWN" and w.reserved() == 1000 * UNIT and w.venue.submits == ["i1"]
    assert "unknown_order_overdue" in w.alerts()


def test_absence_needs_waiting_and_a_named_reviewer(w):
    w.venue.lose_request = True
    w.oms.submit(intent())
    with pytest.raises(Refused):
        w.oms.resolve_absent("i1", "reviewer", "checked", "ticket:1")  # 读取可能尚未追上写入
    w.now += 6 * NS
    w.oms.tick()
    with pytest.raises(Refused):
        w.oms.resolve_absent("i1", "", "checked", "ticket:1")
    order = w.oms.resolve_absent("i1", "reviewer", "checked", "ticket:1")
    assert order.state == "NOT_PLACED" and w.reserved() == 0 and w.alerts() == []


def test_order_that_was_placed_cannot_be_declared_absent(w):
    w.venue.lose_response = True
    w.oms.submit(intent())
    w.now += 6 * NS
    with pytest.raises(Refused):
        w.oms.resolve_absent("i1", "reviewer", "checked", "ticket:1")
    assert w.oms.order("i1").state == "CLOSING"


def test_order_that_resurfaces_after_review_stops_trading(w):
    w.venue.depth["SYN-A"] = 0
    w.venue.lose_response = True
    w.venue.freeze_reads()
    w.oms.submit(intent(tif="gtc"))
    w.now += 6 * NS
    w.oms.tick()
    w.oms.resolve_absent("i1", "reviewer", "checked", "ticket:1")
    w.venue.frozen = None
    w.oms.sync()
    assert "order_resurfaced" in w.alerts() and w.oms.order("i1").state in ("OPEN", "CANCEL_PENDING")
    w.oms.tick()
    assert w.venue.open_orders() == []


@pytest.mark.parametrize("code", ["order_already_exists", "order_in_progress"])
def test_duplicate_id_response_is_not_a_rejection(w, code):
    w.venue.reject = code
    assert w.oms.submit(intent()).state == "UNKNOWN" and w.reserved() == 1000 * UNIT


def test_lookup_failure_keeps_unknown(w):
    w.venue.lose_response = True
    w.oms.submit(intent())
    w.venue.down = True
    w.oms.tick()
    order = w.oms.order("i1")
    assert order.state == "UNKNOWN" and order.absent_since_ns is None


def test_two_external_orders_for_one_id_stop_trading(w):
    w.venue.lose_response = True
    w.oms.submit(intent())
    w.venue.lose_response = False
    w.venue.submit("i1", intent(), 1000)  # 模拟本系统之外的重发
    w.oms.tick()
    assert "duplicate_external_order" in w.alerts()


# ---- O2：撤单竞态 ----


def test_cancel_request_keeps_reservation_and_counts_fill_once(w):
    """O2。"""
    rest(w)
    w.venue.lose_cancel_response = True
    race = w.venue.trade("X1", 400)
    w.oms.request_cancel("i1", "op")
    assert w.oms.order("i1").state == "CANCEL_PENDING" and w.reserved() == 1000 * UNIT
    w.oms.tick()  # 查证：已撤，对方声明成交 400，本方尚未收到
    assert w.oms.order("i1").state == "CLOSING" and w.reserved() == 400 * UNIT
    w.oms.on_fills([race])
    w.oms.on_fills([race, race])
    order = w.oms.order("i1")
    assert (order.state, order.booked_e2) == ("CANCELED", 400) and w.reserved() == 0
    assert w.accounts[-1].positions() == {"SYN-A": 400}


def test_cancel_ack_waits_for_missing_fill(w):
    rest(w)
    late = w.venue.trade("X1", 100)
    order = w.oms.request_cancel("i1", "op")
    assert order.state == "CLOSING" and w.reserved() == 100 * UNIT
    w.now += 6 * NS
    w.oms.tick()
    assert "fills_missing" in w.alerts()
    w.oms.on_fills([late])
    assert w.oms.order("i1").state == "CANCELED" and w.reserved() == 0


def test_cancel_not_found_does_not_mean_gone(w):
    rest(w)
    w.venue.reject_cancel = "not_found"
    w.oms.request_cancel("i1", "op")
    w.oms.tick()
    assert w.oms.order("i1").state == "CANCEL_PENDING" and w.reserved() == 1000 * UNIT
    w.venue.reject_cancel = None
    w.oms.tick()
    assert w.oms.order("i1").state == "CANCELED" and w.reserved() == 0


def test_stale_read_does_not_revive_or_shrink(w):
    rest(w)
    w.venue.freeze_reads()
    w.oms.on_fills([w.venue.trade("X1", 400)])
    w.oms.on_order(w.venue.open_orders()[0])
    assert w.oms.order("i1").state == "PARTIAL" and w.alerts() == []
    w.oms.request_cancel("i1", "op")
    w.oms.on_order(w.venue.open_orders()[0])
    assert w.oms.order("i1").state == "CANCELED"


def test_cancel_of_unknown_order_is_sent_once_found(w):
    w.venue.depth["SYN-A"] = 0
    w.venue.lose_response = True
    w.oms.submit(intent(tif="gtc"))
    assert w.oms.request_cancel("i1", "op").state == "UNKNOWN"
    w.oms.tick()
    assert w.oms.order("i1").state == "CANCELED" and w.venue.open_orders() == []


def test_expired_resting_order_is_canceled(w):
    rest(w, valid_until_ns=w.now + NS)
    w.now += NS
    w.oms.tick()
    assert w.oms.order("i1").state == "CANCELED"


# ---- 成交回报 ----


def test_fill_before_ack_is_parked_then_booked(w):
    w.venue.lose_response = True
    w.oms.submit(intent())
    w.oms.on_fills(w.venue.fills())
    assert w.accounts[-1].positions() == {}
    w.oms.tick()
    assert w.oms.order("i1").state == "FILLED" and w.accounts[-1].positions() == {"SYN-A": 1000}


def changed(fill, **patch):
    import dataclasses
    return dataclasses.replace(fill, **patch)


def test_same_fill_id_with_other_content_is_not_booked(w):
    rest(w)
    fill = w.venue.trade("X1", 400)
    w.oms.on_fills([fill])
    w.oms.on_fills([changed(fill, evidence_id="ws:other", exec_seq=9)])  # 另一通道送来的同一成交
    assert w.alerts() == []
    w.oms.on_fills([changed(fill, count_e2=500)])
    assert w.alerts() == ["fill_conflict"] and w.oms.order("i1").booked_e2 == 400


def test_distinct_ids_with_equal_content_both_count(w):
    rest(w)
    w.oms.on_fills([w.venue.trade("X1", 200), w.venue.trade("X1", 200)])
    assert w.oms.order("i1").booked_e2 == 400


@pytest.mark.parametrize("patch", [{"ticker": "SYN-B"}, {"outcome_side": "no"}, {"yes_price_e4": 5001}, {"count_e2": 1100}, {"exchange_index": 2}])
def test_fill_that_contradicts_order_is_held(w, patch):
    rest(w)
    w.oms.on_fills([changed(w.venue.trade("X1", 400), **patch)])
    assert w.accounts[-1].positions() == {} and w.alerts() == [("fill_unmatched" if "exchange_index" in patch else "fill_invalid")]


def test_ledger_refusal_is_held_and_stops_trading(w):
    rest(w)
    w.accounts[-1].fail_booking = "fee_unknown"
    w.oms.on_fills([w.venue.trade("X1", 400)])
    assert w.alerts() == ["fill_not_booked"] and w.oms.order("i1").booked_e2 == 0


def test_unknown_fill_owner_stops_trading(w):
    w.venue.submit("someone-else", intent(), 100)
    w.oms.on_fills(w.venue.fills())
    assert w.alerts() == ["fill_unmatched"]


# ---- 重启与对账 ----


class Killed(BaseException):
    pass


def test_crash_before_send_releases_without_lookup(w, monkeypatch):
    monkeypatch.setattr(w.oms, "_send", lambda *a: (_ for _ in ()).throw(Killed))
    with pytest.raises(Killed):
        w.oms.submit(intent())
    assert w.oms.order("i1").state == "RESERVED"
    w.start()
    assert w.oms.order("i1").state == "NOT_SENT" and w.reserved() == 0 and w.venue.submits == []


def test_foreign_open_order_stops_trading(w):
    w.venue.depth["SYN-A"] = 0
    w.venue.submit("someone-else", intent(tif="gtc"), 100)
    w.start(sync=False)
    assert w.oms.sync() != [] and w.alerts() == ["foreign_order"]


def test_unexplained_difference_blocks_then_needs_review(w):
    w.venue.initial_cash -= 1
    assert w.oms.sync() == ["cash:0"]
    assert w.oms.submit(intent()).reason == "not_synced" and w.alerts() == []
    w.now += 6 * NS
    w.oms.sync()
    assert w.alerts() == ["reconcile_mismatch"]
    w.venue.initial_cash += 1
    assert w.oms.sync() == [] and w.alerts() == ["reconcile_mismatch"]  # 恢复须人工复核


def test_unreachable_venue_blocks(w):
    w.venue.down = True
    assert w.oms.sync() == ["venue_unavailable"]
    assert w.oms.submit(intent()).reason == "not_synced"


# ---- 停机与人工恢复 ----


def test_halt_blocks_cancels_and_survives_restart(w):
    rest(w)
    w.oms.halt("operator stop", "ticket:1")
    assert w.oms.submit(intent("i2")).reason == "alert:manual_halt"
    assert w.oms.tick() == [] and w.oms.order("i1").state == "CANCELED"
    w.start(sync=False)
    w.oms.sync()
    assert w.oms.submit(intent("i3")).reason == "alert:manual_halt"
    (alert_id,) = w.oms.alerts()
    with pytest.raises(Refused):
        w.oms.clear(alert_id, "", "ok", "ticket:2")
    w.oms.clear(alert_id, "reviewer", "ok", "ticket:2")
    assert w.oms.submit(intent("i4", "SYN-C")).reason == "not_synced"  # 复核之后须先重新对账
    assert w.oms.sync() == []
    assert w.oms.submit(intent("i5", "SYN-C")).state == "CLOSING"


def test_halt_reports_orders_it_could_not_cancel(w):
    rest(w)
    w.venue.reject_cancel = "exchange_is_paused"
    w.oms.halt("operator stop", "ticket:1")
    assert w.oms.tick() == ["i1"] and w.reserved() == 1000 * UNIT


def test_unknown_order_alert_cannot_be_cleared_by_hand(w):
    w.venue.lose_request = True
    w.oms.submit(intent())
    (alert_id,) = w.oms.alerts()
    with pytest.raises(Refused):
        w.oms.clear(alert_id, "reviewer", "ok", "ticket:1")


def test_fills_still_booked_while_halted(w):
    rest(w)
    w.oms.halt("operator stop", "ticket:1")
    w.oms.on_fills([w.venue.trade("X1", 400)])
    assert w.accounts[-1].positions() == {"SYN-A": 400}


# ---- 限额 ----


def test_competing_strategies_cannot_overdraw(w):
    """F4 在 OMS 层：先到先预留，超额被拒。"""
    w.limits.update({k: 10**12 for k in LIMITS if k != "inflight_orders"})
    w.start()
    w.venue.depth["SYN-A"] = 0
    big = dict(count_e2=12_000, tif="gtc")
    assert w.oms.submit(intent("a", strategy_id="s1", **big)).state == "OPEN"
    second = w.oms.submit(intent("b", strategy_id="s2", **big))
    assert (second.state, second.reason) == ("REFUSED", "account:insufficient_cash")


def test_positions_and_inflight_share_group_limits(w):
    w.limits["station_day_e6"] = 1500 * UNIT
    w.start()
    w.oms.submit(intent("i1", "SYN-A"))
    w.oms.on_fills(w.venue.fills())
    assert w.oms.submit(intent("i2", "SYN-B")).reason == "limit:station_day_e6"
    reduced = w.oms.submit(intent("i3", "SYN-B"), allow_reduce=True)
    assert reduced.count_e2 == 500 and w.reserved("i3") == 500 * UNIT
    assert w.oms.submit(intent("i4", "SYN-C")).state == "CLOSING"


def test_unknown_order_still_uses_limit(w):
    w.limits["market_e6"] = 1500 * UNIT
    w.start()
    rest(w)
    assert w.oms.submit(intent("i2")).reason == "limit:market_e6"


def test_missing_limit_config_refuses_everything(w):
    del w.limits["drawdown_e6"]
    w.start()
    assert w.oms.submit(intent()).reason == "limit_missing:drawdown_e6" and w.venue.submits == []


def test_daily_loss_halts_and_cancels(w):
    rest(w)
    w.oms.tick()
    w.pnl = -90_000_000
    w.oms.tick()
    assert w.alerts() == ["daily_loss", "drawdown"] and w.oms.order("i1").state == "CANCELED"


def test_daily_loss_uses_previous_close_across_restart(w):
    w.limits["drawdown_e6"] = 10**12
    w.start()
    w.pnl = 50_000_000
    w.oms.tick()
    w.now += 86_400 * NS
    w.pnl = -40_000_000  # 停机过夜期间的亏损也算在新的一天
    w.start()
    w.oms.tick()
    assert w.alerts() == ["daily_loss"]


def test_unknown_valuation_refuses(w):
    w.pnl = None
    assert w.oms.submit(intent()).reason == "loss_unknown"


# ---- 边界 ----


@pytest.mark.parametrize("env", ["prod", "demo"])
def test_live_environment_cannot_be_opened(w, env):
    w.venue.environment = env
    with pytest.raises(ValueError):
        Oms(w.path / "other.db", environment=env, account="SYN-ACCOUNT", venue=w.venue, open_account=FakeAccount, scopes=scopes,
            risk=RiskConfig.load({}), pnl_e6=lambda: 0, clock=lambda: 0, timing=Timing(1, 1))


def test_venue_environment_must_match(w):
    w.venue.environment = "paper"
    with pytest.raises(ValueError):
        w.start()
    w.oms = None


def test_order_report_that_contradicts_stops_trading(w):
    rest(w)
    w.oms.on_order(VenueOrder("X1", "i1", "SYN-B", 0, "resting", 0, 1000, "venue:bad"))
    assert w.alerts() == ["order_mismatch"]


def test_package_has_no_network_or_credential_imports():
    allowed = {"collections", "contextlib", "dataclasses", "datetime", "fcntl", "json", "os", "pathlib", "sqlite3", "typing", "types", "zoneinfo", "kqr"}
    for f in (Path(__file__).parents[1] / "src/kqr/oms").glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) else []
            for name in names:
                assert name.split(".")[0] in allowed, (f.name, name)
                assert not name.startswith("kqr.") or name.startswith(("kqr.oms", "kqr.ledger", "kqr.core", "kqr.replay.api", "kqr.catalog.types")), (f.name, name)


def test_limits_in_use_are_the_ones_logged(w):
    """G6-OMS-01：运行中改不动限额；同配置重启后摘要与决策相同，换配置则摘要不同。"""
    def decide(intent_id):
        order = w.oms.submit(intent(intent_id))
        body = json.loads(w.oms.store.db.execute(
            "SELECT body FROM oms_events WHERE kind='risk_decision' AND intent_id=? ORDER BY seq DESC", (intent_id,)).fetchone()[0])
        return order.reason, body["outcome"], body["count_e2"], body["used"], body["risk_digest"]

    w.limits["order_e6"] = 1
    w.start()
    before = decide("a")
    assert before[0] == "limit:order_e6" and before[-1] == w.oms.risk.digest
    with pytest.raises(TypeError):
        w.oms.risk.limits["order_e6"] = 10**12
    with pytest.raises(AttributeError):
        w.oms.risk = RiskConfig.load({})
    assert decide("b") == before
    w.start()
    assert decide("c") == before
    w.limits["order_e6"] = LIMIT["order_e6"]
    assert decide("d") == before  # 改原始字典要重启才生效
    w.start()
    after = decide("e")
    assert after[1] == "approve" and after[-1] == w.oms.risk.digest != before[-1]
