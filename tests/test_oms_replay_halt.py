"""回放账户的停机撤单：由调度器按时刻唤醒，只返回撤单，不下新单，也不提前释放预留。"""

import dataclasses

import pytest
from replay_stubs import ENV, MS, visible_books
from test_oms_ledger import ACCEPTED, CASH, RULES, SOURCES, TICKER, Fixed, chain_intent, config, ends, event, make, market  # noqa: F401 夹具

from kqr.ledger.types import CancelRequested, CashMove, Fill
from kqr.oms.reconcile import reconcile
from kqr.oms.replay_account import ReplayAccount
from kqr.replay.api import GateResult, Kind, LatencyModel, Report, TiePolicy
from kqr.replay.baselines import FixedIntents
from kqr.replay.engine import ReplayConfig, replay
from kqr.sim.evidence import Grade
from kqr.sim.venue import Note, SimVenue

LOSS = 1_000_000


def resting(account, *bodies):
    """一张 GTC 挂单，随后送达给定的回报。"""
    order = dataclasses.replace(chain_intent(tif="gtc"), valid_until_ns=4900 * MS)
    assert account.on_intents((order,), 1000 * MS).submissions
    say(account, *bodies)


def say(account, *bodies, at=1100):
    for i, (kind, body) in enumerate(bodies):
        account.on_report(Report(f"{kind}:{at}:{i}", "i1", (ENV, TICKER), 1050 * MS, kind, body), at * MS)


def lose(account, amount=LOSS, at=1200):
    account.on_account_event(event(at, at, at, Kind.FUNDS_AVAILABLE, CashMove(ENV, f"a{at}", "adjustment", 0, -amount, "x")), at * MS)


def sent(account, at):
    gate = account.on_clock(at * MS)
    assert gate.rejections == () and all(s.body == CancelRequested(ENV, "i1", s.body.evidence_id) for s in gate.submissions)
    return [s.request_id for s in gate.submissions]


def kinds(account):
    return {a["kind"] for a in account.oms.alerts().values()}


@pytest.mark.parametrize("limit, alert", [("daily_loss_e6", "daily_loss"), ("drawdown_e6", "drawdown")])
def test_loss_cancels_resting_once_and_keeps_the_reservation(make, limit, alert):  # noqa: F811
    account = make(**{limit: LOSS})
    resting(account, ACCEPTED)
    lose(account, LOSS - 100)
    assert sent(account, 1200) == [] and kinds(account) == set()
    lose(account, 100, 1300)
    held = account.oms.account.reserved_e6("i1")
    assert held > 0 and sent(account, 1300) == ["i1:cancel:1"] and sent(account, 1301) == []
    assert kinds(account) == {alert} and account.oms.account.reserved_e6("i1") == held
    again = dataclasses.replace(chain_intent(), intent_id="i2")
    assert account.on_intents((again,), 1400 * MS).rejections == (("i2", f"alert:{alert}"),)
    say(account, ends("cancelled"), at=1500)
    assert account.oms.order("i1").state == "CANCELED" and account.oms.account.reserved_e6("i1") == 0 and sent(account, 1500) == []


def test_fill_during_the_cancel_is_still_booked(make):  # noqa: F811
    account = make(daily_loss_e6=LOSS)
    resting(account, ACCEPTED)
    lose(account)
    assert sent(account, 1200) == ["i1:cancel:1"]
    say(account, ("fill", Fill(ENV, "f1", "i1", TICKER, "yes", 5400, 200, "maker", 1050 * MS, 1, "b")), ends("cancelled", 200), at=1300)
    order = account.oms.order("i1")
    assert (order.state, order.booked_e2) == ("CANCELED", 200) and account.oms.account.reserved_e6("i1") == 0


def test_order_in_flight_is_cancelled_once_accepted(make):  # noqa: F811
    account = make(daily_loss_e6=LOSS)
    resting(account)
    lose(account)
    assert sent(account, 1200) == [] and account.oms.order("i1").state == "SENDING"
    say(account, ACCEPTED, at=1300)
    assert sent(account, 1300) == ["i1:cancel:1"]


def test_loss_of_a_time_varying_valuation_is_noticed_without_any_intent(tmp_path):
    account = ReplayAccount(tmp_path / "v.db", environment=ENV, account="SYN", cash_e6={0: CASH}, fees=Fixed("0.07"), fee_environment=ENV, precision_e6=100,
                            precision_verified=False, sources={**SOURCES, "valuation": "v1"}, scopes=lambda t: None, risk=config(drawdown_e6=LOSS), start_ns=0,
                            pnl_e6=lambda me: 0 if me._now < 2000 * MS else -LOSS)  # fmt: skip
    try:
        assert sent(account, 1999) == [] and kinds(account) == set()
        assert sent(account, 2000) == [] and kinds(account) == {"drawdown"}
    finally:
        account.close()


def test_any_alert_needing_review_cancels_resting(make):  # noqa: F811
    account = make()
    resting(account, ACCEPTED)
    say(account, ends("cancelled", 999_999), at=1200)  # 成交量不可能超过委托量
    assert kinds(account) and sent(account, 1200) == ["i1:cancel:1"]


REJECTED = "cancel_rejected", Note("i1", "unknown_order")


@pytest.mark.parametrize("bodies", [(ACCEPTED, REJECTED), (REJECTED, ACCEPTED)])
def test_cancel_that_overtook_its_order_is_sent_again(make, bodies):  # noqa: F811
    """抖动可使撤单先于委托到达，交易所答“没有此单”；委托随后挂上，撤单须补发，否则一直挂着。"""
    account = make()
    resting(account)
    first = account.on_intents((CancelRequested(ENV, "i1", "user"),), 1001 * MS)
    assert [s.request_id for s in first.submissions] == ["i1:cancel:1"] and sent(account, 1002) == []
    held = account.oms.account.reserved_e6("i1")
    say(account, *bodies)
    assert account.oms.account.reserved_e6("i1") == held > 0  # “没有此单”不等于已撤
    assert sent(account, 1100) == ["i1:cancel:2"] and sent(account, 1101) == [] and kinds(account) == set()


def test_cancel_of_an_order_never_sent_is_refused_here(make):  # noqa: F811
    """从未提交的、被风控拒绝的，以及排在委托之前的撤单，都不送往交易所。"""
    account = make(order_e6=1)
    cancel = lambda name: CancelRequested(ENV, name, "user")  # noqa: E731
    gate = account.on_intents((cancel("i1"), chain_intent(), cancel("i1"), cancel("zz")), 1000 * MS)
    assert gate.submissions == () and [r for r in gate.rejections if r[1] == "order_not_live"] == [(n, "order_not_live") for n in ("i1", "i1", "zz")]


def test_cancel_rejected_because_closed_waits_for_the_close(make):  # noqa: F811
    account = make()
    resting(account, ACCEPTED)
    account.on_intents((CancelRequested(ENV, "i1", "user"),), 1101 * MS)
    say(account, ("cancel_rejected", Note("i1", "already_closed")), at=1200)
    assert sent(account, 1200) == []


def test_order_that_reappears_after_rejection_is_cancelled(make):  # noqa: F811
    account = make()
    resting(account, ends("rejected", kind="rejected"), ACCEPTED)
    assert kinds(account) == {"order_resurfaced"} and sent(account, 1200) == ["i1:cancel:1"]


def test_quiet_clock_writes_nothing(make):  # noqa: F811
    account = make()
    resting(account, ACCEPTED)
    account.on_clock(1200 * MS)
    before = account.oms.store.db.total_changes
    assert account.on_clock(1300 * MS) == GateResult() and account.oms.store.db.total_changes == before


# ---- 与调度器、模拟交易所联合 ----


def gtc(name="i1"):
    return dataclasses.replace(chain_intent(tif="gtc"), intent_id=name, valid_until_ns=4900 * MS)


def chain(account, later=None, *first, seed=1, jitter_ms=0):
    cfg = ReplayConfig(ENV, 1000 * MS, 9000 * MS, 1000 * MS, LatencyModel(10 * MS, 40 * MS, 30 * MS, jitter_ns=jitter_ms * MS), TiePolicy.ADVERSE_FIRST, seed, {},
                       {"book": "0" * 64}, "test")  # fmt: skip
    venue = SimVenue(data_environment=ENV, rules=lambda *_: RULES, grade=lambda *_: Grade.C, gtc="rest")
    plan = FixedIntents({1000 * MS: (gtc(), *first), **(later or {})}, cfg.decision_times())
    result = replay(cfg, market(), {"book": visible_books(market())}, plan, venue, account)
    account.ledger.audit()
    return result, venue


def of(result, kind):
    return [t for t in result.trace if t["type"] == kind]


def test_loss_halt_end_to_end(make):  # noqa: F811
    """成交 200 后按保守估值亏损 1,114,800，恰达限额：剩余挂单被撤，之后的意图被拒，两端对账只剩停机告警。"""
    limits, later = {"daily_loss_e6": 1_114_800}, {3000 * MS: (gtc("i2"),)}
    account = make(**limits)
    r, venue = chain(account, later)
    (guard,) = of(r, "guard")
    fill = next(t for t in of(r, "report") if t["report"]["kind"] == "fill")
    assert guard["cause"] == "report" and guard["at_ns"] == fill["at_ns"] and [s["request_id"] for s in guard["submissions"]] == ["i1:cancel:1"]
    (record,) = venue.records()
    assert (record.closed_reason, record.cause, record.closed_at_ns) == ("cancelled", "user", guard["at_ns"] + 50 * MS)
    assert of(r, "gate")[-1]["rejections"] == [["i2", "alert:daily_loss"]]
    assert reconcile(venue.records(), account) == ("alert:daily_loss",) and account.oms.account.cash_e6() == {0: CASH - 1_114_800 + 2_000_000}
    assert chain(make(**limits), later)[0].trace_sha256 == r.trace_sha256


def test_one_unit_below_the_limit_nothing_is_cancelled(make):  # noqa: F811
    account = make(daily_loss_e6=1_114_801)
    r, venue = chain(account)
    assert of(r, "guard") == [] and venue.record("i1").closed_reason == "expired" and reconcile(venue.records(), account) == ()


def test_overtaking_cancel_is_resent_end_to_end(make):  # noqa: F811
    """同一决策里下单又撤单，抖动使两者先后不定。无论谁先到，最后都由撤单终结，且两端一致。"""
    resent = set()
    for seed in range(6):
        account = make()
        r, venue = chain(account, None, CancelRequested(ENV, "i1", "user"), seed=seed, jitter_ms=100)
        first = [t["request_id"] for t in of(r, "arrival")][0]
        assert [s["request_id"] for t in of(r, "guard") for s in t["submissions"]] == (["i1:cancel:2"] if first == "i1:cancel:1" else [])
        assert venue.record("i1").cause == "user" and reconcile(venue.records(), account) == ()
        resent.add(first)
    assert resent == {"i1", "i1:cancel:1"}
