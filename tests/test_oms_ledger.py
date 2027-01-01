"""OMS 接正式账本，再接回放与模拟交易所：一条意图从决策到资金到账。金额与 docs/replay-and-ledger.md 手算一致。"""

import dataclasses
import json
import re
import sqlite3
from contextlib import contextmanager
from itertools import permutations
from types import SimpleNamespace

import pytest

from kqr.book.types import Book as Depth
from kqr.catalog.fees import FeeTable
from kqr.catalog.types import FeeVersion
from kqr.core.visibility import Answer
from kqr.ledger.types import CancelRequested, CashMove, Determination, Fill, Intent, MarketRef, OrderClosed, Reviewed, SettlementPaid
from kqr.oms.engine import LIVE, Oms, Order, Refused, Timing
from kqr.oms.ledger_account import LedgerAccount
from kqr.oms.ports import AccountFailed, Scopes, VenueOrder
from kqr.oms.replay_account import ReplayAccount
from kqr.oms.risk import LIMITS, RiskConfig
from kqr.oms.store import FORMAT, Fenced, UnsupportedFormat
from kqr.replay.api import Event, Kind, LatencyModel, Report, Tier, TiePolicy
from kqr.replay.baselines import FixedIntents
from kqr.replay.engine import ReplayConfig, replay
from kqr.sim.evidence import Grade
from kqr.sim.taker import PriceGrid
from kqr.sim.venue import MarketRules, Note, SimVenue
from oms_fakes import NS, LocalVenue, intent, scopes
from test_fees import SCHEDULE, T0, H, Polls
from test_oms import World
from replay_stubs import ENV, MS, visible_books


class Fixed:
    """自始就知道、永不变化的合成费率。"""

    def __init__(self, taker):
        self.taker, self.known = taker, True

    def fee_as_of(self, environment, series, event, trade_ns, known_ns):
        if not self.known:
            return Answer(reason="not_yet_available")
        version = FeeVersion("fee-" + self.taker, "series", series, "quadratic", "1", self.taker, "0", "0", 0, None, "order_accumulator_v1", None,
                             "https://example.invalid/fees", "scenario", "synthetic")
        return Answer(version, evidence_id="fees:0", available_at_ns=0, tier="V1")


CASH, TICKER = 100_000_000, "KXSYN-A"
RULES = MarketRules(PriceGrid(((0, 10_000, 100),)), 1, 0, 5000 * MS)
SOURCES = {"fees": "fee-1", "scopes": "synthetic"}


def config(**limits):
    return RiskConfig.load({
        "accounts": ["SYN"], "environments": [ENV], "allow_resting": True, "risk_day_timezone": "UTC",
        "limits": {**{k: CASH for k in LIMITS}, "inflight_orders": 10, **limits},
    })


class LedgerWorld(World):
    """与 test_oms 相同的场景，换成正式账本。交易所替身每张收 1 美分，这里改为零费用。"""

    overrides = {}

    def __init__(self, path):
        super().__init__(path)
        self.fees = Fixed("0")

    def start(self, sync=True):
        if self.oms:
            self.oms.close()

        def account(db):
            self.accounts.append(LedgerAccount(db, ENV, self.fees, fee_environment=ENV, precision_e6=100, precision_verified=False))
            return self.accounts[-1]

        self.oms = Oms(self.path / "oms.db", environment=ENV, account="SYN", venue=self.venue, open_account=account, scopes=scopes,
                       risk=config(**self.overrides), pnl_e6=lambda: self.pnl, clock=lambda: self.now, timing=Timing(5 * NS, 60 * NS))
        if self.accounts[-1].cash_e6().get(0) is None:
            assert self.oms.record(CashMove(ENV, "deposit", "external_flow", 0, CASH, "synthetic")) is None
        if sync:
            assert self.oms.sync() == []
        return self.oms


@pytest.fixture
def w(tmp_path, monkeypatch):
    monkeypatch.setattr("oms_fakes.FEE_E4", 0)
    world = LedgerWorld(tmp_path)
    world.start()
    yield world
    world.oms.close()


def test_lost_response_and_restart_with_real_ledger(w):
    w.venue.lose_response = True
    w.oms.submit(intent())
    assert w.reserved() >= 5_000_000
    w.venue.lose_response = False
    w.start()  # 含对账：持仓与现金须和对方一致
    assert w.oms.order("i1").state == "FILLED" and w.external() == 1 and w.reserved() == 0
    assert w.accounts[-1].positions() == {"SYN-A": 1000} and w.accounts[-1].cash_e6() == {0: CASH - 5_000_000}


def test_cancel_race_with_real_ledger(w):
    w.venue.depth["SYN-A"] = 0
    w.oms.submit(intent(tif="gtc"))
    race = w.venue.trade("X1", 400)
    w.oms.request_cancel("i1", "op")
    assert w.oms.order("i1").state == "CLOSING" and w.reserved() >= 2_000_000
    w.oms.on_fills([race, race])
    assert w.oms.order("i1").state == "CANCELED" and w.reserved() == 0
    assert w.oms.sync() == []


def test_unknown_fee_refuses_before_sending(w):
    w.fees.known = False
    assert w.oms.submit(intent()).reason == "fee_unknown" and w.venue.submits == []


def test_fill_without_fee_is_held_then_booked_once_known(w):
    w.venue.depth["SYN-A"] = 0
    w.oms.submit(intent(tif="gtc"))
    w.fees.known = False
    w.oms.on_fills([w.venue.trade("X1", 400)])
    assert w.alerts() == ["fill_not_booked"] and w.oms.order("i1").booked_e2 == 0
    w.fees.known = True
    for _ in range(2):
        w.oms.sync()
    assert w.oms.order("i1").booked_e2 == 400 and w.accounts[-1].positions() == {"SYN-A": 400}


def test_rollback_reopens_the_ledger(w, monkeypatch):
    monkeypatch.setattr(w.oms, "_save", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        w.oms.submit(intent())
    monkeypatch.undo()
    assert w.accounts[-1].cash_e6() == {0: CASH} and w.reserved() == 0
    assert w.oms.sync() == [] and w.oms.submit(intent("i2")).state == "CLOSING"


def test_closing_order_uses_no_limit(w):
    """额度用满后仍能平仓：平仓不新增占用。"""
    w.oms.submit(intent())
    w.oms.on_fills(w.venue.fills())
    w.overrides = {"market_e6": 5_000_000}
    w.start()
    assert w.oms.submit(intent("more", count_e2=100)).reason == "limit:market_e6"
    assert w.oms.submit(intent("close", outcome_side="no")).state == "CLOSING"
    w.oms.on_fills(w.venue.fills())
    assert w.accounts[-1].positions() == {} and w.oms.sync() == []


def test_settlement_is_available_only_once_paid(w):
    w.oms.submit(intent())
    w.oms.on_fills(w.venue.fills())
    assert w.oms.record(Determination(ENV, "SYN-A", 0, 10_000, w.now, "r")) is None
    assert w.accounts[-1].cash_e6() == {0: CASH - 5_000_000}
    for _ in range(2):
        assert w.oms.record(SettlementPaid(ENV, "SYN-A", 0, w.now, "p")) is None
    assert w.accounts[-1].cash_e6() == {0: CASH + 5_000_000}


def test_rejected_fact_blocks_until_reviewed(w):
    assert w.oms.record(Determination(ENV, "SYN-A", 0, 10_000, w.now, "r")) is None
    assert w.oms.record(Determination(ENV, "SYN-A", 0, 0, w.now, "other"))  # 同一修订号，内容相反
    assert w.alerts() == ["ledger_rejected"] and w.oms.submit(intent()).state == "REFUSED"


def test_rejected_correction_changes_nothing(w, monkeypatch):
    w.venue.lose_request = True
    w.oms.submit(intent())
    w.now += 6 * NS
    w.oms.tick()
    w.oms.resolve_absent("i1", "reviewer", "checked", "t")
    w.venue.lose_request = False
    w.venue.submit("i1", intent(), 1000)
    w.oms.sync()
    before = w.oms.order("i1")
    monkeypatch.setattr(w.oms.account, "correct_close", lambda *a: "synthetic_refusal")
    with pytest.raises(Refused):
        w.oms.correct_close("i1", "reviewer", "checked", "t")
    assert w.oms.order("i1") == before and "ledger_rejected" in w.alerts() and w.accounts[-1].positions() == {}


# ---- 回放 ----


def event(seq, ms, seen, kind, payload=None, stream="book"):
    return Event(stream, seq, kind, (ENV, TICKER), ms * MS, MS, seen * MS, Tier.V1, f"{stream}:{seq}", payload)


def market():
    """手算样例 F1 的盘口；6 秒公布结果，7 秒到账。"""
    book = Depth(((5000, 1000),), ((5400, 200), (5600, 300)), 0, 0, None, "snap", "lane")
    return [
        event(1, 100, 150, Kind.BOOK, book),
        event(1, 6000, 6100, Kind.RESULT, Determination(ENV, TICKER, 0, 10_000, 6000 * MS, "r"), "life"),
        event(2, 7000, 7100, Kind.FUNDS_AVAILABLE, SettlementPaid(ENV, TICKER, 0, 7000 * MS, "p"), "life"),
    ]


def chain_intent(tif="ioc"):
    ref = MarketRef(TICKER, "KXSYN", "KXSYN", 0, 1, "binary_1usd")
    return Intent(ENV, "i1", "fixed", ref, "yes", 5500, 400, tif, 1000 * MS, 2000 * MS, ("synthetic",), None)


def run(events, *intents, account, later=None, gtc="reject", rules=lambda *_: RULES):
    cfg = ReplayConfig(ENV, 1000 * MS, 9000 * MS, 1000 * MS, LatencyModel(10 * MS, 40 * MS, 30 * MS), TiePolicy.ADVERSE_FIRST, 1, {},
                       {"book": "0" * 64}, "test")
    venue = SimVenue(data_environment=ENV, rules=rules, grade=lambda *_: Grade.C, gtc=gtc)
    strategy = FixedIntents({1000 * MS: intents, **(later or {})}, cfg.decision_times())
    result = replay(cfg, events, {"book": visible_books(events)}, strategy, venue, account)
    account.ledger.audit()
    return result, venue


@pytest.fixture
def make(tmp_path):
    opened = []

    def build(watch=None, **limits):
        path = tmp_path / str(len(opened))
        path.mkdir()
        cls = ReplayAccount if watch is None else type("Watch", (ReplayAccount,), {"on_report": watch})
        opened.append(cls(
            path / "oms.db", environment=ENV, account="SYN", cash_e6={0: CASH}, fees=Fixed("0.07"), fee_environment=ENV, precision_e6=100,
            precision_verified=False, sources=SOURCES, scopes=lambda t: Scopes("KXSYN", None, "SYN-U"), risk=config(**limits), start_ns=0,
        ))
        opened[-1].path = path / "oms.db"
        return opened[-1]

    yield build
    for account in opened:
        account.close()


def settled(account):
    return account.oms.account.cash_e6(), account.oms.account.positions()


def test_replay_chain_matches_hand_calculation(make):
    account = make()
    r, _ = run(market(), chain_intent(), account=account)
    assert settled(account) == ({0: CASH - 1_114_800 + 2_000_000}, {})
    assert (account.oms.order("i1").state, account.oms.order("i1").booked_e2) == ("CANCELED", 200)
    assert account.oms.alerts() == {} and account.oms.account.reserved_e6("i1") == 0
    assert r.manifest["account"]["config"]["risk"]["limits"]["order_e6"] == CASH
    assert r.manifest["account"]["config"]["sources"] == SOURCES


def test_replay_is_repeatable(make):
    a, b = (run(market(), chain_intent(), account=make())[0] for _ in range(2))
    assert (a.manifest_sha256, a.trace_sha256) == (b.manifest_sha256, b.trace_sha256)


def test_replay_limit_rejects_and_shrinks(make):
    account = make(order_e6=1)
    r, venue = run(market(), chain_intent(), account=account)
    (gate,) = [t for t in r.trace if t["type"] == "gate"]
    assert gate["rejections"] == [["i1", "limit:order_e6"]] and venue.records() == () and settled(account)[0] == {0: CASH}


def test_replay_repeated_intent_is_sent_once(make):
    account = make()
    r, venue = run(market(), chain_intent(), chain_intent(), account=account)
    assert len(venue.records()) == 1 and settled(account)[0] == {0: CASH - 1_114_800 + 2_000_000}


def test_replay_cancel_in_flight_keeps_reservation(make):
    moves = []

    def watch(self, report, now_ns):
        before = self.oms.account.reserved_e6("i1") > 0
        ReplayAccount.on_report(self, report, now_ns)
        moves.append((report.kind, before, self.oms.account.reserved_e6("i1") > 0))

    account = make(watch)
    order = dataclasses.replace(chain_intent(tif="gtc"), valid_until_ns=4900 * MS)
    run(market(), order, later={3000 * MS: (CancelRequested(ENV, "i1", "user"),)}, gtc="rest", account=account)
    assert moves == [("accepted", True, True), ("fill", True, True), ("rested", True, True), ("closed", True, False)]
    assert account.oms.order("i1").state == "CANCELED" and settled(account)[0] == {0: CASH - 1_114_800 + 2_000_000}


def test_replay_cancel_of_finished_order_is_refused_locally(make):
    account = make()
    r, _ = run(market(), chain_intent(), later={3000 * MS: (CancelRequested(ENV, "i1", "user"),)}, account=account)
    assert [t for t in r.trace if t["type"] == "gate"][-1]["rejections"] == [["i1", "order_not_live"]]


def agree(account, reports, state, reason, filled, cash):
    """原回报、OMS、账本三处的终态一致，只记一次终态、一次释放；重开库后不变。"""
    (final,) = [r for r in reports if isinstance(r.body, OrderClosed)]
    assert (final.body.reason, final.body.filled_count_e2) == (reason, filled)

    def check(oms):
        order, db = oms.order("i1"), oms.store.db
        assert (order.state, order.closed_reason, order.closed_evidence_id) == (state, reason, final.report_id)
        assert (order.booked_e2, order.declared_e2, order.ledger_closed_e2) == (filled, filled, filled)
        facts = [json.loads(b) for (b,) in db.execute("SELECT body FROM ledger_facts WHERE status='applied' ORDER BY seq")]
        closes = [f for f in facts if f["fact"] == "OrderClosed"]
        assert [(f["reason"], f["filled_count_e2"], f["evidence_id"]) for f in closes] == [(reason, filled, "book:1" if state == "FILLED" else final.report_id)]  # 全部成交时，最后一笔成交即为终态依据
        entries = [json.loads(b) for (b,) in db.execute("SELECT body FROM ledger_entries ORDER BY seq")]
        assert oms.account.reserved_e6("i1") == 0
        if not filled:  # 冻结一次、全额释放一次
            assert [e["cause_type"] for e in entries] == ["external_flow", "reserve", "release"]
        assert oms.account.cash_e6() == {0: cash} and oms.alerts() == {}
        return order, entries

    before = check(account.oms)
    account.close()
    with reopened(account) as oms:
        assert check(oms) == before


@contextmanager
def reopened(account):
    def ledger(db):
        return LedgerAccount(db, ENV, Fixed("0.07"), fee_environment=ENV, precision_e6=100, precision_verified=False)

    oms = Oms(account.path, environment=ENV, account="SYN", venue=account.oms.venue, open_account=ledger, scopes=lambda t: None, risk=config(),
              pnl_e6=lambda: 0, clock=lambda: 9000 * MS, timing=Timing(0, 0))
    try:
        yield oms
    finally:
        oms.close()


def recorded(make):
    """记下送达账户的每条回报。"""
    reports = []

    def watch(self, report, now_ns):
        reports.append(report)
        ReplayAccount.on_report(self, report, now_ns)

    return make(watch), reports


HALTED = event(9, 500, 550, Kind.MARKET_HALT, stream="life0")
RESTS = {"tif": "gtc", "valid_until_ns": 2500 * MS}


@pytest.mark.parametrize("patch,extra,later,state,reason,filled", [
    ({}, [HALTED], {}, "REJECTED", "rejected", 0),
    ({"valid_until_ns": 1005 * MS}, [], {}, "CANCELED", "expired", 0),  # 送达时已失效
    ({"limit_yes_e4": 5300}, [], {}, "CANCELED", "ioc_remainder", 0),  # 真实的 IOC 零成交
    ({"limit_yes_e4": 5300, "tif": "fok"}, [], {}, "CANCELED", "fok_unfilled", 0),
    ({"count_e2": 200}, [], {}, "FILLED", "filled", 200),
    (RESTS, [event(2, 3000, 3050, Kind.BOOK, market()[0].payload)], {}, "CANCELED", "expired", 200),
    ({**RESTS, "valid_until_ns": 4900 * MS}, [], {3000 * MS: (CancelRequested(ENV, "i1", "user"),)}, "CANCELED", "cancelled", 200),
], ids=["rejected", "expired-on-arrival", "ioc-none", "fok-none", "filled", "gtc-expired", "gtc-cancelled"])
def test_replay_keeps_the_original_terminal_reason(make, patch, extra, later, state, reason, filled):
    """G6-OMS-08：拒单、过期、主动撤单与未成交余量各记各的，不由成交量与 TIF 推测。"""
    account, reports = recorded(make)
    order = dataclasses.replace(chain_intent(), **patch)
    events = sorted([market()[0], *extra], key=lambda e: e.available_at_ns)
    run(events, order, later=later, gtc="rest", account=account)
    agree(account, reports, state, reason, filled, CASH - (1_114_800 if filled else 0))


def deliver(account, *bodies):
    """直接送达回报，内容为 (种类, 正文)。返回送达的回报。"""
    account.on_intents((chain_intent(),), 1000 * MS)
    reports = [Report(getattr(b, "evidence_id", f"n{i}"), "i1", (ENV, TICKER), 1050 * MS, k, b) for i, (k, b) in enumerate(bodies)]
    for i, r in enumerate(reports):
        account.on_report(r, (1100 + i) * MS)
    return reports


FILL = ("fill", Fill(ENV, "f1", "i1", TICKER, "yes", 5400, 200, "taker", 1050 * MS, 1, "book:1"))
ACCEPTED = ("accepted", Note("i1"))


def ends(reason, filled=0, evidence="c", kind="closed"):
    return kind, OrderClosed(ENV, "i1", filled, reason, evidence)


@pytest.mark.parametrize("order", list(permutations([ACCEPTED, FILL, ends("expired", 200)])))
def test_replay_terminal_reason_in_any_order_with_repeats(make, order):
    account = make()
    reports = deliver(account, *(b for b in order for _ in range(2)))
    agree(account, list({r.report_id: r for r in reports}.values()), "CANCELED", "expired", 200, CASH - 1_114_800)


def test_replay_reason_arrives_after_every_fill(make):
    """成交先到齐，订单已了结；随后的终态回报只补记原因与证据。"""
    account = make()
    whole = ("fill", dataclasses.replace(FILL[1], count_e2=400))
    deliver(account, ACCEPTED, whole)
    assert (account.oms.order("i1").state, account.oms.order("i1").closed_reason) == ("FILLED", None)
    entries = account.oms.store.db.execute("SELECT count(*) FROM ledger_entries").fetchone()
    for _ in range(2):
        account.on_report(Report("c", "i1", (ENV, TICKER), 1050 * MS, *ends("filled", 400)), 1200 * MS)
    order = account.oms.order("i1")
    assert (order.state, order.closed_reason, order.closed_evidence_id) == ("FILLED", "filled", "c")
    assert account.oms.store.db.execute("SELECT count(*) FROM ledger_entries").fetchone() == entries and account.oms.alerts() == {}


def test_replay_repeated_rejection_releases_once(make):
    account = make()
    reports = deliver(account, *[ends("rejected", kind="rejected")] * 3)
    agree(account, reports[:1], "REJECTED", "rejected", 0, CASH)


@pytest.mark.parametrize("bodies,state,reason", [
    ([ends("rejected", kind="rejected"), ACCEPTED], "CANCEL_PENDING", None),  # 拒收后又出现
    ([ends("ioc_remainder"), ends("rejected", 0, "d", "rejected")], "CLOSING", "ioc_remainder"),
    ([ends("ioc_remainder"), ends("expired", 0, "d")], "CLOSING", "ioc_remainder"),
    ([ACCEPTED, ends("rejected", kind="rejected")], "OPEN", None),  # 已受理的订单不可能再被拒收
    ([ends("filled", 200)], "SENDING", None),
    ([ends("fok_unfilled")], "SENDING", None),
    ([ends("cancelled", 400)], "SENDING", None),
    ([ends("rejected", 200, kind="rejected")], "SENDING", None),
], ids=["resurfaced", "closed-then-rejected", "two-reasons", "accepted-then-rejected", "filled-short", "fok-on-ioc", "cancelled-whole", "rejected-with-fills"])
def test_replay_contradictory_terminal_is_alerted_not_applied(make, bodies, state, reason):
    account = make()
    deliver(account, *bodies)
    order = account.oms.order("i1")
    assert (order.state, order.closed_reason) == (state, reason)
    assert {a["kind"] for a in account.oms.alerts().values()} == {"order_resurfaced" if state == "CANCEL_PENDING" else "order_mismatch"}
    assert (account.oms.account.reserved_e6("i1") > 0) == (order.ledger_closed_e2 is None)


def sides(order):
    """订单与账本各自的终态：状态、对方原因与证据、账本原因与证据。"""
    return order.state, (order.closed_reason, order.closed_evidence_id), (order.ledger_reason, order.ledger_evidence_id)


def books(oms):
    return oms.account.cash_e6(), oms.account.reserved_e6("i1"), oms.store.db.execute("SELECT count(*) FROM ledger_entries").fetchone()


def facts(oms, kind):
    rows = [json.loads(b) for (b,) in oms.store.db.execute("SELECT body FROM ledger_facts WHERE status='applied' ORDER BY seq")]
    return [f for f in rows if f["fact"] == kind]


def test_rejected_then_reappeared_then_cancelled_needs_a_human(make):
    """G6-OMS-09：成交量都是零，但账本记的是拒收、对方最后说是撤单。两份证据都保留，人工更正一次后才算对齐。"""
    account = make()
    deliver(account, ends("rejected", evidence="r", kind="rejected"), ACCEPTED)
    released = books(account.oms)
    for at in (1300, 1301):  # 重复送达
        account.on_report(Report("x", "i1", (ENV, TICKER), 1050 * MS, *ends("cancelled", evidence="x")), at * MS)
    apart = "CLOSING", ("cancelled", "x"), ("rejected", "r")
    alerts = account.oms.alerts()
    assert sides(account.oms.order("i1")) == apart and books(account.oms) == released == ({0: CASH}, 0, released[2])
    assert {a["kind"]: a["evidence_id"] for a in alerts.values()} == {"order_resurfaced": "n1", "order_mismatch": "x"}
    account.close()
    with reopened(account) as oms:
        assert sides(oms.order("i1")) == apart and books(oms) == released and oms.alerts() == alerts
        assert oms.sync() == ["closing:i1"]
        for alert_id in alerts:
            with pytest.raises(Refused):  # 未对齐之前不能解除
                oms.clear(alert_id, "reviewer", "checked", "t")
        oms.correct_close("i1", "reviewer", "checked", "t")
        with pytest.raises(Refused):
            oms.correct_close("i1", "reviewer", "checked", "again")
    with reopened(account) as oms:
        assert sides(oms.order("i1")) == ("CANCELED", ("cancelled", "x"), ("cancelled", "t")) and books(oms) == released
        assert [(f["reason"], f["evidence_id"]) for f in facts(oms, "OrderClosed")] == [("rejected", "r")]  # 原记录不改写
        (fix,) = facts(oms, "CloseCorrected")
        assert fix["filled_count_e2"] == 0 and all(t in fix["note"] for t in ("reviewer: checked", "rejected", "cancelled", "r", "x"))
        for alert_id in alerts:
            oms.clear(alert_id, "reviewer", "checked", "t")
        assert oms.alerts() == {}


def dump(path):
    db = sqlite3.connect(path)
    try:
        return "\n".join(db.iterdump())
    finally:
        db.close()


@pytest.mark.parametrize("patch,state", [({"count_e2": 200}, "FILLED"), ({}, "CANCELED")])
def test_older_format_is_refused_at_startup_untouched(make, tmp_path, patch, state):
    """G6-OMS-10：旧库的订单没有终态原因。启动即拒绝，不等到处理回报才出错；旧库内容不变。"""
    account = make()
    run(market()[:1], dataclasses.replace(chain_intent(), **patch), account=account)
    assert account.oms.order("i1").state == state
    account.close()
    new = dump(account.path)
    old = re.sub(r'"(closed_reason|closed_evidence_id|ledger_reason|ledger_evidence_id|claims|ruled)":(null|"[^"]*"|\d+|\[\]|\[\[.*?\]\]),', "", new)
    old = old.replace(f"""INSERT INTO "oms_meta" VALUES('format','{FORMAT}');\n""", "")
    assert "ledger_reason" not in old and "'format'" not in old
    account.path = tmp_path / "old.db"
    db = sqlite3.connect(account.path)
    db.executescript(old)
    db.close()
    before = dump(account.path)
    for _ in range(2):
        with pytest.raises(UnsupportedFormat, match="另建"):
            with reopened(account):
                pass
    assert dump(account.path) == before


def test_order_fields_are_tied_to_the_format():
    """订单字段有增减时须提高 FORMAT，否则旧库会被误读。"""
    assert FORMAT == "3" and " ".join(f.name for f in dataclasses.fields(Order)) == (
        "intent allow_reduce state count_e2 reason epoch order_id booked_e2 seen_e2 declared_e2 ledger_closed_e2 closed_reason closed_evidence_id "
        "ledger_reason ledger_evidence_id claims ruled cancel_requested since_ns sent_at_ns absent_checks absent_since_ns"
    )


def test_reason_given_later_than_the_guess_needs_a_human(w):
    """对方先前没给原因，账本按撤单记；后来说是过期。订单退回待更正，不静默分裂。"""
    w.venue.depth["SYN-A"] = 0
    w.oms.submit(intent(tif="gtc"))
    w.oms.on_order(closed(0, "first"))
    before = books(w.oms)
    assert sides(w.oms.order("i1")) == ("CANCELED", (None, "first"), ("cancelled", "first"))
    for _ in range(2):
        w.oms.on_order(dataclasses.replace(closed(0, "second"), reason="expired"))
    assert sides(w.oms.order("i1")) == ("CLOSING", ("expired", "second"), ("cancelled", "first"))
    w.now += 6 * NS
    w.oms.tick()
    assert w.alerts() == ["order_mismatch"]  # 成交已到齐，不误报缺成交
    w.oms.correct_close("i1", "reviewer", "checked", "t")
    assert sides(w.oms.order("i1")) == ("CANCELED", ("expired", "second"), ("expired", "t")) and books(w.oms) == before


def test_replay_rejection_refused_by_ledger_releases_nothing(make, monkeypatch):
    """账本没有受理拒单终态：订单停在原状态、预留不动；同一回报再次送达时才了结。"""
    account = make()
    close = account.oms.account.close
    monkeypatch.setattr(account.oms.account, "close", lambda *a: "synthetic_refusal")
    (report,) = deliver(account, ends("rejected", kind="rejected"))
    order = account.oms.order("i1")
    assert (order.state, order.closed_reason) == ("SENDING", None) and account.oms.account.reserved_e6("i1") > 0
    assert [a["kind"] for a in account.oms.alerts().values()] == ["ledger_rejected"]
    monkeypatch.setattr(account.oms.account, "close", close)
    account.on_report(report, 1300 * MS)
    assert account.oms.order("i1").state == "REJECTED" and account.oms.account.reserved_e6("i1") == 0


def test_replay_reports_in_any_order(make):
    """回报各自延迟，终态可能先于成交到达。"""
    account = make()
    account.on_intents((chain_intent(),), 1000 * MS)
    entity = (ENV, TICKER)
    fill = Fill(ENV, "f1", "i1", TICKER, "yes", 5400, 200, "taker", 1050 * MS, 1, "book:1")
    for i, (kind, body) in enumerate([("closed", OrderClosed(ENV, "i1", 200, "ioc_remainder", "c")), ("fill", fill), ("fill", fill), ("accepted", Note("i1"))]):
        account.on_report(Report(f"r{i}", "i1", entity, 1050 * MS, kind, body), (1100 + i) * MS)
        assert (account.oms.account.reserved_e6("i1") > 0) == (i == 0)
    assert account.oms.order("i1").state == "CANCELED" and account.oms.alerts() == {}


def test_broken_books_survive_restart_as_broken(w, monkeypatch):
    """账本作废后重启仍是作废，不会因回滚而看似正常。"""
    from kqr.ledger.book import Book, BookFailed
    w.venue.depth["SYN-A"] = 0
    w.oms.submit(intent(tif="gtc"))
    fill = w.venue.trade("X1", 400)

    check = Book._check

    def broken(self, shard):  # 只在记入成交时失败，重算时结果相同
        if any(m.fills for m in self._markets.values()):
            raise BookFailed("synthetic breach")
        check(self, shard)

    monkeypatch.setattr(Book, "_check", broken)
    w.oms.on_fills([fill])
    assert "ledger_failed" in w.alerts() and w.accounts[-1].state.failed
    with pytest.raises(AccountFailed):
        w.oms.tick()
    assert w.venue.open_orders() == []
    assert w.oms.submit(intent("i2")).state == "REFUSED"
    assert "ledger_failed" in w.oms.sync()


def test_order_wrongly_ruled_absent_is_corrected_then_booked(w):
    """误判未下成后又成交：人工更正账本终态，原成交随即入账；账本异常另行复核。"""
    w.venue.lose_request = True
    w.oms.submit(intent())
    w.now += 6 * NS
    w.oms.tick()
    w.oms.resolve_absent("i1", "reviewer", "checked", "t")
    w.venue.lose_request = False
    w.venue.submit("i1", intent(), 1000)
    assert w.oms.sync() and w.accounts[-1].positions() == {}
    w.start(sync=False)  # 重启不丢待更正状态
    assert w.oms.order("i1").state == "CLOSING"
    assert w.oms.correct_close("i1", "reviewer", "checked", "t").state == "FILLED"
    assert w.accounts[-1].positions() == {"SYN-A": 1000} and w.reserved() == 0
    for n, incident in enumerate(w.accounts[-1].state.incidents()):
        assert w.oms.record(Reviewed(ENV, f"r{n}", incident.incident_id, "checked", "t")) is None
    for alert_id in w.oms.alerts():
        w.oms.clear(alert_id, "reviewer", "checked", "t")
    assert w.oms.sync() == []
    assert w.oms.submit(intent("i2", count_e2=100)).state == "CLOSING"


@pytest.mark.parametrize("sources,custom", [({"fees": "f"}, False), ({"fees": "f", "scopes": ""}, False), (SOURCES, True)])
def test_replay_inputs_must_carry_versions(tmp_path, sources, custom):
    """费率、分组与自定义估值会改变结果，须有版本写入运行清单。"""
    with pytest.raises(ValueError, match="版本"):
        ReplayAccount(
            tmp_path / "oms.db", environment=ENV, account="SYN", cash_e6={0: CASH}, fees=Fixed("0.07"), fee_environment=ENV, precision_e6=100,
            precision_verified=False, sources=sources, scopes=lambda t: None, risk=config(), start_ns=0, pnl_e6=(lambda me: 0) if custom else None,
        )


def test_replay_aborts_when_rules_break_while_an_order_rests(make):
    """规则失效时撤单抛错：运行中止，不产出结果，预留仍在。"""
    def rules(ticker, at_ns, *_):
        if at_ns >= 3000 * MS:
            raise ValueError("rules invalid")
        return RULES

    account = make()
    order = dataclasses.replace(chain_intent(tif="gtc"), valid_until_ns=4900 * MS)
    with pytest.raises(ValueError, match="rules invalid"):
        run(market(), order, later={3000 * MS: (CancelRequested(ENV, "i1", "user"),)}, gtc="rest", account=account, rules=rules)
    assert account.oms.order("i1").state == "CANCEL_PENDING" and account.oms.account.reserved_e6("i1") > 0


# ---- 账本拒收终态（G6-OMS-03）----


def closed(filled, evidence="v", order_id="X1", count=0):
    return VenueOrder(order_id, "i1", "SYN-A", 0, "canceled", filled, count, evidence)


def consistent(w, position, cash):
    """重启前后，对账、现金、持仓与预留都一致。"""
    for _ in range(2):
        for alert_id in w.oms.alerts():
            w.oms.clear(alert_id, "reviewer", "checked", "t")
        assert w.oms.sync() == [] and w.accounts[-1].positions() == position and w.accounts[-1].cash_e6() == {0: cash}
        assert w.reserved() == 0 and w.accounts[-1].state.order("i1").final_e2 == w.oms.order("i1").declared_e2
        w.start()


@pytest.mark.parametrize("tif,step,wrong", [("fok", 1, 500), ("gtc", 100, 350)])
def test_impossible_terminal_count_does_not_advance(w, tif, step, wrong):
    """FOK 只成一半、成交量不合数量步长：告警并保持冻结，正确的终态到达后照常了结。"""
    w.venue.lose_request = tif == "fok"
    w.venue.depth["SYN-A"] = 0
    order = intent(tif=tif)
    order = dataclasses.replace(order, market=dataclasses.replace(order.market, count_step_e2=step))
    before = w.oms.submit(order)
    held = w.reserved()
    for evidence in ("bad", "bad", "again"):  # 重复送达也不推进
        w.oms.on_order(closed(wrong, evidence))
        now = w.oms.order("i1")
        assert (now.state, now.declared_e2, now.ledger_closed_e2) == (before.state, None, None) and w.reserved() == held > 0
        assert "order_mismatch" in w.alerts() and w.accounts[-1].state.order("i1").final_e2 is None
    w.start(sync=False)
    assert w.oms.order("i1").declared_e2 is None and w.reserved() == held
    if w.venue.open_orders():
        w.venue.cancel("X1", "SYN-A", 0)
    w.oms.on_order(closed(0, "good"))
    assert (w.oms.order("i1").state, w.oms.order("i1").declared_e2) == ("CANCELED", 0)
    consistent(w, {}, CASH)


def test_ledger_close_reports_what_the_ledger_did(w):
    w.venue.depth["SYN-A"] = 0
    w.oms.submit(intent(tif="gtc"))
    account = w.accounts[-1]
    with w.oms.store.tx():
        for _ in range(2):  # 隔离后重复送达仍是未受理
            assert account.close("i1", 2000, "cancelled", "bad", w.now) == "closed_count_invalid"
        assert account.state.order("i1").final_e2 is None
        for _ in range(2):  # 成功后重复送达视为成功
            assert account.close("i1", 0, "cancelled", "good", w.now) is None
        assert account.state.order("i1").final_e2 == 0
        assert account.close("i1", 100, "cancelled", "good", w.now) == "conflicting_repeat"


@pytest.mark.parametrize("filled", [0, 1000])
def test_oms_waits_for_the_ledger_to_accept_the_close(w, monkeypatch, filled):
    """不论拒收原因：OMS 不先于账本推进，已入账成交不丢，账本受理后才了结。"""
    w.venue.depth["SYN-A"] = 0
    w.oms.submit(intent(tif="gtc"))
    fills = [w.venue.trade("X1", filled)] if filled else []
    if not filled:
        w.venue.cancel("X1", "SYN-A", 0)
    held = w.reserved()
    monkeypatch.setattr(LedgerAccount, "close", lambda *a: "synthetic_refusal")
    w.oms.on_fills(fills)
    w.oms.on_order(w.venue.find_orders("i1", "SYN-A", 0)[0])
    order = w.oms.order("i1")
    assert (order.declared_e2, order.ledger_closed_e2, order.booked_e2) == (None, None, filled) and order.state in LIVE
    assert w.alerts() == ["ledger_rejected"] and w.reserved() == (0 if filled else held)
    assert w.oms.submit(intent("i2")).state == "REFUSED"
    w.start(sync=False)
    monkeypatch.undo()
    monkeypatch.setattr("oms_fakes.FEE_E4", 0)
    w.oms.tick()
    w.oms.tick()
    assert w.oms.order("i1").state == ("FILLED" if filled else "CANCELED")
    consistent(w, {"SYN-A": 1000} if filled else {}, CASH - filled * 5000)


def test_release_refused_by_ledger_keeps_the_order_unknown(w, monkeypatch):
    w.venue.lose_request = True
    w.oms.submit(intent())
    w.now += 6 * NS
    w.oms.tick()
    held = w.reserved()
    monkeypatch.setattr(w.oms.account, "close", lambda *a: "synthetic_refusal")
    with pytest.raises(Refused):
        w.oms.resolve_absent("i1", "reviewer", "checked", "t")
    assert w.oms.order("i1").state == "UNKNOWN" and w.reserved() == held > 0 and w.alerts() == ["ledger_rejected", "unknown_order"]


def test_second_different_terminal_needs_a_human(w):
    """成交未到齐时，对方先后声明两个终态：不自动改账本，人工更正后才了结。"""
    w.venue.depth["SYN-A"] = 0
    w.oms.submit(intent(tif="gtc"))
    fills = [w.venue.trade("X1", 400)]
    w.venue.cancel("X1", "SYN-A", 0)
    w.oms.on_order(closed(300, "first"))
    w.oms.on_order(closed(400, "second"))
    assert w.oms.order("i1").state == "CLOSING" and w.accounts[-1].state.order("i1").final_e2 == 300 and w.alerts() == ["order_mismatch"]
    w.start(sync=False)
    (alert_id,) = w.oms.alerts()
    with pytest.raises(Refused):  # 更正前不能先清掉告警
        w.oms.clear(alert_id, "reviewer", "checked", "t")
    w.oms.on_fills(fills)
    w.oms.correct_close("i1", "reviewer", "checked", "t", filled_e2=400)
    assert w.oms.order("i1").state == "CANCELED"
    for n, incident in enumerate(w.accounts[-1].state.incidents()):
        w.oms.record(Reviewed(ENV, f"r{n}", incident.incident_id, "checked", "t"))
    consistent(w, {"SYN-A": 400}, CASH - 400 * 5000)


A, B = closed(300, "a"), closed(400, "b")


def dispute(w, steps, step_e2=100):
    """400 分 300 与 100 两笔成交。steps 依次为终态 A、B，成交 1、2，重启 R。"""
    w.venue.depth["SYN-A"] = 0
    order = intent(tif="gtc")
    w.oms.submit(dataclasses.replace(order, market=dataclasses.replace(order.market, count_step_e2=step_e2)))
    fills = {"1": w.venue.trade("X1", 300), "2": w.venue.trade("X1", 100)}
    w.venue.cancel("X1", "SYN-A", 0)
    for step in steps:
        if step == "R":
            w.start(sync=False)
        elif step in fills:
            w.oms.on_fills([fills[step]])
        else:
            w.oms.on_order({"A": A, "B": B}[step])
    return fills


def review_all(w):
    for n, incident in enumerate(w.accounts[-1].state.incidents()):
        w.oms.record(Reviewed(ENV, f"r{n}", incident.incident_id, "checked", "t"))
    for alert_id in w.oms.alerts():
        w.oms.clear(alert_id, "reviewer", "checked", "t")


@pytest.mark.parametrize("steps", ["AB", "ABA", "ABB", "ABRA", "ABA12", "ABA1", "ABA21", "A1BA2", "A1B", "1AB2A", "BA", "BAB12", "ABAB1RA2"])
def test_repeats_never_settle_a_disputed_count(w, steps):
    """G6-OMS-12：两种累计量都留存，重复、乱序、重启与成交到达都不能自行消除分歧；人工选定后恰好入账一次。"""
    fills = dispute(w, steps)
    order = w.oms.order("i1")
    first = 300 if steps.replace("1", "").startswith("A") else 400
    assert order.state == "CLOSING" and {c[:1] + c[2:] for c in order.claims} == {(300, "a"), (400, "b")}
    assert order.declared_e2 == order.ledger_closed_e2 == first and w.oms.sync()  # 裁决前沿用先到的一份，对账不通过
    for alert_id, alert in w.oms.alerts().items():
        if alert["kind"] == "order_mismatch":
            with pytest.raises(Refused, match="未对齐"):
                w.oms.clear(alert_id, "reviewer", "checked", "t")
    for pick in ({}, {"filled_e2": 350}):  # 不替人取最大值，也不接受对方没说过的数量
        with pytest.raises(Refused, match="选定"):
            w.oms.correct_close("i1", "reviewer", "checked", "t", **pick)
    w.oms.correct_close("i1", "reviewer", "checked", "t", filled_e2=400)
    w.oms.on_fills(list(fills.values()))
    settled_books = books(w.oms)
    for report in (A, B, A):  # 已裁决的旧回报再来也不翻案
        w.oms.on_order(report)
    with pytest.raises(Refused):
        w.oms.correct_close("i1", "reviewer", "checked", "again", filled_e2=400)
    assert books(w.oms) == settled_books == ({0: CASH - 400 * 5000}, 0, settled_books[2])
    assert len(facts(w.oms, "CloseCorrected")) == (first == 300)  # 选定的就是账本已有的，则只留复核事件
    review_all(w)
    consistent(w, {"SYN-A": 400}, CASH - 400 * 5000)
    clean = [json.loads(b)["legs"] for (b,) in w.oms.store.db.execute("SELECT body FROM ledger_entries WHERE json_extract(body, '$.cause_type')='fill'")]
    assert len(clean) == 2 and w.oms.order("i1").state == "CANCELED"


def test_ruling_for_the_smaller_count_stands_until_something_new(w):
    """人工选定较小的一份：账本不变，旧回报不翻案；出现第三种说法才重新待裁决。"""
    dispute(w, "AB1")
    before = books(w.oms)
    assert w.oms.correct_close("i1", "reviewer", "checked", "t", filled_e2=300).state == "CANCELED"
    w.oms.on_order(B)
    assert w.oms.order("i1").state == "CANCELED" and books(w.oms) == before and facts(w.oms, "CloseCorrected") == []
    review_all(w)
    w.oms.on_order(dataclasses.replace(A, filled_e2=500, evidence_id="c"))
    assert w.oms.order("i1").state == "CLOSING" and [c[2] for c in w.oms.order("i1").claims] == ["a", "b", "c"] and w.alerts() == ["order_mismatch"]


def test_wrong_ruling_is_recovered_when_the_tail_fill_arrives(w):
    """G6-OMS-13：误选 300 并了结后真实尾笔 100 才到。成交留存并阻断对账，重复回报不改账；凭它可再次人工改判，400 只入账一次。"""
    fills = dispute(w, "AB1")
    w.oms.correct_close("i1", "reviewer", "wrong", "t1", filled_e2=300)
    review_all(w)
    with pytest.raises(Refused):  # 没有新证据不得改判
        w.oms.correct_close("i1", "reviewer", "changed my mind", "t2", filled_e2=400)
    before = books(w.oms)
    w.oms.on_fills([fills["2"]])
    for step in range(3):
        w.oms.on_order(B)
        w.oms.on_fills([fills["2"]])
        assert w.oms.order("i1").state == "CANCELED" and books(w.oms) == before and "fill_not_booked" in w.alerts()
        assert "fill_held:F2" in w.oms.sync() and w.oms.submit(intent(f"n{step}")).state == "REFUSED"
        w.start(sync=False)
    for pick in ({}, {"filled_e2": 300}, {"filled_e2": 500}):  # 须另选对方给过的一份
        with pytest.raises(Refused):
            w.oms.correct_close("i1", "reviewer", "tail fill", "t3", **pick)
    assert w.oms.correct_close("i1", "reviewer", "tail fill", "t3", filled_e2=400).state == "CANCELED"
    for report in (A, B):
        w.oms.on_order(report)
    w.oms.on_fills(list(fills.values()))
    with pytest.raises(Refused):
        w.oms.correct_close("i1", "reviewer", "again", "t4", filled_e2=400)
    assert len(facts(w.oms, "CloseCorrected")) == 1
    rulings = [e["body"]["correction"]["to"]["filled_e2"] for e in w.oms.store.events() if "correction" in e["body"]]
    assert rulings == [300, 400]  # 两次裁决都可查
    review_all(w)
    consistent(w, {"SYN-A": 400}, CASH - 400 * 5000)


def frozen(w):
    """改判不得触动的一切：订单、资金、预留、分录、账本更正与未入账成交。"""
    return w.oms.order("i1"), books(w.oms), facts(w.oms, "CloseCorrected"), w.oms.store.fills("held"), w.alerts()


@pytest.mark.parametrize("patch", [{"ticker": "SYN-B"}, {"outcome_side": "no"}, {"yes_price_e4": 5100}, {"count_e2": 0}, {"count_e2": 50}, {"count_e2": 800}],
                         ids=["market", "side", "price", "zero", "step", "too-many"])
def test_invalid_fill_cannot_reopen_a_ruling(w, patch):
    """G6-OMS-14：只有真能入账的尾笔才可触发改判。拒绝时什么都不变，重送与重启后也一样；作废坏的一份后，正确的照常恢复。"""
    fills = dispute(w, "AB1")
    w.oms.correct_close("i1", "reviewer", "wrong", "t1", filled_e2=300)
    review_all(w)
    bad = dataclasses.replace(fills["2"], **patch)
    w.oms.on_fills([bad])
    before = frozen(w)
    assert before[3] and before[2] == []
    for _ in range(2):
        with pytest.raises(Refused, match="未能入账"):
            w.oms.correct_close("i1", "reviewer", "tail fill", "t2", filled_e2=400)
        assert frozen(w) == before
        w.start(sync=False)
        w.oms.on_fills([bad])
        assert frozen(w) == before
    w.oms.dismiss_fill(0, bad.fill_id, "reviewer", "bad record", "t3")
    with pytest.raises(Refused):  # 已没有任何依据
        w.oms.correct_close("i1", "reviewer", "tail fill", "t4", filled_e2=400)
    w.oms.on_fills([fills["2"]])
    assert w.oms.correct_close("i1", "reviewer", "tail fill", "t5", filled_e2=400).booked_e2 == 400
    review_all(w)
    consistent(w, {"SYN-A": 400}, CASH - 400 * 5000)


@pytest.mark.parametrize("ruled_first", [True, False])
def test_choice_must_cover_the_waiting_fill(w, ruled_first):
    """有 300、350、400 三种说法而尾笔为 100：选 350 或 300 都容不下它，拒绝且不改账。首次裁决同样适用。"""
    fills = dispute(w, "AB1", step_e2=50)
    w.oms.on_order(dataclasses.replace(A, filled_e2=350, evidence_id="c"))
    assert [c[0] for c in w.oms.order("i1").claims] == [300, 400, 350]
    if ruled_first:
        w.oms.correct_close("i1", "reviewer", "wrong", "t1", filled_e2=300)
    w.oms.on_fills([fills["2"]])
    before = frozen(w)
    for count in (350, 300):
        with pytest.raises(Refused):
            w.oms.correct_close("i1", "reviewer", "tail fill", "t2", filled_e2=count)
        assert frozen(w) == before
    w.oms.correct_close("i1", "reviewer", "tail fill", "t3", filled_e2=400)
    review_all(w)
    consistent(w, {"SYN-A": 400}, CASH - 400 * 5000)


def test_middle_ruling_is_recovered_too(w):
    """选了 350 而只到 300，订单停在 CLOSING；尾笔 100 到达后仍可改判。"""
    fills = dispute(w, "AB1", step_e2=50)
    w.oms.on_order(dataclasses.replace(A, filled_e2=350, evidence_id="c"))
    assert [c[0] for c in w.oms.order("i1").claims] == [300, 400, 350]
    assert w.oms.correct_close("i1", "reviewer", "wrong", "t1", filled_e2=350).state == "CLOSING"
    w.oms.on_fills([fills["2"]])
    assert w.oms.correct_close("i1", "reviewer", "tail fill", "t2", filled_e2=400).state == "CANCELED"
    review_all(w)
    consistent(w, {"SYN-A": 400}, CASH - 400 * 5000)


def test_ruled_rejected_order_recovers_when_fills_arrive(w):
    """误选拒收后真实成交才到：REJECTED 经 CLOSING 恢复。"""
    fills = dispute(w, "B")
    w.oms.on_order(VenueOrder("X1", "i1", "SYN-A", 0, "rejected", 0, 0, "r"))
    assert w.oms.correct_close("i1", "reviewer", "wrong", "t1", filled_e2=0).state == "REJECTED"
    w.oms.on_fills([fills["1"]])
    w.start(sync=False)
    w.oms.on_order(B)
    assert w.oms.order("i1").state == "REJECTED"
    assert w.oms.correct_close("i1", "reviewer", "fills", "t2", filled_e2=400).state == "CLOSING"  # 尾笔还没到，继续占用预留
    assert w.reserved() > 0
    w.oms.on_fills([fills["2"]])
    assert w.oms.order("i1").state == "CANCELED"
    review_all(w)
    consistent(w, {"SYN-A": 400}, CASH - 400 * 5000)


def test_interrupted_ruling_leaves_nothing_behind(w, monkeypatch):
    """更正与补记在同一事务：两步之间中断，重启后仍是原样，重做一次即可。"""
    fills = dispute(w, "AB1")
    w.oms.correct_close("i1", "reviewer", "wrong", "t1", filled_e2=300)
    w.oms.on_fills([fills["2"]])
    before = frozen(w)

    def killed(*a):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(LedgerAccount, "book", killed)
        with pytest.raises(KeyboardInterrupt):
            w.oms.correct_close("i1", "reviewer", "tail fill", "t2", filled_e2=400)
    w.start(sync=False)
    assert frozen(w) == before
    assert w.oms.correct_close("i1", "reviewer", "tail fill", "t2", filled_e2=400).state == "CANCELED"
    assert len(facts(w.oms, "CloseCorrected")) == 1
    review_all(w)
    consistent(w, {"SYN-A": 400}, CASH - 400 * 5000)


def two_tails(w):
    """误选 300 并了结后，尾笔分 50 与 50 两笔到达。"""
    fills = dispute(w, "AB1", step_e2=50)
    w.oms.correct_close("i1", "reviewer", "wrong", "t1", filled_e2=300)
    return [dataclasses.replace(fills["2"], fill_id=f"T{n}", count_e2=50, exec_seq=10 + n) for n in range(2)]


def test_second_tail_refused_takes_back_the_whole_correction(w):
    """G6-OMS-15：第一笔已补记而第二笔普通拒收，整个更正撤回，账本仍可用。"""
    good, other = two_tails(w)
    w.oms.on_fills([good, dataclasses.replace(other, ticker="SYN-B")])
    before = frozen(w)
    for _ in range(2):
        with pytest.raises(Refused, match="未能入账"):
            w.oms.correct_close("i1", "reviewer", "tail fills", "t2", filled_e2=400)
        assert frozen(w) == before and w.oms.store.fill(0, "T0")[0] == "held" and not w.accounts[-1].state.failed
        w.start(sync=False)


def test_books_broken_by_the_second_tail_stay_broken(w, monkeypatch):
    """第二笔使账本恒等式失效：不是拒收而是整库作废。更正与作废的事实一起留作证据，重启后仍不能交易。"""
    from kqr.ledger.book import Book, BookFailed
    check = Book._check

    def broken(self, shard):
        if any(len(m.fills) == 3 for m in self._markets.values()):
            raise BookFailed("synthetic breach")
        check(self, shard)

    w.oms.on_fills(two_tails(w))
    monkeypatch.setattr(Book, "_check", broken)
    with pytest.raises(AccountFailed):
        w.oms.correct_close("i1", "reviewer", "tail fills", "t2", filled_e2=400)
    for _ in range(2):
        rows = [b for (b,) in w.oms.store.db.execute("SELECT body FROM ledger_facts")]
        assert sum('"CloseCorrected"' in b for b in rows) == 1 and sum('"T1"' in b for b in rows) >= 1
        assert "ledger_failed" in w.alerts() and w.accounts[-1].state.failed and "ledger_failed" in w.oms.sync()
        assert w.oms.submit(intent("i2")).state == "REFUSED"
        (alert_id,) = [i for i, a in w.oms.alerts().items() if a["kind"] == "ledger_failed"]
        with pytest.raises(Refused, match="作废"):
            w.oms.clear(alert_id, "reviewer", "checked", "t")
        with pytest.raises((Refused, AccountFailed)):
            w.oms.correct_close("i1", "reviewer", "again", "t3", filled_e2=400)
        old = w.oms
        with pytest.raises(AccountFailed):  # 库能重开以便撤单和查账；测试辅助函数随后读现金时报作废
            w.start(sync=False)
        assert w.oms is not old


def test_one_off_breach_still_lets_the_running_instance_cancel(w, monkeypatch):
    """作废后本进程沿用已作废的账本，不重放；挂单照撤，新单照拒。"""
    from kqr.ledger.book import Book, BookFailed
    check, hits = Book._check, []

    def broken(self, shard):
        if any(m.fills for m in self._markets.values()) and not hits:
            hits.append(1)
            raise BookFailed("synthetic breach")
        check(self, shard)

    w.venue.depth["SYN-A"] = 0
    for name in ("i1", "i2"):
        w.oms.submit(intent(name, tif="gtc"))
    monkeypatch.setattr(Book, "_check", broken)
    w.oms.on_fills([w.venue.trade("X1", 400)])
    assert "ledger_failed" in w.alerts() and w.accounts[-1].state.failed and w.oms.submit(intent("i3")).state == "REFUSED"
    with pytest.raises(AccountFailed):
        w.oms.tick()
    assert w.venue.open_orders() == [] and w.venue.submits == ["i1", "i2"]


def test_one_off_breach_blocks_reopening_and_keeps_the_evidence(w, monkeypatch):
    """G6-OMS-16：故障只发生一次，重放算不出同样的失败，库打不开。安全阻断仍在，但不能在线撤单；证据可只读取出，重试不改动它。"""
    from kqr.ledger.book import Book, BookFailed
    check, hits = Book._check, []

    def broken(self, shard):
        if any(len(m.fills) == 3 for m in self._markets.values()) and not hits:
            hits.append(1)
            raise BookFailed("synthetic breach")
        check(self, shard)

    w.oms.on_fills(two_tails(w))
    with monkeypatch.context() as m:
        m.setattr(Book, "_check", broken)
        with pytest.raises(AccountFailed):
            w.oms.correct_close("i1", "reviewer", "tail fills", "t2", filled_e2=400)
        assert w.oms.submit(intent("i2")).state == "REFUSED"
    w.oms.close()
    sent = list(w.venue.submits)
    path = w.path / "oms.db"

    def evidence():
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            return [db.execute(q).fetchall() for q in ("SELECT * FROM ledger_facts", "SELECT * FROM ledger_entries", "SELECT * FROM oms_orders", "SELECT * FROM oms_alerts")]
        finally:
            db.close()

    before = evidence()
    assert [f[3] for f in before[0]].count("failed") == 1 and any("ledger_failed" in a[2] for a in before[3])
    for _ in range(2):
        with pytest.raises(BookFailed):
            w.start(sync=False)
        assert evidence() == before and w.venue.submits == sent


def test_superseded_instance_cannot_rule(w):
    """锁失效而另一实例已接管：旧实例的改判与补记一笔也写不进；新实例照常改判，只入账一次。"""
    w.oms.on_fills(two_tails(w))
    before, old = frozen(w), w.oms
    (w.path / "oms.db.lock").unlink()
    w.oms = None  # 不关闭旧实例
    w.start(sync=False)
    with pytest.raises(Fenced):
        old.correct_close("i1", "reviewer", "tail fills", "t2", filled_e2=400)
    with pytest.raises(Fenced):
        old.on_fills([w.venue.fills()[0]])
    old.close()
    assert frozen(w) == before
    assert w.oms.correct_close("i1", "reviewer", "tail fills", "t2", filled_e2=400).state == "CANCELED"
    assert len(facts(w.oms, "CloseCorrected")) == 1 and w.accounts[-1].positions() == {"SYN-A": 400} and w.reserved() == 0


def test_ruling_cannot_undercut_booked_fills(w):
    dispute(w, "BA12")
    with pytest.raises(Refused, match="已入账"):
        w.oms.correct_close("i1", "reviewer", "checked", "t", filled_e2=300)
    assert w.oms.order("i1").state == "CLOSING" and w.oms.order("i1").booked_e2 == 400


@pytest.mark.parametrize("reports", [
    [ends("ioc_remainder"), ends("rejected", 0, "d", "rejected")], [ends("rejected", 0, "d", "rejected"), ends("ioc_remainder")],
], ids=["closed-first", "rejected-first"])
@pytest.mark.parametrize("reason,state", [("rejected", "REJECTED"), ("ioc_remainder", "CANCELED")])
def test_dispute_over_the_reason_is_settled_by_choice(make, reports, reason, state):
    """数量都是零而原因不同，与先后次序无关：两份都留存，按人工选定的了结，不再释放预留。"""
    account = make()
    sent = deliver(account, *reports, reports[0])
    before, oms = books(account.oms), account.oms
    assert oms.order("i1").state == "CLOSING" and {c[1] for c in oms.order("i1").claims} == {"rejected", "ioc_remainder"}
    with pytest.raises(Refused, match="选定"):
        oms.correct_close("i1", "reviewer", "checked", "t", filled_e2=0)
    oms.correct_close("i1", "reviewer", "checked", "t", filled_e2=0, reason=reason)
    for i, report in enumerate(sent):
        account.on_report(report, (1300 + i) * MS)
    order = oms.order("i1")
    assert (order.state, order.closed_reason, order.ledger_reason) == (state, reason, reason) and books(oms) == before


# ---- 外部资金与亏损停机（G6-OMS-04）----


@pytest.mark.parametrize("limit", ["daily_loss_e6", "drawdown_e6"])
@pytest.mark.parametrize("moves", [[], [50_000_000], [-50_000_000], [50_000_000, -20_000_000]])
@pytest.mark.parametrize("before_loss", [True, False])
def test_outside_money_never_changes_the_loss_stop(make, limit, moves, before_loss):
    """同一亏损路径，有无入金、出金及其重复送达，停机结论与损益都相同。"""
    def outcome(threshold):
        account = make(**{limit: threshold})

        def move():
            for n, amount in enumerate(moves):
                for _ in range(2):  # 同一事实重复送达
                    account.on_account_event(event(n, 1200, 1200, Kind.FUNDS_AVAILABLE, CashMove(ENV, f"m{n}", "external_flow", 0, amount, "x")), 1200 * MS)

        account.on_intents((chain_intent(),), 1000 * MS)
        if before_loss:
            move()
        fill = Fill(ENV, "f1", "i1", TICKER, "yes", 5400, 200, "taker", 1050 * MS, 1, "book:1")
        for i, (kind, body) in enumerate([("fill", fill), ("closed", OrderClosed(ENV, "i1", 200, "ioc_remainder", "c"))]):
            account.on_report(Report(f"r{i}", "i1", (ENV, TICKER), 1050 * MS, kind, body), 1100 * MS if not before_loss else 1300 * MS)
        if not before_loss:
            move()
        again = dataclasses.replace(chain_intent(), intent_id="i2", decided_at_ns=1500 * MS)
        gate = account.on_intents((again,), 1500 * MS)
        assert account.external_flow_e6 == CASH + sum(moves) and settled(account)[0] == {0: CASH + sum(moves) - 1_114_800}
        return [reason for _, reason in gate.rejections]

    assert outcome(1_114_800) == [f"limit:{limit}"]
    assert outcome(1_114_801) == []


def test_adjustment_counts_as_profit_or_loss(make):
    """调整不是外部资金，按损益计，与归因报告口径一致。"""
    account = make(daily_loss_e6=1_000_000)
    account.on_account_event(event(1, 900, 900, Kind.FUNDS_AVAILABLE, CashMove(ENV, "a", "adjustment", 0, -1_000_000, "x")), 900 * MS)
    assert account.on_intents((chain_intent(),), 1000 * MS).rejections == (("i1", "limit:daily_loss_e6"),)


# ---- 费率的决策时点与证据（G6-OMS-05）----

SEE = T0 + 2 * H  # 决策时刻
CUT, HIKE = ("a", "quadratic", 0.5, 3 * H), ("a", "quadratic", 2, 3 * H)


@pytest.fixture
def desk(tmp_path):
    """按给定的公告历史开一个回放账户。"""
    opened = []

    def build(query, **limits):
        path = tmp_path / f"desk{len(opened)}"
        path.mkdir()
        opened.append(ReplayAccount(
            path / "oms.db", environment=ENV, account="SYN", cash_e6={0: CASH}, fees=query if hasattr(query, "fee_as_of") else FeeTable(query.rows, SCHEDULE),
            fee_environment=ENV, precision_e6=100, precision_verified=False, sources=SOURCES, scopes=lambda t: Scopes("SYN-E", None, "SYN-U"),
            risk=config(**limits), start_ns=T0, allow_reduce=True,
        ))
        return opened[-1]

    yield build
    for account in opened:
        account.close()


def order_at(name="i1", decided=SEE, **patch):
    ref = MarketRef("SYN-E-A", "SYN-E", "SYN", 0, 1, "binary_1usd")
    return Intent(ENV, name, "fixed", ref, "yes", 5500, 400, "ioc", decided, decided + 2 * H, ("synthetic",), None, **patch)


def fill_at(account, exec_ns, seen_ns, name="i1", fill_id="f1"):
    body = Fill(ENV, fill_id, name, "SYN-E-A", "yes", 5500, 400, "taker", exec_ns, 1, "trade")
    account.on_report(Report("r-" + fill_id, name, (ENV, "SYN-E-A"), exec_ns, "fill", body), seen_ns)


def decisions(account):
    return [r for r in account.oms.store.db.execute("SELECT * FROM oms_events WHERE at_ns <= ? ORDER BY seq", (SEE,)) if r[3] != "configured"]


@pytest.mark.parametrize("change,rate", [(CUT, 0.5), (HIKE, 2)])
def test_later_announcement_never_changes_an_earlier_decision(desk, change, rate):
    """同一历史前缀，后缀分别为无变化与决策后公布的降费、升费：决策、批准数量、冻结与证据逐条相同；成交时才用新费率。"""
    tight = {"order_e6": 1_500_000}  # 让限额起作用，批准数量取决于费率
    plain = desk(Polls().quiet(H), **tight)
    later = desk(Polls().quiet(H).quiet(2 * H + 1, change), **tight)
    gates = [a.on_intents((order_at(),), SEE) for a in (plain, later)]
    assert gates[0] == gates[1] and 0 < gates[0].submissions[0].body.count_e2 < 400
    assert decisions(plain) == decisions(later)
    assert plain.ledger.order("i1") == later.ledger.order("i1") and plain.ledger.entries == later.ledger.entries
    assert plain.fee_evidence() == later.fee_evidence() and [e["evidence_id"] for e in plain.fee_evidence()] == ["r0"]

    late = desk(Polls().quiet(H).quiet(2 * H + 1, change))
    late.on_intents((order_at(),), SEE)
    fill_at(late, T0 + 3 * H, T0 + 3 * H)  # 恰在生效时刻成交，归新费率
    assert late.ledger.postings()["f1"].trade_fee_e6 == 69_300 * rate
    reserve, fill = late.fee_evidence()
    assert (reserve["used_for"], fill["used_for"], fill["ref"]) == ("reserve", "fill", "f1")
    assert reserve["available_at_ns"] <= reserve["known_as_of_ns"] == SEE < fill["available_at_ns"] <= fill["known_as_of_ns"] == T0 + 3 * H
    codes = {i.code for i in late.ledger.incidents()}
    assert codes == ({"fee_above_reserved"} if rate > 1 else {"fee_version_changed"})
    again = late.on_intents((order_at("i2", T0 + 3 * H + 1),), T0 + 3 * H + 1)  # 前提已不成立，复核前不得加仓
    assert again.submissions == () and again.rejections[0][1].startswith("account:")


def test_fill_uses_what_was_known_when_it_arrived(desk):
    """变更在生效后才获知：先送达的成交按当时所知入账，后送达的按新费率。"""
    polls = Polls().quiet(H).quiet(3 * H + 10, CUT)
    fees = []
    for seen in (T0 + 3 * H + 5, T0 + 3 * H + 20):
        account = desk(polls)
        account.on_intents((order_at(),), SEE)
        fill_at(account, T0 + 3 * H + 1, seen)
        fees.append(account.ledger.postings()["f1"].trade_fee_e6)
        assert account.fee_evidence()[-1]["known_as_of_ns"] == seen
    assert fees == [69_300, 34_650]


def test_doubtful_fee_is_kept_as_scenario_and_never_certified(desk):
    account = desk(FeeTable(Polls().quiet(H).rows, dataclasses.replace(SCHEDULE, confirmed_series=frozenset())))
    account.on_intents((order_at(),), SEE)
    (row,) = account.fee_evidence()
    assert (row["status"], row["status_reason"]) == ("scenario", "series_not_confirmed")
    assert any(i.startswith("scenario_fee") for i in account.ledger.certification_issues())


class Tampered:
    """由真实费率表作答，`on` 为真时把答案改坏。`since` 之后的时段才改，用来只坏中后段。"""

    def __init__(self, polls, answer=None, version=None, since=0):
        self.table, self.answer, self.version, self.since, self.on = FeeTable(polls.rows, SCHEDULE), answer or {}, version or {}, since, True

    def fee_as_of(self, *args):
        good = self.table.fee_as_of(*args)
        if not self.on or args[3] < self.since:
            return good
        if self.answer == "raise":
            raise OSError("disk")
        return SimpleNamespace(**vars(good) | {"value": SimpleNamespace(**vars(good.value) | self.version)} | self.answer)


BAD_ANSWERS = [
    ({"value": None}, {}), ({"evidence_id": None}, {}), ({"evidence_id": ""}, {}), ({"evidence_id": 7}, {}),
    ({"available_at_ns": None}, {}), ({"available_at_ns": True}, {}), ({"available_at_ns": SEE + 1}, {}),
    ({"tier": "V3"}, {}), ({"tier": None}, {}), ({"tier": "V9"}, {}), ("raise", {}),
    ({}, {"scope_ticker": "OTHER"}), ({}, {"scope": "event"}), ({}, {"scope": ["series"]}), ({}, {"status": "certified"}),
    ({}, {"effective_from_ns": SEE + 1}), ({}, {"effective_from_ns": None}), ({}, {"effective_to_ns": SEE}),
]  # fmt: skip


@pytest.mark.parametrize("answer,version", BAD_ANSWERS)
def test_bad_fee_answer_stops_new_orders_and_parks_fills(desk, answer, version):
    """坏答案不报价、不入账、不崩溃：告警落库并停止下新单，已有成交留待处理，来源修好后重试入账。"""
    source = Tampered(Polls().quiet(H), answer, version)
    account = desk(source)
    oms = account.oms
    assert account.on_intents((order_at("bad"),), SEE).rejections == (("bad", "fee_unknown"),)
    assert [a["kind"] for a in oms.alerts().values()] == ["fee_invalid"]
    assert account.ledger.shard(0).reserved_e6 == 0 and account.fee_evidence() == []
    source.on = False
    assert account.on_intents((order_at("next"),), SEE).rejections == (("next", "alert:fee_invalid"),)  # 须先人工复核

    def recover():
        for alert_id in oms.alerts():
            oms.clear(alert_id, "reviewer", "checked", "t")
        oms._ready = True  # 回放账户不对账，这里只验证费率一侧

    recover()
    assert len(account.on_intents((order_at(),), SEE).submissions) == 1
    held = oms.account.reserved_e6("i1")
    source.on = True
    fill_at(account, SEE, SEE)
    assert account.ledger.positions() == {} and oms.account.reserved_e6("i1") == held > 0
    assert sorted(a["kind"] for a in oms.alerts().values()) == ["fee_invalid", "fill_not_booked"] and len(account.fee_evidence()) == 1
    source.on = False
    oms._retry_fills()
    assert account.ledger.positions() == {"SYN-E-A": 400} and [e["used_for"] for e in account.fee_evidence()] == ["reserve", "fill"]
    assert {(e["tier"], e["fee_environment"]) for e in account.fee_evidence()} == {("V1", ENV)}


@pytest.mark.parametrize("answer", [{"tier": "V3"}, {"evidence_id": None}, {"value": None}, {"available_at_ns": SEE + 1}])
@pytest.mark.parametrize("since", [3 * H, 3 * H + H // 2])
def test_bad_answer_in_a_later_stretch_refuses_the_whole_order(desk, answer, since):
    polls = Polls().quiet(H).quiet(2 * H, CUT, ("b", "quadratic", 1, 3 * H + H // 2))
    account = desk(Tampered(polls, answer, since=T0 + since))
    assert account.on_intents((order_at(),), SEE).rejections == (("i1", "fee_unknown"),)
    assert [a["kind"] for a in account.oms.alerts().values()] == ["fee_invalid"] and account.ledger.shard(0).reserved_e6 == 0


def test_unknown_fee_is_not_an_invalid_source(desk):
    account = desk(Polls())
    assert account.on_intents((order_at(),), SEE).rejections == (("i1", "fee_unknown"),) and account.oms.alerts() == {}


def test_invalid_fee_alert_survives_restart(w):
    w.fees = Tampered(Polls().quiet(H), {"tier": "V3"})
    w.start()
    assert w.oms.submit(intent()).reason == "fee_unknown" and w.alerts() == ["fee_invalid"]
    w.start(sync=False)
    assert w.oms.sync() == [] and w.alerts() == ["fee_invalid"] and w.oms.submit(intent("i2")).reason == "alert:fee_invalid"


def test_same_version_from_another_announcement_keeps_its_own_evidence(desk):
    other = Polls().quiet(H)
    other.rows = [r | {"raw_ref": "other-" + r["raw_ref"]} for r in other.rows]
    a, b = desk(Polls().quiet(H)), desk(other)
    for account in (a, b):
        account.on_intents((order_at(),), SEE)
    (x,), (y,) = a.fee_evidence(), b.fee_evidence()
    assert x["fee_version_id"] == y["fee_version_id"] and x["evidence_id"] != y["evidence_id"]
    assert a.ledger.order("i1") == b.ledger.order("i1")


def test_fee_evidence_survives_restart_and_rolls_back_with_its_reservation(w, monkeypatch):
    w.oms.submit(intent())
    w.oms.on_fills(w.venue.fills())
    kept = w.accounts[-1].fee_evidence()
    assert [(e["used_for"], e["intent_id"]) for e in kept] == [("reserve", "i1"), ("fill", "i1")]
    w.start()
    assert w.accounts[-1].fee_evidence() == kept
    monkeypatch.setattr(w.oms, "_save", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        w.oms.submit(intent("i2"))
    assert w.accounts[-1].fee_evidence() == kept
