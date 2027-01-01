"""合约目录接到撮合与策略两侧：变更何时在交易所一侧生效、两端各跑一遍、无从证明的时段降级。全部为合成数据。"""

import json
from collections import Counter
from dataclasses import replace
from decimal import Decimal

import pytest
import test_replay_full_chain as chain
from replay_stubs import ENV, MS
from test_book import Books, store  # noqa: F401 夹具
from test_contracts import BTC, S, T0, Tape, at_utc, closing, common, table
from test_replay_book_chain import LEVELS, quiet_until, recorded_for
from test_replay_chain import CASH, LedgerAccount, cash, intent
from test_replay_full_chain import TICKER, BuyWhenDiscovered, catalog

from kqr.replay.api import Kind, LatencyModel, TiePolicy
from kqr.replay.baselines import FixedIntents
from kqr.replay.engine import ReplayConfig, replay
from kqr.replay.timeline import book_events
from kqr.sim.contracts import Edge, ExchangeRules, VisibleContracts
from kqr.sim.evidence import Grade
from kqr.sim.venue import SimVenue

OLD, NEW, U13 = at_utc("15:00:00"), at_utc("14:50:00"), at_utc("13:00:00")
SEEN = U13 + S  # 目录页只精确到秒，此后才确定来源给出过首个取值


def built(tape, edge=Edge.LATE):
    return ExchangeRules(table(tape.rows), ENV, [BTC], edge)


def closes(rules, *at):
    return [r.close_ns if (r := rules.rules(BTC, t)) else None for t in at]


def grades(rules, *at):
    return [rules.graded(lambda *_: Grade.C)(BTC, t) for t in at]


def move(t, at, close, **kw):
    return t.frame(at, "close_date_updated", close_ts=at_utc(close) // S, **kw)


@pytest.mark.parametrize("edge, at", [(Edge.LATE, T0 + 100 * S + MS), (Edge.EARLY, T0 + 1)])
def test_提前收盘自区间的上界或下界起生效_不看收到时刻(edge, at):
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    t.markets(1, closing("15:00:00", "14:00:00"))
    ref = move(t, 200, "14:50:00", sent=100)
    r = built(t, edge)
    assert closes(r, SEEN - 1, SEEN, at - 1, at, OLD) == [None, OLD, OLD, NEW, NEW]
    high = T0 + 100 * S + MS  # 不论取哪一端，区间内一律降级
    assert grades(r, SEEN - 1, SEEN, T0, T0 + 1, high - 1, high) == [Grade.UNUSABLE, Grade.C, Grade.C, Grade.B, Grade.B, Grade.C]
    change = r.events()[-1]
    assert (change.kind, change.entity, change.stream, change.exchange_at_ns, change.available_at_ns, change.evidence_id) == (Kind.MARKET_RULES, (ENV, BTC), f"rules:{BTC}", at, T0 + 200 * S, ref)
    assert change.payload == {"field": "close_time_ns", "value": NEW, "reason": None, "after_ns": T0, "by_ns": T0 + 100 * S, "precision_ns": MS, "edge": str(edge), "related_evidence": (), "unusable": None}
    assert [e.payload["field"] for e in r.events()[:-1]] == ["close_time_ns", "open_time_ns", "price_ranges"]


def test_原等级更低时不抬高_没有记录的市场不可交易():
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    r = ExchangeRules(table(t.rows), ENV, [BTC, "other"], Edge.LATE)
    assert r.graded(lambda *_: Grade.A)(BTC, T0) is Grade.A
    assert r.rules("other", T0) is None and r.graded(lambda *_: Grade.C)("other", T0) is Grade.UNUSABLE
    assert {e.entity for e in r.events()} == {(ENV, BTC)}


def test_各字段按自己的时刻改变_与收到次序无关():
    """价格网格 40 秒改、收盘 30 秒改，倒序收到。"""
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    t.frame(50, "price_level_structure_updated", sent=40, price_ranges=[{"start": "0.0000", "end": "1.0000", "step": "0.0100"}])
    move(t, 60, "14:50:00", sent=30, seq=2)
    r = built(t)
    early, late = T0 + 30 * S + MS, T0 + 40 * S + MS
    assert closes(r, early - 1, early, late) == [OLD, NEW, NEW]
    assert [len(r.rules(BTC, x).grid.ranges) for x in (early, late - 1, late)] == [2, 2, 1]
    assert grades(r, early - 1, late - 1, late) == [Grade.B, Grade.B, Grade.C]
    out = r.events()
    assert [e.source_seq for e in out] == list(range(5)) and [e.exchange_at_ns for e in out] == sorted(e.exchange_at_ns for e in out)


@pytest.mark.parametrize("edge", Edge)
def test_来源矛盾时不沿用旧值_按不可交易处理直到下一段有据(edge):
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    move(t, 100, "14:50:00")
    move(t, 110, "14:40:00")  # 同一帧键，内容不同，双方作废
    t.markets(300, closing("15:00:00", "14:04:00"))
    t.markets(301, closing("15:00:00", "14:05:00"))
    r = built(t, edge)
    bad = [c for c in table(t.rows).history(ENV, BTC) if c.reason == "conflict" and c.field == "close_time_ns"]
    assert len(bad) == 1 and bad[0].related_evidence
    assert [e.payload["related_evidence"] for e in r.events() if e.payload["reason"] == "conflict"][0] == bad[0].related_evidence
    began, again = (bad[0].after_ns + 1 if bad[0].after_ns is not None else U13), at_utc("14:04:01")
    assert closes(r, T0 + 100 * S + MS, again - 1, again) == [None, None, OLD]
    assert grades(r, max(began, SEEN), T0 + 100 * S + MS, again - 1, again) == [Grade.UNUSABLE] * 3 + [Grade.C]


def test_出现过没有来源时刻的取值时整个市场不可用():
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    raw = json.dumps({"type": "market_lifecycle_v2", "sid": 3, "seq": 1, "msg": {"market_ticker": BTC, "event_type": "close_date_updated", "close_ts": NEW // S}})
    t.add(10, "ws_frame", raw=raw, raw_sha256="x", connection_instance_id="c1")
    t.markets(20, closing("15:00:00", "14:05:00"))
    r = built(t)
    assert closes(r, SEEN, T0 + 10 * S, OLD) == [None] * 3 and set(grades(r, SEEN, T0 + 10 * S, OLD)) == {Grade.UNUSABLE}
    assert "undated" in {e.payload["reason"] for e in r.events()} and r.unusable(BTC, OLD) == "undated"


def test_读不出的取值按不可交易处理():
    t = Tape()
    t.markets(0, closing("15:00:00", "14:00:00"))
    t.markets(30, {**closing("15:00:00", "14:00:29"), "price_ranges": None})
    t.markets(40, closing("15:00:00", "14:00:39"))
    r = built(t)
    assert closes(r, T0 + 30 * S - 1, T0 + 30 * S, T0 + 40 * S) == [OLD, None, OLD]
    assert grades(r, T0 + S, T0 + 30 * S, T0 + 40 * S) == [Grade.B, Grade.UNUSABLE, Grade.C]


@pytest.mark.parametrize("edge", Edge)
@pytest.mark.parametrize("gap_s", [0, -60])
def test_收盘不晚于开盘时该市场不可用并写明原因_恢复后可用(edge, gap_s):
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    opened = built(t).rules(BTC, T0).open_ns
    move(t, 90, "15:00:00")  # 90 秒时仍是旧值，把两端夹在 90 至 100 秒
    t.frame(100, "close_date_updated", close_ts=opened // S + gap_s, seq=2)
    move(t, 190, "14:50:00", seq=3)
    r = built(t, edge)
    began, again = (T0 + 90 * S + 1, T0 + 100 * S + 1) if edge is Edge.EARLY else (T0 + 100 * S + MS, T0 + 190 * S + MS)
    assert closes(r, began - 1, began, again - 1, again) == [OLD, None, None, NEW]
    assert grades(r, began, again - 1) == [Grade.UNUSABLE] * 2 and grades(r, T0, T0 + 190 * S + MS) == [Grade.C] * 2
    assert [r.unusable(BTC, x) for x in (SEEN - 1, began - 1, began, again)] == ["unknown", None, "close_not_after_open", None]
    out = [e.payload for e in r.events()]
    assert [(p["value"], p["reason"], p["unusable"]) for p in out[-2:]] == [(opened + gap_s * S, None, "close_not_after_open"), (NEW, None, None)]


# 接进回放


class RestWhenDiscovered(BuyWhenDiscovered):
    """同一意图改为挂单，有效期远于收盘。"""

    def decide(self, *args):
        d = super().decide(*args)
        return replace(d, intents=tuple(replace(i, tif="gtc", valid_until_ns=60_000 * MS) for i in d.intents)) if d.intents else d


def shortened(tape_rows, sent_ms, seen_ms, close_s):
    """在既有目录之后，加一条把收盘提前的生命周期帧。"""
    t = Tape(reference=False)
    t.frame(0, "close_date_updated", ticker=TICKER, close_ts=close_s)
    row = {**t.rows[0], "received_at_ns": seen_ms * MS, "ingest_seq": 10**6, "raw_ref": "early-close"}
    before = [{**r, "raw": r["raw"].replace("2030-01-01T13:00:00Z", "1970-01-01T00:00:01Z")} if r.get("path") == "/markets" else r for r in tape_rows]
    return [*before, {**row, "raw": row["raw"].replace(f'"sending_ts_ms": {T0 // 10**6}', f'"sending_ts_ms": {sent_ms}')}]


@pytest.fixture
def books(store):  # noqa: F811
    return store(recorded_for(TICKER, lambda t: quiet_until(t, 8, 2, TICKER)))


def run(books, monkeypatch, policy, edge, close_s):
    """收盘原为 5 秒，目录页说明 1 秒时仍是如此；3 秒时发出改动，本方 7.5 秒才收到。"""
    plain_table = chain.table
    monkeypatch.setattr(chain, "table", lambda rows, **kw: plain_table(shortened(rows, 3000, 7500, close_s), **kw))
    contracts = catalog(1500)
    monkeypatch.undo()
    rules = ExchangeRules(contracts, ENV, [TICKER], edge)
    events = [*book_events((ENV, TICKER), books.exchange_changes(TICKER, 0, 10_000 * MS)), *rules.events()]
    cfg = ReplayConfig(ENV, 1000 * MS, 9000 * MS, 1000 * MS, LatencyModel(10 * MS, 40 * MS, 30 * MS), policy, 1, {}, {"book": "0" * 64, "contract": "1" * 64}, "test")

    def go():
        strategy, account = RestWhenDiscovered(), LedgerAccount()
        venue = SimVenue(data_environment=ENV, rules=rules.rules, grade=rules.graded(lambda *_: Grade.C), gtc="rest")
        return replay(cfg, events, {"book": books, "contract": VisibleContracts(contracts)}, strategy, venue, account), venue, account, strategy

    first = go()
    assert go()[0].trace_sha256 == first[0].trace_sha256
    return first


@pytest.mark.parametrize("policy", TiePolicy)
@pytest.mark.parametrize("edge", Edge)
def test_目录中的提前收盘按时终结挂单_即使本方很晚才收到(books, monkeypatch, policy, edge):
    r, venue, account, strategy = run(books, monkeypatch, policy, edge, 4)
    order = venue.record("i1")
    assert strategy.seen[:2] == [(1000, "not_yet_available"), (2000, None)] and (order.arrived_at_ns, order.filled_e2) == (2050 * MS, 200)
    assert (order.closed_at_ns, order.cause) == (4000 * MS, "market_closed")
    assert cash(account.ledger) == (CASH - 1_114_800, 0)


@pytest.mark.parametrize("edge, closed_ns, filled, cause", [(Edge.LATE, 3001 * MS + 1, 200, "market_closed"), (Edge.EARLY, 2050 * MS, 0, "market_closed")])
def test_两端结论可以不同_因此各跑一遍(books, monkeypatch, edge, closed_ns, filled, cause):
    """改动把收盘定在 2 秒，早于消息发出：取晚端时 2.05 秒的委托已成交一半，取早端时市场已经收盘。"""
    order = run(books, monkeypatch, TiePolicy.ADVERSE_FIRST, edge, 2)[1].record("i1")
    assert (order.closed_at_ns, order.filled_e2, order.cause, order.grade) == (closed_ns, filled, cause, Grade.B)


OTHER = TICKER + "-X"


@pytest.mark.parametrize("policy", TiePolicy)
@pytest.mark.parametrize("edge", Edge)
@pytest.mark.parametrize("close_s", [2, 1])
def test_一个市场的开收盘矛盾时_只停它自己_恢复后再可交易(store, policy, edge, close_s):  # noqa: F811
    """两市场 2 秒开盘、5 秒收盘。一个市场 2.5 秒仍如此，3 秒把收盘改到不晚于开盘，4 秒改为 8 秒。"""
    tape = Books().open(0.05, markets=(TICKER, OTHER))
    for n, ticker in enumerate((TICKER, OTHER)):
        tape.snap(0.1, n + 1, ticker, levels=LEVELS)
    for n, ticker in enumerate((TICKER, OTHER)):
        quiet_until(tape, 8, n + 3, ticker)
    books = store(tape)
    t = Tape()
    row = {**chain.ROW, "open_time": "1970-01-01T00:00:02Z", "close_time": "1970-01-01T00:00:05Z", "updated_time": "1970-01-01T00:00:01Z"}
    t.markets(0, *(common({**row, "ticker": x}, exchange_index=0, updated_time=row["updated_time"]) for x in (TICKER, OTHER)), series="SYNHIGH")
    for seq, (ms, close) in enumerate([(2500, 5), (3000, close_s), (4000, 8)], 1):
        t.frame(Decimal(ms) / 1000 - T0 // S, "close_date_updated", ticker=TICKER, close_ts=close, seq=seq)
    rules = ExchangeRules(table(t.rows, approvals=chain.APPROVED), ENV, [TICKER, OTHER], edge)
    events = [*(e for x in (TICKER, OTHER) for e in book_events((ENV, x), books.exchange_changes(x, 0, 10_000 * MS))), *rules.events()]
    cfg = ReplayConfig(ENV, 1000 * MS, 9000 * MS, 1000 * MS, LatencyModel(10 * MS, 40 * MS, 30 * MS), policy, 1, {}, {"book": "0" * 64}, "test")

    def order(name, ticker, ms):
        base = intent(tif="gtc")
        return replace(base, intent_id=name, market=replace(base.market, ticker=ticker), decided_at_ns=ms * MS, valid_until_ns=60_000 * MS)

    plan = {2000 * MS: (order("held", TICKER, 2000), order("other", OTHER, 2000)), 3000 * MS: (order("during", TICKER, 3000),), 5000 * MS: (order("after", TICKER, 5000),)}
    account, venue = LedgerAccount(), SimVenue(data_environment=ENV, rules=rules.rules, grade=rules.graded(lambda *_: Grade.C), gtc="rest")
    replay(cfg, events, {"book": books}, FixedIntents(plan, cfg.decision_times()), venue, account)
    account.ledger.audit()
    held, other, during, after = (venue.record(x) for x in ("held", "other", "during", "after"))
    assert (held.filled_e2, held.closed_at_ns, held.cause) == (200, (2500 * MS + 1 if edge is Edge.EARLY else 3001 * MS) + 1, "market_closed")  # 事件区间末刻的后一纳秒
    assert (other.filled_e2, other.closed_at_ns, other.cause, other.grade) == (200, 5000 * MS, "market_closed", Grade.C)
    # 早端时 3 秒起已恢复，但仍在区间之内，等级为 B
    assert (during.closed_reason, during.grade) == (("cancelled", Grade.B) if edge is Edge.EARLY else ("rejected", Grade.UNUSABLE))
    assert (after.closed_reason, after.closed_at_ns, after.grade) == ("cancelled", 8000 * MS, Grade.C)
    assert cash(account.ledger)[1] == 0
    holds = [(e.cause_id, e.cause_type, abs(e.legs[0][1])) for e in account.ledger.entries if e.cause_type in ("reserve", "release")]
    assert Counter((name, kind) for name, kind, _ in holds if kind == "release") == {("held", "release"): 2, ("other", "release"): 2, ("during", "release"): 1, ("after", "release"): 1}  # 成交时一次，终结时余量一次
    for name in ("held", "other", "during", "after"):
        assert sum(v if kind == "reserve" else -v for who, kind, v in holds if who == name) == 0
