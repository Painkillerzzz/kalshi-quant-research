"""合约目录接到撮合与策略两侧：变更何时在交易所一侧生效、两端各跑一遍、无从证明的时段降级。全部为合成数据。"""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import test_replay_full_chain as chain
from replay_stubs import ENV, MS
from test_book import store  # noqa: F401 夹具
from test_contracts import BTC, S, T0, Tape, at_utc, closing, table
from test_replay_book_chain import quiet_until, recorded_for
from test_replay_chain import CASH, LedgerAccount, cash
from test_replay_full_chain import TICKER, BuyWhenDiscovered, catalog

from kqr.catalog.types import ContractChange
from kqr.replay.api import Kind, LatencyModel, TiePolicy
from kqr.replay.engine import ReplayConfig, replay
from kqr.replay.timeline import book_events
from kqr.sim.contracts import Edge, ExchangeRules, VisibleContracts
from kqr.sim.evidence import Grade
from kqr.sim.venue import SimVenue

OLD, NEW = at_utc("15:00:00"), at_utc("14:50:00")


def built(tape, edge=Edge.LATE):
    return ExchangeRules(table(tape.rows), ENV, [BTC], edge)


def closes(rules, *at):
    return [r.close_ns if (r := rules.rules(BTC, t)) else None for t in at]


@pytest.mark.parametrize("edge, at", [(Edge.LATE, T0 + 100 * S + MS), (Edge.EARLY, at_utc("13:00:00") + 1)])
def test_提前收盘自区间的上界或下界起生效_不看收到时刻(edge, at):
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    ref = t.frame(200, "close_date_updated", sent=100, close_ts=NEW // S)
    r = built(t, edge)
    assert closes(r, 0, at - 1, at, OLD) == [OLD, OLD, NEW, NEW]
    first, change = r.events()
    assert (change.kind, change.entity, change.stream, change.exchange_at_ns, change.available_at_ns, change.evidence_id) == (Kind.MARKET_RULES, (ENV, BTC), f"rules:{BTC}", at, T0 + 200 * S, ref)
    assert change.payload["rules"]["close_ns"] == NEW and change.payload["edge"] == str(edge) and first.payload["rules"]["close_ns"] == OLD
    low, high = at_utc("13:00:00"), T0 + 100 * S + MS  # 两端一致：区间内一律降级，不因取哪一端而不同
    assert [r.doubtful(BTC, x) for x in (low, low + 1, high - 1, high)] == [False, True, True, False]
    assert r.rules("other", 0) is None and ExchangeRules(table(t.rows), ENV, ["other"], edge).events() == []


def test_没有来源时刻的变更自收到起用_其间降级直到下一版有据():
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    c = table(t.rows).history(ENV, BTC)[0]
    moved = lambda ns: replace(c.contract, definition=replace(c.contract.definition, close_time_ns=ns))  # noqa: E731
    line = [c, ContractChange(moved(NEW), None, None, "market", None, None, None, T0 + 10 * S, "x"),
            ContractChange(moved(OLD), None, None, "market", T0 + 20 * S, S, None, T0 + 25 * S, "y")]  # fmt: skip
    r = ExchangeRules(SimpleNamespace(history=lambda *_: line), ENV, [BTC], Edge.LATE)
    began, known, proven = at_utc("13:00:00"), T0 + 10 * S, T0 + 21 * S
    assert closes(r, known - 1, known, proven - 1, proven) == [OLD, NEW, NEW, OLD]
    assert [r.doubtful(BTC, x) for x in (began - 1, began, known, proven - 1, proven)] == [False, True, True, True, False]
    graded = r.graded(lambda *_: Grade.C)
    assert (graded(BTC, known), graded(BTC, proven), r.graded(lambda *_: Grade.A)(BTC, known)) == (Grade.B, Grade.C, Grade.A)
    never = ExchangeRules(SimpleNamespace(history=lambda *_: line[:2]), ENV, [BTC], Edge.LATE)
    assert never.doubtful(BTC, 10 * OLD)


def test_争议期间沿用旧规则但降级_新目录页之后恢复():
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    t.frame(100, "close_date_updated", close_ts=NEW // S)
    t.frame(110, "close_date_updated", close_ts=at_utc("14:40:00") // S)  # 同一帧键，内容不同
    t.markets(300, closing("15:00:00", "14:04:00"))
    r = built(t)
    changed = T0 + 100 * S + MS
    assert closes(r, changed - 1, changed, at_utc("14:04:01")) == [OLD, NEW, OLD]
    assert [r.doubtful(BTC, x) for x in (at_utc("13:00:00"), changed - 1, changed, at_utc("14:04:00"), at_utc("14:04:01"))] == [False, True, True, True, False]


def test_本方证据后到时按市场字段的来源时刻取用_只变条款或行权价不算规则改变():
    t = Tape(reference=False)
    t.markets(0, closing("15:00:00", "13:00:00"))
    t.reference(10)
    t.frame(50, "metadata_updated", floor_strike=60007.0, strike_type="greater_or_equal")
    t.terms(60, "b" * 64)
    r = built(t)
    (only,) = r.events()
    assert only.exchange_at_ns == at_utc("13:00:00") and closes(r, 0, 10 * OLD) == [OLD, OLD] and not r.doubtful(BTC, OLD)


def test_市场字段不合约定时按不可交易处理():
    t = Tape()
    t.markets(0, closing("15:00:00", "14:00:00"))
    t.markets(30, {**closing("15:00:00", "14:00:29"), "price_ranges": None})
    t.markets(40, closing("15:00:00", "14:00:39"))
    assert closes(built(t), T0 + 29 * S, T0 + 30 * S, T0 + 40 * S) == [OLD, None, OLD]


def test_迟到的消息描述更早的变更时以合并后的内容为准_其间降级():
    t = Tape()
    t.markets(0, closing("15:00:00", "13:00:00"))
    t.frame(50, "price_level_structure_updated", sent=40, price_ranges=[{"start": "0.0000", "end": "1.0000", "step": "0.0100"}])
    t.frame(60, "close_date_updated", sent=30, seq=2, close_ts=NEW // S)
    r = built(t)
    early, late = T0 + 30 * S + MS, T0 + 40 * S + MS
    assert closes(r, early - 1, early, late) == [OLD, NEW, NEW] and r.rules(BTC, late).grid.ranges == ((0, 10_000, 100),)
    assert [r.doubtful(BTC, x) for x in (at_utc("13:00:00") - 1, early - 1, early, late, late + 1)] == [False, True, True, True, False]  # 迟到的消息没有下界
    assert [e.source_seq for e in r.events()] == [0, 1]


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
