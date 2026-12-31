"""从录制记录到资金到账：建簿、可见性查询、回放、撮合、账本全部用正式实现，数据为合成。"""

import pytest
from test_book import Books, store  # noqa: F401 夹具
from test_replay_chain import CASH, ENV, MS, RULES, TICKER, LedgerAccount, cash, event, intent

from kqr.ledger.types import Determination, SettlementPaid
from kqr.replay.api import Kind, LatencyModel, TiePolicy
from kqr.replay.baselines import FixedIntents
from kqr.replay.engine import ReplayConfig, replay
from kqr.replay.timeline import book_events, book_feed
from kqr.sim.evidence import Grade
from kqr.sim.venue import SimVenue

LEVELS = {"yes": [["0.5000", "10.00"]], "no": [["0.4600", "2.00"], ["0.4400", "3.00"]]}  # 卖盘 0.54 两张、0.56 三张
SETTLED = [event(1, 6000, 6100, Kind.RESULT, Determination(ENV, TICKER, 0, 10_000, 6000 * MS, "r"), "life"),
           event(2, 7000, 7100, Kind.FUNDS_AVAILABLE, SettlementPaid(ENV, TICKER, 0, 7000 * MS, "p"), "life")]  # fmt: skip


def recorded(*steps):
    return recorded_for(TICKER, *steps)


def recorded_for(ticker, *steps):
    t = Books().open(0.05, markets=(ticker,))
    t.snap(0.1, 1, ticker, levels=LEVELS)
    for step in steps:
        step(t)
    return t


def run(books, policy=TiePolicy.ADVERSE_FIRST, streamed=True):
    changes = books.exchange_changes(TICKER, 0, 10_000 * MS)
    events, feeds = (SETTLED, [book_feed((ENV, TICKER), changes)]) if streamed else ([*book_events((ENV, TICKER), changes), *SETTLED], [])
    cfg = ReplayConfig(ENV, 1000 * MS, 9000 * MS, 1000 * MS, LatencyModel(10 * MS, 40 * MS, 30 * MS), policy, 1, {}, {"book": "0" * 64}, "test")
    account, venue = LedgerAccount(), SimVenue(data_environment=ENV, rules=lambda *_: RULES, grade=lambda *_: Grade.C)
    r = replay(cfg, events, {"book": books}, FixedIntents({1000 * MS: (intent(),)}, cfg.decision_times()), venue, account, feeds=feeds)
    account.ledger.audit()
    return r, account.ledger, venue


def quiet_until(t, seconds, seq, ticker=TICKER):
    """后续增量证明此前一直连续，改动落在远离成交价的买盘。"""
    t.delta(seconds, seq, ticker, price="0.1000")


def test_从录制记录到资金到账与手算一致(store):  # noqa: F811
    r, ledger, venue = run(store(recorded(lambda t: quiet_until(t, 8, 2))))
    assert venue.record("i1").filled_e2 == 200
    assert cash(ledger) == (CASH - 1_114_800 + 2_000_000, 0)
    arrival = next(t for t in r.trace if t["type"] == "arrival")
    assert arrival["decision_quote"]["yes_ask_e4"] == arrival["arrival_quote"]["yes_ask_e4"] == 5400


def test_已发生而未收到的变化决定成交_策略仍看到旧价(store):  # noqa: F811
    """0.54 的两张于 1020 毫秒被取走，本方 1200 毫秒才收到；请求 1050 到达。"""
    gone = lambda t: t.delta(1.2, 2, TICKER, d="-2.00", price="0.4600", side="no", ts_ms=1020)  # noqa: E731
    r, _, venue = run(store(recorded(gone, lambda t: quiet_until(t, 8, 3))))
    arrival = next(t for t in r.trace if t["type"] == "arrival")
    assert (arrival["decision_quote"]["yes_ask_e4"], arrival["arrival_quote"]["yes_ask_e4"]) == (5400, 5600)
    assert venue.record("i1").filled_e2 == 0


@pytest.mark.parametrize("policy,want", [(TiePolicy.ADVERSE_FIRST, 50), (TiePolicy.ADVERSE_LAST, 200)])
def test_同毫秒变化由两种规则给出区间(store, policy, want):  # noqa: F811
    shrink = lambda t: t.delta(1.1, 2, TICKER, d="-1.50", price="0.4600", side="no", ts_ms=1050)  # noqa: E731
    assert run(store(recorded(shrink, lambda t: quiet_until(t, 8, 3))), policy)[2].record("i1").filled_e2 == want


@pytest.mark.parametrize("policy", TiePolicy)
def test_断号期间不成交且资金如数释放(store, policy):  # noqa: F811
    """序号 3 缺失，3 秒才发现；最后可证明点在 0.5 秒，所以请求到达时盘口已不可信，尽管策略当时不知情。"""
    broken = recorded(lambda t: quiet_until(t, 0.5, 2), lambda t: t.delta(3, 4, TICKER), lambda t: t.snap(3.5, 5, TICKER, levels=LEVELS), lambda t: quiet_until(t, 8, 6))
    r, ledger, venue = run(store(broken), policy)
    assert venue.record("i1").filled_e2 == 0 and venue.record("i1").cause == "book_invalid"
    assert cash(ledger) == (CASH, 0)


@pytest.mark.parametrize("policy", TiePolicy)
def test_标准层边读边放与一次读入的记录和清单逐字节相同(store, policy):  # noqa: F811
    shrink = lambda t: t.delta(1.1, 2, TICKER, d="-1.50", price="0.4600", side="no", ts_ms=1050)  # noqa: E731
    books = store(recorded(shrink, lambda t: quiet_until(t, 8, 3)))
    a, b = run(books, policy)[0], run(books, policy, streamed=False)[0]
    assert (a.manifest_sha256, a.trace_sha256, a.stats) == (b.manifest_sha256, b.trace_sha256, b.stats)
