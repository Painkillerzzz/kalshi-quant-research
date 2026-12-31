"""发现市场、决策、成交、结算、到账一条链：合约定义、建簿、结算标签、回放、撮合、账本全部用正式实现，数据为合成。

结果取自结算标签表。标签只有市场的结算时刻，不能证明某个账户已到账，这里假设两者同时。
本用例只检验链路，不是阶段验收，也不代表收益。
"""

import json

import pytest
from test_book import store  # noqa: F401 夹具
from test_contracts import HIGH, Tape, approve, common, series_body, table
from test_replay_book_chain import quiet_until, recorded_for
from test_replay_chain import CASH, ENV, MS, LedgerAccount, cash
from test_rules import high

from kqr.catalog.rules import template
from kqr.catalog.settlements import SettlementTable
from kqr.core.canonical import sha256
from kqr.ledger.types import Determination, Intent, MarketRef, SettlementPaid
from kqr.replay.api import Decision, Event, Kind, LatencyModel, Tier, TiePolicy
from kqr.replay.engine import ReplayConfig, replay
from kqr.replay.timeline import book_events
from kqr.sim.evidence import Grade
from kqr.sim.taker import PriceGrid
from kqr.sim.venue import MarketRules, SimVenue

SERIES = series_body("SYNHIGH", "Synthetic Weather")["series"]
ROW = high(open_time="1970-01-01T00:00:00Z")
TICKER = ROW["ticker"]
APPROVED = [approve(template(ROW, SERIES).fingerprint, HIGH, series="SYNHIGH")]


def catalog(seen_ms, close="1970-01-01T00:00:05Z", approvals=APPROVED):
    """系列页与条款先到，目录页于 seen_ms 收到，此前没有人知道这个市场。"""
    t = Tape()
    t.markets(0, common({**ROW, "close_time": close}, exchange_index=0), series="SYNHIGH")
    return table([{**r, "received_at_ns": seen_ms * MS if r.get("path") == "/markets" else 0} for r in t.rows], approvals=approvals)


class Contracts:
    """把合约查询接到策略的可见状态上。"""

    def __init__(self, contracts):
        self.contracts = contracts

    def as_of(self, entity, now_ns, *, max_age_ns, min_tier="V2"):
        environment, _, ticker = entity
        return self.contracts.contract_as_of(environment, ticker, now_ns, max_age_ns=max_age_ns, min_tier=min_tier)


class BuyWhenDiscovered:
    """第一次同时看到合约定义与盘口时买入四张 YES，此后不再动作。没有任何研究含义。"""

    strategy_id, version = "buy_when_discovered", "test"
    config = {"ticker": TICKER, "limit_yes_e4": 5500, "count_e2": 400}

    def __init__(self):
        self.done, self.seen = False, []

    def decide(self, clock, state, account, params):
        now = clock.now_ns
        found = state.as_of((ENV, "contract", TICKER), max_age_ns=None)
        self.seen.append((now // MS, found.reason))
        if self.done or not found.ok:
            return Decision.abstain(found.reason or "done")
        book = state.as_of((ENV, "book", TICKER), max_age_ns=None)
        if not book.ok:
            return Decision.abstain(book.reason)
        self.done, d = True, found.value.definition
        market = MarketRef(d.ticker, d.event_ticker, d.series_ticker, d.exchange_index, d.count_step_e2, found.value.payout_model)
        return Decision((Intent(ENV, "i1", self.strategy_id, market, "yes", 5500, 400, "ioc", now, now + 1000 * MS, (found.evidence_id, book.evidence_id), None),))


def rules_from(contracts):
    def rules(ticker, at_ns):
        d = contracts.contract_as_of(ENV, ticker, at_ns, max_age_ns=None).value.definition
        return MarketRules(PriceGrid(tuple((r.start_e4, r.end_e4, r.step_e4) for r in d.price_ranges)), d.count_step_e2, d.open_time_ns, d.close_time_ns)

    return rules


def lifecycle(result="yes"):
    """6 秒公布结果、7 秒结算，两帧各晚 100 毫秒收到。来源时刻只到秒。"""
    value = "1.0000" if result == "yes" else "0.0000"
    bodies = [("determined", 6, {"result": result, "settlement_value": value, "determination_ts": 6}), ("settled", 7, {"settled_ts": 7})]
    out = []
    for seq, (kind, second, body) in enumerate(bodies, 1):
        raw = json.dumps({"type": "market_lifecycle_v2", "sid": 9, "seq": seq, "sending_ts_ms": second * 1000, "msg": {"market_ticker": TICKER, "event_type": kind, **body}})
        out.append({"kind": "ws_frame", "environment": ENV, "received_at_ns": (second * 1000 + 100) * MS, "ingest_seq": seq, "raw_ref": f"life:{seq}", "raw": raw,
                    "raw_sha256": sha256(raw), "connection_instance_id": "c1"})  # fmt: skip
    return out


def settlement_events(records):
    """标签表的每一版所知变为账户事件：先有结果，看到结算时刻后再有到账。"""
    out = []
    for n, s in enumerate(SettlementTable(records).history(ENV, TICKER)):
        assert s.reason is None
        if s.settled_at_ns is None:
            kind, at, body = Kind.RESULT, s.determined_at_ns, Determination(ENV, TICKER, s.revision, s.yes_value_e4, s.determined_at_ns, s.evidence_id)
        else:
            kind, at, body = Kind.FUNDS_AVAILABLE, s.settled_at_ns, SettlementPaid(ENV, TICKER, s.revision, s.settled_at_ns, s.evidence_id)
        out.append(Event("life", n, kind, (ENV, TICKER), at, 1000 * MS, s.available_at_ns, Tier.V1, s.evidence_id, body))
    return out


def run(books, contracts, policy=TiePolicy.ADVERSE_FIRST, result="yes", account=None):
    events = [*book_events((ENV, TICKER), books.exchange_changes(TICKER, 0, 10_000 * MS)), *settlement_events(lifecycle(result))]
    cfg = ReplayConfig(ENV, 1000 * MS, 9000 * MS, 1000 * MS, LatencyModel(10 * MS, 40 * MS, 30 * MS), policy, 1, {}, {"book": "0" * 64, "contract": "1" * 64}, "test")
    strategy, account = BuyWhenDiscovered(), account or LedgerAccount()
    venue = SimVenue(data_environment=ENV, rules=rules_from(contracts), grade=lambda *_: Grade.C)
    r = replay(cfg, events, {"book": books, "contract": Contracts(contracts)}, strategy, venue, account)
    account.ledger.audit()
    return r, account.ledger, venue, strategy


@pytest.fixture
def books(store):  # noqa: F811
    return store(recorded_for(TICKER, lambda t: quiet_until(t, 8, 2, TICKER)))


@pytest.mark.parametrize("result,paid", [("yes", 2_000_000), ("no", 0)])
@pytest.mark.parametrize("policy", TiePolicy)
def test_从发现市场到资金到账与手算一致(books, policy, result, paid):
    _, ledger, venue, strategy = run(books, catalog(1500), policy, result)
    assert strategy.seen[:2] == [(1000, "not_yet_available"), (2000, None)]  # 1500 才收到目录页，1000 的决策不得知道
    order = venue.record("i1")
    assert (order.intent.decided_at_ns, order.arrived_at_ns, order.filled_e2) == (2000 * MS, 2050 * MS, 200)
    # 两张按 0.54 成交，连同费用付出 1.114800；结果为 YES 到账两美元，为 NO 到账零；余下两张的预留全部释放
    assert cash(ledger) == (CASH - 1_114_800 + paid, 0) and ledger.positions() == {}
    cause = [e.cause_type for e in ledger.entries]
    assert cause.index("reserve") < cause.index("fill") < cause.index("settlement")
    settled = next(e for e in ledger.entries if e.cause_type == "settlement")
    assert (settled.at_ns, settled.evidence_id) == (7100 * MS, "life:2")  # 收到结算帧才入账


def test_规则模板未经批准时始终不下单(books):
    _, ledger, venue, strategy = run(books, catalog(500, approvals=[]))
    assert {reason for _, reason in strategy.seen} == {"needs_mapping"}
    assert venue.records() == () and cash(ledger) == (CASH, 0)


def test_请求晚于定义中的收盘时刻到达则不成交且预留如数释放(books):
    """1000 决策时市场仍开放，1020 收盘，请求 1050 才到。"""
    _, ledger, venue, _ = run(books, catalog(500, close="1970-01-01T00:00:01.02Z"))
    assert venue.record("i1").filled_e2 == 0 and venue.record("i1").cause == "market_closed"
    assert cash(ledger) == (CASH, 0)


def test_全链重跑逐字节相同(books):
    a, b = run(books, catalog(1500)), run(books, catalog(1500))
    assert (a[0].manifest_sha256, a[0].trace_sha256) == (b[0].manifest_sha256, b[0].trace_sha256)
    assert [e.to_row() for e in a[1].entries] == [e.to_row() for e in b[1].entries]
