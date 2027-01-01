"""回放输入的来源核验。全部为合成数据；底层记录由 test_book 的夹具生成。"""

import json
import random
from dataclasses import asdict, replace

import pytest
from replay_stubs import StubAccount, StubRules, StubVenue, buy
from test_book import EVIDENCE, M1, M2, S, Books, faulty, in_order, noisy, restated, store  # noqa: F401
from test_contracts import GRID, Tape, common, table
from test_replay_book_chain import LEVELS, SETTLED, quiet_until, recorded, recorded_for
from test_replay_chain import ENV, MS, RULES, LedgerAccount, intent
from test_replay_chain import TICKER as CHAIN_TICKER
from test_replay_full_chain import APPROVED, ROW, TICKER, BuyWhenDiscovered, catalog, lifecycle, settlement_events

from kqr.book.rules import BUILDER_SHA256
from kqr.book.store import StoreInvalid
from kqr.core.canonical import digest
from kqr.core.visibility import FactTable
from kqr.ledger.types import CancelRequested
from kqr.replay.api import Decision, Event, GateResult, Kind, LatencyModel, Report, Submission, TiePolicy, Tier
from kqr.replay.baselines import FixedIntents, NeverTrade
from kqr.replay.engine import ReplayConfig, replay
from kqr.replay.provenance import Unverified, joint_coverage, replay_from_books, valid_runs, verify_book_events
from kqr.replay.provenance import require_sample as strict_sample
from kqr.replay.timeline import book_events
from kqr.research.sample import trade_reads
from kqr.sim.contracts import Edge, ExchangeRules, VisibleContracts
from kqr.sim.evidence import Grade
from kqr.sim.venue import SimVenue

LAG = LatencyModel(compute_ns=S // 100, send_ns=S // 100, report_ns=0, jitter_ns=0)


def require_sample(result, record, targets, **kw):
    return strict_sample(result, record, targets, **{"evidence_sha256": EVIDENCE, **kw})


def tape():
    t = Books().open(0)
    t.snap(1, 1)
    t.delta(5, 2, ts_ms=4000)
    t.delta(9, 4, ts_ms=8000)  # 断档
    t.snap(12, 5)
    t.delta(13, 6, ts_ms=12900)
    t.delta(20, 7, side="no", price="0.5000")
    t.delta(30, 8, M2)
    return t


def taken(books, *window):
    w, changes = books.window(*window)
    return w, tuple(changes)


def events_of(changes, market=M1):
    return list(book_events(("synthetic", market), changes))


def run(books, events, at, policy=TiePolicy.ADVERSE_FIRST, latency=LAG, sha=None):
    config = ReplayConfig(environment="synthetic", start_ns=at, end_ns=at + 1, step_ns=1, latency=latency, tie_policy=policy, seed=7, params={},
                          inputs={"book": sha or books.manifest["books_sha256"]}, code_version="test")  # fmt: skip
    return replay(config, events, {"book": books}, FixedIntents({at: (buy(ticker=M1, count=5000),)}, [at]), StubVenue(), StubAccount())


def test_自带预热的窗口经核验得到可存档的记录(store):  # noqa: F811
    books = store(tape())
    w, changes = taken(books, M1, 15 * S, 25 * S)
    assert (w.first_seq, w.count, changes[0].book is not None) == (changes[0].seq, len(changes), True) and w.line_count > w.count
    events = [*events_of(changes), Event("life", 1, Kind.RESULT, ("synthetic", M1), 24 * S, 1, 24 * S, Tier.V1, "r", {"yes_value_e4": 0})]
    r = run(books, events, 15 * S)
    record = verify_book_events(r.manifest, books, [w])
    assert record["replay_manifest_sha256"] == r.manifest_sha256 and record["unverified_streams"] == ["life"]  # 结算事件不在核验范围内
    assert record["policy_book"] == "unverified"  # 事后无从得知策略实际读了哪一份


@pytest.mark.parametrize("damage", ["earliest", "settled", "depth", "missing_warmup", "missing_last", "swapped", "foreign", "duplicate_market"])
def test_篡改乱序与缺预热一律不通过(store, damage):  # noqa: F811
    books = store(tape())
    w, changes = taken(books, M1, 15 * S, 25 * S)
    events, windows = events_of(changes), [w]
    if damage == "earliest":
        events[-1] = replace(events[-1], earliest_ns=events[-1].earliest_ns - 1)
    elif damage == "settled":
        events[-1] = replace(events[-1], settled_ns=events[-1].settled_ns + 1)
    elif damage == "depth":
        events[0] = replace(events[0], payload=replace(events[0].payload, asks=((5000, 10**6),)))
    elif damage == "missing_warmup":
        events = events_of(books.exchange_changes(M1, 15 * S, 25 * S))
    elif damage == "missing_last":
        events = events[:-1]
    elif damage == "swapped":  # 序号互换，时刻范围仍成对且单调
        a, b = events[-2:]
        events[-2:] = [replace(b, source_seq=a.source_seq, earliest_ns=a.earliest_ns, settled_ns=a.settled_ns), replace(a, source_seq=b.source_seq, earliest_ns=b.earliest_ns, settled_ns=b.settled_ns)]
    elif damage == "foreign":  # 换个流名混入
        events.append(replace(events[-1], stream="other", evidence_id="x"))
    else:
        windows = [w, w]
    with pytest.raises(Unverified):
        verify_book_events(run(books, events, 15 * S).manifest, books, windows)


def test_清单本身被改或窗口不够长也不通过(store):  # noqa: F811
    books = store(tape())
    w, changes = taken(books, M1, 15 * S, 25 * S)
    events = events_of(changes)
    r = run(books, events, 15 * S)
    for bad in (replace(w, start_ns=2 * S), replace(w, count=1), replace(w, line_sha256="0" * 64), replace(w, first_seq=0), replace(w, books_sha256="0" * 64)):
        with pytest.raises(Unverified):
            verify_book_events(r.manifest, books, [bad])
    with pytest.raises(Unverified, match="摘要"):
        verify_book_events({**r.manifest, "streams": {}}, books, [w])
    with pytest.raises(Unverified, match="没有对应"):
        verify_book_events(r.manifest, books, [])
    with pytest.raises(Unverified, match="策略盘口"):
        verify_book_events(run(books, events, 15 * S, sha="0" * 64).manifest, books, [w])
    for at, latency in ((14 * S, LAG), (15 * S, replace(LAG, send_ns=10 * S))):  # 决策早于窗口；请求到达晚于窗口
        with pytest.raises(Unverified, match="没有盖住"):
            verify_book_events(run(books, events, at, latency=latency).manifest, books, [w])
    with pytest.raises(ValueError):
        books.window(M1, 5 * S, 5 * S)


@pytest.mark.parametrize("policy", TiePolicy)
def test_清单格式版本总数与来源次序不符时不通过(store, policy):  # noqa: F811
    """G4-STREAM-03。"""
    books = store(tape())
    w, changes = books.window(M1, 15 * S, 25 * S)
    life = Event("life", 1, Kind.RESULT, ("synthetic", M1), 24 * S, 1, 24 * S, Tier.V1, "r", {"yes_value_e4": 0})
    good = run(books, [*events_of(changes), life], 15 * S, policy).manifest
    assert verify_book_events(good, books, [w])["policy_book"] == "unverified"
    row = {**good["streams"]["life"], "count": 2}
    split = {**good["streams"], "life": row}
    missing = {k: v for k, v in good.items() if k != "schema"}
    for bad in (missing, {**good, "schema": "replay-manifest/1"}, {**good, "schema": "replay-manifest/3"}, {**good, "event_count": good["event_count"] + 1},
                {**good, "stream_order": good["stream_order"][::-1]}, {**good, "stream_order": good["stream_order"][:1]}, {**good, "tie_policy": str(next(p for p in TiePolicy if p is not policy))},
                {**good, "streams": split, "events_sha256": digest(split), "event_count": good["event_count"] + 1}):  # fmt: skip
        with pytest.raises(Unverified, match="格式|条数|次序"):
            verify_book_events(bad, books, [w])


@pytest.mark.parametrize("policy", TiePolicy)
def test_随机时段的窗口与全段回放逐单一致(store, policy):  # noqa: F811
    books, r = store(noisy(3)), random.Random(3)
    whole = list(books.exchange_changes(M1, -S, 10**6 * S))
    edges = sorted({x + d for c in whole for x in (c.earliest_ns, c.settled_ns) for d in (-1, 0, 1)})
    zero = LatencyModel(0, 0, 0)
    for at in r.sample(edges, 40):
        w, changes = taken(books, M1, at, at + 1)
        assert changes == tuple(whole[w.first_seq : w.first_seq + w.count])
        a, b = (run(books, events_of(x), at, policy, zero) for x in (whole, changes))
        assert a.trace == b.trace
        verify_book_events(b.manifest, books, [w])


def test_变化逐条产出且清单不受遍历次序影响(store):  # noqa: F811
    books = store(noisy(1))
    (w, one), (again, two), (_, other) = books.window(M1, 20 * S, 10**6 * S), books.window(M1, 20 * S, 10**6 * S), books.window(M2, 20 * S, 10**6 * S)
    assert iter(one) is one and w == again
    head = [next(one) for _ in range(3)]
    next(other)
    whole = list(two)  # 同一市场的另一次遍历穿插其间
    assert head + list(one) == whole and len(whole) == w.count and next(one, None) is None


def test_没有记录的市场给出空窗口_核验时视同没有该来源(store):  # noqa: F811
    books = store(tape())
    w, changes = taken(books, "SYN-NEVER", 0, S)
    r, _ = replay_from_books(settings(15 * S), books.root, sha(books), [M1, "SYN-NEVER"], 25 * S, [], {}, BuyAtSeenAsk(), StubVenue(), StubAccount())
    assert list(r.manifest["streams"]) == [f"book:{M1}"]
    assert verify_book_events(r.manifest, books, [books.window(m, 15 * S, 25 * S)[0] for m in (M1, "SYN-NEVER")])
    assert changes == () and (w.first_seq, w.count, w.line_count) == (0, 0, 0)


# 可信入口：决策与撮合同源


class BuyAtSeenAsk:
    """真正读取盘口，按看到的卖一限价买入，并记下看到的价位。"""

    strategy_id, version, config = "buy-at-seen-ask", "1", {}

    def __init__(self):
        self.seen = []

    def decide(self, clock, state, account, params):
        ask = state.as_of(("synthetic", "book", M1), max_age_ns=None).value.asks[0][0]
        self.seen.append(ask)
        return Decision.submit(buy(ticker=M1, limit=ask, count=100))


class Reading(FixedIntents):
    """照计划下单，每次决策先读一次盘口。"""

    market, age = CHAIN_TICKER, None

    def decide(self, clock, state, account, params):
        state.as_of((ENV, "book", self.market), max_age_ns=self.age)
        return super().decide(clock, state, account, params)


def one_book(no_price):
    t = Books().open(0)
    t.snap(1, 1, levels={"yes": [["0.1000", "10.00"]], "no": [[no_price, "5.00"]]})
    t.delta(30, 2, M2)
    return t


def settings(at, policy=TiePolicy.ADVERSE_FIRST, **kw):
    base = dict(environment="synthetic", start_ns=at, end_ns=at + 1, step_ns=1, latency=LAG, tie_policy=policy, seed=7, params={}, inputs={}, code_version="test")
    return ReplayConfig(**{**base, **kw})


def sha(books):
    return books.manifest["books_sha256"]


@pytest.mark.parametrize("policy", TiePolicy)
def test_策略读另一份盘口时得不到同源记录(store, policy):  # noqa: F811
    a, b = store(one_book("0.5000")), store(one_book("0.3000"))  # 同环境、同市场，卖一分别为 0.50 与 0.70
    at, end = 5 * S, 10 * S
    good = BuyAtSeenAsk()
    r, record = replay_from_books(settings(at, policy), a.root, sha(a), [M1], end, [], {}, good, StubVenue(), StubAccount())
    assert good.seen == [5000] and record["policy_book"] == "same_store" and r.manifest["inputs"]["book"] == sha(a) == record["books_sha256"]
    assert record["replay_manifest_sha256"] == r.manifest_sha256 and record["trace_sha256"] == r.trace_sha256
    # 直接调用引擎：事件与声明都是甲，策略实际读到乙
    w, changes = taken(a, M1, at, end)
    misled = BuyAtSeenAsk()
    mixed = replay(settings(at, policy, inputs={"book": sha(a)}), events_of(changes), {"book": b}, misled, StubVenue(), StubAccount())
    assert misled.seen == [7000]
    assert verify_book_events(mixed.manifest, a, [w])["policy_book"] == "unverified"
    # 入口不接受任何一种混用
    for kw in ({"sources": {"book": b}}, {"root": b.root}, {"inputs": {"book": sha(b)}}, {"events": events_of(b.window(M1, at, end)[1])},
               {"events": [replace(e, stream="other") for e in events_of(changes)]}):  # fmt: skip
        with pytest.raises(Unverified):
            replay_from_books(settings(at, policy, inputs=kw.get("inputs", {})), kw.get("root", a.root), sha(a), [M1], end, kw.get("events", []), kw.get("sources", {}),
                              BuyAtSeenAsk(), StubVenue(), StubAccount())  # fmt: skip


def test_入口给出的事件通过事后核对且列出未核验的输入(store):  # noqa: F811
    books = store(tape())
    life = Event("life", 1, Kind.RESULT, ("synthetic", M1), 24 * S, 1, 24 * S, Tier.V1, "r", {"yes_value_e4": 0})
    config = settings(15 * S, inputs={"signal": "1" * 64})
    r, record = replay_from_books(config, books.root, sha(books), [M1, M2], 25 * S, [life], {"signal": FactTable(())}, BuyAtSeenAsk(), StubVenue(), StubAccount())
    assert (record["unverified_streams"], record["unverified_sources"]) == (["life"], ["signal"])
    assert verify_book_events(r.manifest, books, [books.window(m, 15 * S, 25 * S)[0] for m in (M1, M2)])["windows"] == record["windows"]
    with pytest.raises(Unverified, match="没有盖住"):
        replay_from_books(config, books.root, sha(books), [M1], 15 * S + 5, [], {"signal": FactTable(())}, BuyAtSeenAsk(), StubVenue(), StubAccount())


def test_入口打开时发现标准层被改动即拒绝(store):  # noqa: F811
    books = store(one_book("0.5000"))
    part = next(books.root.glob("book_snapshots/**/*.parquet"))
    part.chmod(0o600)  # 标准层文件只读，普通用户须先放开权限才能改动
    part.write_bytes(part.read_bytes()[:-1] + b"x")
    with pytest.raises(StoreInvalid):
        replay_from_books(settings(5 * S), books.root, sha(books), [M1], 10 * S, [], {}, BuyAtSeenAsk(), StubVenue(), StubAccount())


# 收入正式样本之前


class RestingVenue(StubVenue):
    """受理后挂单，至 close_ns 起的第一条盘口事件时终结；close_ns 为空则一直不终结。"""

    def __init__(self, close_ns):
        super().__init__()
        self.close_ns, self.open = close_ns, None

    def on_submission(self, s, at_ns):
        self.open = s
        return (Report("r1", s.request_id, s.entity, at_ns, "accepted", {"cost_e6": 0}),)

    def on_event(self, event, at_ns):
        if self.open is None or self.close_ns is None or at_ns < self.close_ns:
            return ()
        s, self.open = self.open, None
        return (Report("r2", s.request_id, s.entity, at_ns, "closed", {"cost_e6": 0}),)


def through(books, markets, end=25 * S, venue=None):
    return replay_from_books(settings(15 * S), books.root, sha(books), markets, end, [], {}, BuyAtSeenAsk(), venue or StubVenue(), StubAccount())


def test_目标为空漏掉交易市场或记录不符都不得收入正式样本(store):  # noqa: F811
    books = store(tape())
    r, record = through(books, [M1, M2])
    require_sample(r, record, [M1])
    with pytest.raises(Unverified, match="可用盘口：SYN-M2"):  # 有窗口，但其中始终失效
        require_sample(r, record, [M1, M2])
    empty = through(books, [])  # 没有窗口也能运行并得到同源记录，只可作诊断
    assert empty[1]["policy_book"] == "same_store"
    other = through(books, [M1, M2], end=19 * S)[1]
    forged = {**record, "windows": [*record["windows"], {**record["windows"][0], "market": "SYN-M3"}]}
    downgraded = verify_book_events(r.manifest, books, [taken(books, m, 15 * S, 25 * S)[0] for m in (M1, M2)])
    for args, reason in (((r, record, []), "没有目标市场"), ((*empty, []), "没有目标市场"), ((*empty, [M1]), "没有盘口窗口"), ((r, record, [M2]), "不在目标市场"),
                         ((*through(books, [M2]), [M2]), "不在目标市场"), ((r, record, [M1, "SYN-M3"]), "没有盘口窗口"), ((r, other, [M1]), "不属于这次运行"),
                         ((r, forged, [M1]), "同源记录"), ((r, downgraded, [M1]), "同源记录"), ((r, {}, [M1]), "同源记录")):  # fmt: skip
        with pytest.raises(Unverified, match=reason):
            require_sample(*args)


def test_挂单须在窗口之内终结(store):  # noqa: F811
    books = store(tape())
    require_sample(*through(books, [M1], venue=RestingVenue(19 * S)), [M1])  # 20 秒的盘口变化时终结
    with pytest.raises(Unverified, match="没有终结"):
        require_sample(*through(books, [M1], venue=RestingVenue(None)), [M1])
    with pytest.raises(Unverified, match="没有终结"):  # 窗口止于 20 秒之前，看不到使它终结的变化
        require_sample(*through(books, [M1], end=19 * S, venue=RestingVenue(19 * S)), [M1])
    late = Event("clock", 1, Kind.MARKET_CLOSE, ("synthetic", M1), 24 * S, 1, 24 * S, Tier.V1, "c")
    r = replay_from_books(settings(15 * S), books.root, sha(books), [M1], 22 * S, [late], {}, BuyAtSeenAsk(), RestingVenue(23 * S), StubAccount())
    with pytest.raises(Unverified, match="窗口之外"):
        require_sample(*r, [M1])


STATED = "1970-01-01T00:00:01Z"  # 目录页自称的更新时刻，此后才能证明规则


def test_正式撮合与账本经可信入口运行后可收入样本(store):  # noqa: F811
    books, contracts = store(recorded_for(TICKER, lambda t: quiet_until(t, 8, 2, TICKER))), catalog(1500, updated_time=STATED)
    config = ReplayConfig(ENV, 1000 * MS, 4000 * MS, 1000 * MS, LatencyModel(10 * MS, 40 * MS, 30 * MS), TiePolicy.ADVERSE_FIRST, 1, {}, {"contract": "1" * 64}, "test")
    account, venue = LedgerAccount(), SimVenue.from_contracts(ExchangeRules(contracts, ENV, [TICKER], Edge.LATE), lambda *_: Grade.C)
    r, record = replay_from_books(config, books.root, sha(books), [TICKER], 8000 * MS, settlement_events(lifecycle()), {"contract": VisibleContracts(contracts)}, BuyWhenDiscovered(), venue, account)
    account.ledger.audit()
    assert [x["report"]["kind"] for x in r.trace if x["type"] == "report"][-1] == "closed" and venue.record("i1").filled_e2 > 0
    require_sample(r, record, [TICKER])


def resting():
    """规则固定的正式撮合。"""
    venue = SimVenue(data_environment=ENV, rules=lambda *_: RULES, grade=lambda *_: Grade.C, gtc="rest")
    venue.rule_source = StubRules(CHAIN_TICKER)
    return venue


def test_规则与变更事件同出一源才可收入样本(store):  # noqa: F811
    books, contracts = store(recorded_for(TICKER, lambda t: quiet_until(t, 8, 2, TICKER))), catalog(1500, updated_time=STATED)
    config = ReplayConfig(ENV, 1000 * MS, 4000 * MS, 1000 * MS, LatencyModel(10 * MS, 40 * MS, 30 * MS), TiePolicy.ADVERSE_FIRST, 1, {}, {"contract": "1" * 64}, "test")

    def source(edge=Edge.LATE, tickers=(TICKER,), table_=contracts, env=ENV):
        return ExchangeRules(table_, env, tickers, edge)

    def go(venue, events=(), seen=contracts):
        return replay_from_books(config, books.root, sha(books), [TICKER], 8000 * MS, [*settlement_events(lifecycle()), *events], {"contract": VisibleContracts(seen)}, BuyWhenDiscovered(), venue, LedgerAccount())

    def bound(s):
        return SimVenue.from_contracts(s, lambda *_: Grade.C)

    told = {}
    for edge in Edge:
        r, record = go(bound(source(edge)))
        require_sample(r, record, [TICKER])
        told[edge] = record["rules"]
        assert (told[edge]["edge"], told[edge]["markets"]) == (edge, [TICKER]) and r.manifest["streams"][f"rules:{TICKER}"]["kinds"] == {"market_rules": 3}
        assert record["unverified_streams"] == ["life"]
    assert told[Edge.LATE]["events_sha256"] != told[Edge.EARLY]["events_sha256"]
    other = ExchangeRules(catalog(1500, close="1970-01-01T00:00:06Z", updated_time=STATED), ENV, [TICKER], Edge.LATE)
    assert told[Edge.LATE]["changes_sha256"] == told[Edge.EARLY]["changes_sha256"] != other.changes_sha256  # 同一版目录的两端可以认出

    for events in (source(Edge.EARLY).events(), [Event("other", 1, Kind.MARKET_RULES, (ENV, TICKER), 1000 * MS, 1, 1000 * MS, Tier.V1, "x")]):  # 晚端撮合配早端事件，或改名混入
        for venue in (bound(source()), SimVenue(data_environment=ENV, rules=source().rules, grade=lambda *_: Grade.C)):
            with pytest.raises(Unverified, match="规则变更事件只能由本入口给出"):
                go(venue, events)
    with pytest.raises(Unverified, match="不是同一份合约目录"):
        go(bound(source()), seen=catalog(1500, updated_time=STATED))
    strike = VisibleContracts(catalog(1500, updated_time=STATED))  # 键名不是 contract，但同样查询合约目录
    with pytest.raises(Unverified, match="不是同一份合约目录：strike"):
        replay_from_books(replace(config, inputs={**config.inputs, "strike": "2" * 64}), books.root, sha(books), [TICKER], 8000 * MS, settlement_events(lifecycle()),
                          {"contract": VisibleContracts(contracts), "strike": strike}, BuyWhenDiscovered(), bound(source()), LedgerAccount())  # fmt: skip
    with pytest.raises(Unverified, match="环境"):
        go(bound(source(env="replay")))

    loose = go(SimVenue(data_environment=ENV, rules=source().rules, grade=lambda *_: Grade.C))  # 可作诊断，不可收样；事件漏传也在此列
    assert loose[1]["rules"] is None
    with pytest.raises(Unverified, match="规则没有可核对的来源"):
        require_sample(*loose, [TICKER])
    with pytest.raises(Unverified, match=f"规则来源没有覆盖目标市场：{TICKER}"):
        require_sample(*go(bound(source(tickers=("other",)))), [TICKER])


OTHER = TICKER + "-X"


def unsaid(ticker):
    """没有来源时刻的收盘改动。"""
    raw = json.dumps({"type": "market_lifecycle_v2", "sid": 3, "seq": 1, "msg": {"market_ticker": ticker, "event_type": "close_date_updated", "close_ts": 6}})
    return {"kind": "ws_frame", "environment": ENV, "received_at_ns": 0, "ingest_seq": 10**6, "raw_ref": "unsaid", "raw": raw, "raw_sha256": "x", "connection_instance_id": "c1"}


def untraded(store, rows, snap=None, grade=Grade.C, edge=Edge.LATE, extra=(), updates=(), events=(), max_age=None, strategy=None, venues=None, levels=None):  # noqa: F811
    """两市场都有认证完好的盘口，策略始终空仓。1 至 7 秒每秒一次决策。rows 为目录里各市场的字段，缺省 2 秒起有据、5 秒收盘；snap 为各市场首份盘口的时刻，updates 为其后的（时刻，市场[，改动]），levels 替换 TICKER 的首份盘口，max_age 为撮合自己的快照龄期上限。"""
    tape = Books().open(0.05, markets=(TICKER, OTHER))
    for n, (at, ticker) in enumerate(sorted((({} if snap is None else snap).get(x, 0.1), x) for x in (TICKER, OTHER))):
        tape.snap(at, n + 1, ticker, levels=levels if levels and ticker == TICKER else LEVELS)
    for n, (at, ticker, *change) in enumerate([*updates, (8, TICKER), (8, OTHER)]):
        tape.delta(at, n + 3, ticker, **(change[0] if change else {"price": "0.1000"}))
    books, t = store(tape), Tape()
    base = {**ROW, "close_time": "1970-01-01T00:00:05Z", "updated_time": STATED}
    t.markets(0, *(common({**base, "ticker": x}, **{"exchange_index": 0, "updated_time": STATED, **kw}) for x, kw in rows.items()), series="SYNHIGH")
    source = ExchangeRules(table([*t.rows, *extra], approvals=APPROVED), ENV, [TICKER, OTHER], edge)
    config = ReplayConfig(ENV, 1000 * MS, 7001 * MS, 1000 * MS, LatencyModel(10 * MS, 40 * MS, 30 * MS), TiePolicy.ADVERSE_FIRST, 1, {}, {}, "test")
    venue = SimVenue.from_contracts(source, lambda *_: grade, max_snapshot_age_ns=max_age)
    if venues is not None:
        venues.append(venue)
    return replay_from_books(config, books.root, sha(books), [TICKER, OTHER], 8000 * MS, events, {}, strategy or NeverTrade(), venue, LedgerAccount())


AT_8 = "1970-01-01T00:00:08Z"
NORMAL = [[0, 1, "unknown"], [1, 4, None], [4, 7, "market_closed"]]


@pytest.mark.parametrize("edge", Edge)
def test_规则与盘口都可用时空仓可以收入样本_分母不变(store, edge):  # noqa: F811
    r, record = untraded(store, {TICKER: {}, OTHER: {}}, edge=edge)
    assert record["venue_coverage"] == {TICKER: NORMAL, OTHER: NORMAL}
    require_sample(r, record, [TICKER, OTHER], joint=True)
    assert joint_coverage(r, record, [TICKER, OTHER]) == {"decisions": 7, "joint": 3, "runs": [[1, 4]]}


@pytest.mark.parametrize("kw, rows", [
    ({"rows": {OTHER: {}}}, [[0, 7, "unknown"]]),  # 目录里没有这个市场，但它在请求的名单内
    ({"rows": {TICKER: {}, OTHER: {}}, "extra": [unsaid(TICKER)]}, [[0, 1, "unknown"], [1, 7, "undated"]]),
    ({"rows": {TICKER: {"price_ranges": None}, OTHER: {}}}, [[0, 1, "unknown"], [1, 7, "unsupported"]]),
    ({"rows": {TICKER: {"open_time": AT_8, "close_time": "1970-01-01T00:00:09Z"}, OTHER: {}}}, [[0, 1, "unknown"], [1, 7, "market_not_open"]]),
    ({"rows": {TICKER: {}, OTHER: {}}, "snap": {TICKER: 5.5}}, [[0, 1, "unknown"], [1, 4, "no_book"], [4, 7, "market_closed"]]),  # 规则 2 至 5 秒可用，盘口 5.5 秒起才有，两者错开
])  # fmt: skip
def test_没有一次决策时规则与盘口同时可用即不收_不论是否下单(store, kw, rows):  # noqa: F811
    r, record = untraded(store, **kw)
    assert TICKER in record["rules"]["markets"] and not any(t["type"] == "arrival" for t in r.trace)
    assert record["venue_coverage"][TICKER] == rows and any(row[2] for row in record["coverage"][TICKER])
    require_sample(r, record, [OTHER])
    for targets in ([TICKER], [TICKER, OTHER]):  # 联合样本只缺一腿也不收
        for joint in (False, True):
            with pytest.raises(Unverified, match=f"可用盘口：{TICKER}$"):
                require_sample(r, record, targets, joint=joint)
    assert valid_runs(r, record, [TICKER]) == {TICKER: []} and joint_coverage(r, record, [TICKER, OTHER])["decisions"] == 7


def test_各腿规则各自可用但不同时_联合样本不收(store):  # noqa: F811
    r, record = untraded(store, {TICKER: {"close_time": "1970-01-01T00:00:04Z"}, OTHER: {"open_time": "1970-01-01T00:00:04Z", "close_time": AT_8}})
    assert valid_runs(r, record, [TICKER, OTHER]) == {TICKER: [[1, 3]], OTHER: [[3, 7]]}
    require_sample(r, record, [TICKER, OTHER])
    with pytest.raises(Unverified, match="同时有效"):
        require_sample(r, record, [TICKER, OTHER], joint=True)


def test_证据等级不足以撮合时同样不收(store):  # noqa: F811
    r, record = untraded(store, {TICKER: {}, OTHER: {}}, grade=Grade.A)
    assert record["venue_coverage"][TICKER] == [[0, 1, "unknown"], [1, 4, "evidence_below_b"], [4, 7, "market_closed"]]
    with pytest.raises(Unverified, match="可用盘口"):
        require_sample(r, record, [TICKER])


BOTH = {TICKER: {}, OTHER: {}}
SNAP_AT = 100 * MS + 1  # 首份快照在交易所线上生效的时刻


@pytest.mark.parametrize("grade, max_age, updates, runs, reason", [
    (Grade.B, 1000 * MS, (), [], "book_stale"),
    (Grade.B, 2000 * MS - SNAP_AT, (), [[1, 2]], None),  # 2 秒的决策恰好等于上限
    (Grade.B, 2000 * MS - SNAP_AT - 1, (), [], "book_stale"),
    (Grade.B, 1000 * MS, [(3.5, TICKER)], [[3, 4]], "book_stale"),  # 更新后恢复
    (Grade.B, 1000 * MS, [(3.5, OTHER)], [], "book_stale"),  # 更新的是另一腿
    (Grade.C, 1000 * MS, (), [[1, 4]], None),  # 上限只约束 B 级
])  # fmt: skip
def test_撮合自己的快照龄期也计入有效决策(store, grade, max_age, updates, runs, reason):  # noqa: F811
    """策略不限龄、始终空仓。撮合按簿在交易所线上生效的时刻计龄，与策略收到的时刻无关。"""
    r, record = untraded(store, BOTH, grade=grade, max_age=max_age, updates=updates)
    assert valid_runs(r, record, [TICKER]) == {TICKER: runs} and record["venue_coverage"][TICKER][1][2] == reason
    assert all(row[2] and row[4] is None for row in record["coverage"][TICKER])  # 盘口本身与策略所见都没有问题
    if runs:
        return require_sample(r, record, [TICKER])
    with pytest.raises(Unverified, match=f"可用盘口：.*{TICKER}"):
        require_sample(r, record, [TICKER, OTHER], joint=True)
    if any(m == OTHER for _, m in updates):
        require_sample(r, record, [OTHER])
    venues = []  # 对照：同样条件下的真实委托确实因此不成交
    order = replace(intent(), market=replace(intent().market, ticker=TICKER), decided_at_ns=2000 * MS, valid_until_ns=3000 * MS)
    untraded(store, BOTH, grade=grade, max_age=max_age, updates=updates, venues=venues, strategy=FixedIntents({2000 * MS: (order,)}, range(1000 * MS, 7001 * MS, 1000 * MS)))
    assert (venues[0].record("i1").cause, venues[0].record("i1").filled_e2) == ("book_stale", 0)


def status(*steps, ticker=TICKER):
    return [Event("status", n, kind, (ENV, ticker), ms * MS, 1, ms * MS, Tier.V1, f"s{n}") for n, (ms, kind) in enumerate(steps)]


@pytest.mark.parametrize("steps, runs, rows", [
    ([(1500, Kind.MARKET_HALT)], [], [[0, 1, "unknown"], [1, 4, "market_halted"], [4, 7, "market_closed"]]),
    ([(1500, Kind.MARKET_HALT), (3500, Kind.MARKET_OPEN)], [[3, 4]], [[0, 1, "unknown"], [1, 3, "market_halted"], [3, 4, None], [4, 7, "market_closed"]]),
    ([(2500, Kind.MARKET_HALT)], [[1, 2]], [[0, 1, "unknown"], [1, 2, None], [2, 4, "market_halted"], [4, 7, "market_closed"]]),  # 终态不回填此前
    ([(2500, Kind.MARKET_CLOSE)], [[1, 2]], [[0, 1, "unknown"], [1, 2, None], [2, 7, "market_closed"]]),  # 目录的计划收盘更晚
])  # fmt: skip
def test_停牌与提前关闭按实际应用的次序计入有效决策(store, steps, runs, rows):  # noqa: F811
    r, record = untraded(store, BOTH, events=status(*steps))
    assert record["venue_coverage"] == {TICKER: rows, OTHER: NORMAL}
    assert joint_coverage(r, record, [TICKER, OTHER])["runs"] == valid_runs(r, record, [TICKER])[TICKER] == runs  # 一腿停即中断交集
    require_sample(r, record, [OTHER])
    if runs:
        return require_sample(r, record, [TICKER, OTHER], joint=True)
    with pytest.raises(Unverified, match=f"可用盘口：{TICKER}$"):
        require_sample(r, record, [TICKER])


def regrid(ranges, ms=3500):
    """来源称 ms 毫秒时改了价格网格，此前最后一次证明旧网格是目录页。"""
    raw = json.dumps({"type": "market_lifecycle_v2", "sid": 3, "seq": 1, "sending_ts_ms": ms, "msg": {"market_ticker": TICKER, "event_type": "price_level_structure_updated", "price_ranges": ranges}})
    return {"kind": "ws_frame", "environment": ENV, "received_at_ns": ms * MS, "ingest_seq": 10**6, "raw_ref": "regrid", "raw": raw, "raw_sha256": "x", "connection_instance_id": "c1"}


COARSE, FINE = GRID, [{"start": "0.0000", "end": "1.0000", "step": "0.0010"}]
DEEP_ASK = {**LEVELS, "no": [["0.4600", "2.00"], ["0.4390", "3.00"]]}  # 最优价合规，只有卖二 0.5610 越格
DEEP_BID = {**LEVELS, "yes": [["0.5000", "10.00"], ["0.4390", "3.00"]]}
OFF = "off_grid_book"


@pytest.mark.parametrize("edge, levels, kw, spans", [
    (Edge.LATE, DEEP_ASK, {}, [[1, 4, OFF]]),
    (Edge.LATE, DEEP_BID, {}, [[1, 4, OFF]]),
    (Edge.LATE, DEEP_ASK, {"updates": [(3.5, TICKER, {"price": "0.4390", "side": "no", "d": "-3.00"})]}, [[1, 3, OFF], [3, 4, None]]),  # 越格的一档撤走
    (Edge.LATE, DEEP_ASK, {"extra": [regrid(FINE)]}, [[1, 3, OFF], [3, 4, None]]),  # 盘口没有更新，只有网格改变
    (Edge.EARLY, DEEP_ASK, {"extra": [regrid(FINE)]}, [[1, 4, None]]),
    (Edge.LATE, DEEP_ASK, {"rows": {TICKER: {"price_ranges": FINE}, OTHER: {}}, "extra": [regrid(COARSE)]}, [[1, 3, None], [3, 4, OFF]]),
    (Edge.EARLY, DEEP_ASK, {"rows": {TICKER: {"price_ranges": FINE}, OTHER: {}}, "extra": [regrid(COARSE)]}, [[1, 4, OFF]]),
])  # fmt: skip
def test_任一档价格不在当时的网格上时不算有效_与实际委托一致(store, edge, levels, kw, spans):  # noqa: F811
    """撮合遇到越格的任一档即整簿拒绝，只买第一档也一样。每个决策时刻各以一张限价合规的委托对照。"""
    kw = {"rows": BOTH, "edge": edge, "levels": levels, **kw}
    r, record = untraded(store, **kw)
    assert record["venue_coverage"] == {TICKER: [NORMAL[0], *spans, NORMAL[2]], OTHER: NORMAL}
    runs = [[a, b] for a, b, reason in spans if reason is None]
    got = joint_coverage(r, record, [TICKER, OTHER])
    assert valid_runs(r, record, [TICKER]) == {TICKER: runs} and got == {"decisions": 7, "joint": sum(b - a for a, b in runs), "runs": runs}
    require_sample(r, record, [OTHER])
    if runs:
        require_sample(r, record, [TICKER, OTHER], joint=True)
    else:
        with pytest.raises(Unverified, match=f"可用盘口：{TICKER}$"):
            require_sample(r, record, [TICKER])
    order = lambda i: replace(intent(), intent_id=f"i{i}", market=replace(intent().market, ticker=TICKER), count_e2=50, decided_at_ns=(i + 1) * 1000 * MS, valid_until_ns=(i + 2) * 1000 * MS)  # noqa: E731
    venues = []
    untraded(store, **kw, venues=venues, strategy=FixedIntents({(i + 1) * 1000 * MS: (order(i),) for i in (1, 2, 3)}, range(1000 * MS, 7001 * MS, 1000 * MS)))
    for a, b, reason in spans:
        for i in range(a, b):
            row = venues[0].record(f"i{i}")
            assert (row.cause == OFF and row.filled_e2 == 0) if reason else (row.cause is None and row.filled_e2 == 50), (i, row)


def test_可成交量被吃完不改变有效决策(store):  # noqa: F811
    order = replace(intent(), market=replace(intent().market, ticker=TICKER), limit_yes_e4=5600, count_e2=500, decided_at_ns=2000 * MS, valid_until_ns=3000 * MS)
    venues = []
    r, record = untraded(store, BOTH, venues=venues, strategy=FixedIntents({2000 * MS: (order,)}, range(1000 * MS, 7001 * MS, 1000 * MS)))
    assert venues[0].record("i1").filled_e2 == 500 and record["venue_coverage"][TICKER] == NORMAL


def test_询问撮合不影响回放结果(store, monkeypatch):  # noqa: F811
    order = replace(intent(), market=replace(intent().market, ticker=TICKER), decided_at_ns=2000 * MS, valid_until_ns=3000 * MS)
    run = lambda: untraded(store, BOTH, strategy=FixedIntents({2000 * MS: (order,)}, range(1000 * MS, 7001 * MS, 1000 * MS)))[0]  # noqa: E731
    asked = run()
    monkeypatch.setattr(SimVenue, "untradable", lambda *_: None)
    silent = run()
    assert (asked.trace_sha256, asked.manifest_sha256) == (silent.trace_sha256, silent.manifest_sha256) and any(t["type"] == "arrival" for t in asked.trace)


def test_询问撮合时出错须终止运行_不得当作策略放弃(store):  # noqa: F811
    class Broken(StubVenue):
        def untradable(self, ticker, at_ns):
            raise ValueError("撮合内部错误")

    with pytest.raises(ValueError, match="撮合内部错误"):
        through(store(tape()), [M1], venue=Broken())


def test_规则覆盖记录不完整时一律拒绝(store):  # noqa: F811
    r, record = untraded(store, {TICKER: {}, OTHER: {}})
    whole = [[0, 7, None]]
    for rows in ([[0, 6, None]], [[0, 8, None]], [[1, 7, None]], [[0, 3, None], [4, 7, None]], [], [[0, 7]], [[0, 7, ""]], [[0, 7, True]], [[False, 7, None]]):
        for check in (require_sample, joint_coverage, valid_runs):
            with pytest.raises(Unverified, match="覆盖记录"):
                check(r, resealed(record, venue_coverage={TICKER: rows, OTHER: whole}), [OTHER])
    with pytest.raises(Unverified, match="市场不一致"):
        require_sample(r, resealed(record, venue_coverage={OTHER: whole}), [OTHER])


def test_撤单成功时终态记在原委托名下_不算缺回报(store):  # noqa: F811
    books = store(recorded(lambda t: quiet_until(t, 8, 2)))
    config = ReplayConfig(ENV, 1000 * MS, 4000 * MS, 1000 * MS, LatencyModel(10 * MS, 40 * MS, 30 * MS), TiePolicy.ADVERSE_FIRST, 1, {}, {}, "test")
    order = replace(intent(tif="gtc"), valid_until_ns=4600 * MS)

    def go(plan, end):
        strategy, venue = Reading(plan, config.decision_times()), resting()
        return replay_from_books(config, books.root, sha(books), [CHAIN_TICKER], end * MS, SETTLED, {}, strategy, venue, LedgerAccount())

    cancelled = go({1000 * MS: (order,), 3000 * MS: (CancelRequested(ENV, "i1", "user"),)}, 4500)
    assert {t["report"]["request_id"] for t in cancelled[0].trace if t["type"] == "report"} == {"i1"}
    require_sample(*cancelled, [CHAIN_TICKER])
    with pytest.raises(Unverified, match="窗口之外"):  # 不撤单则挂到 4.6 秒，跨出窗口
        require_sample(*go({1000 * MS: (order,)}, 4500), [CHAIN_TICKER])
    require_sample(*go({1000 * MS: (order,)}, 4700), [CHAIN_TICKER])


def idle(books, markets, at=15 * S, end=25 * S):
    return replay_from_books(settings(at), books.root, sha(books), markets, end, [], {}, NeverTrade(), StubVenue(), StubAccount())


def test_没有可用盘口的目标市场不得当作没有交易收入样本(store):  # noqa: F811
    books = store(tape())
    for markets in (["SYN-NEVER"], [M1, "SYN-NEVER"]):
        r, record = idle(books, markets)
        assert record["policy_book"] == "same_store"  # 诊断照常可用
        with pytest.raises(Unverified, match="可用盘口：SYN-NEVER"):
            require_sample(r, record, markets)
    require_sample(r, record, [M1])
    r, record = idle(books, [M1], 5000 * S, 5010 * S)  # 该市场在别的时段有记录，此时早已失效
    assert record["windows"][0]["line_count"] > 0 and record["windows"][0]["usable"] == []
    with pytest.raises(Unverified, match="可用盘口"):
        require_sample(r, record, [M1])


def test_有可用盘口而不交易的基线可以收入样本(store):  # noqa: F811
    books = store(recorded(lambda t: quiet_until(t, 8, 2)))
    r, record = idle(books, [CHAIN_TICKER], 2 * S, 4 * S)  # 窗口内没有更新，盘口全由预热带来
    assert [(w["count"], w["usable"]) for w in record["windows"]] == [(1, [[2 * S, 4 * S]])]
    require_sample(r, record, [CHAIN_TICKER])


def test_多个目标都有可用盘口才可收入样本(store):  # noqa: F811
    t = Books().open(0)
    for seq, m in enumerate((M1, M2), 1):
        t.snap(1, seq, m)
    for seq, m in enumerate((M1, M2), 3):
        t.delta(30, seq, m)
    require_sample(*idle(store(t), [M1, M2]), [M1, M2])


def test_盘口只在各次决策之间或之后可用时不得收入样本(store):  # noqa: F811
    t = Books().open(0, markets=(M1,))
    t.snap(10, 1, M1)
    t.delta(30, 2, M1)
    books = store(t)
    ((since, until),) = books.window(M1, 5 * S, 20 * S)[0].usable
    assert 5 * S < since < until == 20 * S
    with pytest.raises(Unverified, match="可用盘口"):
        require_sample(*idle(books, [M1], 5 * S, 20 * S), [M1])
    with pytest.raises(Unverified, match="可用盘口"):
        require_sample(*idle(books, [M1], since - 1, 20 * S), [M1])
    require_sample(*idle(books, [M1], since, 20 * S), [M1])
    t = Books().open(0, markets=(M1,))
    t.snap(10, 1, M1)
    t.delta(11, 2, M1)
    t.delta(12, 4, M1)  # 断号，此后没有快照
    books = store(t)
    ((since, until),) = books.window(M1, 5 * S, 20 * S)[0].usable

    def every(step, start=5 * S):
        return replay_from_books(settings(start, end_ns=15 * S, step_ns=step), books.root, sha(books), [M1], 20 * S, [], {}, NeverTrade(), StubVenue(), StubAccount())

    require_sample(*every(S // 2), [M1])
    with pytest.raises(Unverified, match="可用盘口"):  # 决策在 5 秒与 13 秒，可用时段落在两者之间
        require_sample(*every(8 * S), [M1])
    with pytest.raises(Unverified, match="可用盘口"):  # 终点不含在内
        require_sample(*every(10 * S, until), [M1])


def test_可用时段与逐刻重放一致(store):  # noqa: F811
    seen = set()
    for seed in range(6):
        books = store(noisy(seed))
        whole = list(books.exchange_changes(M1, 0, 10**6 * S))
        edges = sorted({t + d for c in whole for t in (c.earliest_ns, c.settled_ns) for d in (-1, 0, 1)})

        def usable(at):  # 已确定生效的最后一条是簿，且没有失效可能已经发生
            i = max((i for i, c in enumerate(whole) if c.settled_ns <= at), default=None)
            return i is not None and whole[i].book is not None and all(c.book for c in whole[i:] if c.earliest_ns <= at)

        for start, end in random.Random(seed).sample([(a, b) for a in edges for b in edges if 0 < a < b], 40):
            got = books.window(M1, start, end)[0].usable
            assert all(start <= a < b <= end for a, b in got)
            for t in {start, *edges}:
                assert any(a <= t < b for a, b in got) == (start <= t < end and usable(t)), (seed, start, end, t)
            seen.add(min(len(got), 2))
    assert seen == {0, 1, 2}


def test_旧格式的清单与记录一律拒绝(store):  # noqa: F811
    books = store(tape())
    w, changes = taken(books, M1, 15 * S, 25 * S)
    old = digest([asdict(c) for c in changes])
    assert w.schema == "book-window/2" and w.changes_sha256 != old
    r, record = through(books, [M1])
    with pytest.raises(Unverified, match="格式"):
        verify_book_events(r.manifest, books, [replace(w, schema="book-window/1", changes_sha256=old)])
    for bad in ({"schema": "book-provenance/9"}, {"windows": [{**record["windows"][0], "schema": "book-window/1"}]}):
        stated = {k: v for k, v in {**record, **bad}.items() if k != "record_sha256"}
        with pytest.raises(Unverified, match="格式"):
            require_sample(r, stated | {"record_sha256": digest(stated)}, [M1])


def test_延迟压力下策略看不到的恢复不得当作可见的零交易(store):  # noqa: F811
    """10 秒恢复，唯一一次决策在 11 秒。交易所线此时已可用，行情延迟 2 秒的策略仍看不到任何快照。"""
    t = Books().open(0, markets=(M1,))
    t.snap(10, 1, M1)
    t.delta(30, 2, M1)
    books = store(t)

    def go(stress, **kw):
        return replay_from_books(settings(11 * S, latency=replace(LAG, feed_stress_ns=stress), **kw), books.root, sha(books), [M1], 20 * S, [], {}, NeverTrade(), StubVenue(), StubAccount())

    r, record = go(0)
    assert record["coverage"] == {M1: [[0, 1, True, None, None, None]]}
    require_sample(r, record, [M1])
    r, record = go(2 * S)
    ((_, _, usable, reason, _, _),) = record["coverage"][M1]
    assert usable and reason
    with pytest.raises(Unverified, match="又看得到未过期且获认证的可用盘口"):
        require_sample(r, record, [M1])
    r, record = go(2 * S, end_ns=15 * S, step_ns=S)  # 之后的决策看得到，可以收入；看不到的那次仍在分母里
    assert record["coverage"][M1] == [[0, 1, True, reason, reason, reason], [1, 4, True, None, None, None]]
    require_sample(r, record, [M1])


def test_逐次决策的覆盖与策略和撮合各自所见一致(store):  # noqa: F811
    kinds, doubts = set(), set()
    for seed in range(6):
        books, r = store(noisy(seed)), random.Random(seed)
        certificates = [x for x in books.table("certified_intervals") if x["market"] == M1]
        for _ in range(8):
            at, stress = r.randrange(0, 150 * S), r.choice([0, 1, S // 2, 5 * S])
            config = settings(at, end_ns=at + 60 * S, step_ns=r.choice([S // 2, 7 * S // 3]), latency=replace(LAG, feed_stress_ns=stress))
            limit, seen_by_policy = r.choice([None, 0, S, 4 * S, 10 * S]), []

            class Look(NeverTrade):
                def decide(self, clock, state, account, params):
                    seen_by_policy.append(state.as_of(("synthetic", "book", M1), max_age_ns=limit))
                    return super().decide(clock, state, account, params)

            _, record = replay_from_books(config, books.root, sha(books), [M1], at + 90 * S, [], {}, Look(), StubVenue(), StubAccount(), max_age_ns=limit)
            rows, times = record["coverage"][M1], config.decision_times()
            assert record["policy_ages_ns"] == [limit]
            assert [i for a, b, *_ in rows for i in range(a, b)] == list(range(len(times)))
            for a, b, usable, reason, unfit, doubt in rows:
                for i in range(a, b):
                    seen = books.as_of(("synthetic", "book", M1), times[i] - stress, max_age_ns=None)
                    assert reason == (None if seen.ok else ":".join(x for x in (seen.reason, seen.detail) if x))
                    got = seen_by_policy[i]
                    if got.ok:  # 认证所问的须是策略实际读到的那一路
                        spans = [x for x in certificates if x["lane"] == got.value.lane and x["start_ns"] <= times[i] - stress < x["end_ns"]]
                        assert (doubt is None) == (bool(spans) and spans[0]["state"] == "valid")
                    else:
                        assert doubt == unfit
                    assert (unfit is None) == got.ok and (got.ok or unfit.split(":")[0] == got.reason or got.reason == "stale" and limit < stress)  # 本就看不到的，保留看不到的原因
                    assert usable == any(x <= times[i] < y for x, y in record["windows"][0]["usable"])
                kinds.add((usable, reason is None, unfit is None))
                doubts.add(doubt if unfit is None else None)
    assert len(kinds) == 6 and {None, "invalid_book:snapshot_mismatch"} <= doubts


def test_没有新行情时跨过龄期上限一纳秒即不算策略可用(store):  # noqa: F811
    t = Books().open(0, markets=(M1,))
    t.snap(10, 1, M1)
    t.delta(60, 2, M1)
    books, ok, far = store(t), [True, None, None, None], [True, None, "stale", "stale"]

    def go(at, age, stress=0, **kw):
        return replay_from_books(settings(at, latency=replace(LAG, feed_stress_ns=stress), **kw), books.root, sha(books), [M1], 50 * S, [], {}, NeverTrade(), StubVenue(), StubAccount(), max_age_ns=age)

    r, record = go(15 * S, 5 * S, end_ns=15 * S + 2)  # 每纳秒决策一次：恰在上限时有效，多 1 纳秒过期，其间没有任何更新
    assert record["coverage"][M1] == [[0, 1, *ok], [1, 2, *far]] and record["max_age_ns"] == 5 * S
    require_sample(r, record, [M1])
    r, record = go(15 * S + 1, 5 * S)
    with pytest.raises(Unverified, match="未过期"):
        require_sample(r, record, [M1])
    require_sample(*go(15 * S + 1, None), [M1])
    assert go(15 * S, 5 * S, 2 * S)[1]["coverage"][M1] == [[0, 1, *ok]]  # 压力计入龄期，不放宽也不重复计算
    assert go(15 * S + 1, 5 * S, 2 * S)[1]["coverage"][M1] == [[0, 1, *far]]
    assert go(15 * S, 2 * S, 2 * S + 1)[1]["coverage"][M1] == [[0, 1, *far]]  # 延迟大于上限
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError, match="龄期"):
            go(15 * S, bad)


def test_两市场只交错可用时不算共同有效且仍留在分母(store):  # noqa: F811
    t = Books().open(0)
    t.snap(10, 1, M1)
    t.delta(18, 2, M1)
    t.delta(20, 4, M1)  # 断号：此前只有 M1 有快照，之后只有 M2
    t.snap(21, 5, M2)
    t.delta(40, 6, M2)
    books = store(t)
    r, record = replay_from_books(settings(5 * S + 1, end_ns=35 * S, step_ns=S), books.root, sha(books), [M1, M2], 38 * S, [], {}, NeverTrade(), StubVenue(), StubAccount())
    require_sample(r, record, [M1, M2])  # 各自都有过有效决策
    assert all(joint_coverage(r, record, [m])["joint"] > 5 for m in (M1, M2))
    assert joint_coverage(r, record, [M1, M2]) == {"decisions": 30, "joint": 0, "runs": []}
    with pytest.raises(Unverified, match="同时有效"):
        require_sample(r, record, [M1, M2], joint=True)
    require_sample(r, record, [M1], joint=True)
    assert valid_runs(r, record, [M1, M2]) == {m: joint_coverage(r, record, [m])["runs"] for m in (M1, M2)}  # 各算各的，不求交
    for bad in ([], [M1, "SYN-M3"]):
        for ask_ in (joint_coverage, valid_runs):
            with pytest.raises(Unverified):
                ask_(r, record, bad)


def resealed(record, **changes):
    """改动后重算记录摘要：摘要只防意外损坏，不能代替内容核对。"""
    stated = {k: v for k, v in {**record, **changes}.items() if k != "record_sha256"}
    return stated | {"record_sha256": digest(stated)}


def many(books, n):
    return replay_from_books(settings(15 * S, end_ns=15 * S + n), books.root, sha(books), [M1, M2], 25 * S, [], {}, NeverTrade(), StubVenue(), StubAccount())


def test_共同有效的各段与逐次判断一致(store):  # noqa: F811
    r, books = random.Random(3), store(tape())
    for n in range(1, 11):
        run_, record = many(books, n)
        for _ in range(20):
            flags = {m: [(r.random() < 0.8, r.choice([None, None, None, "stale"])) for _ in range(n)] for m in (M1, M2)}
            got = joint_coverage(run_, resealed(record, coverage={m: [[i, i + 1, u, None, x, x] for i, (u, x) in enumerate(f)] for m, f in flags.items()}), [M1, M2])
            want = [i for i in range(n) if all(f[i] == (True, None) for f in flags.values())]
            assert [i for a, b in got["runs"] for i in range(a, b)] == want
            assert (got["decisions"], got["joint"]) == (n, len(want)) and all(a[1] < b[0] for a, b in zip(got["runs"], got["runs"][1:], strict=False))


def test_覆盖记录不完整时一律拒绝而不虚增(store):  # noqa: F811
    run_, record = many(store(tape()), 3)
    ok, whole = [True, None, None, None], [[0, 3, True, None, None, None]]
    good = resealed(record, coverage={M1: whole, M2: [[0, 1, *ok], [1, 2, False, None, None, None], [2, 3, *ok]]})
    for targets in ([M1, M2], [M2, M1]):
        assert joint_coverage(run_, good, targets) == {"decisions": 3, "joint": 2, "runs": [[0, 1], [2, 3]]}
    for rows in ([[0, 1, *ok], [2, 3, *ok]], [[0, 2, *ok]], [[0, 4, *ok]], [[1, 3, *ok]], [[0, 2, *ok], [1, 3, *ok]], [], [[0, 0, *ok], [0, 3, *ok]],  # 缺段、截尾、超出、缺头、重叠、空、零长
                 [[0, 3, 1, None, None, None]], [[0, 3, True, None, None]], [[0, 3, True, "stale", None, "stale"]], [[0, 3, True, "stale", "stale", None]], [[0, 3, True, None, "stale", None]], [[0, 3, True, None, "", None]], [[False, 3, *ok]]):  # fmt: skip
        for a, b in ((rows, whole), (whole, rows)):
            bad = resealed(record, coverage={M1: a, M2: b})
            for targets in ([M1, M2], [M2, M1], [M1]):
                for check in (joint_coverage, valid_runs, require_sample):
                    with pytest.raises(Unverified, match="覆盖记录"):
                        check(run_, bad, targets)
    for changed in ({M1: whole}, {M1: whole, M2: whole, "SYN-M3": whole}):
        with pytest.raises(Unverified, match="不一致"):
            joint_coverage(run_, resealed(record, coverage=changed), [M1])
    with pytest.raises(Unverified, match="同源记录"):
        joint_coverage(run_, {**record, "coverage": {M1: whole, M2: whole}}, [M1])


def test_策略实际所用龄期上限与登记不一致时不得收入样本(store):  # noqa: F811
    t = Books().open(0, markets=(M1,))
    t.snap(10, 1, M1)
    t.delta(60, 2, M1)
    books = store(t)

    def go(used, registered, at=13 * S):  # 盘口此时已有 3 秒
        class Look(NeverTrade):
            def decide(self, clock, state, account, params):
                for age in used:
                    state.as_of(("synthetic", "book", M1), max_age_ns=age)
                return super().decide(clock, state, account, params)

        return replay_from_books(settings(at), books.root, sha(books), [M1], 50 * S, [], {}, Look(), StubVenue(), StubAccount(), max_age_ns=registered)

    for used, registered in (([1 * S], 5 * S), ([None], 5 * S), ([5 * S], None), ([5 * S, 1 * S], 5 * S)):
        r, record = go(used, registered)
        assert record["coverage"][M1][0][4] is None and record["policy_ages_ns"] == sorted(used, key=lambda x: x or 0)
        with pytest.raises(Unverified, match="龄期上限"):
            require_sample(r, record, [M1])
    for used, registered in (([5 * S], 5 * S), ([None], None), ([], 5 * S)):
        require_sample(*go(used, registered), [M1])


class Halting(LedgerAccount):
    """自 halt_ns 起自行撤掉未终结的委托；撤单先到而被拒时补撤。"""

    def __init__(self, halt_ns):
        super().__init__()
        self.halt_ns, self.open, self.tries, self.waiting, self.closed = halt_ns, False, 0, False, 0

    def on_intents(self, intents, now_ns):
        self.open = True
        return super().on_intents(intents, now_ns)

    def on_report(self, report, now_ns):
        super().on_report(report, now_ns)
        if report.kind in ("closed", "rejected"):
            self.open, self.closed = False, self.closed + 1
        if report.kind == "cancel_rejected":
            self.waiting = False

    def on_clock(self, now_ns):
        if now_ns < self.halt_ns or not self.open or self.waiting:
            return GateResult((), ())
        self.tries, self.waiting = self.tries + 1, True
        return GateResult((Submission(f"guard:i1:{self.tries}", (ENV, CHAIN_TICKER), CancelRequested(ENV, "i1", "halt")),), ())


def test_账户自行撤单经真实引擎运行后归到原委托且只释放一次(store):  # noqa: F811
    books = store(recorded(lambda t: quiet_until(t, 8, 2)))
    order, seen = replace(intent(tif="gtc"), valid_until_ns=4600 * MS), set()

    def go(seed, jitter, end, halt=2000):
        config = ReplayConfig(ENV, 1000 * MS, 4000 * MS, 1000 * MS, LatencyModel(10 * MS, 40 * MS, 30 * MS, jitter_ns=jitter * MS), TiePolicy.ADVERSE_FIRST, seed, {}, {}, "test")
        venue, account = resting(), Halting(halt * MS)
        strategy = Reading({1000 * MS: (order,)}, config.decision_times())
        out = replay_from_books(config, books.root, sha(books), [CHAIN_TICKER], end * MS, SETTLED, {}, strategy, venue, account)
        account.ledger.audit()
        assert account.closed == 1 and account.ledger.shard(0).reserved_e6 == 0
        return out, account, venue

    for seed in range(12):
        (r, record), account, venue = go(seed, 1500, 7500)
        assert sum(len(t["submissions"]) for t in r.trace if t["type"] == "guard") == account.tries
        require_sample(r, record, [CHAIN_TICKER])
        seen |= {t["report"]["kind"] for t in r.trace if t["type"] == "report"} | {("补撤", account.tries > 1), ("部分成交", venue.record("i1").filled_e2 > 0)}
    assert {"cancel_rejected", "closed", "fill", ("补撤", True), ("补撤", False), ("部分成交", True)} <= seen
    (r, record), *_ = go(1, 0, 4500, halt=9000)  # 没有及时停机，挂到 4.6 秒才到期
    with pytest.raises(Unverified, match="窗口之外"):
        require_sample(r, record, [CHAIN_TICKER])


@pytest.mark.parametrize("stress, seen_from", [(0, 15), (3 * S // 2, 17)])
def test_逐笔收全的证明也按扣除延迟后的时刻给出(store, stress, seen_from):  # noqa: F811
    """15 秒收到的成交才证明 11 至 14 秒没有漏收；压力 1.5 秒时要到 17 秒的决策才看得到。"""
    t = Books().open(0, markets=(M1,))
    t.snap(9, 1, M1)
    for n, at in enumerate((10, 11, 15), 1):
        t.trade(at, str(n), n)
    t.delta(30, 2, M1)
    books, got = store(t), {}

    class Reader(NeverTrade):
        def decide(self, clock, state, account, params):
            got[clock.now_ns // S] = state.trade_coverage(M1)
            return super().decide(clock, state, account, params)

    config = settings(14 * S, end_ns=20 * S, step_ns=S, latency=replace(LAG, feed_stress_ns=stress))
    r, _ = replay_from_books(config, books.root, sha(books), [M1], 25 * S, [], {}, Reader(), StubVenue(), StubAccount())
    assert "strategy_errors" not in r.stats and [at for at, a in got.items() if a.ok] == list(range(seen_from, 20))
    assert all((a.value.since_ns, a.value.proved_ns) == (11 * S, 14 * S) for a in got.values() if a.ok)
    assert got == {at: books.trade_coverage_as_of(M1, at * S - stress) for at in got}


@pytest.mark.parametrize("stress", [0, 3 * S // 2])
def test_可信入口不改变策略所见的逐笔盘口与意图(store, stress):  # noqa: F811
    t = Books().open(0, markets=(M1,))
    t.snap(10, 1, M1)
    t.trade(12, "早", 1)
    t.trade(14, "晚", 2)
    t.delta(30, 2, M1)
    books = store(t)

    class Reader(BuyAtSeenAsk):
        def decide(self, clock, state, account, params):
            looks.append((clock.now_ns // S, [[x.trade_id for x in state.trades(M1, **kw)] for kw in ({}, {"since_ns": None}, {"since_ns": 13 * S})]))
            return super().decide(clock, state, account, params)

    config = settings(12 * S, end_ns=17 * S, step_ns=S, latency=replace(LAG, feed_stress_ns=stress))
    out = []
    for entry in (True, False):
        looks, strategy, args = [], Reader(), (StubVenue(), StubAccount())
        if entry:
            r, record = replay_from_books(config, books.root, sha(books), [M1], 25 * S, [], {}, strategy, *args)
        else:
            r = replay(replace(config, inputs={"book": sha(books)}), events_of(books.window(M1, 12 * S, 25 * S)[1]), {"book": books}, strategy, *args)
        out.append((r.trace, r.manifest, r.stats, strategy.seen, looks))
    assert out[0] == out[1] and "strategy_errors" not in out[0][2] and any(t["type"] == "arrival" for t in out[0][0])
    first, second = (12, 14) if stress == 0 else (14, 16)  # 压力 1.5 秒时，14 秒的一笔到 16 秒才可见
    for now, (plain_, none, since) in looks:
        want = ["早"] * (now >= first) + ["晚"] * (now >= second)
        assert plain_ == none == want and since == [x for x in want if x == "晚"]
    require_sample(r, record, [M1])


def test_策略出错的运行不得当作没有交易收入样本(store):  # noqa: F811
    books = store(tape())

    class Broken(NeverTrade):
        def decide(self, clock, state, account, params):
            if clock.decision_index in bad:
                raise AttributeError("x")
            return super().decide(clock, state, account, params)

    for bad in ({0, 1, 2}, {1}, set()):
        r, record = replay_from_books(settings(15 * S, end_ns=15 * S + 3), books.root, sha(books), [M1], 25 * S, [], {}, Broken(), StubVenue(), StubAccount())
        assert record["coverage"][M1] == [[0, 3, True, None, None, None]] and record["policy_ages_ns"] == []
        if bad:
            with pytest.raises(Unverified, match="策略出错"):
                require_sample(r, record, [M1])
        else:
            require_sample(r, record, [M1])


def test_策略所见的一路事后被推翻时不因另一路获认证而收样(store):  # noqa: F811
    t = Books().open(0, "c1", sub="a").open(0, "c2", sub="b")
    for conn, levels in (("c1", {"yes": [["0.4000", "7.00"]]}), ("c2", {"yes": [["0.4000", "1.00"]]})):
        t.snap(1, 1, conn=conn, levels=levels)
    for conn in ("c1", "c2"):  # c1 此前的簿被自己的新快照推翻，事后才知道
        t.snap(20, 2, conn=conn, levels={"yes": [["0.4000", "1.00"]]})
    for conn in ("c1", "c2"):
        t.delta(40, 3, conn=conn)
    books = store(t)

    def go(at):
        return replay_from_books(settings(at), books.root, sha(books), [M1], 30 * S, [], {}, NeverTrade(), StubVenue(), StubAccount())

    r, record = go(10 * S)
    assert books.as_of(("synthetic", "book", M1), 10 * S, max_age_ns=None).ok  # 策略当时看得到，原样保留
    assert record["coverage"][M1] == [[0, 1, True, None, None, "invalid_book:snapshot_mismatch"]]
    assert joint_coverage(r, record, [M1])["joint"] == 0
    with pytest.raises(Unverified, match="获认证"):
        require_sample(r, record, [M1])
    require_sample(*go(25 * S), [M1])


@pytest.mark.parametrize("fault", ["received_late", "receive_paused", "receive_stalled", "write_backlog_open"])
def test_收到不及时的时段策略照常看到但不计入有效决策(store, fault):  # noqa: F811
    books = store(None, rows=in_order(faulty(fault)))
    cfg = settings(11 * S, end_ns=26 * S, step_ns=5 * S)  # 决策在 11、16、21 秒，没有及时收到的是 12 至 20 秒
    r, record = replay_from_books(cfg, books.root, sha(books), [M1], 30 * S, [], {}, NeverTrade(), StubVenue(), StubAccount())
    rows = record["coverage"][M1]
    assert all(row[2:5] == [True, None, None] for row in rows) and f"invalid_book:{fault}" in [row[5] for row in rows]
    assert valid_runs(r, record, [M1]) == {M1: [[0, 1]] if fault == "write_backlog_open" else [[0, 1], [2, 3]]}


def test_构建规则或输入证据与登记不符时不得收入样本(store):  # noqa: F811
    from test_quality import two_setbacks

    books = store(None, rows=two_setbacks())
    r, record = replay_from_books(settings(23 * S), books.root, sha(books), [M1], 40 * S, [], {}, NeverTrade(), StubVenue(), StubAccount())
    require_sample(r, record, [M1])  # 两次回拨之间的 23 秒仍可收入
    assert (record["builder_sha256"], record["evidence_sha256"]) == (BUILDER_SHA256, EVIDENCE)
    for told in ("f" * 64, None, ""):
        with pytest.raises(Unverified, match="证据"):
            require_sample(r, record, [M1], evidence_sha256=told)
    unnamed = resealed(record, evidence_sha256=None)  # 合成库没有给出输入证据时，登记为空也不能收入
    with pytest.raises(Unverified, match="证据"):
        require_sample(r, unnamed, [M1], evidence_sha256=None)
    with pytest.raises(TypeError):
        strict_sample(r, record, [M1])
    for check in (require_sample, joint_coverage, valid_runs):  # 以前的代码做出的记录，即使摘要自洽
        with pytest.raises(Unverified, match="构建规则"):
            check(r, resealed(record, builder_sha256="0" * 64), [M1])
    restated(books.root, builder_sha256="0" * 64)
    with pytest.raises(StoreInvalid, match="原始段重建"):
        replay_from_books(settings(23 * S), books.root, sha(books), [M1], 40 * S, [], {}, NeverTrade(), StubVenue(), StubAccount())


@pytest.mark.parametrize("stress", [0, S])
@pytest.mark.parametrize("bad", [{"c1"}, {"c2"}, {"c1", "c2"}, set()], ids=["先一路被推翻", "后一路被推翻", "都被推翻", "都获认证"])
def test_g2_125_01_certification_follows_the_lane_the_strategy_read_under_the_age_limit(store, bad, stress):  # noqa: F811
    """先一路证明到 10 秒，后一路到 12 秒。上限 6 秒时，16 秒恰读先一路，再过 1 纳秒即改读后一路，其间没有任何更新。"""
    t, old, new = Books().open(0, "c1", sub="a").open(0, "c2", sub="b"), {"yes": [["0.4000", "7.00"]]}, {"yes": [["0.4000", "1.00"]]}
    for at, conn in ((10, "c1"), (12, "c2")):
        t.snap(at, 1, conn=conn, levels=old)
    for conn in ("c1", "c2"):
        t.snap(20, 2, conn=conn, levels=new if conn in bad else old)
    for conn in ("c1", "c2"):
        t.delta(40, 3, conn=conn)
    books, seen = store(t), []

    class Look(NeverTrade):
        def decide(self, clock, state, account, params):
            seen.append(state.as_of(("synthetic", "book", M1), max_age_ns=6 * S).value.lane)
            return super().decide(clock, state, account, params)

    def go(at, n):
        cfg = settings(at, end_ns=at + n, latency=replace(LAG, feed_stress_ns=stress))
        return replay_from_books(cfg, books.root, sha(books), [M1], 30 * S, [], {}, Look(), StubVenue(), StubAccount(), max_age_ns=6 * S)

    r, record = go(16 * S, 2)
    first, second = seen
    assert first != second
    good = [conn not in bad for conn in ("c1", "c2")]
    rows = [row for a, b, *row in record["coverage"][M1] for _ in range(a, b)]
    assert [row[1:3] for row in rows] == [[None, None]] * 2 and [row[3] is None for row in rows] == good
    assert [i for a, b in valid_runs(r, record, [M1])[M1] for i in range(a, b)] == [i for i in (0, 1) if good[i]]
    for i, at in enumerate((16 * S, 16 * S + 1)):  # 只有这一次决策
        r, record = go(at, 1)
        if len(bad) < 2:
            assert record["coverage"][M1][0][2]  # 撮合照常可用
        if good[i]:
            require_sample(r, record, [M1])
            continue
        assert valid_runs(r, record, [M1]) == {M1: []} and joint_coverage(r, record, [M1])["joint"] == 0
        with pytest.raises(Unverified, match="获认证" if len(bad) < 2 else None):
            require_sample(r, record, [M1])


def test_certification_matches_the_lane_read_when_two_lanes_fall_silent_at_random(store):  # noqa: F811
    """两路各自随机静默、各自随机被后续快照推翻。逐次核对：记录的认证须等于引擎实际交给策略的那一路的认证。"""
    combos = set()
    for seed in range(12):
        r, t, seqs = random.Random(seed), Books(), {}
        for conn, sub in (("c1", "a"), ("c2", "b")):
            t.open(0, conn, sub=sub, markets=(M1,))
            t.snap(0, 1, conn=conn)
            seqs[conn] = 1
        for at in range(1, 80):
            for conn in seqs:
                if r.random() < 0.2:
                    seqs[conn] += 1
                    t.snap(at, seqs[conn], conn=conn, levels={"yes": [["0.4000", r.choice(["1.00", "1.00", "2.00"])]]})
        books, stress, limit, reads = store(t), r.choice([0, S, 3 * S]), r.choice([4, 6, 9]) * S, []
        spans = [x for x in books.table("certified_intervals") if x["market"] == M1]

        class Look(NeverTrade):
            def decide(self, clock, state, account, params):
                reads.append((clock.now_ns - stress, state.as_of(("synthetic", "book", M1), max_age_ns=limit)))
                return super().decide(clock, state, account, params)

        config = settings(5 * S, end_ns=70 * S, step_ns=S // 2, latency=replace(LAG, feed_stress_ns=stress))
        result, record = replay_from_books(config, books.root, sha(books), [M1], 75 * S, [], {}, Look(), StubVenue(), StubAccount(), max_age_ns=limit)
        rows = [row for a, b, *row in record["coverage"][M1] for _ in range(a, b)]
        certified = lambda lane, at: any(x["lane"] == lane and x["state"] == "valid" and x["start_ns"] <= at < x["end_ns"] for x in spans)  # noqa: E731
        for (known, got), (_, _, unfit, doubt) in zip(reads, rows, strict=True):
            assert (unfit is None, doubt is None) == (got.ok, got.ok and certified(got.value.lane, known))
            if got.ok:
                older = books.as_of(("synthetic", "book", M1), known, max_age_ns=None).value.lane
                combos.add((got.value.lane == older, certified(older, known), certified(got.value.lane, known)))
        good = [i for i, (usable, _, _, doubt) in enumerate(rows) if usable and doubt is None]
        assert [i for a, b in valid_runs(result, record, [M1])[M1] for i in range(a, b)] == good
    assert {(False, True, False), (False, False, True), (False, True, True)} < combos  # 改读后一路时，两个方向与都获认证的都遇到过


@pytest.mark.parametrize("how, ok", [("read", True), ("never", False), ("other market", False), ("expired", False), ("earlier decision", False), ("kept view", False), ("swallowed", False)])
def test_an_order_must_come_from_a_decision_that_read_that_book(store, how, ok):  # noqa: F811
    """逐次决策的覆盖按“策略读了盘口”推出。没有读就下单，依据来自别处，覆盖再高也说明不了它。"""
    books, at, kept = store(tape()), 15 * S, []

    class Policy(NeverTrade):
        def decide(self, clock, state, account, params):
            look = lambda view=state, market=M1, age=None: view.as_of((ENV, "book", market), max_age_ns=age)  # noqa: E731
            kept.append(state)
            last = clock.decision_index == 1
            if how == "read" or how == "earlier decision" and not last:
                look()
            elif how == "other market":
                look(market=M2)
            elif how == "expired":
                assert look(age=0).reason == "stale"
            elif how == "kept view" and last:
                with pytest.raises(RuntimeError, match="已结束"):
                    look(kept[0])
            elif how == "swallowed":
                with pytest.raises(ValueError):
                    state.as_of(("prod", "book", M1), max_age_ns=None)
            return Decision.submit(buy(ticker=M1, count=100)) if last else Decision.abstain("wait")

    age = 0 if how == "expired" else None
    r, record = replay_from_books(settings(at, end_ns=at + 2), books.root, sha(books), [M1, M2], 25 * S, [], {}, Policy(), StubVenue(), StubAccount())
    assert record["policy_reads"] == {"read": {M1: [[0, 2]]}, "earlier decision": {M1: [[0, 1]]}}.get(how, {})
    if age is not None:
        record = resealed(record, policy_ages_ns=[None])  # 另有用例核对龄期，这里只看读取
    if ok:
        return require_sample(r, record, [M1])
    with pytest.raises(Unverified, match="第 1 次决策.*没有读到"):
        require_sample(r, record, [M1])


def test_a_malformed_read_record_is_refused(store):  # noqa: F811
    r, record = many(store(tape()), 3)
    valid_runs(r, resealed(record, policy_reads={M1: [[0, 1], [2, 3]]}), [M1])
    for runs in ([[0, 4]], [[1, 1]], [[-1, 2]], [[0, 2], [1, 3]], [[2, 3], [0, 1]], [[0]], [[0, True]], [[0.0, 1]]):
        with pytest.raises(Unverified, match="读取记录"):
            valid_runs(r, resealed(record, policy_reads={M1: runs}), [M1])
        with pytest.raises(Unverified, match="读取记录"):
            valid_runs(r, resealed(record, policy_trades={M1: [[*x, None, True] for x in runs]}), [M1])
    for asked in (("1", True), (1.0, True), (True, True), (1, None), (1, 1), (None, False), (1,)):
        with pytest.raises(Unverified, match="读取记录"):
            valid_runs(r, resealed(record, policy_trades={M1: [[0, 1, *asked]]}), [M1])


def asking(store, plan, at=41 * S, stress=0, late=()):  # noqa: F811
    """10 秒开始连续，20、30、40 秒各有一笔成交。plan 为各次决策（每秒一次）依次的回看时长，空表示不给下限。"""
    t = Books().open(10, markets=(M1,))
    t.snap(10, 1, M1)
    for n, when in enumerate((20, 30, 40), 2):
        t.trade(when, f"t{n}", n)
    for n, (seen, happened) in enumerate(late, 5):
        t.trade(seen, f"t{n}", n, ts_ms=happened * 1000)
    books = store(t)

    class Look(NeverTrade):
        def decide(self, clock, state, account, params):
            for back in plan[clock.decision_index]:
                state.trades(M1, since_ns=None if back is None else clock.now_ns - back)
            return super().decide(clock, state, account, params)

    r, record = replay_from_books(settings(at, end_ns=at + len(plan) * S, step_ns=S, latency=replace(LAG, feed_stress_ns=stress)), books.root, sha(books), [M1], 90 * S, [], {}, Look(), StubVenue(), StubAccount())
    return record["policy_trades"].get(M1, []), {k.removeprefix("trade_reads:"): v for k, v in trade_reads(r, record, books).items()}, [books.trade_coverage_as_of(M1, at + i * S - stress) for i in range(len(plan))]


def test_trade_reads_are_proven_only_where_the_tape_was_continuous(store):  # noqa: F811
    rows, got, proofs = asking(store, [[], [None], [5 * S, None, 2 * S], [2 * S, 5 * S], [5 * S], [40 * S]])
    assert rows == [[1, 2, None, True], [2, 3, 5 * S, True], [3, 5, 5 * S, False], [5, 6, 40 * S, False]]
    (end,) = {p.value.proved_ns for p in proofs}
    assert end == 39 * S  # 证明比最后一笔成交早一秒。43 秒回看五秒与它相交，44、45 秒的不相交；最后一次回看早于证明的起点
    assert got == {"trade_reads": 5, "history": 5, "unbounded": 2, "bounded": 4, "proven": 1, "tail_max_ns": 46 * S - end}
    _, got, _ = asking(store, [[], [None], [5 * S], [5 * S], [5 * S], [40 * S]], stress=40 * S)
    assert (got["history"], got["proven"]) == (0, 0)  # 延迟压力下当时还没有证明


@pytest.mark.parametrize("asked", [[40 * S], [40 * S, None], [None, 40 * S], [None, 1 * S, 40 * S, None]])
def test_asking_again_never_hides_an_unproven_window(store, asked):  # noqa: F811
    """G5-EVAL-201-01：同一次决策另查一次不给下限的，不能把已有的缺口记成有证明。"""
    _, got, _ = asking(store, [asked], at=46 * S)
    assert (got["trade_reads"], got["bounded"], got["proven"], got["unbounded"]) == (1, 1, 0, int(None in asked))


def test_history_alone_proves_no_window(store):  # noqa: F811
    assert asking(store, [[None]], at=46 * S)[1] == {"trade_reads": 1, "history": 1, "unbounded": 1, "bounded": 0, "proven": 0, "tail_max_ns": 0}
    _, got, _ = asking(store, [[S]], at=46 * S)  # 证明止于 40 秒附近，所查的最近一秒一点没有盖住，不能当作没有成交
    assert (got["history"], got["proven"], got["tail_max_ns"]) == (1, 0, S)
    _, got, (proof,) = asking(store, [[3 * S]], at=46 * S, late=[(44, 33)])  # 窗口里看得到一笔晚到的旧成交，它证明不了最近三秒
    assert proof.value.proved_ns < 43 * S and (got["history"], got["proven"], got["tail_max_ns"]) == (1, 0, 3 * S)
    _, got, _ = asking(store, [[3 * S]], at=46 * S, stress=5 * S)  # 当时只看得到 41 秒以前，所查的时段全在其后
    assert (got["history"], got["proven"], got["tail_max_ns"]) == (1, 0, 0)


@pytest.mark.parametrize("swallow", [False, True])
@pytest.mark.parametrize("query", [
    lambda s: s.trades(M1), lambda s: s.trades("none"), lambda s: s.trades(M1, since_ns=0), lambda s: s.trade_coverage(M1), lambda s: s.as_of((ENV, "book", M1), max_age_ns=None),
])  # fmt: skip
def test_a_view_cannot_be_used_after_its_decision(store, query, swallow):  # noqa: F811
    """G5-EVAL-201-02：沿用以前决策的视图查到的逐笔没有记录，会从分母里消失。"""
    kept, got = [], []

    class Keep(NeverTrade):
        def decide(self, clock, state, account, params):
            query(state)  # 当次照常可查
            kept.append((state, state.trade_coverage))
            if clock.decision_index:
                for late in (lambda: query(kept[0][0]), lambda: kept[0][1](M1)):  # 连同事先取出的方法
                    try:
                        got.append(late())
                    except RuntimeError as e:
                        assert "已结束" in str(e)
                        if not swallow:
                            raise
            return super().decide(clock, state, account, params)

    r, record = replay_from_books(settings(15 * S, end_ns=15 * S + 2), (books := store(tape())).root, sha(books), [M1], 25 * S, [], {}, Keep(), StubVenue(), StubAccount())
    assert not got
    if swallow:
        return require_sample(r, record, [M1])
    with pytest.raises(Unverified, match="策略出错"):
        require_sample(r, record, [M1])
