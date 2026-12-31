"""回放输入的来源核验。全部为合成数据；底层记录由 test_book 的夹具生成。"""

import random
from dataclasses import replace

import pytest
from replay_stubs import StubAccount, StubVenue, buy
from test_book import M1, M2, S, Books, noisy, store  # noqa: F401

from kqr.book.store import StoreInvalid
from kqr.core.canonical import digest
from kqr.core.visibility import FactTable
from kqr.replay.api import Decision, Event, Kind, LatencyModel, TiePolicy, Tier
from kqr.replay.baselines import FixedIntents
from kqr.replay.engine import ReplayConfig, replay
from kqr.replay.provenance import Unverified, replay_from_books, verify_book_events
from kqr.replay.timeline import book_events

LAG = LatencyModel(compute_ns=S // 100, send_ns=S // 100, report_ns=0, jitter_ns=0)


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


def events_of(changes, market=M1):
    return list(book_events(("synthetic", market), changes))


def run(books, events, at, policy=TiePolicy.ADVERSE_FIRST, latency=LAG, sha=None):
    config = ReplayConfig(environment="synthetic", start_ns=at, end_ns=at + 1, step_ns=1, latency=latency, tie_policy=policy, seed=7, params={},
                          inputs={"book": sha or books.manifest["books_sha256"]}, code_version="test")  # fmt: skip
    return replay(config, events, {"book": books}, FixedIntents({at: (buy(ticker=M1, count=5000),)}, [at]), StubVenue(), StubAccount())


def test_自带预热的窗口经核验得到可存档的记录(store):  # noqa: F811
    books = store(tape())
    w, changes = books.window(M1, 15 * S, 25 * S)
    assert (w.first_seq, w.count, changes[0].book is not None) == (changes[0].seq, len(changes), True) and w.line_count > w.count
    events = [*events_of(changes), Event("life", 1, Kind.RESULT, ("synthetic", M1), 24 * S, 1, 24 * S, Tier.V1, "r", {"yes_value_e4": 0})]
    r = run(books, events, 15 * S)
    record = verify_book_events(r.manifest, books, [w])
    assert record["replay_manifest_sha256"] == r.manifest_sha256 and record["unverified_streams"] == ["life"]  # 结算事件不在核验范围内
    assert record["policy_book"] == "unverified"  # 事后无从得知策略实际读了哪一份


@pytest.mark.parametrize("damage", ["earliest", "settled", "depth", "missing_warmup", "missing_last", "swapped", "foreign", "duplicate_market"])
def test_篡改乱序与缺预热一律不通过(store, damage):  # noqa: F811
    books = store(tape())
    w, changes = books.window(M1, 15 * S, 25 * S)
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
    w, changes = books.window(M1, 15 * S, 25 * S)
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
        w, changes = books.window(M1, at, at + 1)
        assert changes == tuple(whole[w.first_seq : w.first_seq + w.count])
        a, b = (run(books, events_of(x), at, policy, zero) for x in (whole, changes))
        assert a.trace == b.trace
        verify_book_events(b.manifest, books, [w])


def test_没有记录的市场给出空窗口_核验时视同没有该来源(store):  # noqa: F811
    books = store(tape())
    w, changes = books.window("SYN-NEVER", 0, S)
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
    w, changes = a.window(M1, at, end)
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
