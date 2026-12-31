"""回放输入的来源核验。全部为合成数据；底层记录由 test_book 的夹具生成。"""

import random
from dataclasses import replace

import pytest
from replay_stubs import StubAccount, StubVenue, buy
from test_book import M1, M2, S, Books, noisy, store  # noqa: F401

from kqr.replay.api import Event, Kind, LatencyModel, TiePolicy, Tier
from kqr.replay.baselines import FixedIntents
from kqr.replay.engine import ReplayConfig, replay
from kqr.replay.provenance import Unverified, verify_book_inputs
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
    record = verify_book_inputs(r.manifest, events, books, [w])
    assert record["replay_manifest_sha256"] == r.manifest_sha256 and record["unverified_streams"] == ["life"]  # 结算事件不在核验范围内
    assert record == verify_book_inputs(r.manifest, reversed(events), books, [w])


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
        verify_book_inputs(run(books, events, 15 * S).manifest, events, books, windows)


def test_清单本身被改或窗口不够长也不通过(store):  # noqa: F811
    books = store(tape())
    w, changes = books.window(M1, 15 * S, 25 * S)
    events = events_of(changes)
    r = run(books, events, 15 * S)
    for bad in (replace(w, start_ns=2 * S), replace(w, count=1), replace(w, line_sha256="0" * 64), replace(w, first_seq=0), replace(w, books_sha256="0" * 64)):
        with pytest.raises(Unverified):
            verify_book_inputs(r.manifest, events, books, [bad])
    with pytest.raises(Unverified, match="摘要"):
        verify_book_inputs(r.manifest, events[1:], books, [w])
    with pytest.raises(Unverified, match="策略所见"):
        verify_book_inputs(run(books, events, 15 * S, sha="0" * 64).manifest, events, books, [w])
    for at, latency in ((14 * S, LAG), (15 * S, replace(LAG, send_ns=10 * S))):  # 决策早于窗口；请求到达晚于窗口
        with pytest.raises(Unverified, match="没有盖住"):
            verify_book_inputs(run(books, events, at, latency=latency).manifest, events, books, [w])
    with pytest.raises(ValueError):
        books.window(M1, 5 * S, 5 * S)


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
        verify_book_inputs(b.manifest, events_of(changes), books, [w])


def test_没有记录的市场给出空窗口(store):  # noqa: F811
    w, changes = store(tape()).window("SYN-NEVER", 0, S)
    assert changes == () and (w.first_seq, w.count, w.line_count) == (0, 0, 0)
