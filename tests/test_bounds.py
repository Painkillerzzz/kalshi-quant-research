"""同源事件的时刻范围：与按定义逐条重算的结果一致；截取任意一段回放与全段一致。时间单位为纳秒。"""

import random
from collections import Counter
from dataclasses import replace

import pytest
from replay_stubs import ENV, MARKET, StubAccount, StubVenue, book, buy

from kqr.core.bounds import Seen, bounds
from kqr.core.visibility import FactTable
from kqr.replay.api import Event, Kind, LatencyModel, TiePolicy, Tier
from kqr.replay.baselines import FixedIntents
from kqr.replay.engine import ReplayConfig, replay
from kqr.replay.timeline import by_stream, exchange_line


def by_definition(rows):
    """另一种写法：不带状态，每条都回看与前瞻整个序列。"""
    at = lambda r: r.available_at_ns if r.at_ns is None else r.at_ns  # noqa: E731
    end = lambda r: at(r) + (1 if r.at_ns is None else r.precision_ns)  # noqa: E731
    out = []
    for i, r in enumerate(rows):
        states = [x for x in rows[:i] if x.effect]
        standing = bool(states) and states[-1].effect == "book"
        gap = states[-1] if states and states[-1].effect == "invalid" else None
        before = max((e for e, _ in out), default=None)
        if standing and r.at_ns is None:
            low = before
        elif r.at_ns is None:
            low = min(map(at, rows[i:]))
            if gap and (gap.available_at_ns is None or low < gap.available_at_ns):
                low = r.available_at_ns
        elif gap and end(r) <= before and r.available_at_ns is not None:
            low = r.available_at_ns
        else:
            low = r.at_ns
        low = low if before is None else max(low, before)
        out.append((low, max([low + 1, min(map(end, rows[i:]))] + [s for _, s in out])))
    return out


def noisy(r):
    """含无来源时间、来源倒退、不同精度、连续失效、发现时刻未知。"""
    events, seen = [], 10
    for i in range(r.randint(2, 9)):
        seen += r.randint(0, 25)
        kind = r.choice([Kind.BOOK, Kind.BOOK, Kind.BOOK_INVALID])
        at = None if kind is Kind.BOOK and r.random() < 0.4 else max(0, seen - r.choice([0, 1, 5, 20, 60]))
        unknown = at is not None and r.random() < 0.15
        events.append(Event("ws", i, kind, MARKET, at, r.choice([1, 1, 10, 30]), None if unknown else seen, Tier.V3 if unknown else Tier.V1, f"e{i}",
                            book((5000, 10 * (i + 1))) if kind is Kind.BOOK else None))  # fmt: skip
    return events


def inferred(events):
    return bounds(Seen(e.exchange_at_ns, e.exchange_precision_ns, e.available_at_ns, "book" if e.kind is Kind.BOOK else "invalid") for e in events)


def dated(events):
    return [replace(e, earliest_ns=a, settled_ns=b) for e, (a, b) in zip(events, inferred(events), strict=True)]


def line(events):
    return [(p.event.source_seq, p.earliest_ns, p.settled_ns) for p in exchange_line(by_stream(events), False, Counter())]


def outcome(events, at, policy):
    """一张 at 时刻到达的买单：到达时的簿、各插入位置的取舍与成交。"""
    config = ReplayConfig(environment=ENV, start_ns=at, end_ns=at + 1, step_ns=1, latency=LatencyModel(0, 0, 0), tie_policy=policy, seed=7, params={},
                          inputs={"book": "0" * 64}, code_version="test")  # fmt: skip
    r = replay(config, events, {"book": FactTable(())}, FixedIntents({at: (buy(count=1000),)}, [at]), StubVenue(), StubAccount())
    return [x for x in r.trace if x["type"] in ("arrival", "report")]


def test_范围与按定义重算一致且不随次序减小():
    r = random.Random(1)
    for _ in range(3000):
        events = noisy(r)
        rows = [Seen(e.exchange_at_ns, e.exchange_precision_ns, e.available_at_ns, "book" if e.kind is Kind.BOOK else "invalid") for e in events]
        got = bounds(rows)
        assert got == by_definition(rows)
        assert all(a < b for a, b in got) and got == sorted(got) and [b for _, b in got] == sorted(b for _, b in got)
        assert line(events) == line(dated(events))


@pytest.mark.parametrize("policy", TiePolicy)
def test_断档的生效不因恢复事件在窗外而推迟(policy):
    """断档来源时刻 100、精度 100；恢复的来源时间倒退到 90，收到于 300。全段中断档于 101 生效，截止 200 的窗口须相同。"""
    events = dated([Event("ws", 0, Kind.BOOK, MARKET, 10, 1, 10, Tier.V1, "a", book((5000, 100))),
                    Event("ws", 1, Kind.BOOK_INVALID, MARKET, 100, 100, 250, Tier.V1, "b"),
                    Event("ws", 2, Kind.BOOK, MARKET, 90, 1, 300, Tier.V1, "c", book((5000, 70)))])  # fmt: skip
    assert [(e.earliest_ns, e.settled_ns) for e in events] == [(10, 11), (100, 101), (300, 301)]
    window = [e for e in events if e.earliest_ns < 200]
    assert len(window) == 2
    for at in (99, 100, 101, 150, 199):
        assert outcome(window, at, policy) == outcome(events, at, policy)
    assert outcome(window, 150, policy)[-1]["report"]["body"]["count_e2"] == 0
    assert inferred([replace(e, earliest_ns=None, settled_ns=None) for e in window])[1] == (100, 200)  # 截取后自行推断会推迟


@pytest.mark.parametrize("policy", TiePolicy)
def test_任意截取一段回放与全段逐单一致(policy):
    r, inside = random.Random(2), 0
    for _ in range(60):  # 每单完整跑一次引擎，较慢；本地曾以 250 组跑通
        events = dated(noisy(r))
        points = sorted({x + d for e in events for x in (e.earliest_ns, e.settled_ns) for d in (-1, 0, 1) if x + d >= 0})
        end = r.choice(points)
        head = [e for e in events if e.earliest_ns < end]
        for at in r.sample(points, min(4, len(points))):
            if at < end:
                assert outcome(head, at, policy) == outcome(events, at, policy)
        # 从缺口内开始：窗外各条都已生效且最后一条是失效，起点没有盘口，不需要预热
        starts = [t for t in points if (gone := [e for e in events if e.earliest_ns < t]) and gone[-1].kind is Kind.BOOK_INVALID and gone[-1].settled_ns <= t]
        for start in r.sample(starts, min(2, len(starts))):
            tail = [e for e in events if e.earliest_ns >= start]
            assert line(tail) == [x for x in line(events) if x[1] >= start]
            for at in [t for t in points if t >= start][:4]:
                inside += 1
                whole, part = outcome(events, at, policy), outcome(tail, at, policy)
                for x in (whole, part):  # 窗外的失效只留下“无簿”这一结果，它的证据标识与原因需预热才有
                    if (x[0]["arrival_quote"] or {}).get("yes_bid_e4") is None:
                        x[0]["arrival_quote"] = None
                assert whole == part
    assert inside > 40


def test_时刻范围须成对且同源一致给出():
    a, b = dated([Event("ws", i, Kind.BOOK, MARKET, 10 + i, 1, 20, Tier.V1, f"e{i}", book((5000, 1))) for i in range(2)])
    for bad in ({"settled_ns": None}, {"earliest_ns": None}, {"settled_ns": a.earliest_ns}, {"settled_ns": 12.0}):
        with pytest.raises((ValueError, TypeError)):
            replace(a, **bad)
    with pytest.raises(ValueError, match="部分"):
        line([a, replace(b, earliest_ns=None, settled_ns=None)])
    with pytest.raises(ValueError, match="次序"):
        line([a, replace(b, earliest_ns=5, settled_ns=6)])
