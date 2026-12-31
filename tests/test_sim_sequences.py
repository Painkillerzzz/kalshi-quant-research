"""同一时刻的撤单、到期、盘口变化与多档部分成交按任意次序到达时的不变量。全部为合成数据。

以固定次序逐一送入模拟交易所，用独立写成的核对器检查，不复用撮合代码计算期望。
"""

import copy
from collections import Counter
from itertools import permutations

import pytest
from test_sim_venue import book, cancel, event, order, venue

from kqr.ledger.types import Fill, OrderClosed
from kqr.replay.api import Event, Kind
from kqr.sim.taker import FillModel

AT = 100
OPENING = ((4600, 150), (4500, 200)), ((5400, 200), (5500, 100), (5600, 300))
SWEEP = order("sweep", limit=5600, count=450)
OTHER = order("other", limit=5500, count=250, tif="fok")
NO_SIDE = order("no", side="no", limit=4500, count=300)
REST = order("rest", limit=5300, count=80, tif="gtc", until=AT - 1)  # 到 AT 时已到期
LIVE = order("live", limit=5200, count=60, tif="gtc")
STEPS = {
    "sweep": SWEEP,
    "other": OTHER,
    "no": NO_SIDE,
    "cancel_expired": cancel("rest", "c-rest"),
    "cancel_live": cancel("live", "c-live"),
    "shrink": book(AT, ((4600, 150),), ((5400, 50), (5500, 100), (5600, 300))),
}


def value(fills, side):
    """独立复算试算的分数：做多 YES 成本取负，做多 NO 时 YES 轴价格越高越有利。"""
    total = sum(f.yes_price_e4 * f.count_e2 for f in fills)
    return sum(f.count_e2 for f in fills), -total if side == "yes" else total


def run(names, model, tail=()):
    v = venue(gtc="rest", model=model)
    v.on_event(book(1, *OPENING), 1)
    v.on_submission(REST, 2)
    v.on_submission(LIVE, 3)
    reports, public, used = [], {"yes": dict(OPENING[1]), "no": dict(OPENING[0])}, Counter()
    for name in (*names, *tail):
        if name == "time":
            reports += v.on_time(AT)
            assert v.on_time(AT) == () and (v.next_deadline_ns() or AT + 1) > AT
            continue
        step = STEPS[name]
        if isinstance(step, Event):
            reports += v.on_event(step, AT)
            public = {"yes": dict(step.payload.asks), "no": dict(step.payload.bids)}
            used = Counter({k: min(n, public[k[0]].get(k[1], 0)) for k, n in used.items()})
            continue
        fresh = hasattr(step.body, "outcome_side") and v.record(step.body.intent_id) is None
        predicted = v.preview(step, [], AT)
        out = v.on_submission(step, AT)
        fills = [r.body for r in out if isinstance(r.body, Fill)]
        assert predicted == ((value(fills, step.body.outcome_side) if fresh else (0, 0)),)
        if fresh:
            for t in v.record(step.body.intent_id).result.takes:
                used[step.body.outcome_side, t.level_price_e4] += t.count_e2
        for (side, price), count in used.items():
            assert count <= public[side].get(price, 0)
        reports += out
    return v, reports


@pytest.mark.parametrize("model", [FillModel(), FillModel(depth_ppm=500_000, adverse_ticks=1)], ids=["base", "stress"])
def test_任意次序下试算与提交一致_深度不超用_终态只有一次(model):
    outcomes = set()
    for names in permutations(STEPS):
        v, reports = run(names, model)
        closed = Counter(r.body.intent_id for r in reports if isinstance(r.body, OrderClosed))
        assert closed == {i: 1 for i in ("sweep", "other", "no", "rest", "live")}
        filled = Counter()
        for r in reports:
            if isinstance(r.body, Fill):
                filled[r.body.intent_id] += r.body.count_e2
        for r in reports:
            if isinstance(r.body, OrderClosed):
                assert r.body.filled_count_e2 == filled[r.body.intent_id] == v.record(r.body.intent_id).filled_e2
        assert filled["other"] in (0, 250)
        assert v.record("rest").closed_reason == "expired" and v.record("live").closed_reason == "cancelled"
        assert len({r.report_id for r in reports}) == len(reports)
        outcomes.add(tuple(sorted(filled.items())))
    assert len(outcomes) > 1  # 次序确实影响结果，否则本用例没有检验到竞争


def test_全部请求再重发一遍_不再成交也不再给终态():
    again = ("sweep", "other", "no", "cancel_expired", "cancel_live")
    for names in list(permutations(STEPS))[::20]:
        once, twice = run(names, FillModel())[1], run(names, FillModel(), again)[1]
        assert twice[:len(once)] == once
        assert {r.kind for r in twice[len(once):]} == {"duplicate", "cancel_rejected"}


def test_请求排在同刻事件各前缀之后的试算与逐一实际执行一致():
    v = venue(gtc="rest")
    v.on_event(book(1, *OPENING), 1)
    v.on_submission(LIVE, 3)
    events = [STEPS["shrink"], event(Kind.MARKET_HALT, AT), event(Kind.MARKET_OPEN, AT), event(Kind.BOOK_INVALID, AT), book(AT, *OPENING)]
    for sub in (SWEEP, OTHER, NO_SIDE):
        scores = v.preview(sub, events, AT)
        for n, score in enumerate(scores):
            real = copy.deepcopy(v)
            for e in events[:n]:
                real.on_event(e, AT)
            fills = [r.body for r in real.on_submission(sub, AT) if isinstance(r.body, Fill)]
            assert score == value(fills, sub.body.outcome_side), (sub.request_id, n)


def test_到期调用插在同刻任何位置都不改变结果_重复调用不再给回报():
    for names in list(permutations(STEPS))[::20]:
        plain = sorted(map(repr, run(names, FillModel())[1]))
        for n in range(len(names) + 1):
            timed = [*names[:n], "time", *names[n:]]
            assert sorted(map(repr, run(timed, FillModel())[1])) == plain
