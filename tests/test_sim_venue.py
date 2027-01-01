"""模拟交易所：委托到达、盘口与市场状态变化、撤单与查单。全部为合成数据。"""

import copy
import dataclasses
import random
from collections import Counter

import pytest

from kqr.book.types import Book, PublicTrade
from kqr.ledger.types import CancelRequested, Fill, Intent, MarketRef, OrderClosed
from kqr.replay.api import Event, Kind, Submission, Tier
from kqr.replay.timeline import by_stream, exchange_line
from kqr.sim.evidence import Grade
from kqr.sim.taker import FillModel, PriceGrid
from kqr.sim.venue import NO_FILL, MarketRules, SimVenue

T = "SYN-A"
E = ("synthetic", T)
RULES = MarketRules(PriceGrid(((0, 10_000, 100),)), 1, 0, 1000)
F1 = ((5400, 200), (5600, 300))


def venue(**kw):
    base = dict(data_environment="synthetic", rules=lambda ticker, at: RULES if ticker in (T, "SYN-B") else None,
                grade=lambda ticker, at: Grade.C)
    return SimVenue(**(base | kw))


def event(kind, seq, payload=None, entity=E):
    return Event("s", seq, kind, entity, seq, 1, seq, Tier.V1, f"ev-{seq}", payload)


def book(seq, bids=(), asks=(), entity=E):
    return event(Kind.BOOK, seq, Book(bids, asks, seq, seq, seq, "snap", "lane"), entity)


def order(oid="o1", side="yes", limit=5500, count=400, tif="ioc", until=900, ticker=T, decided=0):
    intent = Intent("replay", oid, "s", MarketRef(ticker, "E", "S", 2, 1, "binary"), side, limit, count, tif, decided, until, ("x",), None)
    return Submission(oid, ("synthetic", ticker), intent)


def cancel(oid="o1", rid="c1"):
    return Submission(rid, E, CancelRequested("replay", oid, "x"))


def ready(asks=F1, bids=(), **kw):
    v = venue(**kw)
    v.on_event(book(1, bids, asks), 1)
    return v


def kinds(reports):
    return [r.kind for r in reports]


def closed(reports):
    (r,) = [r for r in reports if isinstance(r.body, OrderClosed)]
    return r.body.reason, r.body.filled_count_e2


def fills(reports):
    return [(r.body.yes_price_e4, r.body.count_e2) for r in reports if isinstance(r.body, Fill)]


def test_F1_IOC_回报受理_成交_关闭():
    v = ready()
    out = v.on_submission(order(), 5)
    assert kinds(out) == ["accepted", "fill", "closed"]
    assert fills(out) == [(5400, 200)] and closed(out) == ("ioc_remainder", 200)
    assert {r.occurred_at_ns for r in out} == {5}
    f = out[1].body
    assert (f.fill_id, f.role, f.environment, f.evidence_id) == (out[1].report_id, "taker", "replay", "ev-1")


def test_F1_FOK_成零():
    out = ready().on_submission(order(tif="fok"), 5)
    assert kinds(out) == ["accepted", "closed"] and closed(out) == ("fok_unfilled", 0)


def test_全部成交关闭原因为_filled():
    assert closed(ready().on_submission(order(count=200), 5)) == ("filled", 200)


def test_扫多档的成交有唯一先后且回报标识不重复():
    v = ready()
    out = [*v.on_submission(order("a", limit=5600, count=300), 5), *v.on_submission(order("b", limit=5600, count=100), 5)]
    seqs = [(r.body.exec_at_ns, r.body.exec_seq) for r in out if r.kind == "fill"]
    assert len(seqs) == 3 and seqs == sorted(set(seqs))
    assert len({r.report_id for r in out}) == len(out)


def test_后到的单不能再吃同一深度_补量后只有新增可用():
    v = ready(asks=((5400, 200),))
    v.on_submission(order("a", count=200), 5)
    assert fills(v.on_submission(order("b", count=200), 6)) == []
    v.on_event(book(7, asks=((5400, 50),)), 7)
    v.on_event(book(8, asks=((5400, 90),)), 8)
    assert fills(v.on_submission(order("c", count=200), 9)) == [(5400, 40)]


def test_断档期间不成交_恢复后旧消耗仍在():
    v = ready(asks=((5400, 200),))
    v.on_submission(order("a", count=150), 2)
    v.on_event(event(Kind.BOOK_INVALID, 3), 3)
    assert closed(v.on_submission(order("b"), 4)) == ("ioc_remainder", 0)
    assert closed(v.on_submission(order("c", tif="fok"), 4)) == ("fok_unfilled", 0)
    assert v.record("b").cause == "book_invalid"
    v.on_event(book(5, asks=((5400, 200),)), 5)
    assert fills(v.on_submission(order("d", count=200), 6)) == [(5400, 50)]


def test_非法盘口不改变已消耗深度_恢复后仍计入():
    v = ready(asks=((5400, 200),))
    v.on_submission(order("a", count=150), 2)
    v.on_event(book(3, asks=((5400, 10), (5400, 10))), 3)
    v.on_event(book(4, asks=((5400, 200),)), 4)
    assert fills(v.on_submission(order("b", count=200), 5)) == [(5400, 50)]


def test_从未有盘口时不成交():
    v = venue()
    assert closed(v.on_submission(order(), 5)) == ("ioc_remainder", 0)
    assert v.record("o1").cause == "no_book"


@pytest.mark.parametrize("asks,bids,cause", [(((5400, 1),), ((5400, 1),), "crossed_book"), (((5450, 1),), (), "off_grid_book"),
                                             (((5400, 1), (5400, 1)), (), "malformed_book")])
def test_交叉或档位不合法的盘口不成交(asks, bids, cause):
    v = ready(asks=asks, bids=bids)
    assert closed(v.on_submission(order(), 5)) == ("ioc_remainder", 0)
    assert v.record("o1").cause == cause


@pytest.mark.parametrize("sub,at,cause,reason", [
    (order(until=4), 5, "expired", "expired"),
    (order(until=2000), 1000, "market_closed", "rejected"),
    (order(limit=5550), 5, "invalid_price", "rejected"),
    (order(tif="gtc"), 5, "gtc_disabled", "rejected"),
    (order(ticker="SYN-X"), 5, "unknown_market", "rejected"),
])
def test_不受理的委托给出终态以便释放预留(sub, at, cause, reason):
    v = ready()
    out = v.on_submission(sub, at)
    assert kinds(out) == ["rejected"] and closed(out) == (reason, 0)
    assert v.record("o1").cause == cause


def test_未开盘与数量步长():
    late = MarketRules(RULES.grid, 100, 50, 1000)
    v = ready(rules=lambda t, at: late)
    v.on_submission(order("a"), 5)
    v.on_submission(order("b", count=150), 60)
    assert (v.record("a").cause, v.record("b").cause) == ("market_not_open", "invalid_count")


def test_停牌期间拒单_恢复后可成交():
    v = ready()
    v.on_event(event(Kind.MARKET_HALT, 2), 2)
    assert closed(v.on_submission(order("a"), 3)) == ("rejected", 0)
    assert v.record("a").cause == "market_halted"
    v.on_event(event(Kind.MARKET_OPEN, 4), 4)
    assert fills(v.on_submission(order("b"), 5)) == [(5400, 200)]


def test_提前关闭后拒单():
    v = ready()
    v.on_event(event(Kind.MARKET_CLOSE, 2), 2)
    v.on_submission(order(), 3)
    assert v.record("o1").cause == "market_closed"


@pytest.mark.parametrize("g,filled", [(Grade.UNUSABLE, 0), (Grade.A, 0), (Grade.B, 200), (Grade.C, 200)])
def test_低于_B_级不产生成交_记录带等级(g, filled):
    v = ready(grade=lambda t, at: g)
    v.on_submission(order(), 5)
    assert (v.record("o1").filled_e2, v.record("o1").grade) == (filled, g)


def test_B_级快照超龄不成交_C_级安静盘口不受限():
    for g, cause in ((Grade.B, "book_stale"), (Grade.C, None)):
        v = ready(grade=lambda t, at: g, max_snapshot_age_ns=10)
        v.on_submission(order("a", count=100), 11)
        v.on_submission(order("b", count=100), 12)
        assert (v.record("a").cause, v.record("b").cause) == (None, cause)


def test_记录保留到达时最优价与未成交拆分():
    v = ready(bids=((5300, 70),), model=FillModel(depth_ppm=500_000))
    v.on_submission(order(), 5)
    r = v.record("o1")
    assert (r.arrival_bid, r.arrival_ask, r.book_evidence_id, r.arrived_at_ns) == ((5300, 70), (5400, 200), "ev-1", 5)
    assert (r.filled_e2, r.unfilled_depth_e2, r.unfilled_model_e2) == (100, 200, 100)


def test_重发同一委托不再成交也不给出终态():
    v = ready()
    v.on_submission(order(count=100), 5)
    out = v.on_submission(order(count=100), 6)
    assert kinds(out) == ["duplicate"] and not isinstance(out[0].body, OrderClosed)
    assert v.record("o1").filled_e2 == 100


def test_撤单晚于成交时撤单被拒_原终态不变():
    v = ready()
    v.on_submission(order(), 5)
    assert kinds(v.on_submission(cancel(), 6)) == ["cancel_rejected"]
    assert v.record("o1").closed_reason == "ioc_remainder"


def test_撤单先于委托到达时撤单被拒_委托照常执行():
    v = ready()
    assert kinds(v.on_submission(cancel(), 4)) == ["cancel_rejected"]
    assert fills(v.on_submission(order(), 5)) == [(5400, 200)]


# PM 审核 G4-SIM-06：重复请求、重启重放、撤单在途都只扣一次

def cost(reports):
    """按成交标识去重后的 YES 轴成本。"""
    return sum(p * c for p, c in {r.body.fill_id: (r.body.yes_price_e4, r.body.count_e2) for r in reports if isinstance(r.body, Fill)}.values())


STORM = [order("a", count=100), order("a", count=100), cancel("a", "c1"), order("b", count=300), order("a", count=100), cancel("b", "c2"), order("b", count=300)]


def test_重复请求与在途撤单混合时深度与成本各扣一次():
    v = ready()
    out = [r for at, sub in enumerate(STORM, 5) for r in v.on_submission(sub, at)]
    assert kinds(out).count("fill") == 2 and kinds(out).count("closed") == 2
    assert kinds(out).count("duplicate") == 3 and kinds(out).count("cancel_rejected") == 2
    assert cost(out) == 200 * 5400  # 公开量 200，两单合计不超过
    assert cost([*out, *out]) == cost(out)  # 同一回报重复送达
    assert fills(v.on_submission(order("z", count=100), 20)) == []


def test_重启后按原顺序重放得到相同回报_续跑不重复成交():
    def play(v, subs, start):
        return [r for at, sub in enumerate(subs, start) for r in v.on_submission(sub, at)]
    whole, before = ready(), ready()
    full = play(whole, STORM, 5)
    head = play(before, STORM[:4], 5)
    after = ready()
    assert play(after, STORM[:4], 5) == head
    assert head + play(after, STORM[4:], 9) == full
    assert after.records() == whole.records()


def test_GTC_撤单在途时重发与重复撤单只关闭一次():
    v = ready(gtc="rest")
    subs = [order(tif="gtc"), order(tif="gtc"), cancel(), cancel(rid="c2"), order(tif="gtc")]
    out = [r for at, sub in enumerate(subs, 5) for r in v.on_submission(sub, at)]
    assert closed(out) == ("cancelled", 200) and cost(out) == 200 * 5400
    assert kinds(out) == ["accepted", "fill", "rested", "duplicate", "closed", "cancel_rejected", "duplicate"]


# GTC 余量（默认关闭）

def test_GTC_余量挂单_行情穿过也不假定成交_只标记():
    v = ready(gtc="rest")
    out = v.on_submission(order(tif="gtc"), 5)
    assert kinds(out) == ["accepted", "fill", "rested"]
    assert v.on_event(book(6, asks=((5500, 900),)), 6) == ()
    r = v.record("o1")
    assert (r.filled_e2, r.open_e2, r.maker_unmodeled, r.closed_reason) == (200, 200, True, None)
    out = v.on_submission(cancel(), 7)
    assert closed(out) == ("cancelled", 200) and out[0].request_id == "o1"
    assert kinds(v.on_submission(cancel(rid="c2"), 8)) == ["cancel_rejected"]


def test_挂单期间断档也标记为无法判断():
    v = ready(gtc="rest")
    v.on_submission(order(tif="gtc"), 5)
    assert not v.record("o1").maker_unmodeled
    v.on_event(event(Kind.BOOK_INVALID, 6), 6)
    assert v.record("o1").maker_unmodeled


@pytest.mark.parametrize("price,block,marked", [(5600, False, False), (5500, False, True), (5400, True, False)])
def test_公开成交触及挂单价时标记_大宗不计(price, block, marked):
    v = ready(gtc="rest")
    v.on_submission(order(tif="gtc"), 5)
    v.on_event(event(Kind.TRADE, 6, PublicTrade("t", T, price, 10, "no", block, 0, 6, "x")), 6)
    assert v.record("o1").maker_unmodeled is marked


# 行情的来源时间只到毫秒：可能发生在挂单终结之前，却在其后才处理

def late(kind, exchange_ns, at_ns, price=5500, stream="s"):
    payload = {Kind.TRADE: PublicTrade("t", T, price, 10, "no", False, 0, at_ns, "x"), Kind.BOOK: book(at_ns, asks=((price, 900),)).payload}.get(kind)
    return Event(stream, at_ns, kind, E, exchange_ns, 10, at_ns, Tier.V1, f"ev-{at_ns}", payload)


def ended(how):
    """三种终结：撤单在 50 到达；有效期末刻为 50；收盘为 51。挂单最后有效的时刻都是 50。"""
    v = ready(gtc="rest", rules=lambda t, at: dataclasses.replace(RULES, close_ns=51) if how == "close" else RULES)
    v.on_submission(order(tif="gtc", until=50 if how == "expire" else 900), 5)
    v.on_event(event(Kind.TRADE, 20, PublicTrade("q", T, 6000, 10, "no", False, 0, 20, "x")), 20)
    v.on_submission(cancel() if how == "cancel" else cancel("none"), 50 if how == "cancel" else 51)
    assert v.record("o1").open_e2 == 0 and not v.record("o1").maker_unmodeled
    return v


@pytest.mark.parametrize("how", ["cancel", "expire", "close"])
@pytest.mark.parametrize("kind,exchange_ns,price,marked", [
    (Kind.TRADE, 50, 5500, True), (Kind.TRADE, 51, 5500, False), (Kind.TRADE, 50, 5600, False),
    (Kind.BOOK, 50, 5500, True), (Kind.BOOK, 51, 5500, False), (Kind.BOOK, 50, 5600, False),
    (Kind.BOOK_INVALID, 50, None, True), (Kind.BOOK_INVALID, 51, None, False),
    (Kind.BOOK, None, 5500, True),
])
def test_终结之后才处理的行情_可能早于终结且触及限价则标记(how, kind, exchange_ns, price, marked):
    v = ended(how)
    before = v.record("o1")
    assert v.on_event(late(kind, exchange_ns, 60, price), 60) == ()
    assert v.record("o1") == dataclasses.replace(before, maker_unmodeled=marked)


# PM 审核 G4-SIM-12：没有来源时间的，只有同源前一条的来源时间能证明它不会更早；处理时刻与别的来源都不能

@pytest.mark.parametrize("before,marked", [
    ([(Kind.BOOK, 40, 55, "s"), (Kind.TRADE, 58, 60, "trades")], True),  # 同源前一条的区间跨过撤单，异源成交夹在中间
    ([(Kind.BOOK, 40, 55, "s")], True),
    ([(Kind.BOOK, 40, 55, "s"), (Kind.BOOK, None, 57, "s")], True),  # 接连没有来源时间，下界仍是 40
    ([(Kind.TRADE, 58, 60, "trades")], True),  # 本来源在撤单后没有任何证据
    ([(Kind.BOOK, 55, 60, "s")], False),
    ([(Kind.BOOK_INVALID, 55, 60, "s")], False),  # 断档始于撤单之后，恢复用的快照只会更晚
    ([(Kind.BOOK, 55, 60, "s"), (Kind.TRADE, 40, 62, "trades")], False),  # 异源较早的来源时间也不能拉低
])
def test_没有来源时间的行情_按同源前一条的来源时间判断(before, marked):
    v = ended("cancel")
    for kind, exchange_ns, at_ns, stream in before:
        assert v.on_event(late(kind, exchange_ns, at_ns, 6000, stream), at_ns) == ()
    was = v.record("o1")
    assert not was.maker_unmodeled
    assert v.on_event(late(Kind.BOOK, None, 80), 80) == ()
    assert v.record("o1") == dataclasses.replace(was, maker_unmodeled=marked)


def test_来源首条就没有来源时间_无从证明则标记():
    v = ended("cancel")
    v.on_event(late(Kind.BOOK, None, 80, stream="other"), 80)
    assert v.record("o1").maker_unmodeled


@pytest.mark.parametrize("reverse", [False, True])
def test_凡调度器认为可能早于终结且触及限价的行情_都已标记_成交与预留不变(reverse):
    """独立判据取自调度器的 Placed.earliest_ns，两种同刻次序、两路来源、随机缺来源时间与断档。"""
    marks = Counter()
    for seed in range(400):
        rng, events = random.Random(seed), []
        for stream in ("book", "trades"):
            t = 0
            for n in range(6):
                t += rng.randrange(4, 25)
                kind = Kind.TRADE if stream == "trades" else rng.choice([Kind.BOOK] * 7 + [Kind.BOOK_INVALID])
                e = late(kind, None if rng.random() < .4 else t, t + rng.randrange(5, 30), rng.choice([5500] + [6000] * 7), stream)
                events.append(dataclasses.replace(e, source_seq=n, exchange_precision_ns=rng.choice([1, 10, 30])))
        line = exchange_line(by_stream(events), reverse, Counter())
        stop = rng.randrange(20, 90)
        v = SimVenue(data_environment="synthetic", rules=lambda t, at: RULES, grade=lambda t, at: Grade.C, gtc="rest")
        v.on_event(event(Kind.BOOK, 0, book(0, asks=((6000, 900),)).payload), 0)
        reports = list(v.on_submission(order(tif="gtc"), 1))
        for p in line:
            if p.settled_ns <= stop:
                reports += v.on_event(p.event, p.settled_ns)
        reports += v.on_submission(cancel(), stop)
        assert kinds(reports) == ["accepted", "rested", "closed"] and closed(reports) == ("cancelled", 0)
        was = v.record("o1")
        for p in line:
            if p.settled_ns > stop:
                assert v.on_event(p.event, p.settled_ns) == ()
        now = v.record("o1")
        assert dataclasses.replace(now, maker_unmodeled=was.maker_unmodeled) == was
        possible = any(p.earliest_ns <= stop and p.settled_ns > stop and (p.event.kind is Kind.BOOK_INVALID or touches(p.event)) for p in line)
        assert now.maker_unmodeled or not possible, seed
        marks[was.maker_unmodeled, now.maker_unmodeled] += 1
    assert min(marks[False, True], marks[False, False]) > 10, marks


def touches(e):
    return (e.payload.yes_price_e4 if e.kind is Kind.TRADE else e.payload.asks[0][0]) <= 5500


@pytest.mark.parametrize("steps,reason,cause", [
    ([(Kind.MARKET_CLOSE, 6)], "cancelled", "market_closed"),
    ([(Kind.MARKET_HALT, 6), (Kind.MARKET_OPEN, 7)], "cancelled", "market_resumed"),
    ([(Kind.TRADE, 901)], "expired", "expired"),
])
def test_挂单因收盘_恢复交易_到期而关闭(steps, reason, cause):
    v = ready(gtc="rest")
    v.on_submission(order(tif="gtc"), 5)
    out = [r for kind, at in steps for r in v.on_event(event(kind, at), at)]
    assert closed(out) == (reason, 200) and v.record("o1").cause == cause


def test_到达计划收盘时刻挂单关闭():
    v = ready(gtc="rest")
    v.on_submission(order(tif="gtc", until=5000), 5)
    out = v.on_event(event(Kind.TRADE, 1000), 1000)
    assert closed(out) == ("cancelled", 200)


def test_停牌期间仍可撤单():
    v = ready(gtc="rest")
    v.on_submission(order(tif="gtc"), 5)
    v.on_event(event(Kind.MARKET_HALT, 6), 6)
    assert closed(v.on_submission(cancel(), 7)) == ("cancelled", 200)


def test_不与自己的挂单成交():
    v = ready(asks=(), bids=((5300, 100), (5200, 100)), gtc="rest")
    v.on_submission(order("a", limit=5300, tif="gtc", count=50), 5)
    out = v.on_submission(order("b", side="no", limit=5200, count=100), 6)
    assert fills(out) == [] and v.record("b").cause == "self_trade_prevented"


def test_恶化后触及自己的挂单同样不成交():
    v = ready(asks=((5400, 100),), gtc="rest", model=FillModel(adverse_ticks=1))
    v.on_submission(order("a", side="no", limit=5500, tif="gtc", count=50), 5)
    out = v.on_submission(order("b", limit=5600, count=100), 6)
    assert fills(out) == [] and v.record("b").cause == "self_trade_prevented"


# 试算

def test_试算逐个前缀给分且不改状态():
    v = ready(asks=((5400, 200),))
    events = [book(6, asks=((5500, 100),)), book(6, asks=(), entity=("synthetic", "SYN-B")), event(Kind.BOOK_INVALID, 7)]
    scores = v.preview(order(count=200), events, 7)
    assert scores == ((200, -200 * 5400), (100, -100 * 5500), (100, -100 * 5500), (0, 0))
    assert fills(v.on_submission(order(count=200), 7)) == [(5400, 200)]


def test_试算计入已消耗深度_且与实际提交一致():
    v = ready(bids=((5300, 100), (5200, 100)))
    v.on_submission(order("a", side="no", limit=5300, count=60), 5)
    sub = order("b", side="no", limit=5200, count=200)
    assert v.preview(sub, [], 6) == ((140, 40 * 5300 + 100 * 5200),)
    assert sum(c for _, c in fills(v.on_submission(sub, 6))) == 140


def test_试算撤单与不受理的委托为最低分():
    v = ready()
    assert v.preview(cancel(), [book(6)], 6) == ((0, 0), (0, 0))
    assert v.preview(order(limit=5550), [], 6) == ((0, 0),)


# 边界

def test_拒绝时间倒退_错环境与真实环境():
    v = ready()
    v.on_event(book(5), 5)
    with pytest.raises(ValueError):
        v.on_event(book(4), 4)
    with pytest.raises(ValueError):
        v.on_event(book(6, entity=("prod", T)), 6)
    bad = order()
    for env in ("prod", "demo"):
        intent = Intent(**{f: getattr(bad.body, f) for f in bad.body.__dataclass_fields__} | {"environment": env})
        with pytest.raises(ValueError):
            v.on_submission(Submission("x", E, intent), 7)


@pytest.mark.parametrize("tif", ["ioc", "fok", "gtc"])
def test_决策之前到达的委托被拒且不留痕_决策时刻起正常评估(tif):
    v = ready(gtc="rest")
    v.on_submission(order("old", tif="gtc", until=99, limit=5300, count=10), 5)
    early = order(count=200, tif=tif, decided=101)
    for call in (lambda: v.on_submission(early, 100), lambda: v.preview(early, [], 100), lambda: v.preview(early, [book(100)], 100)):
        with pytest.raises(ValueError):
            call()
    assert v.record("o1") is None and v.record("old").closed_reason is None
    assert v.preview(early, [], 101) == ((200, -200 * 5400),)
    assert fills(v.on_submission(early, 101)) == [(5400, 200)]


def snapshot_state(v):
    markets = {t: vars(m) | {"consumed": vars(m.consumed)} for t, m in v._markets.items()}
    return copy.deepcopy((v._now, markets, v._records, v._report_count, v._exec_seq, v.next_deadline_ns()))


def test_时间倒退时提交与试算都被拒_当前时刻可重复试算且不改状态():
    v = ready(gtc="rest")
    v.on_submission(order("old", tif="gtc", limit=5300, count=10), 5)
    v.on_event(book(110, asks=F1), 110)
    sub, before = order(count=200, decided=90), snapshot_state(v)
    for call in (lambda: v.preview(sub, [], 100), lambda: v.preview(sub, [book(111)], 109), lambda: v.on_submission(sub, 100),
                 lambda: v.preview(cancel("old"), [], 100), lambda: v.on_submission(cancel("old"), 100)):
        with pytest.raises(ValueError):
            call()
    assert v.preview(sub, [], 110) == v.preview(sub, [], 110) == ((200, -200 * 5400),)
    assert v.preview(sub, [], 500) == ((200, -200 * 5400),)  # 试算较晚时刻也不推进时钟
    assert snapshot_state(v) == before
    assert fills(v.on_submission(sub, 110)) == [(5400, 200)]


@pytest.mark.parametrize("bad", [event(Kind.BOOK, 50), book(50, entity=("prod", T))])
def test_非法事件在提交与试算中都报错且不改状态(bad):
    v = ready()
    before = snapshot_state(v)
    for call in (lambda: v.on_event(bad, 50), lambda: v.preview(order(), [bad], 50)):
        with pytest.raises(ValueError):
            call()
    assert snapshot_state(v) == before


@pytest.mark.parametrize("at", [5.0, True, None])
def test_时刻须为严格整数(at):
    v = ready()
    for call in (lambda: v.on_event(book(6), at), lambda: v.on_submission(order(), at), lambda: v.preview(order(), [], at)):
        with pytest.raises(ValueError):
            call()


# PM 审核 G4-SIM-09：配置与市场规则不能绕过时钟保护

NAN, INF = float("nan"), float("inf")


@pytest.mark.parametrize("age", [NAN, INF, -INF, -1, True, 10.0, "10"])
def test_快照龄期只接受空值或非负整数(age):
    with pytest.raises(ValueError):
        venue(max_snapshot_age_ns=age)


@pytest.mark.parametrize("age,at,filled", [(0, 1, 200), (0, 2, 0), (10, 11, 200), (10, 12, 0), (None, 900, 200)])
def test_合法龄期的边界(age, at, filled):
    v = ready(grade=lambda t, now: Grade.B, max_snapshot_age_ns=age)
    v.on_submission(order(), at)
    assert v.record("o1").filled_e2 == filled


@pytest.mark.parametrize("kw", [{"data_environment": ""}, {"data_environment": None}, {"model": None}, {"gtc": "GTC"}])
def test_其余配置在构造时核对(kw):
    with pytest.raises(ValueError):
        venue(**kw)


BAD_RULES = [{"close_ns": v} for v in (NAN, INF, True, 1000.0, None, 0, -1)] + [{"open_ns": v} for v in (NAN, -INF, False, 0.0, None, 1000)] \
    + [{"count_step_e2": v} for v in (0, -1, True, 1.0, NAN, None)] + [{"grid": ((0, 10_000, 100),)}]


@pytest.mark.parametrize("bad", BAD_RULES)
def test_市场规则在构造时核对(bad):
    with pytest.raises(ValueError):
        dataclasses.replace(RULES, **bad)


@pytest.mark.parametrize("lookup", [
    {"rules": lambda bad: dataclasses.replace(RULES, close_ns=NAN) if bad else RULES},
    {"rules": lambda bad: (RULES.grid, 1, 0, NAN) if bad else RULES},
    {"grade": lambda bad: 3 if bad else Grade.C},
    {"grade": lambda bad: NAN if bad else Grade.C},
    {"grade": lambda bad: None if bad else Grade.C},
])
def test_查询给出非法规则或等级时报错且不改状态_恢复后与干净场所一致(lookup):
    broken = [False]
    (name, choose), = lookup.items()
    v, clean = ready(gtc="rest", **{name: lambda t, at: choose(broken[0])}), ready(gtc="rest")
    for x in (v, clean):
        x.on_submission(order("old", tif="gtc", limit=5300, count=10), 5)
    before = snapshot_state(v)
    broken[0] = True
    calls = [lambda: v.on_submission(order(), 6), lambda: v.preview(order(), [book(6)], 6)]
    if name == "rules":
        calls += [lambda: v.on_event(book(6), 6), lambda: v.on_submission(cancel("old"), 6)]
    for call in calls:
        with pytest.raises(ValueError):
            call()
    assert snapshot_state(v) == before
    broken[0] = False
    assert v.preview(order(), [], 6) == clean.preview(order(), [], 6)
    assert v.on_submission(order(), 6) == clean.on_submission(order(), 6)
    assert snapshot_state(v) == snapshot_state(clean)


# PM 审核 G4-SIM-10：撤单与重发不撮合，不查证据等级；试算与提交的核对范围相同

@pytest.mark.parametrize("bad_grade", [3, NAN, None])
def test_等级查询异常不妨碍撤单与重发_不成交不误释放_终态唯一(bad_grade):
    broken = [False]
    v = ready(gtc="rest", grade=lambda t, at: bad_grade if broken[0] else Grade.C)
    out = [*v.on_submission(order("live", tif="gtc"), 5), *v.on_submission(order("done", limit=5300, count=10), 5)]
    broken[0] = True
    for sub in (order("live", tif="gtc"), cancel("done", "c1"), cancel("none", "c2")):
        assert v.preview(sub, [book(6)], 6) == (NO_FILL, NO_FILL)
        reports = v.on_submission(sub, 6)
        assert kinds(reports) in (["duplicate"], ["cancel_rejected"])
    assert v.record("live").open_e2 == 200
    assert v.preview(cancel("live", "c3"), [], 7) == (NO_FILL,)
    out += v.on_submission(cancel("live", "c3"), 7)
    with pytest.raises(ValueError):
        v.on_submission(order("new"), 8)
    broken[0] = False
    out += [*v.on_submission(cancel("live", "c4"), 9), *v.on_submission(order("live", tif="gtc"), 9)]
    ends = [r.body.intent_id for r in out if isinstance(r.body, OrderClosed)]
    assert sorted(ends) == ["done", "live"] and fills(out) == [(5400, 200)]


@pytest.mark.parametrize("sub", [cancel("old"), order("old", tif="gtc", limit=5300, count=10)])
def test_有挂单时规则异常_撤单与重发在试算和提交中同样报错(sub):
    broken = [False]
    v = ready(gtc="rest", rules=lambda t, at: (1,) if broken[0] else RULES)
    v.on_submission(order("old", tif="gtc", limit=5300, count=10), 5)
    before, broken[0] = snapshot_state(v), True
    for call in (lambda: v.preview(sub, [], 6), lambda: v.on_submission(sub, 6)):
        with pytest.raises(ValueError):
            call()
    assert snapshot_state(v) == before


def test_撤单发到别的市场时报错_不谎称已关闭():
    v = ready(gtc="rest")
    v.on_submission(order(tif="gtc"), 5)
    with pytest.raises(ValueError):
        v.on_submission(Submission("c1", ("synthetic", "SYN-B"), CancelRequested("replay", "o1", "x")), 6)
    assert v.record("o1").open_e2 == 200


def test_同一标识换了内容仍不成交_但写明内容不同():
    v = ready()
    v.on_submission(order(count=100), 5)
    out = v.on_submission(order(count=50), 6)
    assert kinds(out) == ["duplicate"] and out[0].body.cause == "content_differs"
    assert v.on_submission(order(count=100), 7)[0].body.cause is None


def test_请求的市场须与委托一致():
    with pytest.raises(ValueError):
        ready().on_submission(Submission("o1", ("synthetic", "SYN-B"), order().body), 5)


def test_设定完整写入清单():
    v = venue(model=FillModel(500_000, 250_000, 1, 2), gtc="rest", max_snapshot_age_ns=9)
    assert dict(v.config) == {"depth_ppm": 500_000, "participation_ppm": 250_000, "adverse_ticks": 1, "delay_multiplier": 2,
                              "gtc": "rest", "max_snapshot_age_ns": 9, "data_environment": "synthetic"}


def test_相同输入得到相同回报():
    def go():
        v = ready(gtc="rest")
        return [*v.on_submission(order(tif="gtc"), 5), *v.on_submission(order("b", limit=5600), 6), *v.on_submission(cancel(), 7)]
    assert go() == go()


# G4-CHAIN-02：没有新行情与新请求时，挂单按时终结


def resting(rules, *orders):
    v = ready(gtc="rest", rules=rules)
    for o in orders or (order(tif="gtc"),):
        v.on_submission(o, 5)
    return v


def test_最早终结时刻取到期后一纳秒与收盘的较早者_没有挂单则为空():
    assert ready(gtc="rest").next_deadline_ns() is None
    v = resting(lambda t, at: RULES, order("a", tif="gtc", until=700), order("b", tif="gtc", limit=5300, until=2000))
    assert v.next_deadline_ns() == 701
    assert v.on_time(700) == () and closed(v.on_time(701)) == ("expired", 200)
    assert v.next_deadline_ns() == 1000 and closed(v.on_time(1000)) == ("cancelled", 0)
    assert v.on_time(1000) == () and v.next_deadline_ns() is None


def test_收盘延后则到时不终结_并改到新的时刻():
    v = resting(lambda t, at: dataclasses.replace(RULES, close_ns=500 if at < 400 else 800))
    assert v.next_deadline_ns() == 500
    assert v.on_time(500) == () and v.next_deadline_ns() == 800
    assert closed(v.on_time(800)) == ("cancelled", 200)


def rules_changed(seq, entity=E):
    return event(Kind.MARKET_RULES, seq, entity=entity)


@pytest.mark.parametrize("new_close, due", [(300, 450), (600, 600), (850, 850)])
def test_规则变更事件使新的收盘时刻立即生效(new_close, due):
    v = resting(lambda t, at: dataclasses.replace(RULES, close_ns=800 if at < 400 else new_close))
    assert v.next_deadline_ns() == 800
    out = v.on_event(rules_changed(450), 450)
    if due == 450:  # 新的收盘时刻已过：当场终结
        assert closed(out) == ("cancelled", 200)
    else:
        assert out == () and v.next_deadline_ns() == due and closed(v.on_time(due)) == ("cancelled", 200)
    assert v.next_deadline_ns() is None and not v.record("o1").maker_unmodeled


def test_没有变更事件时提前的收盘自该市场的下一次调用起生效_其他市场的行情不算():
    v = resting(lambda t, at: dataclasses.replace(RULES, close_ns=800 if at < 400 else 300))
    v.on_event(book(450, entity=("synthetic", "SYN-B")), 450)
    assert v.next_deadline_ns() == 800
    assert closed(v.on_event(event(Kind.TRADE, 460), 460)) == ("cancelled", 200)


def test_规则变更后查不到规则按立即收盘():
    v = resting(lambda t, at: RULES if at < 400 else None)
    assert closed(v.on_event(rules_changed(450), 450)) == ("cancelled", 200) and v.next_deadline_ns() is None


def test_规则只为被调用或到时的市场查询():
    asked = []
    v = resting(lambda t, at: asked.append((t, at)) or (RULES if t == T else dataclasses.replace(RULES, close_ns=300)))
    v.on_event(book(6, asks=F1, entity=("synthetic", "SYN-B")), 6)
    v.on_submission(order("b", tif="gtc", ticker="SYN-B"), 7)
    asked.clear()
    v.on_event(book(8, asks=F1, entity=("synthetic", "SYN-C")), 8)
    assert v.next_deadline_ns() == 300 and v.on_time(299) == () and asked == []
    assert [r.body.intent_id for r in v.on_time(300)] == ["b"] and asked == [("SYN-B", 300)]
    assert v.record("o1").open_e2 == 200 and v.next_deadline_ns() == 901


def test_撤单后终结时刻改为其余挂单的最早者():
    v = resting(lambda t, at: RULES, order("a", tif="gtc", until=700), order("b", tif="gtc", limit=5300, until=800))
    assert v.next_deadline_ns() == 701
    v.on_submission(cancel("a"), 10)
    assert v.next_deadline_ns() == 801 and v.on_time(701) == ()
    v.on_submission(cancel("b", "c2"), 702)
    assert v.next_deadline_ns() is None and v.on_time(801) == ()


def test_一个市场规则非法时其他市场也不先被终结():
    broken = [False]
    v = resting(lambda t, at: (1,) if broken[0] and t == "SYN-B" else RULES)
    v.on_event(book(6, asks=F1, entity=("synthetic", "SYN-B")), 6)
    v.on_submission(order("b", tif="gtc", ticker="SYN-B"), 7)
    before, broken[0] = snapshot_state(v), True
    for call in (lambda: v.on_time(901), lambda: v.on_time(True)):
        with pytest.raises(ValueError):
            call()
    assert snapshot_state(v) == before
    broken[0] = False
    assert [r.body.intent_id for r in v.on_time(901)] == ["o1", "b"]
    with pytest.raises(ValueError):
        v.on_time(900)


def test_反复挂撤不使到时索引随历史增长_较早到期的其他市场照常终结():
    v, other = ready(gtc="rest"), ("synthetic", "SYN-B")
    v.on_event(book(1, asks=F1, entity=other), 1)
    v.on_submission(order("a", limit=100, tif="gtc", until=700), 1)
    for n in range(1000):
        v.on_submission(order(f"b{n}", limit=100, tif="gtc", until=800 + n % 100, ticker="SYN-B"), 2)
        v.on_submission(dataclasses.replace(cancel(f"b{n}", f"c{n}"), entity=other), 2)
    assert len(v._deadlines) <= 32
    assert v.next_deadline_ns() == 701 and closed(v.on_time(701)) == ("expired", 0) and v.next_deadline_ns() is None


@pytest.mark.parametrize("body", [CancelRequested("paper", "o1", "x"), dataclasses.replace(order(limit=100, tif="gtc").body, environment="paper")])
def test_已有委托的撤单与重发须同一账户环境_否则报错且不改变状态(body):
    v = ready(gtc="rest")
    v.on_submission(order(limit=100, tif="gtc"), 1)
    before = snapshot_state(v)
    for call in (lambda: v.on_submission(Submission("c1", E, body), 2), lambda: v.preview(Submission("c1", E, body), (), 2)):
        with pytest.raises(ValueError, match="环境"):
            call()
    assert snapshot_state(v) == before
