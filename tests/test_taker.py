"""吃单撮合核心。盘口与参数均为合成。"""

import random

import pytest

from kqr.sim.taker import Consumed, FillModel, Order, PriceGrid, match, standard_scenarios

CENT = PriceGrid(((0, 10_000, 100),))
TAPERED = PriceGrid(((0, 1000, 10), (1000, 9000, 100), (9000, 10_000, 10)))
FULL = FillModel()
F1_ASKS = ((5400, 200), (5600, 300))


def run(tif="ioc", *, bids=(), asks=(), side="yes", limit=5500, count=400, consumed=None, model=FULL, grid=CENT, step=1, barrier=None):
    consumed = Consumed() if consumed is None else consumed
    return match(Order(side, limit, count, tif), bids, asks, consumed, grid, step, model, barrier)


def got(result):
    return [(t.yes_price_e4, t.count_e2) for t in result.takes]


# 价格网格

def test_网格只接受区间内的合法档位():
    assert [p for p in (0, 5, 10, 990, 1000, 1010, 5500, 9000, 9010, 9990, 10_000) if TAPERED.contains(p)] == [
        10, 990, 1000, 5500, 9000, 9010, 9990]


@pytest.mark.parametrize("price,ticks,expected", [
    (990, 1, 1000), (1000, 1, 1100), (1000, -1, 990), (9000, 1, 9010), (8900, 2, 9010), (9990, 1, None), (10, -1, None)])
def test_按所在区间步长移动_移出范围为空(price, ticks, expected):
    assert TAPERED.shift(price, ticks) == expected


@pytest.mark.parametrize("ranges", [(), ((0, 1000, 0),), ((1000, 0, 10),), ((0, 1000, 10), (900, 2000, 10)), ((0, 1005, 10),)])
def test_畸形网格被拒绝(ranges):
    with pytest.raises(ValueError):
        PriceGrid(ranges)


def test_由合约合同的文本字段构造网格():
    assert PriceGrid.parse([{"start": "0.0000", "end": "1.0000", "step": "0.0100"}]) == CENT


# F1 与三种有效方式

def test_F1_IOC_成二撤二():
    r = run("ioc", asks=F1_ASKS)
    assert got(r) == [(5400, 200)]
    assert (r.filled_e2, r.unfilled_e2) == (200, 200)


def test_F1_FOK_成零且不消耗深度():
    consumed = Consumed()
    r = run("fok", asks=F1_ASKS, consumed=consumed)
    assert r.takes == () and r.unfilled_e2 == 400
    consumed.record("yes", r)
    assert got(run("ioc", asks=F1_ASKS, consumed=consumed)) == [(5400, 200)]


def test_FOK_恰好足量则全成():
    assert got(run("fok", asks=F1_ASKS, limit=5600, count=500)) == [(5400, 200), (5600, 300)]


def test_GTC_只给出可立即成交的部分():
    assert got(run("gtc", asks=F1_ASKS)) == [(5400, 200)]


def test_卖方向从最高买价往下吃到限价():
    r = run(side="no", bids=((5300, 100), (5200, 200), (5000, 900)), limit=5200, count=500)
    assert got(r) == [(5300, 100), (5200, 200)]


def test_限价恰等于档位时可成交():
    assert got(run(asks=((5500, 100),), limit=5500, count=100)) == [(5500, 100)]


@pytest.mark.parametrize("kw", [{"count_e2": 0}, {"count_e2": 1.0}, {"limit_yes_e4": 0}, {"limit_yes_e4": 10_000}, {"side": "bid"}, {"tif": "day"}])
def test_委托拒绝畸形字段(kw):
    with pytest.raises(ValueError):
        Order(**({"side": "yes", "limit_yes_e4": 5500, "count_e2": 100, "tif": "ioc"} | kw))


# 共享深度

def test_同一流动性不能被第二张单再用():
    consumed = Consumed()
    consumed.record("yes", run(asks=F1_ASKS, count=150, consumed=consumed))
    second = run(asks=F1_ASKS, count=150, consumed=consumed)
    assert got(second) == [(5400, 50)]
    assert (second.takes[0].level_public_e2, second.takes[0].level_consumed_before_e2) == (200, 150)


def test_match_本身不改变已消耗量():
    consumed = Consumed()
    assert run(asks=F1_ASKS, consumed=consumed) == run(asks=F1_ASKS, consumed=consumed)


def test_公开量降到消耗量以下时消耗随之收缩_只有新增可用():
    consumed = Consumed()
    consumed.record("yes", run(asks=((5400, 200),), count=200, consumed=consumed))
    consumed.observe((), ((5400, 50),))
    assert got(run(asks=((5400, 50),), consumed=consumed)) == []
    consumed.observe((), ((5400, 120),))
    assert got(run(asks=((5400, 120),), consumed=consumed)) == [(5400, 70)]


def test_公开量减少但仍高于消耗量时不归还():
    consumed = Consumed()
    consumed.record("yes", run(asks=((5400, 200),), count=100, consumed=consumed))
    consumed.observe((), ((5400, 150),))
    assert got(run(asks=((5400, 150),), consumed=consumed)) == [(5400, 50)]


def test_两侧同价的消耗互不影响():
    consumed = Consumed()
    consumed.record("yes", run(asks=((5400, 200),), count=200, consumed=consumed))
    assert got(run(side="no", bids=((5400, 200),), limit=5400, count=200, consumed=consumed)) == [(5400, 200)]


def test_副本与原件互不影响():
    consumed = Consumed()
    copy = consumed.copy()
    copy.record("yes", run(asks=F1_ASKS))
    assert got(run(asks=F1_ASKS, consumed=consumed)) == [(5400, 200)]


# 折扣、参与率与恶化

def test_折扣与参与率相乘后向下取到数量步长():
    model = FillModel(depth_ppm=500_000, participation_ppm=300_000)
    assert got(run(asks=((5400, 1000),), count=1000, model=model, step=100)) == [(5400, 100)]


def test_拆单不能绕过参与率():
    consumed, model = Consumed(), FillModel(participation_ppm=500_000)
    total = 0
    for _ in range(5):
        r = run(asks=((5400, 1000),), count=200, consumed=consumed, model=model)
        consumed.record("yes", r)
        total += r.filled_e2
    assert total == 500


def test_恶化一档按更差价成交_但不越过限价():
    r = run(asks=F1_ASKS, limit=5600, model=FillModel(adverse_ticks=1))
    assert got(r) == [(5500, 200)]
    assert r.takes[0].level_price_e4 == 5400
    assert got(run(side="no", bids=((5300, 100),), limit=5200, model=FillModel(adverse_ticks=1))) == [(5200, 100)]


def test_恶化后移出价格范围则不成交():
    assert got(run(asks=((9900, 100),), limit=9900, model=FillModel(adverse_ticks=1))) == []


def test_未成交区分深度不足与模型限制():
    r = run(asks=((5400, 300),), count=400, model=FillModel(depth_ppm=500_000))
    assert (r.filled_e2, r.unfilled_model_e2, r.unfilled_depth_e2) == (150, 150, 100)
    r = run("fok", asks=((5400, 400),), count=400, model=FillModel(depth_ppm=500_000))
    assert (r.filled_e2, r.unfilled_model_e2, r.unfilled_depth_e2) == (0, 400, 0)
    r = run("fok", asks=((5400, 300),), count=400)
    assert (r.filled_e2, r.unfilled_model_e2, r.unfilled_depth_e2) == (0, 0, 400)


def test_不越过自己在对侧的挂单():
    assert got(run(asks=F1_ASKS, limit=5600, barrier=5600)) == [(5400, 200)]
    assert got(run(side="no", bids=((5300, 100), (5200, 100)), limit=5000, barrier=5300)) == []


@pytest.mark.parametrize("kw", [{"depth_ppm": 0}, {"depth_ppm": 1_000_001}, {"participation_ppm": -1}, {"participation_ppm": 0.5},
                                {"adverse_ticks": -1}, {"delay_multiplier": 0}])
def test_成交模型参数越界被拒(kw):
    with pytest.raises(ValueError):
        FillModel(**kw)


def test_标准压力情景逐项加压并含联合情景():
    base = FillModel(depth_ppm=800_000, participation_ppm=250_000)
    s = standard_scenarios(base)
    assert list(s) == ["base", "delay_x2", "depth_half", "adverse_tick", "joint"]
    assert s["base"] == base
    assert s["delay_x2"] == FillModel(800_000, 250_000, 0, 2)
    assert s["depth_half"] == FillModel(400_000, 250_000, 0, 1)
    assert s["adverse_tick"] == FillModel(800_000, 250_000, 1, 1)
    assert s["joint"] == FillModel(400_000, 250_000, 1, 2)
    assert len({m.digest() for m in s.values()}) == 5


# 随机对照

def test_随机路径_不超限_不越价_不重复消费_加压不更优():
    rng = random.Random(7)
    for _ in range(300):
        consumed, taken = Consumed(), {}
        asks = tuple((p, rng.randint(1, 500)) for p in sorted(rng.sample(range(5000, 6000, 100), 4)))
        model = FillModel(rng.choice((500_000, 1_000_000)), rng.choice((250_000, 1_000_000)))
        for _ in range(4):
            limit, count, tif = rng.randrange(5000, 6000, 100), rng.randint(1, 600), rng.choice(("ioc", "fok"))
            r = run(tif, asks=asks, limit=limit, count=count, consumed=consumed, model=model)
            hard = run(tif, asks=asks, limit=limit, count=count, consumed=consumed, model=standard_scenarios(model)["joint"])
            assert hard.filled_e2 <= r.filled_e2 <= count
            assert r.filled_e2 + r.unfilled_e2 == count
            assert tif == "ioc" or r.filled_e2 in (0, count)
            assert all(t.yes_price_e4 <= limit for t in r.takes)
            assert got(r) == sorted(got(r))
            consumed.record("yes", r)
            for t in r.takes:
                taken[t.level_price_e4] = taken.get(t.level_price_e4, 0) + t.count_e2
        for price, count in asks:
            assert taken.get(price, 0) <= count * model.depth_ppm * model.participation_ppm // 10**12
