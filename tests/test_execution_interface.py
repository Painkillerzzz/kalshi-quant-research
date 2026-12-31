import pytest

from kqr.sim.execution.interface import (
    ArrivalQuote,
    DepthBook,
    Grade,
    MarketRules,
    OrderRequest,
    PriceGrid,
    ReportKind,
    Side,
    TimeInForce,
)

TAPERED = PriceGrid(((0, 1000, 10), (1000, 9000, 100), (9000, 10000, 10)))


def test_网格只接受区间内的合法档位():
    assert [p for p in (0, 5, 10, 990, 1000, 1010, 5500, 9000, 9010, 9990, 10000) if TAPERED.contains(p)] == [
        10, 990, 1000, 5500, 9000, 9010, 9990]


def test_跨区间移动按所在区间的步长():
    assert TAPERED.shift(990, 1) == 1000
    assert TAPERED.shift(1000, 1) == 1100
    assert TAPERED.shift(1000, -1) == 990
    assert TAPERED.shift(9000, 1) == 9010
    assert TAPERED.shift(8900, 2) == 9010


def test_移出价格范围返回空值():
    assert TAPERED.shift(9990, 1) is None
    assert TAPERED.shift(10, -1) is None


def test_从非法档位移动报错():
    with pytest.raises(ValueError):
        TAPERED.shift(5550, 1)


@pytest.mark.parametrize("ranges", [(), ((0, 1000, 0),), ((1000, 0, 10),), ((0, 1000, 10), (900, 2000, 10)), ((0, 1005, 10),)])
def test_畸形网格被拒绝(ranges):
    with pytest.raises(ValueError):
        PriceGrid(ranges)


def test_由合约定义版本构造规则():
    rules = MarketRules.from_contract_version({
        "ticker": "SYN-A", "exchange_index": 2, "open_time": "2030-01-01T14:45:00Z", "close_time": "2030-01-01T15:00:00Z",
        "price_ranges": [{"start": "0.0000", "end": "1.0000", "step": "0.0100"}], "count_step_e2": 100,
        "definition_sha256": "d" * 64})
    assert (rules.market, rules.exchange_index, rules.count_step_e2) == ("SYN-A", 2, 100)
    assert rules.close_ns - rules.open_ns == 15 * 60 * 10**9
    assert rules.grid.contains(5500) and not rules.grid.contains(5550)


def test_盘口按价优给出两侧且查量不依赖遍历():
    book = DepthBook("SYN-A", as_of_ns=5, evidence_id="e1", bids={5200: 100, 5300: 200}, asks={5600: 300, 5400: 200})
    assert list(book.levels(Side.BID)) == [(5300, 200), (5200, 100)]
    assert list(book.levels(Side.ASK)) == [(5400, 200), (5600, 300)]
    assert book.quantity(Side.ASK, 5600) == 300
    assert book.quantity(Side.ASK, 5500) == 0


@pytest.mark.parametrize("bad", [{0: 1}, {10000: 1}, {5000: 0}, {5000: -1}, {5000.0: 1}, {5000: 1.5}, {5000: True}])
def test_盘口拒绝越界价格与非正或非整数数量(bad):
    with pytest.raises(ValueError):
        DepthBook("SYN-A", as_of_ns=0, evidence_id="e", asks=bad)


def test_无效盘口必须写明原因():
    with pytest.raises(ValueError):
        DepthBook("SYN-A", as_of_ns=0, evidence_id="e", valid=False)


def request(**kw):
    base = dict(client_order_id="c1", market="SYN-A", side=Side.BID, limit_yes_price_e4=5500, count_e2=400, tif=TimeInForce.IOC)
    return OrderRequest(**(base | kw))


@pytest.mark.parametrize("kw", [{"count_e2": 0}, {"count_e2": 1.0}, {"limit_yes_price_e4": 0}, {"limit_yes_price_e4": 10000},
                                {"client_order_id": ""}, {"side": "bid2"}, {"tif": "day"}])
def test_委托构造时拒绝畸形字段(kw):
    with pytest.raises(ValueError):
        request(**kw)


def test_只有_gtc_可以带到期时刻():
    assert request(tif=TimeInForce.GTC, expires_ns=9).expires_ns == 9
    with pytest.raises(ValueError):
        request(expires_ns=9)


def test_证据等级可比较且最低档可取():
    assert min(Grade.C, Grade.B, Grade.A) is Grade.A
    assert Grade.UNUSABLE < Grade.A


def test_回报种类固定():
    assert {k.value for k in ReportKind} == {"accepted", "fill", "rested", "canceled", "rejected", "cancel_rejected"}


def test_到达报价取两侧最优并带证据():
    book = DepthBook("SYN-A", as_of_ns=5, evidence_id="e1", bids={5200: 100, 5300: 200}, asks={5600: 300})
    assert ArrivalQuote.of(book) == ArrivalQuote((5300, 200), (5600, 300), 5, "e1", None)
    assert ArrivalQuote.of(DepthBook("SYN-A", as_of_ns=5, evidence_id="e1")) == ArrivalQuote(None, None, 5, "e1", None)


def test_盘口无效或没有时到达报价为空并写明原因():
    bad = DepthBook("SYN-A", as_of_ns=5, evidence_id="e1", asks={5600: 300}, valid=False, invalid_reason="gap")
    assert ArrivalQuote.of(bad) == ArrivalQuote(None, None, 5, "e1", "gap")
    assert ArrivalQuote.of(None) == ArrivalQuote(None, None, None, None, "no_book")
