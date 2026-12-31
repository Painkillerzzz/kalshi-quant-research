"""扫描与账本对账：同一公告、同价同量，经正式回放逐笔入账后的费用与扫描给出的一致。

公告与盘口全部为合成。对账一致只说明两边口径相同，不证明公告真实，也不证明账户精度。
"""

from collections import defaultdict
from dataclasses import replace

import pytest
import test_replay_chain as chain
from test_ledger_book import USD, book, cash, deposit, feed, fill, reserve
from test_replay_chain import CASH, ENV
from test_structure import NO_SET, NOW, TICKERS, YES_SET, answered, basket, every, refee
from test_structure_replay import GRID, PAIR, Splitting, depth, played, same, scan_of

from kqr.catalog.types import PriceRange
from kqr.ledger.fees import charge, fee_segments_as_of
from kqr.sim.venue import SimVenue
from kqr.structure.costs import order_fee

SETS = {"yes": YES_SET, "no": NO_SET, "pair": PAIR}
BOOKS = {
    "yes": same(asks=((1230, 130), (1410, 300)), bids=((600, 1000),)),
    "no": same(asks=((9000, 1),), bids=((2570, 130), (2390, 300))),
    "pair": same(asks=((9000, 1),), bids=((6010, 130), (5590, 300))),
}


class Announced:
    """只有一份公告的费率查询。扫描与账本都从这里取，转换各走各的正式入口。"""

    def __init__(self, maker):
        self.answer = answered(refee(maker_multiplier=maker))

    def fee_as_of(self, *_):
        return self.answer

    def terms(self, precision):
        (only,) = fee_segments_as_of(self, ENV, self.answer.value.scope_ticker, "-", NOW, NOW + 1, NOW, precision)
        return only.terms


def reconciled(monkeypatch, name, precision, maker=None, venue=SimVenue):
    """返回（扫描的组合, 账本所用费率, 结清后的账户, 各合约逐笔的（自己一边价格, 数量, 净费））。"""
    announced = Announced(maker)
    terms, fee = announced.terms(precision), announced.answer.value
    contracts = every(fee_version_id=fee.fee_version_id, price_ranges=(PriceRange(0, 10_000, 10),))
    b = basket(scan_of(BOOKS[name], contracts=contracts, fees=fee, precisions_e6=(precision,)), *SETS[name])
    assert {x["fee_version_id"] for x in b["legs"]} == {terms.fee_version_id}
    monkeypatch.setattr(chain, "FEE", terms)
    account = played(SETS[name], BOOKS[name], b["count_e2"], GRID[0].yes, precision=precision, tick=10, venue_type=venue)
    paid = defaultdict(int)
    for e in account.ledger.entries:
        paid[e.cause_id] += dict(e.legs).get("fees", 0)
    legs = defaultdict(list)
    for f in sorted(account.fills, key=lambda f: f.exec_seq):
        legs[f.ticker].append((f.yes_price_e4 if f.outcome_side == "yes" else 10_000 - f.yes_price_e4, f.count_e2, paid[f.fill_id]))
    assert {t: sum(n for _, n, _ in x) for t, x in legs.items()} == {t: b["count_e2"] for t, _ in SETS[name]}
    return b, terms, account, legs


@pytest.mark.parametrize("maker", [None, "0"])
@pytest.mark.parametrize("precision", [100, 10_000])
@pytest.mark.parametrize("name", SETS)
def test_same_fills_cost_the_same_fill_by_fill(monkeypatch, name, precision, maker):
    b, terms, account, legs = reconciled(monkeypatch, name, precision, maker)
    for fills in legs.values():
        assert len(fills) == 2  # 每档一笔
        levels = [f[:2] for f in fills]
        assert [f[2] for f in fills] == [order_fee(levels[: i + 1], terms, precision) - order_fee(levels[:i], terms, precision) for i in range(2)]
    assert sum(f[2] for x in legs.values() for f in x) == b["fee_e6"] > 0
    assert cash(account.ledger, 0)[0] - CASH == b["net_by_state_e6"]["grid"]


@pytest.mark.parametrize("precision", [100, 10_000])
@pytest.mark.parametrize("name", SETS)
def test_shredded_fills_never_cost_more_than_the_declared_bound(monkeypatch, name, precision):
    b, _, account, legs = reconciled(monkeypatch, name, precision, venue=Splitting)
    assert all(len(x) > 10 for x in legs.values())
    paid = sum(f[2] for x in legs.values() for f in x)
    assert paid <= b["fee_upper_e6"]
    assert precision == 100 or paid > b["fee_e6"]  # 0.01 美元精度下拆单确实更贵；0.0001 时舍入差额可由返还抵平
    assert cash(account.ledger, 0)[0] - CASH == b["net_by_state_e6"]["grid"] - (paid - b["fee_e6"])  # 本金相同，差额全在费用


@pytest.mark.parametrize("precision", [100, 10_000])
def test_yes_and_its_complement_owe_the_same_model_fee(precision):
    """互补两边只在本金的舍入上可能不同，未取整的费用与成交费相同；扫描按自己一边的价格代入，结果须与账本一致。"""
    terms = Announced(None).terms(precision)
    for yes, count in ((1230, 137), (5000, 1), (9870, 1000)):
        a, b = (charge(terms, "taker", yes, count, -own * count, 0, precision) for own in (yes, 10_000 - yes))
        assert (a.model_fee_e6, a.trade_fee_e6) == (b.model_fee_e6, b.trade_fee_e6)
        assert (a.net_fee_e6, b.net_fee_e6) == tuple(order_fee([(own, count)], terms, precision) for own in (yes, 10_000 - yes))


@pytest.mark.parametrize("precision", [100, 10_000])
def test_maker_fill_is_free_only_when_the_announcement_says_zero(precision):
    unknown, zero = (replace(Announced(m).terms(precision), effective_from_ns=0) for m in (None, "0"))  # 生效起点放宽，只看费率
    assert (unknown.maker_rate, unknown.taker_rate) == (None, zero.taker_rate)

    b = book(deposit(), precision=precision)
    assert feed(b, reserve("O1", tif="gtc", fees=(unknown,)))[0].reason == "unknown_fee"
    assert cash(b) == (100 * USD, 0)

    # 下单时以为免费，成交时才知道挂单费率不明: 隔离，不得入账
    b = book(deposit(), reserve("O1", tif="gtc", fees=(zero,)), precision=precision)
    assert b.order("O1")
    held, entries = cash(b), len(b.entries)
    result = feed(b, fill("F1", "O1", 5400, 200, fee=unknown, role="maker"))[0]
    assert (result.status, result.reason) == ("quarantined", "unknown_fee")
    assert cash(b) == held and len(b.entries) == entries

    b = book(deposit(), reserve("O1", tif="gtc", fees=(zero,)), precision=precision)
    assert feed(b, fill("F1", "O1", 5400, 200, fee=zero, role="maker"))[0].status == "applied"
    assert sum(dict(e.legs).get("fees", 0) for e in b.entries) == 0 and sum(cash(b)) == 100 * USD - 5400 * 200


def test_all_names_are_covered():
    assert set(SETS) == set(BOOKS) and all(set(b) == set(TICKERS) for b in BOOKS.values())
