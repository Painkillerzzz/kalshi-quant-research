"""扫描与账本对账：同一公告、同价同量，经正式回放逐笔入账后的费用与扫描给出的一致。

公告与盘口全部为合成。对账一致只说明两边口径相同，不证明公告真实，也不证明账户精度。
"""

from collections import defaultdict
from dataclasses import replace
from types import SimpleNamespace

import pytest
import test_replay_chain as chain
from test_ledger_book import USD, book, cash, deposit, feed, fill, reserve
from test_replay_chain import CASH, ENV
from test_structure import NO_SET, NOW, TICKERS, YES_SET, answered, basket, every, refee
from test_structure_evidence import ENV as KEPT
from test_structure_evidence import EVENT, SERIES, TICKERS as KEPT_TICKERS
from test_structure_evidence import SCHEDULE, S, T0, anonymous, look, morning, replay, yes_set  # noqa: F401  replay 是夹具
from test_structure_replay import GRID, PAIR, Splitting, depth, played, same, scan_of

from kqr.catalog.fees import FeeTable
from kqr.catalog.types import PriceRange
from kqr.ledger.book import Book as Ledger
from kqr.ledger.fees import charge, fee_segments_as_of, terms_as_of
from kqr.ledger.types import CashMove, Fill, FillBooking, Intent, MarketRef, Reserve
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


# 公告变更: 扫描与账本都从同一份留存记录查费率，金额另由手算核对

HALF, DOUBLE = ("half", 0.5, 150), ("double", 2, 300)
# 每腿 10 张、价 0.20: 模型费 0.07 × 乘数 × 10 × 0.2 × 0.8 = 0.112 × 乘数，本金恰好落在精度上，净费即向上取整
BY_HAND = {("1", 100): 112_000, ("0.5", 100): 56_000, ("2", 100): 224_000, ("1", 10_000): 120_000, ("0.5", 10_000): 60_000, ("2", 10_000): 230_000}


def booked(fees, decided, traded, precision):
    """四腿各一笔。没有费率则为 None。

    两个时间口径: 预留只用决策时刻已公布的费率；实付按成交时刻有效、且到成交时刻为止已公布的费率，决策时未必知道。
    """
    ledger = Ledger(KEPT, precision, True)
    ledger.apply(CashMove(KEPT, "D", "external_flow", 0, CASH, "ev"), T0)
    at, end, versions = T0 + decided * S, T0 + 400 * S, set()
    for t in KEPT_TICKERS:
        intent = Intent(KEPT, t, "S", MarketRef(t, EVENT, SERIES, 0, 1, "binary_1usd"), "yes", 2000, 1000, "ioc", at, end, ("syn",), None)
        got = ledger.apply(Reserve(intent, terms_as_of(fees, KEPT, SERIES, EVENT, at, end, at, precision), False, "ev"), at)
        if got.status != "applied":
            assert got.reason == "unknown_fee" and cash(ledger, 0) == (CASH, 0)
            return None
    reserved = {t: ledger.order(t).reserved_e6 for t in KEPT_TICKERS}
    when = T0 + traded * S
    for i, t in enumerate(KEPT_TICKERS):
        (terms,) = terms_as_of(fees, KEPT, SERIES, EVENT, when, when, when, precision)
        versions.add(terms.fee_version_id)
        assert ledger.apply(FillBooking(Fill(KEPT, t, t, t, "yes", 2000, 1000, "taker", when, i, "ev"), terms), when).status == "applied"
    paid = [p.trade_fee_e6 + p.rounding_e6 - p.rebate_e6 for p in ledger.postings().values()]
    moved = sum(p.cash_e6 for p in ledger.postings().values())
    assert cash(ledger, 0) == (CASH + moved, 0)
    return SimpleNamespace(versions=versions, paid=paid, moved=moved, reserved=reserved, incidents=[i.code for i in ledger.incidents()])


def two_announcements():
    """费率 1，已公告 150 秒起减半；120 秒时才公告 300 秒起加倍。"""
    day = morning(HALF)
    return day.fees(120, HALF, DOUBLE)


@pytest.mark.parametrize("precision", [100, 10_000])
def test_each_side_of_a_change_uses_the_version_in_effect_and_visible_then(replay, precision):  # noqa: F811
    tables = replay(two_announcements())[1]
    seen = set()
    for at, multiplier in ((100, "1"), (149, "1"), (150, "0.5"), (299, "0.5"), (300, "2")):
        b = yes_set(look(tables, at, precisions_e6=(precision,)))
        got = booked(tables[2], at, at, precision)
        assert not got.incidents and got.versions == {x["fee_version_id"] for x in b["legs"]}, at
        assert got.paid == [BY_HAND[multiplier, precision]] * 4 and b["fee_e6"] == sum(got.paid), at
        assert got.moved == -(8_000_000 + sum(got.paid)) == b["net_by_state_e6"]["grid"] - 10_000_000, at
        seen |= got.versions
    assert len(seen) == 3


def test_revision_unseen_at_decision_time_never_changes_the_scan(replay):  # noqa: F811
    """决策后同一公告改为提前到决策时刻之前生效且费率更高，原扫描不变；知道以后才按新版计。"""
    before = replay(morning(HALF), "before")[1]
    revised = replay(morning(HALF).fees(120, ("half", 3, 90)), "revised")[1]
    assert anonymous(look(before, 100)) == anonymous(look(revised, 100))
    now = [yes_set(look(tables, 121, precisions_e6=(100,)))["fee_e6"] for tables in (before, revised)]
    assert now == [4 * 112_000, 4 * 336_000]


def test_missing_announcement_is_unknown_for_both_never_free(replay):  # noqa: F811
    contracts, books, _ = replay(morning())[1]
    tables = contracts, books, FeeTable([], SCHEDULE)
    report = look(tables, 100)
    assert set(report["unusable"].values()) == {"fee_not_yet_available"} and not report["baskets"]
    assert booked(tables[2], 100, 100, 100) is None


def test_fill_after_an_announced_rise_can_exceed_the_declared_bound_so_it_blocks(replay):  # noqa: F811
    """决策时已知稍后加价。成交拖过生效时刻便按新价收，费用上界不再成立，因此不得认证。"""
    tables = replay(two_announcements())[1]
    b = yes_set(look(tables, 299, precisions_e6=(100,)))
    late = booked(tables[2], 299, 301, 100)
    assert sum(late.paid) == 4 * 224_000 > b["fee_upper_e6"]
    assert "fee_change_scheduled" in b["blocking"] and {x["fee_effective_to_ns"] for x in b["legs"]} == {T0 + 300 * S}
    after = yes_set(look(tables, 300, precisions_e6=(100,)))
    assert "fee_change_scheduled" not in after["blocking"] and {x["fee_effective_to_ns"] for x in after["legs"]} == {None}


@pytest.mark.parametrize("precision", [100, 10_000])
def test_rise_announced_after_the_decision_is_paid_and_reported_without_rewriting_it(replay, precision):  # noqa: F811
    """100 秒决策，120 秒才公布 130 秒起加倍，140 秒成交。决策时无从知道，扫描与预留都不变；实付按新价，账本记为异常。"""
    calm, risen = replay(morning(), "calm")[1], replay(morning().fees(120, ("rise", 2, 130)), "risen")[1]
    before, after = (look(tables, 100, precisions_e6=(precision,)) for tables in (calm, risen))
    assert anonymous(before) == anonymous(after)
    b = yes_set(after)
    assert "fee_change_scheduled" not in b["blocking"] and b["fee_e6"] == 4 * BY_HAND["1", precision]

    planned, actual = (booked(tables[2], 100, 140, precision) for tables in (calm, risen))
    assert planned.reserved == actual.reserved
    assert planned.versions == {x["fee_version_id"] for x in b["legs"]} and planned.versions.isdisjoint(actual.versions)
    assert planned.paid == [BY_HAND["1", precision]] * 4 and actual.paid == [BY_HAND["2", precision]] * 4
    assert planned.moved - actual.moved == 4 * (BY_HAND["2", precision] - BY_HAND["1", precision])
    assert planned.incidents == [] and actual.incidents == ["fee_above_reserved"] * 4


def test_every_set_and_market_has_a_book():
    assert set(SETS) == set(BOOKS) and all(set(b) == set(TICKERS) for b in BOOKS.values())
