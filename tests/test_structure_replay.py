"""用正式回放、撮合与账本核对结构扫描给出的数字：各腿延迟、部分成交、撤退、盘口在到达前变化。

盘口全部为合成。下单的策略只存在于本测试，扫描本身不产生意图。结果只说明口径一致，不代表收益。
"""

import random
from dataclasses import replace

import pytest
from test_replay_chain import CASH, ENV, FEE, MS, LedgerAccount, cash
from test_structure import NO_SET, NOW, TICKERS, WEATHER, YES_SET, basket, every, excluded
from test_structure import run as scanned

from kqr.book.types import Book
from kqr.catalog.types import PriceRange
from kqr.core.visibility import Answer, Fact, FactTable
from kqr.ledger.book import Book as Ledger
from kqr.ledger.types import CashMove, Determination, Intent, MarketRef, SettlementPaid
from kqr.replay.api import Decision, Event, Kind, LatencyModel, Tier, TiePolicy
from kqr.replay.engine import ReplayConfig, replay
from kqr.sim.evidence import Grade
from kqr.sim.taker import FillModel, PriceGrid, standard_scenarios
from kqr.sim.venue import MarketRules, SimVenue
from kqr.structure.states import state_matrix

RULES = MarketRules(PriceGrid(((0, 10_000, 100),)), 1, NOW - 10**12, NOW + 5000 * MS)
REFS = {c.definition.ticker: MarketRef(c.definition.ticker, c.definition.event_ticker, c.definition.series_ticker, 0, 1, "binary_1usd") for c in WEATHER}
STATES = state_matrix(WEATHER)
GRID, GAPS = ([s for s in STATES if s.kind == kind] for kind in ("grid", "off_grid"))
PAIR = ((TICKERS[0], "no"), (TICKERS[1], "no"))


def depth(asks=((1500, 1000),), bids=((600, 1000),)):
    return Book(tuple(bids), tuple(asks), NOW - MS, NOW - MS, None, "snap", "lane")


class Basket:
    """第一个时刻各腿同时各发一张 IOC，限价为所需的最深一档；leave 时下一时刻按可见买盘全部卖出。"""

    strategy_id, version, config = "synthetic_basket", "test", {}

    def __init__(self, legs, books, count, leave):
        self.legs, self.books, self.count, self.leave = legs, books, count, leave

    def limit(self, ticker, side):
        left = self.count
        for price, n in self.books[ticker].asks if side == "yes" else self.books[ticker].bids:
            left -= n
            if left <= 0:
                return price
        raise AssertionError("深度不足")

    def decide(self, clock, state, account, params):
        def order(ticker, side, limit, count):
            return Intent(ENV, f"{ticker}:{clock.now_ns}", self.strategy_id, REFS[ticker], side, limit, count, "ioc", clock.now_ns, clock.now_ns + 900 * MS, ("syn",), None)

        if clock.now_ns == NOW:
            return Decision.submit(*(order(t, side, self.limit(t, side), self.count) for t, side in self.legs))
        if clock.now_ns == NOW + 1000 * MS and self.leave and account.filled:
            # 卖出 YES 即买入 NO，反之亦然；限价放到最宽，成交价由盘口决定
            return Decision.submit(*(order(t, "no" if side == "yes" else "yes", 100 if side == "yes" else 9900, account.filled[t]) for t, side in self.legs if account.filled.get(t)))
        return Decision.abstain("done")


class Account(LedgerAccount):
    def __init__(self, precision=100):
        super().__init__()
        self.ledger, self.filled, self.fills = Ledger(ENV, precision, False), {}, []
        self.ledger.apply(CashMove(ENV, "deposit", "external_flow", 0, CASH, "synthetic"), 0)
        self.config |= {"precision_e6": precision}

    def view(self, now_ns):
        return self

    def on_report(self, report, now_ns):
        super().on_report(report, now_ns)
        if report.kind == "fill":
            self.fills.append(report.body)
        if report.kind == "fill" and report.request_id.endswith(f":{NOW}"):
            self.filled[report.body.ticker] = self.filled.get(report.body.ticker, 0) + report.body.count_e2


class Splitting(SimVenue):
    """对手方零散：每笔成交随机拆成多笔，价位与总量不变。"""

    parts = 0

    def on_submission(self, submission, at_ns):
        out, rng = [], random.Random(submission.request_id)
        for report in super().on_submission(submission, at_ns):
            left, n = report.body.count_e2 if report.kind == "fill" else 0, 0
            if not left:
                out.append(report)
            while left:
                part = rng.randint(1, min(left, 40))
                name = f"{report.report_id}/{n}"
                out.append(replace(report, report_id=name, body=replace(report.body, fill_id=name, count_e2=part, exec_seq=report.body.exec_seq * 10_000 + n)))
                left, n, self.parts = left - part, n + 1, self.parts + 1
        return out


def played(legs, books, count, yes, changes=(), *, leave=False, jitter=0, seed=1, policy=TiePolicy.ADVERSE_FIRST, precision=100, tick=100, venue_type=SimVenue, model=FillModel()):
    """changes 为（毫秒, 合约, 新盘口），3 秒后才为本方所见。返回结清后的账户。"""
    seqs, events = dict.fromkeys(TICKERS, 0), []

    def add(ticker, kind, at, seen, payload, stream):
        seqs[ticker] += 1
        events.append(Event(f"{stream}:{ticker}", seqs[ticker], kind, (ENV, ticker), at, MS, seen, Tier.V1, f"{stream}:{ticker}:{seqs[ticker]}", payload))

    for t in TICKERS:
        add(t, Kind.BOOK, NOW - 100 * MS, NOW - 50 * MS, books[t], "book")
    for ms, t, new in sorted(changes, key=lambda c: c[:2]):
        add(t, Kind.BOOK, NOW + ms * MS, NOW + ms * MS + (50 if ms > 100 else 3000) * MS, new, "book")
    for t, won in zip(TICKERS, yes):
        add(t, Kind.RESULT, NOW + 6000 * MS, NOW + 6100 * MS, Determination(ENV, t, 0, 10_000 * won, NOW + 6000 * MS, "r"), "life")
        add(t, Kind.FUNDS_AVAILABLE, NOW + 7000 * MS, NOW + 7100 * MS, SettlementPaid(ENV, t, 0, NOW + 7000 * MS, "p"), "life")
    seen = FactTable(Fact((ENV, "book", e.entity[1]), (e.source_seq,), e.payload, e.evidence_id, e.available_at_ns, "V1", e.available_at_ns) for e in events if e.kind is Kind.BOOK)
    cfg = ReplayConfig(ENV, NOW, NOW + 9000 * MS, 1000 * MS, LatencyModel(10 * MS, 40 * MS * model.delay_multiplier, 30 * MS * model.delay_multiplier, jitter_ns=jitter * MS), policy, seed, {}, {"book": "0" * 64}, "test")
    account = Account(precision)
    rules = replace(RULES, grid=PriceGrid(((0, 10_000, tick),)))
    replay(cfg, events, {"book": seen}, Basket(legs, books, count, leave), venue_type(data_environment=ENV, rules=lambda *_: rules, grade=lambda *_: Grade.C, model=model), account)
    account.ledger.audit()
    assert cash(account.ledger)[1] == 0 and account.ledger.positions() == {}
    return account


def play(*args, **kw):
    """返回（最终现金变动, 各腿成交量）。"""
    account = played(*args, **kw)
    return cash(account.ledger)[0] - CASH, account.filled


def scan_of(books, **kw):
    return scanned({t: Answer(b, None, "syn-book", NOW - MS, "V1") for t, b in books.items()}, **{"query": None} | kw)


def same(**kw):
    return {t: depth(**kw) for t in TICKERS}


def test_fee_and_precision_match_the_scan():
    """两边使用同一费率与精度，下面的比较才有意义。"""
    assert FEE.taker_rate == "0.07" and LedgerAccount().config["precision_e6"] == 100


@pytest.mark.parametrize("legs, books", [
    (YES_SET, same()), (YES_SET, same(asks=((1400, 300), (1500, 700)))), (NO_SET, same(asks=((9000, 1),), bids=((2500, 1000),))),
    (PAIR, same(asks=((9000, 1),), bids=((6000, 200), (5500, 800)))),
])  # fmt: skip
def test_settled_cash_equals_the_scan_for_every_result(legs, books):
    b = basket(scan_of(books), *legs)
    got = {kind: min(play(legs, books, b["count_e2"], s.yes)[0] for s in states) for kind, states in (("grid", GRID), ("off_grid", GAPS))}
    assert got == {kind: b["net_by_state_e6"][kind] for kind in got}


def test_one_filled_leg_held_or_sold_costs_what_the_scan_says():
    """其余五腿在到达前撤光。持有、按可见买盘卖出、只剩一半且差一档三种结局。"""
    books = same()
    b = basket(scan_of(books), *YES_SET)
    size = b["count_e2"]
    gone = [(20, t, depth(asks=((9000, 1),))) for t in TICKERS[1:]]
    lost = (0,) * len(TICKERS)
    single = b["paths"]["single_leg"][0]
    held, filled = play(YES_SET, books, size, lost, gone)
    assert filled == {TICKERS[0]: size} and held == single["hold_worst_e6"]
    assert play(YES_SET, books, size, lost, gone, leave=True)[0] == single["exit_e6"]["visible"]
    thin = (500, TICKERS[0], depth(bids=((500, size // 2),)))
    assert play(YES_SET, books, size, lost, [*gone, thin], leave=True)[0] == single["exit_e6"]["stressed"]


def test_top_level_replaced_by_deeper_size_still_respects_the_floor():
    """到达前第一档撤走、第二档补量：同一张限价单全部成交在限价，付出多于决策时的阶梯。"""
    books = same(asks=((900, 100), (1000, 900)))
    b = basket(scan_of(books, exclusions=excluded("off_grid", "no_data", "split", "refund", "non_atomic")), *YES_SET)
    assert b["count_e2"] == 1000
    moved = [(20, t, depth(asks=((1000, 1000),))) for t in TICKERS]
    net, filled = play(YES_SET, books, 1000, GRID[0].yes, moved)
    assert set(filled.values()) == {1000} and net < b["net_by_state_e6"]["grid"]
    assert b["floor_net_e6"] <= net


def test_floor_holds_when_every_leg_fills_after_random_moves():
    """各腿都成交、只有价位与拆单变化时，给足依据的最低净额仍成立。"""
    rng, worse = random.Random(9), 0
    for i in range(40):
        books = {t: depth(asks=((p := rng.choice([700, 900]), rng.randint(20, 200)), (p + 100 * rng.randint(1, 3), 1000))) for t in TICKERS}
        b = basket(scan_of(books, exclusions=excluded("off_grid", "no_data", "split", "refund", "non_atomic")), *YES_SET)
        changes = [(20, t, depth(asks=tuple((p, 2000) for p, _ in books[t].asks[-1:]))) for t in TICKERS if rng.random() < 0.7]
        net, filled = play(YES_SET, books, b["count_e2"], rng.choice(GRID).yes, changes, jitter=40, seed=i)
        if all(filled.get(t) == b["count_e2"] for t in TICKERS):
            assert b["floor_net_e6"] <= net
            worse += net < b["net_by_state_e6"]["grid"]
    assert worse > 5


FINE = every(price_ranges=(PriceRange(0, 10_000, 10),))
ALL_BUT_PATHS = ("off_grid", "no_data", "split", "refund", "non_atomic")


@pytest.mark.parametrize("precision", [100, 10_000])
def test_floor_holds_for_subpenny_prices_and_shredded_fills(precision):
    """价位到 0.001 美元，整单被拆成 0.01 至 0.40 张的零散成交，账本精度取两种账户。"""
    rng, dearer = random.Random(precision), 0
    for i in range(12):
        books = {t: depth(asks=((p := rng.randrange(700, 1100, 10), rng.randint(20, 200)), (p + 10 * rng.randint(1, 9), 400)), bids=((610, 1000),)) for t in TICKERS}
        b = basket(scan_of(books, contracts=FINE, precisions_e6=(precision,), exclusions=excluded(*ALL_BUT_PATHS)), *YES_SET)
        changes = [(20, t, depth(asks=((books[t].asks[-1][0], 2000),), bids=())) for t in TICKERS if rng.random() < 0.5]
        net, filled = play(YES_SET, books, b["count_e2"], rng.choice(GRID).yes, changes, precision=precision, tick=10, venue_type=Splitting)
        assert filled == dict.fromkeys(TICKERS, b["count_e2"])
        assert b["floor_net_e6"] <= net
        dearer += net < b["net_by_state_e6"]["grid"]
    assert dearer > 5  # 拆单与变价确实使结果差于情景值


def test_whole_and_shredded_fills_differ_only_by_rounding():
    """同样的价位与数量，拆单只改变费用舍入，差额不超过两种费用之差。"""
    books = {t: depth(asks=((1230, 400),), bids=()) for t in TICKERS}
    b = basket(scan_of(books, contracts=FINE, precisions_e6=(10_000,)), *YES_SET)
    whole, shredded = (play(YES_SET, books, b["count_e2"], GRID[0].yes, precision=10_000, tick=10, venue_type=v)[0] for v in (SimVenue, Splitting))
    assert whole == b["net_by_state_e6"]["grid"]
    assert 0 < whole - shredded <= b["fee_upper_e6"] - b["fee_e6"]


def test_one_missing_leg_is_a_path_not_a_margin():
    """一腿未成、其余拆单且改按深档成交。全成支出差分项相加守恒；路径下界另算，不能由它从情景净额推出。"""
    books = {t: depth(asks=((900, 100), (1000, 900)), bids=()) for t in TICKERS}
    b = basket(scan_of(books, exclusions=excluded("off_grid", "no_data", "split", "refund")), *YES_SET)
    size, margin = b["count_e2"], b["full_fill_margin_e6"]
    assert size == 1000
    everyone = [(20, t, depth(asks=((1000, 2000),), bids=())) for t in TICKERS]
    full = play(YES_SET, books, size, GRID[0].yes, everyone, venue_type=Splitting)[0]
    grid = b["net_by_state_e6"]["grid"]
    assert grid - sum(margin.values()) <= full <= grid - margin["price_move"]  # 变价已实际发生，拆单只再多付舍入

    won = GRID[0].yes.index(1)
    missing = [c if c[1] != TICKERS[won] else (20, c[1], depth(asks=(), bids=())) for c in everyone]
    net, filled = play(YES_SET, books, size, GRID[0].yes, missing, venue_type=Splitting)
    assert set(filled.values()) == {size} and set(TICKERS) - set(filled) == {TICKERS[won]}  # 恰是中奖的一腿没有成交
    assert b["floor_net_e6"] <= net < 0 < grid - sum(margin.values())


def test_floor_holds_for_random_moves_latency_and_partial_fills():
    """整点结算下，任意到达次序与盘口变化都不低于扫描给出的最低净额；不交易为零。"""
    rng, partial, below = random.Random(5), 0, 0
    for i in range(60):
        books = {t: depth(asks=((p := rng.choice([800, 1100, 1300]), rng.randint(100, 900)), (p + 100 * rng.randint(1, 3), 1000))) for t in TICKERS}
        b = basket(scan_of(books, exclusions=excluded("off_grid", "no_data", "split", "refund")), *YES_SET)
        changes = [(rng.randint(1, 90), t, depth(asks=((rng.choice([700, 1200, 1400, 1600]), rng.randint(1, 1500)), (1700, 2000)))) for t in TICKERS if rng.random() < 0.6]
        net, filled = play(YES_SET, books, b["count_e2"], rng.choice(GRID).yes, changes, jitter=40, seed=i, policy=rng.choice(list(TiePolicy)))
        assert b["floor_net_e6"] <= net
        partial += any(filled.get(t, 0) < b["count_e2"] for t in TICKERS)
        below += net < 0
    assert partial > 10 and below > 5  # 确实覆盖了部分成交与亏损


@pytest.mark.parametrize("name", standard_scenarios(FillModel()))
def test_floor_holds_under_each_stress_scenario(name):
    """延迟加倍、可见量减半、恶化一档及联合：成交变少或变贵，持有到结算仍不低于扫描给出的最低净额。"""
    rng, short, dearer = random.Random(11), 0, 0
    for i in range(12):
        books = {t: depth(asks=((p := rng.choice([800, 1100, 1300]), rng.randint(100, 900)), (p + 100 * rng.randint(1, 3), 1000))) for t in TICKERS}
        b = basket(scan_of(books, exclusions=excluded("off_grid", "no_data", "split", "refund")), *YES_SET)
        changes = [(60, t, depth(asks=((books[t].asks[-1][0], 2000),))) for t in TICKERS if rng.random() < 0.5]
        yes = rng.choice(GRID).yes
        base, stressed = (play(YES_SET, books, b["count_e2"], yes, changes, seed=i, model=m) for m in (FillModel(), standard_scenarios(FillModel())[name]))
        assert b["floor_net_e6"] <= min(base[0], stressed[0])
        short += sum(stressed[1].values()) < sum(base[1].values())
        dearer += stressed != base
    assert (dearer > 0) == (name != "base")  # 情景确实改变了结果
    assert short > 0 or name in ("base", "latency_x2")


def test_never_trading_beats_a_broken_basket():
    """无交易基线为零；五腿落空而该腿未中时，组合净亏全部本金与费用。"""
    books = same()
    gone = [(20, t, depth(asks=((9000, 1),))) for t in TICKERS[1:]]
    assert play((), books, 0, GRID[0].yes)[0] == 0 > play(YES_SET, books, 1000, (0,) * len(TICKERS), gone)[0]
