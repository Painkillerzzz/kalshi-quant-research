"""结构扫描 → 正式回放与账本 → 研究评估导出：三处的费用、净额与成交率须是同一组数字。

盘口、费率与结算全部为合成。下单只存在于测试，扫描不产生意图。数字一致只说明口径相同，不代表收益。
"""

from dataclasses import replace

import pytest
from test_structure import FEE, TICKERS, WEATHER, YES_SET, basket, excluded
from test_structure_replay import GAPS, GRID, scan_of
from test_structure_replay import depth as quoted
from test_trading_export import ENV, D, H, World, report

from kqr.ledger.types import Intent, MarketRef

UNCOVERED = next(s for s in GAPS if not any(s.yes))  # 结算值落在两桶之间，六腿都不中
BEFORE = ((1200, 130), (1400, 300))
LIMIT, EVENT = 1400, WEATHER[0].definition.event_ticker
REFS = {t: MarketRef(t, EVENT, FEE.scope_ticker, 0, 1, "binary_1usd") for t in TICKERS}


def scanned():
    b = basket(scan_of({t: quoted(asks=BEFORE, bids=()) for t in TICKERS}, exclusions=excluded("off_grid", "no_data", "split", "refund")), *YES_SET)
    assert b["count_e2"] == 430
    return b


def traded(yes, count, *, copies=1, gone=()):
    """1 时出现扫描所见的盘口，2 时各腿同时下 IOC；gone 中的合约在到达前撤光。次日公布结果并到账。"""
    w = World(fee=replace(FEE, effective_from_ns=-D))
    for t in TICKERS:
        w.show(H, asks=BEFORE, ticker=t)
    for t in gone:
        w.show(2 * H - 1, asks=(), ticker=t)
    for n in range(copies):
        for t in TICKERS:
            w.plan.setdefault(2 * H, []).append(Intent(ENV, f"{t}#{n}", "S", REFS[t], "yes", LIMIT, count, "ioc", 2 * H, 3 * H, ("syn",), None))
    for t, won in zip(TICKERS, yes):
        w.settle(D + H, 10_000 * won, t)
    run = w.export()
    assert {p.group_id for p in run.positions} == {EVENT}  # 同一事件的各腿是同一组，不当作彼此独立的样本
    return run, report(run)


@pytest.mark.parametrize("state, kind", [(GRID[0], "grid"), (GRID[-1], "grid"), (UNCOVERED, "off_grid")])
def test_evaluation_reports_the_cost_and_net_the_scan_stated(state, kind):
    b = scanned()
    run, r = traded(state.yes, b["count_e2"])
    assert sum(p.cost_e6 for p in run.positions) == b["gross_e6"] + b["fee_e6"]
    assert sum(p.net_e6 for p in run.positions) == r.net_total_e6 == b["net_by_state_e6"][kind]
    assert (r.fill_rate, r.open_positions, r.valuation_gap_e6, r.issues) == (1.0, 0, 0, ())
    assert r.net_without_top_group_e6 == min(r.net_total_e6, 0)  # 只有一组：盈利时去掉它就什么也不剩


def test_a_missing_leg_shows_as_unfilled_and_respects_the_path_floor():
    """中奖的一腿没有成交: 成交率照实下降，亏损不低于扫描的路径下界。"""
    b, yes = scanned(), GRID[0].yes
    winner = TICKERS[yes.index(1)]
    run, r = traded(yes, b["count_e2"], gone=(winner,))
    assert {o.market for o in run.orders if not o.filled_e2} == {winner} and r.fill_rate == pytest.approx(5 / 6)
    assert b["floor_net_e6"] <= r.net_total_e6 < 0 < b["net_by_state_e6"]["grid"]


def test_the_same_depth_cannot_fill_two_baskets():
    """扫描每次都从完整盘口算起。同一时刻下两套时，第二套没有深度可用，合计只得一套的结果。"""
    b, yes = scanned(), GRID[0].yes
    run, r = traded(yes, b["count_e2"], copies=2)
    assert {o.filled_e2 for o in run.orders if o.intent_id.endswith("#1")} == {0}
    assert r.fill_rate == 0.5 and r.net_total_e6 == b["net_by_state_e6"]["grid"]
    assert r.capacity_e2 == len(TICKERS) * (130 + 300) // 2  # 参与率上限 0.5，容量也只计一次
