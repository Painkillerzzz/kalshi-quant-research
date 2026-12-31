"""交易评估：只读账本导出的净值与持仓，逐项手算；亏损与停牌样本不得消失。"""

import dataclasses
import random
from dataclasses import replace

import pytest

from kqr.research.experiment import Resampling
from kqr.research.trading import EquityPoint, FillPoint, OrderOutcome, PositionOutcome, TradingRun, Valuation, evaluate, metrics, with_extra_cost

H = 3_600 * 10**9
D = 24 * H
M = 10**6
RS = Resampling(0, 1, 1000, 7)


def make(daily, *, orders=(), hold=6 * H, cost=10 * M):
    """每天一笔持仓，当天 12 时平仓入账。"""
    eq, pts, pos = 1000 * M, [EquityPoint(0, 1000 * M, 1000 * M, 0)], []
    for d, x in enumerate(daily):
        eq += x
        pts.append(EquityPoint(d * D + 12 * H, eq, eq, 0))
        if x:
            pos.append(PositionOutcome(f"M{d}", f"G{d}", d * D + 12 * H - hold, d * D + 12 * H, cost, x))
    return TradingRun("digest", "inputs", 0, len(daily) * D, tuple(pts), tuple(pos), tuple(orders), (), ())


def order(name, requested, filled, visible, *, market=None, book_id=None, reason=None, side="yes", before=0, takes=None):
    """visible 为各档，或只有一档时的数量；默认各意图在不同市场，成交都在第一档。"""
    levels = visible if visible is None or isinstance(visible, tuple) else ((5000, visible),) if visible else ()
    takes = takes if takes is not None else ((5000, filled, before),) if filled else ()
    return OrderOutcome(name, market or name, side, book_id or f"b-{name}" if levels else None, requested, filled, levels, takes, reason)


def ev(run, **kw):
    return evaluate(run, RS, **({"alpha": 0.05, "attempts": 1, "max_participation": "0.5"} | kw))


def test_hand_computed_path():
    r = ev(make([10 * M, -30 * M, 0, 25 * M]))
    assert r.daily_net_e6 == (10 * M, -30 * M, 0, 25 * M)
    assert (r.net_total_e6, r.max_drawdown_e6, r.worst_day_e6) == (5 * M, 30 * M, -30 * M)


def test_initial_loss_counts_as_drawdown():
    assert ev(make([-7 * M, 0])).max_drawdown_e6 == 7 * M


def test_intraday_trough_is_not_hidden_by_the_daily_close():
    run = make([0, 0])
    dip = dataclasses.replace(run, equity=(run.equity[0], EquityPoint(3 * H, 940 * M, 940 * M, 0), *run.equity[1:]))
    assert ev(dip).max_drawdown_e6 == 60 * M and ev(dip).worst_day_e6 == 0


def test_deposits_are_not_profit():
    run = make([0, 0])
    funded = dataclasses.replace(run, equity=(run.equity[0], EquityPoint(5 * H, 1500 * M, 1500 * M, 500 * M), EquityPoint(D, 1500 * M, 1500 * M, 500 * M)))
    assert ev(funded).net_total_e6 == 0


def test_missing_quotes_use_the_low_value_and_report_the_gap():
    """停牌持仓按下界计入，损失保留；上下界之差单列。"""
    run = make([0, 0])
    halted = dataclasses.replace(
        run,
        equity=(run.equity[0], EquityPoint(D + H, 990 * M, 1005 * M, 0)),
        positions=(PositionOutcome("M", "G", D, None, 10 * M, -10 * M),),
    )
    r = ev(halted)
    assert (r.net_total_e6, r.valuation_gap_e6, r.open_positions) == (-10 * M, 15 * M, 1)


def test_positions_must_reconcile_with_equity():
    run = make([10 * M, 0])
    with pytest.raises(ValueError, match="不符"):
        ev(dataclasses.replace(run, positions=()))


def test_fill_rate_and_capacity():
    orders = (order("a", 400, 200, 1000, reason="depth"), order("b", 100, 0, 0, reason="book_invalid"), order("c", 100, 100, 100))
    r = ev(make([M, M], orders=orders))
    assert r.fill_rate == pytest.approx(0.5)
    assert r.unfilled == {"book_invalid": 1, "depth": 1}
    assert r.max_participation == 1.0
    assert r.capacity_e2 == 550


def test_occupied_capital_and_return():
    """两天里每天占用 10 美元 6 小时，时间平均 2.5 美元。"""
    r = ev(make([M, M]))
    assert r.mean_occupied_e6 == pytest.approx(2.5 * M)
    assert r.peak_occupied_e6 == 10 * M
    assert r.return_on_occupied_capital == pytest.approx(0.8)
    assert r.mean_holding_ns == 6 * H


def test_concentration_exposes_one_lucky_event():
    r = ev(make([100 * M, -2 * M, -3 * M, 5 * M]))
    assert r.top_group_share == pytest.approx(100 / 110)
    assert r.net_without_top_group_e6 == 0


def test_metrics_feed_the_registered_criteria():
    rng = random.Random(1)
    m = metrics(ev(make([int(rng.gauss(2, 1) * M) for _ in range(60)])))
    assert float(m["net_daily_mean_lower_e6"]) > 0
    assert 40 < float(m["effective_blocks"]) <= 60
    assert m["worst_loss_e6"] == m["max_drawdown_e6"]


def test_correction_lowers_the_bound():
    rng = random.Random(2)
    run = make([int(rng.gauss(0.3, 1) * M) for _ in range(60)])
    assert metrics(ev(run, attempts=50))["attempts"] == "50"
    assert ev(run, attempts=50).daily_mean.lower < ev(run).daily_mean.lower


def test_no_orders_and_no_trades_do_not_fake_a_rate():
    m = metrics(ev(make([0, 0, 0])))
    assert "fill_rate" not in m and "return_on_occupied_capital" not in m and "top_group_share" not in m
    assert m["net_total_e6"] == "0"


@pytest.mark.parametrize("change", [{"end_ns": D + 1}, {"start_ns": 1}, {"ledger_digest": ""}, {"input_digest": ""}])
def test_partial_days_and_missing_ledger_are_refused(change):
    with pytest.raises(ValueError):
        dataclasses.replace(make([M, M]), **change)


@pytest.mark.parametrize("bad", [float("nan"), 1.5, True])
def test_ledger_exports_must_be_exact_integers(bad):
    for build in (
        lambda: EquityPoint(0, bad, 1, 0),
        lambda: PositionOutcome("M", "G", 0, 1, 1, bad),
        lambda: order("a", 1, bad, 1),
    ):
        with pytest.raises(ValueError):
            build()


@pytest.mark.parametrize("filled, available", [(1, 0), (101, 100)])
def test_fills_beyond_visible_depth_are_refused(filled, available):
    """G5-EVAL-03：吃单撮合受可见深度限制，超出即数据有误。"""
    with pytest.raises(ValueError, match="深度"):
        order("a", 200, filled, available)


def test_fills_without_a_depth_limit_are_marked_as_not_estimable():
    orders = (order("a", 100, 50, None), order("b", 100, 20, 100))
    r = ev(make([M, M], orders=orders))
    assert (r.depth_unknown, r.max_participation, r.capacity_e2) == (1, None, None)
    assert r.fill_rate == pytest.approx(0.35)


SAME = dict(market="M", book_id="b")


def test_two_intents_cannot_both_use_the_same_depth():
    """G5-EVAL-04：先后各 80，后者须承认先前的 80，承认后又超出公开的 100。"""
    with pytest.raises(ValueError, match="重复使用"):
        make([M, M], orders=(order("a", 100, 80, 100, **SAME), order("b", 100, 80, 100, **SAME)))
    with pytest.raises(ValueError, match="超出可见深度"):
        order("b", 100, 80, 100, before=80, **SAME)
    r = ev(make([M, M], orders=(order("a", 100, 80, 100, **SAME), order("b", 100, 20, 100, before=80, **SAME))))
    assert (r.max_participation, r.capacity_e2) == (1.0, 50)


def test_a_wider_limit_does_not_lend_its_depth_to_the_first_level():
    """两条限价 5000 各成交 80，第三条看到 5100 还有 100：合计 160 不超过 200，但第一档只有 100。"""
    wide = order("c", 100, 0, ((5000, 100), (5100, 100)), reason="fill_model", **SAME)
    with pytest.raises(ValueError, match="重复使用"):
        make([M, M], orders=(order("a", 80, 80, 100, **SAME), order("b", 80, 80, 100, **SAME), wide))


def test_one_level_shared_within_its_depth_is_kept():
    r = ev(make([M, M], orders=(order("a", 150, 150, 200, **SAME), order("b", 150, 50, 200, before=150, **SAME))))
    assert (r.max_participation, r.fill_rate) == (1.0, pytest.approx(2 / 3))


def test_the_same_book_must_show_the_same_depth():
    with pytest.raises(ValueError, match="前后不一"):
        make([M, M], orders=(order("a", 10, 10, 100, **SAME), order("b", 10, 10, 120, before=10, **SAME)))


def test_participation_is_measured_per_level():
    o = order("a", 60, 60, ((5000, 50), (5100, 1000)), takes=((5000, 50, 0), (5100, 10, 0)))
    assert ev(make([M, M], orders=(o,))).max_participation == 1.0


def test_valuations_cannot_use_quotes_from_the_future():
    with pytest.raises(ValueError, match="不可见"):
        Valuation(10, "M", 0, 1, "quote", "e", 11, "V1", "F", "verified", "f", 1, "V1")
    with pytest.raises(ValueError, match="不可见"):
        Valuation(10, "M", 0, 1, "quote", "e", 1, "V1", "F", "verified", "f", 11, "V1")
    with pytest.raises(ValueError, match="证据"):
        Valuation(10, "M", 0, 1, "quote")


def test_opposite_sides_and_later_books_are_separate_depth():
    orders = (order("a", 100, 100, 100, market="M", book_id="b1"), order("b", 100, 100, 100, market="M", book_id="b1", side="no"), order("c", 100, 100, 100, market="M", book_id="b2"))
    assert ev(make([M, M], orders=orders)).max_participation == 1.0


def test_capacity_counts_each_price_level_once():
    """同一价位两次所见 100 与 300，另有一次多看到一档 40：按 300 与 40 各计一次。"""
    levels = [((5000, 100),), ((5000, 300),), ((5000, 200), (5100, 40))]
    orders = [order(f"o{i}", 100, 10, x, market="M", book_id=f"b{i}") for i, x in enumerate(levels)]
    assert ev(make([M, M], orders=orders)).capacity_e2 == 150 + 20


def test_issues_withhold_the_lower_bound_but_keep_the_losses():
    rng = random.Random(1)
    run = make([int(rng.gauss(2, 1) * M) for _ in range(60)])
    clean, flawed = metrics(ev(run)), metrics(ev(dataclasses.replace(run, issues=("scenario_fee: x",))))
    assert clean.keys() - flawed.keys() == {"net_daily_mean_lower_e6"}
    assert flawed["worst_loss_e6"] == clean["worst_loss_e6"]


def two_days(second=True):
    """首日净赚 100，成交 100 张分币；次日另成交，净值不变。单位为 1e-6 美元，每张另扣 1。"""
    orders = [order("a", 100, 100, 1000, market="A")] + ([order("b", 2900, 2900, 5000, market="A")] if second else [])
    fills = (FillPoint(1, "A", 100), *((FillPoint(D + 1, "A", 2900),) if second else ()))
    points = [EquityPoint(0, 0, 0, 0), EquityPoint(1, 100, 100, 0), EquityPoint(D + 1, 100, 100, 0), EquityPoint(2 * D, 100, 100, 0)]
    return TradingRun("digest", "inputs", 0, 2 * D, tuple(points), (PositionOutcome("A", "A", 1, None, 10, 100),), tuple(orders), (), (), fills)


def test_extra_costs_fall_on_the_day_of_each_fill():
    """G5-EVAL-15：成本 1 与 29 分在两日，逐日 +99、−29，回撤 29；提前计入会成为 +70、0 而没有回撤。"""
    r = ev(with_extra_cost(two_days(), 1))
    assert (r.daily_net_e6, r.net_total_e6, r.max_drawdown_e6) == ((99, -29), 70, 29)
    early = ev(with_extra_cost(two_days(second=False), 1))
    assert early.daily_net_e6 == (99, 0)  # 有没有次日的成交，首日都一样
    a, b = (with_extra_cost(two_days(x), 1).equity for x in (True, False))
    assert [p for p in a if p.at_ns < D] == [p for p in b if p.at_ns < D]


def test_extra_costs_round_up_on_the_running_total():
    """三笔各 0.5 张、每张 1：累计 0.5、1、1.5，向上取整为 1、1、2。"""
    orders = [order(n, 50, 50, 1000, market="A") for n in "abc"]
    fills = tuple(FillPoint(t, "A", 50) for t in (1, 2, 3))
    points = tuple(EquityPoint(t, 0, 0, 0) for t in (0, 1, 2, 3, D))
    run = with_extra_cost(TradingRun("digest", "inputs", 0, D, points, (PositionOutcome("A", "A", 1, None, 10, 0),), tuple(orders), (), (), fills), 1)
    assert [p.equity_low_e6 for p in run.equity] == [0, -1, -1, -2, -2] and run.positions[0].net_e6 == -2


@pytest.mark.parametrize("fills", [(FillPoint(1, "A", 100),), (FillPoint(D + 1, "A", 2900), FillPoint(1, "A", 100)), (FillPoint(1, "B", 3000),), (FillPoint(3 * D, "A", 3000),)])
def test_fill_points_must_agree_with_the_orders(fills):
    with pytest.raises(ValueError, match="成交"):
        replace(two_days(), fills=fills)
    with pytest.raises(ValueError, match="持仓"):
        with_extra_cost(replace(two_days(), fills=()), 1)
