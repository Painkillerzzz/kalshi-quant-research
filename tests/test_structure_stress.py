"""结构扫描经样本外正式入口核对：登记的成本压力、两种同刻规则、部分成交、加价知晓时刻与非整点结算。

每天一个六腿事件，2 时下单，12 时结算。入口自行决定延迟、成交折扣与费率；期望值由扫描在同等盘口与费率下给出。
全部为合成数据。这里只说明扫描与评估口径一致，以及压力下不低于扫描的下界，不代表收益。
"""

import json
from collections import Counter
from dataclasses import replace

import pytest
from test_outofsample import CASH, CODE, Fitted, S, experiment, registry  # noqa: F401  registry 是夹具
from test_structure import FEE, TICKERS, YES_SET, basket, excluded, refee
from test_structure_replay import GAPS, GRID, scan_of
from test_structure_replay import depth as quoted
from test_trading_export import ENV, RULES, Account, D, Fees, H, World

from kqr.core.canonical import sha256
from kqr.ledger.fees import terms_as_of
from kqr.ledger.types import Fill, Intent, MarketRef
from kqr.replay.api import TiePolicy
from kqr.replay.baselines import NeverTrade
from kqr.replay.engine import ReplayConfig, lines, replay
from kqr.research.export import Source
from kqr.research.outofsample import NO_TRADE, Completed, OutOfSample, Protocol
from kqr.sim.evidence import Grade
from kqr.sim.venue import SimVenue

SERIES, LIMIT, ARRIVAL = FEE.scope_ticker, 1400, 2 * H + 2 * S  # 决策与发单延迟各 1 秒
SHOWN = ((1200, 520), (1400, 1200))  # 登记的折扣与参与率各为一半，可成四分之一
COUNT = 430
NOW_FEE = replace(FEE, effective_from_ns=-D)
ALL_BUT_PATHS = excluded("off_grid", "no_data", "split", "refund")
UNCOVERED = next(s for s in GAPS if not any(s.yes)).yes


def scanned(asks, fee=FEE):
    """扫描在这组可成深度下给出的组合。asks 为一组各腿相同的档位，或按合约给出。"""
    books = asks if isinstance(asks, dict) else dict.fromkeys(TICKERS, asks)
    contracts = {} if fee is FEE else {"fees": fee}
    return basket(scan_of({t: quoted(asks=a, bids=()) for t, a in books.items()}, exclusions=ALL_BUT_PATHS, **contracts), *YES_SET)


class Announced(Account):
    """预留按决策时已公布的费率，入账按送达时已公布、成交时有效的费率。"""

    def _terms(self, first, last, known):
        return terms_as_of(self.w.fees, ENV, SERIES, "-", first, last, known, 100)

    def on_intents(self, intents, now):
        if intents:
            self.w.windows = self._terms(now, intents[0].valid_until_ns, now)
        return super().on_intents(intents, now)

    def on_report(self, report, now):
        if isinstance(report.body, Fill):
            (self.w.terms,) = self._terms(report.body.exec_at_ns, report.body.exec_at_ns, now)
        return super().on_report(report, now)  # 父类若给出费用依据，须原样转交


class Desk:
    """按给定设定回放。`later` 为下单当天的盘口变化 (时刻, 合约, 新档位)；`values` 为各腿的结算值。"""

    def __init__(self, values=tuple(10_000 * x for x in GRID[0].yes), later=(), edit=None):
        self.values, self.later, self.edit, self.accounts, self.traces = values, later, edit, {}, {}

    def __call__(self, setup):
        w = World(fees=setup.fees)
        w.moves = [(replace(w.moves[0][0], amount_e6=setup.opening_cash_e6), setup.start_ns)]
        plan = {}
        for day in range(setup.start_ns, setup.end_ns, D):
            name = {t: f"{t}-{day // D}" for t in TICKERS}
            for t in TICKERS:
                w.show(day + H, asks=SHOWN, ticker=name[t])
            for at, t, asks in self.later:
                w.show(day + at, asks=asks, ticker=name[t])
            at = day + 2 * H
            refs = {t: MarketRef(name[t], f"EV-{day // D}", SERIES, 0, 1, "binary_1usd") for t in TICKERS}
            plan[at] = [Intent(ENV, name[t], "S", refs[t], "yes", LIMIT, COUNT, "ioc", at, at + H, ("syn",), None) for t in TICKERS]
            for t, value in zip(TICKERS, self.values):
                w.settle(day + 12 * H, value, name[t])
        config = ReplayConfig(setup.environment, setup.start_ns, setup.decision_end_ns, setup.step_ns, setup.latency, setup.tie_policy, setup.seed, setup.params, setup.inputs, setup.code_version)
        strategy = NeverTrade() if setup.role == NO_TRADE else Fitted(plan, config.decision_times(), None)
        account = Announced(w)
        venue = lambda: SimVenue(data_environment=ENV, rules=lambda *_: replace(RULES, close_ns=100 * D), grade=lambda *_: Grade.C, model=setup.fill)  # noqa: E731
        result = replay(config, w.events, {}, strategy, venue(), account)
        if self.edit and setup.role != NO_TRADE:
            trace = tuple(t | {"seq": n} for n, t in enumerate(self.edit(json.loads(json.dumps(result.trace)))))
            result = replace(result, trace=trace, trace_sha256=sha256(lines(trace)))
        key = setup.role, setup.scenario, setup.start_ns // D
        self.accounts[key], self.traces[key] = account, result.trace
        return Completed(account.book, account.facts, Source(result, config, tuple(w.events), venue(), lambda *_: Grade.C, setup.fees))


def rolled(registry, desk, fees=None, versions=(FEE.fee_version_id,), **kw):  # noqa: F811
    """登记后滚动检验，返回 (轮次, 情景) → 报告。"""
    e = experiment(scope={"series": [SERIES]}, costs={"fee_version_ids": list(versions)})
    registry.register(e)
    protocol = Protocol(opening_cash_e6=CASH, max_quote_age_ns=D, group_of=lambda m: m.event_ticker, group_rule="event/1", **kw)
    out = OutOfSample(registry, e.experiment_id, desk, fees=fees or Fees(NOW_FEE), inputs={}, protocol=protocol).rolling("test", {"size": "100"}, seed=1, code_commit=CODE)
    return {(o.fold, o.scenario): o.report for o in out}


def judged(*args, **kw):
    """只看第一轮。"""
    return {scenario: r for (fold, scenario), r in rolled(*args, **kw).items() if fold == 0}


def filled(desk, scenario, day):
    """某天各腿的成交量。开仓日即回放起始日所在的那一轮。"""
    start = max(d for role, name, d in desk.accounts if (role, name) == ("candidate", scenario) and d <= day)
    out = Counter()
    for p in desk.accounts["candidate", scenario, start].book.postings().values():
        ticker, on = p.ticker.rsplit("-", 1)
        out[ticker] += p.opened_e2 * (int(on) == day)
    return dict(out)


# 情景 → (到达时实际可成的各档, 费率)。恶化一档后 0.14 超出限价，只剩第一档
REACHABLE = {
    "base": (((1200, 130), (1400, 300)), FEE), "latency_x2": (((1200, 130), (1400, 300)), FEE),
    "visible_size_half": (((1200, 65), (1400, 150)), FEE), "worse_one_tick": (((1300, 130),), FEE), "joint": (((1300, 65),), FEE),
    "fee=2": (((1200, 130), (1400, 300)), refee(multiplier="2")),
}  # fmt: skip


def test_each_registered_stress_gives_what_the_scan_says_for_that_depth_and_fee(registry):  # noqa: F811
    desk = Desk()
    got = judged(registry, desk, extra_scenarios=("fee=2",))
    assert set(got) == set(REACHABLE)
    want = {name: scanned(*how)["net_by_state_e6"]["grid"] for name, how in REACHABLE.items()}
    assert {k: r.daily_net_e6 for k, r in got.items()} == {k: (v, v) for k, v in want.items()}
    assert want["fee=2"] < want["base"] and len(set(want.values())) == 5
    assert got["base"].certifiable and not got["fee=2"].certifiable  # 放大的费率没有公告


@pytest.mark.parametrize("values, kind", [(tuple(10_000 * x for x in UNCOVERED), "off_grid"), ((900,) * 6, "no_data"), ((0,) * 6, "split")])
def test_a_positive_grid_net_does_not_cover_abnormal_settlement(registry, values, kind):  # noqa: F811
    """落在桶间空隙、无数据时按公允价、各腿依据不同数值。整点净额为正，这些结果照样可以亏；都不低于扫描对该情形的最低值。"""
    b = scanned(*REACHABLE["base"])
    r = judged(registry, Desk(values))["base"]
    assert r.daily_net_e6[0] == sum(values) * COUNT - b["gross_e6"] - b["fee_e6"]
    assert r.daily_net_e6[0] >= b["net_by_state_e6"][kind]
    assert b["net_by_state_e6"]["grid"] > 0 > r.daily_net_e6[0]  # 实际净额确实为负，不只是下界为负
    assert b["net_by_state_e6"][kind] < 0


@pytest.mark.parametrize("policy", TiePolicy)
def test_legs_that_arrive_to_different_books_stay_above_the_path_floor(registry, policy):  # noqa: F811
    """到达前一腿变薄、一腿只剩深档；到达同一时刻又一腿撤光，由同刻规则决定吃不吃得到。"""
    thin, deep, tied = TICKERS[0], TICKERS[1], TICKERS[2]
    later = [(ARRIVAL - S, thin, ((1200, 80),)), (ARRIVAL - S, deep, ((1400, 4000),)), (ARRIVAL, tied, ())]
    desk = Desk(tuple(10_000 * x for x in GRID[0].yes), later)
    got = judged(registry, desk, tie_policy=policy)
    got_e2 = filled(desk, "base", 7)
    assert (got_e2[thin], got_e2[deep]) == (20, COUNT) and (got_e2.get(tied, 0) > 0) == (policy is TiePolicy.ADVERSE_LAST)
    assert got["base"].fill_rate < 1
    for name, r in got.items():
        b = scanned(*REACHABLE["base"])
        assert b["floor_net_e6"] <= min(r.daily_net_e6), name


@pytest.mark.parametrize("wins", [False, True])
def test_doubled_latency_loses_exactly_the_leg_that_is_pulled_in_between(registry, wins):  # noqa: F811
    """一腿在决策后 3 秒撤光：基准 2 秒到达，六腿全成；延迟加倍 4 秒到达，只缺这一腿。两轮的每一天都如此。

    缺输的一腿省下成本；缺赢的一腿还少收兑付，净额变差（G5-STRUCT-15）。
    """
    gone = next(t for t, yes in zip(TICKERS, GRID[0].yes) if bool(yes) == wins)
    desk = Desk(later=[(2 * H + 3 * S, gone, ())])
    got = rolled(registry, desk)
    b = scanned(*REACHABLE["base"])
    grid, whole = b["net_by_state_e6"]["grid"], dict.fromkeys(TICKERS, COUNT)
    leg = (b["gross_e6"] + b["fee_e6"]) // len(TICKERS)  # 六腿盘口与费率相同
    short = grid + leg - wins * COUNT * 10_000
    assert (short < grid) == wins
    for fold, days in enumerate(((7, 8), (11, 12))):
        for scenario, seconds in (("base", 2), ("latency_x2", 4)):
            arrived = [t["at_ns"] for t in desk.traces["candidate", scenario, days[0]] if t["type"] == "arrival"]
            assert arrived == [day * D + 2 * H + seconds * S for day in days for _ in TICKERS]
        for day in days:
            assert filled(desk, "base", day) == whole
            assert filled(desk, "latency_x2", day) == {t: n for t, n in whole.items() if t != gone}
        assert got[fold, "base"].daily_net_e6 == (grid, grid)
        assert got[fold, "latency_x2"].daily_net_e6 == (short, short)


def test_a_rise_known_only_after_the_decision_is_paid_at_the_fill(registry):  # noqa: F811
    """第 7 天决策后 1 秒公布并生效的双倍费率：预留按旧价、实付按新价，账本记异常；未经复核前次日不再开仓。"""
    at = 7 * D + 2 * H + S
    dear = replace(refee(multiplier="2"), effective_from_ns=at)
    desk = Desk()
    r = judged(registry, desk, Fees((NOW_FEE, 0), (dear, at)), (FEE.fee_version_id, dear.fee_version_id))["base"]
    old, new = scanned(*REACHABLE["base"]), scanned(*REACHABLE["fee=2"])
    assert r.daily_net_e6 == (new["net_by_state_e6"]["grid"], 0)
    assert old["net_by_state_e6"]["grid"] - r.daily_net_e6[0] == new["fee_e6"] - old["fee_e6"] > old["fee_upper_e6"] - old["fee_e6"]
    book = desk.accounts["candidate", "base", 7].book
    assert {i.code for i in book.incidents()} == {"fee_above_reserved"} and all("-7" in i.detail for i in book.incidents())
    assert not r.certifiable and r.unfilled == {"ledger:blocked": len(TICKERS)}


def fee_rows(trace, used_for):
    return [r for t in trace if t["type"] == "evidence" for r in t["rows"] if r["used_for"] == used_for]


def test_every_reservation_and_every_split_fill_keeps_its_own_fee_evidence(registry):  # noqa: F811
    """G5-STRUCT-13：每腿吃两档，分两笔成交。逐笔核对依据不漏、不重，费率版本是当时该用的那一版。"""
    at = 7 * D + 2 * H + S
    dear = replace(refee(multiplier="2"), effective_from_ns=at)
    desk = Desk()
    rolled(registry, desk, Fees((NOW_FEE, 0), (dear, at)), (FEE.fee_version_id, dear.fee_version_id))
    for scenario in ("base", "visible_size_half", "joint"):
        trace = desk.traces["candidate", scenario, 7]
        fills = [t["report"]["body"] for t in trace if t["type"] == "report" and t["report"]["kind"] == "fill"]
        assert len(fills) == len(TICKERS) * len(REACHABLE[scenario][0]) and sum(f["count_e2"] for f in fills) <= len(TICKERS) * COUNT
        rows = fee_rows(trace, "fill")
        assert Counter((r["ref"], r["intent_id"]) for r in rows) == Counter((f["fill_id"], f["intent_id"]) for f in fills)
        assert {(r["fee_version_id"], r["available_at_ns"]) for r in rows} == {(dear.fee_version_id, at)}  # 决策后公布，成交时实付
        intents = [i["intent_id"] for t in trace if t["type"] == "decision" for i in t["intents"]]
        reserved = [r for r in fee_rows(trace, "reserve") if r["fee_version_id"] == FEE.fee_version_id]
        assert {f["intent_id"] for f in fills} <= {r["intent_id"] for r in reserved} <= set(intents)
        assert len(reserved) == len({r["ref"] for r in reserved}) and {r["available_at_ns"] for r in reserved} == {0}


@pytest.mark.parametrize("used_for", ["reserve", "fill"])
def test_dropping_one_row_of_fee_evidence_is_caught(registry, used_for):  # noqa: F811
    def drop(trace):
        last = next(t for t in reversed(trace) if t["type"] == "evidence" and t["rows"][0]["used_for"] == used_for)
        last["rows"].pop()
        return [t for t in trace if t["type"] != "evidence" or t["rows"]]

    with pytest.raises(ValueError, match="费率依据"):
        judged(registry, Desk(edit=drop))
