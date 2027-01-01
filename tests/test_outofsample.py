"""样本外入口：真实回放、撮合与账本，结果逐项手算。每天一个市场，2 时买入，12 时结算。全部为合成数据。"""

import copy
import json
from dataclasses import replace
from pathlib import Path

import pytest
from test_trading_export import ENV, FEES, FREE, RULES, D, Fees, H, World

from kqr.catalog.types import CatalogEvent, CatalogMember, CatalogRoster
from kqr.ledger.fees import terms_from_version
from kqr.models.interface import Abstention, Label, MarketTerms, ModelCard, Prediction, PredictionRequest, State, TrainingExample
from kqr.replay.api import Kind, Tier
from kqr.replay.baselines import FixedIntents, NeverTrade
from kqr.replay.engine import ReplayConfig, replay
from kqr.research.experiment import BASE, Experiment, evidence_names
from kqr.research.export import Source
from kqr.research.outofsample import CANDIDATE, NO_TRADE, Completed, OutOfSample, Protocol
from kqr.research.registry import BlindRefused, Registry
from kqr.research.stress import Stress
from kqr.research.universe import Case
from kqr.research.verdict import judge
from kqr.sim.evidence import Grade
from kqr.sim.venue import SimVenue

ROW = json.loads((Path(__file__).resolve().parents[1] / "research/examples/experiments.synthetic.json").read_text(encoding="utf-8"))["experiments"][0]
S, CASH = 10**9, 1000 * 10**6
CODE = "c" * 40


def experiment(**kw):
    row = copy.deepcopy(ROW)
    row["scope"] |= {"series": ["SYN"], "decision_interval_ns": H}
    row["split"] = {"start_ns": 0, "end_ns": 14 * D, "train_ns": 3 * D, "validation_ns": 2 * D, "test_ns": 2 * D, "step_ns": 4 * D, "embargo_ns": D, "expanding": True,
                    "group_rule": "event", "blind_start_ns": 15 * D, "blind_end_ns": 27 * D}  # fmt: skip
    row["grid"] = [{"name": "size", "values": ["100"]}]
    row["criteria"] = [c for c in row["criteria"] if c["effect"] == "promote"] + [{"metric": "net_total_e6", "op": "lt", "threshold": "-50000000", "effect": "reject", "scenario": "base"}]
    row["resampling"]["resamples"] = 1000
    row["costs"] = {"fee_version_ids": ["F0"], "decision_latency_ns": S, "order_latency_ns": S, "report_latency_ns": S, "depth_discount": "0.5", "max_participation": "0.5", "extra_cost_e6": 0}
    row["power"] |= {"min_effect_e6": 10**6, "pilot_sd_e6": 5 * 10**5, "required_blocks": 6}
    for k, v in kw.items():
        row[k] = row[k] | v if isinstance(v, dict) else v
    return Experiment.from_dict(row)


class Fitted(FixedIntents):
    def __init__(self, plan, times, cutoff):
        super().__init__(plan, times)
        self.config = {**self.config, "fit_cutoff_ns": cutoff}


class Lab:
    """按设定回放。`win` 决定每天的结果；`change` 用来模拟不按设定行事的接入方。"""

    def __init__(self, win=lambda day: True, change=lambda setup, parts: None, ask=lambda day: 5000):
        self.win, self.change, self.ask, self.setups = win, change, ask, []

    def __call__(self, setup):
        self.setups.append(setup)
        w = World(fees=setup.fees)
        w.moves = [(replace(w.moves[0][0], amount_e6=setup.opening_cash_e6), setup.start_ns)]
        for t in range(setup.start_ns, setup.end_ns, D):
            m = f"M{t // D}"
            w.show(t + H, asks=((self.ask(t // D), 400), (6000, 400)), bids=((4000, 400),), ticker=m)
            w.order(f"o{t // D}", t + 2 * H, count=int(setup.params["size"]), ticker=m)
            w.settle(t + 12 * H, 10_000 if self.win(t // D) else 0, m)
        fee = setup.fees.fee_as_of(ENV, "SYN", "E", setup.start_ns, setup.start_ns).value
        w.terms = terms_from_version(fee, 100)
        config = ReplayConfig(setup.environment, setup.start_ns, setup.decision_end_ns, setup.step_ns, setup.latency, setup.tie_policy, setup.seed, setup.params, setup.inputs, setup.code_version)
        w.plan = {t: x for t, x in w.plan.items() if t < setup.decision_end_ns}
        strategy = NeverTrade() if setup.role == NO_TRADE else Fitted(w.plan, config.decision_times(), setup.fit_cutoff_ns)
        parts = {"world": w, "config": config, "strategy": strategy, "fill": setup.fill, "fees": setup.fees, "forecasts": {}}
        self.change(setup, parts)
        account = w.account(w)
        venue = lambda: SimVenue(data_environment=ENV, rules=lambda t, at: replace(RULES, close_ns=100 * D), grade=lambda t, at: Grade.C, model=parts["fill"])  # noqa: E731
        result = replay(parts["config"], w.events, dict.fromkeys(parts["config"].inputs), parts["strategy"], venue(), account)
        return Completed(account.book, account.facts, Source(result, parts["config"], tuple(w.events), venue(), lambda t, at: Grade.C, parts["fees"]), parts["forecasts"])


@pytest.fixture
def registry(tmp_path):
    with Registry(tmp_path / "r.sqlite", sealed=tmp_path / "sealed") as r:
        yield r


class Listing:
    """时点目录。默认与全集所列相同；`edit` 改写某一时刻的名单。"""

    def __init__(self, edit=lambda t, r: r):
        self.edit, self.cases, self.ages = edit, (), set()

    def recording(self, universe):
        def wrapped(times, end):
            self.cases = list(universe(times, end))
            return self.cases
        return wrapped

    def roster_as_of(self, environment, series, t, *, max_listing_age_ns):
        self.ages.add(max_listing_age_ns)
        found = {m.ticker: member(m.ticker, c.event_ticker, m.close_time_ns) for c in self.cases if (c.series_ticker, c.decision_time_ns) == (series, t) for m in c.markets}
        return self.edit(t, CatalogRoster(environment, series, t, tuple(found.values()), (), complete=True, reason=None, detail=None, listed_at_ns=0, close_from_ns=None, pages=1, missing=(), unresolved=(), last_failure=None, evidence_ids=("list-1",)))


def member(ticker, event, close, reason=None):
    return CatalogMember(ticker, event, close, 0, "seen", reason, None)


def desk(registry, lab, e=None, fees=None, catalog=None, labels=None, **kw):
    e = e or experiment()
    registry.register(e)
    if kw.get("universe"):
        catalog = catalog or Listing()
        kw = {"max_listing_age_ns": D} | kw | {"universe": catalog.recording(kw["universe"]) if isinstance(catalog, Listing) else kw["universe"]}
    protocol = Protocol(**({"opening_cash_e6": CASH, "max_quote_age_ns": D, "group_of": lambda m: m.event_ticker, "group_rule": "event/1"} | kw))
    return OutOfSample(registry, e.experiment_id, lab, fees=fees or Fees(FREE), inputs={}, protocol=protocol, catalog=catalog, labels=labels)


def go(d, phase="test"):
    return d.rolling(phase, {"size": "100"}, seed=1, code_commit=CODE)


def finished(registry):
    return registry._bodies("finish")


def test_every_fold_and_scenario_is_run_as_registered(registry):
    """限价 0.60 内 0.50 有 4 张，折扣与参与率后可成 1 张。每天赢 0.50 美元，恶化一档赢 0.49。"""
    lab = Lab()
    out = go(desk(registry, lab))
    assert [(o.fold, o.scenario) for o in out] == [(f, s) for f in (0, 1) for s in ("base", "latency_x2", "visible_size_half", "worse_one_tick", "joint")]
    by = {o.scenario: o.report.daily_net_e6 for o in out if o.fold == 0}
    assert by["base"] == by["latency_x2"] == (500_000, 500_000)
    assert by["worse_one_tick"] == (490_000, 490_000)
    assert by["visible_size_half"] == (450_000, 450_000)  # 0.50 与 0.60 各成 0.5 张
    assert by["joint"] == (245_000, 245_000)  # 0.60 恶化后超出限价，只在 0.51 成 0.5 张
    assert all(o.report.certifiable and "net_daily_mean_lower_e6" in o.metrics for o in out)
    assert {(s.start_ns, s.end_ns, s.fit_cutoff_ns) for s in lab.setups} == {(7 * D, 9 * D, 3 * D), (11 * D, 13 * D, 7 * D)}
    rows = finished(registry)
    assert len(rows) == 10 and all(r["status"] == "completed" and r["ledger_digest"] and len(set(r["evidence"].values())) == 7 for r in rows)
    assert registry.attempts("SYN-FAMILY") == 1


def test_doubled_latency_misses_a_quote_that_moves_away(registry):
    """行情在决策后 3 秒变薄：基准先到，延迟加倍则吃不到 0.50。"""
    def thin(setup, parts):
        w = parts["world"]
        for t in range(setup.start_ns, setup.end_ns, D):
            w.show(t + 2 * H + 3 * S, asks=((6000, 400),), ticker=f"M{t // D}")
    out = {o.scenario: o.report for o in go(desk(registry, Lab(change=thin))) if o.fold == 0}
    assert out["base"].daily_net_e6 == (500_000,) * 2  # 2 秒到达，先于 3 秒的变薄
    assert out["latency_x2"].daily_net_e6 == (400_000,) * 2  # 4 秒到达，只剩 0.60


def test_fee_stress_costs_more_and_cannot_be_certified(registry):
    """0.07 × 0.25 = 0.0175 美元，两倍为 0.035。放大后的费率没有公告，不给置信下界。"""
    e = experiment(costs={"fee_version_ids": ["F7"]})
    out = {o.scenario: o for o in go(desk(registry, Lab(), e, Fees(FEES), extra_scenarios=("fee=2",))) if o.fold == 0}
    assert (out["base"].report.daily_net_e6[0], out["fee=2"].report.daily_net_e6[0]) == (482_500, 465_000)
    assert "net_daily_mean_lower_e6" in out["base"].metrics and "net_daily_mean_lower_e6" not in out["fee=2"].metrics


def test_the_registered_extra_cost_is_deducted(registry):
    """每张另扣 0.001 美元，账本没有这一项。"""
    out = go(desk(registry, Lab(), experiment(costs={"extra_cost_e6": 1000})))
    assert out[0].report.daily_net_e6 == (499_000, 499_000) and out[0].report.net_total_e6 == 998_000


@pytest.mark.parametrize("change, match", [
    (lambda s, p: p.update(config=replace(p["config"], seed=2)), "seed"),
    (lambda s, p: p.update(config=replace(p["config"], params={"size": "200"})), "params"),
    (lambda s, p: p.update(config=replace(p["config"], step_ns=2 * H)), "step_ns"),
    (lambda s, p: p.update(config=replace(p["config"], end_ns=s.end_ns + H)), "end_ns"),
    (lambda s, p: p.update(config=replace(p["config"], code_version="other")), "code_version"),
    (lambda s, p: p.update(fees=Fees(FREE)), "fees"),
    (lambda s, p: p.update(strategy=FixedIntents(p["world"].plan, p["config"].decision_times())) if s.role != NO_TRADE else None, "fit_cutoff_ns"),
    (lambda s, p: p.update(strategy=Fitted(p["world"].plan, p["config"].decision_times(), s.fit_cutoff_ns + 1)) if s.role != NO_TRADE else None, "晚于"),
    (lambda s, p: p["world"].show(s.end_ns, ticker="M7"), "时段结束之后"),
    (lambda s, p: p["world"].show(s.start_ns, ticker="M7", tier=Tier.V3), "未证实"),
    (lambda s, p: p["world"].moves.append((replace(p["world"].moves[0][0], move_id="D1"), s.start_ns + H)), "出入金"),
    (lambda s, p: p["world"].moves.__setitem__(0, (replace(p["world"].moves[0][0], amount_e6=100), s.start_ns)), "期初资金"),
    (lambda s, p: p.update(strategy=Fitted(p["world"].plan, p["config"].decision_times(), None)) if s.role == NO_TRADE else None, "永不交易"),
    (lambda s, p: p["world"].show(s.start_ns, ticker="M7") if s.role == NO_TRADE else None, "events_sha256"),
])  # fmt: skip
def test_a_run_that_departs_from_the_setup_is_a_recorded_failure(registry, change, match):
    d = desk(registry, Lab(change=change))
    with pytest.raises(ValueError, match=match):
        go(d)
    (row,) = finished(registry)
    assert row["status"] == "failed" and match in row["failure"] and row["metrics"] is None
    assert registry.attempts("SYN-FAMILY") == 1


@pytest.mark.parametrize("change", [
    lambda s, p: p.update(fill=replace(p["fill"], depth_ppm=1_000_000)) if s.scenario == "visible_size_half" else None,
    lambda s, p: p.update(config=replace(p["config"], latency=replace(p["config"].latency, send_ns=S))) if s.scenario == "latency_x2" else None,
    lambda s, p: p["world"].show(s.start_ns, ticker="M7") if s.scenario == "joint" else None,
])  # fmt: skip
def test_a_scenario_may_differ_only_in_its_own_stress(registry, change):
    with pytest.raises(ValueError, match="depth_ppm|latency|events_sha256"):
        go(desk(registry, Lab(change=change)))
    assert [r["status"] for r in finished(registry)][-1] == "failed"


@pytest.mark.parametrize("role", [NO_TRADE, "candidate"])
@pytest.mark.parametrize("name", ["inputs", "params"])
def test_the_setup_cannot_be_rewritten_in_place(registry, role, name):
    """G5-EVAL-17：改写交来的设定即失败并留痕，下一次运行仍按原设定。"""
    def rewrite(setup, parts):
        if setup.role == role:
            getattr(setup, name)["size"] = "7"
    lab = Lab(change=rewrite)
    d = desk(registry, lab)
    with pytest.raises(TypeError):
        go(d)
    assert [r["status"] for r in finished(registry)] == ["failed"]
    lab.change = lambda s, p: None
    assert len(go(d)) == 10
    assert len({r["run_manifest_digest"] for r in registry._bodies("begin") if (r["fold"], r["scenario"]) == (0, BASE)}) == 1


def test_the_callers_own_objects_are_detached(registry):
    """接入方直接改写调用方留存的字典，也不影响核对与后面的轮次。"""
    params, inputs = {"size": "100"}, {"extra": "v1"}

    def rewrite(setup, parts):
        params["size"], inputs["extra"] = "7", "v2"
    e = experiment()
    registry.register(e)
    protocol = Protocol(CASH, D, lambda m: m.event_ticker, "event/1")
    d = OutOfSample(registry, e.experiment_id, Lab(change=rewrite), fees=Fees(FREE), inputs=inputs, protocol=protocol)
    assert len(d.rolling("test", params, seed=1, code_commit=CODE)) == 10 and params["size"] == "7"
    assert {r["params"]["size"] for r in finished(registry)} == {"100"}


def shorten(by):
    def change(setup, parts):
        c = parts["config"] = replace(parts["config"], end_ns=setup.end_ns - by)
        w = parts["world"]
        w.plan = {t: x for t, x in w.plan.items() if t < c.end_ns}
        if setup.role != NO_TRADE:
            parts["strategy"] = Fitted(w.plan, c.decision_times(), setup.fit_cutoff_ns)
    return change


@pytest.mark.parametrize("by", [1, H, D])
def test_every_run_ending_early_together_is_refused(registry, tmp_path, by):
    """G5-EVAL-19：对照与全部情景一致地提前结束，彼此相符也不行。盲测中发生则机会已用。"""
    lab = Lab(change=shorten(by))
    d = desk(registry, lab)
    with pytest.raises(ValueError, match="end_ns"):
        go(d)
    assert [r["status"] for r in finished(registry)] == ["failed"]
    lab.change = lambda s, p: None
    assert len(go(d)) == 10
    lab.change = shorten(by)
    for match in ("中断", "已使用"):
        with pytest.raises(BlindRefused, match=match):
            d.blind({"size": "100"}, seed=1, code_commit=CODE)
    assert "end_ns" in next((tmp_path / "sealed").iterdir()).read_text()


def test_a_settlement_only_tail_is_fixed_beforehand(registry):
    lab = Lab(change=shorten(D))
    out = go(desk(registry, lab, settlement_tail_ns=D))
    assert {s.end_ns - s.decision_end_ns for s in lab.setups} == {D} and out[0].report.daily_net_e6 == (500_000, 0)
    assert Protocol(CASH, D, None, "x").digest != Protocol(CASH, D, None, "x", settlement_tail_ns=D).digest
    with pytest.raises(ValueError, match="占满"):
        desk(registry, lab, settlement_tail_ns=2 * D)


def test_a_strategy_that_crashes_is_not_scored(registry):
    class Crash(Fitted):
        def decide(self, clock, *args):
            if clock.decision_index == 30:
                raise RuntimeError
            return super().decide(clock, *args)

    def change(setup, parts):
        if setup.role != NO_TRADE:
            parts["strategy"] = Crash(parts["world"].plan, parts["config"].decision_times(), None)
    with pytest.raises(ValueError, match="策略运行中出错"):
        go(desk(registry, Lab(change=change)))


def swap_inputs(setup, parts):
    object.__setattr__(setup, "inputs", {"extra": "v2"})
    parts["config"] = replace(parts["config"], inputs=setup.inputs)


def swap_cash(setup, parts):
    object.__setattr__(setup, "opening_cash_e6", 2 * CASH)
    move, at = parts["world"].moves[0]
    parts["world"].moves[0] = replace(move, amount_e6=2 * CASH), at


def swap_fees(setup, parts):
    object.__setattr__(setup, "fees", Fees(FREE))
    parts["fees"] = setup.fees


def swap_scenario(setup, parts):
    """改称另一情景，想借用它的费率版本。"""
    object.__setattr__(setup, "scenario", "fee=2")
    object.__setattr__(setup, "fees", Stress(fee="2").fees(Fees(FREE)))
    parts["fees"] = setup.fees


@pytest.mark.parametrize("roles", [(NO_TRADE,), (CANDIDATE,), (NO_TRADE, CANDIDATE)])
@pytest.mark.parametrize("swap, match", [(swap_inputs, "inputs"), (swap_cash, "期初资金"), (swap_fees, "fees"), (swap_scenario, "费率表")])
def test_a_replaced_field_in_the_setup_is_still_caught(registry, roles, swap, match):
    """G5-EVAL-17：接入方整体替换字段并相应改动自己的运行，对照与候选互相一致也不行。"""
    lab = Lab(change=lambda s, p: swap(s, p) if s.role in roles else None)
    d = desk(registry, lab, extra_scenarios=("fee=2",))
    with pytest.raises(ValueError, match=match):
        go(d)
    assert [r["status"] for r in finished(registry)] == ["failed"]
    lab.change = lambda s, p: None
    assert len(go(d)) == 12
    assert {s.opening_cash_e6 for s in lab.setups[-10:]} == {CASH}


def test_another_protocol_is_another_attempt_and_cannot_borrow_the_blind(registry):
    e, code = experiment(), {"seed": 1, "code_commit": CODE}
    a, b, c = (desk(registry, Lab(ask=lambda d: 5000 - 100 * (d % 2)), e, **kw) for kw in ({}, {"max_quote_age_ns": 2 * D}, {"opening_cash_e6": 2 * CASH}))
    go(a)
    go(desk(registry, Lab(), e, extra_scenarios=("ticks=2",)))  # 加跑诊断情景不算另一套口径
    assert registry.attempts(e.family_id) == 1
    for other in (b, c):
        with pytest.raises(BlindRefused, match="口径"):
            other.blind({"size": "100"}, **code)
    go(b)
    assert registry.attempts(e.family_id) == 2
    assert b.blind({"size": "100"}, **code).attempts == 2


def test_series_and_fee_versions_must_be_registered(registry):
    with pytest.raises(ValueError, match="系列"):
        go(desk(registry, Lab(), experiment(scope={"series": ["OTHER"]})))
    with pytest.raises(ValueError, match="费率版本"):
        go(desk(registry, Lab(), experiment(costs={"fee_version_ids": ["F9"]})))


@pytest.mark.parametrize("win, outcome", [(lambda d: True, "meets_criteria"), (lambda d: d % 2 == 0, "not_met")])
def test_the_blind_returns_only_a_verdict(registry, tmp_path, win, outcome):
    """0.50 或 0.49 买入：每天都赢则净赚；隔天输赢则均值近零，下界不为正。"""
    lab = Lab(win, ask=lambda d: 5000 - 100 * (d % 2))
    d = desk(registry, lab)
    with pytest.raises(BlindRefused, match="测试"):
        d.blind({"size": "100"}, seed=1, code_commit=CODE)
    assert lab.setups == []  # 拒绝在读取任何数据之前
    go(d)
    lab.setups.clear()
    verdict = d.blind({"size": "100"}, seed=1, code_commit=CODE)
    assert verdict.outcome == outcome
    assert {(s.start_ns, s.end_ns, s.fit_cutoff_ns) for s in lab.setups} == {(15 * D, 27 * D, 14 * D)} and len(lab.setups) == 6
    sealed = json.loads(next((tmp_path / "sealed").iterdir()).read_text())
    assert set(sealed["metrics"]) == set(sealed["evidence"]) == set(d.scenarios)
    assert all(set(x) == set(evidence_names(experiment(), k)) for k, x in sealed["evidence"].items())
    assert len({x["trace_sha256"] for x in sealed["evidence"].values()}) == 5
    with pytest.raises(BlindRefused, match="已使用"):
        d.blind({"size": "100"}, seed=1, code_commit=CODE)


def test_a_departure_during_the_blind_is_sealed_without_details(registry, tmp_path):
    lab = Lab()
    d = desk(registry, lab)
    go(d)
    lab.change = lambda s, p: p["world"].show(s.end_ns, ticker="M20")
    with pytest.raises(BlindRefused) as err:
        d.blind({"size": "100"}, seed=1, code_commit=CODE)
    assert "时段结束" not in str(err.value) and "时段结束" in next((tmp_path / "sealed").iterdir()).read_text()


def test_part_days_at_the_edges_are_not_evaluated(registry):
    """隔离期一小时：测试段从第 6 日 2 时到第 9 日 2 时，只评估第 7、8 两个整天。"""
    lab = Lab()
    e = experiment(split={"embargo_ns": H, "validation_ns": 3 * D, "test_ns": 3 * D})
    go(desk(registry, lab, e))
    assert (lab.setups[0].start_ns, lab.setups[0].end_ns) == (7 * D, 9 * D)


@pytest.mark.parametrize("kw, match", [
    ({"scope": {"environment": "replay"}}, "合成"),
    ({"split": {"blind_start_ns": 15 * D + H, "blind_end_ns": 27 * D + H}}, "对齐"),
    ({"split": {"embargo_ns": H, "test_ns": 2 * D}}, "整天"),
    ({"costs": {"decision_latency_ns": 0, "order_latency_ns": 0, "report_latency_ns": 0}}, "延迟"),
])  # fmt: skip
def test_plans_that_cannot_work_are_refused_before_any_run(registry, kw, match):
    with pytest.raises(ValueError, match=match):
        desk(registry, Lab(), experiment(**kw))


def test_the_protocol_is_part_of_every_attempt(registry):
    e = experiment()
    seen = set()
    for i, kw in enumerate(({}, {"opening_cash_e6": CASH + 100}, {"max_quote_age_ns": H}, {"group_rule": "event/2"}, {"extra_scenarios": ("fee=2",)})):
        go(desk(registry, Lab(), e, **kw))
        seen.add(registry._bodies("begin")[10 * i]["run_manifest_digest"])  # 第 i 次的第一轮基准情景
    assert len(seen) == 5


def case(day, hour=2, result="yes", series="SYN", excluded=None, close=12):
    m = MarketTerms(f"M{day}", "sha", "greater", "1", None, "x", day * D + close * H, "def", "V1", 0)
    labels = (Label(m.ticker, result, "ev-r", "V1", day * D + 12 * H),) if result else ()
    return Case(series, f"EV-M{day}", (m,), int(day * D + hour * H), f"EV-M{day}", labels, excluded)


def cases(times, end):
    """每天一个市场，1 时起有盘口，12 时出结果，其间每小时一次决策。"""
    return [case(day, hour) for day in range(times.start // D, end // D) for hour in range(1, 12) if day * D + hour * H in times]


def answer(c, p, fit=0):
    """p 为空即放弃。另有市场时，恰在首个市场为 NO 时为 YES。"""
    req = PredictionRequest(ENV, c.series_ticker, c.event_ticker, c.markets, c.decision_time_ns, "f", ())
    (m, *rest), card = c.markets, ModelCard("m", "1", "raw", "f", fit)
    given = Abstention.answer(req, "hard") if p is None else Prediction.answer(
        req, card=card, states=(State("yes", p, (m.ticker,)), State("no", 1 - p, tuple(x.ticker for x in rest)), State("x", 0.0, abnormal=True)), intervals={m.ticker: (p, p)} | {x.ticker: (1 - p, 1 - p) for x in rest}, interval_level=None, evidence_ids=())  # fmt: skip
    return TrainingExample(req, c.labels, c.group_id), given


def both(model=lambda c: 0.8, keep=lambda c: True, extra=(), fit=lambda side, c, setup: 0):
    def change(setup, parts):
        asked = [c for c in cases(range(setup.start_ns, setup.decision_end_ns, H), setup.end_ns) if keep(c)] + list(extra)
        parts["forecasts"] = {k: [answer(c, p(c), fit(k, c, setup)) for c in asked] for k, p in (("model", model), ("random_walk", lambda c: 0.5))}
    return change


def rated(**kw):
    """保留示例中的相对预测标准与覆盖率门槛（低于 0.9 即否决）。"""
    return experiment(criteria=[*ROW["criteria"], *({**c, "metric": "brier_minus_random_walk"} for c in ROW["criteria"] if c["metric"] == "brier_minus_market_mid")], **kw)


def judged(registry, change, universe=cases, e=None, **kw):
    lab = Lab(change=change)
    return go(desk(registry, lab, e or rated(), universe=universe, universe_id="all/1", **kw)), lab


def test_forecast_criteria_are_scored_from_the_predictions(registry):
    """0.8 对中价 0.45，结果为 YES：0.04 − 0.3025 = −0.2625。两天各 11 次决策。"""
    out, _ = judged(registry, both())
    m = out[0].metrics
    assert float(m["brier_minus_market_mid"]) == pytest.approx(-0.2625) and (float(m["coverage"]), m["coverage:total"]) == (1, "22")
    assert "coverage" not in out[1].metrics  # 只有设了标准的情景打分
    first = finished(registry)[0]["evidence"]
    judged(registry, requote(5.5, bids=((4000, 400),), asks=((5200, 400),)))
    again = finished(registry)[10]["evidence"]
    assert first["forecast:model"] == again["forecast:model"] and first["forecast_universe"] == again["forecast_universe"] and first["forecast:market_mid"] != again["forecast:market_mid"]
    with pytest.raises(ValueError, match="漏答"):
        judged(registry, lambda s, p: None)


def requote(hour, kind=Kind.BOOK, **book):
    """每天该时刻另有一条行情，双方照常作答。"""
    def change(setup, parts):
        both()(setup, parts)
        for day in range(setup.start_ns // D, setup.end_ns // D):
            at, w = int(day * D + hour * H), parts["world"]
            w.show(at, ticker=f"M{day}", **book) if kind is Kind.BOOK else w.event(at, kind, None, f"M{day}")
        for e in [e for e in parts["world"].events if e.kind in (Kind.BOOK, kind) and e.stream != "life"]:
            parts["world"].events.remove(e)
            parts["world"].events.append(e)
        for n, e in enumerate(sorted((e for e in parts["world"].events if e.stream.startswith("s-")), key=lambda e: e.available_at_ns)):
            parts["world"].events[parts["world"].events.index(e)] = replace(e, source_seq=n + 1)
    return change


@pytest.mark.parametrize("change, kw, known, mean", [
    (requote(5.5, bids=((6000, 1),), asks=((8000, 1),)), {}, 11, (5 * 0.55**2 + 6 * 0.3**2) / 11),  # 之后的行情不影响此前的决策
    (requote(5.5, bids=(), asks=((5000, 400),)), {}, 5, 0.55**2),  # 只有一侧
    (requote(5.5, bids=((6000, 1),), asks=((5000, 1),)), {}, 5, 0.55**2),  # 交叉
    (requote(5.5, Kind.BOOK_INVALID), {}, 5, 0.55**2),
    (requote(5.5, Kind.MARKET_HALT), {}, 5, 0.55**2),
    (both(), {"max_quote_age_ns": 2 * H}, 3, 0.55**2),  # 1 时的盘口到 3 时为止
])  # fmt: skip
def test_the_market_mid_is_recomputed_from_what_was_visible(registry, change, kw, known, mean):
    """G5-EVAL-25：中价取自决策时可见、未过期、双边的盘口；没有中价的留在分母里，由覆盖率门槛决定。"""
    e = rated()
    m = (out := judged(registry, change, e=e, **kw)[0])[0].metrics
    assert float(m["coverage"]) == float(m["coverage:market_mid"]) == pytest.approx(known / 11, abs=1e-6) and float(m["coverage:model"]) == 1
    assert float(m["brier_minus_market_mid"]) == pytest.approx(0.04 - mean, abs=1e-6)
    assert ("coverage@base" in judge(e, {o.scenario: o.metrics for o in out[:5]}, attempts=1).failed) == (known < 11)


def test_a_supplied_market_mid_is_refused(registry):
    def change(setup, parts):
        both()(setup, parts)
        parts["forecasts"]["market_mid"] = parts["forecasts"]["random_walk"]
    with pytest.raises(ValueError, match="复算"):
        judged(registry, change)


@pytest.mark.parametrize("change, match", [
    (both(extra=[case(8, 3, series="OTHER")]), "重复作答"),
    (both(keep=lambda c: c.key != ("EV-M8", 8 * D + 3 * H), extra=[case(8, 3, series="OTHER")]), "不符"),
    (both(extra=[case(8, 0.5)]), "全集之外"),
    (both(extra=[case(8, 2.5)]), "全集之外"),
    (both(keep=lambda c: c.decision_time_ns != 8 * D + 3 * H), "漏答"),
    (both(keep=lambda c: c.event_ticker != "EV-M8"), "漏答"),
    (both(keep=lambda c: c.decision_time_ns != 8 * D + 3 * H, extra=[case(8, 3, result="no")]), "不符"),
])  # fmt: skip
def test_both_sides_answer_exactly_the_universe(registry, change, match):
    """G5-EVAL-21：双方共同漏掉难例、答别的系列或别的时刻，彼此完全一致也拒绝。"""
    with pytest.raises(ValueError, match=match):
        judged(registry, change)
    assert [r["status"] for r in finished(registry)] == ["failed"]


def test_answers_inside_the_settlement_tail_are_refused(registry):
    def change(setup, parts):
        shorten(D)(setup, parts)
        both()(setup, parts)
    out, _ = judged(registry, change, settlement_tail_ns=D)
    assert out[0].metrics["coverage:total"] == "11"

    def late(setup, parts):
        shorten(D)(setup, parts)
        both(extra=[case(setup.decision_end_ns // D)])(setup, parts)
    with pytest.raises(ValueError, match="全集之外"):
        judged(registry, late, settlement_tail_ns=D)


@pytest.mark.parametrize("hard, coverage, outcome", [(1, 21 / 22, None), (11, 0.5, "rejected"), (22, 0.0, "rejected")])
def test_honest_abstentions_stay_in_the_denominator(registry, hard, coverage, outcome):
    """放弃写明原因即可，但计入分母；低于登记的门槛即否决。"""
    e = rated()
    skip = lambda c: None if (c.decision_time_ns // D % 2) * 11 + c.decision_time_ns % D // H - 1 < hard else 0.8  # noqa: E731
    out, _ = judged(registry, both(model=skip), e=e)
    assert float(out[0].metrics["coverage"]) == pytest.approx(coverage) and ("brier_minus_market_mid" in out[0].metrics) == (hard == 1)  # 只剩一天可比时不给分差
    assert ("coverage" in str(judge(e, {o.scenario: o.metrics for o in out[:5]}, attempts=1).failed)) == bool(outcome)


@pytest.mark.parametrize("universe, match", [
    (lambda ts, end: [c for c in cases(ts, end) if c.decision_time_ns != 8 * D + 3 * H], "漏掉了 M8 的 1 个"),
    (lambda ts, end: [c for c in cases(ts, end) if c.event_ticker != "EV-M8"], "漏掉了 M8 的 11 个"),
    (lambda ts, end: [replace(c, markets=(replace(c.markets[0], close_time_ns=c.markets[0].close_time_ns - 9 * H),)) for c in cases(ts, end) if c.decision_time_ns % D < 3 * H], "漏掉了 M7"),
    (lambda ts, end: [*cases(ts, end), case(7, 2.5)], "决策表"),
    (lambda ts, end: [*cases(ts, end), case(end // D)], "决策表"),
    (lambda ts, end: [*cases(ts, end), case(7, 2)], "重复列入"),
    (lambda ts, end: [replace(c, series_ticker="OTHER") for c in cases(ts, end)], "登记之外的系列"),
    (lambda ts, end: [replace(c, excluded="too hard") for c in cases(ts, end)], "没有登记"),
    (lambda ts, end: [replace(c, labels=()) for c in cases(ts, end)], "结算不符"),
    (lambda ts, end: [case(c.decision_time_ns // D, c.decision_time_ns % D // H, result="no") for c in cases(ts, end)], "结算不符"),
    (lambda ts, end: [], "为空"),
])  # fmt: skip
def test_the_universe_itself_is_checked_against_the_registration_and_the_replay(registry, universe, match):
    def change(setup, parts):
        asked = [c for c in universe(range(setup.start_ns, setup.decision_end_ns, H), setup.end_ns) if c.labels]
        parts["forecasts"] = {k: [answer(c, p) for c in asked] for k, p in (("model", 0.8), ("random_walk", 0.5))}
    with pytest.raises(ValueError, match=match):
        judged(registry, change, universe)


def second(setup, parts):
    """每个事件另有一个市场 N，同样 1 时起有盘口、12 时出结果。"""
    w = parts["world"]
    for day in range(setup.start_ns // D, setup.end_ns // D):
        w.show(day * D + H, asks=((6000, 400),), bids=((4000, 400),), ticker=f"N{day}")
        w.settle(day * D + 12 * H, 0, f"N{day}")


def pair(c, **kw):
    """(M 单独一项, N 单独一项, 两者合为一项)。"""
    (m,), (x,) = c.markets, c.labels
    n, y = replace(m, ticker=m.ticker.replace("M", "N")), replace(x, ticker=x.ticker.replace("M", "N"), result="no")
    return c, replace(c, markets=(n,), labels=(y,), **kw), replace(c, markets=(m, n), labels=(x, y))


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("kw", [{}, {"excluded": ROW["scope"]["exclusions"][0]}, {"labels": ()}])
def test_one_decision_on_an_event_cannot_be_split(registry, tmp_path, flip, kw):
    """G5-EVAL-24：同一事件同刻的两个市场拆成两项，双方只答其中一项，不得以覆盖率掩盖；盲测失败仍封存。"""
    def split(times, end):
        return [replace(x, **(kw if x.markets[0].ticker[0] == "N" else {})) for c in cases(times, end) for x in pair(c)[:2][:: -1 if flip else 1]]

    def universe(times, end):
        return [pair(c)[2] for c in cases(times, end)] if good[0] else split(times, end)

    def change(setup, parts):
        second(setup, parts)
        asked = universe(range(setup.start_ns, setup.decision_end_ns, H), setup.end_ns)
        if not good[0]:  # 只答后列的一项；N 不可作答时只答 M
            asked = [c for c in asked if c.markets[0].ticker[0] == ("M" if kw or flip else "N")]
        parts["forecasts"] = {k: [answer(c, p) for c in asked] for k, p in (("model", 0.8), ("random_walk", 0.5))}
    good = [False]
    d = desk(registry, Lab(change=change), rated(), universe=universe, universe_id="pair/1")
    with pytest.raises(ValueError, match="拆成"):
        go(d)
    assert [r["status"] for r in finished(registry)] == ["failed"]
    good[0] = True
    m = go(d)[0].metrics  # 合为一项、两个市场都作答
    assert (m["coverage:total"], float(m["coverage"])) == ("44", 1)
    good[0] = False
    with pytest.raises(BlindRefused, match="中断"):
        d.blind({"size": "100"}, seed=1, code_commit=CODE)
    assert "拆成" in next((tmp_path / "sealed").iterdir()).read_text()


@pytest.mark.parametrize("edit, match", [
    (lambda c, i: pair(c)[2] if i % 2 else c, "缺少该事件的市场"),
    (lambda c, i: replace(c, group_id=f"g{i % 2}"), "前后不一"),
    (lambda c, i: replace(c, group_id="all"), "不得同组"),
    (lambda c, i: replace(c, event_ticker=f"{c.event_ticker}-{i % 2}", group_id=f"{c.event_ticker}-{i % 2}"), "两个事件"),
])  # fmt: skip
def test_an_event_keeps_its_markets_series_and_group(registry, edit, match):
    with pytest.raises(ValueError, match=match):
        judged(registry, second, lambda ts, end: [edit(c, i) for i, c in enumerate(cases(ts, end))])


def listing(hour, **label):
    """在每天正常的各项之外多列一项，并可改写全部标签。"""
    def universe(times, end):
        out = cases(times, end)
        out += [case(day, h) for day in range(times.start // D, end // D) for h in hour]
        return [replace(c, labels=tuple(replace(x, **{k: v(x) for k, v in label.items()}) for x in c.labels)) for c in out]
    return universe


def settled(setup, parts, **kw):
    w = parts["world"]
    for day in range(setup.start_ns // D, setup.end_ns // D):
        w.settle(day * D + 14 * H, 0, f"M{day}", revision=1, pay=False, **kw)


def closes(hour):
    def change(setup, parts):
        for day in range(setup.start_ns // D, setup.end_ns // D):
            parts["world"].event(day * D + hour * H, Kind.MARKET_CLOSE, None, f"M{day}", stream="life")
    return change


def answering(universe, *changes):
    """双方对可以作答的各项之外，也回答 `universe` 所列的其余各项。"""
    def change(setup, parts):
        for x in changes:
            x(setup, parts)
        asked = [c for c in universe(range(setup.start_ns, setup.decision_end_ns, H), setup.end_ns) if c.labels[0].available_at_ns > c.decision_time_ns]
        parts["forecasts"] = {k: [answer(c, p) for c in asked] for k, p in (("model", 0.8), ("random_walk", 0.5))}
    return change


@pytest.mark.parametrize("hour, changes, label", [
    (12, (), {"available_at_ns": lambda x: x.available_at_ns + 2 * H}),  # 公布同刻，标签自称两小时后才可知
    (13, (), {"available_at_ns": lambda x: x.available_at_ns + 2 * H}),  # 公布之后
    (13, (), {"evidence_id": lambda x: "other"}),
])  # fmt: skip
def test_a_label_cannot_claim_to_be_known_later_than_it_was(registry, hour, changes, label):
    """G5-EVAL-22：标签的可见时刻与证据须就是回放中的那一次公布。"""
    universe = listing([hour], **label)
    with pytest.raises(ValueError, match="结算不符"):
        judged(registry, answering(universe, *changes), universe)


CORRECTED = {"result": lambda x: "no", "available_at_ns": lambda x: x.available_at_ns + 2 * H}


@pytest.mark.parametrize("hour, changes, label", [
    (12, (settled,), CORRECTED), (13, (settled,), CORRECTED),  # 首次公布之后、改判之前
    (10, (closes(10),), {}), (11, (closes(10),), {}),  # 收盘同刻，收盘至公布之间
])  # fmt: skip
def test_nothing_is_scored_once_trading_ended_or_a_result_was_out(registry, hour, changes, label):
    """G5-EVAL-22：已收盘或已出结果的时刻即使列入全集也不得作答，只留在分母里；改判不重新打开预测区间。"""
    late = lambda ts, end: [c for c in listing([12, 13] if label else [], **label)(ts, end)]  # noqa: E731
    with pytest.raises(ValueError, match="不可作答"):
        judged(registry, answering(late, *changes), late)
    first = 12 if label else 10

    def honest(setup, parts):
        answering(lambda ts, end: [c for c in late(ts, end) if c.decision_time_ns % D < first * H], *changes)(setup, parts)
    m = judged(registry, honest, late)[0][0].metrics
    assert (m["coverage:total"], m["coverage:closed"]) == (("26", "4") if label else ("22", "4"))
    assert float(m["coverage"]) == pytest.approx(22 / 26 if label else 18 / 22)
    assert float(m["brier_minus_market_mid"]) == pytest.approx(0.64 - 0.2025 if label else -0.2625)


def test_decisions_before_any_quote_stay_in_the_denominator(registry):
    universe = listing([0])
    with pytest.raises(ValueError, match="不可作答"):
        judged(registry, answering(universe), universe)
    assert judged(registry, both(), universe)[0][0].metrics["coverage:closed"] == "2"


@pytest.mark.parametrize("side", ["model", "random_walk"])
@pytest.mark.parametrize("late, ok", [(0, True), (1, False), (7 * D, False)])
def test_every_prediction_uses_a_model_fitted_before_the_cutoff(registry, tmp_path, side, late, ok):
    """G5-EVAL-23：策略声明合规不够，逐份核对预测卡；拟合早于决策但晚于训练截止也不行。盲测失败仍封存。"""
    def fit(k, c, setup):
        """`side` 每个时段最后一天第一项的预测用晚拟合的模型。"""
        return setup.fit_cutoff_ns + (late if on and k == side and c.decision_time_ns == setup.end_ns - D + H else 0)
    on = True
    d = desk(registry, Lab(change=both(fit=fit)), rated(), universe=cases, universe_id="all/1")
    if ok:
        assert len(go(d)) == 10
        return
    with pytest.raises(ValueError, match="训练截止"):
        go(d)
    assert [r["status"] for r in finished(registry)] == ["failed"]
    on = False
    go(d)
    on = True
    with pytest.raises(BlindRefused, match="中断"):
        d.blind({"size": "100"}, seed=1, code_commit=CODE)
    assert "训练截止" in next((tmp_path / "sealed").iterdir()).read_text()


def test_registered_exclusions_count_against_coverage(registry):
    reason = ROW["scope"]["exclusions"][0]
    hard = lambda c: c.decision_time_ns % D == 3 * H  # noqa: E731
    out, _ = judged(registry, both(keep=lambda c: not hard(c)), lambda ts, end: [replace(c, excluded=reason) if hard(c) else c for c in cases(ts, end)])
    assert out[0].metrics["coverage:excluded"] == "2" and float(out[0].metrics["coverage"]) == pytest.approx(20 / 22)


def test_the_universe_is_fixed_before_the_run_and_shared_by_every_scenario(registry):
    with pytest.raises(ValueError, match="全集"):
        desk(registry, Lab(), rated())
    with pytest.raises(ValueError, match="版本"):
        Protocol(CASH, D, None, "x", universe=cases)
    assert Protocol(CASH, D, None, "x", universe=cases, universe_id="a").digest != Protocol(CASH, D, None, "x", universe=cases, universe_id="b").digest
    calls = []

    def drifting(times, end):
        calls.append(end)
        return [replace(c, group_id=f"{c.group_id}-{len(calls)}") for c in cases(times, end)]

    def change(setup, parts):
        asked = [replace(c, group_id=f"{c.group_id}-{len(calls)}") for c in cases(range(setup.start_ns, setup.decision_end_ns, H), setup.end_ns)]
        parts["forecasts"] = {k: [answer(c, 0.5) for c in asked] for k in ("model", "random_walk")}
    with pytest.raises(ValueError, match="全集不同"):
        judged(registry, change, drifting)


def adding(*extra, at=lambda t: True):
    """目录另有若干市场：(名称, 事件, 当日收盘的小时或空, 原因)。"""
    def edit(t, r):
        d = t // D
        more = tuple(member(f"{k}{d}", event and f"{event}{d}", None if close is None else d * D + close * H, why) for k, event, close, why in extra)
        return replace(r, members=r.members + more) if at(t) and 1 <= t % D // H < 12 else r
    return edit


@pytest.mark.parametrize("edit, match", [
    (adding(("N", "EV-M", 12, None)), "没有列入"),  # 同一事件的另一市场，全程没有盘口
    (adding(("Z", "EV-Z", 12, None)), "没有列入"),  # 整个事件被略去
    (adding(("Z", "EV-Z", 12, None), at=lambda t: t == 8 * D + 5 * H), "没有列入"),  # 只有一个时刻
    (lambda t, r: replace(r, members=()), "目录当时没有"),
    (lambda t, r: replace(r, members=tuple(replace(m, close_time_ns=m.close_time_ns + 1) for m in r.members)), "收盘时刻"),
    (lambda t, r: replace(r, members=tuple(replace(m, event_ticker="EV-OTHER") for m in r.members)), "事件"),
    (lambda t, r: replace(r, complete=t != 8 * D + 3 * H, reason="stale"), "stale"),
])  # fmt: skip
def test_the_universe_is_recovered_from_the_catalog_of_the_moment(registry, tmp_path, edit, match):
    """G5-EVAL-25：目录里有定义的市场，即使全程没有盘口，也不得从全集略去；目录证明不了完整时不评分。"""
    d = desk(registry, Lab(change=both()), rated(), catalog=Listing(edit), universe=cases, universe_id="all/1")
    with pytest.raises(ValueError, match=match):
        go(d)
    assert [r["status"] for r in finished(registry)] == ["failed"]


@pytest.mark.parametrize("extra, total, unusable, shared", [
    (("Z", "EV-Z", 12, "needs_mapping"), 44, 22, 22),  # 别的事件：只进分母
    (("N", "EV-M", None, "conflict"), 44, 44, 0),  # 同一事件：整项不可作答
    (("N", None, None, "unsupported"), 44, 44, 0),  # 连事件也读不出：可能就是这个事件的，同样整项不可作答
    (("Z", "EV-Z", 1, "needs_mapping"), 22, 0, 22),  # 已收盘
    (("Z", "EV-Z", 1, None), 22, 0, 22),
])  # fmt: skip
def test_markets_without_a_usable_definition_stay_in_the_denominator(registry, extra, total, unusable, shared):
    e, catalog = rated(), Listing(adding(extra))
    m = (out := judged(registry, both(keep=lambda c: shared), e=e, catalog=catalog)[0])[0].metrics
    assert (m["coverage:total"], m["coverage:unusable"], m["coverage:closed"]) == (str(total), str(unusable), "0")
    assert float(m["coverage"]) == pytest.approx(shared / total) and catalog.ages == {D}
    assert ("coverage@base" in judge(e, {o.scenario: o.metrics for o in out[:5]}, attempts=1).failed) == (shared < total)


@pytest.mark.parametrize("put", [None, "EV-M", "EV-B", "EV-X"], ids=["省略", "归A", "归B", "单列"])
def test_a_market_of_unknown_event_cannot_be_assigned_to_free_the_others(registry, put):
    """G5-EVAL-150-01：同刻有事件 A、B 和归属不明的 X。怎样列 X 都不改变分母与可答的集合：全部不可作答。"""
    def universe(times, end):
        out = []
        for c in cases(times, end):
            day = c.decision_time_ns // D
            _, other, _ = pair(c)
            other = replace(other, event_ticker=f"EV-B{day}", group_id=f"EV-B{day}")
            (m,), (x,) = other.markets, other.labels
            legs = {"EV-M": c, "EV-B": other}
            if put:
                extra, label = replace(m, ticker=f"X{day}"), replace(x, ticker=f"X{day}")
                to = legs.get(put) or replace(other, event_ticker=f"EV-X{day}", group_id=f"EV-X{day}", markets=(), labels=())
                legs[put] = replace(to, markets=(*to.markets, extra), labels=(*to.labels, label))
            out += legs.values()
        return out

    def quotes(setup, parts):
        second(setup, parts)
        for day in range(setup.start_ns // D, setup.end_ns // D):
            parts["world"].show(day * D + H, asks=((6000, 400),), bids=((4000, 400),), ticker=f"X{day}")
            parts["world"].settle(day * D + 12 * H, 0, f"X{day}")
    unknown = lambda t, r: replace(r, members=(*(m for m in r.members if m.ticker[0] != "X"), *adding(("X", None, None, "conflict"))(t, replace(r, members=())).members))  # noqa: E731
    m = judged(registry, quotes, universe, catalog=Listing(unknown))[0][0].metrics
    assert (m["coverage:total"], m["coverage:unusable"], m["coverage"]) == ("66", "66", "0")


def test_an_unusable_market_may_also_be_quoted_or_listed(registry):
    """不可用的市场有盘口，或接入方已把它列入全集，都只计一次。"""
    edit = lambda t, r: replace(r, members=tuple(replace(m, reason="conflict", close_time_ns=None) if m.ticker[0] == "N" else m for m in r.members))  # noqa: E731
    both_listed = judged(registry, second, lambda ts, end: [pair(c)[2] for c in cases(ts, end)], catalog=Listing(edit))[0][0].metrics
    only_quoted = judged(registry, second, catalog=Listing(adding(("N", "EV-M", None, "conflict"))))[0][0].metrics
    for m in (both_listed, only_quoted):
        assert (m["coverage:total"], m["coverage:unusable"], m["coverage"]) == ("44", "44", "0")


@pytest.mark.parametrize("seen, total", [(0, "22"), (1, "44")])
def test_an_event_whose_markets_are_still_unseen_counts_once(registry, seen, total):
    """目录走完之后才提到的事件，市场数目未知，至少计一项；走完时已知而没有市场的，当时没有未收盘的市场。"""
    edit = lambda t, r: replace(r, events_without_markets=(CatalogEvent("EV-Z", seen, "ev"),)) if 1 <= t % D // H < 12 else r  # noqa: E731
    assert judged(registry, both(), catalog=Listing(edit))[0][0].metrics["coverage:total"] == total


def test_the_catalog_and_its_age_limit_are_fixed_beforehand(registry):
    kw = {"universe": cases, "universe_id": "all/1"}
    with pytest.raises(ValueError, match="龄期"):
        desk(registry, Lab(), rated(), **kw, max_listing_age_ns=None)
    with pytest.raises(ValueError, match="目录"):
        OutOfSample(registry, rated().experiment_id, Lab(), fees=Fees(FREE), inputs={}, protocol=Protocol(CASH, D, None, "x", **kw, max_listing_age_ns=D))
    assert Protocol(CASH, D, None, "x", **kw, max_listing_age_ns=D).digest != Protocol(CASH, D, None, "x", **kw, max_listing_age_ns=2 * D).digest


def test_only_rolling_phases_run_outside_the_seal(registry):
    d = desk(registry, Lab())
    for phase in ("train", "blind"):
        with pytest.raises(ValueError):
            go(d, phase)
    assert {o.fold for o in go(d, "validation")} == {0, 1}
    assert BASE in d.scenarios
