"""样本外入口：真实回放、撮合与账本，结果逐项手算。每天一个市场，2 时买入，12 时结算。全部为合成数据。"""

import copy
import json
from dataclasses import replace
from pathlib import Path

import pytest
from test_trading_export import ENV, FEES, FREE, RULES, D, Fees, H, World

from kqr.ledger.fees import terms_from_version
from kqr.models.interface import Label, MarketTerms, ModelCard, Prediction, PredictionRequest, State, TrainingExample
from kqr.replay.api import Tier
from kqr.replay.baselines import FixedIntents, NeverTrade
from kqr.replay.engine import ReplayConfig, replay
from kqr.research.experiment import BASE, Experiment, evidence_names
from kqr.research.export import Source
from kqr.research.outofsample import CANDIDATE, NO_TRADE, Completed, OutOfSample, Protocol
from kqr.research.registry import BlindRefused, Registry
from kqr.research.stress import Stress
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
            w.show(t + H, asks=((self.ask(t // D), 400), (6000, 400)), ticker=m)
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


def desk(registry, lab, e=None, fees=None, **kw):
    e = e or experiment()
    registry.register(e)
    protocol = Protocol(**({"opening_cash_e6": CASH, "max_quote_age_ns": D, "group_of": lambda m: m.event_ticker, "group_rule": "event/1"} | kw))
    return OutOfSample(registry, e.experiment_id, lab, fees=fees or Fees(FREE), inputs={}, protocol=protocol)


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
@pytest.mark.parametrize("swap, match", [(swap_inputs, "inputs"), (swap_cash, "期初资金"), (swap_fees, "fees"), (swap_scenario, "fees")])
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


def forecast(p, day, market="M"):
    m = MarketTerms(f"{market}{day}", "sha", "greater", "1", None, "x", day * D + 12 * H, "def", "V1", 0)
    req = PredictionRequest(ENV, "SYN", f"EV-{market}{day}", (m,), day * D + 2 * H, "f", ())
    answer = Prediction.answer(req, card=ModelCard("m", "1", "raw", "f", 0), states=(State("yes", p, (m.ticker,)), State("no", 1 - p), State("x", 0.0, abnormal=True)), intervals={m.ticker: (p, p)}, interval_level=None, evidence_ids=())
    return TrainingExample(req, (Label(m.ticker, "yes", "e", "V1", day * D + 12 * H),), f"EV-{market}{day}"), answer


def test_forecast_criteria_are_scored_from_the_predictions(registry):
    """0.8 对 0.5，结果为 YES：0.04 − 0.25 = −0.21。"""
    e = experiment(criteria=ROW["criteria"])
    days = lambda s: range(s.start_ns // D, s.end_ns // D)  # noqa: E731
    lab = Lab(change=lambda s, p: p.update(forecasts={"model": [forecast(0.8, d) for d in days(s)] + [forecast(0.8, s.start_ns // D, "X")], "market_mid": [forecast(0.5, d) for d in days(s)]}))
    out = go(desk(registry, lab, e))
    assert float(out[0].metrics["brier_minus_market_mid"]) == pytest.approx(-0.21)
    assert out[0].metrics["brier_minus_market_mid:only_model"] == "1"
    first = finished(registry)[0]["evidence"]
    lab.change = lambda s, p: p.update(forecasts={"model": [forecast(0.8, d) for d in days(s)], "market_mid": [forecast(0.5, d) for d in days(s)]})
    go(desk(registry, lab, e))
    again = finished(registry)[10]["evidence"]
    assert first["forecast:model"] != again["forecast:model"] and first["forecast:market_mid"] == again["forecast:market_mid"]
    lab.change = lambda s, p: p.update(forecasts={"model": [forecast(0.8, 9)], "market_mid": [forecast(0.5, 9)]})
    with pytest.raises(ValueError, match="不在本时段"):
        go(desk(registry, lab, e))
    lab.change = lambda s, p: None
    with pytest.raises(ValueError, match="缺少"):
        go(desk(registry, lab, e))


def test_only_rolling_phases_run_outside_the_seal(registry):
    d = desk(registry, Lab())
    for phase in ("train", "blind"):
        with pytest.raises(ValueError):
            go(d, phase)
    assert {o.fold for o in go(d, "validation")} == {0, 1}
    assert BASE in d.scenarios
