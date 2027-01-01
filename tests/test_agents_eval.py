"""公共对照实验：传统基准、逐家、投票、均值、辩论与等预算重复。"""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from agents_synthetic import BUCKETS, T0, S, Scripted, member, task
from kqr.agents.aggregate import Rule
from kqr.agents.council import DebatePlan
from kqr.agents.receipts import Receipts
from kqr.agents.tape import Recorder, Tape
from kqr.agents.types import AllowList, flat
from kqr.models.interface import Abstention, Feature, Label, ModelCard, Prediction, State
from kqr.research.council import Design, PanelPlan, Sample, evaluate, load_design, run
from kqr.research.experiment import Resampling

ROOT = Path(__file__).resolve().parents[1]
DAY = 86_400 * S
RS = Resampling(0, 1, 1000, 7)
ABC = tuple(member(x) for x in "abc")
OPEN = AllowList({"fixture": frozenset({"synthetic"})})
RULES = (Rule("max_voting"), Rule("mean_probability"))
PANEL = PanelPlan("trio", "base", ABC, RULES, 30 * S, DebatePlan(1, 20 * S, 20 * S), True)
DESIGN = Design((PANEL,), {"flat": "base"}, "flat", ("mid_price",), 100, 10_000, llm_enabled=True)


class Flat:
    def predict(self, request):
        t = request.markets[0].ticker
        states = (State("yes", 0.5, (t,)), State("no", 0.5), State("x", 0.0, abnormal=True))
        return Prediction.answer(request, card=ModelCard("flat", "1", "raw", "f1", 0), states=states, intervals={t: (0.5, 0.5)}, interval_level=None, evidence_ids=())


def sample(i, **kw):
    t = task(f"s{i}", event=f"E{i}", t0=T0 + i * DAY, deadline=T0 + i * DAY + 120 * S, **kw)
    return Sample(f"s{i}", f"E{i}", {"base": t})


def label(s, *yes, result=None):
    r = s.tasks["base"].request
    return tuple(Label(m.ticker, result or ("yes" if m.ticker.split("-")[1] in yes else "no"), "lab", "V1", r.decision_time_ns + 700 * S) for m in r.markets)


SAMPLES = [sample(i) for i in range(4)]
LABELS = {s.sample_id: label(s, *(["A"] if i % 2 == 0 else [])) for i, s in enumerate(SAMPLES)}


def agents():
    return {"a": Scripted(0.9, 0.9), "b": Scripted(0.6, 0.7), "c": Scripted(0.3, 0.8)}


def go(design=DESIGN, samples=SAMPLES, who=None, labels=LABELS, **kw):
    r = run(design, samples, {"flat": Flat()}, who if who is not None else agents(), OPEN, receipts=Receipts(OPEN))
    return r, evaluate(r, samples, labels, RS, alpha=0.05, **kw)


def test_every_arm_is_reported_on_the_same_samples():
    _, rep = go()
    assert set(rep.arms) == {
        "baseline/flat", "trio/single/a", "trio/single/b", "trio/single/c", "trio/max_voting", "trio/mean_probability",
        "trio/debate/max_voting", "trio/debate/mean_probability", "trio/repeat/max_voting", "trio/repeat/mean_probability",
    }  # fmt: skip
    assert {a.samples for a in rep.arms.values()} == {4}


def test_hand_computed_scores_and_votes():
    _, rep = go()
    assert rep.arms["trio/mean_probability"].forecast.brier.mean == pytest.approx((0.4**2 + 0.6**2) / 2)
    assert rep.arms["trio/debate/mean_probability"].forecast.brier.mean == pytest.approx((0.2**2 + 0.8**2) / 2)
    vote = rep.arms["trio/max_voting"]
    assert vote.forecast is None and (vote.decided, vote.correct) == (4, 2)
    assert rep.arms["trio/single/c"].correct == 2


def test_votes_and_mean_share_one_first_round_and_repeat_matches_debate_budget():
    who = agents()
    r, rep = go(who=who)
    assert [sum(t.phase == p for t in who["a"].turns) for p in ("answer", "challenge", "revise")] == [12, 4, 4]  # 首轮 1 次加 2 次重复
    assert rep.arms["trio/max_voting"].calls == rep.arms["trio/mean_probability"].calls == 12
    assert rep.arms["trio/debate/mean_probability"].calls == rep.arms["trio/repeat/mean_probability"].calls == 36
    assert rep.arms["trio/single/a"].calls == 4


def test_panels_with_the_same_members_run_separately_and_never_share_receipts():
    """第二组的同名成员没有用工具，不能引用第一组的回执，也不因重复调用而失败。"""
    receipts, issued = Receipts(OPEN), []

    class FirstOnly(Scripted):
        def act(self, turn):
            reply = super().act(turn)
            if turn.scope == "one" and turn.phase == "answer":
                issued.append(receipts.record(turn, "book", {}, {}, "synthetic", available_at_ns=T0 - S, returned_at_ns=turn.opens_at_ns))
            return replace(reply, payload=reply.payload | {"evidence_ids": [issued[0].evidence_id]}) if turn.phase == "answer" else reply

    members = (member("a", tools=("book",)), *ABC[1:])
    one, two = (PanelPlan(n, "base", members, RULES, 30 * S) for n in ("one", "two"))
    who = agents() | {"a": FirstOnly(0.9)}
    tape = Tape()
    r = run(replace(DESIGN, panels=(one, two)), SAMPLES[:1], {"flat": Flat()}, {k: Recorder(v, tape, receipts) for k, v in who.items()}, OPEN, receipts=receipts)
    got = {t.panel: t.initial.answers[0].status for t in r.transcripts}
    assert got == {"one": "ok", "two": "unknown_evidence"}
    assert [len(who[x].turns) for x in "abc"] == [2, 2, 2] and len(tape.dumps().splitlines()) == 6
    assert {x.arm: x.calls for x in r.records if x.arm.endswith("voting")} == {"one/max_voting": 3, "two/max_voting": 3}


@pytest.mark.parametrize("case, debate, repeat, ended", [
    ("full", 9, 9, "completed"),
    ("agreed", 3, 9, "agreed"),
    ("deadline", 6, 9, "deadline"),
    ("budget", 3, 6, "budget_exhausted"),
])
def test_actual_calls_of_debate_and_repeat_are_disclosed_per_sample(case, debate, repeat, ended):
    """G5-AGENTS-118-05：独立重复只与辩论的上限相同，实际差额逐样本写明。"""
    plan, limit, who = PANEL, 100, agents()
    if case == "agreed":
        plan = replace(PANEL, debate=replace(PANEL.debate, stop_spread=1.0))
    if case == "deadline":
        who = {k: Scripted(0.6, delay=61 * S) for k in "abc"}
        plan = replace(PANEL, answer_timeout_ns=61 * S, debate=DebatePlan(1, 61 * S, 20 * S))
    if case == "budget":
        limit = 8  # 首轮 3 次后不够一轮辩论的 6 次，余下只够一次独立重复
    r, rep = go(replace(DESIGN, panels=(plan,), calls_per_sample=limit), who=who)
    for x in r.records:
        if "/debate/" in x.arm:
            assert (x.planned_calls, x.calls, x.calls_over_debate) == (9, debate, None)
        if "/repeat/" in x.arm:
            assert (x.planned_calls, x.calls, x.calls_over_debate) == (9, repeat, repeat - debate)
    assert {t.debate.ended for t in r.transcripts} == {ended}
    arm = rep.arms["trio/repeat/mean_probability"]
    assert (arm.planned_calls, arm.calls, arm.calls_over_debate, arm.uneven_samples) == (36, 4 * repeat, 4 * (repeat - debate), 4 * (repeat != debate))
    assert rep.arms["trio/debate/mean_probability"].calls_over_debate is None


def swapped(t):
    """互换两个普通状态的支付：市场、决策、特征与标签都不变，票的对错却会翻转。"""
    yes, no, odd = t.states
    return replace(t, states=(replace(yes, yes_markets=no.yes_markets), replace(no, yes_markets=yes.yes_markets), odd))


@pytest.mark.parametrize("llm", [True, False])
@pytest.mark.parametrize("labelled", [True, False])
@pytest.mark.parametrize("change", [
    lambda s: replace(s, tasks={"base": swapped(s.tasks["base"])}),
    lambda s: replace(s, group_id="one"),
    lambda s: replace(s, tasks={"base": replace(s.tasks["base"], rules_version="rules-2")}),
    lambda s: replace(s, tasks={"base": replace(s.tasks["base"], snapshot_id="snap-2")}),
    lambda s: replace(s, tasks={**s.tasks, "extra": s.tasks["base"]}),
])
def test_scoring_refuses_samples_that_differ_from_the_run(change, labelled, llm):
    """G5-AGENTS-118-06：评分只接受运行时的那份样本清单，没有标签的样本与关闭大模型时也一样。"""
    r = run(replace(DESIGN, llm_enabled=llm), SAMPLES, {"flat": Flat()}, agents(), OPEN)
    labels = {k: v for k, v in LABELS.items() if labelled or k != "s1"}
    with pytest.raises(ValueError, match="运行时不同.*s1"):
        evaluate(r, [change(s) if s.sample_id == "s1" else s for s in SAMPLES], labels, RS, alpha=0.05)


@pytest.mark.parametrize("samples", [[*SAMPLES, SAMPLES[0]], [*SAMPLES, replace(SAMPLES[0], group_id="one")], SAMPLES[1:], [*SAMPLES, sample(9)]])
def test_scoring_refuses_repeated_missing_or_extra_samples(samples):
    r, _ = go()
    with pytest.raises(ValueError, match="与运行不符"):
        evaluate(r, samples, LABELS, RS, alpha=0.05)


def test_order_is_irrelevant_labels_may_come_later_and_the_report_names_its_samples():
    r, rep = go()
    assert flat(evaluate(r, SAMPLES[::-1], LABELS, RS, alpha=0.05)) == flat(rep)
    partly = evaluate(r, SAMPLES, {"s0": LABELS["s0"]}, RS, alpha=0.05)
    assert partly.arms["trio/max_voting"].unsettled == 3 and partly.samples_digest == rep.samples_digest
    assert flat(go(samples=SAMPLES[::-1])[1]) == flat(rep)
    regrouped = [replace(s, group_id="one") for s in SAMPLES]
    assert go(samples=regrouped)[1].samples_digest != rep.samples_digest


def test_llm_switch_off_touches_no_agent_and_leaves_the_baseline_unchanged():
    class Bomb:
        def __getitem__(self, k):
            raise AssertionError("不得取用")

    off = replace(DESIGN, llm_enabled=False)
    r = run(off, SAMPLES, {"flat": Flat()}, Bomb(), None)
    rep = evaluate(r, SAMPLES, LABELS, RS, alpha=0.05)
    assert set(rep.arms) == {"baseline/flat"} and rep.comparisons == {}
    assert flat(rep.arms["baseline/flat"].forecast.brier.mean) == flat(go()[1].arms["baseline/flat"].forecast.brier.mean)
    assert DESIGN != Design((PANEL,), {"flat": "base"}, "flat", (), 1, 1) and not Design((), {"flat": "base"}, None, (), 0, 0).llm_enabled


def test_labels_change_scores_but_never_predictions():
    r1, a = go()
    r2, b = go(labels={s.sample_id: label(s, "A") for s in SAMPLES})
    assert flat(r1.records) == flat(r2.records)
    assert a.arms["trio/single/a"].correct != b.arms["trio/single/a"].correct


def test_abstentions_timeouts_and_unsettled_stay_in_the_denominator():
    who = agents() | {"c": Scripted(0.3, delay=31 * S), "b": Scripted({"abstain": "x"})}
    labels = {k: v for k, v in LABELS.items() if k != "s3"}
    _, rep = go(who=who, labels=labels)
    mean = rep.arms["trio/mean_probability"]
    assert (mean.samples, mean.unsettled, mean.abstained) == (4, 1, {"quorum": 4})
    assert mean.failures == {"abstained": 4, "late": 4} and (mean.answered, mean.settled_rate, mean.answered_settled_rate, mean.scored_markets) == (0, 0.75, 0, 0)
    assert rep.arms["trio/single/c"].abstained == {"late": 4}


def test_coverage_has_one_meaning_for_votes_and_probabilities():
    """G5-AGENTS-118-10：多市场样本，先没有标签，再逐步补齐。投票与概率的比例始终可比。"""
    samples = [sample(i, states=BUCKETS) for i in range(4)]
    hot = {"probabilities": {"low": 0.6, "mid": 0.2, "high": 0.2, "gap": 0.0, "abnormal": 0.0}, "evidence_ids": ["idx"]}
    plan = replace(PANEL, debate=None, repeat_control=False)
    r = run(replace(DESIGN, panels=(plan,), baselines={}, reference=None), samples, {}, {"a": Scripted(hot), "b": Scripted(hot), "c": Scripted({"abstain": "x"})}, OPEN)
    for n, settled in ((0, 0.0), (2, 0.5), (4, 1.0)):
        rep = evaluate(r, samples, {s.sample_id: label(s, "L") for s in samples[:n]}, RS, alpha=0.05)
        vote, mean = (rep.arms[f"trio/{x}"] for x in ("max_voting", "mean_probability"))
        for arm in (vote, mean):
            assert (arm.samples, arm.answer_rate, arm.settled_rate, arm.answered_settled_rate, arm.answered_settled) == (4, 1.0, settled, settled, n)
        assert (vote.scored_markets, mean.scored_markets, mean.markets) == (None, 3 * n, 12)
        assert (rep.common.decided, rep.common.decided_rate, rep.common.scored, rep.common.scored_rate) == (n, settled, 3 * n, settled)
        assert "trio/single/c" not in {*rep.common.decided_arms, *rep.common.scored_arms} and "trio/max_voting" not in rep.common.scored_arms


def test_methods_are_compared_only_where_all_of_them_answered():
    """a 只答前两个样本且全对，b 全答只对一半：各自的正确数不可比，共同部分只有前两个。"""
    class Two(Scripted):
        def act(self, turn):
            self.payloads = [{"s0": 0.9, "s1": 0.1}.get(turn.task.sample_id, {"abstain": "x"})]
            return super().act(turn)

    plan = PanelPlan("duo", "base", ABC[:2], (), 30 * S)
    r, rep = go(replace(DESIGN, panels=(plan,)), who={"a": Two(), "b": Scripted(0.9)})
    assert [(rep.arms[f"duo/single/{x}"].correct, rep.arms[f"duo/single/{x}"].decided) for x in "ab"] == [(2, 2), (2, 4)]
    c = rep.common
    assert c.decided_arms == ("duo/single/a", "duo/single/b")  # 基准恒为平票，没有分类结论
    assert (c.decided, dict(c.correct)) == (2, {"duo/single/a": 2, "duo/single/b": 1})
    assert c.scored == 2 and dict(c.brier) == pytest.approx({"baseline/flat": 0.25, "duo/single/a": 0.01, "duo/single/b": 0.41})


def alone(p, result=None, n=2):
    """只有一位成员，P(YES) 或纯分类由 p 给出。result 为 scalar 表示异常结算。"""
    plan = PanelPlan("solo", "base", ABC[:1], (), 30 * S)
    labels = {s.sample_id: label(s, "A", result=result) for s in SAMPLES[:n]}
    rep = go(replace(DESIGN, panels=(plan,), baselines={}, reference=None), who={"a": Scripted(p)}, labels=labels)[1]
    a = rep.arms["solo/single/a"]
    return (a.answer_rate, a.settled_rate, a.answered_settled_rate, a.decided_rate, a.scored_rate, a.scored_markets), rep.common


@pytest.mark.parametrize("p, result, expected", [
    (0.5, "scalar", (1.0, 0.5, 0.5, 0.0, 0.0, 0)),  # 平票加异常结算：有作答也有结果，两种分都打不了
    (0.5, None, (1.0, 0.5, 0.5, 0.0, 0.5, 2)),  # 普通平票：没有分类，仍算概率分
    (0.9, "scalar", (1.0, 0.5, 0.5, 0.5, 0.0, 0)),  # 异常结算有对应状态，能判分类，不算概率分
    ({"choice": "yes", "evidence_ids": ["idx"]}, None, (1.0, 0.5, 0.5, 0.5, 0.0, 0)),  # 只给分类
    (0.9, None, (1.0, 0.5, 0.5, 0.5, 0.5, 2)),
])
def test_answered_and_settled_is_not_the_same_as_scorable(p, result, expected):
    """G5-AGENTS-165-01"""
    assert alone(p, result)[0] == expected


def test_one_participant_or_nothing_in_common_is_not_a_comparison():
    c = alone(0.9)[1]
    assert (c.decided_arms, c.scored_arms, c.decided) == (("solo/single/a",),) * 2 + (2,) and [x for x in c.notes if "不构成比较" in x] == list(c.notes) and len(c.notes) == 2

    class Only(Scripted):
        def __init__(self, *ids):
            super().__init__()
            self.ids = ids

        def act(self, turn):
            self.payloads = [0.9 if turn.task.sample_id in self.ids else {"abstain": "x"}]
            return super().act(turn)

    plan = PanelPlan("duo", "base", ABC[:2], (), 30 * S)
    c = go(replace(DESIGN, panels=(plan,), baselines={}, reference=None), who={"a": Only("s0", "s1"), "b": Only("s2", "s3")})[1].common
    assert (len(c.decided_arms), c.decided, len(c.scored_arms), c.scored, dict(c.brier)) == (2, 0, 2, 0, {}) and c.notes == ("分类：没有共同部分", "概率：没有共同部分")
    assert go()[1].common.notes == ()


def test_demo_lists_both_participant_lists_even_when_nothing_is_shared():
    """G5-AGENTS-173-02：两种方法全是平票，且各答不同的样本。"""
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        from council_demo import shared
    finally:
        sys.path.pop(0)

    class Only(Scripted):
        def __init__(self, *ids):
            super().__init__()
            self.ids = ids

        def act(self, turn):
            self.payloads = [0.5 if turn.task.sample_id in self.ids else {"abstain": "x"}]
            return super().act(turn)

    plan = PanelPlan("duo", "base", ABC[:2], (), 30 * S)
    c = go(replace(DESIGN, panels=(plan,), baselines={}, reference=None), who={"a": Only("s0", "s1"), "b": Only("s2", "s3")})[1].common
    text = shared(c)
    assert (c.decided_arms, c.scored_arms, dict(c.brier)) == ((), ("duo/single/a", "duo/single/b"), {})
    assert [x.split() for x in text if "duo/" in x] == [["duo/single/a", "Brier", "-"], ["duo/single/b", "Brier", "-"]]
    assert text[-2:] == ["分类：没有方法参加", "概率：没有共同部分"]


def test_latency_is_measured_to_the_moment_the_result_is_usable():
    who = agents() | {"b": Scripted(0.6, 0.7, delay=9 * S)}
    _, rep = go(who=who)
    assert rep.arms["trio/mean_probability"].latency_ns["p50"] == 9 * S
    assert rep.arms["trio/debate/mean_probability"].latency_ns["p50"] == 27 * S
    assert rep.arms["trio/single/a"].latency_ns["p50"] == 5 * S
    assert rep.arms["baseline/flat"].latency_ns["p50"] == 0


def test_unknown_cost_is_not_counted_as_free():
    who = agents() | {"a": Scripted(0.9, cost_micro_usd=None), "b": Scripted(0.6, cost_micro_usd=10)}
    _, rep = go(who=who)
    mean = rep.arms["trio/mean_probability"]
    assert (mean.known_cost_micro_usd, mean.unknown_cost_calls) == (40, 4)


def test_call_that_was_never_sent_is_not_an_unknown_cost():
    """适配器在发出之前就拒绝的调用，尝试次数为零，没有产生费用。"""
    who = agents() | {"a": Scripted(0.9, status="denied", cost_micro_usd=None, attempts=0)}
    _, rep = go(who=who)
    a = rep.arms["trio/single/a"]
    assert (a.unknown_cost_calls, a.failures) == (0, {"denied": 4})


def test_debate_statistics():
    _, rep = go()
    d = rep.debates["trio"]
    assert (d.samples, d.changed_votes, d.to_correct, d.to_wrong, d.converged_wrong) == (4, 4, 2, 2, 2)
    assert (d.spread_before, d.spread_after) == (pytest.approx(0.6), pytest.approx(0.2))


def debated(first, last, *yes):
    """一个样本上三位成员首轮与末轮的 P(YES)，文本为放弃。"""
    give = lambda p: {"abstain": p} if isinstance(p, str) else p  # noqa: E731
    who = {k: Scripted(give(x), give(y)) for k, x, y in zip("abc", first, last, strict=True)}
    d = go(samples=SAMPLES[:1], who=who, labels={"s0": label(SAMPLES[0], *yes)})[1].debates["trio"]
    return d.changed_votes, d.to_correct, d.to_wrong, d.converged_wrong, d.gained_votes, d.lost_votes


@pytest.mark.parametrize("first, last, yes, expected", [
    ((0.5, 0.9, 0.9), (0.6, 0.9, 0.9), ["A"], (0, 0, 0, 0, 1, 0)),  # 平票变为正确的票，不是改对
    ((0.6, 0.9, 0.9), (0.5, 0.9, 0.9), ["A"], (0, 0, 0, 0, 0, 1)),  # 反向也不是改错
    ((0.5, 0.1, 0.1), (0.1, 0.1, 0.1), ["A"], (0, 0, 0, 0, 1, 0)),  # 原本没有两个不同的选项，不是由分歧收敛到错误
    ((0.9, 0.1, 0.1), (0.1, 0.1, 0.1), ["A"], (1, 0, 1, 1, 0, 0)),  # 真正由分歧收敛到错误
    ((0.1, 0.9, 0.9), (0.9, 0.9, 0.9), ["A"], (1, 1, 0, 0, 0, 0)),  # 真正改对
    (("x", 0.9, 0.9), (0.1, 0.9, 0.9), ["A"], (0, 0, 0, 0, 1, 0)),  # 放弃变为错误的票，不是改错
    ((0.9, 0.1, 0.1), ("x", 0.1, 0.1), ["A"], (0, 0, 0, 0, 0, 1)),  # 末轮不是全员有票，不算收敛
])
def test_ties_and_missing_votes_are_not_wrong_or_changed_votes(first, last, yes, expected):
    """G5-AGENTS-118-08"""
    assert debated(first, last, *yes) == expected


class Forbidden(Scripted):
    """基准与成员都不得在核对环境之前被用到。"""

    def act(self, turn):
        raise AssertionError("已派发")

    def predict(self, request):
        raise AssertionError("已预测")

    def denied(self, sources, member):
        raise AssertionError("已核对外发")


@pytest.mark.parametrize("llm", [True, False])
@pytest.mark.parametrize("baselines", [{"flat": "base"}, {}])
@pytest.mark.parametrize("production", ["s0", "s3"])
def test_mixed_environments_are_refused_before_anything_runs(production, baselines, llm):
    """G5-AGENTS-118-07：没有标签的生产样本不能让合成评分挂在生产环境名下。"""
    mixed = [sample(i, env="production", forward=True) if f"s{i}" == production else sample(i) for i in range(4)]
    no = Forbidden()
    with pytest.raises(ValueError, match="不同环境"):
        run(replace(DESIGN, llm_enabled=llm, baselines=baselines, reference=None), mixed, {"flat": no}, dict.fromkeys("abc", no), no)


@pytest.mark.parametrize("llm", [True, False])
@pytest.mark.parametrize("baselines", [{"flat": "base"}, {}])
@pytest.mark.parametrize("labelled", [(), ("s1",), ("s1", "s2"), ("s0", "s1", "s2", "s3")])
@pytest.mark.parametrize("production", ["s0", "s3"])
def test_scoring_checks_the_environment_of_every_sample(production, labelled, baselines, llm):
    """即使运行记录来自别处，评分时仍按完整清单复核，与是否有标签无关。"""
    design = replace(DESIGN, llm_enabled=llm, baselines=baselines, reference=None)
    other = [sample(i, env="production", forward=True) for i in range(4)]
    a, b = (run(design, xs, {"flat": Flat()}, agents(), OPEN) for xs in (SAMPLES, other))
    pick = lambda xs, ys: [y if x.sample_id == production else x for x, y in zip(xs, ys, strict=True)]  # noqa: E731
    mixed = replace(a, samples={k: (b if k == production else a).samples[k] for k in a.samples}, records=tuple(y if x.sample_id == production else x for x, y in zip(a.records, b.records, strict=True)))
    with pytest.raises(ValueError, match="不同环境"):
        evaluate(mixed, pick(SAMPLES, other), {k: LABELS[k] for k in labelled}, RS, alpha=0.05)


@pytest.mark.parametrize("env", ["synthetic", "production"])
def test_one_environment_is_named_whatever_is_labelled(env):
    samples = [sample(i, env=env, forward=env == "production") for i in range(4)]
    r = run(DESIGN, samples, {"flat": Flat()}, agents(), OPEN)
    before, seen = flat(r.records), set()
    for n in (0, 2, 4):
        rep = evaluate(r, samples, {s.sample_id: LABELS[s.sample_id] for s in samples[:n]}, RS, alpha=0.05)
        assert rep.environment == env and rep.arms["baseline/flat"].unsettled == 4 - n
        seen.add(rep.samples_digest)
    assert len(seen) == 1 and flat(r.records) == before


def test_one_decision_cannot_appear_under_two_sample_ids():
    again = replace(SAMPLES[0], sample_id="s9", tasks={"base": replace(SAMPLES[0].tasks["base"], sample_id="s9")})
    with pytest.raises(ValueError, match="同一次决策"):
        run(DESIGN, [*SAMPLES, again], {"flat": Flat()}, agents(), OPEN)


def views(i, **kw):
    """同一样本的两个输入视图：exp 为历史补算的探索输入，base 不是。"""
    s = sample(i, **kw)
    t = s.tasks["base"]
    return replace(s, tasks={"base": t, "exp": replace(t, request=replace(t.request, exploratory=True))})


@pytest.mark.parametrize("llm", [True, False])
@pytest.mark.parametrize("make", [
    lambda d: replace(d, baselines={"x": "exp"}, panels=(replace(PANEL, name="baseline/x"),)),
    lambda d: replace(d, baselines={"single/a": "base"}, panels=(replace(PANEL, name="baseline"),)),
    lambda d: replace(d, baselines={"single/a": "base"}),
    lambda d: replace(d, panels=(replace(PANEL, name="baseline"),)),
    lambda d: replace(d, panels=(replace(PANEL, name="tr/io"),)),
    lambda d: replace(d, panels=(replace(PANEL, members=(member("a/b"), *ABC)),)),
    lambda d: replace(d, baselines={"a vs b": "base"}),
    lambda d: replace(d, baselines={"": "base"}),
])
def test_names_that_could_collide_are_refused_before_a_run_exists(make, llm):
    """G5-AGENTS-118-09：没有启用的组也检查。设计构造不出来，就不可能有任何调用。"""
    with pytest.raises(ValueError, match="名"):
        make(replace(DESIGN, llm_enabled=llm, reference=None))


@pytest.mark.parametrize("llm", [True, False])
@pytest.mark.parametrize("flip", [True, False])
def test_every_method_has_one_row_per_sample_in_its_own_view(llm, flip):
    """基准用探索视图，成员组用另一视图，标签由空补齐，样本与视图的次序互换。"""
    samples = [views(i) for i in range(4)]
    if flip:
        samples = [replace(s, tasks=dict(reversed(s.tasks.items()))) for s in reversed(samples)]
    r = run(replace(DESIGN, llm_enabled=llm, baselines={"flat": "exp"}), samples, {"flat": Flat()}, agents(), OPEN)
    assert {x.arm: x.view for x in r.records} == {"baseline/flat": "exp"} | ({a: "base" for a in go()[1].arms if a != "baseline/flat"} if llm else {})
    for labels in ({}, LABELS):
        with pytest.raises(ValueError, match="探索"):
            evaluate(r, samples, labels, RS, alpha=0.05)
        rep = evaluate(r, samples, labels, RS, alpha=0.05, exploratory=True)
        assert rep.exploratory and {a.samples for a in rep.arms.values()} == {4}


def test_an_idle_panel_does_not_make_the_baseline_exploratory():
    samples = [views(i) for i in range(4)]
    r = run(replace(DESIGN, llm_enabled=False, panels=(replace(PANEL, view="exp"),)), samples, {"flat": Flat()}, None, None)
    assert not evaluate(r, samples, {}, RS, alpha=0.05).exploratory


@pytest.mark.parametrize("change", [
    lambda r: replace(r, records=(*r.records, r.records[0])),
    lambda r: replace(r, records=r.records[1:]),
    lambda r: replace(r, records=(replace(r.records[0], arm="baseline/other"), *r.records[1:])),
    lambda r: replace(r, records=(replace(r.records[0], view="exp"), *r.records[1:])),
    lambda r: replace(r, transcripts=(*r.transcripts, r.transcripts[0])),
    lambda r: replace(r, transcripts=r.transcripts[1:]),
])
@pytest.mark.parametrize("labels", [{}, LABELS])
def test_scoring_refuses_repeated_missing_or_misbound_rows(change, labels):
    samples = [views(i) for i in range(4)]
    r = run(DESIGN, samples, {"flat": Flat()}, agents(), OPEN)
    evaluate(r, samples, labels, RS, alpha=0.05)
    with pytest.raises(ValueError, match="与设计不符"):
        evaluate(change(r), samples, labels, RS, alpha=0.05)


def test_an_answer_bound_to_another_request_is_refused_even_without_labels():
    r = go()[0]
    a, b = (next(i for i, x in enumerate(r.records) if (x.sample_id, x.arm) == (s, "baseline/flat")) for s in ("s0", "s1"))
    rows = list(r.records)
    rows[a] = replace(rows[a], answer=rows[b].answer)
    with pytest.raises(ValueError):
        evaluate(replace(r, records=tuple(rows)), SAMPLES, {}, RS, alpha=0.05)


@pytest.mark.parametrize("change, models, error", [
    ({"baselines": {"flat": "nope"}}, {"flat"}, "输入视图"),
    ({"panels": (replace(PANEL, view="nope"),)}, {"flat"}, "输入视图"),
    ({}, set(), "基准模型"),
])
def test_missing_views_or_models_are_refused_before_anything_runs(change, models, error):
    no = Forbidden()
    with pytest.raises(ValueError, match=error):
        run(replace(DESIGN, **change), SAMPLES, dict.fromkeys(models, no), dict.fromkeys("abc", no), no)


def test_total_budget_goes_to_the_earlier_decision_whatever_the_ids():
    """编号 s0 的决策最晚：额度只够一个样本时，归决策最早的 s9。"""
    late, early = sample(5), sample(1)
    named = lambda s, k: replace(s, sample_id=k, tasks={v: replace(t, sample_id=k) for v, t in s.tasks.items()})  # noqa: E731
    plan = replace(PANEL, debate=None, repeat_control=False)
    r = run(replace(DESIGN, panels=(plan,), calls_total=3), [named(late, "s0"), named(early, "s9")], {"flat": Flat()}, agents(), OPEN)
    assert {x.sample_id: x.calls for x in r.records if x.arm == "trio/max_voting"} == {"s9": 3, "s0": 0}


def test_all_comparisons_enter_the_correction():
    _, rep = go()
    assert set(rep.comparisons) >= {"trio/mean_probability vs baseline/flat", "trio/debate/mean_probability vs trio/mean_probability", "trio/debate/mean_probability vs trio/repeat/mean_probability"}
    assert not any("max_voting" in k for k in rep.comparisons)
    assert rep.attempts == len(rep.comparisons)
    assert go(replace(DESIGN, prior_attempts=5))[1].attempts == rep.attempts + 5


def test_reading_the_market_price_is_disclosed():
    price = (Feature("mid_price", 0.5, evidence_ids=("idx",), available_at_ns=T0 - S, tier="V1"),)
    _, rep = go(samples=[sample(i, features=price) for i in range(4)])
    assert rep.arms["trio/mean_probability"].reads_market_price and rep.arms["baseline/flat"].reads_market_price
    assert not go()[1].arms["trio/mean_probability"].reads_market_price
    tooled = replace(DESIGN, panels=(replace(PANEL, members=(member("a", tools=("mid_price",)), *ABC[1:])),))
    rep = go(tooled)[1]
    assert rep.arms["trio/single/a"].reads_market_price and not rep.arms["trio/single/b"].reads_market_price


def test_unproven_history_needs_explicit_exploration():
    samples = [sample(i, env="production", exploratory=True) for i in range(4)]
    labels = {s.sample_id: label(s, "A") for s in samples}
    with pytest.raises(ValueError, match="探索"):
        go(samples=samples, labels=labels)
    assert go(samples=samples, labels=labels, exploratory=True)[1].exploratory


def test_buckets_score_as_one_event():
    def p(mid):
        return {"probabilities": {"low": 0.1, "mid": mid, "high": 0.8 - mid, "gap": 0.1, "abnormal": 0.0}, "evidence_ids": ["idx"]}

    samples = [sample(i, states=BUCKETS) for i in range(3)]
    labels = {"s0": label(samples[0], "M"), "s1": label(samples[1]), "s2": label(samples[2], result="scalar")}
    design = replace(DESIGN, baselines={}, reference=None)
    _, rep = go(design, samples, {"a": Scripted(p(0.6)), "b": Scripted(p(0.5)), "c": Scripted(p(0.7))}, labels)
    assert (rep.arms["trio/max_voting"].decided, rep.arms["trio/max_voting"].correct) == (3, 1)
    assert rep.arms["trio/mean_probability"].forecast.skipped == {"abnormal_settlement": 3}


def test_too_few_days_reports_no_interval_instead_of_zero_error():
    _, rep = go(samples=SAMPLES[:1], labels={"s0": LABELS["s0"]})
    a = rep.arms["trio/mean_probability"]
    assert a.forecast is None and a.note


def test_samples_must_agree_across_views():
    s = SAMPLES[0]
    with pytest.raises(ValueError):
        Sample("s0", "g", {"base": s.tasks["base"], "other": SAMPLES[1].tasks["base"]})
    with pytest.raises(ValueError):
        run(DESIGN, [s, s], {"flat": Flat()}, agents(), OPEN)


def test_design_file_is_strict(tmp_path):
    path = ROOT / "research/examples/council_design.synthetic.json"
    row = json.loads(path.read_text(encoding="utf-8"))
    assert load_design(row).llm_enabled
    for bad in (row | {"extra": 1}, {k: v for k, v in row.items() if k != "panels"}, row | {"calls_total": "9"}):
        with pytest.raises(ValueError):
            load_design(bad)


def test_demo_runs_and_replays_offline(tmp_path):
    cmd = [sys.executable, str(ROOT / "tools/council_demo.py"), "--out", str(tmp_path / "x")]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    again = subprocess.run([*cmd[:-1], str(tmp_path / "y"), "--replay", str(tmp_path / "x/tape.jsonl")], capture_output=True, text=True, timeout=60)
    assert again.returncode == 0, again.stderr
    for name in ("records.jsonl", "report.json", "tape.jsonl"):
        assert (tmp_path / "x" / name).read_bytes() == (tmp_path / "y" / name).read_bytes()
    (tmp_path / "x/tape.jsonl").write_text("")
    gone = subprocess.run([*cmd[:-1], str(tmp_path / "z"), "--replay", str(tmp_path / "x/tape.jsonl")], capture_output=True, text=True, timeout=60)
    assert gone.returncode == 2 and not (tmp_path / "z/report.json").exists()
