"""大模型担任多智能体成员：经同一个 Gate 作答，由 Council 编排。全部离线，数值为虚构。"""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from agents_synthetic import T0, S, member, task

from kqr.agents.aggregate import Rule, tally
from kqr.agents.council import CallBudget, Council, DebatePlan
from kqr.agents.llm import LlmAgents
from kqr.agents.types import AlreadySealed, MissingRecord
from kqr.llm.budget import Budget, Caps
from kqr.llm.gate import Gate
from kqr.llm.policy import Egress, Policy
from kqr.llm.replay import Recorder, Replay, Scripted
from kqr.llm.types import Text, Usage
from kqr.llm.wire import Reply
from kqr.models.interface import Label
from kqr.research.council import Design, PanelPlan, Sample, evaluate, run
from kqr.research.experiment import Resampling

SAYS = {"a": 0.7, "b": 0.6, "c": 0.2}
PLAN = DebatePlan(1, 20 * S, 20 * S)


def prompt(name):
    return Text(f"你是 {name}", (f"prompt:{name}",))


def one(name, **kw):
    params = {"prompt_sha256": hashlib.sha256(prompt(name).text.encode()).hexdigest()} | kw.pop("params", {})
    return member(name, params=params, **kw)


ROSTER = [one(n) for n in SAYS]


def answer(request):
    """按成员给出固定概率；质疑阶段对每位同伴各写一条。"""
    schema = json.loads(request.response_schema)["properties"]
    if "challenges" in schema:
        targets = schema["challenges"]["items"]["properties"]["target"]["enum"]
        return Reply(text=json.dumps({"challenges": [{"target": t, "point": "依据不足", "evidence_ids": ["idx"]} for t in targets]}), usage=Usage(10, 5))
    p = SAYS[request.agent_id]
    return Reply(text=json.dumps({"probabilities": {"yes": p, "no": 1 - p, "abnormal": 0.0}, "evidence_ids": ["idx"], "rationale": "差距为正"}), usage=Usage(10, 5))


class Bench:
    def __init__(self, respond=answer, *, roster=ROSTER, mode="synthetic", sealed="", now=T0, took=S, calls=99, **rules):
        self.seen, self.now, self.lines = [], now, []

        def reply(r):
            self.seen.append(r)
            self.now += took
            return respond(r)

        clock, caps = lambda: self.now, Caps(requests=99, tokens=10**7)
        made = {
            "online": lambda: Scripted(reply, clock),
            "synthetic": lambda: Recorder(Scripted(reply, clock), self.lines.append, lambda sources: True),
            "replay": lambda: Replay(sealed, hashlib.sha256(sealed.encode()).hexdigest()),
        }
        policy = Policy(**{"llm_enabled": True, "mode": mode, "agent_messages": True} | rules)
        self.gate = Gate(policy, made, Budget(caps, caps), lambda line: None, clock, lambda ns: None)
        self.agents = LlmAgents(self.gate, roster, {m.member_id: prompt(m.member_id) for m in roster})
        self.budget, self.roster = CallBudget(calls, calls), roster
        self.council = Council(dict.fromkeys(SAYS, self.agents), policy.egress, self.budget)

    def ask(self, t=None, **kw):
        return self.council.ask(t or task(), self.roster, 60 * S, **kw)


def test_members_answer_through_one_gate_and_vote():
    b = Bench()
    phase = b.ask()
    assert [a.statement.probabilities["yes"] for a in phase.answers] == [0.7, 0.6, 0.2]
    assert tally(Rule("max_voting"), task(), ROSTER, phase.answers).winner == "yes"
    r = b.seen[0]
    assert (r.agent_id, r.sample_id, r.decision_time_ns, r.deadline_ns, r.exploratory) == ("a", "s1", T0, T0 + 60 * S, True)
    assert r.sources == ("prompt:a", "synthetic") and r.evidence_ids == tuple(sorted(task().request.evidence_ids))
    call = phase.calls[0].reply
    assert (call.tokens_in, call.tokens_out, call.attempts, call.started_at_ns, call.finished_at_ns) == (10, 5, 1, T0, T0 + S)


def test_debate_carries_every_source_behind_a_peers_words():
    b = Bench()
    done = b.council.debate(task(), b.roster, b.ask(), PLAN)
    assert done.ended == "completed" and len(b.seen) == 9 and all(a.status == "ok" for p in done.phases for a in p.answers)
    everything = {"synthetic", "prompt:a", "prompt:b", "prompt:c"}
    for r in b.seen[3:]:
        peers = [x for x in r.labelled if any(s.startswith("agent:") for s in x.sources)]
        assert len(peers) == 2 and all(everything <= set(p.sources) for p in peers)
    words = b.seen[6].messages[0].parts
    assert json.loads(words[-1].text)["statement"]["probabilities"].keys() == {"yes", "no", "abnormal"} and '"yes": 0.' in words[-1].text
    assert "依据不足" in words[-1].text and not any(name in p.text for p in words for name in ("prompt:b", "你是 b"))


def test_agent_messages_need_their_own_switch():
    b = Bench(agent_messages=False)
    first = b.ask()
    done = b.council.debate(task(), b.roster, first, PLAN)
    assert all(a.status == "ok" for a in first.answers) and len(b.seen) == 3
    assert {a.status for p in done.phases for a in p.answers} == {"denied"}
    assert {c.reply.detail for p in done.phases for c in p.calls} == {"agent_messages_disabled"}


def test_another_members_prompt_is_not_forwarded_without_a_licence():
    """a 的提示词不准发给 b 的供应商时，b 可以独立作答，但看不到受它影响的观点。"""
    roster = [one("a", provider="openai"), one("b", provider="google")]
    licensed = frozenset({"synthetic", "prompt:a", "prompt:b"})
    approved = frozenset({("synthetic", "openai"), ("synthetic", "google"), ("prompt:a", "openai"), ("prompt:b", "google")})
    models = frozenset((m.provider, m.model_id) for m in roster)
    b = Bench(explode, roster=roster, mode="online", online_models=models, egress=Egress(licensed, approved))
    first = b.council.ask(task(), roster, 60 * S)
    assert {c.reply.detail for c in first.calls} == {"price_unknown"}  # 许可都通过，停在没有登记价格；没有真实发送
    spoken = replace(first, answers=tuple(replace(a, status="ok", statement=Bench().ask().answers[0].statement) for a in first.answers))
    done = b.council.debate(task(), roster, spoken, PLAN)
    assert [c.reply.detail for c in done.phases[0].calls] == ["egress:prompt:b", "egress:prompt:a"]


def test_each_execution_is_sealed_and_replayed_on_its_own():
    b = Bench()
    runs = [b.ask(), b.ask(replica=1), b.ask(scope="g2")]
    assert len({json.loads(x)["request"] for x in b.lines}) == 9
    again = Bench(explode, mode="replay", sealed="".join(b.lines), now=T0 + 10**6 * S)
    assert [again.ask(), again.ask(replica=1), again.ask(scope="g2")] == runs and again.seen == []
    with pytest.raises(AlreadySealed):
        again.ask()


def explode(_):
    raise AssertionError("不应触及")


def test_missing_record_stops_everything_and_costs_nothing():
    b = Bench(explode, mode="replay")
    with pytest.raises(MissingRecord):
        b.ask()
    assert b.budget.used == 0


@pytest.mark.parametrize("reply, status, detail", [(Reply("refused", "safety"), "refused", "safety"), (Reply(text="不是 JSON"), "malformed", None)])
def test_failures_keep_their_reason_and_unknown_cost_stays_unknown(reply, status, detail):
    call = Bench(lambda r: reply).ask().calls[0].reply
    assert call.status == status and call.payload is None and call.tokens_in is None and call.attempts == 1
    assert detail is None or call.detail == detail


def test_disabled_model_sends_nothing():
    b = Bench(explode, llm_enabled=False)
    calls = [c.reply for c in b.ask().calls]
    assert {(c.status, c.detail, c.attempts) for c in calls} == {("denied", "llm_disabled", 0)}


def test_abstention_is_not_a_vote():
    b = Bench(lambda r: Reply(text=json.dumps({"abstain": "数据不足"})))
    assert {a.status for a in b.ask().answers} == {"abstained"}


def test_forward_task_uses_the_real_clock_and_late_answers_do_not_count():
    t = task(forward=True)
    ok = Bench(now=T0 + 3 * S).ask(t)
    assert ok.calls[0].reply.finished_at_ns == T0 + 4 * S and not Bench(now=T0 + 3 * S).ask(t).answers[0].status == "late"
    assert {a.status for a in Bench(took=61 * S).ask(t).answers} == {"late"}


@pytest.mark.parametrize(
    "change, why",
    [({"tools": ("book",)}, "工具"), ({"params": {"prompt_sha256": "0" * 64}}, "提示"), ({"params": {"temprature": "0"}}, "参数")],
)
def test_settings_that_cannot_be_honoured_are_refused_up_front(change, why):
    with pytest.raises(ValueError, match=why):
        Bench(roster=[one("a", **change)])


def test_a_member_configured_differently_is_refused():
    b = Bench()
    b.roster = [replace(ROSTER[0], model_version="2"), *ROSTER[1:]]
    assert b.ask().answers[0].status == "agent_error:ValueError" and {r.agent_id for r in b.seen} == {"b", "c"}


def test_limits_come_from_the_member():
    b = Bench(roster=[one("a", params={"max_output_tokens": "300", "max_attempts": "2"})])
    b.ask()
    assert (b.seen[0].limits.max_output_tokens, b.seen[0].limits.max_attempts, b.seen[0].limits.max_cost_microusd) == (300, 2, 0)


def experiment(b, **kw):
    design = Design((PanelPlan("trio", "base", tuple(ROSTER), (Rule("max_voting"), Rule("mean_probability")), 30 * S, PLAN, True),), {}, None, (), 99, 999, llm_enabled=True)
    t0 = [T0, T0 + 86_400 * S]
    tasks = [task(f"s{i}", event=f"E{i}", t0=t, deadline=t + 120 * S) for i, t in enumerate(t0)]
    samples = [Sample(t.sample_id, t.request.event_ticker, {"base": t}) for t in tasks]
    done = run(design, samples, {}, dict.fromkeys(SAYS, b.agents), b.gate.policy.egress, **kw)
    labels = {s.sample_id: tuple(Label(m.ticker, "yes", "lab", "V1", T0 + 2 * 86_400 * S) for m in s.tasks["base"].request.markets) for s in samples}
    return done, evaluate(done, samples, labels, Resampling(0, 1, 1000, 7), alpha=0.05)


def test_whole_experiment_replays_from_sealed_records_without_any_call():
    """逐家、投票、平均、辩论与等次数重复全部经同一个 Gate；只凭封存记录重跑，逐项相同。"""
    b = Bench()
    done, report = experiment(b)
    assert all(arm.failures == {} for arm in report.arms.values())
    assert report.arms["trio/max_voting"].correct == 2 and report.arms["trio/debate/mean_probability"].calls == 18
    assert report.arms["trio/mean_probability"].forecast.brier.mean == pytest.approx(0.25)
    assert len(b.seen) == len(b.lines) == 2 * (3 * 3 + 6)  # 每个样本：首轮与两次重复各三次，质疑与修订各三次
    again = Bench(explode, mode="replay", sealed="".join(b.lines), now=T0 + 10**6 * S)
    assert experiment(again) == (done, report) and again.seen == []


def test_threads_do_not_change_the_result():
    b = Bench()
    expected = experiment(b)
    again = Bench(explode, mode="replay", sealed="".join(b.lines), now=T0 + 10**6 * S)
    with ThreadPoolExecutor(3) as pool:
        assert experiment(again, mapper=pool.map) == expected
