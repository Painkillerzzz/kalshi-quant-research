"""大模型作为策略模块：概率与类别各是一个模块；来源、截止、用量与失败原因都交回宿主。全部离线。"""

import json

import pytest
from modules_synthetic import ENV, T, request, subject

from kqr.llm.budget import Budget, Caps
from kqr.llm.gate import Gate
from kqr.llm.policy import Policy
from kqr.llm.replay import Scripted
from kqr.llm.wire import Reply
from kqr.modules.llm import LlmModule
from kqr.modules.types import ABSTAINED, ERROR, OK, Amount, Context, Envelope, Frozen, Halt, Received, check_payload

PROB = {"probabilities": {"s0": 0.7, "s1": 0.3, "s2": 0.0}, "abstain_reason": None, "evidence_ids": ["x-A"], "rationale": ""}
VOTE = {"choice": "yes", "abstain_reason": None, "evidence_ids": ["x-A"], "rationale": ""}
PARAMS = {"provider": "fixture", "model_id": "syn", "prompt": "按给出的特征作答", "prompt_version": "p1", "prompt_source": "syn:prompt"}


def sourced(r, s, sources=("syn", "syn:prompt")):
    return Envelope.given(r, s, evidence_ids=tuple(sorted(r.evidence_ids)), sources=sources, available_at_ns=r.decision_time_ns - 1)


class Bench:
    def __init__(self, reply, output="distribution", took=10, **params):
        self.seen, self.now, rules = [], T, Policy(llm_enabled=params.pop("enabled", True))

        def respond(r):
            self.seen.append(r)
            self.now += took
            return reply if isinstance(reply, Reply) else Reply(text=json.dumps(reply))

        caps = Caps(requests=9, tokens=10**6)
        self.gate = Gate(rules, {"synthetic": lambda: Scripted(respond, lambda: self.now)}, Budget(caps, caps), lambda line: None, lambda: self.now, lambda ns: None)
        self.module = LlmModule(self.gate, PARAMS | {"output": output} | params)

    def run(self, *, limits=Amount(1, 10**5, 0), mode="offline", deadline=T + 1000, run_id="run", envelope=None):
        s, r = subject(), request()
        ctx = Context(run_id, "outer/llm", s, T, deadline, "snap", 1, None, mode, limits)
        return self.module.run({"request": (Received("input:request", s, envelope or sourced(r, s)),)}, ctx)


def test_distribution_is_keyed_by_state_name_and_bound_to_the_table():
    r = Bench(PROB).run()
    assert (r.status, dict(r.payload.probabilities), r.evidence_ids, r.elapsed_ns) == (OK, {"yes": 0.7, "no": 0.3, "abnormal": 0.0}, ("x-A",), 10)
    check_payload("distribution", r.payload, subject())


def test_only_the_host_can_say_when_the_prompt_and_model_were_fixed():
    gate = Bench(PROB).gate
    specs = [LlmModule(gate, PARAMS | {"output": "distribution"}, f).spec for f in (None, Frozen(T, "syn:freeze"), Frozen(T + 1, "syn:freeze"))]
    assert [s.frozen_by(T) for s in specs] == [False, True, False] and len({s.sha256 for s in specs}) == 3


def test_choice_is_a_separate_module_without_probabilities():
    b = Bench(VOTE, "choice")
    r = b.run()
    assert (r.payload.state, dict(r.payload.votes), r.payload.planned) == ("yes", {"yes": 1}, 1)
    assert b.module.spec.output == "choice" and b.module.spec.sha256 != Bench(PROB).module.spec.sha256
    assert Bench(PROB, "choice").run().status == ERROR and Bench(VOTE).run().status == ERROR
    with pytest.raises(ValueError):
        Bench(PROB, "target")


@pytest.mark.parametrize("output, answer", [("distribution", PROB), ("choice", VOTE)])
def test_evidence_and_abstention_follow_one_rule(output, answer):
    for cited in ([], ["未给出的证据"]):
        assert Bench(answer | {"evidence_ids": cited}, output).run().reason.startswith("no_evidence")
    empty = {"probabilities": None} if output == "distribution" else {"choice": None}
    r = Bench(answer | empty | {"abstain_reason": "证据不足", "evidence_ids": []}, output).run()
    assert (r.status, r.reason) == (ABSTAINED, "证据不足")
    if output == "choice":
        assert Bench(answer | {"abstain_reason": "又弃权"}, output).run().status == ERROR


def test_request_carries_everything_the_host_fixed():
    b = Bench(PROB)
    b.run()
    q = b.seen[0]
    assert (q.request_id, q.sample_id, q.environment, q.snapshot_id, q.decision_time_ns, q.issued_at_ns, q.deadline_ns) == (f"run/outer/llm/{subject().sha256}", subject().sample_id, ENV, "snap", T, T, T + 1000)
    assert q.sources == ("syn", "syn:prompt") and q.exploratory and q.question.states == ("yes", "no", "abnormal")
    assert not Bench(PROB).run(mode="forward").status == ERROR


def test_used_is_reported_and_unknown_stays_unknown():
    from kqr.llm.types import Usage

    assert Bench(PROB).run().used is None  # 替身没有报告词元数
    assert Bench(Reply(text=json.dumps(PROB), usage=Usage(10, 5))).run().used == Amount(1, 15, 0)
    b = Bench(PROB, enabled=False)
    r = b.run()
    assert (r.reason, r.used, b.seen) == ("denied:llm_disabled", Amount(), [])


def test_reserved_amount_is_a_hard_cap():
    for limits in (Amount(), Amount(1, 100, 0)):
        b = Bench(PROB)
        assert b.run(limits=limits).reason.startswith("budget_exhausted:prediction_") and b.seen == []


def test_late_answer_and_failures_keep_their_reason():
    assert Bench(PROB, took=5000).run().reason == "late:answered_after_deadline"
    assert Bench(Reply("refused", "safety")).run().reason == "refused:safety"


def test_same_node_in_one_run_is_called_once():
    b = Bench(PROB)
    assert b.run() == b.run() and len(b.seen) == 1
    b.run(run_id="run2")
    assert len(b.seen) == 2


def test_input_without_a_source_is_refused():
    s, r = subject(), request()
    bare = Envelope.given(r, s, evidence_ids=(), sources=(), available_at_ns=T - 1)
    assert Bench(PROB).run(envelope=bare).reason == "denied:input_without_source"


def test_prompt_source_must_be_inherited_from_an_input():
    b = Bench(PROB)
    assert b.run(envelope=sourced(request(), subject(), ("syn",))).reason == "denied:prompt_source_not_in_inputs" and b.seen == []


def test_missing_sealed_record_halts_the_run():
    with pytest.raises(Halt):
        Bench(Reply("replay_missing", "not_recorded")).run()


def test_one_run_covers_many_samples():
    """一次运行有多个决策时刻，同一节点的请求标识须各不相同。"""
    b = Bench(PROB)
    first = b.run()
    s, r = subject(at=T + 1), request(at=T + 1)
    b.now = T + 1
    ctx = Context("run", "outer/llm", s, T + 1, T + 1000, "snap", 1, None, "offline", Amount(1, 10**5, 0))
    assert b.module.run({"request": (Received("input:request", s, sourced(r, s)),)}, ctx).status == first.status == OK and len(b.seen) == 2


def test_parameters_that_matter_are_declared():
    spec = Bench(PROB).module.spec
    assert (spec.capabilities, spec.provider, spec.params["output"]) == (("external",), "fixture", "distribution")
    assert spec.sha256 != Bench(PROB, enabled=False).module.spec.sha256
    with pytest.raises(ValueError, match="参数"):
        LlmModule(Bench(PROB).gate, PARAMS | {"output": "choice", "temprature": "0"})


def test_a_record_that_cannot_be_written_halts_the_run():
    b = Bench(PROB)

    def full(line):
        raise OSError("磁盘已满")

    b.gate.write = full
    with pytest.raises(Halt, match="写不下去"):
        b.run()
    assert b.seen == []


@pytest.mark.parametrize("bad", [{"max_attempts": "0"}, {"timeout_ns": "1e9"}, {"max_output_tokens": "-1"}])
def test_bad_limits_are_refused_up_front(bad):
    with pytest.raises(ValueError, match="正整数"):
        Bench(PROB, **bad)
