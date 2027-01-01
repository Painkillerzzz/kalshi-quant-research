"""独立作答与有界辩论：封存、匿名、超时、外发许可、预算、乱序。"""

import socket
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from agents_synthetic import BUCKETS, T0, S, Scripted, Tooled, member, task
from kqr.agents.aggregate import Rule, pool, tally
from kqr.agents.council import CallBudget, Council, DebatePlan, Mailbox
from kqr.agents.receipts import Receipts
from kqr.agents.types import AllowList, AlreadySealed, Halt, MissingRecord, Reply, Statement, Task

ABC = tuple(member(x) for x in "abc")
OPEN = AllowList({"fixture": frozenset({"synthetic"})})
PLAN = DebatePlan(rounds=1, challenge_timeout_ns=20 * S, revise_timeout_ns=20 * S)


def council(agents, *, egress=OPEN, budget=None, **kw):
    return Council(agents, egress, budget or CallBudget(per_sample=100, total=1000), **kw)


def ask(agents, t=None, roster=ABC, timeout=30 * S, **kw):
    c = council(agents, **kw)
    return c, c.ask(t or task(), roster, timeout)


def status(phase):
    return {a.member_id: a.status for a in phase.answers}


def test_independent_answers_see_no_peers():
    agents = {x: Scripted(0.6) for x in "abc"}
    _, first = ask(agents)
    assert status(first) == dict.fromkeys("abc", "ok")
    assert all(t.peers == () and t.own is None for a in agents.values() for t in a.turns)


def test_first_round_closes_when_everyone_is_in_or_the_timeout_passes():
    _, full = ask({"a": Scripted(0.6), "b": Scripted(0.6, delay=9 * S), "c": Scripted(0.6)})
    assert full.closes_at_ns == T0 + 9 * S
    _, slow = ask({"a": Scripted(0.6), "b": Scripted(0.6, delay=31 * S), "c": Scripted(0.6)})
    assert status(slow)["b"] == "late" and slow.closes_at_ns == T0 + 30 * S


def test_answer_after_the_deadline_does_not_count():
    """余 10 秒时开始，12 秒后才返回。"""
    t = task(deadline=T0 + 10 * S)
    _, first = ask({x: Scripted(0.6, delay=12 * S) for x in "abc"}, t)
    assert set(status(first).values()) == {"late"}
    assert pool(Rule("mean_probability"), t, ABC, first.answers).answer.reason == "quorum"


@pytest.mark.parametrize("payload, expected", [
    ({"probabilities": {"yes": 0.6, "no": 0.6, "abnormal": 0.0}}, "malformed"),
    ({"probabilities": {"yes": float("nan"), "no": 1.0, "abnormal": 0.0}}, "malformed"),
    ({"probabilities": {"yes": 1.2, "no": -0.2, "abnormal": 0.0}}, "malformed"),
    ({"probabilities": {"yes": 0.6, "no": 0.4}}, "malformed"),
    ({"probabilities": {"yes": "0.6", "no": "0.4", "abnormal": "0"}}, "malformed"),
    ({"choice": "maybe"}, "malformed"),
    ({"choice": "yes", "probabilities": {"yes": 1.0, "no": 0.0, "abnormal": 0.0}}, "malformed"),
    ({"choice": "yes", "reasoning": "x"}, "malformed"),
    ("yes", "malformed"),
    (None, "malformed"),
    ({"abstain": "资料不足"}, "abstained"),
    ({"choice": "yes"}, "no_evidence"),
    ({"choice": "yes", "evidence_ids": ["label"]}, "unknown_evidence"),
    ({"choice": "yes", "evidence_ids": ["idx"]}, "ok"),
    (RuntimeError("x"), "agent_error:RuntimeError"),
])  # fmt: skip
def test_every_invalid_answer_keeps_its_own_reason(payload, expected):
    _, first = ask({"a": Scripted(payload), "b": Scripted(0.6), "c": Scripted(0.6)})
    assert status(first)["a"] == expected


@pytest.mark.parametrize("reply, expected", [
    ({"status": "refused"}, "refused"), ({"status": "truncated"}, "truncated"), ({"status": "rate_limited"}, "rate_limited"),
    ({"turn_digest": "other"}, "wrong_turn"), ({"finished_at_ns": T0 - 1}, "clock_error"), ({"started_at_ns": T0 - 1}, "clock_error"),
    ({"model_version": "2"}, "version_mismatch"), ({"model_version": "1"}, "ok"), ({"model_version": None}, "ok"),
])  # fmt: skip
def test_reply_envelope_is_checked(reply, expected):
    _, first = ask({"a": Scripted(0.6, **reply), "b": Scripted(0.6), "c": Scripted(0.6)})
    assert status(first)["a"] == expected


def test_an_answer_needs_at_least_one_attempt():
    with pytest.raises(ValueError):
        Reply("t", "ok", {}, 0, 0, attempts=0)


def test_zero_budget_by_default_calls_nobody():
    agents = {x: Scripted(0.6) for x in "abc"}
    _, first = ask(agents, budget=CallBudget())
    assert set(status(first).values()) == {"budget_exhausted"} and not any(a.turns for a in agents.values())


def test_budget_is_reserved_for_the_whole_round_or_not_at_all():
    agents = {x: Scripted(0.6) for x in "abc"}
    c = council(agents, budget=CallBudget(per_sample=4, total=100))
    first = c.ask(task(), ABC, 30 * S)
    d = c.debate(task(), ABC, first, PLAN)
    assert (d.ended, d.final) == ("budget_exhausted", None)
    assert [len(a.turns) for a in agents.values()] == [1, 1, 1]
    assert c.ask(task("s2"), ABC, 30 * S).answers[0].status == "ok"  # 其他样本不受影响


def test_source_not_cleared_for_a_provider_never_reaches_it():
    roster = (*ABC[:2], member("c", provider="other"))
    agents = {x: Scripted(0.6) for x in "abc"}
    _, first = ask(agents, roster=roster)
    assert status(first)["c"] == "egress_denied" and agents["c"].turns == []
    _, closed = ask(agents, egress=AllowList())
    assert set(status(closed).values()) == {"egress_denied"}


def test_history_needs_exploration_and_marks_members_that_may_remember():
    with pytest.raises(ValueError, match="探索"):
        task(env="production")
    task(env="production", forward=True)


def debate(agents, *, t=None, roster=ABC, plan=PLAN, **kw):
    t = t or task()
    c, first = ask(agents, t, roster, **kw)
    return first, c.debate(t, roster, first, plan)


def test_debate_revises_from_sealed_answers():
    agents = {"a": Scripted(0.9, 0.9), "b": Scripted(0.8, 0.7), "c": Scripted(0.1, 0.6)}
    t = task()
    first, d = debate(agents, t=t)
    assert d.ended == "completed" and d.initial is first
    assert pool(Rule("mean_probability"), t, ABC, first.answers).answer.p_yes("E-A") == pytest.approx(0.6)
    assert pool(Rule("mean_probability"), t, ABC, d.final.answers).answer.p_yes("E-A") == pytest.approx(2.2 / 3)
    assert [p.kind for p in d.phases] == ["challenge", "revise"]
    final = agents["c"].turns[-1]
    assert final.own.probabilities["yes"] == 0.1 and len(final.peers) == 2
    assert all(p.challenges[0].point == "依据不足" for p in final.peers)


class Untouched:
    """辩论若在核对前动了预算、外发许可或成员，立即失败。"""

    def reserve(self, *_):
        raise AssertionError("核对前动用了预算")

    def denied(self, *_):
        raise AssertionError("核对前查询了外发许可")

    def act(self, _):
        raise AssertionError("核对前调用了成员")


def refused(first, t, roster, match, plan=PLAN):
    c = Council(dict.fromkeys("abc", Untouched()), Untouched(), Untouched(), receipts=Receipts(OPEN))
    with pytest.raises(ValueError, match=match):
        c.debate(t, roster, first, plan)


AGREED = replace(PLAN, stop_spread=0.5)  # 首轮一致即停，不经派发就会返回结果


@pytest.mark.parametrize("plan", [PLAN, AGREED])
@pytest.mark.parametrize("other", [
    lambda t: replace(t, sources=dict.fromkeys(t.sources, "licensed")),  # 状态表与成员都相同，只有来源不同
    lambda t: replace(t, task_id="other"),
    lambda t: replace(t, snapshot_id="other"),
    lambda t: replace(t, rules_version="other"),
    lambda t: replace(t, deadline_ns=t.deadline_ns - 1),
    lambda t: task("s2"),
])
def test_first_round_of_another_task_is_refused_before_anything_happens(other, plan):
    """G5-AGENTS-118-01：首轮只能用于它所回答的那个任务。"""
    _, first = ask({x: Scripted(0.6) for x in "abc"})
    refused(first, other(task()), ABC, "任务", plan)


@pytest.mark.parametrize("plan", [PLAN, AGREED])
@pytest.mark.parametrize("change", [
    {"model_version": "v9"}, {"model_id": "other"}, {"provider": "other"}, {"tools": ("book",)},
    {"prompt_version": "p9"}, {"params": {"effort": "high"}}, {"knowledge_cutoff_ns": 1},
])
def test_first_round_of_a_reconfigured_member_is_refused(change, plan):
    _, first = ask({x: Scripted(0.6) for x in "abc"})
    refused(first, task(), (replace(ABC[0], **change), *ABC[1:]), "成员", plan)


def test_equal_task_and_members_built_again_continue_the_same_debate():
    def run(t, roster):
        c, first = ask({x: Scripted(0.6, 0.7) for x in "abc"})
        return c.debate(t, roster, first, PLAN)

    assert run(task(), ABC) == run(task(), tuple(member(x) for x in "cba"))


def test_sealed_sources_cannot_be_changed_and_each_round_adds_those_of_the_task():
    agents = {x: Scripted(0.6) for x in "abc"}
    c, first = ask(agents)
    with pytest.raises(TypeError):
        first.seen["a"] = first.seen["b"]
    # 即使首轮带来的来源有缺，后续各轮仍按当前任务自身的来源核对
    bare = replace(first, seen={k: replace(v, sources=frozenset()) for k, v in first.seen.items()})
    d = c.debate(task(), ABC, bare, PLAN)
    assert all(v.sources == {"synthetic"} for p in d.phases for v in p.seen.values())
    assert {m.sources for p in d.phases for m in p.messages} == {("synthetic",)}


def test_peers_are_anonymous_and_order_is_stable():
    agents = {x: Scripted(0.6, 0.6) for x in "abc"}
    _, d = debate(agents)
    assert [p.alias for p in agents["a"].turns[1].peers] == ["peer-1", "peer-2"]
    shown = repr([p for t in agents["a"].turns for p in t.peers])
    assert "'b'" not in shown and "model-" not in shown
    assert {m.sender for p in d.phases for m in p.messages} == set("abc")  # 审计记录仍可查发送方


def test_return_order_and_concurrency_do_not_change_anything():
    def once(mapper, roster, delays):
        agents = {x: Scripted(p, p / 2, delay=delays[x]) for x, p in zip("abc", (0.9, 0.6, 0.2))}
        _, d = debate(agents, roster=roster, mapper=mapper)
        return [(a.member_id, a.status, a.statement) for a in d.final.answers], [(m.sender, m.recipient, m.body) for p in d.phases for m in p.messages]

    with ThreadPoolExecutor(3) as ex:
        assert once(map, ABC, dict(a=1, b=2, c=3)) == once(ex.map, ABC[::-1], dict(a=3, b=1, c=2))


def test_failed_last_round_does_not_reuse_the_old_vote():
    class Mute(Scripted):
        def act(self, turn):
            return replace(super().act(turn), finished_at_ns=turn.deadline_ns + 1) if turn.phase == "revise" else super().act(turn)

    first, d = debate({"a": Scripted(0.9), "b": Mute(0.9), "c": Mute(0.9)})
    assert status(first) == dict.fromkeys("abc", "ok") and status(d.final) == {"a": "ok", "b": "late", "c": "late"}
    assert tally(Rule("max_voting"), task(), ABC, d.final.answers).reason == "quorum"


def test_debate_cut_by_the_deadline_has_no_final_result():
    t = task(deadline=T0 + 12 * S)
    first, d = debate({x: Scripted(0.9, delay=6 * S) for x in "abc"}, t=t)
    assert status(first) == dict.fromkeys("abc", "ok")
    assert (d.ended, d.final) == ("deadline", None)


def test_early_stop_keeps_the_first_answers():
    plan = replace(PLAN, stop_spread=0.05)
    agents = {"a": Scripted(0.70), "b": Scripted(0.72), "c": Scripted(0.74)}
    first, d = debate(agents, plan=plan)
    assert (d.ended, d.phases, d.final) == ("agreed", (), first)
    _, apart = debate({"a": Scripted(0.70), "b": Scripted(0.72), "c": Scripted(0.80)}, plan=plan)
    assert apart.ended == "completed"
    _, short = debate({"a": Scripted(0.70), "b": Scripted(0.70), "c": Scripted({"abstain": "x"})}, plan=plan)
    assert short.ended == "completed"  # 有人缺席不算一致


def test_two_rounds_show_the_latest_statement():
    agents = {"a": Scripted(0.9, 0.8, 0.7), "b": Scripted(0.5, 0.4, 0.3), "c": Scripted(0.2, 0.2, 0.2)}
    _, d = debate(agents, plan=replace(PLAN, rounds=2))
    assert [(p.kind, p.round) for p in d.phases] == [("challenge", 1), ("revise", 1), ("challenge", 2), ("revise", 2)]
    assert agents["a"].turns[-1].own.probabilities["yes"] == 0.8


def test_tool_evidence_does_not_leak_to_members_without_the_tool():
    roster, receipts = (member("a", tools=("book",)), member("b"), member("c")), Receipts(OPEN)
    agents = {"a": Tooled(receipts), "b": Scripted(0.6), "c": Scripted(0.6)}
    first, d = debate(agents, roster=roster, receipts=receipts)
    assert status(first)["a"] == "ok"
    seen = {x: sum(p.statement is not None for p in agents[x].turns[1].peers) for x in "abc"}
    assert seen == {"a": 2, "b": 1, "c": 1}
    assert {(r.sender, r.recipient, r.reason) for r in d.phases[0].rejected} == {("a", "b", "tool_not_permitted"), ("a", "c", "tool_not_permitted")}


@pytest.mark.parametrize("cite", [True, False])
def test_peer_summary_inherits_source_restrictions(cite):
    """a 的工具用到只许发给自家的来源，观点就不能转给另一家；作答里不提用过工具也一样。"""
    roster = (member("a", tools=("book",)), member("b", tools=("book",), provider="other"), member("c", tools=("book",)))
    egress = AllowList({"fixture": frozenset({"synthetic", "licensed"}), "other": frozenset({"synthetic"})})
    receipts = Receipts(egress)
    agents = {x: Scripted(0.6) for x in "bc"} | {"a": Tooled(receipts, source="licensed", cite=cite)}
    _, d = debate(agents, roster=roster, egress=egress, receipts=receipts)
    rejected = [r for r in d.phases[0].rejected]
    assert [(r.sender, r.recipient, r.reason.split(":")[0]) for r in rejected] == [("a", "b", "egress_denied")]
    # c 听过 a 之后，c 的质疑与修订同样带上该来源
    assert ("c", "b") in {(r.sender, r.recipient) for r in d.phases[1].rejected}


TOOLED = (member("a", tools=("book",)), *ABC[1:])


def tooled(agent, receipts, t=None, roster=TOOLED):
    c, first = ask({"a": agent, "b": Scripted(0.6), "c": Scripted(0.6)}, t, roster, receipts=receipts)
    return c, first


def test_forged_tool_evidence_is_refused():
    """G5-AGENTS-118-02：没有登记过的标识不能当作证据，作答里也没有地方可以自报来源。"""
    forged = Scripted({"choice": "yes", "evidence_ids": ["x"]})
    _, first = tooled(forged, Receipts(OPEN))
    assert status(first) == {"a": "unknown_evidence", "b": "ok", "c": "ok"}
    with pytest.raises(TypeError):
        Reply("t", "ok", {}, 0, 1, tool_evidence={"x": "forged"})


def test_registered_tool_evidence_is_accepted_and_stays_usable_in_later_rounds():
    receipts = Receipts(OPEN)
    agent = Tooled(receipts)
    c, first = tooled(agent, receipts)
    assert status(first)["a"] == "ok" and first.seen["a"].evidence == task().request.evidence_ids | {agent.issued[0].evidence_id}
    agent.cite = False
    agent.payloads = [{"choice": "yes", "evidence_ids": [agent.issued[0].evidence_id]}]
    d = c.debate(task(), TOOLED, first, PLAN)
    assert status(d.final)["a"] == "ok"


@pytest.mark.parametrize("where", ["task", "member", "replica", "scope"])
def test_receipt_of_another_call_is_refused(where):
    receipts = Receipts(OPEN)
    agent = Tooled(receipts)
    c, _ = tooled(agent, receipts)
    borrowed = Scripted({"choice": "yes", "evidence_ids": [agent.issued[0].evidence_id]})
    if where == "task":
        _, again = tooled(borrowed, receipts, task("s2"))
    elif where == "member":
        again = council({"a": Scripted(0.6), "b": borrowed, "c": Scripted(0.6)}, receipts=receipts).ask(task(), TOOLED, 30 * S, scope="other")
    else:
        again = council({"a": borrowed, "b": Scripted(0.6), "c": Scripted(0.6)}, receipts=receipts).ask(task(), TOOLED, 30 * S, **({"replica": 1} if where == "replica" else {"scope": "other"}))
    assert status(again)["b" if where == "member" else "a"] == "unknown_evidence"


@pytest.mark.parametrize("cite", [True, False])
@pytest.mark.parametrize("late", [{"available_at": T0 + 1}, {"returned_after": 5 * S + 1}, {"returned_after": -1}])
def test_late_receipt_voids_the_answer_even_if_not_cited(late, cite):
    """决策之后才可得，或返回时刻不在本次调用之内。边界各差一纳秒。"""
    receipts = Receipts(OPEN)
    _, first = tooled(Tooled(receipts, cite=cite, **late), receipts)
    assert status(first) == {"a": "unknown_evidence", "b": "ok", "c": "ok"}
    for edge in ({"available_at": T0}, {"returned_after": 5 * S}, {"returned_after": 0}):
        fine = Receipts(OPEN)
        assert status(tooled(Tooled(fine, cite=cite, **edge), fine)[1])["a"] == "ok"


class LateOnce(Tooled):
    """只在指定阶段用一次工具，内容决策后 1 纳秒才可得；之后不再用工具，每轮都引用那份回执。"""

    def __init__(self, receipts, when=("answer", 0), breaks=False, **kw):
        super().__init__(receipts, **{"available_at": T0 + 1} | kw)
        self.when, self.breaks = when, breaks

    def act(self, turn):
        if (turn.phase, turn.round) == self.when:
            self.turns.append(turn)
            self.issued.append(self.receipts.record(turn, "book", {}, {}, self.source, available_at_ns=self.available_at, returned_at_ns=turn.opens_at_ns + 1))
            if self.breaks:
                raise RuntimeError
            reply = replace(Scripted.act(self, turn))
            self.turns.pop()
        else:
            reply = Scripted.act(self, turn)
        if not self.issued or turn.phase == "challenge":
            return reply
        return replace(reply, payload=reply.payload | {"evidence_ids": [self.issued[0].evidence_id]})


def late_debate(receipts, a, roster=None, plan=PLAN, egress=OPEN):
    roster = roster or tuple(member(x, tools=("book",)) for x in "abc")
    agents = {"a": a, "b": Scripted(0.6), "c": Scripted(0.6)}
    return agents, *debate(agents, roster=roster, plan=plan, receipts=receipts, egress=egress)


@pytest.mark.parametrize("breaks", [False, True])
def test_member_that_saw_late_information_is_isolated_in_every_later_round(breaks):
    """G5-AGENTS-118-03：晚到的回执不能在后续没有工具调用的轮次转正，看过它的成员也不再作答或发言。"""
    receipts = Receipts(OPEN)
    agents, first, d = late_debate(receipts, LateOnce(receipts, breaks=breaks), plan=replace(PLAN, rounds=2))
    late = agents["a"].issued[0].evidence_id
    assert status(first)["a"] == ("agent_error:RuntimeError" if breaks else "unknown_evidence")
    assert [status(p) for p in d.phases] == [{"a": "exposed", "b": "ok", "c": "ok"}] * 4
    assert len(agents["a"].turns) == 1 and all(c.member_id != "a" for p in d.phases for c in p.calls)
    assert all(m.sender != "a" for p in d.phases for m in p.messages)
    assert all(late not in s.evidence for p in (first, *d.phases) for s in p.seen.values())
    assert all(p.seen["a"].exposed and not p.seen["b"].exposed for p in (first, *d.phases))
    assert tally(Rule("max_voting"), task(), ABC, d.final.answers).valid == 2


class Slow(Tooled):
    """首轮用一次工具，之后各轮引用同一份回执。返回、开始与结束时刻各自给定，均相对阶段开启。"""

    def __init__(self, receipts, returned, started=0, finished=5 * S, breaks=False):
        super().__init__(receipts)
        self.returned, self.started, self.finished, self.breaks = returned, started, finished, breaks

    def act(self, turn):
        reply = Scripted.act(self, turn)
        if turn.phase == "answer":
            o = turn.opens_at_ns
            self.issued.append(self.receipts.record(turn, "book", {}, {}, "synthetic", available_at_ns=T0 - S, returned_at_ns=o + self.returned))
            if self.breaks:
                raise RuntimeError
            reply = replace(reply, started_at_ns=o + self.started, finished_at_ns=o + self.finished)
        return reply if turn.phase == "challenge" else replace(reply, payload=reply.payload | {"evidence_ids": [self.issued[0].evidence_id]})


@pytest.mark.parametrize("clock, first_status, later", [
    (dict(returned=30 * S, finished=30 * S), "ok", "ok"),  # 刚好截止
    (dict(returned=30 * S, finished=91 * S), "late", "ok"),  # 回答晚，回执不晚
    (dict(returned=30 * S + 1, finished=91 * S), "late", "exposed"),  # 晚 1 纳秒
    (dict(returned=90 * S, finished=91 * S), "late", "exposed"),
    (dict(returned=2 * S, started=2 * S), "ok", "ok"),
    (dict(returned=2 * S - 1, started=2 * S), "unknown_evidence", "exposed"),  # 早于实际调用开始
    (dict(returned=S, started=6 * S, finished=5 * S), "clock_error", "exposed"),  # 起止不成立
    (dict(returned=S, breaks=True), "agent_error:RuntimeError", "exposed"),  # 没有可证明的起止
])
def test_receipt_must_return_within_the_call_and_before_the_phase_closes(clock, first_status, later):
    """内容在决策前就可得，仍不能在拿到之前使用：超时调用的回执不得提前进入下一轮。"""
    receipts = Receipts(OPEN)
    agents, first, d = late_debate(receipts, Slow(receipts, **clock))
    assert status(first) == {"a": first_status, "b": "ok", "c": "ok"}
    assert [status(p)["a"] for p in d.phases] == [later] * 2
    assert (agents["a"].issued[0].evidence_id in d.phases[-1].seen["a"].evidence) == (later == "ok")


def test_exposure_during_the_debate_silences_the_member_from_then_on():
    receipts = Receipts(OPEN)
    agents, first, d = late_debate(receipts, LateOnce(receipts, when=("challenge", 1)))
    assert status(first)["a"] == "ok"
    assert [status(p)["a"] for p in d.phases] == ["unknown_evidence", "exposed"]
    assert all(m.sender != "a" for m in d.phases[1].messages)


def test_late_evidence_cannot_be_relayed_by_another_member():
    receipts = Receipts(OPEN)
    a = LateOnce(receipts)

    class Relays(Scripted):
        def act(self, turn):
            reply = super().act(turn)
            return replace(reply, payload=reply.payload | {"evidence_ids": [a.issued[0].evidence_id]}) if turn.phase == "revise" else reply

    roster = tuple(member(x, tools=("book",)) for x in "abc")
    _, d = debate({"a": a, "b": Relays(0.6), "c": Scripted(0.6)}, roster=roster, receipts=receipts)
    assert status(d.final) == {"a": "exposed", "b": "unknown_evidence", "c": "ok"}


def test_sources_of_unfit_receipts_still_restrict_what_leaves():
    egress = AllowList({"fixture": frozenset({"synthetic", "licensed"})})
    receipts = Receipts(egress)
    _, first, d = late_debate(receipts, LateOnce(receipts, source="licensed"), egress=egress)
    assert all("licensed" in p.seen["a"].sources for p in (first, *d.phases))


def test_receipt_available_exactly_at_the_decision_stays_usable_without_further_tools():
    receipts = Receipts(OPEN)
    agents, first, d = late_debate(receipts, LateOnce(receipts, available_at=T0))
    assert status(first)["a"] == status(d.final)["a"] == "ok" and len(agents["a"].issued) == 1


def test_repeating_a_call_is_refused_before_it_is_made():
    """G5-AGENTS-118-04：换一个协调器也不能借用登记处里已有的回执；换执行归属则各自执行。"""
    receipts = Receipts(OPEN)
    agent = Tooled(receipts)
    c, _ = tooled(agent, receipts)
    fresh = {x: Scripted(0.6) for x in "abc"}
    for again in (c, council(fresh, receipts=receipts)):
        with pytest.raises(AlreadySealed):
            again.ask(task(), TOOLED, 30 * S)
    assert len(agent.turns) == 1 and all(x.turns == [] for x in fresh.values())
    assert status(c.ask(task(), TOOLED, 30 * S, scope="other"))["a"] == "ok" and len(agent.turns) == 2


def test_repeated_debate_returns_its_budget_and_the_next_sample_still_runs():
    budget, receipts = CallBudget(per_sample=100, total=18), Receipts(OPEN)
    agents = {"a": Tooled(receipts), "b": Scripted(0.6), "c": Scripted(0.6)}
    c, first = ask(agents, None, TOOLED, budget=budget, receipts=receipts)
    c.debate(task(), TOOLED, first, PLAN)
    before = budget.used, [len(x.turns) for x in agents.values()], len(agents["a"].issued)
    for again in (lambda: c.debate(task(), TOOLED, first, PLAN), lambda: c.ask(task(), TOOLED, 30 * S)):
        with pytest.raises(AlreadySealed):
            again()
        assert before == (budget.used, [len(x.turns) for x in agents.values()], len(agents["a"].issued)) and budget.used == 9
    t = task("s2")
    assert c.debate(t, TOOLED, c.ask(t, TOOLED, 30 * S), PLAN).ended == "completed" and budget.used == 18


class Stops(Scripted):
    def __init__(self, phase, error):
        super().__init__(0.6)
        self.phase, self.error = phase, error

    def act(self, turn):
        if turn.phase == self.phase:
            raise self.error
        return super().act(turn)


@pytest.mark.parametrize("phase, error, used", [
    ("answer", Halt("x"), 2), ("answer", AlreadySealed("x"), 1), ("answer", MissingRecord("x"), 1),
    ("challenge", Halt("x"), 5), ("challenge", AlreadySealed("x"), 4), ("revise", AlreadySealed("x"), 7),
])
def test_stopping_midway_charges_only_what_was_sent(phase, error, used):
    """a 已发出；b 停下；c 不再发出。一般的停止当作 b 已发出，判重与缺记录则没有。"""
    budget = CallBudget(per_sample=100, total=100)
    agents = {"a": Scripted(0.6), "b": Stops(phase, error), "c": Scripted(0.6)}
    with pytest.raises(type(error)):
        debate(agents, budget=budget)
    assert budget.used == used and len(agents["c"].turns) == ["answer", "challenge", "revise"].index(phase)


def test_call_refused_for_budget_can_be_made_later():
    budget = CallBudget(per_sample=3, total=2)
    c, first = ask({x: Scripted(0.6) for x in "abc"}, budget=budget)
    assert set(status(first).values()) == {"budget_exhausted"}
    budget.total = 3
    assert set(status(c.ask(task(), ABC, 30 * S)).values()) == {"ok"}


@pytest.mark.parametrize("bad", [{"tool": "web"}, {"source": "licensed"}])
def test_tool_or_source_without_permission_is_never_registered(bad):
    receipts = Receipts(OPEN)
    agent = Tooled(receipts, **bad)
    _, first = tooled(agent, receipts)
    assert status(first)["a"] == "agent_error:PermissionError" and agent.issued == [] and receipts.of(agent.turns[0]) == ()


def test_sources_count_even_when_the_call_fails_after_using_a_tool():
    class Breaks(Tooled):
        def act(self, turn):
            super().act(turn)
            raise RuntimeError

    egress = AllowList({"fixture": frozenset({"synthetic", "licensed"})})
    receipts = Receipts(egress)
    _, first = ask({"a": Breaks(receipts, source="licensed"), "b": Scripted(0.6), "c": Scripted(0.6)}, None, TOOLED, egress=egress, receipts=receipts)
    assert first.seen["a"].sources == {"synthetic", "licensed"}


def test_receipt_identity_covers_every_field():
    receipts = Receipts(OPEN)
    agent = Tooled(receipts)
    tooled(agent, receipts)
    r = agent.issued[0]
    others = [replace(r, **{k: v + 1 if isinstance(v, int) else v + "x"}) for k, v in vars(r).items() if k != "evidence_id" and k != "available_at_ns"]
    others.append(replace(r, available_at_ns=r.available_at_ns - 1))
    assert len({x.evidence_id for x in [r, *others]}) == 8
    with pytest.raises(ValueError, match="可得之前"):
        replace(r, available_at_ns=r.returned_at_ns + 1)


def test_members_with_tools_need_a_registry():
    with pytest.raises(ValueError, match="登记处"):
        ask({x: Scripted(0.6) for x in "abc"}, None, TOOLED)


def test_mailbox_refuses_foreign_duplicate_stale_and_unauthorised_messages():
    t, other = task(), task("s2")
    c, first = ask({x: Scripted(0.6) for x in "abc"}, t)
    box = Mailbox(t, ABC, OPEN)
    m = box.write("a", "b", 1, Statement(choice="yes"), frozenset({"synthetic"}), sent_at_ns=T0 + 5, deadline_ns=T0 + 10)
    assert box.deliver(m, T0 + 9) is None
    assert box.deliver(m, T0 + 9) == "duplicate"
    assert box.deliver(replace(m, body=Statement(choice="no")), T0 + 9) == "duplicate"
    fresh = Mailbox(t, ABC, OPEN)
    assert fresh.deliver(m, T0 + 11) == "expired"
    assert fresh.deliver(replace(m, sample_id="s2"), T0 + 9) == "wrong_sample"
    assert Mailbox(other, ABC, OPEN).deliver(m, T0 + 9) == "wrong_sample"
    assert fresh.deliver(replace(m, sender="z"), T0 + 9) == "unknown_member"
    assert fresh.deliver(replace(m, recipient="a"), T0 + 9) == "unknown_member"
    assert fresh.deliver(replace(m, sources=()), T0 + 9) == "no_source"
    assert [r.reason for r in fresh.rejected] == ["expired", "wrong_sample", "unknown_member", "unknown_member", "no_source"]


def test_challenge_must_name_a_visible_peer():
    class Wrong(Scripted):
        def act(self, turn):
            r = super().act(turn)
            return replace(r, payload={"challenges": [{"target": "b", "point": "x", "evidence_ids": []}]}) if turn.phase == "challenge" else r

    _, d = debate({"a": Wrong(0.6), "b": Scripted(0.6), "c": Scripted(0.6)})
    assert status(d.phases[0])["a"] == "malformed"


def test_contract_lists_states_and_peers():
    agents = {x: Scripted({"choice": "mid", "evidence_ids": ["idx"]}) for x in "abc"}
    debate(agents, t=task(states=BUCKETS))
    first, challenge, _ = agents["a"].turns
    assert first.contract()["properties"]["probabilities"]["required"] == ["low", "mid", "high", "gap", "abnormal"]
    assert challenge.contract()["properties"]["challenges"]["items"]["properties"]["target"]["enum"] == ["peer-1", "peer-2"]


def test_turn_digest_isolates_permissions_models_prompts_and_replicas():
    agents = {x: Scripted(0.6) for x in "abc"}
    book, p2 = member("a", tools=("book",)), member("a", prompt_version="p2")
    for t, a, kw in [(task(), ABC[0], {}), (task(), ABC[0], {"replica": 1}), (task(), ABC[0], {"scope": "x"}), (task(), book, {}), (task(), p2, {}), (task("s2"), ABC[0], {})]:
        council(agents, receipts=Receipts(OPEN)).ask(t, (a, *ABC[1:]), 30 * S, **kw)
    assert len({t.digest() for t in agents["a"].turns}) == 6


def test_everything_runs_without_a_network(monkeypatch):
    monkeypatch.setattr(socket, "socket", lambda *a, **k: pytest.fail("不得联网"))
    _, d = debate({x: Scripted(0.6) for x in "abc"})
    assert d.ended == "completed"


def test_task_rejects_bad_tables_and_deadlines():
    t = task()
    fields = {f: getattr(t, f) for f in t.__dataclass_fields__}
    for bad in ({"states": t.states[:2]}, {"states": (*t.states, replace(t.states[1], name="no2"))}, {"deadline_ns": T0}, {"deadline_ns": T0 + 601 * S}, {"sources": {}}):
        with pytest.raises(ValueError):
            Task(**fields | bad)
