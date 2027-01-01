"""大模型担任多智能体成员：经同一个 Gate 作答，由 Council 编排。全部离线，数值为虚构。"""

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from agents_synthetic import T0, S, member, task
from agents_synthetic import Scripted as Fixed
from test_llm_gate import fresh

from kqr.agents.aggregate import Rule, tally
from kqr.agents.council import CallBudget, Council, DebatePlan
from kqr.agents.llm import LlmAgents
from kqr.agents.types import AlreadySealed, Halt, MissingRecord, Turn
from kqr.llm.budget import Budget, Caps, Price
from kqr.llm.client import finish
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
    return member(name, params=params, **{"sources": prompt(name).sources} | kw)


ROSTER = [one(n) for n in SAYS]


def answer(request):
    """按成员给出固定概率；质疑阶段对每位同伴各写一条。"""
    schema = json.loads(request.response_schema)["properties"]
    if "challenges" in schema:
        targets = schema["challenges"]["items"]["properties"]["target"]["enum"]
        return Reply(text=json.dumps({"challenges": [{"target": t, "point": "依据不足", "evidence_ids": ["idx"]} for t in targets]}), usage=Usage(10, 5))
    p = SAYS[request.agent_id]
    return Reply(text=json.dumps({"probabilities": {"yes": p, "no": 1 - p, "abnormal": 0.0}, "evidence_ids": ["idx"], "rationale": "差距为正"}), usage=Usage(10, 5))


class Local:
    """本地替身，可以担任任何供应商名下的成员，用来核对外发许可。不联网。"""

    def __init__(self, respond, clock):
        self.respond, self.clock = respond, clock

    def generate(self, request):
        started = self.clock()
        reply = self.respond(request)
        return finish(request, reply, started, self.clock())


class Bench:
    def __init__(self, respond=answer, *, roster=ROSTER, mode="synthetic", sealed="", now=T0, took=S, calls=99, live=4, store=None, audit=None, split=False, mapper=map, **rules):
        self.seen, self.now, self.lines, self.audit = [], now, [], []

        def reply(r):
            self.seen.append(r)
            self.now += took
            return respond(r)

        def log(line):
            if audit:
                audit(line)
            self.audit.append(line)

        clock, caps = lambda: self.now, Caps(requests=99, tokens=10**7, cost_microusd=10**9, concurrency=live)
        made = {
            "online": lambda: Local(reply, clock),
            "synthetic": lambda: Scripted(reply, clock),
            "replay": lambda: Replay(sealed, hashlib.sha256(sealed.encode()).hexdigest()),
        }
        models = frozenset((m.provider, m.model_id) for m in roster)
        policy = Policy(**{"llm_enabled": True, "mode": mode, "agent_messages": True, "online_models": models} | rules)
        self.ledger = Budget(caps, caps)
        self.gate = Gate(policy, made, self.ledger, log, clock, lambda ns: None, prices=dict.fromkeys(models, Price(1, 1)), recorder=Recorder(store or self.lines.append, lambda sources: True), ledger=fresh() if mode == "online" else None)
        groups = [[m] for m in roster] if split else [roster]
        self.agents = {m.member_id: a for g in groups for a in [LlmAgents(self.gate, g, {m.member_id: prompt(m.member_id) for m in g})] for m in g}
        self.budget, self.roster = CallBudget(calls, calls), roster
        self.council = Council(self.agents, policy.egress, self.budget, mapper=mapper)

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


def licensed(**approved):
    """每位成员的提示词各准发给哪几家；任务数据三家都准。"""
    pairs = {("synthetic", p) for p in VENDORS.values()} | {(f"prompt:{name}", VENDORS[to]) for name, who in approved.items() for to in who}
    return Egress(frozenset(s for s, _ in pairs), frozenset(pairs))


VENDORS = {"a": "openai", "b": "google", "c": "anthropic"}
ABROAD = [one(n, provider=v, params={"max_cost_microusd": "1000"}) for n, v in VENDORS.items()]


def gossip(request):
    """把看到过的全部暗号写进依据，模拟内容经改写后继续流传。"""
    said = " ".join(x.text for x in request.labelled)
    marks = sorted({f"mark-{request.agent_id}"} | {f"mark-{n}" for n in SAYS if f"mark-{n}" in said})
    reply = answer(request)
    row = json.loads(reply.text)
    return Reply(text=json.dumps(row | ({"rationale": " ".join(marks)} if "probabilities" in row else {})))


@pytest.mark.parametrize("split", [False, True])
def test_a_prompt_never_reaches_an_unlicensed_vendor_even_second_hand(split):
    """甲的提示词准发给乙、不准发给丙。乙听过甲之后，它的话也不能再转给丙；每位成员各用一个适配器时同样。"""
    b = Bench(gossip, roster=ABROAD, mode="online", split=split, egress=licensed(a="ab", b="abc", c="abc"))
    done = b.council.debate(task(), ABROAD, b.ask(), DebatePlan(2, 10 * S, 10 * S))
    assert done.ended == "completed" and all(a.status == "ok" for p in done.phases for a in p.answers)
    told = {n: [" ".join(x.text for x in r.labelled) for r in b.seen if r.agent_id == n] for n in SAYS}
    assert any("mark-a" in t for t in told["b"]) and any("mark-b" in t for t in told["c"]) and not any("mark-a" in t for t in told["c"])
    assert not any("prompt:a" in r.sources for r in b.seen if r.agent_id == "c")
    refused = [{(x.sender, x.recipient) for x in p.rejected} for p in done.phases if p.kind == "challenge"]
    assert refused == [{("a", "c")}, {("a", "c"), ("b", "c")}] and {x.reason.split(":")[0] for p in done.phases for x in p.rejected} == {"egress_denied"}


def test_a_members_own_prompt_is_checked_before_it_is_sent():
    b = Bench(roster=ABROAD, mode="online", egress=licensed(a="a", b="a", c="c"))
    assert {a.member_id: a.status for a in b.ask().answers} == {"a": "ok", "b": "egress_denied", "c": "ok"}
    assert {r.agent_id for r in b.seen} == {"a", "c"}


@pytest.mark.parametrize("sources, heard", [(None, False), ((), True), (("other",), True)])
def test_a_member_that_declares_no_sources_is_not_quoted(sources, heard):
    """名单里混有别的适配器。没有声明来源的照常作答、计入人数，但它的话不转发，并留痕。"""
    b = Bench()
    b.roster = [*ROSTER[:2], member("z", sources=sources)]
    b.agents["z"] = Fixed(0.9, 0.9)
    first = b.ask()
    done = b.council.debate(task(), b.roster, first, PLAN)
    assert [a.status for a in first.answers] == ["ok"] * 3 == [a.status for a in done.final.answers]
    assert {(x.sender, x.reason) for p in done.phases for x in p.rejected} == (set() if heard else {("z", "sources_undeclared")})
    assert all(("other" in r.sources) == (sources == ("other",)) for r in b.seen[2:])


def test_sources_changed_after_the_first_round_invalidate_it():
    b = Bench()
    first = b.ask()
    changed = [replace(ROSTER[0], sources=("prompt:new",)), *ROSTER[1:]]
    with pytest.raises(ValueError, match="成员配置"):
        b.council.debate(task(), changed, first, PLAN)
    assert len(b.seen) == 3


def test_a_turn_without_its_sources_is_refused():
    b = Bench()
    turn = Turn(task(), ROSTER[0], "answer", 0, 0, T0, T0 + S)
    with pytest.raises(ValueError, match="来源不完整"):
        b.agents["a"].act(turn)
    assert b.seen == []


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
    [({"tools": ("book",)}, "工具"), ({"params": {"prompt_sha256": "0" * 64}}, "提示"), ({"params": {"temprature": "0"}}, "参数"),
     ({"sources": None}, "来源"), ({"sources": ("else",)}, "来源"), ({"params": {"max_attempts": "0"}}, "上限"), ({"params": {"max_output_tokens": "0"}}, "上限"),
     ({"params": {"timeout_ns": "1e9"}}, "整数"), ({"params": {"timeout_ns": ""}}, "整数"), ({"params": {"max_cost_microusd": "-1"}}, "整数")],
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
    done = run(design, samples, {}, b.agents, b.gate.policy.egress, **kw)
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


def failing(kind, at=1, times=10**9):
    """从第 at 次写 kind 类审计（空为封存记录）起磁盘写满，连续 times 次后恢复。"""
    count = [0]

    def write(line):
        if kind is None or json.loads(line)["kind"] == kind:
            count[0] += 1
            if at <= count[0] < at + times:
                raise OSError("磁盘已满")

    return write


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("where, sent", [({"store": None}, 1), ({"audit": "send"}, 0), ({"audit": "call"}, 1), ({"audit": "result"}, 1)])
def test_a_record_that_cannot_be_written_stops_the_whole_experiment(where, sent, parallel):
    """封存、发送前审计、生成后审计任一写失败：停下整次实验，没有报告，不再派发，也不重发。"""
    with ThreadPoolExecutor(3) as pool:
        b = Bench(mapper=pool.map if parallel else map, **{k: failing(v) for k, v in where.items()})
        with pytest.raises(Halt, match="写不下去|不再发送"):
            experiment(b, mapper=pool.map if parallel else map)
        before = len(b.seen)
        assert sent <= before <= (3 if parallel and sent else sent)
        assert b.ledger.total.requests >= before and (sent == 0 or b.ledger.total.tokens > 0)
        with pytest.raises(Halt):
            b.ask()
        assert len(b.seen) == before


def test_calls_already_made_stay_counted_when_a_later_record_fails():
    b = Bench(store=failing(None, at=3))
    with pytest.raises(Halt):
        b.ask()
    assert len(b.seen) == 3 == b.budget.used


class Queued(Budget):
    """固定并发次序：头一个拿到唯一名额后，等其余各位都已通过首次检查、排在名额后面，才继续。

    early: 名额一归还，排队者先跑完，头一个才往下走；late: 排队者等故障已经置位才被调度。
    """

    def __init__(self, caps, order, others):
        super().__init__(caps, caps)
        self.order, self.others, self.gate = order, others, None
        self.queue, self.left, self.first = threading.Semaphore(0), threading.Semaphore(0), threading.Lock()

    def reserve(self, *args):
        if self.first.acquire(blocking=False):
            held = super().reserve(*args)
            self.head = held
            assert all(self.queue.acquire(timeout=10) for _ in range(self.others))
            return held
        self.queue.release()
        held = super().reserve(*args)
        end = time.monotonic() + 10
        while self.order == "late" and self.gate.fault is None and time.monotonic() < end:
            time.sleep(0.001)
        return held

    def settle(self, held, **kw):
        super().settle(held, **kw)
        if held is not self.head:
            self.left.release()
        elif self.order == "early":
            assert all(self.left.acquire(timeout=10) for _ in range(self.others))


@pytest.mark.parametrize("order", ["serial", "early", "late"])
@pytest.mark.parametrize("where, sent", [({"store": None}, 1), ({"audit": "call"}, 1), ({"audit": "send"}, 0)])
def test_requests_waiting_for_a_slot_are_never_sent_after_a_record_fails(where, sent, order):
    """写失败只发生一次、随后恢复，也不能让排队等名额的请求补发出去。"""
    with ThreadPoolExecutor(3) as pool:
        mapper = map if order == "serial" else pool.map
        b = Bench(mapper=mapper, live=1, **{k: failing(v, times=1) for k, v in where.items()})
        if order != "serial":
            b.ledger = b.gate.budget = Queued(Caps(requests=99, tokens=10**7, cost_microusd=10**9, concurrency=1), order, 2)
            b.ledger.gate = b.gate
        with pytest.raises(Halt):
            b.ask()
        assert len(b.seen) == sent == sum(json.loads(x)["kind"] == "send" for x in b.audit)
        assert b.budget.used == (1 if order == "serial" else 3)  # 申请数
        assert (b.ledger.total.requests, b.ledger.total.concurrency) == (sent, 0)  # 放行数，没有残留预留
        counts = b.gate.counts
        assert (counts.asked, counts.admitted, counts.sent + counts.pending) == (b.budget.used, sent, sent)
        assert (b.ledger.total.tokens > 0) == bool(sent)
        for again in (b.ask, lambda: experiment(b, mapper=mapper)):
            with pytest.raises(Halt):
                again()
        assert len(b.seen) == sent == b.ledger.total.requests


@pytest.mark.parametrize("text, sha", [("{}", None), ("{}\n", "0" * 64), ("不是 JSON\n", None)])
def test_a_damaged_archive_stops_everything(text, sha):
    b = Bench(explode, mode="replay")
    b.gate.generators["replay"] = lambda: Replay(text, sha or hashlib.sha256(text.encode()).hexdigest())
    with pytest.raises(Halt, match="构造不出来"):
        b.ask()
