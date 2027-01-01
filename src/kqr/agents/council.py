"""独立作答与有界辩论。

首轮各自作答，全部收齐或超时后一起公布。辩论的每一轮先匿名交换一次质疑，再各自独立修订。
成员一律按标识排序处理，派发与返回的先后不影响结果。末轮没有有效作答的成员不沿用旧票。
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from threading import Lock
from types import MappingProxyType

from kqr.agents.receipts import Receipts
from kqr.agents.types import ANSWER, CHALLENGE, OK, REVISE, UNKNOWN, Agent, AlreadySealed, Answer, Challenge, Egress, Halt, Member, Message, MissingRecord, Peer, Reply, Statement, Task, Turn, digest
from kqr.core.strict import strict


class CallBudget:
    """调用次数上限，默认为零。整轮一起预留，不够则整轮不派发，不会只叫到一部分成员。

    令牌、费用与单次调用内的重试由统一调用层另行限制。
    """

    def __init__(self, per_sample: int = 0, total: int = 0):
        self.per_sample, self.total = per_sample, total
        self._used: dict[str, int] = {}
        self._lock = Lock()

    @property
    def used(self) -> int:
        return sum(self._used.values())

    def reserve(self, sample_id: str, calls: int) -> bool:
        with self._lock:
            mine = self._used.get(sample_id, 0) + calls
            if mine > self.per_sample or self.used + calls > self.total:
                return False
            self._used[sample_id] = mine
            return True

    def release(self, sample_id: str, calls: int) -> None:
        with self._lock:
            self._used[sample_id] -= calls


@dataclass(frozen=True)
@strict
class DebatePlan:
    rounds: int
    challenge_timeout_ns: int
    revise_timeout_ns: int
    stop_spread: float | None = None  # 首轮或上一轮全员有效且各状态概率极差不超过此值即停；空为不提前停

    def __post_init__(self):
        if self.rounds < 1 or self.challenge_timeout_ns <= 0 or self.revise_timeout_ns <= 0 or (self.stop_spread is not None and self.stop_spread < 0):
            raise ValueError("辩论设置不合法")


@dataclass(frozen=True)
class Call:
    member_id: str
    turn_digest: str
    reply: Reply | None  # 适配器抛出异常时为空


@dataclass(frozen=True)
class Rejected:
    message_id: str
    sender: str
    recipient: str
    reason: str


@dataclass(frozen=True)
class Seen:
    """一位成员到目前为止接触过的全部来源，与其中可以引用的证据。"""

    sources: frozenset[str]  # 包括不合格的回执，外发许可按它核对
    evidence: frozenset[str]  # 只有时点合格的
    exposed: bool = False  # 看过时点不合格的工具结果。上下文已受影响，此后各轮不再派发


@dataclass(frozen=True)
class Phase:
    """一个阶段的封存结果，连同它所回答的任务与作答的成员配置。换了任一项就不能接着用。"""

    task_digest: str
    members_digest: str
    kind: str
    round: int
    replica: int
    opens_at_ns: int
    closes_at_ns: int  # 全部收齐的时刻；有人超时则为本阶段截止
    answers: tuple[Answer, ...]
    calls: tuple[Call, ...]
    seen: Mapping[str, Seen] = field(default_factory=dict)
    messages: tuple[Message, ...] = ()
    rejected: tuple[Rejected, ...] = ()
    scope: str = ""

    def __post_init__(self):
        object.__setattr__(self, "seen", MappingProxyType(dict(self.seen)))


@dataclass(frozen=True)
class Debate:
    initial: Phase
    phases: tuple[Phase, ...]
    final: Phase | None  # 没有走完则为空，此时须放弃
    ended: str  # completed、agreed、deadline 或 budget_exhausted


class Mailbox:
    """消息的唯一通道。以后接 A2A 协议时在这里转换；目前只在进程内传递，没有做过互操作验证。"""

    def __init__(self, task: Task, roster: Sequence[Member], egress: Egress):
        self._task, self._members, self._egress = task, {m.member_id: m for m in roster}, egress
        self._ids: set[str] = set()
        self.messages: list[Message] = []
        self.rejected: list[Rejected] = []

    def write(self, sender: str, recipient: str, round: int, body: Statement | Challenge, sources: frozenset[str], *, sent_at_ns: int, deadline_ns: int) -> Message:
        t = self._task
        key = digest([t.digest, round, sender, recipient, type(body).__name__])
        return Message(key, t.task_id, t.digest, t.sample_id, t.snapshot_id, round, sender, recipient, sent_at_ns, deadline_ns, tuple(sorted(sources)), body)

    def deliver(self, m: Message, now_ns: int) -> str | None:
        """接受则返回空，否则返回拒绝原因并留痕。"""
        reason = self._refusal(m, now_ns)
        if reason:
            self.rejected.append(Rejected(m.message_id, m.sender, m.recipient, reason))
        else:
            self._ids.add(m.message_id)
            self.messages.append(m)
        return reason

    def _refusal(self, m: Message, now_ns: int) -> str | None:
        t = self._task
        if (m.task_id, m.task_digest, m.sample_id, m.snapshot_id) != (t.task_id, t.digest, t.sample_id, t.snapshot_id):
            return "wrong_sample"
        if m.message_id in self._ids:
            return "duplicate"
        if now_ns > m.deadline_ns:
            return "expired"
        if m.sender == m.recipient or not {m.sender, m.recipient} <= set(self._members):
            return "unknown_member"
        if not m.sources:
            return "no_source"
        sender, recipient = self._members[m.sender], self._members[m.recipient]
        if sender.sources is None:  # 不知道它的话受什么内容影响，就无从核对外发
            return "sources_undeclared"
        # 按授予的工具判断，不看实际用没用：接收方的工具须包含发送方的，因此经多人转述也传不出去
        if not set(sender.tools) <= set(recipient.tools):
            return "tool_not_permitted"
        if why := self._egress.denied(frozenset(m.sources), recipient):
            return f"egress_denied: {why}"
        return None


class Council:
    """agents 按成员标识给出。mapper 在线时可换成线程池的 map，须保持次序。

    成员有工具时须给出执行器登记用的同一份 receipts。
    """

    def __init__(self, agents: Mapping[str, Agent], egress: Egress, budget: CallBudget, *, receipts: Receipts | None = None, require_evidence: bool = True, mapper: Callable = map):
        self._agents, self._egress, self._budget = agents, egress, budget
        self._done: set[str] = set()
        self._lock = Lock()
        self._receipts, self._require_evidence, self._map = receipts, require_evidence, mapper

    def ask(self, task: Task, roster: Sequence[Member], timeout_ns: int, *, replica: int = 0, scope: str = "") -> Phase:
        """一轮独立作答，互不可见。同一次执行不能重复，另一组成员要各自作答时用 scope 区分。"""
        roster = self._equipped(roster)
        start = task.request.decision_time_ns
        seen = {m.member_id: _given(task, m) for m in roster}
        turns = [Turn(task, m, ANSWER, 0, replica, start, min(start + timeout_ns, task.deadline_ns), scope=scope, sources=tuple(sorted(seen[m.member_id].sources))) for m in roster]
        return self._phase(turns, seen)

    def debate(self, task: Task, roster: Sequence[Member], initial: Phase, plan: DebatePlan) -> Debate:
        """从已封存的首轮开始。首轮结果原样保留，不受后续影响。

        首轮须出自同一任务与同样配置的成员，否则在提前停止、预留预算、转发与调用之前拒绝。
        """
        roster = self._equipped(roster)
        if initial.kind != ANSWER or [a.member_id for a in initial.answers] != [m.member_id for m in roster]:
            raise ValueError("首轮与成员名单不符")
        if initial.task_digest != task.digest:
            raise ValueError("首轮出自另一个任务")
        if initial.members_digest != digest(roster):
            raise ValueError("首轮的成员配置与本次不同")
        last, phases, box = initial, [], Mailbox(task, roster, self._egress)
        for n in range(1, plan.rounds + 1):
            if _agreed(last, plan.stop_spread):
                return Debate(initial, tuple(phases), last, "agreed")
            if last.closes_at_ns >= task.deadline_ns:
                return Debate(initial, tuple(phases), None, "deadline")
            cost = 2 * sum(not s.exposed for s in last.seen.values())
            if not self._budget.reserve(task.sample_id, cost):
                return Debate(initial, tuple(phases), None, "budget_exhausted")
            own, sent, revise = {a.member_id: a.statement for a in last.answers}, [], None
            try:
                challenge = self._exchange(task, roster, box, CHALLENGE, n, last, plan.challenge_timeout_ns, own, {}, sent)
                phases.append(challenge)
                if challenge.closes_at_ns < task.deadline_ns:
                    revise = self._exchange(task, roster, box, REVISE, n, challenge, plan.revise_timeout_ns, own, _delivered(challenge), sent)
                    phases.append(revise)
            finally:  # 中途停下也只计实际发出的次数
                self._budget.release(task.sample_id, cost - len(sent))
            if revise is None:
                return Debate(initial, tuple(phases), None, "deadline")
            last = revise
        return Debate(initial, tuple(phases), last, "completed")

    def _equipped(self, roster: Sequence[Member]) -> list[Member]:
        roster = _ordered(roster)
        if self._receipts is None and any(m.tools for m in roster):
            raise ValueError("成员有工具，须给出工具回执的登记处")
        return roster

    def _exchange(self, task, roster, box: Mailbox, kind: str, n: int, last: Phase, timeout_ns: int, own, heard, dispatched: list[str]) -> Phase:
        """公布上一阶段的结果，再让各成员作答。质疑阶段公布观点，修订阶段公布质疑。"""
        opens, sent, refused = last.closes_at_ns, len(box.messages), len(box.rejected)
        deadline = min(opens + timeout_ns, task.deadline_ns)
        given = {m.member_id: _given(task, m) for m in roster}  # 任务与成员自身的来源每轮都计入，不只依赖上一阶段的记录
        had = {k: replace(v, sources=v.sources | given[k].sources, evidence=v.evidence | given[k].evidence) for k, v in last.seen.items()}
        for a in last.answers:
            bodies = [(m.member_id, a.statement) for m in roster if m.member_id != a.member_id] if kind == CHALLENGE else [(c.target, c) for c in a.challenges]
            for to, body in bodies:
                if body is not None:
                    box.deliver(box.write(a.member_id, to, n, body, had[a.member_id].sources, sent_at_ns=opens, deadline_ns=deadline), opens)
        new = tuple(box.messages[sent:])
        turns, seen, aliases = [], {}, {}
        for m in roster:
            me = m.member_id
            inbox = [x for x in new if x.recipient == me]
            said = heard.get(me, {}) | {x.sender: x.body for x in inbox if isinstance(x.body, Statement)}
            against = {x.sender: x.body for x in inbox if isinstance(x.body, Challenge)}
            names = _aliases(task, me, roster)
            aliases[me] = {alias: p for p, alias in names.items()}
            peers = tuple(Peer(alias, said.get(p), (replace(against[p], target="you"),) if p in against else ()) for p, alias in names.items() if p in said or p in against)
            before = had[me]
            seen[me] = replace(before, sources=before.sources | {s for x in inbox for s in x.sources}, evidence=before.evidence | {e for x in inbox for e in x.body.evidence_ids})
            turns.append(Turn(task, m, kind, n, last.replica, opens, deadline, own[me], peers, last.scope, tuple(sorted(seen[me].sources))))
        return replace(self._phase(turns, seen, aliases, dispatched), messages=new, rejected=tuple(box.rejected[refused:]))

    def _phase(self, turns: list[Turn], seen: dict[str, Seen], names: Mapping[str, Mapping[str, str]] | None = None, dispatched: list[str] | None = None) -> Phase:
        """dispatched 记下发出的调用。给出时预算已由调用者预留，否则在这里预留。"""
        # 每次派发前都重新核对外发许可，此前工具与同伴带来的来源一并计入
        status = {t.member.member_id: "egress_denied" for t in turns if self._egress.denied(seen[t.member.member_id].sources, t.member)}
        status |= {me: "exposed" for me, s in seen.items() if s.exposed}
        ready = [t for t in turns if t.member.member_id not in status]
        paid, sent, halted = dispatched is not None, [] if dispatched is None else dispatched, []
        self._claim(ready)
        if not paid and not self._budget.reserve(turns[0].task.sample_id, len(ready)):
            self._unclaim(ready, sent)
            status |= {t.member.member_id: "budget_exhausted" for t in ready}
            ready = []
        try:
            results = dict(zip((t.member.member_id for t in ready), self._map(lambda t: self._call(t, sent, halted), ready), strict=True))
            if halted:
                raise halted[0]
        except BaseException:
            self._unclaim(ready, sent)
            if not paid:
                self._budget.release(turns[0].task.sample_id, len(ready) - len(sent))
            raise
        answers, calls = [], []
        for t in turns:
            me = t.member.member_id
            if me in status:
                answers.append(Answer(me, status[me]))
                continue
            reply = results[me]
            receipts = self._receipts.of(t) if self._receipts else ()
            # 执行过的工具一律计入来源，不论作答是否提到、调用是否成功；时点不合格的不能引用，以后也不能
            fit = [r for r in receipts if r.timely(t, reply if isinstance(reply, Reply) else None)]
            seen[me] = Seen(seen[me].sources | {r.source for r in receipts}, seen[me].evidence | {r.evidence_id for r in fit}, len(fit) < len(receipts))
            if isinstance(reply, str):
                answers.append(Answer(me, reply))
                calls.append(Call(me, t.digest(), None))
                continue
            calls.append(Call(me, t.digest(), reply))
            answers.append(self._check(t, reply, seen[me], {} if names is None else names[me]))
        first, called = turns[0], [a for a in answers if a.member_id in results]
        on_time = [a.finished_at_ns for a in called if a.finished_at_ns is not None]
        closes = first.opens_at_ns if not called else max(on_time) if len(on_time) == len(called) else first.deadline_ns
        return Phase(first.task.digest, digest([t.member for t in turns]), first.phase, first.round, first.replica, first.opens_at_ns, closes, tuple(answers), tuple(calls), seen, scope=first.scope)

    def _claim(self, turns: list[Turn]) -> None:
        """派发前整组判重并占用。已经执行过，或登记处已有它的回执，都说明会借用另一次执行的结果。"""
        with self._lock:
            for t in turns:
                if t.digest() in self._done or self._receipts and self._receipts.of(t):
                    raise AlreadySealed(f"{t.task.sample_id}/{t.member.member_id} 第 {t.round} 轮 {t.phase} 已经执行过")
            self._done |= {t.digest() for t in turns}

    def _unclaim(self, turns: list[Turn], sent: list[str]) -> None:
        """没有发出的退回占用，以后仍可执行。"""
        with self._lock:
            self._done -= {t.digest() for t in turns} - set(sent)

    def _call(self, turn: Turn, sent: list[str], halted: list[Halt]) -> Reply | str | None:
        """sent 记下发出的调用，halted 记下须停下的错误。有一个停下，尚未开始的就不再发出。"""
        if halted:
            return None
        try:
            reply = self._agents[turn.member.member_id].act(turn)
        except (AlreadySealed, MissingRecord) as e:  # 都在调用之前抛出，没有发出
            halted.append(e)
            return None
        except Halt as e:
            sent.append(turn.digest())
            halted.append(e)
            return None
        except Exception as e:  # 一位成员的适配器出错不影响其他成员
            sent.append(turn.digest())
            return f"agent_error:{type(e).__name__}"
        sent.append(turn.digest())
        return reply if isinstance(reply, Reply) else "agent_error:no_reply"

    def _check(self, turn: Turn, reply: Reply, seen: Seen, names: Mapping[str, str]) -> Answer:
        me, done = turn.member.member_id, reply.finished_at_ns
        if reply.turn_digest != turn.digest():
            return Answer(me, "wrong_turn")
        if not turn.opens_at_ns <= reply.started_at_ns <= done:
            return Answer(me, "clock_error")
        if done > turn.deadline_ns:
            return Answer(me, "late")
        if reply.status != OK:
            return Answer(me, reply.status, finished_at_ns=done)
        if UNKNOWN not in (turn.member.model_version, reply.model_version or UNKNOWN) and turn.member.model_version != reply.model_version:
            return Answer(me, "version_mismatch", finished_at_ns=done)
        try:
            status, statement, challenges = _parse(turn, reply.payload, names)
        except (ValueError, TypeError, KeyError, AttributeError):
            return Answer(me, "malformed", finished_at_ns=done)
        cited = {e for x in (statement, *challenges) if x for e in x.evidence_ids}
        if cited - seen.evidence or seen.exposed:  # 看过决策之后才有的内容，即使没有引用也作废
            status = "unknown_evidence"
        elif statement and self._require_evidence and not cited:
            status = "no_evidence"
        return Answer(me, status, statement, challenges, done) if status == OK else Answer(me, status, finished_at_ns=done)


def _parse(turn: Turn, payload, names: Mapping[str, str]) -> tuple[str, Statement | None, tuple[Challenge, ...]]:
    """按 turn.contract() 核对。多出的字段也拒绝。"""
    if not isinstance(payload, Mapping) or set(payload) - set(turn.contract()["properties"]):
        raise ValueError("不是约定的对象")
    if turn.phase == CHALLENGE:
        found = []
        for c in _list(payload["challenges"]):
            if set(c) - {"target", "point", "evidence_ids"} or c["target"] not in {p.alias for p in turn.peers}:
                raise ValueError("质疑的字段不符，或对象不是可见的同伴")
            found.append(Challenge(names[c["target"]], c["point"], _ids(c.get("evidence_ids", []))))
        if len({c.target for c in found}) != len(found):
            raise ValueError("对同一位同伴至多一条质疑")
        return OK, None, tuple(found)
    if "abstain" in payload:
        if {"probabilities", "choice"} & set(payload) or not isinstance(payload["abstain"], str):
            raise ValueError("放弃与作答不能同时给出")
        return "abstained", None, ()
    s = Statement(payload.get("probabilities"), payload.get("choice"), payload.get("rationale", ""), payload.get("counter", ""), _ids(payload.get("evidence_ids", [])))
    s.fits(turn.task)
    return OK, s, ()


def _list(value) -> list:
    if not isinstance(value, list):
        raise ValueError("应为数组")
    return value


def _ids(value) -> tuple[str, ...]:
    return tuple(_list(value))


def _delivered(phase: Phase) -> dict[str, dict[str, Statement]]:
    out: dict[str, dict[str, Statement]] = {}
    for m in phase.messages:
        out.setdefault(m.recipient, {})[m.sender] = m.body
    return out


def _given(task: Task, member: Member) -> Seen:
    """任务交给成员的来源与证据，加上成员自带内容的来源。"""
    return Seen(frozenset({*task.sources.values(), *(member.sources or ())}), task.request.evidence_ids)


def _ordered(roster: Sequence[Member]) -> list[Member]:
    if not roster or len({m.member_id for m in roster}) != len(roster):
        raise ValueError("成员为空或重名")
    return sorted(roster, key=lambda m: m.member_id)


def _aliases(task: Task, me: str, roster: Sequence[Member]) -> dict[str, str]:
    """同伴代号。次序由样本与成员的摘要决定：同一样本内固定，换样本即变，看不出是谁，也与返回先后无关。"""
    others = sorted((m.member_id for m in roster if m.member_id != me), key=lambda p: digest([task.sample_id, me, p]))
    return {p: f"peer-{i}" for i, p in enumerate(others, 1)}


def _agreed(phase: Phase, spread: float | None) -> bool:
    found = [a.statement for a in phase.answers]
    if spread is None or None in found:
        return False
    if any(s.probabilities is None for s in found):
        return all(s.choice is not None for s in found) and len({s.choice for s in found}) == 1
    return all(max(s.probabilities[k] for s in found) - min(s.probabilities[k] for s in found) <= spread for k in found[0].probabilities)
