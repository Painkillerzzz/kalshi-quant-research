"""大模型担任成员：把 Council 交来的一次 Turn 变成一次 Gate 调用。

总开关、外发许可、供应商预算、去重与审计都在 Gate；轮次、同伴、核对作答与计票都在 Council。这里只做转换。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import fields

from kqr.agents.types import ANSWER, CHALLENGE, OK, REVISE, Member, MissingRecord, Reply, Turn
from kqr.llm.gate import Gate
from kqr.llm.policy import AGENT
from kqr.llm.types import GenerationRequest, Limits, Message, ModelRef, Text
from kqr.models.render import meaning, render

PARAMS = {"max_output_tokens": "4096", "timeout_ns": str(60 * 10**9), "max_attempts": "1", "max_cost_microusd": "0"}
CHOICE = "probabilities、choice、abstain 三者恰给其一。evidence_ids 写所依据的证据标识"
SAY = {
    ANSWER: f"独立作答。{CHOICE}",
    CHALLENGE: "对同伴的观点提出质疑，每位至多一条，没有就给空数组",
    REVISE: f"看过同伴的观点与对你的质疑后重新作答，可以维持原答案。{CHOICE}",
}


class LlmAgents:
    """一个对象担任名单里的全部成员：`dict.fromkeys(成员标识, LlmAgents(...))`。Council 的外发许可可直接用 gate.policy.egress。

    prompts 为各成员的提示词与其来源。影响作答的设定都须写在 Member.params 里，提示词写摘要 prompt_sha256，
    因此改动任何一项，Council 的封存记录也随之不同。目前不提供工具。
    """

    def __init__(self, gate: Gate, roster: Sequence[Member], prompts: Mapping[str, Text]):
        self._gate, self._members, self._prompts = gate, {m.member_id: m for m in roster}, dict(prompts)
        for m in roster:
            if m.tools:
                raise ValueError(f"{m.member_id} 有工具，这里尚不支持")
            if not {"prompt_sha256"} <= set(m.params) <= {"prompt_sha256", *PARAMS}:
                raise ValueError(f"{m.member_id} 的参数须含 prompt_sha256，可选 {sorted(PARAMS)}")
            if m.params["prompt_sha256"] != hashlib.sha256(self._prompts[m.member_id].text.encode()).hexdigest():
                raise ValueError(f"{m.member_id} 的提示词与登记的摘要不符")

    def act(self, turn: Turn) -> Reply:
        if turn.member != self._members[turn.member.member_id]:
            raise ValueError("成员配置与登记的不同")
        r = self._gate.predict(self._request(turn))
        if r.status == "replay_missing":
            raise MissingRecord(f"{turn.task.sample_id}/{turn.member.member_id} 第 {turn.round} 轮 {turn.phase}：{r.reason}")
        usage = r.usage
        return Reply(
            turn.digest(), r.status, None if r.status != OK else json.loads(r.payload), turn.opens_at_ns, r.available_at_ns,
            request_id=r.provider_request_id, model_version=r.served_version, tokens_in=usage and usage.input_tokens, tokens_out=usage and usage.output_tokens,
            cost_micro_usd=r.cost_microusd, attempts=r.attempts, detail=r.reason,
        )  # fmt: skip

    def _request(self, turn: Turn) -> GenerationRequest:
        t, m, p = turn.task, turn.member, PARAMS | dict(turn.member.params)
        return GenerationRequest(
            turn.digest(), f"{t.task_id}/{turn.phase}/{turn.digest()}",  # 执行归属与重复序号只在 Turn 的摘要里，须进入请求内容，否则两次执行会共用一条封存记录
            t.sample_id, t.request.environment, t.request.decision_time_ns, turn.opens_at_ns, turn.deadline_ns, ModelRef(m.provider, m.model_id),
            (Message("user", self._parts(turn)),), m.prompt_version, t.snapshot_id, self._gate.policy.digest(),
            system=self._prompts[m.member_id], response_schema=json.dumps(turn.contract(), ensure_ascii=False),
            limits=Limits(int(p["max_output_tokens"]), int(p["timeout_ns"]), int(p["max_attempts"]), max_cost_microusd=int(p["max_cost_microusd"])),
            agent_id=m.member_id, round=turn.round, exploratory=not t.forward,
        )  # fmt: skip

    def _parts(self, turn: Turn) -> tuple[Text, ...]:
        """各段分别标来源。同伴的话受任务与各自提示词影响，第二轮起自己的话也受同伴影响；分不清是谁的，就把全部成员的提示词来源都算上。"""
        t = turn.task
        given = {*t.sources.values()}
        anyone = given | {s for p in self._prompts.values() for s in p.sources}
        mine = anyone if turn.round > 1 else given | {*self._prompts[turn.member.member_id].sources}
        text = render(t.request, t.request.event_ticker, meaning(t.states), phase=turn.phase, round=turn.round, instruction=SAY[turn.phase])
        parts = [Text(text, tuple(sorted(given)), tuple(sorted(t.request.evidence_ids)))]
        if turn.own is not None:
            parts.append(_said({"your_previous_answer": turn.own}, mine, turn.own.evidence_ids))
        for p in turn.peers:
            cited = [e for x in (p.statement, *p.challenges) if x for e in x.evidence_ids]
            parts.append(_said({"peer": p.alias, "statement": p.statement, "challenges_to_you": p.challenges}, {*anyone, AGENT + p.alias}, cited))
        return tuple(parts)


def _said(row: dict, sources: set[str], evidence) -> Text:
    plain = lambda v: dict(v) if isinstance(v, Mapping) else {f.name: getattr(v, f.name) for f in fields(v)}  # noqa: E731
    return Text(json.dumps(row, default=plain, ensure_ascii=False), tuple(sorted(sources)), tuple(dict.fromkeys(evidence)))
