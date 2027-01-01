"""大模型担任成员：把 Council 交来的一次 Turn 变成一次 Gate 调用。

总开关、外发许可、供应商预算、去重与审计都在 Gate；轮次、同伴、核对作答与计票都在 Council。这里只做转换。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import fields

from kqr.agents.types import ANSWER, CHALLENGE, OK, REVISE, Halt, Member, MissingRecord, Reply, Turn
from kqr.llm.gate import Gate
from kqr.llm.policy import AGENT
from kqr.llm.types import GenerationRequest, Limits, Message, ModelRef, RecordFault, Text
from kqr.models.render import meaning, render

PARAMS = {"max_output_tokens": "4096", "timeout_ns": str(60 * 10**9), "max_attempts": "1", "max_cost_microusd": "0"}
CHOICE = "probabilities、choice、abstain 三者恰给其一。evidence_ids 写所依据的证据标识"
SAY = {
    ANSWER: f"独立作答。{CHOICE}",
    CHALLENGE: "对同伴的观点提出质疑，每位至多一条，没有就给空数组",
    REVISE: f"看过同伴的观点与对你的质疑后重新作答，可以维持原答案。{CHOICE}",
}


class LlmAgents:
    """一个对象可担任名单里的任意几位成员，也可每位各用一个。Council 的外发许可可直接用 gate.policy.egress。

    prompts 为各成员的提示词与其来源。影响作答的设定都须写在 Member 里：上限写在 params，提示词写摘要 prompt_sha256，
    提示词的来源写在 sources。因此改动任何一项，Council 的封存记录也随之不同。目前不提供工具。
    """

    def __init__(self, gate: Gate, roster: Sequence[Member], prompts: Mapping[str, Text]):
        self._gate, self._members, self._prompts, self._limits = gate, {m.member_id: m for m in roster}, dict(prompts), {}
        for m in roster:
            prompt = self._prompts[m.member_id]
            if m.tools:
                raise ValueError(f"{m.member_id} 有工具，这里尚不支持")
            if not {"prompt_sha256"} <= set(m.params) <= {"prompt_sha256", *PARAMS}:
                raise ValueError(f"{m.member_id} 的参数须含 prompt_sha256，可选 {sorted(PARAMS)}")
            if m.params["prompt_sha256"] != hashlib.sha256(prompt.text.encode()).hexdigest():
                raise ValueError(f"{m.member_id} 的提示词与登记的摘要不符")
            if m.sources is None or set(m.sources) != set(prompt.sources):
                raise ValueError(f"{m.member_id} 声明的来源与提示词的来源不符")
            self._limits[m.member_id] = limits({k: v for k, v in m.params.items() if k in PARAMS})

    def act(self, turn: Turn) -> Reply:
        if turn.member != self._members[turn.member.member_id]:
            raise ValueError("成员配置与登记的不同")
        try:
            r = self._gate.predict(self._request(turn))
        except RecordFault as e:  # 结果已无法复算，停下整次实验。这一次可能已经发出，照常计次，不重发
            raise Halt(f"{turn.task.sample_id}/{turn.member.member_id} 第 {turn.round} 轮 {turn.phase}：{e}") from e
        if r.status == "replay_missing":
            raise MissingRecord(f"{turn.task.sample_id}/{turn.member.member_id} 第 {turn.round} 轮 {turn.phase}：{r.reason}")
        usage = r.usage
        return Reply(
            turn.digest(), r.status, None if r.status != OK else json.loads(r.payload), turn.opens_at_ns, r.available_at_ns,
            request_id=r.provider_request_id, model_version=r.served_version, tokens_in=usage and usage.input_tokens, tokens_out=usage and usage.output_tokens,
            cost_micro_usd=r.cost_microusd, attempts=r.attempts, detail=r.reason,
        )  # fmt: skip

    def _request(self, turn: Turn) -> GenerationRequest:
        t, m = turn.task, turn.member
        return GenerationRequest(
            turn.digest(), f"{t.task_id}/{turn.phase}/{turn.digest()}",  # 执行归属与重复序号只在 Turn 的摘要里，须进入请求内容，否则两次执行会共用一条封存记录
            t.sample_id, t.request.environment, t.request.decision_time_ns, turn.opens_at_ns, turn.deadline_ns, ModelRef(m.provider, m.model_id),
            (Message("user", self._parts(turn)),), m.prompt_version, t.snapshot_id, self._gate.policy.digest(),
            system=self._prompts[m.member_id], response_schema=json.dumps(turn.contract(), ensure_ascii=False),
            limits=self._limits[m.member_id], agent_id=m.member_id, round=turn.round, exploratory=not t.forward,
        )  # fmt: skip

    def _parts(self, turn: Turn) -> tuple[Text, ...]:
        """各段分别标来源。自己与同伴先前的话分不清受谁影响，就标上 Council 逐跳累计的全部来源。"""
        t, seen = turn.task, set(turn.sources)
        given = {*t.sources.values()}
        if not given | {*turn.member.sources} <= seen:
            raise ValueError("本次内容的来源不完整")
        text = render(t.request, t.request.event_ticker, meaning(t.states), phase=turn.phase, round=turn.round, instruction=SAY[turn.phase])
        parts = [Text(text, tuple(sorted(given)), tuple(sorted(t.request.evidence_ids)))]
        if turn.own is not None:
            parts.append(_said({"your_previous_answer": turn.own}, seen, turn.own.evidence_ids))
        for p in turn.peers:
            cited = [e for x in (p.statement, *p.challenges) if x for e in x.evidence_ids]
            parts.append(_said({"peer": p.alias, "statement": p.statement, "challenges_to_you": p.challenges}, {*seen, AGENT + p.alias}, cited))
        return tuple(parts)


def limits(given: Mapping[str, str]) -> Limits:
    """参数都是十进制非负整数，范围由 Limits 核对。"""
    p = PARAMS | dict(given)
    if bad := sorted(k for k, v in p.items() if not (v.isascii() and v.isdigit())):
        raise ValueError(f"参数 {bad} 须为非负整数")
    return Limits(int(p["max_output_tokens"]), int(p["timeout_ns"]), int(p["max_attempts"]), max_cost_microusd=int(p["max_cost_microusd"]))


def _said(row: dict, sources: set[str], evidence) -> Text:
    plain = lambda v: dict(v) if isinstance(v, Mapping) else {f.name: getattr(v, f.name) for f in fields(v)}  # noqa: E731
    return Text(json.dumps(row, default=plain, ensure_ascii=False), tuple(sorted(sources)), tuple(dict.fromkeys(evidence)))
