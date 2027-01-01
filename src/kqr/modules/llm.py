"""大模型 → 模块。概率与类别是两个模块，输出类型在构造时定下。

调用一律经过 Gate：总开关、外发许可、供应商预算、去重与审计都在那里。模块层的预留作为本次预测的上限一并传入，
两级预算都须通过。结果的时刻、过期与上级预算仍由宿主判定。
"""

from __future__ import annotations

import json
from collections.abc import Mapping

from kqr.llm.gate import Gate
from kqr.llm.policy import AGENT
from kqr.llm.types import GenerationRequest, GenerationResult, Limits, Message, ModelRef, Question, Text
from kqr.models.interface import PredictionRequest
from kqr.modules.types import Amount, Choice, Context, Distribution, Frozen, Halt, ModuleSpec, Port, Received, Result, Subject, _need, digest

VERSION = "1"
REQUIRED = {"provider", "model_id", "prompt", "prompt_version", "prompt_source", "output"}
OPTIONAL = {"max_output_tokens": "4096", "timeout_ns": str(60 * 10**9), "max_attempts": "1"}


class LlmModule:
    """gate 须由同一实验的全部模块共用，供应商预算才是一份。本模块不提供工具。提示词的来源须列在输入信封的来源里。

    frozen 由宿主给出：提示、模型版本与参数定下来的时刻及依据。未给出或晚于决策的，输出只能用于探索。
    """

    reusable = False  # 每次运行都经过 Gate：封存文件、节点与在线准入都不在缓存键里，跨运行命中会绕过它们

    def __init__(self, gate: Gate, params: Mapping[str, str], frozen: Frozen | None = None):
        _need(REQUIRED <= set(params) <= REQUIRED | set(OPTIONAL), f"参数须为 {sorted(REQUIRED)}，可选 {sorted(OPTIONAL)}")
        _need(params["output"] in ("distribution", "choice"), "输出只能是 distribution 或 choice")
        self._gate, self._params = gate, OPTIONAL | dict(params)
        rules = digest([gate.policy.digest(), gate.policy.mode, gate.policy.llm_enabled])  # 权限或执行方式不同，结果不得互相复用
        self.spec = ModuleSpec("llm", VERSION, params, (Port("request", "features"),), params["output"], capabilities=("external",), provider=params["provider"], artifact_sha256=rules, frozen=frozen)

    def run(self, inputs: Mapping[str, tuple[Received, ...]], ctx: Context) -> Result:
        p, subject = self._params, ctx.subject
        given = [r.envelope for rows in inputs.values() for r in rows]
        if not all(any(not s.startswith(AGENT) for s in e.sources) for e in given):
            return Result.failed("denied:input_without_source")
        features = inputs["request"][0].envelope.payload
        sources = tuple(sorted({s for e in given for s in e.sources}))
        if p["prompt_source"] not in sources:  # 模块不能自报来源，只有写进输入，下游才会继承
            return Result.failed("denied:prompt_source_not_in_inputs")
        vote = p["output"] == "choice"
        question = Question(subject.event_ticker, _meaning(subject), subject.rules_sha256, min(m.close_time_ns for m in features.markets), tuple(s.name for s in subject.states))
        ask = Text(_render(features, question), sources, tuple(sorted(features.evidence_ids)))
        result = self._gate.predict(GenerationRequest(
            f"{ctx.run_id}/{ctx.node}/{subject.sha256}", ctx.node, subject.sample_id, subject.environment, subject.decision_time_ns, ctx.started_at_ns, ctx.deadline_ns,
            ModelRef(p["provider"], p["model_id"]), (Message("user", (ask,)),), p["prompt_version"], ctx.snapshot_id, self._gate.policy.digest(),
            system=Text(p["prompt"], (p["prompt_source"],)), question=None if vote else question, response_schema=_ballot(question) if vote else None,
            limits=Limits(int(p["max_output_tokens"]), int(p["timeout_ns"]), int(p["max_attempts"]), max_cost_microusd=ctx.limits.cost_micro_usd,
                          max_requests=ctx.limits.calls, max_tokens=ctx.limits.tokens),
            exploratory=ctx.mode == "offline",
        ))  # fmt: skip
        if result.status == "replay_missing":
            raise Halt(f"{ctx.node} 没有封存记录：{result.reason}")
        known = {"used": _used(result), "elapsed_ns": max(0, result.available_at_ns - ctx.started_at_ns)}
        if result.status not in ("ok", "abstained"):
            return Result.failed(f"{result.status}:{result.reason}", **known)
        return _read_vote(result, subject, ask.evidence_ids, known) if vote else _read_forecast(result, subject, known)


def _used(r: GenerationResult) -> Amount | None:
    return None if r.usage is None or r.usage.total is None or r.cost_microusd is None else Amount(r.attempts, r.usage.total, r.cost_microusd)


def _read_forecast(result: GenerationResult, subject: Subject, known: dict) -> Result:
    f = result.forecast
    if f.abstain_reason:
        return Result.abstain(f.abstain_reason, evidence_ids=f.evidence_ids, **known)
    p = dict(zip((s.name for s in subject.states), f.probabilities, strict=True))
    return Result.ok(Distribution(subject.table_sha256, p), evidence_ids=f.evidence_ids, **known)


def _read_vote(result: GenerationResult, subject: Subject, visible: tuple[str, ...], known: dict) -> Result:
    row = json.loads(result.payload)
    choice, reason, cited = row["choice"], row["abstain_reason"], tuple(dict.fromkeys(row["evidence_ids"]))
    if (choice is None) == (reason is None):
        return Result.failed("malformed:contract_violation", **known)
    if not set(cited) <= set(visible) or (choice and not cited):
        return Result.failed("no_evidence:cited_unknown_evidence" if cited else "no_evidence:cited_nothing", **known)
    if reason:
        return Result.abstain(reason, evidence_ids=cited, **known)
    return Result.ok(Choice(subject.table_sha256, choice, {choice: 1}, 1), evidence_ids=cited, **known)


def _ballot(question: Question) -> str:
    text = {"type": "string", "minLength": 1, "maxLength": 1000}
    fields = {
        "choice": {"anyOf": [{"type": "string", "enum": list(question.states)}, {"type": "null"}], "description": "最可能的状态。弃权时为 null"},
        "abstain_reason": {"anyOf": [text, {"type": "null"}], "description": "弃权原因。给出状态时为 null"},
        "evidence_ids": {"type": "array", "items": {"type": "string"}, "description": "所依据的证据标识"},
        "rationale": {"type": "string", "maxLength": 1000, "description": "简短、可核查的结论依据，不要写推理过程"},
    }
    return json.dumps({"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}, ensure_ascii=False)


def _meaning(subject: Subject) -> str:
    return "；".join(f"{s.name}：" + ("异常结算" if s.abnormal else f"结算为 YES 的市场 {list(s.yes_markets)}") for s in subject.states)


def _render(features: PredictionRequest, question: Question) -> str:
    """只写决策时可见的内容。缺失照写原因，不补值。"""
    rows = [{"name": f.name, "evidence_ids": f.evidence_ids} | ({"missing": f.reason} if f.value is None else {"value": f.value}) for f in features.features]
    terms = [{"market": m.ticker, "strike_type": m.strike_type, "floor": m.floor_strike_raw, "cap": m.cap_strike_raw, "unit": m.strike_unit, "evidence_id": m.evidence_id} for m in features.markets]
    return json.dumps({"event": question.event, "states": question.direction, "markets": terms, "features": rows, "decision_time_ns": features.decision_time_ns}, ensure_ascii=False)
