"""三家适配器：按官方格式造请求、解释原生响应与多轮工具结果，并归到同一套状态。响应都是手写的合成夹具，不联网。"""

import json
from dataclasses import replace

import pytest

from kqr.llm.adapters import ADAPTERS, anthropic, google, openai
from kqr.llm.client import AdapterGenerator
from kqr.llm.types import GenerationRequest, Limits, Message, ModelRef, Question, Sampling, Text, ToolCall, ToolResult, ToolSpec
from kqr.llm.wire import HttpResponse, Lost, NotSent, TimedOut, retryable

VENDORS = tuple(ADAPTERS)
Q = Question("SYN-1", "收盘不低于门槛", "rule-1", 10_000, ("yes", "no"))
SCHEMA = '{"type":"object","properties":{"n":{"type":"integer","minimum":0},"note":{"type":"string"}},"required":["n"],"additionalProperties":false}'
TOOL = ToolSpec("lookup", "合成查询", SCHEMA)
ANSWER = json.dumps({"probabilities": {"s0": 0.6, "s1": 0.4}, "abstain_reason": None, "evidence_ids": ["E1"], "rationale": "依据"}, ensure_ascii=False)


def request(vendor, **kw):
    base = {
        "request_id": "r1", "task_id": "t", "sample_id": "s", "environment": "test", "decision_time_ns": 100, "issued_at_ns": 100, "deadline_ns": 5000,
        "model": ModelRef(vendor, "m-1"), "messages": (Message("user", (Text("输入", ("syn:a",), ("E1",)),)),), "prompt_version": "p1", "snapshot_id": "snap",
        "permission_digest": "perm", "system": Text("规则", ("syn:prompt",)), "question": Q,
    }  # fmt: skip
    return GenerationRequest(**(base | kw))


def native(vendor, text=None, calls=(), stop=None, **extra):
    """某家供应商一轮完整的原生响应。"""
    if vendor == "anthropic":
        content = [{"type": "thinking", "thinking": "", "signature": "SECRET"}]
        content += [{"type": "text", "text": text}] if text is not None else []
        content += [{"type": "tool_use", "id": i, "name": n, "input": a} for i, n, a in calls]
        usage = {"input_tokens": 10, "cache_read_input_tokens": 3, "cache_creation_input_tokens": 2, "output_tokens": 7}
        return {"id": "msg_1", "type": "message", "role": "assistant", "model": "m-1", "content": content, "stop_reason": stop or ("tool_use" if calls else "end_turn"), "usage": usage} | extra
    if vendor == "openai":
        output = [{"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "SECRET"}]
        output += [{"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": text, "annotations": []}]}] if text is not None else []
        output += [{"type": "function_call", "id": "fc_" + i, "call_id": i, "name": n, "arguments": json.dumps(a), "status": "completed"} for i, n, a in calls]
        usage = {"input_tokens": 15, "input_tokens_details": {"cached_tokens": 3}, "output_tokens": 7, "output_tokens_details": {"reasoning_tokens": 4}}
        return {"id": "resp_1", "object": "response", "status": stop or "completed", "error": None, "incomplete_details": None, "model": "m-1", "output": output, "usage": usage} | extra
    steps = [{"type": "thought", "signature": "SECRET"}]
    steps += [{"type": "model_output", "content": [{"type": "text", "text": text}]}] if text is not None else []
    steps += [{"type": "function_call", "id": i, "name": n, "arguments": a} for i, n, a in calls]
    usage = {"total_input_tokens": 14, "total_tool_use_tokens": 1, "total_cached_tokens": 3, "total_output_tokens": 3, "total_thought_tokens": 4}
    return {"id": "int_1", "status": stop or ("requires_action" if calls else "completed"), "model": "m-1", "steps": steps, "usage": usage} | extra


class Wire:
    def __init__(self, *replies, took=50):
        self.replies, self.took, self.sent, self.now = list(replies), took, [], 100

    def __call__(self):
        return self.now

    def send(self, http, timeout_ns):
        self.sent.append((http, timeout_ns))
        self.now += self.took
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, HttpResponse) else HttpResponse(200, {"request-id": "req_1", "x-request-id": "req_1"}, json.dumps(reply))


def generator(vendor, wire, **kw):
    return AdapterGenerator(wire, wire, {vendor: {"m-1": kw.get("row", ADAPTERS[vendor].CAPABILITIES)}})


def run(vendor, *replies, took=50, **kw):
    wire = Wire(*replies, took=took)
    return generator(vendor, wire).generate(request(vendor, **kw)), wire


def body(vendor, **kw):
    return json.loads(ADAPTERS[vendor].build(request(vendor, **kw)).body)


# ---- 请求


def test_endpoints_and_fixed_headers():
    sent = {v: ADAPTERS[v].build(request(v)) for v in VENDORS}
    assert {v: h.url for v, h in sent.items()} == {
        "anthropic": "https://api.anthropic.com/v1/messages",
        "openai": "https://api.openai.com/v1/responses",
        "google": "https://generativelanguage.googleapis.com/v1beta/interactions",
    }
    assert dict(sent["anthropic"].headers)["anthropic-version"] == "2026-10-21"


@pytest.mark.parametrize("vendor", VENDORS)
def test_requests_carry_no_credentials(vendor):
    headers = {k.lower() for k, _ in ADAPTERS[vendor].build(request(vendor)).headers}
    assert not headers & {"x-api-key", "authorization", "x-goog-api-key"}
    assert ADAPTERS[vendor].AUTH[0].lower() in {"x-api-key", "authorization", "x-goog-api-key"}


def test_anthropic_request():
    b = body("anthropic", tools=(TOOL,), sampling=Sampling(effort="low"))
    assert (b["model"], b["max_tokens"], b["system"]) == ("m-1", 4096, "规则")
    assert b["messages"] == [{"role": "user", "content": [{"type": "text", "text": "输入"}]}]
    assert b["output_config"]["effort"] == "low" and b["output_config"]["format"]["type"] == "json_schema"
    assert b["tools"][0]["strict"] is True and "minimum" not in json.dumps(b["tools"]) and b["tool_choice"] == {"type": "auto"}
    assert not {"temperature", "top_p", "top_k", "thinking", "fallbacks"} & set(b)


def test_openai_request():
    b = body("openai", tools=(TOOL,), sampling=Sampling(temperature=0.0, effort="low"))
    assert (b["model"], b["max_output_tokens"], b["instructions"], b["store"]) == ("m-1", 4096, "规则", False)
    assert b["input"] == [{"role": "user", "content": [{"type": "input_text", "text": "输入"}]}]
    assert b["text"]["format"]["type"] == "json_schema" and b["text"]["format"]["strict"] is True
    assert b["tools"][0]["type"] == "function" and b["tools"][0]["parameters"]["required"] == ["n", "note"]
    assert b["temperature"] == 0.0 and b["reasoning"] == {"effort": "low"} and "top_p" not in b


def test_google_request():
    b = body("google", tools=(TOOL,), sampling=Sampling(seed=7, effort="low"))
    assert (b["model"], b["system_instruction"], b["store"]) == ("m-1", "规则", False)
    assert b["input"] == [{"type": "user_input", "content": [{"type": "text", "text": "输入"}]}]
    assert b["generation_config"] == {"max_output_tokens": 4096, "seed": 7, "thinking_level": "low", "tool_choice": "auto"}
    assert b["response_format"]["mime_type"] == "application/json" and b["tools"][0]["type"] == "function"


@pytest.mark.parametrize("vendor", VENDORS)
def test_without_tools_or_schema_neither_is_mentioned(vendor):
    text = ADAPTERS[vendor].build(request(vendor, question=None)).body
    assert "tool" not in text and "schema" not in text


# ---- 响应


@pytest.mark.parametrize("vendor", VENDORS)
def test_prediction(vendor):
    r, wire = run(vendor, native(vendor, ANSWER))
    assert (r.status, r.forecast.probabilities, r.sources, r.available_at_ns) == ("ok", (0.6, 0.4), ("syn:a", "syn:prompt"), 150)
    assert (r.usage.input_tokens, r.usage.output_tokens, r.usage.cached_input_tokens) == (15, 7, 3)
    assert r.provider_request_id and r.cost_microusd is None and r.served_version is None
    assert len(wire.sent) == 1 and "SECRET" not in json.dumps(r.record()) + repr(r)


@pytest.mark.parametrize("vendor", VENDORS)
def test_served_version_is_known_only_when_reported_or_pinned(vendor):
    assert run(vendor, native(vendor, ANSWER, model="m-1-20260901"))[0].served_version == "m-1-20260901"
    assert run(vendor, native(vendor, ANSWER), model=ModelRef(vendor, "m-1", pinned=True))[0].served_version == "m-1"


@pytest.mark.parametrize("vendor", VENDORS)
def test_two_turn_tool_loop_returns_native_output_unchanged(vendor):
    calls = [("c1", "lookup", {"n": 1, "note": None}), ("c2", "lookup", {"n": 2, "note": None})]
    first = native(vendor, None, calls)
    r, _ = run(vendor, first, tools=(TOOL,))
    assert r.status == "tool_calls" and [(c.call_id, c.name, json.loads(c.arguments)["n"]) for c in r.tool_calls] == [("c1", "lookup", 1), ("c2", "lookup", 2)]
    results = (ToolResult("c1", "lookup", "甲", ("syn:b",), ("E2",)), ToolResult("c2", "lookup", "无数据", ("syn:b",), is_error=True))
    turns = (*request(vendor).messages, Message("assistant", r.tool_calls, r.native), Message("tool", results))
    b = body(vendor, tools=(TOOL,), messages=turns)
    if vendor == "anthropic":
        assert b["messages"][1] == {"role": "assistant", "content": first["content"]}
        blocks = b["messages"][2]["content"]
        assert b["messages"][2]["role"] == "user" and [(x["type"], x["tool_use_id"], x["content"], x.get("is_error", False)) for x in blocks] == [("tool_result", "c1", "甲", False), ("tool_result", "c2", "无数据", True)]
    elif vendor == "openai":
        assert b["input"][1:4] == first["output"]
        assert [(x["type"], x["call_id"]) for x in b["input"][4:]] == [("function_call_output", "c1"), ("function_call_output", "c2")]
        assert "甲" in b["input"][4]["output"] and "error" in b["input"][5]["output"]
    else:
        assert b["input"][1:4] == first["steps"]
        assert [(x["type"], x["call_id"], x["name"], x["is_error"]) for x in b["input"][4:]] == [("function_result", "c1", "lookup", False), ("function_result", "c2", "lookup", True)]


@pytest.mark.parametrize("vendor", VENDORS)
def test_another_vendors_native_output_is_never_forwarded(vendor):
    other = next(v for v in VENDORS if v != vendor)
    r, _ = run(other, native(other, None, [("c1", "lookup", {"n": 1})]), tools=(TOOL,))
    turns = (*request(vendor).messages, Message("assistant", (Text("先查", ("syn:a",)), *r.tool_calls), r.native), Message("tool", (ToolResult("c1", "lookup", "甲", ("syn:b",)),)))
    text = ADAPTERS[vendor].build(request(vendor, messages=turns, tools=(TOOL,))).body
    assert "SECRET" not in text and "先查" in text and "c1" in text


STOPS = [
    ("anthropic", {"stop": "max_tokens"}, "truncated"), ("anthropic", {"stop": "model_context_window_exceeded"}, "truncated"),
    ("anthropic", {"stop": "refusal", "stop_details": {"type": "refusal", "category": "cyber"}}, "refused"),
    ("anthropic", {"stop": "schema_enforcement_failed"}, "malformed"), ("anthropic", {"stop": "pause_turn"}, "malformed"), ("anthropic", {"stop": "brand_new"}, "malformed"),
    ("openai", {"stop": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}, "truncated"),
    ("openai", {"stop": "incomplete", "incomplete_details": {"reason": "content_filter"}}, "refused"),
    ("openai", {"stop": "failed", "error": {"code": "server_error", "message": "x"}}, "provider_error"),
    ("openai", {"stop": "failed", "error": {"code": "rate_limit_exceeded", "message": "x"}}, "rate_limited"),
    ("openai", {"stop": "in_progress"}, "malformed"),
    ("google", {"stop": "incomplete"}, "truncated"), ("google", {"stop": "budget_exceeded"}, "truncated"),
    ("google", {"stop": "failed", "errors": [{"code": "safety", "message": "x"}]}, "refused"),
    ("google", {"stop": "failed", "errors": [{"code": "malformed_function_call", "message": "x"}]}, "malformed"),
    ("google", {"stop": "cancelled"}, "provider_error"), ("google", {"stop": "requires_continuation"}, "malformed"),
]  # fmt: skip


@pytest.mark.parametrize("vendor, change, status", STOPS)
def test_abnormal_stops_never_yield_a_prediction(vendor, change, status):
    """即便正文恰好是合规的预测，只要停止原因不正常就不采用；用量照记。"""
    r, _ = run(vendor, native(vendor, ANSWER, **change))
    assert (r.status, r.forecast, r.usage.output_tokens) == (status, None, 7) and r.reason


def test_google_missing_thought_count_is_not_taken_as_zero():
    reply = native("google", ANSWER)
    del reply["usage"]["total_thought_tokens"]
    assert run("google", reply)[0].usage.output_tokens is None
    reply["usage"]["total_tokens"] = 22
    assert run("google", reply)[0].usage.output_tokens == 7


def test_openai_refusal_part_and_commentary():
    refusal = native("openai", "x")
    refusal["output"][1]["content"] = [{"type": "refusal", "refusal": "不能回答"}]
    assert run("openai", refusal)[0].status == "refused"
    both = native("openai", ANSWER)
    both["output"].insert(1, {"type": "message", "role": "assistant", "phase": "commentary", "content": [{"type": "output_text", "text": "我先看看"}]})
    assert run("openai", both)[0].status == "ok"


HTTP = [
    ("anthropic", 429, {"type": "error", "error": {"type": "rate_limit_error", "message": "x"}}, "rate_limited", None),
    ("anthropic", 529, {"type": "error", "error": {"type": "overloaded_error", "message": "x"}}, "provider_error", "overloaded"),
    ("anthropic", 500, {"type": "error", "error": {"type": "api_error", "message": "x"}}, "provider_error", "server_error"),
    ("anthropic", 504, {"type": "error", "error": {"type": "timeout_error", "message": "x"}}, "outcome_unknown", None),
    ("anthropic", 402, {"type": "error", "error": {"type": "billing_error", "message": "x"}}, "provider_error", "billing_error"),
    ("anthropic", 400, {"type": "error", "error": {"type": "invalid_request_error", "message": "x"}}, "provider_error", "invalid_request_error"),
    ("openai", 429, {"error": {"code": "rate_limit_exceeded", "type": "requests", "message": "x"}}, "rate_limited", None),
    ("openai", 429, {"error": {"code": "insufficient_quota", "type": "insufficient_quota", "message": "x"}}, "provider_error", "insufficient_quota"),
    ("openai", 429, {"error": {"code": "project_spend_limit_exceeded", "message": "x"}}, "provider_error", "project_spend_limit_exceeded"),
    ("openai", 503, {"error": {"code": "server_is_overloaded", "message": "x"}}, "provider_error", "overloaded"),
    ("openai", 401, {"error": {"code": "invalid_api_key", "message": "x"}}, "provider_error", "invalid_api_key"),
    ("google", 429, {"error": {"code": "rate_limit_exceeded", "message": "x"}}, "rate_limited", None),
    ("google", 429, {"error": {"code": "quota_exceeded", "message": "x"}}, "provider_error", "quota_exceeded"),
    ("google", 400, {"error": {"code": "prohibited_content", "message": "x"}}, "refused", "prohibited_content"),
    ("google", 500, {"error": {"code": "api_error", "message": "x"}}, "provider_error", "server_error"),
    ("google", 503, {"error": {"code": "service_unavailable", "message": "x"}}, "provider_error", "overloaded"),
    ("google", 504, {"error": {"code": "deadline_exceeded", "message": "x"}}, "outcome_unknown", None),
]  # fmt: skip


@pytest.mark.parametrize("vendor, code, error, status, reason", HTTP)
def test_http_errors_share_one_meaning(vendor, code, error, status, reason):
    r, _ = run(vendor, HttpResponse(code, {"retry-after": "2"}, json.dumps(error)))
    assert r.status == status and (reason is None or r.reason == reason) and r.usage is None and r.cost_microusd is None
    assert retryable(r) == (status == "rate_limited" or r.reason in ("overloaded", "server_error"))
    assert r.retry_after_ns == (2 * 10**9 if retryable(r) else None)


@pytest.mark.parametrize("code, details, headers", [(429, {"error_code": "enforced_spend_limit_reached"}, {}), (500, None, {"x-should-retry": "false"}), (429, None, {"x-should-retry": "false"})])
def test_anthropic_errors_marked_final_are_not_retryable(code, details, headers):
    error = {"type": "error", "error": {"type": "rate_limit_error" if code == 429 else "api_error", "message": "x", "details": details}}
    r, _ = run("anthropic", HttpResponse(code, {"retry-after": "2"} | headers, json.dumps(error)))
    assert not retryable(r) and r.status == "provider_error" and r.retry_after_ns is None


@pytest.mark.parametrize("vendor", VENDORS)
@pytest.mark.parametrize("code, text, status", [(200, "不是 JSON", "malformed"), (200, "[]", "malformed"), (200, "{}", "malformed"), (502, "<html>", "provider_error"), (302, "", "provider_error"), (429, "", "rate_limited")])
def test_garbage_bodies_are_contained(vendor, code, text, status):
    assert run(vendor, HttpResponse(code, {}, text))[0].status == status


@pytest.mark.parametrize("vendor", VENDORS)
@pytest.mark.parametrize("error, status, reason", [(NotSent("x"), "provider_error", "connect_failed"), (TimedOut("x"), "timeout", "timeout"), (Lost("x"), "outcome_unknown", "connection_lost")])
def test_transport_failures_tell_sent_from_not_sent(vendor, error, status, reason):
    r, _ = run(vendor, error)
    assert (r.status, r.reason, r.cost_microusd, retryable(r)) == (status, reason, None, isinstance(error, NotSent))


@pytest.mark.parametrize("vendor", VENDORS)
def test_bad_output_is_malformed_not_repaired(vendor):
    for text in ("好的，" + ANSWER, ANSWER.replace("0.6", "0.7"), "", "```json\n" + ANSWER + "\n```"):
        assert run(vendor, native(vendor, text))[0].status == "malformed"
    assert run(vendor, native(vendor, None))[0].status == "malformed"


@pytest.mark.parametrize("vendor", VENDORS)
def test_uninvited_or_contradictory_tool_calls_are_malformed(vendor):
    call = [("c1", "lookup", {"n": 1})]
    assert run(vendor, native(vendor, None, call))[0].status == "malformed"  # 本次没有给任何工具
    assert run(vendor, native(vendor, None, call * 2), tools=(TOOL,))[0].status == "malformed"  # 标识重复
    for stop in {"anthropic": ("end_turn",), "openai": (), "google": ("completed",)}[vendor]:
        assert run(vendor, native(vendor, None, call, stop=stop), tools=(TOOL,))[0].status == "malformed"


@pytest.mark.parametrize("vendor", VENDORS)
def test_evidence_must_exist_in_the_request(vendor):
    for cited in ('["E9"]', "[]"):
        assert run(vendor, native(vendor, ANSWER.replace('["E1"]', cited)))[0].status == "no_evidence"
    assert run(vendor, native(vendor, ANSWER.replace('["E1"]', "[]")), require_evidence=False)[0].status == "ok"
    assert run(vendor, native(vendor, ANSWER.replace('["E1"]', '["E9"]')), require_evidence=False)[0].status == "no_evidence"


@pytest.mark.parametrize("vendor", VENDORS)
def test_abstention_text_and_schema_outputs(vendor):
    abstain = json.dumps({"probabilities": None, "abstain_reason": "证据不足", "evidence_ids": [], "rationale": ""})
    assert run(vendor, native(vendor, abstain))[0].status == "abstained"
    assert run(vendor, native(vendor, "你好"), question=None)[0].text == "你好"
    r, _ = run(vendor, native(vendor, '{"n":3,"note":null}'), question=None, response_schema=SCHEMA)
    assert json.loads(r.payload) == {"n": 3}
    assert run(vendor, native(vendor, '{"n":-1,"note":null}'), question=None, response_schema=SCHEMA)[0].status == "malformed"


# ---- 发送之前


@pytest.mark.parametrize("vendor, sampling", [("anthropic", Sampling(temperature=0.0)), ("anthropic", Sampling(seed=1)), ("openai", Sampling(seed=1)), ("google", Sampling(top_p=0.5))])
def test_missing_capability_is_refused_before_sending(vendor, sampling):
    r, wire = run(vendor, sampling=sampling)
    assert r.status == "unsupported" and sampling.requested[0] in r.reason and wire.sent == []


@pytest.mark.parametrize("vendor", VENDORS)
def test_unlisted_models_and_limits_are_refused_before_sending(vendor):
    for kw in ({"model": ModelRef(vendor, "m-2")}, {"model": ModelRef(vendor, "m-1", "专用部署")}, {"model": ModelRef("fixture", "m-1")}):
        r, wire = run(vendor, **kw)
        assert r.status == "unsupported" and wire.sent == []
    row = replace(ADAPTERS[vendor].CAPABILITIES, structured_output=False)
    wire = Wire()
    assert "structured_output" in generator(vendor, wire, row=row).generate(request(vendor)).reason and wire.sent == []


def test_openai_minimum_output_is_not_silently_raised():
    r, wire = run("openai", limits=Limits(max_output_tokens=8))
    assert r.status == "unsupported" and wire.sent == []


# ---- 时间


@pytest.mark.parametrize("vendor", VENDORS)
def test_late_answers_do_not_count_and_waiting_stops_at_the_deadline(vendor):
    r, wire = run(vendor, native(vendor, ANSWER), took=4901)
    assert (r.status, r.forecast, r.usage.input_tokens, wire.sent[0][1]) == ("late", None, 15, 4900)
    expired = Wire()
    expired.now = 5000
    assert generator(vendor, expired).generate(request(vendor)).status == "denied" and expired.sent == []


def test_backfill_uses_real_elapsed_time_on_the_historical_clock():
    wire = Wire(native("anthropic", ANSWER))
    wire.now = 10**18
    r = generator("anthropic", wire).generate(request("anthropic", exploratory=True))
    assert (r.status, r.exploratory, r.available_at_ns, wire.sent[0][1]) == ("ok", True, 150, 4900)


def test_rows_cite_official_docs():
    for module, host in ((anthropic, "platform.claude.com"), (openai, "developers.openai.com"), (google, "ai.google.dev")):
        assert module.CAPABILITIES.checked_on == "2027-01-01" and all(host in d for d in module.CAPABILITIES.docs)


def test_tool_call_without_native_is_rebuilt_from_parts():
    turns = (*request("google").messages, Message("assistant", (ToolCall("c1", "lookup", '{"n":1}'),)), Message("tool", (ToolResult("c1", "lookup", "甲", ("syn:b",)),)))
    assert body("google", messages=turns, tools=(TOOL,))["input"][1] == {"type": "function_call", "id": "c1", "name": "lookup", "arguments": {"n": 1}}
