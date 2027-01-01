"""Google Gemini Interactions（2026 年 6 月起官方推荐，generateContent 已标为旧版）。temperature、top_p 已弃用，能力表不列。"""

from collections.abc import Mapping

from kqr.llm.contract import output_schema, parse_json, portable
from kqr.llm.types import Capabilities, GenerationRequest, Native, Text, ToolCall, Usage
from kqr.llm.wire import Errors, HttpRequest, HttpResponse, Reply, dumps, tokens, total

AUTH = ("x-goog-api-key", "{key}")
CAPABILITIES = Capabilities(
    "google", structured_output=True, tool_rounds=True, sampling=("seed", "effort"), usage=True, checked_on="2027-01-01",
    docs=("https://ai.google.dev/api-reference/interactions", "https://ai.google.dev/gemini-api/docs/api-errors"),
)  # fmt: skip
ERRORS = Errors(
    rate_limited=frozenset({"rate_limit_exceeded", "too_many_requests"}),
    refused=frozenset({"safety", "recitation", "language", "prohibited_content", "spii", "blocklist", "content_blocked"}),
    malformed=frozenset({"malformed_function_call", "malformed_tool_call", "unexpected_tool_call", "too_many_tool_calls", "missing_thought_signature"}),
)


def _steps(message) -> list:
    if message.native and message.native.provider == "google":
        return parse_json(message.native.payload)
    out = []
    for p in message.parts:
        if isinstance(p, Text):
            out.append({"type": "model_output" if message.role == "assistant" else "user_input", "content": [{"type": "text", "text": p.text}]})
        elif isinstance(p, ToolCall):
            out.append({"type": "function_call", "id": p.call_id, "name": p.name, "arguments": parse_json(p.arguments)})
        else:
            out.append({"type": "function_result", "call_id": p.call_id, "name": p.name, "result": [{"type": "text", "text": p.content}], "is_error": p.is_error})
    return out


def build(request: GenerationRequest) -> HttpRequest:
    schema = output_schema(request)
    s = request.sampling
    config = {"max_output_tokens": request.limits.max_output_tokens} | {k: v for k, v in (("seed", s.seed), ("thinking_level", s.effort)) if v is not None}
    body = {"model": request.model.model_id, "store": False}
    if request.system:
        body["system_instruction"] = request.system.text
    body["input"] = [i for m in request.messages for i in _steps(m)]
    if request.tools:
        body["tools"] = [{"type": "function", "name": t.name, "description": t.description, "parameters": portable(parse_json(t.parameters))} for t in request.tools]
        config["tool_choice"] = "auto"
    body["generation_config"] = config
    if schema:
        body["response_format"] = {"type": "text", "mime_type": "application/json", "schema": portable(schema)}
    return HttpRequest("https://generativelanguage.googleapis.com/v1beta/interactions", (("content-type", "application/json"),), dumps(body))


def parse(body: Mapping) -> Reply:
    status, u = body["status"], body.get("usage")
    given, thoughts, everything = total(tokens(u, "total_input_tokens"), tokens(u, "total_tool_use_tokens") or 0), tokens(u, "total_thought_tokens"), tokens(u, "total_tokens")
    # 输出数不含思考。缺思考数时由总数反推，再缺就是未知
    written = total(tokens(u, "total_output_tokens"), thoughts) if thoughts is not None or None in (given, everything) else everything - given
    usage = Usage(given, written, tokens(u, "total_cached_tokens"), thoughts)
    known = {"model": body.get("model"), "request_id": body.get("id"), "usage": usage}
    if status in ("failed", "cancelled"):
        return Reply(*ERRORS.read(next((e.get("code") for e in body.get("errors") or ()), status)), **known)
    if status in ("incomplete", "budget_exceeded"):
        return Reply("truncated", status, **known)
    steps = [s for s in body["steps"] if s["type"] not in ("user_input", "function_result")]  # 只留模型产出的
    calls = tuple(ToolCall(s["id"], s["name"], dumps(s["arguments"])) for s in steps if s["type"] == "function_call")
    if status not in ("completed", "requires_action") or (status == "requires_action") != bool(calls):
        return Reply("malformed", f"status_{status}", **known)
    text = "".join(c["text"] for s in steps if s["type"] == "model_output" for c in s.get("content", ()) if c["type"] == "text")
    return Reply(text=text or None, calls=calls, native=Native("google", dumps(steps)), **known)


def error(response: HttpResponse, body: Mapping) -> tuple[str, str]:
    e = body.get("error") if isinstance(body.get("error"), dict) else {}
    return ERRORS.read(e.get("code"), response.status)
