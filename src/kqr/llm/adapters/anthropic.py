"""Anthropic Messages。该版本起 temperature、top_p、top_k 一律报错，所以能力表不列。"""

from collections.abc import Mapping

from kqr.llm.contract import output_schema, parse_json, portable
from kqr.llm.types import Capabilities, GenerationRequest, Native, Text, ToolCall, Usage
from kqr.llm.wire import Errors, HttpRequest, HttpResponse, Reply, dumps, tokens, total

AUTH = ("x-api-key", "{key}")
CAPABILITIES = Capabilities(
    "anthropic", structured_output=True, tool_rounds=True, sampling=("effort",), usage=True, checked_on="2027-01-01",
    docs=("https://platform.claude.com/docs/en/api/messages/create", "https://platform.claude.com/docs/en/build-with-claude/structured-outputs", "https://platform.claude.com/docs/en/api/errors"),
)  # fmt: skip
ERRORS = Errors(rate_limited=frozenset({"rate_limit_error", "ramp_limit_exceeded", "schema_compilation_rate_limit_exceeded"}))
STOPS = {"max_tokens": "truncated", "model_context_window_exceeded": "truncated", "refusal": "refused"}


def _blocks(message) -> list:
    if message.native and message.native.provider == "anthropic":
        return parse_json(message.native.payload)
    out = []
    for p in message.parts:
        if isinstance(p, Text):
            out.append({"type": "text", "text": p.text})
        elif isinstance(p, ToolCall):
            out.append({"type": "tool_use", "id": p.call_id, "name": p.name, "input": parse_json(p.arguments)})
        else:
            out.append({"type": "tool_result", "tool_use_id": p.call_id, "content": p.content, "is_error": p.is_error})
    return out


def build(request: GenerationRequest) -> HttpRequest:
    schema = output_schema(request)
    output = {"effort": request.sampling.effort} if request.sampling.effort else {}
    if schema:
        output["format"] = {"type": "json_schema", "schema": portable(schema)}
    body = {"model": request.model.model_id, "max_tokens": request.limits.max_output_tokens}
    if request.system:
        body["system"] = request.system.text
    body["messages"] = [{"role": "assistant" if m.role == "assistant" else "user", "content": _blocks(m)} for m in request.messages]
    if output:
        body["output_config"] = output
    if request.tools:
        body["tools"] = [{"name": t.name, "description": t.description, "input_schema": portable(parse_json(t.parameters)), "strict": True} for t in request.tools]
        body["tool_choice"] = {"type": "auto"}
    return HttpRequest("https://api.anthropic.com/v1/messages", (("content-type", "application/json"), ("anthropic-version", "2026-10-21")), dumps(body))


def parse(body: Mapping) -> Reply:
    stop, content, u = body["stop_reason"], body["content"], body.get("usage")
    cached = tokens(u, "cache_read_input_tokens")
    usage = Usage(total(tokens(u, "input_tokens"), cached, tokens(u, "cache_creation_input_tokens")), tokens(u, "output_tokens"), cached)
    known = {"model": body.get("model"), "request_id": body.get("id"), "usage": usage}
    calls = tuple(ToolCall(b["id"], b["name"], dumps(b["input"])) for b in content if b["type"] == "tool_use")
    if stop in STOPS:
        return Reply(STOPS[stop], (body.get("stop_details") or {}).get("category") or stop, **known)
    if stop not in ("end_turn", "stop_sequence", "tool_use") or (stop == "tool_use") != bool(calls):
        return Reply("malformed", f"stop_{stop}", **known)
    text = "".join(b["text"] for b in content if b["type"] == "text")
    return Reply(text=text or None, calls=calls, native=Native("anthropic", dumps(content)), **known)


def error(response: HttpResponse, body: Mapping) -> tuple[str, str]:
    e = body.get("error") if isinstance(body.get("error"), dict) else {}
    detail = e.get("details") if isinstance(e.get("details"), dict) else {}
    return ERRORS.read(detail.get("error_code") or e.get("type"), response.status, final=response.headers.get("x-should-retry") == "false")
