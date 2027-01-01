"""OpenAI Responses。store=false，加密推理随输出项返回，工具循环内原样带回。

temperature 与 top_p 是接口参数，但推理模型可能拒收，登记具体模型时应从能力中去掉。
"""

from collections.abc import Mapping

from kqr.llm.contract import output_schema, parse_json, portable
from kqr.llm.types import Capabilities, GenerationRequest, Native, Text, ToolCall, Usage
from kqr.llm.wire import Errors, HttpRequest, HttpResponse, Reply, Unsupported, dumps, tokens

AUTH = ("authorization", "Bearer {key}")
CAPABILITIES = Capabilities(
    "openai", structured_output=True, tool_rounds=True, sampling=("temperature", "top_p", "effort"), usage=True, checked_on="2027-01-01",
    docs=("https://developers.openai.com/api/reference/resources/responses/methods/create", "https://developers.openai.com/api/docs/guides/structured-outputs"),
)  # fmt: skip
ERRORS = Errors(
    rate_limited=frozenset({"rate_limit_exceeded"}),
    refused=frozenset({"bio_policy", "misalignment_policy_violation", "content_filter"}),
)
MIN_OUTPUT = 16  # 接口下限。更小的上限拒绝发送，不悄悄抬高


def _items(message) -> list:
    if message.native and message.native.provider == "openai":
        return parse_json(message.native.payload)
    out = []
    for p in message.parts:
        if isinstance(p, Text):
            out.append({"role": "assistant", "content": p.text} if message.role == "assistant" else {"role": "user", "content": [{"type": "input_text", "text": p.text}]})
        elif isinstance(p, ToolCall):
            out.append({"type": "function_call", "call_id": p.call_id, "name": p.name, "arguments": p.arguments})
        else:  # 该接口没有错误标记，写进内容
            out.append({"type": "function_call_output", "call_id": p.call_id, "output": dumps({"error": p.content}) if p.is_error else p.content})
    return out


def build(request: GenerationRequest) -> HttpRequest:
    if request.limits.max_output_tokens < MIN_OUTPUT:
        raise Unsupported("max_output_tokens_below_16")
    schema = output_schema(request)
    body = {"model": request.model.model_id, "store": False, "max_output_tokens": request.limits.max_output_tokens}
    if request.system:
        body["instructions"] = request.system.text
    body["input"] = [i for m in request.messages for i in _items(m)]
    if schema:
        body["text"] = {"format": {"type": "json_schema", "name": "output", "strict": True, "schema": portable(schema)}}
    if request.tools:
        body["tools"] = [{"type": "function", "name": t.name, "description": t.description, "parameters": portable(parse_json(t.parameters)), "strict": True} for t in request.tools]
    s = request.sampling
    body |= {k: v for k, v in (("temperature", s.temperature), ("top_p", s.top_p), ("reasoning", {"effort": s.effort} if s.effort else None)) if v is not None}
    return HttpRequest("https://api.openai.com/v1/responses", (("content-type", "application/json"),), dumps(body))


def parse(body: Mapping) -> Reply:
    status, output, u = body["status"], body["output"], body.get("usage")
    usage = Usage(tokens(u, "input_tokens"), tokens(u, "output_tokens"), tokens(u, "input_tokens_details", "cached_tokens"), tokens(u, "output_tokens_details", "reasoning_tokens"))
    known = {"model": body.get("model"), "request_id": body.get("id"), "usage": usage}
    if status == "failed":
        return Reply(*ERRORS.read((body.get("error") or {}).get("code")), **known)
    if status == "incomplete":
        reason = (body.get("incomplete_details") or {}).get("reason") or "incomplete"
        return Reply("refused" if reason == "content_filter" else "truncated", reason, **known)
    if status != "completed":
        return Reply("malformed", f"status_{status}", **known)
    # 中途说明不是答案
    parts = [c for i in output if i["type"] == "message" and i.get("phase") != "commentary" for c in i["content"]]
    if any(c["type"] == "refusal" for c in parts):
        return Reply("refused", "refusal", **known)
    calls = tuple(ToolCall(i["call_id"], i["name"], i["arguments"]) for i in output if i["type"] == "function_call")
    text = "".join(c["text"] for c in parts if c["type"] == "output_text")
    return Reply(text=text or None, calls=calls, native=Native("openai", dumps(output)), **known)


def error(response: HttpResponse, body: Mapping) -> tuple[str, str]:
    e = body.get("error") if isinstance(body.get("error"), dict) else {}
    return ERRORS.read(e.get("code") or e.get("type"), response.status)
