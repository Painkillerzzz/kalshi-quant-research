"""一次调用从请求到结果：能力核对、时限、解释响应、核对输出。真实适配器与合成替身共用同一个收尾，所以语义一致。"""

from collections.abc import Callable, Mapping

from kqr.llm.adapters import ADAPTERS
from kqr.llm.contract import check_schema, parse_json, read_forecast, read_payload
from kqr.llm.types import Capabilities, GenerationRequest, GenerationResult
from kqr.llm.wire import RETRYABLE, Adapter, HttpResponse, Lost, NotSent, Reply, TimedOut, Transport, Unsupported, dumps


def _interpret(adapter: Adapter, response: HttpResponse) -> Reply:
    rid = response.headers.get("request-id") or response.headers.get("x-request-id")
    try:
        body = parse_json(response.body)
    except ValueError:
        body = None
    if response.status != 200:
        status, reason = adapter.error(response, body if isinstance(body, dict) else {})
        again = status == "rate_limited" or reason in RETRYABLE
        wait = response.headers.get("retry-after", "")
        return Reply(status, reason, request_id=rid, retry_after_ns=int(wait) * 10**9 if again and wait.isascii() and wait.isdigit() and len(wait) < 7 else None)
    if not isinstance(body, dict):
        return Reply("malformed", "body_not_json", request_id=rid)
    try:
        reply = adapter.parse(body)
    except (KeyError, TypeError, AttributeError, ValueError):
        return Reply("malformed", "unexpected_shape", request_id=rid)
    return Reply(**{**reply.__dict__, "request_id": rid or reply.request_id})


def finish(request: GenerationRequest, reply: Reply, started_at_ns: int, completed_at_ns: int) -> GenerationResult:
    """把一次回复核对成结果。真实适配器与合成替身共用，所以语义一致。"""
    model = request.model
    served = reply.model if reply.model and (reply.model != model.model_id or model.pinned) else None
    known = {"served_version": served, "provider_request_id": reply.request_id, "usage": reply.usage, "retry_after_ns": reply.retry_after_ns, "attempts": reply.attempts}

    def result(status, **kw):
        return GenerationResult.of(request, status, started_at_ns=started_at_ns, completed_at_ns=completed_at_ns, **known, **kw)

    if reply.status is not None:
        return result(reply.status, reason=reply.reason)
    elapsed = completed_at_ns - started_at_ns
    if (request.issued_at_ns + elapsed if request.exploratory else completed_at_ns) > request.deadline_ns:
        return result("late", reason="answered_after_deadline")
    if reply.calls:
        try:
            bad = None if request.tools else "unexpected_tool_call"
            if len({c.call_id for c in reply.calls}) < len(reply.calls) or not all(c.call_id and c.name for c in reply.calls):
                bad = "bad_call_ids"
            if not all(isinstance(parse_json(c.arguments), dict) for c in reply.calls):
                bad = "bad_arguments"
        except ValueError:
            bad = "bad_arguments"
        return result("malformed", reason=bad) if bad else result("tool_calls", tool_calls=reply.calls, text=reply.text, native=reply.native)
    if not reply.text:
        return result("malformed", reason="no_output")
    try:
        if request.question is not None:
            forecast = read_forecast(request.question, reply.text)
            unknown = set(forecast.evidence_ids) - set(request.evidence_ids)
            if unknown or (request.require_evidence and not forecast.evidence_ids and forecast.abstain_reason is None):
                return result("no_evidence", reason="cited_unknown_evidence" if unknown else "cited_nothing")
            return result("abstained" if forecast.abstain_reason else "ok", forecast=forecast)
        if request.response_schema is not None:
            return result("ok", payload=dumps(read_payload(parse_json(request.response_schema), reply.text)))
    except ValueError:
        return result("malformed", reason="contract_violation")
    return result("ok", text=reply.text)


class AdapterGenerator:
    """一次真实格式的调用，不重试。models 按供应商登记每个已核对过能力的模型，未登记的不发送。"""

    def __init__(self, transport: Transport, clock: Callable[[], int], models: Mapping[str, Mapping[str, Capabilities]]):
        self.transport, self.clock, self.models = transport, clock, models

    def generate(self, request: GenerationRequest) -> GenerationResult:
        started = self.clock()

        def stop(status, reason):
            return finish(request, Reply(status, reason, attempts=0), started, self.clock())

        model = request.model
        row = self.models.get(model.provider, {}).get(model.model_id)
        if row is None or model.deployment is not None or model.provider not in ADAPTERS:
            return stop("unsupported", "model_not_registered")
        if missing := row.missing(request):
            return stop("unsupported", ",".join(missing))
        adapter = ADAPTERS[model.provider]
        for schema in [t.parameters for t in request.tools] + [s for s in [request.response_schema] if s is not None]:
            check_schema(parse_json(schema))
        try:
            http = adapter.build(request)
        except Unsupported as e:
            return stop("unsupported", str(e))
        left = request.deadline_ns - (request.issued_at_ns if request.exploratory else started)
        if left <= 0:
            return stop("denied", "deadline_passed_before_sending")
        try:
            reply = _interpret(adapter, self.transport.send(http, min(left, request.limits.timeout_ns)))
        except NotSent:
            reply = Reply("not_sent", "connect_failed", attempts=0)
        except TimedOut:
            reply = Reply("timeout", "timeout")
        except Lost:
            reply = Reply("outcome_unknown", "connection_lost")
        return finish(request, reply, started, self.clock())

