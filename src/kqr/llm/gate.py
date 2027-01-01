"""唯一入口的实现：准入、外发许可、预算、重试、工具循环、去重与审计。模型只能提出请求，能否执行、何时停止都由这里决定。"""

import json
import threading
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Future
from dataclasses import replace

from kqr.llm.budget import Budget, Counts, Price, Spent, combined, cost_of
from kqr.llm.contract import output_schema, parse_json, read_payload
from kqr.llm.ledger import Ledger
from kqr.llm.policy import Policy, Scope
from kqr.llm.replay import Recorder
from kqr.llm.tools import Tool, calculate, pick
from kqr.llm.types import GenerationRequest, GenerationResult, Generator, Message, RecordFault, Text, ToolCall, ToolResult
from kqr.llm.wire import dumps, retryable

OVERHEAD = 4096  # 供应商自行加入的提示，估计预留时的余量
UNKNOWN = ("timeout", "outcome_unknown")  # 已发出，不知供应商是否已处理


class Gate:
    """实现 Predictor。generators 按执行方式给出构造函数，准入之后才调用，所以总开关关闭时不会加载凭据。"""

    def __init__(self, policy: Policy, generators: Mapping[str, Callable[[], Generator]], budget: Budget, write: Callable[[str], object], clock: Callable[[], int], sleep: Callable[[int], object], *,
                 tools: Iterable[Tool] = (), views: Callable[[GenerationRequest], object] | None = None, prices: Mapping[tuple[str, str], Price] | None = None, backoff_ns: int = 10**9, recorder: Recorder | None = None, ledger: Ledger | None = None):  # fmt: skip
        self.policy, self.generators, self.budget, self.write, self.clock, self.sleep, self.recorder = policy, dict(generators), budget, write, clock, sleep, recorder
        self.tools, self.views, self.prices = {t.spec.name: t for t in tools}, views, dict(prices or {})
        self.backoff_ns, self.lock, self.seen, self.generator, self.fault, self.counts = backoff_ns, threading.RLock(), {}, None, None, Counts()
        self.ledger = None if policy.mode == "replay" else ledger  # 回放不发送，不动账本
        for row in self.ledger.attach() if self.ledger else ():
            budget.restore(*row)

    def predict(self, request: GenerationRequest) -> GenerationResult:
        """同一逻辑标识只执行一次，原样重投得到同一个结果，不会多出一票。发出时刻不同的拒绝：旧结果对晚发的请求来说太早。

        记录或审计出错时抛 RecordFault，此后不再发送任何请求：已发出的收回并照常入账，还在排队等名额的与后来的一律拒绝。
        有账本时，此前进程问过的也算在内：有结果的给回原结果，中断的不重发。
        """
        if any(m.native is not None for m in request.messages):
            raise ValueError("原生内容只在工具循环内部交接，不能由外面带入")  # 它不进摘要与指纹，适配器却会读
        with self.lock:
            old = self.seen.get(request.request_id)
            if old is None:
                future = Future()
                self.seen[request.request_id] = (request, future)
        if old is not None:
            if old[0] != request:
                raise ValueError("同一逻辑标识只能重投完全相同的请求，内容或发出时刻不同的须另用标识")
            return old[1].result()
        try:
            result = self._run(request)
        except BaseException as e:
            future.set_exception(e)
            raise
        future.set_result(result)
        return result

    # ---- 准入与循环

    def _run(self, request: GenerationRequest) -> GenerationResult:
        self._count(asked=1)
        scope = self.policy.scope(request.task_id, request.agent_id)
        reason = self.policy.refusal(request) or self._tools_refused(request, scope)
        if reason:
            return self._done(request, request, [self._stop(request, "denied", reason)], booked=False)  # 账本里可能有同一标识此前的中断，不能由这次拒绝了结
        if (known := self._recall(request)) is not None:
            return known
        with self.lock:
            if self.generator is None:
                self._halted()
                self.generator = self._guard(f"{self.policy.mode} 的生成器构造不出来", lambda: self.generators[self.policy.mode]())  # 没有登记的也在此停机，不改用别的方式
        view = self.views(request) if request.tools else None
        if view is not None and view.now_ns != request.decision_time_ns:
            raise ValueError("视图没有绑定在决策时刻")
        turns, calls, turn, spent = [], 0, request, Spent()
        while True:
            turn = self._send(request, turn, turns, spent)
            last = turns[-1]
            if last.final:
                return self._done(request, turn, turns)
            calls += len(last.tool_calls)
            rounds = sum(not t.final for t in turns)
            if rounds > request.limits.max_tool_rounds or calls > request.limits.max_tool_calls:
                turns.append(self._cut(turn, last, "budget_exhausted", "tool_rounds" if rounds > request.limits.max_tool_rounds else "tool_calls"))
                return self._done(request, turn, turns)
            if late := self._no_time_or_request(turn, last, spent):  # 结果已来不及或不能再发给模型，就不执行工具
                turns.append(self._cut(turn, last, *late))
                return self._done(request, turn, turns)
            began = self.clock()
            results = tuple(self._tool(turn, scope, view, c) for c in last.tool_calls)
            said = (Text(last.text, turn.sources),) if last.text else ()
            messages = (*turn.messages, Message("assistant", (*said, *last.tool_calls), last.native), Message("tool", results))
            at = self._next(turn, last.available_at_ns, self.clock() - began)
            turn = replace(turn, messages=messages, issued_at_ns=min(at, request.deadline_ns))
            self._count(asked=1)

    def _no_time_or_request(self, turn: GenerationRequest, last: GenerationResult, spent: Spent) -> tuple[str, str] | None:
        if last.available_at_ns >= turn.deadline_ns:
            return "denied", "deadline_passed_before_sending"
        cap = turn.limits.max_requests
        return ("budget_exhausted", "prediction_requests") if cap is not None and spent.requests >= cap else None

    def _next(self, turn: GenerationRequest, available_at_ns: int, elapsed_ns: int) -> int:
        """下一次请求在时间线上的时刻。回放的时间线由记录决定，与这台机器的快慢无关。"""
        if self.policy.mode == "replay":
            return available_at_ns
        return available_at_ns + elapsed_ns if turn.exploratory else self.clock()

    def _send(self, request: GenerationRequest, turn: GenerationRequest, turns: list[GenerationResult], spent: Spent) -> GenerationRequest:
        """发送一轮，含有界重试。每次尝试都重新核对外发许可与预算；结果依次加入 turns。"""
        for n in range(turn.limits.max_attempts):
            result = self._once(request, turn, spent, n)
            turns.append(result)
            if (wait := self._wait(turn, result, n)) is None:
                break
            self.sleep(wait)
            turn = replace(turn, issued_at_ns=min(self._next(turn, result.available_at_ns, wait), turn.deadline_ns))
            self._count(asked=1)
        return turn

    def _wait(self, turn: GenerationRequest, result: GenerationResult, n: int) -> int | None:
        """第 n 次之后须等多久再试；不再试为空。回放读到的已是整轮，不再重试。"""
        wait = max(result.retry_after_ns or 0, self.backoff_ns << n)
        again = self.policy.mode != "replay" and retryable(result) and n + 1 < turn.limits.max_attempts and result.available_at_ns + wait < turn.deadline_ns
        return wait if again else None

    def _refuse(self, turn: GenerationRequest, n: int, status: str, reason: str) -> GenerationResult:
        """发送之前在本地拒绝。也要封存，否则回放会把此前那次失败当成这一轮的结局。"""
        result = self._stop(turn, status, reason)
        self._seal(result, None, n, True, (0, 0, 0))
        return result

    def _seal(self, result: GenerationResult, price: Price | None, n: int, last: bool, counted: tuple[int, int, int]) -> None:
        """许可查询、序列化与写入任一出错都停机。"""
        if self.recorder is not None and self.policy.mode != "replay":
            self._guard("封存记录写不下去", lambda: self.recorder.seal(result, price, attempt=n, last=last, counted=counted))

    def _guard[T](self, what: str, act: Callable[[], T]) -> T:
        """执行一步，任何一步出错即停机。原异常的说明里可能有原文，所以只留下它的类型，连异常链也不带。"""
        try:
            return act()
        except Exception as e:
            kind = type(e).__name__
        fault = RecordFault(f"{what}：{kind}")  # 在 except 之外抛出，原异常不会挂在 __context__ 上
        with self.lock:
            self.fault = self.fault or fault
        raise fault

    def _once(self, request: GenerationRequest, turn: GenerationRequest, spent: Spent, n: int) -> GenerationResult:
        self._halted()
        if reason := self.policy.egress.denied(turn.sources, turn.model):
            return self._refuse(turn, n, "denied", reason)
        price, online = self.prices.get((turn.model.provider, turn.model.model_id)), self.policy.mode == "online"
        if online and price is None:
            return self._refuse(turn, n, "budget_exhausted", "price_unknown")
        if online and self.ledger is None:  # 没有账本，重启后就不知道花过多少、问过什么
            return self._refuse(turn, n, "denied", "ledger_missing")
        size = _ceiling(turn)
        cost = price.cost(size, turn.limits.max_output_tokens) if online else 0
        limits, tokens = turn.limits, size + turn.limits.max_output_tokens
        caps = (("requests", spent.requests + 1, limits.max_requests), ("tokens", spent.tokens + tokens, limits.max_tokens), ("cost", spent.cost_microusd + cost, limits.max_cost_microusd if online else None))
        over = next((f"prediction_{name}" for name, want, cap in caps if cap is not None and want > cap), None)
        held = over or self.budget.reserve(turn.sample_id, tokens, cost, limits.timeout_ns)
        if isinstance(held, str):
            return self._refuse(turn, n, "budget_exhausted", held)
        actual, used, admitted, counted, row = 0, 0, False, None, None
        try:
            row = self._book(lambda b: b.send(request, turn.issued_at_ns, tokens, cost))  # 落盘之后才可能发出
            self._log("send", turn, issued_at_ns=turn.issued_at_ns, reserved_microusd=cost)  # 放行点：先记再发，中断后也查得到。已停机或记不下就不发，预留全部退回
            actual, used, admitted = None, None, True
            if self.policy.mode == "replay":
                result, counted, tries = self.generator.read(turn)
            else:
                result = self.generator.generate(turn)
                tries = [result]
            unsent = result.attempts == 0  # 只由本地给出，与供应商的错误码无关
            u = result.usage
            used = 0 if unsent else u.total if u else None
            costs = [cost_of(t, price) for t in tries]  # 逐次进位再合计，与当初计价的粒度相同
            worth = None if None in costs else sum(costs)
            if self.policy.mode == "replay" and result.status != "replay_missing":
                reached, actual, more = "replayed", 0, {"revalued_microusd": worth}  # 原费用照旧，按现价重估的另列
            else:
                reached, actual, more = "unsent" if unsent else "sent", worth, {}
                result = replace(result, cost_microusd=worth)
            self._count(pending=-1, unknown=int(reached == "sent" and result.status in UNKNOWN), **{reached: 1})
            known = used is not None and actual is not None
            counted = counted or (1, tokens if used is None else used, cost if actual is None else actual if online else 0)  # 未知的按预留全额计
            self._book(lambda b: b.settle(row, *counted[1:], known=known))
            self._seal(result, price, n, self._wait(turn, result, n) is None, counted)
            self._log("call", turn, **_outcome(result), **more, reached=reached, latency_ns=result.completed_at_ns - result.started_at_ns)  # 记完才归还名额
        except RecordFault as e:
            with self.lock:  # 先置停机再归还名额，排队者醒来时必已看到
                self.fault = self.fault or e
            if row is not None and not admitted:
                self._book(lambda b: b.void(row))  # 确知没有发出。写不下去就留着，宁可多计
            raise
        finally:
            self.budget.settle(held, tokens=used, cost_microusd=actual if online else 0, admitted=admitted)
            # 回放照当初的数目计，之后的本地判断才与当初一致
            spent.add(*(counted or (int(admitted), tokens if used is None else used, cost if actual is None else actual if online else 0)), 0)
        return result

    def _stop(self, turn: GenerationRequest, status: str, reason: str) -> GenerationResult:
        now = max(self.clock(), turn.issued_at_ns)
        self._log("denied", turn, status=status, reason=reason, at_ns=now)
        return GenerationResult.of(turn, status, started_at_ns=now, completed_at_ns=now, reason=reason, cost_microusd=0, attempts=0)

    def _cut(self, turn: GenerationRequest, last: GenerationResult, status: str, reason: str) -> GenerationResult:
        """模型还要用工具，但到此为止。时刻即上一结果可用的时刻，不读本机时钟，回放才与当初一致。"""
        self._log("denied", turn, status=status, reason=reason, at_ns=last.available_at_ns)
        blank = dict.fromkeys(("text", "served_version", "provider_request_id", "usage", "retry_after_ns", "native"))
        return replace(last, status=status, reason=reason, tool_calls=(), cost_microusd=0, attempts=0, **blank)

    def _done(self, request: GenerationRequest, last: GenerationRequest, turns: list[GenerationResult], booked: bool = True) -> GenerationResult:
        """整次预测的结果即最后一轮的结果，时刻与证据都对照最后一次发送的请求核对；用量与费用合计，任一轮未知则合计未知。"""
        result = replace(turns[-1], **combined(turns), tool_evidence=last.tool_evidence, native=None)
        result.check(request, last)
        if booked:
            self._book(lambda b: b.finish(request, last, result))
        self._log("result", request, **_outcome(result), answered_digest=result.request_digest, attempts=result.attempts, available_at_ns=result.available_at_ns)
        return result

    # ---- 账本

    def _book[T](self, act: Callable[[Ledger], T]) -> T | None:
        return None if self.ledger is None else self._guard("账本读写不了", lambda: act(self.ledger))

    def _recall(self, request: GenerationRequest) -> GenerationResult | None:
        """此前进程问过的同一标识。问过而没有结果的，可能已经发出并计费，不重发，费用未知。"""
        old = self._book(lambda b: b.recall(request))
        if old is None or not old.attempts:
            return None
        if old.fingerprint != request.fingerprint():
            raise ValueError("同一逻辑标识只能重投完全相同的请求，内容或发出时刻不同的须另用标识")
        result, now = old.result, max(self.clock(), request.issued_at_ns)
        if result is None:
            lost = {"status": "replay_missing", "reason": "content_withheld", "attempts": 0} if old.done else {"status": "outcome_unknown", "reason": "interrupted", "attempts": old.attempts}
            result = GenerationResult.of(request, started_at_ns=now, completed_at_ns=now, **lost)
        if not old.done:
            self._book(lambda b: b.finish(request, request, result))
        self._log("recalled", request, **_outcome(result), attempts=result.attempts, available_at_ns=result.available_at_ns)
        return result

    # ---- 工具

    def _tools_refused(self, request: GenerationRequest, scope: Scope) -> str | None:
        if request.tools and not self.policy.harness_enabled:
            return "harness_disabled"
        for spec in request.tools:
            tool = self.tools.get(spec.name)
            if tool is None or tool.spec != spec or spec.name not in scope.tools or tool.source not in scope.sources:
                return f"tool_not_permitted:{spec.name}"
        return None

    def _tool(self, turn: GenerationRequest, scope: Scope, view, call: ToolCall) -> ToolResult:
        """执行模型提出的一次调用。拒绝与失败只把原因码告诉模型。"""
        rows, seen, refused = [], [], None
        sources = turn.sources
        tool = self.tools.get(call.name) if call.name in {t.name for t in turn.tools} else None
        if tool is None:
            refused = "tool_not_permitted"
        else:
            schema = parse_json(tool.spec.parameters)
            try:
                args = read_payload(schema, call.arguments)
            except ValueError:
                refused = "bad_arguments"
        if refused is None:
            try:
                if tool.query is None:
                    rows = [{"result": calculate(args)}]
                else:
                    sources = (tool.source,)
                    answers = tool.query(view, args)
                    seen = [[r.answer.evidence_id, r.answer.available_at_ns, r.answer.tier] for r in answers if r.answer.evidence_id]
                    if any(t is None or t > view.now_ns for _, t, _ in seen) or any(r.answer.ok and not r.answer.evidence_id for r in answers):
                        refused = "future_evidence"
                    allowed = tuple(f for f in tool.fields if f"{tool.source}.{f}" in scope.fields)
                    rows = [_row(r, allowed) for r in answers]
            except Exception as e:  # 工具出错只影响这一次调用，类型写入审计
                refused = "tool_failed"
                seen.append([type(e).__name__, None, None])
        if refused:
            content, evidence = {"error": refused}, ()
        else:
            content, evidence = {"rows": rows}, tuple(dict.fromkeys(r["evidence_id"] for r in rows if "evidence_id" in r))
        self._log("tool", turn, tool=call.name[:64], call_id=call.call_id, refused=refused, evidence=seen, as_of_ns=turn.decision_time_ns, source=tool.source if tool else None, at_ns=self.clock())
        return ToolResult(call.call_id, call.name, dumps(content), sources, evidence, refused is not None)

    def _count(self, **more: int) -> None:
        with self.lock:
            self._add(**more)

    def _add(self, **more: int) -> None:
        """须持锁。每次换上新的一份，所以随时读 counts 都是同一时刻的快照。"""
        self.counts = replace(self.counts, **{k: getattr(self.counts, k) + n for k, n in more.items()})

    def _halted(self) -> None:
        if self.fault:
            raise RecordFault("记录已经出错，不再发送") from self.fault

    def _log(self, kind: str, request: GenerationRequest, **more) -> None:
        """只记标识、时刻、来源、证据引用与结论，不记内容。发送的放行与停机用同一把锁：停机之后再没有 send。"""
        row = {
            "kind": kind, "request_id": request.request_id, "request_digest": request.digest(), "task_id": request.task_id, "sample_id": request.sample_id, "agent_id": request.agent_id,
            "round": request.round, "environment": request.environment, "mode": self.policy.mode, "provider": request.model.provider, "model_id": request.model.model_id,
            "prompt_version": request.prompt_version, "snapshot_id": request.snapshot_id, "permission_digest": request.permission_digest, "decision_time_ns": request.decision_time_ns,
            "exploratory": request.exploratory, "sources": request.sources,
        }  # fmt: skip
        with self.lock:
            if kind == "send":
                self._halted()
            self._guard("审计写不下去", lambda: self.write(dumps(row | more) + "\n"))
            if kind == "send":
                self._add(admitted=1, pending=1)


def _outcome(r: GenerationResult) -> dict:
    return {
        "status": r.status, "reason": r.reason, "served_version": r.served_version, "provider_request_id": r.provider_request_id, "cost_microusd": r.cost_microusd,
        "usage": None if r.usage is None else {"input": r.usage.input_tokens, "output": r.usage.output_tokens}, "sources": r.sources,
    }  # fmt: skip


def _row(row, allowed: tuple[str, ...]) -> dict:
    a = row.answer
    out = {} if row.label is None else {"label": row.label}
    if a.evidence_id:
        out |= {"evidence_id": a.evidence_id, "available_at_ns": a.available_at_ns}
    return out | (pick(a.value, allowed) if a.ok else {"missing": a.reason})


def _ceiling(request: GenerationRequest) -> int:
    """输入词元数的上限估计：一个词元至少占一个字节，再加供应商自带提示的余量。"""
    text = [p.text if isinstance(p, Text) else p.content for p in request.labelled]
    text += [p.arguments + p.name + p.call_id for m in request.messages for p in m.parts if isinstance(p, ToolCall)]
    text += [m.native.payload for m in request.messages if m.native] + [t.name + t.description + t.parameters for t in request.tools]
    return OVERHEAD + 64 * len(text) + sum(len(t.encode()) for t in text) + len(json.dumps(output_schema(request)).encode())
