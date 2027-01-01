"""合成替身、记录与封存回放。都不联网；回放没有在线后备，缺记录就返回 replay_missing。"""

import hashlib
import json
from collections.abc import Callable

from kqr.llm.client import finish
from kqr.llm.types import GenerationRequest, GenerationResult, Generator, RecordFault
from kqr.llm.wire import Reply, dumps, retryable


class Scripted:
    """合成替身，答案由给定函数产生，与真实响应走同一套核对。只代表 fixture，不冒用真实供应商的名义。"""

    def __init__(self, respond: Callable[[GenerationRequest], Reply], clock: Callable[[], int]):
        self.respond, self.clock = respond, clock

    def generate(self, request: GenerationRequest) -> GenerationResult:
        started = self.clock()
        reply = self.respond(request) if request.model.provider == "fixture" else Reply("unsupported", "synthetic_only", attempts=0)
        return finish(request, reply, started, self.clock())


class Recorder:
    """把每次结果写成一行。任一来源不许留存时只记摘要与来源，不记内容。"""

    def __init__(self, inner: Generator, write: Callable[[str], object], may_store: Callable[[tuple[str, ...]], bool]):
        self.inner, self.write, self.may_store = inner, write, may_store

    def generate(self, request: GenerationRequest) -> GenerationResult:
        result = self.inner.generate(request)
        kept = {"result": result.record()} if self.may_store(result.sources) else {"withheld": result.sources}
        line = dumps({"request": result.request_digest, **kept}) + "\n"
        try:
            self.write(line)
        except Exception as e:
            raise RecordFault(f"封存记录写不下去：{type(e).__name__}") from e
        return result


class Replay:
    """封存记录须与登记的摘要一致。键含任务、环境、快照、权限、模型、提示与轮次，任一不同即缺失。"""

    def __init__(self, text: str, sha256: str):
        if hashlib.sha256(text.encode()).hexdigest() != sha256:
            raise ValueError("封存记录与登记的摘要不符")
        self.rows: dict[str, GenerationResult | tuple[str, ...]] = {}  # 不许留存内容的只有来源
        for line in text.splitlines():
            key, new = _row(json.loads(line))
            old = self.rows.get(key, new)
            retried = isinstance(old, GenerationResult) and isinstance(new, GenerationResult) and retryable(old)  # 可重试的失败之后是重试的结果
            if old != new and not retried:
                raise ValueError(f"同一请求有互相冲突的记录 {key[:12]}")
            self.rows[key] = new

    def generate(self, request: GenerationRequest) -> GenerationResult:
        """保持原可用时刻；请求发出得更晚时加上原耗时，命中不会让答案变快。"""
        old = self.rows.get(request.digest())
        if not isinstance(old, GenerationResult):
            reason = "not_recorded" if old is None else "content_withheld"
            return GenerationResult.of(request, "replay_missing", started_at_ns=request.issued_at_ns, completed_at_ns=request.issued_at_ns, reason=reason, attempts=0)
        try:
            return old.reuse(request)
        except ValueError as e:
            raise RecordFault(f"封存记录与请求不符：{e}") from e


def _row(row: dict) -> tuple[str, GenerationResult | tuple[str, ...]]:
    """一行恰为一份结果，或一条只写来源的说明。"""
    if set(row) == {"request", "result"}:
        result = GenerationResult.from_record(row["result"])
        if result.request_digest == row["request"]:
            return row["request"], result
    elif set(row) == {"request", "withheld"}:
        sources = row["withheld"]
        if isinstance(sources, list) and sources and all(isinstance(x, str) and x.strip() for x in sources):
            return row["request"], tuple(sources)
    raise ValueError("封存记录的字段或归属不对")
