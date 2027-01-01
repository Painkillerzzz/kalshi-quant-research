"""合成替身、记录与封存回放。都不联网；回放没有在线后备，缺记录就返回 replay_missing。"""

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, replace

from kqr.llm.budget import Price, combined, cost_of
from kqr.llm.client import finish
from kqr.llm.types import GenerationRequest, GenerationResult, RecordFault
from kqr.llm.wire import Reply, dumps, retryable

FORMAT = 2  # 第 1 版没有单价与费用


class Scripted:
    """合成替身，答案由给定函数产生，与真实响应走同一套核对。只代表 fixture，不冒用真实供应商的名义。"""

    def __init__(self, respond: Callable[[GenerationRequest], Reply], clock: Callable[[], int]):
        self.respond, self.clock = respond, clock

    def generate(self, request: GenerationRequest) -> GenerationResult:
        started = self.clock()
        reply = self.respond(request) if request.model.provider == "fixture" else Reply("unsupported", "synthetic_only", attempts=0)
        return finish(request, reply, started, self.clock())


class Recorder:
    """把每次结果连同当时的单价与费用写成一行，由 Gate 在计价之后调用。任一来源不许留存时只记摘要与来源，不记内容。"""

    def __init__(self, write: Callable[[str], object], may_store: Callable[[tuple[str, ...]], bool]):
        self.write, self.may_store = write, may_store

    def seal(self, result: GenerationResult, price: Price | None) -> None:
        kept = {"result": result.record(), "price": price and asdict(price)} if self.may_store(result.sources) else {"withheld": result.sources}
        line = dumps({"format": FORMAT, "request": result.request_digest, **kept}) + "\n"
        try:
            self.write(line)
        except Exception as e:
            raise RecordFault(f"封存记录写不下去：{type(e).__name__}") from e


class Replay:
    """封存记录须与登记的摘要一致。键含任务、环境、快照、权限、模型、提示与轮次，任一不同即缺失。"""

    def __init__(self, text: str, sha256: str):
        if hashlib.sha256(text.encode()).hexdigest() != sha256:
            raise ValueError("封存记录与登记的摘要不符")
        self.rows: dict[str, GenerationResult | tuple[str, ...]] = {}  # 不许留存内容的只有来源
        last: dict[str, GenerationResult | tuple[str, ...]] = {}
        for line in text.splitlines():
            key, new = _row(json.loads(line))
            old = last.get(key, new)
            retried = isinstance(old, GenerationResult) and isinstance(new, GenerationResult) and retryable(old)  # 可重试的失败之后是重试的结果
            if old != new and not retried:
                raise ValueError(f"同一请求有互相冲突的记录 {key[:12]}")
            if key not in last or old != new:
                self.rows[key] = _after(self.rows[key], new) if retried and key in last else new
            last[key] = new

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


def _after(failed: GenerationResult, new: GenerationResult) -> GenerationResult:
    """重试之后的结果，用量、费用与次数计入此前的失败，任一次未知则合计未知，与当初 Gate 的合计相同。"""
    return replace(new, **combined((failed, new)))


def _row(row: dict) -> tuple[str, GenerationResult | tuple[str, ...]]:
    """一行恰为一份结果，或一条只写来源的说明。"""
    if row.get("format") != FORMAT:
        raise ValueError(f"封存记录不是第 {FORMAT} 版格式，须另行迁移，不能直接读入")
    if set(row) == {"format", "request", "result", "price"}:
        result = GenerationResult.from_record(row["result"])
        price = None if row["price"] is None else Price(**row["price"])
        if result.cost_microusd != cost_of(result, price):
            raise ValueError("封存记录的费用与所记单价不符")
        if result.request_digest == row["request"]:
            return row["request"], result
    elif set(row) == {"format", "request", "withheld"}:
        sources = row["withheld"]
        if isinstance(sources, list) and sources and all(isinstance(x, str) and x.strip() for x in sources):
            return row["request"], tuple(sources)
    raise ValueError("封存记录的字段或归属不对")
