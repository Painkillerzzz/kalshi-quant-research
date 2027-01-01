"""合成替身、记录与封存回放。都不联网；回放没有在线后备，缺记录就返回 replay_missing。"""

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

from kqr.llm.budget import Price, combined, cost_of
from kqr.llm.client import finish
from kqr.llm.types import GenerationRequest, GenerationResult, RecordFault
from kqr.llm.wire import Reply, dumps, retryable

FORMAT = 2  # 第 1 版没有单价、费用与尝试序号


class Scripted:
    """合成替身，答案由给定函数产生，与真实响应走同一套核对。只代表 fixture，不冒用真实供应商的名义。"""

    def __init__(self, respond: Callable[[GenerationRequest], Reply], clock: Callable[[], int]):
        self.respond, self.clock = respond, clock

    def generate(self, request: GenerationRequest) -> GenerationResult:
        started = self.clock()
        reply = self.respond(request) if request.model.provider == "fixture" else Reply("unsupported", "synthetic_only", attempts=0)
        return finish(request, reply, started, self.clock())


class Recorder:
    """每次尝试写一行，连同当时的单价与费用，由 Gate 在计价之后调用。任一来源不许留存时只记摘要与来源，不记内容。

    attempt 为这一轮内的序号，从零起；last 表示这一轮到此为止。重试前被本地拒绝的也占一行，所以缺了末行就看得出来。
    counted 为这次尝试计入单次预测上限的（次数, 词元, 费用）。
    """

    def __init__(self, write: Callable[[str], object], may_store: Callable[[tuple[str, ...]], bool]):
        self.write, self.may_store = write, may_store

    def seal(self, result: GenerationResult, price: Price | None, *, attempt: int, last: bool, counted: tuple[int, int, int]) -> None:
        kept = {"result": result.record(), "price": price and asdict(price), "counted": counted} if self.may_store(result.sources) else {"withheld": result.sources}
        self.write(dumps({"format": FORMAT, "request": result.request_digest, "id": result.request_id, "attempt": attempt, "last": last, **kept}) + "\n")


@dataclass(frozen=True)
class _Row:
    last: bool
    result: GenerationResult | None  # 不许留存内容的为空
    counted: tuple[int, int, int]
    price: Price | None = None  # 进位后费用相同的，单价仍可能不同，所以也要核对
    withheld: tuple[str, ...] = ()


class Replay:
    """封存记录须与登记的摘要一致。键含任务、环境、快照、权限、模型、提示与轮次，任一不同即缺失。

    同一标识的各次尝试按序号还原成一轮，与写入次序无关，不同标识的不合并。标识相同的取它自己那一轮；
    标识不同的，内容相同且只有一轮完整时才借用，有几轮即不知该用哪个，拒绝。
    """

    def __init__(self, text: str, sha256: str):
        if hashlib.sha256(text.encode()).hexdigest() != sha256:
            raise ValueError("封存记录与登记的摘要不符")
        self.rounds: dict[str, dict[str, dict[int, _Row]]] = {}
        for line in text.removesuffix("\n").split("\n") if text else ():  # splitlines 会在 U+2028 等合法字符处误断
            key, request_id, attempt, row = _row(json.loads(line))
            if self.rounds.setdefault(key, {}).setdefault(request_id, {}).setdefault(attempt, row) != row:
                raise ValueError(f"同一次尝试有互相冲突的记录 {key[:12]}")
        for key, by_id in self.rounds.items():
            rows = [r for tries in by_id.values() for r in tries.values()]
            ended = all(n == max(tries) or not r.last and (r.result is None or retryable(r.result)) for tries in by_id.values() for n, r in tries.items())
            if not ended or len({r.withheld for r in rows}) > 1:  # 不许留存与任何结果并存即冲突
                raise ValueError(f"同一请求有互相冲突的记录 {key[:12]}")

    def generate(self, request: GenerationRequest) -> GenerationResult:
        return self.read(request)[0]

    def read(self, request: GenerationRequest) -> tuple[GenerationResult, tuple[int, int, int], list[GenerationResult]]:
        """一整轮的结果，它当初计入单次预测上限的数目，以及其中的各次尝试。

        复用的是整轮，含此前的失败与退避：保持原可用时刻；请求发出得更晚时加上整轮原耗时，命中不会让答案变快。
        """
        by_id = self.rounds.get(request.digest(), {})
        whole = {k: [tries[n] for n in range(len(tries))] for k, tries in by_id.items() if max(tries) + 1 == len(tries) and tries[max(tries)].last}
        if not by_id:
            return _missing(request, "not_recorded")
        if any(r.result is None for tries in by_id.values() for r in tries.values()):
            return _missing(request, "content_withheld")
        rows = whole.get(request.request_id) if request.request_id in by_id else next(iter(whole.values())) if len(whole) == 1 else None
        if rows is None:
            return _missing(request, "ambiguous_record" if len(whole) > 1 and request.request_id not in by_id else "incomplete_record")
        tries = [r.result for r in rows]
        try:
            result = _joined(tries).reuse(request)
        except ValueError:
            result = None
        if result is None:
            raise RecordFault("封存记录与请求不符")
        return result, tuple(map(sum, zip(*(r.counted for r in rows), strict=True))), tries


def _missing(request: GenerationRequest, reason: str) -> tuple[GenerationResult, tuple[int, int, int], list[GenerationResult]]:
    return GenerationResult.of(request, "replay_missing", started_at_ns=request.issued_at_ns, completed_at_ns=request.issued_at_ns, reason=reason, attempts=0), (1, 0, 0), []


def _joined(tries: list[GenerationResult]) -> GenerationResult:
    """一轮合成一个结果：从首次发出到末次可用，用量、费用与次数合计，与当初 Gate 的合计相同。

    历史补算的退避按时间线计，起止时刻因此以时间线上的时长表示；前向的用真实时钟。
    """
    first, end = tries[0], tries[-1]
    if first is end:
        return end
    completed = first.started_at_ns + end.available_at_ns - first.issued_at_ns if end.exploratory else end.completed_at_ns
    return replace(end, issued_at_ns=first.issued_at_ns, started_at_ns=first.started_at_ns, completed_at_ns=completed, **combined(tries))


def _row(row: dict) -> tuple[str, str, int, _Row]:
    """一行恰为一次尝试的结果，或一条只写来源的说明。"""
    if row.get("format") != FORMAT:
        raise ValueError(f"封存记录不是第 {FORMAT} 版格式，须另行迁移，不能直接读入")
    shared = {"format", "request", "id", "attempt", "last"}
    if not shared <= set(row) or not _natural(row["attempt"]) or type(row["last"]) is not bool or not isinstance(row["id"], str) or not row["id"]:
        raise ValueError("封存记录的字段或归属不对")
    where = row["request"], row["id"], row["attempt"]
    if set(row) == shared | {"result", "price", "counted"}:
        result = GenerationResult.from_record(row["result"])
        price = None if row["price"] is None else Price(**row["price"])
        if result.cost_microusd != cost_of(result, price):
            raise ValueError("封存记录的费用与所记单价不符")
        counted = row["counted"]
        if (result.request_digest, result.request_id) == where[:2] and isinstance(counted, list) and len(counted) == 3 and all(map(_natural, counted)):
            spent = 0 if result.attempts == 0 else result.usage and result.usage.total  # 未知的按当时的预留计，无从核对
            if counted[0] > 1 or counted[0] < result.attempts or spent not in (None, counted[1]) or result.cost_microusd not in (None, counted[2]):
                raise ValueError("封存记录计入上限的数目与用量、费用不符")
            return *where, _Row(row["last"], result, tuple(counted), price)
    elif set(row) == shared | {"withheld"}:
        sources = row["withheld"]
        if isinstance(sources, list) and sources and all(isinstance(x, str) and x.strip() for x in sources):
            return *where, _Row(row["last"], None, (0, 0, 0), withheld=tuple(sources))
    raise ValueError("封存记录的字段或归属不对")


def _natural(n) -> bool:
    return type(n) is int and n >= 0
