"""预算：发送前原子预留，完成后按实际结算。实际未知时，预留的部分视为已花掉，不退回。

本身只在进程内有效。在线方式另须有账本（ledger），重启后由它把已用的数目补回来。
"""

import threading
from collections.abc import Sequence
from dataclasses import dataclass, fields

from kqr.llm.types import GenerationResult, Usage

MILLION = 10**6


@dataclass(frozen=True)
class Price:
    """微美元每百万词元。分档计价的取最高档，缓存读取按全价算，所以只会高估。"""

    input: int
    output: int

    def __post_init__(self):
        if self.input <= 0 or self.output <= 0:
            raise ValueError("价格须为正。未知价格不登记，不写零")

    def cost(self, input_tokens: int, output_tokens: int) -> int:
        return -(-(input_tokens * self.input + output_tokens * self.output) // MILLION)


def cost_of(result: GenerationResult, price: Price | None) -> int | None:
    """这次结果按给定价格的费用。没有发出与合成替身为零；价格或用量未知即未知，不写零。"""
    if result.attempts == 0 or result.model.provider == "fixture":
        return 0
    u = result.usage
    return price.cost(u.input_tokens, u.output_tokens) if price and u and u.total is not None else None


def combined(turns: Sequence[GenerationResult]) -> dict:
    """几次调用合计的用量、费用与次数。没有发出的不计用量；任一次未知则合计未知。"""
    sent, costs = [t for t in turns if t.attempts], [t.cost_microusd for t in turns]
    known = all(t.usage is not None and t.usage.total is not None for t in sent)
    usage = Usage(sum(t.usage.input_tokens for t in sent), sum(t.usage.output_tokens for t in sent)) if known else None
    return {"usage": usage, "cost_microusd": None if None in costs else sum(costs), "attempts": sum(t.attempts for t in sent)}


@dataclass(frozen=True)
class Caps:
    requests: int = 0
    tokens: int = 0
    cost_microusd: int = 0
    concurrency: int = 1

    def __post_init__(self):
        if self.concurrency < 1 or min(self.requests, self.tokens, self.cost_microusd) < 0:
            raise ValueError("上限不合理")


@dataclass
class Spent:
    requests: int = 0
    tokens: int = 0
    cost_microusd: int = 0
    concurrency: int = 0  # 正在进行的

    def add(self, requests: int, tokens: int, cost: int, live: int) -> None:
        self.requests += requests
        self.tokens += tokens
        self.cost_microusd += cost
        self.concurrency += live


@dataclass(frozen=True)
class Counts:
    """各次请求到了哪一步，重试与工具循环逐轮计。admitted 恒等于 sent、unsent、replayed、pending 之和；预算的次数按 admitted 计，不是外发次数。"""

    asked: int = 0  # 申请
    admitted: int = 0  # 放行，即发送审计已写下
    sent: int = 0  # 已发出，不保证送达；合成方式下为本地替身
    unsent: int = 0  # 放行后确知没有发出：缺封存记录、模型未登记、本地确认没有连上
    replayed: int = 0  # 命中封存记录，不论当时成败
    pending: int = 0  # 在途，或中断后没有结果，可能已发出
    unknown: int = 0  # sent 之中超时或断线、不知供应商是否已处理的


@dataclass(frozen=True)
class Held:
    sample_id: str
    tokens: int
    cost_microusd: int


class Budget:
    """整个实验与每个样本各有上限，同时满足才放行。重试、工具循环、评审与辩论的每次请求都从这里扣。"""

    def __init__(self, experiment: Caps, sample: Caps):
        self.caps = (("experiment", experiment), ("sample", sample))
        self.total, self.samples, self.lock = Spent(), {}, threading.Condition()

    def spent(self, sample_id: str | None = None) -> Spent:
        return self.total if sample_id is None else self.samples.setdefault(sample_id, Spent())

    def restore(self, sample_id: str, requests: int, tokens: int, cost_microusd: int) -> None:
        """补回此前进程已用的。未对账的也在内，不退回。"""
        with self.lock:
            for s in (self.total, self.spent(sample_id)):
                s.add(requests, tokens, cost_microusd, 0)

    def _over(self, sample_id: str, tokens: int, cost: int) -> str | None:
        want = {"requests": 1, "tokens": tokens, "cost_microusd": cost, "concurrency": 1}
        over = [
            f"{level}_{f.name.removesuffix('_microusd')}"
            for (level, cap), now in zip(self.caps, (self.total, self.spent(sample_id)), strict=True)
            for f in fields(Spent)
            if getattr(now, f.name) + want[f.name] > getattr(cap, f.name)
        ]
        # 名额会空出来，所以真正用尽的排在前面
        return min(over, key=lambda r: r.endswith("concurrency"), default=None)

    def reserve(self, sample_id: str, tokens: int, cost_microusd: int, wait_ns: int = 0) -> Held | str:
        """返回预留，或写明哪一项不足。只有并发已满时才等待。"""
        with self.lock:
            self.lock.wait_for(lambda: not (self._over(sample_id, tokens, cost_microusd) or "").endswith("concurrency"), min(wait_ns / 1e9, threading.TIMEOUT_MAX))
            if over := self._over(sample_id, tokens, cost_microusd):
                return over
            for s in (self.total, self.spent(sample_id)):
                s.add(1, tokens, cost_microusd, 1)
            return Held(sample_id, tokens, cost_microusd)

    def settle(self, held: Held, *, tokens: int | None, cost_microusd: int | None, admitted: bool = True) -> None:
        """实际超过预留时照实记入，之后的预留自然不再放行。没有放行的连次数一并退回。"""
        with self.lock:
            for s in (self.total, self.spent(held.sample_id)):
                s.add(0 if admitted else -1, 0 if tokens is None else tokens - held.tokens, 0 if cost_microusd is None else cost_microusd - held.cost_microusd, -1)
            self.lock.notify_all()
