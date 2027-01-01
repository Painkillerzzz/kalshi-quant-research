"""多智能体的任务、成员、发言与消息。不依赖任何模型供应商。

- 任务内包概率模型接口的请求，因此特征与合约定义的可见性已经核对过，也没有标签字段；
- 概率按状态名给出，不按位置，不会因为桶的次序不同而错位；
- 状态表里令市场为 YES 的组合互不相同，结果出来后恰好对应一个状态；
- 只有公开的结论、简短依据、反证与证据标识，没有推理过程的字段。

时刻都在任务时间线上。前向任务即真实时钟；其余任务由决策时刻加实测耗时推得，不得当作当时已经生成的信号。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from functools import cached_property
from types import MappingProxyType
from typing import Protocol

from kqr.core import canonical
from kqr.core.strict import strict
from kqr.models.interface import TOLERANCE, PredictionRequest

SYNTHETIC = "synthetic"
UNKNOWN = "unknown"  # 别名无法解析到具体版本时写这个，不留空
OK = "ok"
ANSWER, CHALLENGE, REVISE = PHASES = ("answer", "challenge", "revise")
TEXT_LIMIT = 2000  # 每段公开文字的字数上限


def flat(value):
    """转为可写成 JSON、可求摘要的内容。浮点写成最短准确文本，1 与 1.0 相同。"""
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: flat(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {str(k): flat(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [flat(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(flat(v) for v in value)
    return repr(value) if isinstance(value, float) else value


def digest(value) -> str:
    return canonical.digest(flat(value))


def _freeze(obj, *names: str) -> None:
    for n in names:
        if getattr(obj, n) is not None:
            object.__setattr__(obj, n, MappingProxyType(dict(getattr(obj, n))))


@dataclass(frozen=True)
@strict
class StateDef:
    name: str
    yes_markets: tuple[str, ...] = ()
    abnormal: bool = False


@dataclass(frozen=True)
@strict
class Task:
    task_id: str
    sample_id: str
    request: PredictionRequest
    states: tuple[StateDef, ...]
    rules_version: str
    deadline_ns: int  # 晚于此刻完成的答案不计。由各研究线取收盘、开赛等最早者
    snapshot_id: str
    sources: Mapping[str, str]  # 证据标识到数据来源，外发许可按来源判定
    forward: bool = False  # 为真时各时刻是真实时钟

    def __post_init__(self):
        _freeze(self, "sources")
        r = self.request
        if not (self.task_id and self.sample_id and self.rules_version and self.snapshot_id):
            raise ValueError("任务标识不完整")
        normal = [set(s.yes_markets) for s in self.states if not s.abnormal]
        if len({s.name for s in self.states}) != len(self.states) or len(normal) != len(self.states) - 1 or len(normal) < 2:
            raise ValueError("状态表须不重名，恰有一个异常结算状态与至少两个普通状态")
        if any(s.abnormal and s.yes_markets for s in self.states) or len({frozenset(x) for x in normal}) != len(normal):
            raise ValueError("普通状态的支付须互不相同，异常结算不指定支付")
        if set().union(*normal) != r.tickers:
            raise ValueError("状态表须恰好覆盖请求中的全部市场")
        if set(self.sources) != r.evidence_ids or not all(self.sources.values()):
            raise ValueError("每条证据须写明来源")
        if not r.decision_time_ns < self.deadline_ns <= min(m.close_time_ns for m in r.markets):
            raise ValueError("截止须晚于决策时刻且不晚于收盘")
        if not (self.forward or r.exploratory or r.environment == SYNTHETIC):
            raise ValueError("历史补算只能作为探索")

    @cached_property
    def digest(self) -> str:
        return digest({f.name: getattr(self, f.name) for f in fields(self) if f.name != "request"} | {"request": self.request.digest()})

    def state_of(self, yes_markets: set[str]) -> str | None:
        return next((s.name for s in self.states if not s.abnormal and set(s.yes_markets) == yes_markets), None)


@dataclass(frozen=True)
@strict
class Member:
    """一个投票单位。运行前冻结；同一模型担任多个成员时须在报告中单列。"""

    member_id: str
    provider: str
    model_id: str
    model_version: str
    prompt_version: str
    tools: tuple[str, ...] = ()  # 空即关闭工具
    knowledge_cutoff_ns: int | None = None  # 训练资料的截止时刻，未公布则为空
    params: Mapping[str, str] = field(default_factory=dict)
    sources: tuple[str, ...] | None = None  # 成员自带内容（如提示词）的来源，没有则写空元组。空值为未声明，它的话不转发给同伴

    def __post_init__(self):
        _freeze(self, "params")
        if not all(self.sources or ()):
            raise ValueError("来源不能为空白")
        if not (self.member_id and self.provider and self.model_id and self.model_version and self.prompt_version):
            raise ValueError("成员标识不完整，版本未知时写 unknown")
        if len(set(self.tools)) != len(self.tools):
            raise ValueError("工具重复")

    def unproven(self, task: Task) -> bool:
        """历史任务上，模型可能记得结果。前向任务作答时结果尚未产生，不存在这个问题。"""
        return not task.forward and (self.knowledge_cutoff_ns is None or self.knowledge_cutoff_ns > task.request.decision_time_ns)


@dataclass(frozen=True)
@strict
class Statement:
    """一次公开作答：完整的概率分布，或只有类别的票，二者恰居其一。"""

    probabilities: Mapping[str, float] | None = None
    choice: str | None = None
    rationale: str = ""
    counter: str = ""  # 反证
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self):
        _freeze(self, "probabilities")
        if (self.probabilities is None) == (self.choice is None):
            raise ValueError("须恰有概率分布与类别之一")
        if len(self.rationale) > TEXT_LIMIT or len(self.counter) > TEXT_LIMIT:
            raise ValueError("依据过长")
        if p := self.probabilities:
            if not all(0 <= x <= 1 for x in p.values()) or abs(math.fsum(p.values()) - 1) > TOLERANCE:
                raise ValueError("概率须在 0 到 1 之间且总和为一")

    def fits(self, task: Task) -> None:
        names = {s.name for s in task.states}
        if self.choice is not None and self.choice not in names or self.probabilities is not None and set(self.probabilities) != names:
            raise ValueError("状态与任务的状态表不符")


@dataclass(frozen=True)
@strict
class Challenge:
    """对某位同伴的质疑。target 在成员手中是代号，在消息里是成员标识。"""

    target: str
    point: str
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.target or not self.point or len(self.point) > TEXT_LIMIT:
            raise ValueError("质疑须有对象与不过长的内容")


@dataclass(frozen=True)
@strict
class Message:
    """成员之间的一条消息，供审计。接收方只看到去掉发送方标识的 Peer。"""

    message_id: str
    task_id: str
    task_digest: str
    sample_id: str
    snapshot_id: str
    round: int
    sender: str
    recipient: str
    sent_at_ns: int
    deadline_ns: int
    sources: tuple[str, ...]  # 发送方依据过的全部来源，逐跳继承
    body: Statement | Challenge


@dataclass(frozen=True)
@strict
class Peer:
    """匿名的同伴：最近一次有效作答，以及它对本成员的质疑。"""

    alias: str
    statement: Statement | None
    challenges: tuple[Challenge, ...] = ()


@dataclass(frozen=True)
@strict
class Turn:
    """交给一位成员的全部内容。"""

    task: Task
    member: Member
    phase: str
    round: int  # 首轮为 0
    replica: int  # 独立重复的序号
    opens_at_ns: int
    deadline_ns: int
    own: Statement | None = None
    peers: tuple[Peer, ...] = ()
    scope: str = ""  # 执行归属，例如成员组的名称。内容相同而归属不同的是两次执行，各自计数，不共用回执与记录
    sources: tuple[str, ...] = ()  # 本次内容可能涉及的全部来源：任务、成员自带内容，以及同伴逐跳带来的

    def digest(self) -> str:
        """一次执行的标识，也是封存记录的键：任务、快照、权限、模型、提示、轮次、同伴内容与执行归属任一不同即不同。"""
        return self._digest

    @cached_property
    def _digest(self) -> str:
        return digest({f.name: getattr(self, f.name) for f in fields(self) if f.name != "task"} | {"task": self.task.digest})

    def contract(self) -> dict:
        """本次作答须满足的 JSON Schema。概率、类别与放弃三选一由宿主再核对。"""
        text, ids = {"type": "string", "maxLength": TEXT_LIMIT}, {"type": "array", "items": {"type": "string"}}
        if self.phase == CHALLENGE:
            item = {"target": {"enum": [p.alias for p in self.peers]}, "point": text, "evidence_ids": ids}
            return _object({"challenges": {"type": "array", "items": _object(item, list(item))}}, ["challenges"])
        names = [s.name for s in self.task.states]
        p = _object({n: {"type": "number", "minimum": 0, "maximum": 1} for n in names}, names)
        return _object({"probabilities": p, "choice": {"enum": names}, "abstain": text, "rationale": text, "counter": text, "evidence_ids": ids}, [])


def _object(properties: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


@dataclass(frozen=True)
class Reply:
    """一次调用的结果。status 只有 ok 才会被采用，其余原样留痕（refused、truncated、timeout、rate_limited 等）。

    这里没有工具证据的字段：工具结果由执行器登记在 Receipts，作答只能引用登记过的标识。
    """

    turn_digest: str
    status: str
    payload: Mapping[str, object] | None
    started_at_ns: int
    finished_at_ns: int
    request_id: str | None = None
    model_version: str | None = None  # 实际服务的版本
    tokens_in: int | None = None
    tokens_out: int | None = None
    cost_micro_usd: int | None = None  # 未知为空，不得写零
    attempts: int = 1  # 零表示没有发出，例如许可或预算不允许
    detail: str | None = None

    def __post_init__(self):
        times = (self.started_at_ns, self.finished_at_ns, self.attempts)
        counts = (self.tokens_in, self.tokens_out, self.cost_micro_usd)
        if any(type(x) is not int for x in times) or any(x is not None and (type(x) is not int or x < 0) for x in counts):
            raise ValueError("时刻、用量与费用须为整数")
        if not self.status or self.attempts < (self.status == OK):
            raise ValueError("缺少状态，或尝试次数不合法；有结果的调用至少尝试过一次")


@dataclass(frozen=True)
@strict
class Answer:
    """一位成员在一个阶段的结果，已由宿主核对。只有 status 为 ok 的才有内容。"""

    member_id: str
    status: str
    statement: Statement | None = None
    challenges: tuple[Challenge, ...] = ()
    finished_at_ns: int | None = None  # 未派发则为空

    def __post_init__(self):
        if self.status != OK and (self.statement is not None or self.challenges):
            raise ValueError("无效的作答不带内容")


class Halt(Exception):
    """须让整次实验停下的错误，不当作一位成员的失败。除下面两种外，一律当作调用已经发出，照常计次。"""


class AlreadySealed(Halt, ValueError):
    """同一次调用已经执行或封存过。重新请求供应商算另一个实验，须另用一份记录。只在调用发出之前抛出。"""


class MissingRecord(Halt, LookupError):
    """封存记录里没有这次调用。离线回放到此为止，不改为在线调用。没有发出任何调用。"""


class Agent(Protocol):
    def act(self, turn: Turn) -> Reply: ...


class Egress(Protocol):
    def denied(self, sources: frozenset[str], member: Member) -> str | None:
        """能否把来自这些来源的内容发给该成员的供应商。允许返回空，否则返回原因。未知来源须拒绝。"""
        ...


@dataclass(frozen=True)
class AllowList:
    """逐供应商列出可外发的来源；没有列出的一律拒绝。"""

    allowed: Mapping[str, frozenset[str]] = field(default_factory=dict)

    def denied(self, sources: frozenset[str], member: Member) -> str | None:
        extra = sources - self.allowed.get(member.provider, frozenset())
        return f"{member.provider} 无权接收: {sorted(extra)}" if extra else None
