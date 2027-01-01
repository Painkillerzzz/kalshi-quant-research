"""统一生成入口的类型。业务代码只依赖这里，不接触任何供应商的请求或响应格式。

由类型保证的不变量：
- 每段内容都写明来源，结果继承请求的全部来源；转发给另一家模型前据此重新判定许可；
- 工具调用是中间状态，失败必有原因，两者都不带预测；弃权单列，不用 0.5 填补；
- 可用时刻由原始时钟重算，恢复与复用封存结果都不会使它变早；迟于截止时刻的答案不能记为成功；
- 预测引用的证据须是请求中可见的；
- 供应商要求原样带回的内容（含加密推理）只在一次工具循环内留在内存，不进摘要、记录与打印。
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from functools import cache
from typing import Protocol, get_args, get_type_hints

from kqr.core.canonical import digest
from kqr.core.strict import strict

PROVIDERS = ("anthropic", "openai", "google", "fixture")
TOLERANCE = 1e-9  # 概率之和的容差，与概率模型接口相同。超出即格式错误，不代为归一
FAILURES = (
    "refused",  # 模型或供应商的安全策略拒答
    "truncated",  # 到达长度上限，内容不完整
    "timeout",  # 本地等待超时；服务端可能已经处理并计费，不自动重发
    "rate_limited",
    "malformed",  # 有响应，但不符合输出契约
    "no_evidence",  # 未引用证据，或引用了请求里没有的证据
    "late",  # 答案在截止之后才可用
    "unsupported",  # 所选模型缺少必需能力，发送之前拒绝
    "denied",  # 开关、工具权限或外发许可不允许，未发送
    "budget_exhausted",  # 预留不到预算，未发送
    "not_sent",  # 本地传输确认没有发出，可以有界重试。只由本地给出，供应商的错误码不会归到这里
    "provider_error",
    "outcome_unknown",  # 连接中断，服务端可能已经处理并计费，不自动重发
    "replay_missing",  # 封存记录里没有这个请求，绝不改为在线调用
)
UNSENT = ("unsupported", "denied", "budget_exhausted", "not_sent", "replay_missing")  # 发送次数可以为零的，仅这几种
STATUSES = ("ok", "abstained", "tool_calls", *FAILURES)


def _need(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _given(text: str | None) -> bool:
    return text is not None and bool(text.strip())


def _labels(names: tuple[str, ...]) -> None:
    _need(all(map(_given, names)), "来源与证据标识不能空白，没有证据时用空元组")


def _natural(*counts: int | None) -> None:
    _need(all(n is None or n >= 0 for n in counts), "用量、费用、次数与等待不能为负")


@dataclass(frozen=True)
@strict
class ModelRef:
    provider: str
    model_id: str  # 请求时写的名称，可能是别名；实际服务版本见 GenerationResult.served_version
    deployment: str | None = None
    pinned: bool = False  # 已核实 model_id 就是固定版本，不是别名

    def __post_init__(self):
        _need(self.provider in PROVIDERS and bool(self.model_id), "供应商未知或缺少模型标识")


@dataclass(frozen=True)
@strict
class Question:
    """要预测的事件。states 互斥且完备，次序固定；二元任务恰两个状态，首个为正类。异常结算须作为单独状态列出，或写明以正常结算为条件。"""

    event: str
    direction: str  # 正类或各状态的文字定义，例如“收盘指数不低于门槛”
    rule_version: str
    resolves_at_ns: int
    states: tuple[str, ...]

    def __post_init__(self):
        _need(all((self.event, self.direction, self.rule_version)), "问题不完整")
        _need(len(self.states) >= 2 and all(self.states) and len(set(self.states)) == len(self.states), "状态须至少两个、非空且不重名")

    def digest(self) -> str:
        return _digest(self)


@dataclass(frozen=True)
@strict
class Forecast:
    """概率分布、单一类别、弃权三者恰居其一。只给类别的，只能用于分类统计，不能送入概率评分。"""

    question_digest: str
    probabilities: tuple[float, ...] | None = None  # 与 Question.states 同序
    choice: str | None = None
    abstain_reason: str | None = None
    evidence_ids: tuple[str, ...] = ()
    rationale: str = ""  # 简短、可核查的公开依据，不是推理过程

    def __post_init__(self):
        _need([x is not None for x in (self.probabilities, self.choice, self.abstain_reason)].count(True) == 1, "概率、类别、弃权须恰有其一")
        _need(self.probabilities is not None or _given(self.choice) or _given(self.abstain_reason), "类别与弃权原因不能空白，缺失写 None，三者恰居其一")
        _labels(self.evidence_ids)
        if self.probabilities is not None:
            _need(all(0 <= p <= 1 for p in self.probabilities), "概率不在 0 到 1 之间")
            _need(abs(math.fsum(self.probabilities) - 1) <= TOLERANCE, "概率之和不为一")

    def check(self, question: Question) -> None:
        _need(self.question_digest == question.digest(), "预测回答的不是这个问题")
        _need(self.probabilities is None or len(self.probabilities) == len(question.states), "概率个数与状态表不符")
        _need(self.choice is None or self.choice in question.states, "类别不在状态表内")


@dataclass(frozen=True)
@strict
class Text:
    text: str
    sources: tuple[str, ...]  # 数据来源标识。提示模板、合成夹具也各有自己的来源；改写与汇总沿用原来源
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self):
        _need(bool(self.sources), "内容须写明来源")
        _labels(self.sources + self.evidence_ids)


@dataclass(frozen=True)
@strict
class ToolCall:
    """模型提出的请求，由宿主核对后执行；arguments 为 JSON 对象原文。"""

    call_id: str
    name: str
    arguments: str


@dataclass(frozen=True)
@strict
class ToolResult:
    call_id: str
    name: str
    content: str
    sources: tuple[str, ...]
    evidence_ids: tuple[str, ...] = ()
    is_error: bool = False

    def __post_init__(self):
        _need(bool(self.sources), "工具结果须写明来源")
        _labels(self.sources + self.evidence_ids)


@dataclass(frozen=True)
@strict
class Native:
    """模型这一轮的原生输出，同一家模型的下一轮须原样带回。可能含加密推理，所以不打印、不落盘。"""

    provider: str
    payload: str = field(repr=False)


ROLES = {"user": (Text,), "assistant": (Text, ToolCall), "tool": (ToolResult,)}


@dataclass(frozen=True)
@strict
class Message:
    role: str
    parts: tuple[Text | ToolCall | ToolResult, ...]
    native: Native | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        allowed = ROLES.get(self.role, ())
        _need(bool(self.parts) and all(isinstance(p, allowed) for p in self.parts), f"角色 {self.role} 不能包含这些内容")
        _need(self.native is None or self.role == "assistant", "只有模型的角色才有原生输出")


@dataclass(frozen=True)
@strict
class ToolSpec:
    name: str
    description: str
    parameters: str  # JSON Schema 原文


@dataclass(frozen=True)
@strict
class Sampling:
    """为空即不发送，由供应商取默认。模型不支持某项时在发送前拒绝，不静默丢弃。"""

    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = None
    effort: str | None = None  # 推理力度，只用三家共有的三档

    def __post_init__(self):
        _need(self.effort in (None, "low", "medium", "high"), "推理力度只能是 low、medium、high")

    @property
    def requested(self) -> tuple[str, ...]:
        return tuple(k for k, v in asdict(self).items() if v is not None)


@dataclass(frozen=True)
@strict
class Limits:
    """单次预测的上限，涵盖重试与工具循环。整个实验的预算由宿主另行扣减。"""

    max_output_tokens: int = 4096  # 每次调用
    timeout_ns: int = 60 * 10**9  # 每次调用
    max_attempts: int = 1
    max_tool_rounds: int = 0
    max_tool_calls: int = 0
    max_cost_microusd: int = 0
    max_requests: int | None = None  # 整次预测的请求数与词元数，含重试与工具循环；空即只受实验与样本预算约束
    max_tokens: int | None = None

    def __post_init__(self):
        _need(min(self.max_output_tokens, self.timeout_ns, self.max_attempts) > 0 and min(self.max_tool_rounds, self.max_tool_calls, self.max_cost_microusd) >= 0, "上限不合理")
        _need(min(self.max_requests or 0, self.max_tokens or 0) >= 0, "上限不合理")


@dataclass(frozen=True)
@strict
class GenerationRequest:
    """单模型与多智能体共用的输入。question 要预测，response_schema 要其他结构化结果，都为空则要文本。

    decision_time_ns 是输入截止；issued_at_ns 是这一请求在该时间线上发出的时刻；deadline_ns 之后才可用的答案不计。
    exploratory 为历史补算：时间线是过去的，耗时用真实耗时，结果始终带探索标记。
    """

    request_id: str  # 逻辑请求标识，重试沿用，据此去重
    task_id: str
    sample_id: str
    environment: str
    decision_time_ns: int
    issued_at_ns: int
    deadline_ns: int
    model: ModelRef
    messages: tuple[Message, ...]
    prompt_version: str
    snapshot_id: str
    permission_digest: str
    system: Text | None = None
    question: Question | None = None
    response_schema: str | None = None
    require_evidence: bool = True  # 未弃权的预测须引用证据。无论是否要求，引用的都须在请求中可见
    tools: tuple[ToolSpec, ...] = ()
    sampling: Sampling = Sampling()
    limits: Limits = Limits()
    agent_id: str = "single"
    round: int = 0
    exploratory: bool = False

    def __post_init__(self):
        names = (self.request_id, self.task_id, self.sample_id, self.environment, self.prompt_version, self.snapshot_id, self.permission_digest, self.agent_id)
        _need(all(map(_given, names)) and bool(self.messages), "请求不完整")
        _need(self.decision_time_ns <= self.issued_at_ns <= self.deadline_ns, "截止、发出与决策的时刻次序不对")
        _need(self.question is None or self.deadline_ns <= self.question.resolves_at_ns, "截止晚于事件期限")
        _need(self.question is None or self.response_schema is None, "只能要求一种输出")
        _need(len({t.name for t in self.tools}) == len(self.tools), "工具重名")
        _need(self.round >= 0, "轮次不能为负")

    @property
    def labelled(self) -> tuple[Text | ToolResult, ...]:
        """带来源的全部内容。"""
        parts = [p for m in self.messages for p in m.parts if not isinstance(p, ToolCall)]
        return (*([self.system] if self.system else []), *parts)

    @property
    def sources(self) -> tuple[str, ...]:
        return tuple(sorted({s for p in self.labelled for s in p.sources}))

    @property
    def evidence_ids(self) -> tuple[str, ...]:
        return tuple(sorted({e for p in self.labelled for e in p.evidence_ids}))

    def extends(self, first: GenerationRequest) -> bool:
        """是否只在 first 之后接上模型与工具的对话，其余完全相同，且发出不早于它。"""
        n = len(first.messages)
        same = replace(self, messages=first.messages, issued_at_ns=first.issued_at_ns) == first
        return same and self.messages[:n] == first.messages and all(m.role != "user" for m in self.messages[n:]) and self.issued_at_ns >= first.issued_at_ns

    @property
    def tool_evidence(self) -> tuple[tuple[str, str], ...]:
        """宿主执行的工具返回的（证据标识, 来源）。"""
        rows = [p for m in self.messages for p in m.parts if isinstance(p, ToolResult)]
        return tuple(dict.fromkeys((e, s) for p in rows for e in p.evidence_ids for s in p.sources))

    def digest(self) -> str:
        """缓存与封存记录的键。不含逻辑标识、发出时刻与原生输出，其余任一不同都是另一个请求。"""
        return _digest(self, drop=("request_id", "issued_at_ns"))

    def fingerprint(self) -> str:
        """连同逻辑标识与发出时刻，用来核对重投的是不是同一个请求。"""
        return _digest(self)


@dataclass(frozen=True)
@strict
class Usage:
    """供应商未给出即为空，不按零处理。input 含缓存命中部分，output 含推理部分。"""

    input_tokens: int | None
    output_tokens: int | None
    cached_input_tokens: int | None = None
    reasoning_tokens: int | None = None

    def __post_init__(self):
        _natural(self.input_tokens, self.output_tokens, self.cached_input_tokens, self.reasoning_tokens)
        for part, whole in ((self.cached_input_tokens, self.input_tokens), (self.reasoning_tokens, self.output_tokens)):
            _need(part is None or whole is None or part <= whole, "分项用量超过总量")

    @property
    def empty(self) -> bool:
        """没有任何已知的正用量。总量未知时也逐项看。"""
        return not any((self.input_tokens, self.output_tokens, self.cached_input_tokens, self.reasoning_tokens))

    @property
    def total(self) -> int | None:
        return None if None in (self.input_tokens, self.output_tokens) else self.input_tokens + self.output_tokens


@dataclass(frozen=True)
@strict
class LastTurn:
    """一次预测最后发送的那一轮，不含正文：结果属于它，它属于原请求。"""

    request_digest: str
    issued_at_ns: int
    sources: tuple[str, ...]
    tool_evidence: tuple[tuple[str, str], ...]

    @classmethod
    def of(cls, turn: GenerationRequest) -> LastTurn:
        return cls(turn.digest(), turn.issued_at_ns, turn.sources, turn.tool_evidence)

    def check(self, request: GenerationRequest) -> None:
        """只在原请求之后接上工具对话：没有工具就与原请求相同，有工具也只会增加来源与证据。"""
        first = LastTurn.of(request)
        _need(request.issued_at_ns <= self.issued_at_ns <= request.deadline_ns, "最后一次发送的时刻不在原请求的发出与截止之间")
        same = (self.request_digest, self.sources, self.tool_evidence) == (first.request_digest, first.sources, first.tool_evidence)
        more = bool(request.tools) and self.request_digest != first.request_digest and set(first.sources) <= set(self.sources) and self.tool_evidence[: len(first.tool_evidence)] == first.tool_evidence
        _need(same or more, "最后一次发送的请求不是原请求的延续")
        _need({s for _, s in self.tool_evidence} <= set(self.sources), "工具证据的来源不在请求的来源之内")

    def record(self) -> dict:
        return _plain(self)

    @classmethod
    def from_record(cls, row: Mapping) -> LastTurn:
        return _build(cls, row)


@dataclass(frozen=True)
@strict
class Origin:
    """复用的结果原本属于哪次请求。"""

    request_id: str
    issued_at_ns: int

    def __post_init__(self):
        _need(_given(self.request_id), "原请求缺少标识")


@dataclass(frozen=True)
@strict
class GenerationResult:
    """用 of 构造，标识、来源、可用时刻一律由请求得出。封存的结果经 from_record 恢复后，同一请求用 check，其他时刻的相同请求用 reuse。"""

    request_digest: str
    request_id: str
    task_id: str
    sample_id: str
    agent_id: str
    round: int
    model: ModelRef
    sources: tuple[str, ...]
    exploratory: bool
    status: str
    issued_at_ns: int  # 本次请求在时间线上发出的时刻
    started_at_ns: int  # 真实时钟
    completed_at_ns: int
    available_at_ns: int  # 在请求时间线上可用的时刻，须与上面各时刻相符
    reason: str | None = None  # 失败的细分原因
    text: str | None = None
    payload: str | None = None  # 按 response_schema 核对过的 JSON 原文
    forecast: Forecast | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    served_version: str | None = None  # 供应商报告的实际版本；只回显了别名时为空，即版本未知
    provider_request_id: str | None = None
    usage: Usage | None = None
    cost_microusd: int | None = None  # 空即未知，不能按免费处理
    attempts: int = 1  # 实际发送的次数；发送之前就被拒绝的为零
    retry_after_ns: int | None = None  # 供应商要求的等待时长，仅限流与过载时有
    tool_evidence: tuple[tuple[str, str], ...] = ()  # 工具循环中取得的（证据标识, 来源），须与宿主执行过的工具结果一致
    origin: Origin | None = None  # 仅复用封存结果时有
    native: Native | None = field(default=None, repr=False, compare=False)

    @classmethod
    def of(cls, request: GenerationRequest, status: str, *, started_at_ns: int, completed_at_ns: int, **fields) -> GenerationResult:
        available = _available(request.exploratory, request.issued_at_ns, started_at_ns, completed_at_ns, None)
        out = cls(request.digest(), request.request_id, request.task_id, request.sample_id, request.agent_id, request.round, request.model, request.sources,
                  request.exploratory, status, request.issued_at_ns, started_at_ns, completed_at_ns, available, **fields)
        out.check(request)
        return out

    def __post_init__(self):
        _need(self.status in STATUSES, f"未知状态 {self.status}")
        _need(_given(self.request_id), "结果缺少请求标识")
        _labels(self.sources)
        _need(self.started_at_ns <= self.completed_at_ns, "完成的时刻早于开始")
        first = self.origin or self
        _need(self.exploratory or self.started_at_ns >= first.issued_at_ns, "开始的时刻早于发出")
        _need(self.available_at_ns == _available(self.exploratory, self.issued_at_ns, self.started_at_ns, self.completed_at_ns, self.origin), "可用时刻与发出、开始、完成的时刻不符")
        _natural(self.cost_microusd, self.attempts, self.retry_after_ns)
        replied = (self.text, self.served_version, self.provider_request_id, self.retry_after_ns)
        nothing = not self.cost_microusd and (self.usage is None or self.usage.empty) and all(x is None for x in replied)
        _need(self.attempts > 0 or (self.status in UNSENT and nothing), "没有发送就没有回复、用量与费用，且只能是未发送的状态")
        _need((self.status == "tool_calls") == bool(self.tool_calls), "工具调用是中间状态，须单独给出")
        _need(self.native is None or self.status == "tool_calls", "原生输出只在工具循环内交接")
        _need((self.status in FAILURES) == _given(self.reason) == (self.reason is not None), "失败须有原因，且只有失败才有")
        _need(self.status in ("ok", "abstained") or (self.forecast is None and self.payload is None), "失败与中间状态不带预测")
        _need((self.status == "abstained") == (self.forecast is not None and self.forecast.abstain_reason is not None), "弃权须与状态一致")

    def check(self, request: GenerationRequest, last: GenerationRequest | None = None) -> None:
        """核对结果确属这次请求，且满足它的截止与证据要求。恢复封存记录后也要调用。

        经过重试或工具循环的，须给出宿主最后一次发送的请求 last：结果属于 last，而 last 只能在原请求之后接上对话。
        新增的来源与证据因此都来自 last 里宿主执行过的工具结果，不能由结果自报。
        """
        if last is not None:
            _need(last.extends(request), "最后一次发送的请求不是原请求的延续")
        self._check(request, LastTurn.of(last) if last else replace(LastTurn.of(request), tool_evidence=()))

    def check_restored(self, request: GenerationRequest, last: LastTurn) -> None:
        """同 check，但最后一轮的正文没有留存，只有它的关联。"""
        last.check(request)
        self._check(request, last)

    def _check(self, request: GenerationRequest, last: LastTurn) -> None:
        _need(self.tool_evidence == last.tool_evidence, "工具证据与宿主执行的工具结果不符")
        mine = (self.request_id, self.issued_at_ns, *self._content())
        theirs = (request.request_id, last.issued_at_ns, last.request_digest, request.task_id, request.sample_id, request.agent_id, request.round, request.model, last.sources, request.exploratory)
        _need(mine == theirs, "结果不属于这个请求")
        self._check_origin(request)
        _need(self.status in FAILURES or self.available_at_ns <= request.deadline_ns, "截止之后的答案不能记为成功，工具请求也不再执行")
        if self.status not in ("ok", "abstained"):
            return
        if request.question is not None:
            _need(self.forecast is not None, "没有得到预测")
            self.forecast.check(request.question)
            _need(set(self.forecast.evidence_ids) <= {*request.evidence_ids, *(e for e, _ in last.tool_evidence)}, "引用了请求中没有的证据")
            _need(bool(self.forecast.evidence_ids) or not request.require_evidence or self.status == "abstained", "预测没有引用证据")
        else:
            _need(self.forecast is None and (self.payload if request.response_schema is not None else self.text) is not None, "没有得到所要求的输出")

    def _content(self) -> tuple:
        return (self.request_digest, self.task_id, self.sample_id, self.agent_id, self.round, self.model, self.sources, self.exploratory)

    def _check_origin(self, request: GenerationRequest) -> None:
        """内容相同的请求共用决策与截止，原请求只能在两者之间发出。原标识是否真有其事，由封存层对照原记录核对。"""
        first = self.origin or self
        _need(request.decision_time_ns <= first.issued_at_ns <= request.deadline_ns, "原请求的发出时刻不在决策与截止之间")

    def reuse(self, request: GenerationRequest) -> GenerationResult:
        """把封存的结果用于内容相同的另一次请求。记下原始归属；可用时刻不早于原来的，也不早于本次发出加原耗时。"""
        _need(self._content() == _content_of(request), "结果不属于这个请求")
        self._check_origin(request)
        origin = self.origin or Origin(self.request_id, self.issued_at_ns)
        available = _available(self.exploratory, request.issued_at_ns, self.started_at_ns, self.completed_at_ns, origin)
        late = {}
        if available > request.deadline_ns and self.status not in FAILURES:
            late = {"status": "late", "reason": "answered_after_deadline", "text": None, "payload": None, "forecast": None, "tool_calls": (), "native": None}
        out = replace(self, request_id=request.request_id, issued_at_ns=request.issued_at_ns, available_at_ns=available, origin=origin, **late)
        out.check(request)
        return out

    @property
    def final(self) -> bool:
        return self.status != "tool_calls"

    def record(self) -> dict:
        """可落盘的部分，不含原生输出。"""
        return _plain(self)

    @classmethod
    def from_record(cls, row: Mapping) -> GenerationResult:
        return _build(cls, row)


def _content_of(request: GenerationRequest) -> tuple:
    return (request.digest(), request.task_id, request.sample_id, request.agent_id, request.round, request.model, request.sources, request.exploratory)


def _available(exploratory: bool, issued_at_ns: int, started_at_ns: int, completed_at_ns: int, origin: Origin | None) -> int:
    """前向结果在完成时可用；历史补算为发出时刻加真实耗时。复用时取原可用时刻与本次发出加原耗时中较晚者。"""
    elapsed = completed_at_ns - started_at_ns
    first = origin.issued_at_ns if origin else issued_at_ns
    original = first + elapsed if exploratory else completed_at_ns
    return max(original, issued_at_ns + elapsed) if origin else original


@dataclass(frozen=True)
@strict
class Capabilities:
    """能力表的一行。缺必需能力时在发送前拒绝，不改参数，也不换模型。"""

    provider: str
    structured_output: bool
    tool_rounds: bool
    sampling: tuple[str, ...]
    usage: bool
    checked_on: str  # 核对官方文档的日期
    docs: tuple[str, ...]

    def missing(self, request: GenerationRequest) -> tuple[str, ...]:
        needs = [("structured_output", request.question is not None or request.response_schema is not None), ("tool_rounds", bool(request.tools))]
        return tuple(k for k, needed in needs if needed and not getattr(self, k)) + tuple(s for s in request.sampling.requested if s not in self.sampling)


class RecordFault(ValueError):
    """封存记录或审计写不下去、读不通，或生成器构造不出来。此后的结果无法复算，须停下整次实验，不当作一次普通失败。"""


class Generator(Protocol):
    """一次模型调用。可能返回 tool_calls；除编程错误外不抛异常。须线程安全。"""

    def generate(self, request: GenerationRequest) -> GenerationResult: ...


class Predictor(Protocol):
    """一次完整预测：权限、外发许可、预算、工具循环与重试都已处理，只返回最终状态。须线程安全，并在截止前返回。"""

    def predict(self, request: GenerationRequest) -> GenerationResult: ...


def _plain(value):
    if is_dataclass(value):
        return {"kind": type(value).__name__} | {k: _plain(getattr(value, k)) for k in value.__dataclass_fields__ if k != "native"}
    return [_plain(v) for v in value] if isinstance(value, tuple) else value


def _digest(value, drop: tuple[str, ...] = ()) -> str:
    # 规范化会把空文本视同缺失、把 1 与 1.0 视同相等；先写成 JSON 文本，逐字区分
    row = {k: v for k, v in _plain(value).items() if k not in drop}
    return digest({"llm/1": json.dumps(row, ensure_ascii=False, sort_keys=True)})


_hints = cache(get_type_hints)


def _build(kind, value):
    if is_dataclass(kind):
        _need(isinstance(value, Mapping) and value.get("kind") == kind.__name__, f"记录不是 {kind.__name__}")
        _need(set(value) - {"kind"} == set(_hints(kind)) - {"native"}, f"{kind.__name__} 记录的字段与约定不符")
        return kind(**{k: _build(_hints(kind)[k], v) for k, v in value.items() if k != "kind"})
    if isinstance(value, list):
        inner = next(a for k in (kind, *get_args(kind)) if getattr(k, "__origin__", None) is tuple for a in get_args(k))
        return tuple(_build(inner, v) for v in value)
    if isinstance(value, Mapping):
        return _build(next(k for k in get_args(kind) if is_dataclass(k)), value)
    return value
