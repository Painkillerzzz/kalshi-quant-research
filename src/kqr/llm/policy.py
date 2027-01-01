"""权限：实验开始前登记，运行中不可改。默认全关；没有写明准许的一律拒绝。

读取许可与外发许可分开判定。读取许可取实验、任务、成员三层的交集，各层都要同时准许工具、来源与字段。
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Protocol

from kqr.core.canonical import digest
from kqr.llm.types import GenerationRequest

MODES = ("synthetic", "replay", "online")
AGENT = "agent:"  # 来自其他成员的内容须在原有来源之外再标上发言者


class _Target(Protocol):
    provider: str


@dataclass(frozen=True)
class Scope:
    tools: frozenset[str] = frozenset()
    sources: frozenset[str] = frozenset()
    fields: frozenset[str] = frozenset()  # 写作“来源.字段”

    def __and__(self, other: "Scope") -> "Scope":
        return Scope(self.tools & other.tools, self.sources & other.sources, self.fields & other.fields)


@dataclass(frozen=True)
class Egress:
    """能否把来自某些来源的内容发给某家供应商。来源条款准许外发，与用户批准发给这一家，缺一不可。

    改写、汇总、屏蔽都不改变来源，所以也不产生外发许可。fixture 在本进程内，不算外发。
    """

    licensed: frozenset[str] = frozenset()  # 条款准许发往外部模型的来源
    approved: frozenset[tuple[str, str]] = frozenset()  # 用户批准的（来源, 供应商）

    @classmethod
    def of(cls, sources: Iterable, approved: Iterable[tuple[str, str]]) -> "Egress":
        """由数据清单的来源许可构造。"""
        return cls(frozenset(s.name for s in sources if s.license.allows("external_transfer")), frozenset(approved))

    def denied(self, sources: Iterable[str], member: _Target) -> str | None:
        if member.provider == "fixture":
            return None
        data = {s for s in sources if not s.startswith(AGENT)}
        bad = sorted(s for s in data if s not in self.licensed or (s, member.provider) not in self.approved)
        return "egress:" + (",".join(bad) or "no_source") if bad or not data else None


@dataclass(frozen=True)
class Policy:
    llm_enabled: bool = False  # 关闭时不构造任何生成器，因此不会加载凭据
    mode: str = "synthetic"
    harness_enabled: bool = False  # 关闭时只用请求里明确给出的内容，没有工具；时限、预算、外发、格式核对仍在
    agent_messages: bool = False  # 多智能体通信单独开关
    experiment: Scope = Scope()
    tasks: Mapping[str, Scope] = field(default_factory=dict)
    agents: Mapping[str, Scope] = field(default_factory=dict)
    egress: Egress = Egress()
    online_models: frozenset[tuple[str, str]] = frozenset()  # 用户批准在线调用的（供应商, 模型）

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError("执行方式未知")
        for name in ("tasks", "agents"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    def scope(self, task_id: str, agent_id: str) -> Scope:
        if not self.harness_enabled:
            return Scope()
        return self.experiment & self.tasks.get(task_id, Scope()) & self.agents.get(agent_id, Scope())

    def digest(self) -> str:
        """写入请求，因此权限不同的结果不会互相复用。不含执行方式，封存的在线结果才能在回放中命中。"""

        def scope(s: Scope):
            return [sorted(s.tools), sorted(s.sources), sorted(s.fields)]

        return digest({
            "policy/1": [self.harness_enabled, self.agent_messages], "experiment": scope(self.experiment),
            "tasks": {k: scope(v) for k, v in self.tasks.items()}, "agents": {k: scope(v) for k, v in self.agents.items()},
            "egress": [sorted(self.egress.licensed), sorted(map(list, self.egress.approved))],
        })  # fmt: skip

    def refusal(self, request: GenerationRequest) -> str | None:
        """与工具、外发无关的准入。"""
        model = request.model
        if not self.llm_enabled:
            return "llm_disabled"
        if request.permission_digest != self.digest():
            return "permission_mismatch"
        if self.mode == "synthetic" and model.provider != "fixture":
            return "online_not_enabled"
        if self.mode == "online" and (model.provider, model.model_id) not in self.online_models:
            return "online_not_enabled"
        agents = [p.sources for p in request.labelled if any(s.startswith(AGENT) for s in p.sources)]
        if agents and not self.agent_messages:
            return "agent_messages_disabled"
        return "agent_message_without_source" if any(all(s.startswith(AGENT) for s in x) for x in agents) else None
