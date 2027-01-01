"""图的配置、模块注册与执行前核对。

compile_graph 只看配置：未注册的模块、类型或单位不符的连接、跨对象的连接、循环、没有用到的节点一律拒绝。
bind 再核对一次运行的实际输入：对象、环境、决策时刻、可见时刻、能力与截止。两步都不运行任何模块。

复合模块就是一个登记过的图。编译时它被展开成带路径的叶节点，例如 ensemble/left/model，
因此嵌套不会绕过任何核对，调度器也只有一种节点。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import MISSING, dataclass, field, fields, replace
from functools import cached_property
from types import UnionType
from typing import get_args, get_origin, get_type_hints

from kqr.core.strict import strict
from kqr.models.interface import PredictionRequest
from kqr.modules.types import ACCOUNT, CAPABILITIES, KINDS, MODES, ORDERS, UNTRACED, Amount, Envelope, Module, ModuleSpec, Payload, Port, Quantity, Scenario, Scenarios, Subject, Target, _need, _plain, _real, _unique, check_payload, check_snapshot, digest, freeze, request_of

MAX_NODES = 256  # 展开后的节点上限，防止嵌套成指数增长
INPUT = "input:"
ENTRIES = ("module", "strategy")  # strategy 表示可作回放入口，输出须为 intents


# ---- 配置 ----


@dataclass(frozen=True)
@strict
class Link:
    port: str
    source: str  # 节点名，或 input:外部输入名


@dataclass(frozen=True)
@strict
class NodeSpec:
    node_id: str
    module: str
    version: str
    params: Mapping[str, str]
    links: tuple[Link, ...]
    scope: str | None = None  # 输出说的是哪个对象；图中只有一个对象时可省略
    min_valid: Mapping[str, int] = field(default_factory=dict)  # tolerant 端口的最低有效数，必须写明
    timeout_ns: int | None = None  # 自本节点开始算起，只会收紧上级的截止
    duration_ns: int = 0  # 事后计算时假定的耗时；前向运行以实测为准
    limits: Amount = Amount()  # 外部消耗的上限。复合模块为其全部子节点合计
    replica: int = 0  # 有意重复的独立运行取不同序号，种子随之不同，也不共用缓存

    def __post_init__(self):
        freeze(self, "params", "min_valid")
        _need(bool(self.node_id and self.module and self.version) and "/" not in self.node_id and ":" not in self.node_id, f"节点名不合法 {self.node_id!r}")
        _need(self.duration_ns >= 0 and (self.timeout_ns is None or self.timeout_ns > 0) and self.replica >= 0, f"节点 {self.node_id} 的时限或序号不合法")


@dataclass(frozen=True)
@strict
class GraphInput:
    name: str
    kind: str
    scope: str | None = None
    unit: str = ""

    def __post_init__(self):
        _need(bool(self.name) and self.kind in KINDS and (self.kind == "quantity") == bool(self.unit), f"外部输入 {self.name!r} 不合法")


@dataclass(frozen=True)
@strict
class GraphSpec:
    """一张静态图。登记之后它就是一个模块：graph_id 与 version 为模块标识，inputs 为端口，output 节点的结果为输出。"""

    graph_id: str
    version: str
    scopes: tuple[str, ...]  # 图中涉及的对象名。绑定时各给出一个 Subject
    inputs: tuple[GraphInput, ...]
    nodes: tuple[NodeSpec, ...]
    output: str
    entry: str = "module"

    def __post_init__(self):
        _need(bool(self.graph_id and self.version and self.nodes and self.scopes) and self.entry in ENTRIES, "图的标识、对象、节点或入口类型不完整")
        _need(_unique(self.scopes) and all(self.scopes), "对象重名")
        _need(_unique(n.node_id for n in self.nodes) and _unique(i.name for i in self.inputs), "节点或外部输入重名")

    def scope_of(self, item: NodeSpec | GraphInput) -> str:
        scope = item.scope if item.scope is not None else self.scopes[0] if len(self.scopes) == 1 else None
        _need(scope in self.scopes, f"{getattr(item, 'node_id', None) or item.name} 没有写明对象，或对象不在图中")
        return scope

    def to_dict(self) -> dict:
        return _plain(self)


def graph_from(row: Mapping) -> GraphSpec:
    """从 JSON 读入。多余或缺少的字段都拒绝，写错的设定不会被静默忽略。"""
    return read(GraphSpec, row, "图")


def read(hint, value, where: str):
    if get_origin(hint) is UnionType:
        options = [h for h in get_args(hint) if h is not type(None)]
        return None if value is None else read(options[0], value, where)
    if get_origin(hint) is tuple:
        _need(isinstance(value, list), f"{where} 须为列表")
        args = get_args(hint)
        if args[-1] is not Ellipsis:
            _need(len(args) == len(value), f"{where} 的长度不符")
            return tuple(read(a, v, where) for a, v in zip(args, value, strict=True))
        return tuple(read(args[0], v, where) for v in value)
    if get_origin(hint) is Mapping:
        _need(isinstance(value, Mapping), f"{where} 须为对象")
        return {k: read(get_args(hint)[1], v, f"{where}.{k}") for k, v in value.items()}
    if isinstance(hint, type) and hasattr(hint, "__dataclass_fields__"):
        _need(isinstance(value, Mapping), f"{where} 须为对象")
        known = {f.name: f for f in fields(hint)}
        required = {n for n, f in known.items() if f.default is MISSING and f.default_factory is MISSING}
        _need(required <= set(value) <= set(known), f"{where} 的字段不符: 缺 {sorted(required - set(value))}，多 {sorted(set(value) - set(known))}")
        hints = get_type_hints(hint)
        return hint(**{k: read(hints[k], v, f"{where}.{k}") for k, v in value.items()})
    return value


# ---- 注册 ----


class Registry:
    """模块只能从这里取得。工厂每次返回新实例，有状态的模块因此不会在两次运行之间共用。"""

    def __init__(self):
        self._items: dict[tuple[str, str], Callable[[Mapping[str, str]], Module] | GraphSpec] = {}

    def add(self, module_id: str, version: str, factory: Callable[[Mapping[str, str]], Module]) -> None:
        self._put(module_id, version, factory)

    def add_graph(self, spec: GraphSpec) -> None:
        self._put(spec.graph_id, spec.version, spec)

    def _put(self, name: str, version: str, item) -> None:
        _need((name, version) not in self._items, f"{name}@{version} 已注册，内容改变须换版本")
        self._items[name, version] = item

    def get(self, name: str, version: str):
        _need((name, version) in self._items, f"{name}@{version} 未注册")
        return self._items[name, version]

    def build(self, name: str, version: str, params: Mapping[str, str]) -> Module:
        module = self.get(name, version)(params)
        spec = module.spec
        _need((spec.module_id, spec.version) == (name, version), f"{name}@{version} 的声明写作 {spec.module_id}@{spec.version}")
        _need(dict(spec.params) == dict(params), f"{name}@{version} 声明的参数与配置不同")
        return module


# ---- 编译 ----


@dataclass(frozen=True)
class Group:
    """一个复合模块实例。它的时限与用量上限由其下全部节点共用。"""

    path: str
    module: str
    version: str  # 与标识分开保存：拼成一段文字时，a@b 的 c 版与 a 的 b@c 版无法区分
    timeout_ns: int | None
    limits: Amount


@dataclass(frozen=True)
class Leaf:
    path: str
    node: NodeSpec
    spec: ModuleSpec
    scope: str
    links: tuple[tuple[str, str, str], ...]  # (端口, 叶节点路径或 input:名称, 所在图内的名称)，按配置次序
    groups: tuple[Group, ...]  # 由外到内
    identity: str  # 只取决于模块、上游与重复序号，与节点名称和所在子图无关

    def row(self) -> dict:
        n = self.node
        return {"path": self.path, "module": self.spec.sha256, "scope": self.scope, "links": self.links, "min_valid": n.min_valid, "timeout_ns": n.timeout_ns, "duration_ns": n.duration_ns,
                "limits": n.limits, "replica": n.replica, "groups": self.groups}  # fmt: skip


@dataclass(frozen=True)
class Plan:
    """展开并核对过的图，节点已按依赖排序。摘要随任一子模块的版本、参数、接线、时限与上限改变。"""

    spec: GraphSpec
    registry: Registry
    nodes: tuple[Leaf, ...]
    output: str

    @cached_property
    def sha256(self) -> str:
        s = self.spec
        return digest({"graph": [s.graph_id, s.version, s.entry], "scopes": s.scopes, "inputs": s.inputs, "nodes": [n.row() for n in self.nodes], "output": self.output})

    @cached_property
    def composites(self) -> Mapping[str, str]:
        """各复合模块实例的路径 → 摘要。含自己与其下每一层的标识和版本，所以内层换版本，各层祖先都随之改变。"""
        found: dict[str, list] = {}
        for n in self.nodes:
            for depth, g in enumerate(n.groups):
                found.setdefault(g.path, []).append(n.row() | {"groups": n.groups[depth:]})
        return {path: digest(rows) for path, rows in found.items()}

    def graphs(self) -> tuple[GraphSpec, ...]:
        """本图用到的全部复合模块的配置，去重后按标识排列，末项为本图。"""
        found: dict[tuple[str, str], GraphSpec] = {}

        def walk(spec: GraphSpec) -> None:
            for n in spec.nodes:
                item = self.registry.get(n.module, n.version)
                if isinstance(item, GraphSpec) and (n.module, n.version) not in found:
                    found[n.module, n.version] = item
                    walk(item)

        walk(self.spec)
        return (*(found[k] for k in sorted(found)), self.spec)

    @property
    def kind(self) -> str:
        return self.node(self.output).spec.output

    def node(self, path: str) -> Leaf:
        return next(n for n in self.nodes if n.path == path)


def compile_graph(spec: GraphSpec, registry: Registry) -> Plan:
    leaves: dict[str, Leaf] = {}
    ends = {INPUT + i.name: (INPUT + i.name, i.kind, i.unit, spec.scope_of(i)) for i in spec.inputs}
    output, kind, _, _ = _expand(spec, registry, "", ends, {s: s for s in spec.scopes}, (), ((spec.graph_id, spec.version),), leaves)
    _need(spec.entry != "strategy" or kind == "intents", "回放入口的输出须为 intents")
    return Plan(spec, registry, tuple(leaves.values()), output)


End = tuple[str, str, str, str]  # 展开后的来源、类型、单位、最外层图中的对象名


def _expand(spec: GraphSpec, registry: Registry, prefix: str, inputs: Mapping[str, End], scopes: Mapping[str, str], groups: tuple[Group, ...], stack: tuple, leaves: dict[str, Leaf]) -> End:
    """从输出节点倒着走，先展开依赖，因此 leaves 的次序就是执行次序。"""
    nodes, done, active = {n.node_id: n for n in spec.nodes}, dict(inputs), set()
    _need(spec.output in nodes, f"输出节点 {spec.output} 不存在")

    def end(name: str, user: str) -> End:
        if name in done:
            return done[name]
        _need(name in nodes, f"{user} 的来源 {name} 不存在")
        _need(name not in active, f"{prefix}{name} 在循环依赖之中")
        active.add(name)
        node = nodes[name]
        _need(_unique(node.links), f"{prefix}{name} 重复接入同一来源")
        found = [(link, end(link.source, name)) for link in node.links]
        active.discard(name)
        done[name] = _place(node, found)
        return done[name]

    def same(source: str) -> str:
        return leaves[source].identity if source in leaves else source

    def _place(node: NodeSpec, found: list[tuple[Link, End]]) -> End:
        path, scope = prefix + node.node_id, scopes[spec.scope_of(node)]
        item = registry.get(node.module, node.version)
        if isinstance(item, GraphSpec):
            return _inline(item, node, path, scope, found)
        module = registry.build(node.module, node.version, node.params).spec
        _check_links(path, module.inputs, found, scope)
        for p in module.inputs:
            n, need = sum(link.port == p.name for link, _ in found), node.min_valid.get(p.name)
            _need((need is not None) == p.tolerant and (need is None or 1 <= need <= n), f"{path} 的端口 {p.name} 的最低有效数须恰在 tolerant 端口写明，且在 1 与接入数之间")
        _need(set(node.min_valid) <= {p.name for p in module.inputs}, f"{path} 的最低有效数写给了没有的端口")
        _need("external" in module.capabilities or node.limits == Amount(), f"{path} 没有外部调用能力，不得预留外部消耗")
        identity = digest([module.sha256, node.replica, scope, [(link.port, same(e[0])) for link, e in found]])
        for p in module.inputs:
            _need(_unique(same(e[0]) for link, e in found if link.port == p.name), f"{path}.{p.name} 接入了内容相同的节点，独立重复须写不同的 replica")
        _need(len(leaves) < MAX_NODES, f"展开后超过 {MAX_NODES} 个节点")
        leaves[path] = Leaf(path, node, module, scope, tuple((link.port, e[0], link.source) for link, e in found), groups, identity)
        return path, module.output, module.unit, scope

    def _inline(inner: GraphSpec, node: NodeSpec, path: str, scope: str, found: list[tuple[Link, End]]) -> End:
        key = (inner.graph_id, inner.version)
        _need(key not in stack, f"{path} 与上层的图循环包含")
        _need(not node.params and not node.min_valid and not node.duration_ns and not node.replica, f"{path} 是复合模块，参数、最低有效数、耗时与重复序号须写在其内部节点")
        out_scope = inner.scope_of(next(n for n in inner.nodes if n.node_id == inner.output)) if inner.output in {n.node_id for n in inner.nodes} else ""
        _check_links(path, tuple(Port(i.name, i.kind, i.unit, cross=inner.scope_of(i) != out_scope) for i in inner.inputs), found, scope)
        mapped = {out_scope: scope}
        for link, e in found:
            name = inner.scope_of(next(i for i in inner.inputs if i.name == link.port))
            _need(mapped.setdefault(name, e[3]) == e[3], f"{path} 的对象 {name} 同时接到了不同对象")
        _need(set(mapped) == set(inner.scopes), f"{path} 有对象无法由输入确定: {sorted(set(inner.scopes) - set(mapped))}")
        ends = {INPUT + link.port: e for link, e in found}
        return _expand(inner, registry, path + "/", ends, mapped, (*groups, Group(path, node.module, node.version, node.timeout_ns, node.limits)), (*stack, key), leaves)

    result = end(spec.output, "输出")
    _need(set(nodes) <= set(done), f"有节点没有用到: {sorted(prefix + n for n in set(nodes) - set(done))}")
    return result


def _check_links(path: str, ports: tuple[Port, ...], found: list[tuple[Link, End]], scope: str) -> None:
    known = {p.name: p for p in ports}
    for link, (source, kind, unit, theirs) in found:
        _need(link.port in known, f"{path} 没有端口 {link.port}")
        p = known[link.port]
        _need((kind, unit) == (p.kind, p.unit), f"{path}.{link.port} 需要 {p.kind} {p.unit}，{source} 给出 {kind} {unit}")
        _need(p.cross or theirs == scope, f"{path}.{link.port} 跨对象连接: 需要 {scope}，{source} 属于 {theirs}")
    for p in ports:
        sources = [e[0] for link, e in found if link.port == p.name]
        _need(bool(sources), f"{path} 的端口 {p.name} 没有接入")
        _need(p.many or len(sources) == 1, f"{path} 的端口 {p.name} 只接受一个来源")
        _need(_unique(sources), f"{path} 的端口 {p.name} 重复接入同一来源")


# ---- 一次运行 ----


@dataclass(frozen=True)
@strict
class Permissions:
    """宿主授予的能力。默认什么都不给。"""

    capabilities: tuple[str, ...] = ()
    egress: Mapping[str, tuple[str, ...]] = field(default_factory=dict)  # 供应商 → 可以发给它的数据来源。没有列出的一律拒绝
    order_environment: str | None = None  # 意图与撤单须属于的委托环境；没有写明即不接受意图

    def __post_init__(self):
        freeze(self, "egress")
        _need(set(self.capabilities) <= set(CAPABILITIES), "未知的能力")
        _need(not {ACCOUNT, UNTRACED} & {s for v in self.egress.values() for s in v}, "账户信息与来源不明的内容不得外发")
        _need(self.order_environment is None or self.order_environment in {x for v in ORDERS.values() for x in v}, f"不接受委托环境 {self.order_environment}")


@dataclass(frozen=True)
@strict
class RunSpec:
    """一次运行的全部外部条件。一个样本、一个决策时刻。"""

    run_id: str
    subjects: Mapping[str, Subject]  # 对象名 → 实际对象
    inputs: Mapping[str, Envelope]  # 外部输入名 → 信封，用 Envelope.given 构造
    deadline_ns: int
    snapshot_id: str
    seed: int
    decision_index: int = 0  # 回放中的决策序号
    mode: str = "offline"
    permissions: Permissions = Permissions()
    limits: Amount = Amount()  # 整次运行的外部消耗上限，嵌套不会重置
    exploratory: bool = False

    def __post_init__(self):
        freeze(self, "subjects", "inputs")
        _need(bool(self.run_id and self.snapshot_id) and self.mode in MODES, "运行标识不完整或方式未知")

    @property
    def decision_time_ns(self) -> int:
        return next(iter(self.subjects.values())).decision_time_ns


def bind(plan: Plan, run: RunSpec) -> None:
    """运行任何模块之前的最后核对。"""
    spec = plan.spec
    _need(set(run.subjects) == set(spec.scopes), "给出的对象与图不一致")
    subjects = list(run.subjects.values())
    _need(len({(s.environment, s.decision_time_ns) for s in subjects}) == 1, "各对象须属于同一环境与同一决策时刻")
    _need(_unique(s.sha256 for s in subjects), "两个对象名指向同一对象")
    _need(run.deadline_ns > run.decision_time_ns, "截止须晚于决策时刻")
    _need(set(run.inputs) == {i.name for i in spec.inputs}, "给出的外部输入与图不一致")
    for i in spec.inputs:
        e, subject = run.inputs[i.name], run.subjects[spec.scope_of(i)]
        _need(e.subject_sha256 == subject.sha256, f"输入 {i.name} 说的不是对象 {spec.scope_of(i)}")
        _need(e.available_at_ns <= run.decision_time_ns, f"输入 {i.name} 在决策之后才可用")
        _need(run.exploratory or not e.exploratory, f"输入 {i.name} 只能用于探索")
        if e.ok:
            check_payload(i.kind, e.payload, subject, orders=run.permissions.order_environment)
            check_snapshot(e.payload, run.snapshot_id)
            _need(i.kind != "quantity" or e.payload.unit == i.unit, f"输入 {i.name} 的单位不符")
    if any(n.spec.output == "intents" for n in plan.nodes) or any(i.kind == "intents" for i in spec.inputs):
        _need(run.permissions.order_environment in ORDERS[subjects[0].environment], f"行情环境 {subjects[0].environment} 的意图不能进入委托环境 {run.permissions.order_environment}")
    _check_sources(plan, run)
    for n in plan.nodes:
        local = set(n.spec.capabilities) - {"external"}  # 关闭外部调用不影响本地节点：该节点在执行时记为 denied，由上层按最低有效数处理
        _need(local <= set(run.permissions.capabilities), f"{n.path} 需要的能力没有授予: {n.spec.capabilities}")
        _need(n.spec.fit_time_ns is None or n.spec.fit_time_ns <= run.decision_time_ns, f"{n.path} 的拟合用到决策之后的信息")
        _need(run.exploratory or n.spec.frozen_by(run.decision_time_ns), f"{n.path} 不能证明在决策时已经冻结，只能用于探索")
        _need(run.exploratory or not n.spec.exploratory, f"{n.path} 只能用于探索")


def _check_sources(plan: Plan, run: RunSpec) -> None:
    """编译时只知道输入的名称，这里按实际内容再核对一次：同一来源不得换个名称重复计入，组合的上游须是它的成员。"""
    inputs = {INPUT + i.name: i for i in plan.spec.inputs}
    identity = {name: _identity(name, run.inputs[i.name]) for name, i in inputs.items()}
    scope = {name: plan.spec.scope_of(i) for name, i in inputs.items()} | {n.path: n.scope for n in plan.nodes}
    for n in plan.nodes:
        for p in n.spec.inputs:
            _need(_unique(identity[source] for port, source, _ in n.links if port == p.name), f"{n.path}.{p.name} 接入的多个输入其实是同一来源")
        identity[n.path] = digest([n.spec.sha256, n.node.replica, n.scope, [(port, identity[source]) for port, source, _ in n.links]])
        if members := run.subjects[n.scope].members:
            known = {x.sha256 for x in (run.subjects[n.scope], *members)}
            _need(all(run.subjects[scope[source]].sha256 in known for _, source, _ in n.links), f"{n.path} 的上游不是组合的成员")


def _identity(name: str, e: Envelope) -> str:
    """外部输入的来源身份。取得时刻、用量与各处的排列次序都不算；没有有效结果的不会被计入，各自独立。"""
    if not e.ok:
        return name
    if (request := request_of(e.payload)) is not None:
        return digest(_ordered(request))
    return digest([e.module_id, e.module_version, e.config_sha256, e.subject_sha256, _ordered(e.payload), e.evidence_ids, e.sources, e.requests])


def _ordered(payload: Payload) -> Payload:
    """把没有先后含义的列表排成固定次序。意图的先后有含义，不动。"""
    if isinstance(payload, PredictionRequest):
        features = (replace(f, evidence_ids=tuple(sorted(set(f.evidence_ids))), value=None if f.value is None else _real(f.value)) for f in payload.features)
        return replace(payload, markets=tuple(sorted(payload.markets, key=lambda m: m.ticker)), features=tuple(sorted(features, key=lambda f: f.name)))
    if isinstance(payload, Scenarios):
        return replace(payload, items=tuple(sorted((Scenario(_real(x.probability), tuple(sorted(x.outcomes))) for x in payload.items), key=lambda x: (x.outcomes, x.probability))))
    if isinstance(payload, Target):
        return replace(payload, positions=tuple(sorted(payload.positions)))
    if isinstance(payload, Quantity):
        return replace(payload, value=_real(payload.value), quantiles=tuple((q, _real(x)) for q, x in payload.quantiles))
    return payload
