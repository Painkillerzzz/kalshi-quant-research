"""串行调度。一次 execute 处理一个样本、一个决策时刻。

时间线是串行的：节点的开始时刻不早于决策时刻与前一节点的结束时刻。事后计算不读系统时钟，耗时取配置值与封存实测值中较长者，
所以结果可逐字节重现；前向运行由调用方给出时钟。截止与用量上限由全部上级共用，进入子图不会重置。

Python 内无法中断正在运行的模块：超时的结果作废，但它占用的时间在前向运行中无法收回。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import dataclass
from functools import cache, cached_property
from types import NoneType

from kqr.book.types import TradeCoverage
from kqr.modules.graph import INPUT, Leaf, Plan, RunSpec, bind
from kqr.modules.types import ABSTAINED, ACCOUNT, DENIED, ERROR, EXPIRED, MISSING, OK, OVER_BUDGET, UNTRACED, Amount, Context, Envelope, Received, Result, Subject, _need, check_payload, check_snapshot, digest, inherited, request_of
from kqr.replay.api import Clock
from kqr.replay.engine import source_sha256

INSTANCE = "instance"  # 状态在模块对象内部
CACHED = "cache:"  # 追踪记录里表示结果来自跨运行的缓存。节点名不含冒号，所以不会混淆
CHECKPOINT = "module-checkpoint/1"
code_version = cache(source_sha256)  # 一个进程内源码不变


@dataclass(frozen=True)
class Outcome:
    plan_sha256: str
    run: RunSpec
    envelopes: Mapping[str, Envelope]  # 节点路径 → 信封，含失败的
    trace: tuple[dict, ...]  # 每个节点一行，按执行次序
    used: Amount  # 本次实际计入的外部消耗，未知的按预留全额
    output: Envelope
    order: int | None  # 这是会话从空状态开始的第几次执行；从检查点恢复的为空。不计入摘要，只用来判断能否单凭记录重放
    previous: str | None  # 同一会话此前全部执行的累积摘要，见 chained，第一次为空。同样不计入摘要

    @cached_property
    def sha256(self) -> str:
        return digest([self.plan_sha256, self.run, self.envelopes, self.trace, self.used])


def chained(previous: str | None, outcome: Outcome) -> str:
    """从起点到这一次的累积摘要。状态可能来自任何一次更早的执行，而最近一次的可见结果未必反映出来，所以须覆盖全部历史。"""
    return digest([previous, outcome.sha256])


class _Watched:
    """可见状态的只读转接，记下读过什么。时刻已由回放绑定，模块问不到未来。"""

    def __init__(self, state, exploratory: bool):
        self._state, self._exploratory = state, exploratory
        self.reads: list[list] = []
        self.evidence: set[str] = set()
        self.sources: set[str] = set()
        self.unproven = False

    def as_of(self, entity, *, max_age_ns, min_tier="V2"):
        if min_tier == "V3":
            _need(self._exploratory, "没有可见时间证据的内容只能用于探索")
            self.unproven = True
        a = self._state.as_of(entity, max_age_ns=max_age_ns, min_tier=min_tier)
        self._answer(entity[1], list(entity), a, {}, max_age_ns=max_age_ns, min_tier=min_tier)
        return a

    def trades(self, market, *, since_ns=None):
        rows = self._state.trades(market, since_ns=since_ns)
        ids = [getattr(r, "evidence_id", None) for r in rows]
        self._note("trades", [["trades", market, since_ns], ids, None], ids)
        return rows

    def trade_coverage(self, market):
        a = self._state.trade_coverage(market)
        self._answer("trades", ["trade_coverage", market], a, {"value": TradeCoverage})  # 迟到的争议会缩短时段而主证据不变，所以连同取值一起记
        return a

    def _answer(self, kind: str, query: list, a, more: dict[str, type], **asked) -> None:
        """公开协议只承诺 value、reason、evidence_id、related_evidence。其余没有给出或类型不符的列入 unknown，不补值，也不让节点出错。"""
        wanted = {"available_at_ns": int, "detail": str} | more
        given = {k: getattr(a, k) for k, t in wanted.items() if isinstance(getattr(a, k, ...), (t, NoneType))}
        rest = {**asked, "related_evidence": a.related_evidence, **given, "unknown": tuple(sorted(wanted.keys() - given.keys()))}
        self._note(kind, [query, a.evidence_id, a.reason, rest], (a.evidence_id, *a.related_evidence))

    def _note(self, kind: str, row: list, ids) -> None:
        self.reads.append(row)
        self.evidence |= {i for i in ids if i}
        self.sources.add(f"visible:{kind}")


class _Meter:
    """整次运行与各层复合模块的用量。"""

    def __init__(self, run: RunSpec):
        self.limits, self.used = {"": run.limits}, {"": Amount()}

    def scopes(self, leaf: Leaf) -> list[str]:
        for g in leaf.groups:
            self.limits.setdefault(g.path, g.limits)
            self.used.setdefault(g.path, Amount())
        return ["", *(g.path for g in leaf.groups)]

    def allows(self, leaf: Leaf) -> bool:
        return all((self.used[s] + leaf.node.limits).fits(self.limits[s]) for s in self.scopes(leaf))

    def charge(self, leaf: Leaf, amount: Amount) -> None:
        for s in self.scopes(leaf):
            self.used[s] += amount


class Session:
    """一张图的一次运行，可跨多个决策时刻。模块对象与状态只属于这次运行。

    cache 是可选的结果缓存，由调用方持有，可跨运行共用。version 为代码版本，缺省取本仓库源码的摘要；模块在仓库之外时须自行给出。checkpoint 取自另一个 Session 的同名方法。
    """

    def __init__(self, plan: Plan, run_id: str, *, now: Callable[[], int] | None = None, cache: MutableMapping[str, Envelope] | None = None,
                 version: str | None = None, checkpoint: Mapping | None = None):  # fmt: skip
        self.plan, self.run_id = plan, run_id
        self._now, self._cache, self._code = now, cache, version or code_version()
        self._modules = {n.path: plan.registry.build(n.node.module, n.node.version, n.node.params) for n in plan.nodes}
        for n in plan.nodes:
            _need(self._modules[n.path].spec == n.spec, f"{n.path} 的声明与编译时不同")
        self._stateful = any(n.spec.state_version for n in plan.nodes)
        self._states: dict[str, str] = {}
        self._origins: dict[str, tuple[tuple[str, ...], bool]] = {}  # 有状态节点历次依据过的来源与探索标记。状态里可能留着旧内容，所以只增不减
        self._ready: dict[str, int] = {}  # 有状态节点的状态最早可读的时刻。下一决策时刻可以更早，那时须等待
        self._tentative: set[str] = set()  # 状态经探索运行改写过的节点，只能继续用于探索
        self._order: int | None = 0
        self._previous: str | None = None
        self._lost: set[str] = set()  # 对象内部的状态被过期的运行改变过，无法退回，不再使用
        self._last_ns: int | None = None
        if checkpoint is not None:
            self._restore(checkpoint)

    # 状态

    def checkpoint(self) -> dict:
        held = [n.path for n in self.plan.nodes if n.spec.state_version == INSTANCE]
        _need(not held, f"状态在对象内部，不能导出检查点: {held}")
        return {"schema": CHECKPOINT, "plan_sha256": self.plan.sha256, "run_id": self.run_id, "code": self._code, "decision_time_ns": self._last_ns, "states": dict(self._states), "ready": dict(self._ready), "tentative": sorted(self._tentative),
                "origins": {k: [list(s), x] for k, (s, x) in self._origins.items()}}  # fmt: skip

    def _restore(self, saved: Mapping) -> None:
        mine = self.checkpoint()
        _need(set(saved) == set(mine) and all(saved[k] == mine[k] for k in ("schema", "plan_sha256", "run_id", "code")), "检查点不属于这张图、这份代码或这次运行")
        self._states, self._last_ns = dict(saved["states"]), saved["decision_time_ns"]
        self._ready, self._tentative, self._order = dict(saved["ready"]), set(saved["tentative"]), None
        self._origins = {k: (tuple(s), x) for k, (s, x) in saved["origins"].items()}

    # 执行

    def execute(self, run: RunSpec, *, visible=None, account=None) -> Outcome:
        _need(run.run_id == self.run_id, "不属于这次运行")
        _need((run.mode == "forward") == (self._now is not None), "恰在前向运行时须给出时钟")
        bind(self.plan, run)
        t = run.decision_time_ns
        _need(not self._stateful or self._last_ns is None or t > self._last_ns, "有状态的图，决策时刻只能向前")
        self._last_ns, order = t, self._order
        self._order = None if order is None else order + 1
        step = _Step(self, run, visible, account)
        for leaf in self.plan.nodes:
            step.visit(leaf)
        outcome = Outcome(self.plan.sha256, run, step.done, tuple(step.trace), step.meter.used[""], step.done[self.plan.output], order, self._previous)
        if self._stateful:
            self._previous = chained(self._previous, outcome)
        return outcome


class _Step:
    """一个决策时刻的执行。"""

    def __init__(self, session: Session, run: RunSpec, visible, account):
        self.s, self.run, self.visible, self.account = session, run, visible, account
        self.done: dict[str, Envelope] = {}
        self.trace: list[dict] = []
        self.shared: dict[str, tuple[str, Envelope]] = {}  # 缓存键 → （首次运行的节点，信封）
        self.group_end: dict[str, int] = {}
        self.meter = _Meter(run)
        self.cursor = run.decision_time_ns
        self.external = {INPUT + i.name: (run.inputs[i.name], run.subjects[session.plan.spec.scope_of(i)]) for i in session.plan.spec.inputs}

    def upstream(self, leaf: Leaf) -> dict[str, tuple[Received, ...]]:
        out: dict[str, list[Received]] = {p.name: [] for p in leaf.spec.inputs}
        for port, source, name in leaf.links:
            e, subject = self.external[source] if source in self.external else (self.done[source], self.run.subjects[self.s.plan.node(source).scope])
            out[port].append(Received(name, subject, e))
        return {k: tuple(v) for k, v in out.items()}

    def deadlines(self, leaf: Leaf, begun: int, start: int) -> tuple[int, int]:
        """上级的截止，以及再计入本节点时限之后的截止。等待状态的时间计入各层复合模块，不计入本节点自己的时限。"""
        end = self.run.deadline_ns
        for g in leaf.groups:
            own = end if g.timeout_ns is None else begun + g.timeout_ns
            end = min(end, self.group_end.setdefault(g.path, own))
        return end, end if leaf.node.timeout_ns is None else min(end, start + leaf.node.timeout_ns)

    def visit(self, leaf: Leaf) -> None:
        begun = self.cursor if self.s._now is None else max(self.cursor, self.s._now())
        start = max(begun, self.s._ready.get(leaf.path, begun))  # 等到上一决策时刻写的状态可读
        inputs, subject = self.upstream(leaf), self.run.subjects[leaf.scope]
        above, deadline = self.deadlines(leaf, begun, start)
        row = {"path": leaf.path, "scope": leaf.scope, "module": [leaf.spec.module_id, leaf.spec.version], "deadline_ns": deadline, "seed": self.seed(leaf, subject),
               "upstream": [[p, r.source, r.envelope.sha256] for p, got in inputs.items() for r in got], "shared_from": None, "reserved": None, "reads": []}  # fmt: skip
        write = lambda status, reason, at=begun: self.envelope(leaf, inputs, subject, status, reason, at, at)  # noqa: E731
        key = self.key(leaf, inputs, subject, above, row["seed"])
        if start >= deadline:
            e = write(EXPIRED, "deadline_passed", max(begun, deadline))
        elif (blocked := self.blocked(leaf, inputs)) is not None:
            e = write(*blocked)
        elif (hit := self.lookup(key, leaf)) is not None:
            row["shared_from"], e = hit
            if e.available_at_ns > deadline:
                e = self.envelope(leaf, inputs, subject, EXPIRED, "deadline", start, deadline)
        elif leaf.spec.provider and not leaf.node.limits.calls or not self.meter.allows(leaf):  # 外发须先预留到至少一次调用
            e = write(OVER_BUDGET, "reservation")
        else:
            e = self.call(leaf, inputs, subject, start, deadline, row)
            self.remember(key, leaf, e)
        self.done[leaf.path] = e
        self.cursor = max(self.cursor, e.available_at_ns)
        self.trace.append(row | {"status": e.status, "reason": e.reason, "envelope_sha256": e.sha256, "started_at_ns": e.started_at_ns, "available_at_ns": e.available_at_ns})

    def blocked(self, leaf: Leaf, inputs) -> tuple[str, str] | None:
        """不运行即可得出的失败。"""
        if leaf.path in self.s._lost:
            return ERROR, "state_lost"
        if leaf.path in self.s._tentative and not self.run.exploratory:
            return ERROR, "exploratory_state"
        for p in leaf.spec.inputs:
            bad = [r for r in inputs[p.name] if not r.envelope.ok]
            if bad and not p.tolerant:
                return MISSING, f"upstream:{bad[0].source}:{bad[0].envelope.status}"
            good = len(inputs[p.name]) - len(bad)
            if p.tolerant and good < leaf.node.min_valid[p.name]:
                return ABSTAINED, f"insufficient_valid:{good}/{len(inputs[p.name])}"
        if leaf.spec.provider:
            if "external" not in self.run.permissions.capabilities:
                return DENIED, "external_disabled"
            if leaf.spec.provider not in self.run.permissions.egress:
                return DENIED, f"egress:{leaf.spec.provider}:unlisted"
            found = _sources(inputs) | set(self.kept(leaf)[0]) or {_own(leaf)}  # 没有输入的也能看到样本与市场，须许可它自己
            if extra := sorted(found - set(self.run.permissions.egress[leaf.spec.provider])):
                return DENIED, f"egress:{leaf.spec.provider}:{','.join(extra)}"
        return None

    def call(self, leaf: Leaf, inputs, subject: Subject, start: int, deadline: int, row: dict) -> Envelope:
        spec, node, run = leaf.spec, leaf.node, self.run
        watched = _Watched(self.visible, run.exploratory) if "visible_state" in spec.capabilities else None
        account = self.account if "account_view" in spec.capabilities else None
        ctx = Context(
            run.run_id, leaf.path, subject, start, deadline, run.snapshot_id, row["seed"], Clock(run.decision_time_ns, run.decision_index, run.seed), run.mode, node.limits,
            watched, account, self.s._states.get(leaf.path), run.permissions.order_environment,
        )  # fmt: skip
        try:
            result = self.s._modules[leaf.path].run(inputs, ctx)
            if not isinstance(result, Result):
                result = Result.failed("bad_output", used=None)
        except Exception as e:  # noqa: BLE001 一个模块出错不中断整张图；只记类型，消息里可能有输入内容。Halt 不在此列，照常向上抛出
            result = Result.failed(type(e).__name__, used=None)
        actual = node.limits if result.used is None else result.used
        self.meter.charge(leaf, actual)
        row["reserved"], row["reads"] = node.limits, watched.reads if watched else []
        finish = start + max(result.elapsed_ns, node.duration_ns)
        if self.s._now is not None:
            finish = max(self.s._now(), start + result.elapsed_ns)
        status, reason = self.judge(leaf, inputs, subject, result, watched)
        if result.not_before_ns is not None and result.not_before_ns > finish:
            status, reason = ERROR, "not_yet_available"
        if not actual.fits(node.limits):
            status, reason = OVER_BUDGET, "used_more_than_reserved"
        if finish > deadline:
            status, reason, finish = EXPIRED, "deadline", deadline
            if spec.state_version == INSTANCE:
                self.s._lost.add(leaf.path)
        commits = result.state is not None and status in (OK, ABSTAINED)
        if commits:
            self.s._states[leaf.path] = result.state
        if commits or spec.state_version == INSTANCE:
            self.s._ready[leaf.path] = finish
            if run.exploratory:
                self.s._tentative.add(leaf.path)
        e = self.envelope(leaf, inputs, subject, status, reason, start, finish, result, watched, account)
        if spec.state_version:  # 失败或过期也记：对象内部的状态可能已经改变
            self.s._origins[leaf.path] = e.sources, e.exploratory
        return e

    def kept(self, leaf: Leaf) -> tuple[tuple[str, ...], bool]:
        return self.s._origins.get(leaf.path, ((), False))

    def judge(self, leaf: Leaf, inputs, subject: Subject, result: Result, watched) -> tuple[str, str | None]:
        if result.status == ERROR:
            return ERROR, result.reason
        if result.state is not None and leaf.spec.state_version in (None, INSTANCE):
            return ERROR, "undeclared_state"
        known = {e for got in inputs.values() for r in got for e in r.envelope.evidence_ids} | (watched.evidence if watched else set())
        if set(result.evidence_ids) - known:
            return ERROR, "unknown_evidence"
        if result.status == OK:
            try:
                check_payload(leaf.spec.output, result.payload, subject, orders=self.run.permissions.order_environment)
                check_snapshot(result.payload, self.run.snapshot_id)
                _need(self.run.exploratory or not getattr(result.payload, "exploratory", False), "只能用于探索")
                _need(leaf.spec.output != "quantity" or result.payload.unit == leaf.spec.unit, "单位不符")
            except ValueError:
                return ERROR, "bad_output"
        return result.status, result.reason

    def envelope(self, leaf, inputs, subject, status, reason, start, finish, result: Result | None = None, watched=None, account=None) -> Envelope:
        ok = status == OK
        evidence = set(result.evidence_ids) if result and status in (OK, ABSTAINED) else set()
        if status in (OK, ABSTAINED) and not evidence:  # 没有逐条引用时，依据就是读过的内容；有结果的还含全部有效上游
            evidence = set(watched.evidence) if watched else set()
            evidence |= {e for got in inputs.values() for r in got if ok and r.envelope.ok for e in r.envelope.evidence_ids}
        carried = inherited(subject, [r for got in inputs.values() for r in got], leaf.spec, result)
        kept, unproven = self.kept(leaf)
        found = {*carried["sources"], *kept, *(watched.sources if watched else ()), *((ACCOUNT,) if account is not None else ())}
        carried["sources"] = tuple(sorted(found or {_own(leaf)}))  # 什么都没有读的节点，来源就是它自己
        carried["exploratory"] |= unproven or bool(watched and watched.unproven)
        if ok and (request := request_of(result.payload)) is not None:  # 改写出的请求另算一个，原请求仍留在依据里
            carried["requests"] = tuple(sorted({*carried["requests"], request.digest()}))
            carried["exploratory"] |= result.payload.exploratory
        seen = [[p, r.source, r.envelope.sha256] for p, got in inputs.items() for r in got]
        return Envelope(
            leaf.spec.module_id, leaf.spec.version, leaf.spec.sha256, digest([seen, watched.reads if watched else [], _account_digest(account)]), subject.sha256, status, start, finish, finish,
            result.payload if ok else None, reason, tuple(sorted(evidence)), used=result.used if result else Amount(), **carried,
        )  # fmt: skip

    # 共享与缓存

    def seed(self, leaf: Leaf, subject: Subject) -> int:
        return int(digest([self.run.seed, subject.sha256, leaf.spec.sha256, leaf.node.replica])[:15], 16)

    def key(self, leaf: Leaf, inputs, subject: Subject, above: int, seed: int) -> str | None:
        """任一条件不同即不同。读可见状态、账户或自身状态的结果不能只凭输入判断是否相同，一律不共享。"""
        spec, n = leaf.spec, leaf.node
        if spec.state_version or {"visible_state", "account_view"} & set(spec.capabilities):
            return None
        seen = [[p, r.source, r.envelope.sha256] for p, got in inputs.items() for r in got]
        egress = self.run.permissions.egress.get(spec.provider, ()) if spec.provider else ()
        return digest([spec.sha256, self.s._code, seen, subject.sha256, self.run.snapshot_id, egress, self.run.permissions.order_environment, seed, n.replica, self.run.mode, self.run.exploratory, self.run.decision_index, above, n.timeout_ns, n.duration_ns, n.limits, n.min_valid])

    def across_runs(self, leaf: Leaf) -> bool:
        """模块可以声明结果还取决于键里没有的条件（如本次的封存文件与准入名单），这样的结果不跨运行共用。"""
        return self.s._cache is not None and getattr(self.s._modules[leaf.path], "reusable", True)

    def lookup(self, key: str | None, leaf: Leaf) -> tuple[str, Envelope] | None:
        if key in self.shared:
            return self.shared[key]
        if key is not None and self.across_runs(leaf) and key in self.s._cache:
            e = self.s._cache[key]
            if self.run.exploratory or not e.exploratory:  # 缓存由调用方持有，命中时再核对资格，不合即当作没有
                return CACHED, e
        return None

    def remember(self, key: str | None, leaf: Leaf, e: Envelope) -> None:
        if key is None:
            return
        self.shared[key] = leaf.path, e
        if self.across_runs(leaf) and e.status in (OK, ABSTAINED):  # 失败只在本次运行内共享，下次可以重试
            self.s._cache[key] = e


def _own(leaf: Leaf) -> str:
    return f"module:{leaf.spec.module_id}"


def _sources(inputs) -> set[str]:
    """含无效上游的来源：失败的原因里也可能带着它看过的内容。"""
    return {s for got in inputs.values() for r in got for s in r.envelope.sources or (UNTRACED,)}


def _account_digest(account) -> str | None:
    if account is None:
        return None
    try:
        return digest(account)
    except TypeError:
        return "undigested"  # 账户视图含不能写成 JSON 的对象，输入摘要因此不能证明账户相同
