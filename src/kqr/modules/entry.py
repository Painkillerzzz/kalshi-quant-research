"""把一张图接到既有入口：回放的 Strategy，与研究评估的 ProbabilityModel。两处的接口都没有改动。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

from kqr.models.interface import Abstention, Prediction, PredictionRequest
from kqr.modules.adapters import composite_card, decision_of, prediction_of
from kqr.modules.graph import Permissions, Plan, RunSpec
from kqr.modules.run import Outcome, Session
from kqr.modules.types import Amount, Envelope, SliceInput, StateDef, Subject, _need, _plain, digest, request_of
from kqr.replay.api import Clock, Decision, VisibleState
from kqr.replay.engine import ReplayConfig, ReplayResult, replay


READ_ONLY = ("visible_state", "account_view")  # 回放入口本来就交给策略的两项，只读


@dataclass(frozen=True)
class Prepared:
    """一个决策时刻的样本与外部输入，由研究线从可见状态构建。"""

    subjects: Mapping[str, Subject]
    inputs: Mapping[str, Envelope]
    snapshot_id: str


Prepare = Callable[[Clock, VisibleState, Mapping], Prepared | str]  # 返回文本表示这一刻没有样本，即放弃原因


class GraphStrategy:
    """声明为回放入口的图。每次回放新建一个，状态与已执行的结果都属于这一次。

    全部计算须在 compute_budget_ns 之内完成，到时未完即放弃；它不得超过回放假定的计算延迟，由 replay_graph 核对。
    """

    def __init__(self, plan: Plan, prepare: Prepare, *, run_id: str, prepare_version: str, compute_budget_ns: int,
                 permissions: Permissions, limits: Amount = Amount(), exploratory: bool = False):  # fmt: skip
        _need(plan.spec.entry == "strategy", "只有声明为 strategy 的图可以作回放入口")
        _need(compute_budget_ns > 0 and bool(prepare_version), "须给出计算时限与样本构建的版本")
        needed = {c for n in plan.nodes for c in n.spec.capabilities} - {"external"}
        _need(needed <= set(permissions.capabilities), f"需要的能力没有授予: {sorted(needed)}")
        _need(permissions.order_environment is not None, "须指定委托环境")
        unknown = [n.path for n in plan.nodes if n.spec.frozen is None and not n.spec.frozen_by(0)]
        _need(exploratory or not unknown, f"冻结时刻未知，只能用于探索: {unknown}")
        self.strategy_id, self.version = plan.spec.graph_id, plan.spec.version
        self._scope = plan.node(plan.output).scope
        self.compute_budget_ns, self.outcomes = compute_budget_ns, []
        self._session, self._prepare, self._permissions, self._limits, self._exploratory = Session(plan, run_id), prepare, permissions, limits, exploratory
        self.config = {
            "plan_sha256": plan.sha256, "graphs": [g.to_dict() for g in plan.graphs()], "modules": {n.path: n.spec.sha256 for n in plan.nodes}, "run_id": run_id,
            "prepare_version": prepare_version, "compute_budget_ns": compute_budget_ns, "permissions": _plain(permissions), "limits": _plain(limits), "exploratory": exploratory,
        }  # fmt: skip

    def decide(self, clock: Clock, state: VisibleState, account: object, params: Mapping) -> Decision:
        ready = self._prepare(clock, state, params)
        if isinstance(ready, str):
            return Decision.abstain(ready)
        run = RunSpec(
            self._session.run_id, ready.subjects, ready.inputs, clock.now_ns + self.compute_budget_ns, ready.snapshot_id, clock.seed, clock.decision_index,
            permissions=self._permissions, limits=self._limits, exploratory=self._exploratory,
        )  # fmt: skip
        _need(run.decision_time_ns == clock.now_ns, "样本的决策时刻与回放不符")
        outcome = self._session.execute(run, visible=state, account=account)
        self.outcomes.append(outcome)
        return decision_of(outcome.output, run.subjects[self._scope], self._permissions.order_environment)


def replay_graph(config: ReplayConfig, events, sources, strategy: GraphStrategy, venue, account, **kw) -> ReplayResult:
    """与 replay 相同，只多核对一项：图可以用的时间不得超过回放为它计入的计算延迟。"""
    _need(strategy.compute_budget_ns <= config.latency.compute_ns, f"图的计算时限 {strategy.compute_budget_ns} 超过回放假定的计算延迟 {config.latency.compute_ns}")
    return replay(config, events, sources, strategy, venue, account, **kw)


class GraphModel:
    """输出概率的图 → ProbabilityModel，可直接交给既有的登记与评估入口。

    模型卡为整图的组合卡，见 composite_card。图须无状态，且恰有一个 features 或 slice 输入。
    slices 恰在输入为 slice 时给出：按请求取回它所由来的切片，取回的须得出同一个请求。
    """

    def __init__(self, plan: Plan, *, feature_version: str, table: Callable[[PredictionRequest], tuple[StateDef, ...]], sources: tuple[str, ...], snapshot_id: str,
                 budget_ns: int, seed: int = 0, permissions: Permissions = Permissions(), limits: Amount = Amount(), slices: Callable[[PredictionRequest], SliceInput] | None = None):  # fmt: skip
        self.card = composite_card(plan, feature_version=feature_version)
        _need(len(plan.spec.scopes) == 1 and [i.kind for i in plan.spec.inputs] in (["features"], ["slice"]), "图须恰有一个对象与一个 features 或 slice 输入")
        _need((slices is not None) == (plan.spec.inputs[0].kind == "slice"), "恰在输入为 slice 时须给出 slices")
        _need(not any(n.spec.state_version or {"visible_state", "account_view"} & set(n.spec.capabilities) for n in plan.nodes), "评估入口不接受有状态、读可见状态或账户的图")
        self._plan, self._table, self._sources, self._snapshot, self._budget, self._seed = plan, table, sources, snapshot_id, budget_ns, seed
        self._permissions, self._limits, self._session = permissions, limits, Session(plan, f"model:{plan.sha256[:16]}")
        self._slices, self.outcomes = slices, []

    def predict(self, request: PredictionRequest) -> Prediction | Abstention:
        payload = request if self._slices is None else self._slices(request)
        _need(request_of(payload) == request, "取回的切片得不出这个请求")
        sample_id = payload.piece.sample.sample_id if isinstance(payload, SliceInput) else request.digest()
        subject, t = Subject.of(request, sample_id, self._table(request)), request.decision_time_ns
        given = Envelope.given(payload, subject, evidence_ids=tuple(sorted(request.evidence_ids)), sources=self._sources, available_at_ns=t)
        run = RunSpec(
            self._session.run_id, {self._plan.spec.scopes[0]: subject}, {self._plan.spec.inputs[0].name: given}, t + self._budget, self._snapshot, self._seed,
            permissions=self._permissions, limits=self._limits, exploratory=request.exploratory,
        )  # fmt: skip
        outcome = self._session.execute(run)
        self.outcomes.append(outcome)
        answer = replace(outcome.output, card_sha256=digest(self.card))  # 由执行整图的宿主写入，单个节点不能自称代表整图
        return prediction_of(answer, subject, request, self.card)
