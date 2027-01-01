"""旧接口与模块之间的薄适配。既有模型、训练与策略的接口都不改，仍可独立使用。"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Protocol

from kqr.data.types import PredictionRow, Slice
from kqr.models.interface import Abstention, ModelCard, Prediction, PredictionRequest, ProbabilityModel, State
from kqr.modules.graph import Plan
from kqr.modules.types import ABSTAINED, Context, Distribution, Envelope, Frozen, Intents, ModuleSpec, Port, Received, Result, Subject, _need, check_payload, check_snapshot, digest
from kqr.replay.api import Decision, Strategy, frozen as deep_frozen
from kqr.replay.record import plain

HELD_IN_INSTANCE = "instance"  # 状态在对象内部，不能导出检查点；每次运行由工厂新建，不跨运行共用


class ModelModule:
    """ProbabilityModel → 模块。输出按支付归并到样本的状态表。

    frozen 由宿主给出。模型卡只有训练信息的截止，说明不了参数何时定下来，所以不给时只能用于探索。
    """

    def __init__(self, model: ProbabilityModel, params: Mapping[str, str] | None = None, *, frozen: Frozen | None = None):
        card = model.card
        self._model, self._card = model, card
        self.spec = ModuleSpec(
            card.model_id, card.model_version, params or {}, (Port("request", "features"),), "distribution",
            fit_time_ns=card.fit_time_ns, frozen=frozen, exploratory=card.exploratory, card_sha256=digest(card),
        )  # fmt: skip

    def run(self, inputs: Mapping[str, tuple[Received, ...]], ctx: Context) -> Result:
        request = inputs["request"][0].envelope.payload
        answer = self._model.predict(request)
        _need(self._model.card == self._card, "模型卡与声明时不同")
        return _result(answer, request, self._card, ctx)


def _result(answer: Prediction | Abstention, request: PredictionRequest, card: ModelCard, ctx: Context) -> Result:
    """既有接口的应答 → 模块结果。应答须由这个请求、这张模型卡得出。"""
    answer.check(request)
    if isinstance(answer, Abstention):
        return Result.abstain(answer.reason, evidence_ids=answer.evidence_ids)
    _need(answer.card == card, "模型卡与声明时不同")
    p = Distribution(ctx.subject.table_sha256, _by_payout(answer.states, ctx.subject), answer.intervals, answer.interval_level)
    return Result.ok(p, evidence_ids=answer.evidence_ids, strata=answer.strata, quality_flags=answer.quality_flags)


class Trained(Protocol):
    """训练产物中本模块用到的部分。"""

    ready_at_ns: int  # 实际训练完的时刻

    def card(self) -> ModelCard: ...


class SlicePredictor(Protocol):
    """kqr.learn 的推理入口：一组切片进，逐样本给出（预测记录, 共用接口的应答）。这里只按形状使用，不导入训练包与张量库。"""

    model: Trained

    def __call__(self, slices: Sequence[Slice], *, mode: str = "offline") -> Sequence[tuple[PredictionRow, Prediction | Abstention]]: ...


class PredictorModule:
    """推理入口 → 模块，直接读切片里的序列。表格与深度模型相同。

    训练样本的决策都早于信息截止，这由训练一侧的拟合隔离保证；截止写进声明，晚于决策即拒绝，所以被预测的样本不可能参与过拟合。
    预测记录只用来核对是否由这份切片得出，不在这里写入；其中的生成时刻是系统时间，不进入结果，重放因此逐字节相同。
    """

    def __init__(self, predictor: SlicePredictor, params: Mapping[str, str] | None = None, *, frozen: Frozen | None = None):
        card = predictor.model.card()
        _need(frozen is None or predictor.model.ready_at_ns <= frozen.at_ns, "冻结早于模型实际训练完成的时刻")
        self._predictor, self._card = predictor, card
        self.spec = ModuleSpec(
            card.model_id, card.model_version, params or {}, (Port("slice", "slice"),), "distribution",
            fit_time_ns=card.fit_time_ns, frozen=frozen, exploratory=card.exploratory, card_sha256=digest(card),
        )  # fmt: skip

    def run(self, inputs: Mapping[str, tuple[Received, ...]], ctx: Context) -> Result:
        given = inputs["slice"][0].envelope.payload
        check_snapshot(given, ctx.snapshot_id)
        [(row, answer)] = self._predictor((given.piece,), mode=ctx.mode)
        _need(self._predictor.model.card() == self._card, "模型卡与声明时不同")
        row.check(given.piece, given.row, given.request, given.features)
        mine = (row.mode, row.model_id, row.model_version, row.train_cutoff_ns)
        _need(mine == (ctx.mode, self._card.model_id, self._card.model_version, self._card.fit_time_ns), "预测记录的方式或模型与声明不同")
        said = (answer.reason, (), {}, None) if isinstance(answer, Abstention) else (None, answer.states, dict(answer.intervals), answer.interval_level)
        _need((row.abstained, row.states, _bounds(row, given.request), row.interval_level) == said, "预测记录与应答不一致")
        return replace(_result(answer, given.request, self._card, ctx), not_before_ns=row.available_at_ns)


def _bounds(row: PredictionRow, request: PredictionRequest) -> dict[str, tuple[float, float]]:
    """记录里各市场的上下界。没有给区间的按单点，与 kqr.learn 转成应答时的规则相同。"""
    if row.intervals or not row.states:
        return {m: (low, high) for m, low, high in row.intervals}
    points = {m: min(1.0, math.fsum(s.probability for s in row.states if m in s.yes_markets)) for m in request.tickers}
    return {m: (p, p) for m, p in points.items()}


class SliceRequest:
    """切片 → 请求，让只读请求的模型与读序列的模型共用一份切片。两者依据同一个请求，组合因此仍可评估。"""

    def __init__(self, params: Mapping[str, str]):
        _need(not params, "没有参数")
        self.spec = ModuleSpec("slice_request", "1", params, (Port("slice", "slice"),), "features")

    def run(self, inputs: Mapping[str, tuple[Received, ...]], ctx: Context) -> Result:
        return Result.ok(inputs["slice"][0].envelope.payload.request)


def _by_payout(states: tuple[State, ...], subject: Subject) -> dict[str, float]:
    """各模型的状态名可以不同，支付相同即同一种结算情形。两边的支付须一一对应，缺少的不补零。"""
    found: dict[object, list[float]] = {}
    for s in states:
        found.setdefault("abnormal" if s.abnormal else frozenset(s.yes_markets), []).append(s.probability)
    table = {"abnormal" if s.abnormal else frozenset(s.yes_markets): s.name for s in subject.states}
    _need(set(found) == set(table), "模型给出的结算情形与样本的状态表不符")
    return {name: min(1.0, math.fsum(found[key])) for key, name in table.items()}


def composite_card(plan: Plan, *, feature_version: str, calibration_version: str = "raw") -> ModelCard:
    """整张图的组合卡，运行之前即确定。参数摘要就是整图摘要，任一成员、接线或冻结时刻改变，卡就不同。

    它只说明这是哪一张图。输出是否由这张图得出，由执行它的宿主写入信封的 card_sha256。
    """
    _need(plan.kind == "distribution", f"只有输出 distribution 的图可以评分，实为 {plan.kind}")
    specs = [n.spec for n in plan.nodes]
    return ModelCard(plan.spec.graph_id, plan.spec.version, calibration_version, feature_version, max((s.fit_time_ns or 0 for s in specs)), params_digest=plan.sha256,
                     exploratory=any(s.exploratory for s in specs))  # fmt: skip


def prediction_of(envelope: Envelope, subject: Subject, request: PredictionRequest, card: ModelCard) -> Prediction | Abstention:
    """概率输出 → 既有评估入口。只接受概率分布；没有区间的写成单点，不声称覆盖率。

    信封须恰好依据这一个请求，并绑定这一张模型卡，弃权与失败也一样；依据了多个请求的组合，须先由研究线合成一个请求再评估。
    既有预测只能引用请求内的证据，所以经其他输入得到的证据只留在信封里。
    """
    _need(envelope.subject_sha256 == subject.sha256, "输出与样本不符")
    check_payload("features", request, subject)
    _need(envelope.requests == (request.digest(),), "输出不是由这个请求得出的")
    _need(envelope.exploratory == request.exploratory, "探索标记与请求不一致")
    _need(envelope.card_sha256 == digest(card), "输出不属于这张模型卡")
    evidence = tuple(e for e in envelope.evidence_ids if e in request.evidence_ids)
    if not envelope.ok:
        return Abstention.answer(request, envelope.reason if envelope.status == ABSTAINED else f"module_{envelope.status}:{envelope.reason}", evidence)
    p = envelope.payload
    _need(isinstance(p, Distribution), f"只有 distribution 可以评分，实为 {type(p).__name__}")
    check_payload("distribution", p, subject)
    states = tuple(State(s.name, p.probabilities[s.name], s.yes_markets, s.abnormal) for s in subject.states)
    point = {t: min(1.0, math.fsum(s.probability for s in states if t in s.yes_markets)) for t in subject.tickers}
    intervals = {t: p.intervals.get(t, (x, x)) for t, x in point.items()}
    level = p.interval_level if set(p.intervals) == set(subject.tickers) else None
    answer = Prediction.answer(request, card=card, states=states, intervals=intervals, interval_level=level, evidence_ids=evidence,
                               strata=envelope.strata, quality_flags=envelope.quality_flags)  # fmt: skip
    answer.check(request)
    return answer


class StrategyModule:
    """既有 Strategy → 模块，行为不变：收到同样的时钟、可见状态、账户视图与参数。

    run_params 在构造时深度冻结，摘要与执行用同一份。策略自己的 config 改变即拒绝运行。frozen 的含义同 ModelModule。
    """

    def __init__(self, strategy: Strategy, params: Mapping[str, str] | None = None, *, run_params: Mapping | None = None, frozen: Frozen | None = None):
        self._strategy, self._run_params = strategy, deep_frozen(run_params or {})
        self._config = digest(plain(strategy.config))
        self.spec = ModuleSpec(
            strategy.strategy_id, strategy.version, params or {}, (), "intents", capabilities=("visible_state", "account_view"),
            state_version=HELD_IN_INSTANCE, frozen=frozen, artifact_sha256=digest([plain(strategy.config), plain(self._run_params)]),
        )  # fmt: skip

    def run(self, inputs: Mapping[str, tuple[Received, ...]], ctx: Context) -> Result:
        _need(digest(plain(self._strategy.config)) == self._config, "策略的配置在构造之后改变")
        d = self._strategy.decide(ctx.clock, ctx.visible, ctx.account, self._run_params)
        if not isinstance(d, Decision):
            raise TypeError("策略没有返回 Decision")
        return Result.ok(Intents(d.intents)) if d.intents else Result.abstain(d.reason)


def decision_of(envelope: Envelope, subject: Subject, orders: str | None) -> Decision:
    """顶层输出 → 回放的决定。须是这个样本、这一时刻的输出；它只是提案，仍由账户、风控与撮合逐项核对。"""
    _need(envelope.subject_sha256 == subject.sha256, "输出与样本不符")
    if not envelope.ok:
        return Decision.abstain(envelope.reason if envelope.status == ABSTAINED else f"module_{envelope.status}:{envelope.reason}")
    _need(isinstance(envelope.payload, Intents), f"只有 intents 可以成为决定，实为 {type(envelope.payload).__name__}")
    check_payload("intents", envelope.payload, subject, orders=orders)
    return Decision(envelope.payload.items)
