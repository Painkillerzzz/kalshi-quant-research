"""模型输出写回统一预测记录，并接到共用概率接口。自研、外部与深度模型走同一条路。

事后补算只能记为 offline 或 out_of_fold。forward 要求模型在决策之前已经训练完，由 PredictionRow 核对；
这些时刻由提交方声明，只能查出自相矛盾，不能证明真实。
"""

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from kqr.data.types import FeatureSet, PredictionRow, Slice, UniverseRow
from kqr.learn.artifact import Artifact
from kqr.learn.training import Split
from kqr.models.interface import Abstention, ModelCard, Prediction, PredictionRequest, State

ABNORMAL = "abnormal"
Outcomes = Callable[[Slice], tuple[tuple[str, tuple[str, ...]], ...]]  # 样本 → 各状态的名称与令其为 YES 的市场，不含异常结算


def _keys(s: Slice) -> dict:
    return {"sample_id": s.sample.sample_id, "snapshot_id": s.snapshot_id, "feature_version": s.feature_version, "group_id": s.group_id, "decision_time_ns": s.sample.decision_time_ns}


def rows(
    slices: Sequence[Slice], model: Artifact, outcomes: Outcomes | None, requests: Sequence[PredictionRequest], values: np.ndarray | None, *, now_ns: int,
    mode: str = "offline", quantiles: tuple[Sequence[str], np.ndarray] | None = None, abnormal: float = 0.0,
) -> list[PredictionRow]:  # fmt: skip
    """values 逐行对应 slices：分类为 [样本, 状态]，以正常结算为条件；数值为 [样本]。异常结算概率由调用方另给。"""
    n = len(slices)
    if (values is not None and values.shape != ((n, len(model.states)) if model.states else (n,))) or (quantiles and (model.states or quantiles[1].shape != (n, len(quantiles[0])))):
        raise ValueError("模型输出的形状与样本或状态表不符")
    shared = {
        "output": model.output, "model_id": model.model_id, "model_version": model.version, "mode": mode, "generated_at_ns": now_ns, "train_cutoff_ns": model.cutoff_ns, "model_ready_at_ns": model.ready_at_ns,
        "available_at_ns": now_ns if mode == "forward" else None, "fold": model.fold if mode == "out_of_fold" else None, "unit": model.unit,
    }  # fmt: skip
    out = []
    for i, (s, asked) in enumerate(zip(slices, requests, strict=True)):
        if s.feature_version != model.feature_version:
            raise ValueError("样本的特征版本与模型不符")
        if model.exploratory and not s.exploratory:
            raise ValueError("探索性训练的模型只能用于探索性样本")
        if not model.states:
            answer = {"value": None if values is None else float(values[i])}
        else:
            named = outcomes(s)
            if tuple(name for name, _ in named) != model.states:
                raise ValueError("样本的状态表与模型输出的次序不符")
            answer = {"states": (*(State(name, float(p) * (1 - abnormal), yes) for (name, yes), p in zip(named, values[i], strict=True)), State(ABNORMAL, abnormal, abnormal=True))}
        if quantiles:
            answer["quantiles"] = tuple(zip(quantiles[0], map(float, quantiles[1][i]), strict=True))
        out.append(PredictionRow(**_keys(s), **shared, **answer, event_ticker=asked.event_ticker, request_digest=asked.digest(), exploratory=s.exploratory))
    return out


def abstain(row: PredictionRow, reason: str) -> PredictionRow:
    return replace(row, states=(), value=None, quantiles=(), intervals=(), interval_level=None, abstained=reason)


def _bound(r: PredictionRow, s: Slice, row: UniverseRow, request: PredictionRequest, features: FeatureSet, output: str, outcomes: Outcomes | None) -> str:
    """核对预测确由这份切片与请求得出，输出列与登记一致。样本键不含快照与特征版本，只对上样本键不够。"""
    who = f"{s.sample.entity} 在 {s.sample.decision_time_ns}"
    if any(getattr(r, k) != v for k, v in _keys(s).items()) or r.exploratory != s.exploratory:
        raise ValueError(f"{who} 的时刻、分组、快照、特征版本或探索标记与样本不符")
    if r.event_ticker != request.event_ticker:
        raise ValueError(f"{who} 的预测事件是 {r.event_ticker}，不是 {request.event_ticker}")
    if r.request_digest != request.digest():
        raise ValueError(f"{who} 的预测不是由这个请求产生的")
    if r.output != output:
        raise ValueError(f"{who} 的预测目标是 {r.output}，不是 {output}")
    if r.states and (outcomes is None or [(x.name, x.yes_markets) for x in r.states if not x.abnormal] != list(outcomes(s))):
        raise ValueError(f"{who} 的状态次序或方向与登记不符")
    r.check(s, row, request, features)
    return who


def _one_event(given: Sequence[PredictionRow]) -> dict[str, PredictionRow]:
    """按样本键建索引。一个样本可含多个事件，混在一起时样本键不唯一，须分开调用。"""
    out: dict[str, PredictionRow] = {}
    for r in given:
        if (old := out.setdefault(r.sample_id, r)).event_ticker != r.event_ticker:
            raise ValueError(f"同一样本混有事件 {old.event_ticker} 与 {r.event_ticker}，须按事件分次处理")
    return out


def check(
    given: Sequence[PredictionRow], slices: Sequence[Slice], *, output: str, outcomes: Outcomes | None, now_ns: int,
    universe: Sequence[UniverseRow], requests: Sequence[PredictionRequest], features: FeatureSet, model: "Artifact | Trained | None",
) -> list[PredictionRow]:  # fmt: skip
    """外部预测入库前的核对，按样本次序返回。没给出的样本记为放弃，留在覆盖分母里。

    一次只核对每个样本的一个事件；含多个事件的样本按事件分次调用。universe 与 requests 逐项对应 slices，取自样本全集与自己发出的请求，不用提交方给的。
    model 为产生这批预测的模型或我方的训练登记；没有登记、用途未知或用过探索性数据的，只能写 None 或照实登记，并只用于探索性样本。
    """
    if not given:
        raise ValueError("没有任何预测")
    by_id = _one_event(given)
    if len(by_id) != len(given):
        raise ValueError("同一样本重复给出预测")
    if unknown := by_id.keys() - {s.sample.sample_id for s in slices}:
        raise ValueError(f"样本键不在给定的全集内: {min(unknown)}")
    if len({(r.model_id, r.model_version) for r in given}) != 1:
        raise ValueError("一次只核对一个模型的一个版本")
    if model and (given[0].model_id, given[0].model_version) != (model.model_id, model.version):
        raise ValueError("预测的模型与登记的不符")
    if model and model.feature_version != features.feature_version:
        raise ValueError("模型登记的特征版本与样本不符")
    out = []
    for s, row, request in zip(slices, universe, requests, strict=True):
        keys, asked = _keys(s), request.digest()
        r = by_id.get(keys["sample_id"])
        if r is None:
            like = replace(given[0], mode="offline", available_at_ns=None, fold=None, train_cutoff_ns=None, model_ready_at_ns=None, generated_at_ns=now_ns)
            r = replace(abstain(like, "not_provided"), **keys, event_ticker=request.event_ticker, request_digest=asked, exploratory=s.exploratory)
            r.check(s, row, request, features)
            out.append(r)
            continue
        who = _bound(r, s, row, request, features, output, outcomes)
        if r.train_cutoff_ns is None:
            raise ValueError(f"{who} 缺少训练截止")
        if model and r.train_cutoff_ns != model.cutoff_ns:
            raise ValueError(f"{who} 的训练截止与登记的不符")
        _formal(model, s, who)
        if model:
            _contract(model, output, tuple(name for name, _ in outcomes(s)) if outcomes else (), model.unit if r.abstained is not None else r.unit)
        if r.mode == "forward" and (model is None or model.ready_at_ns is None or r.model_ready_at_ns != model.ready_at_ns):
            raise ValueError(f"{who} 自报的就绪时刻没有登记可核对，或与登记的不同，不能标为前向预测")
        if model and r.fold is not None and r.fold != model.fold:
            raise ValueError(f"{who} 标为第 {r.fold} 折，登记的模型是第 {model.fold} 折")
        if not max(r.model_ready_at_ns or r.train_cutoff_ns, r.train_cutoff_ns) <= r.generated_at_ns <= now_ns:
            raise ValueError(f"{who} 的生成时间自相矛盾")
        out.append(r)
    return out


@dataclass(frozen=True)
class Trained:
    """外部模型某一折的训练登记，字段与 Artifact 同义。须由我方按发给对方的训练数据与冻结的输出定义登记，不能照抄对方随预测给出的声明。"""

    model_id: str
    version: str
    fold: int
    cutoff_ns: int
    scope_sha256: str  # 实际训练名单的 Scope.digest()
    snapshot_id: str
    feature_version: str
    output: str
    states: tuple[str, ...]  # 输出的次序，不含异常结算。数值输出为空
    unit: str  # 分类输出为空
    exploratory: bool | None = None  # 训练是否用过探索性数据。不知道写 None，与探索性同样处理
    basis: str = ""  # 判为正式、判定就绪的依据，例如我方发出数据的清单摘要、收到模型的记录
    ready_at_ns: int | None = None  # 可核对的就绪时刻，例如我方收到冻结模型的时刻。没有时不能用于前向预测

    def __post_init__(self):
        if bool(self.states) == bool(self.unit):
            raise ValueError("须恰有状态表与数值单位之一")
        if (self.exploratory is False or self.ready_at_ns is not None) and not self.basis.strip():
            raise ValueError("登记为正式训练或登记就绪时刻，须写明依据")
        if self.ready_at_ns is not None and self.ready_at_ns < self.cutoff_ns:
            raise ValueError("就绪早于训练截止")


def _contract(model: Artifact | Trained, output: str, states: tuple[str, ...], unit: str) -> None:
    """行与列须照模型登记的输出定义。版本相符只说明用的是哪个模型，查不出导出时两列写反。"""
    for what, have, want in (("预测目标", model.output, output), ("状态次序", tuple(model.states), states), ("单位", model.unit, unit)):
        if have != want:
            raise ValueError(f"模型登记的{what}是 {have}，与所用的 {want} 不符")


def _formal(model: Artifact | Trained | None, s: Slice, who: str) -> None:
    """正式样本只收确知没有用过探索性数据的模型。行内的探索标记由提交方填写，不足为凭。"""
    if s.exploratory:
        return
    if model is None:
        raise ValueError(f"{who} 没有模型或训练登记，无法核对训练名单与用途，只能用于探索性样本")
    if model.exploratory is not False:
        raise ValueError(f"{who} 的模型用过探索性数据或用途未登记，只能用于探索性样本")


@dataclass(frozen=True)
class Base:
    """二级模型的一组输入列：一个基模型在各折的预测。requests 逐项对应样本。"""

    rows: Sequence[PredictionRow]
    requests: Sequence[PredictionRequest]
    output: str
    columns: tuple[str, ...]  # 冻结的列。分类为不含异常结算的状态名；数值为 "value" 与各分位水平，次序与预测相同
    outcomes: Outcomes | None  # 数值输出为空
    artifacts: Mapping[int, Artifact | Trained] | None  # 折号 → 模型或训练登记，用来核对训练名单与快照。没有时写 None，只能用于探索性样本
    unit: str = ""

    def cells(self, r: PredictionRow, s: Slice) -> list[float]:
        if self.outcomes is not None and tuple(name for name, _ in self.outcomes(s)) != self.columns:
            raise ValueError("状态表与冻结的列不符")
        if r.abstained is not None:
            return [np.nan] * len(self.columns)
        if self.outcomes is not None:
            if not r.states:
                raise ValueError("预测没有状态分布，与冻结的列不符")
            return [x.probability for x in r.states if not x.abnormal]
        if r.unit != self.unit:
            raise ValueError(f"预测的单位是 {r.unit}，不是 {self.unit}")
        found = [*([] if r.value is None else [("value", r.value)]), *r.quantiles]
        if r.states or tuple(name for name, _ in found) != self.columns:
            raise ValueError("预测给出的数值与冻结的列不符")
        return [v for _, v in found]


def stack(bases: Sequence[Base], slices: Sequence[Slice], *, universe: Sequence[UniverseRow], features: FeatureSet, splits: Sequence[Split]) -> np.ndarray:
    """二级模型的输入，形状为 [样本, 各组的列]，放弃写成 NaN。

    只收折外预测。每行都对照同一份切片、请求与冻结的切分，样本键相同而快照、特征版本、折或列不同的一律拒绝。
    没有作答的行不含信息，不要求折号，所以入库时补成的放弃可以直接使用。各模型对同一样本须预测同一事件，放弃的行也一样；请求可以取不同的特征子集。
    """
    by_fold = {x.scope.fold: x for x in splits}
    if not bases or len(by_fold) != len(splits):
        raise ValueError("没有基模型，或折号重复")
    ids, used, events, blocks = [s.sample.sample_id for s in slices], {}, {}, []
    for base in bases:
        by_id = _one_event(base.rows)
        if len(set(ids)) != len(ids) or by_id.keys() != set(ids) or len(base.rows) != len(ids):
            raise ValueError("各模型的样本键须与样本完全一致")
        if len({r.model_id for r in base.rows}) > 1:
            raise ValueError("一组列只能来自一个模型")
        for a in (base.artifacts or {}).values():
            if a.feature_version != features.feature_version:
                raise ValueError("模型登记的特征版本与样本不符")
            _contract(a, base.output, base.columns if base.outcomes else (), base.unit)
        versions, block = {k: a.version for k, a in (base.artifacts or {}).items()}, []
        for s, row, request in zip(slices, universe, base.requests, strict=True):
            r = by_id[s.sample.sample_id]
            who = _bound(r, s, row, request, features, base.output, base.outcomes)
            if (event := events.setdefault(r.sample_id, r.event_ticker)) != r.event_ticker:
                raise ValueError(f"{who} 在各模型中不是同一事件: {event} 与 {r.event_ticker}")
            if r.abstained is None or r.mode == "out_of_fold":
                _held_out(r, s, by_fold, base.artifacts, versions, who)
                if used.setdefault(r.sample_id, r.fold) != r.fold:
                    raise ValueError(f"{who} 在各模型中不是同一折")
            block.append(base.cells(r, s))
        blocks.append(np.array(block, np.float64).reshape(len(ids), len(base.columns)))
    return np.concatenate(blocks, axis=1)


def _held_out(r: PredictionRow, s: Slice, splits: Mapping[int, Split], artifacts: Mapping[int, Artifact | Trained] | None, versions: dict[int, str], who: str) -> None:
    if r.mode != "out_of_fold":
        raise ValueError(f"{who} 不是折外预测")
    if (split := splits.get(r.fold)) is None:
        raise ValueError(f"{who} 的折号 {r.fold} 不在冻结的切分中")
    if r.sample_id not in split.held or split.groups[r.sample_id] != s.group_id:
        raise ValueError(f"{who} 不在第 {r.fold} 折的测试段，或分组与切分不符")
    if r.train_cutoff_ns != split.scope.cutoff_ns:
        raise ValueError(f"{who} 的训练截止与第 {r.fold} 折不符")
    if artifacts is None:
        _formal(None, s, who)
    else:
        if (a := artifacts.get(r.fold)) is None or (a.model_id, a.fold, a.cutoff_ns) != (r.model_id, r.fold, r.train_cutoff_ns):
            raise ValueError(f"{who} 没有对应的模型")
        if a.scope_sha256 != split.scope.digest():
            raise ValueError(f"第 {r.fold} 折模型的训练名单与冻结的切分不符")
        if a.snapshot_id != s.snapshot_id:
            raise ValueError(f"第 {r.fold} 折模型由另一份快照训练")
        _formal(a, s, who)
    if versions.setdefault(r.fold, r.model_version) != r.model_version:
        raise ValueError(f"{who} 的模型版本与第 {r.fold} 折的不同")


def prediction(r: PredictionRow, request: PredictionRequest, card: ModelCard) -> Prediction | Abstention:
    """接到共用接口，供评分与回放使用。没有区间依据时上下界等于概率、名义覆盖率为空。"""
    if r.request_digest != request.digest():
        raise ValueError("预测不是由这个请求产生的")
    if (r.model_id, r.model_version, r.train_cutoff_ns) != (card.model_id, card.model_version, card.fit_time_ns):
        raise ValueError("模型卡与预测所用的模型不符")
    if r.abstained is not None:
        return Abstention.answer(request, r.abstained)
    if not r.states:
        raise ValueError("数值预测不能直接当作概率")
    given = {m: (low, high) for m, low, high in r.intervals}
    points = {m: min(1.0, math.fsum(x.probability for x in r.states if m in x.yes_markets)) for m in request.tickers}
    return Prediction.answer(
        request, card=card, states=r.states, intervals={m: given.get(m, (p, p)) for m, p in points.items()}, interval_level=r.interval_level, evidence_ids=tuple(sorted(request.evidence_ids)),
    )  # fmt: skip


@dataclass(frozen=True)
class Predictor:
    """推理入口，单样本与批量相同：一组切片进，逐样本给出（预测记录, 共用接口的应答）。

    run 只做数值计算，返回 [样本, 状态] 的概率。时钟在 run 返回之后才读，晚到的结果不会写成准时。
    """

    model: Artifact
    run: Callable[[Sequence[Slice]], np.ndarray]
    outcomes: Outcomes
    request: Callable[[Slice], PredictionRequest]
    clock: Callable[[], int] = time.time_ns

    def __call__(self, slices: Sequence[Slice], *, mode: str = "offline") -> list[tuple[PredictionRow, Prediction | Abstention]]:
        if not slices:
            return []
        asked = [self.request(s) for s in slices]
        p = self.run(slices)
        made = rows(slices, self.model, self.outcomes, asked, p, now_ns=self.clock(), mode=mode)
        return [(r, prediction(r, q, self.model.card())) for r, q in zip(made, asked, strict=True)]
