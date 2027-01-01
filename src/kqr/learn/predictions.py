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
from kqr.learn.training import Scope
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


def check(
    given: Sequence[PredictionRow], slices: Sequence[Slice], *, output: str, outcomes: Outcomes | None, now_ns: int,
    universe: Sequence[UniverseRow], requests: Sequence[PredictionRequest], features: FeatureSet,
) -> list[PredictionRow]:  # fmt: skip
    """外部预测入库前的核对，按样本次序返回。没给出的样本记为放弃，留在覆盖分母里。

    一次只核对每个样本的一个事件；含多个事件的样本按事件分次调用。universe 与 requests 逐项对应 slices，取自样本全集与自己发出的请求，不用提交方给的。
    """
    if not given:
        raise ValueError("没有任何预测")
    by_id = {r.sample_id: r for r in given}
    if len(by_id) != len(given):
        raise ValueError("同一样本重复给出预测")
    if unknown := by_id.keys() - {s.sample.sample_id for s in slices}:
        raise ValueError(f"样本键不在给定的全集内: {min(unknown)}")
    if len({(r.model_id, r.model_version) for r in given}) != 1:
        raise ValueError("一次只核对一个模型的一个版本")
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
        who = f"{s.sample.entity} 在 {s.sample.decision_time_ns}"
        if any(getattr(r, k) != v for k, v in keys.items()) or r.exploratory != s.exploratory:
            raise ValueError(f"{who} 的时刻、分组、快照、特征版本或探索标记与样本不符")
        if r.event_ticker != request.event_ticker:
            raise ValueError(f"{who} 的预测事件是 {r.event_ticker}，不是 {request.event_ticker}")
        if r.request_digest != asked:
            raise ValueError(f"{who} 的预测不是由这个请求产生的")
        if r.output != output:
            raise ValueError(f"{who} 的预测目标是 {r.output}，不是 {output}")
        if r.states and (outcomes is None or [(x.name, x.yes_markets) for x in r.states if not x.abnormal] != list(outcomes(s))):
            raise ValueError(f"{who} 的状态次序或方向与登记不符")
        if r.train_cutoff_ns is None:
            raise ValueError(f"{who} 缺少训练截止")
        if not (r.model_ready_at_ns or r.train_cutoff_ns) <= r.generated_at_ns <= now_ns:
            raise ValueError(f"{who} 的生成时间自相矛盾")
        r.check(s, row, request, features)
        out.append(r)
    return out


def stack(models: Sequence[Sequence[PredictionRow]], slices: Sequence[Slice], *, scopes: Mapping[int, Scope] | None = None) -> np.ndarray:
    """二级模型的输入，放弃写成 NaN。只收折外预测。

    PredictionRow 已保证训练截止不晚于决策，而训练标签都晚于各自的决策，所以样本不可能参与过拟合；给出 scopes 时再按训练名单核对一遍。
    """
    ids, blocks = [s.sample.sample_id for s in slices], []
    for given in models:
        by_id = {r.sample_id: r for r in given}
        if set(by_id) != set(ids) or len(given) != len(ids):
            raise ValueError("各模型的样本键须与样本完全一致")
        if any(r.mode != "out_of_fold" or r.train_cutoff_ns is None or scopes is not None and r.sample_id in scopes[r.fold].ids for r in given):
            raise ValueError("含训练集拟合值或来历不明的预测，不是折外预测")
        found = [[x.probability for x in r.states if not x.abnormal] or ([] if r.value is None else [r.value]) for r in (by_id[i] for i in ids)]
        width = max(1, *map(len, found))
        blocks.append(np.array([f or [np.nan] * width for f in found], np.float64))
    events = [{r.sample_id: r.event_ticker for r in given} for given in models]
    if any(e != events[0] for e in events):
        raise ValueError("各模型预测的不是同一个事件")
    return np.concatenate(blocks, axis=1)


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
