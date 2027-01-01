"""把开发集的一轮任务接到训练与推理：Launcher 就是 kqr.research.devset.describe 所需的 launch。

切分、标签截止与评分都由开发集执行，这里只读本轮训练样本与待答样本的切片，并核对模型确由本轮训练名单得出。
标签之外的结算组合（作废、按比例结算）不作训练目标，计入 Targets.without_target。验证段目前不用于选参或早停。
"""

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from kqr.data.types import DataAccess, FeatureSet, PredictionRow, Slice, UniverseRow
from kqr.learn.artifact import Artifact, runtime
from kqr.learn.linear import SoftmaxLinear
from kqr.learn.predictions import Outcomes, Predictor, abstain, check, prediction
from kqr.learn.tabular import TabularPrep
from kqr.learn.training import Scope, Split, Targets, for_training
from kqr.models.interface import Abstention, Label, Prediction
from kqr.research.devset import Job

Run = Callable[[Sequence[Slice]], np.ndarray]  # 切片 → [样本, 状态] 的概率


@dataclass(frozen=True)
class Round:
    """交给训练函数的全部输入。没有待答样本，也没有它们的任何信息。"""

    scope: Scope
    features: FeatureSet
    samples: tuple[Slice, ...]
    targets: Targets
    states: tuple[str, ...]
    snapshot_id: str
    params: Mapping[str, str]
    seed: int


Fit = Callable[[Round], tuple[Artifact, Run]]


def state_of(named: Sequence[tuple[str, tuple[str, ...]]], labels: Sequence[Label]) -> int | None:
    """结算结果对应第几个状态。含非 yes/no 的结果，或不在状态表内的组合，返回空。"""
    wins = [frozenset(yes) for _, yes in named]
    if len(set(wins)) != len(wins):
        raise ValueError("有两个状态的获胜市场相同，由标签无法区分")
    if any(x.result not in ("yes", "no") for x in labels):
        return None
    won = frozenset(x.ticker for x in labels if x.result == "yes")
    return wins.index(won) if won in wins else None


def table(r: Round) -> tuple[Artifact, Run]:
    """表格基线：只用标量特征的多分类线性模型，缺失值由训练段填补并另给掩码列。"""
    prep = TabularPrep.fit(r.features, r.samples, r.scope)
    model = SoftmaxLinear(len(r.states)).fit(prep.transform(r.samples).take(r.targets.ids).x, r.targets.y, r.targets.weight)
    a = Artifact(
        model_id="table-softmax", output="settlement", states=r.states, unit="", feature_version=r.features.feature_version, fold=r.scope.fold, cutoff_ns=r.scope.cutoff_ns, scope_sha256=r.scope.digest(),
        training_digest=r.targets.digest, training_samples=len(r.targets.ids), snapshot_id=r.snapshot_id, seed=r.seed, config={"path": "table"}, preps={"static": prep.to_json()}, arrays=model.state(),
        code="kqr.learn.launch.table/1", environment=runtime(), ready_at_ns=time.time_ns(), exploratory=any(s.exploratory for s in r.samples),
    )  # fmt: skip
    return a, lambda slices: model.predict(prep.transform(slices).x)


@dataclass
class Launcher:
    """每轮为每个名称训练一个模型并作答。跑完后 artifacts、rows、splits() 可直接交给 predictions.stack。"""

    access: DataAccess
    universe: Mapping[str, UniverseRow]  # 样本 → 全集中的一行
    states: tuple[str, ...]
    outcomes: Outcomes
    fits: Mapping[str, Fit]
    required: tuple[str, ...] = ()  # 缺了就不作答的标量特征；其余缺失由训练段填补并另给掩码列
    artifacts: dict[str, dict[int, Artifact]] = field(default_factory=dict, init=False)
    _rows: dict[str, dict[int, list[PredictionRow]]] = field(default_factory=dict, init=False, repr=False)
    _splits: dict[int, Split] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        if unknown := set(self.required) - {c.name for c in self.access.features.features}:
            raise ValueError(f"必需特征不在清单中: {sorted(unknown)}")

    def __call__(self, job: Job) -> dict[str, dict[str, Prediction | Abstention]]:
        for_training(self.access)
        scope = Scope(job.fold.index, job.fold.fit_time_ns, frozenset(job.training))
        samples = self._read(job.training)
        found = {s.sample.sample_id: state_of(self._named(s), job.training[s.sample.sample_id].labels) for s in samples}
        targets = Targets.of(scope, {s.sample.sample_id: y for s in samples if (y := found[s.sample.sample_id]) is not None and not self._missing(s)}, samples)
        if not targets.ids:
            raise ValueError(f"第 {scope.fold} 轮没有可用的训练目标")
        r = Round(scope, self.access.features, samples, targets, self.states, self.access.snapshot_id, job.params, job.seed)
        fitted = {name: self._fit(name, fit, r) for name, fit in self.fits.items()}  # 全部训练完才读取待答样本
        asked = self._read(job.questions)
        requests, rows = [job.questions[s.sample.sample_id] for s in asked], [self.universe[s.sample.sample_id] for s in asked]
        self._splits[scope.fold] = Split(scope, frozenset(job.questions), {s.sample.sample_id: s.group_id for s in (*samples, *asked)})
        out = {}
        for name, (a, run) in fitted.items():
            given = Predictor(a, run, self.outcomes, lambda s: job.questions[s.sample.sample_id])(asked, mode="out_of_fold")
            made = [abstain(x, reason) if (reason := self._missing(s)) else x for (x, _), s in zip(given, asked, strict=True)]
            if made:
                check(made, asked, output=a.output, outcomes=self.outcomes, now_ns=time.time_ns(), universe=rows, requests=requests, features=self.access.features, model=a)
            self.artifacts.setdefault(name, {})[scope.fold] = a
            self._rows.setdefault(name, {})[scope.fold] = made
            out[name] = {x.sample_id: prediction(x, q, a.card()) for x, q in zip(made, requests, strict=True)}
        return out

    @property
    def rows(self) -> dict[str, list[PredictionRow]]:
        return {name: [x for _, made in sorted(by_fold.items()) for x in made] for name, by_fold in self._rows.items()}

    def splits(self) -> tuple[Split, ...]:
        return tuple(self._splits[k] for k in sorted(self._splits))

    def _missing(self, s: Slice) -> str | None:
        return next((f"missing:{v.name}:{v.reason}" for v in s.values if v.name in self.required and v.value is None), None)

    def _named(self, s: Slice):
        named = self.outcomes(s)
        if tuple(name for name, _ in named) != self.states:
            raise ValueError("样本的状态表与登记的次序不符")
        return named

    def _read(self, wanted: Mapping[str, object]) -> tuple[Slice, ...]:
        found = {s.sample.sample_id: s for s in self.access.slices(sample_ids=frozenset(wanted))} if wanted else {}
        if missing := wanted.keys() - found.keys():
            raise ValueError(f"开发集中有 {len(missing)} 个样本在特征数据里读不到，例如 {min(missing)}")
        return tuple(found[i] for i in wanted)

    def _fit(self, name: str, fit: Fit, r: Round) -> tuple[Artifact, Run]:
        a, run = fit(r)
        made = a.fold, a.cutoff_ns, a.scope_sha256, a.training_digest, a.snapshot_id, a.states
        if made != (r.scope.fold, r.scope.cutoff_ns, r.scope.digest(), r.targets.digest, r.snapshot_id, r.states):
            raise ValueError(f"{name} 的模型不是由这一轮的训练名单、标签与快照得出的")
        if not a.exploratory and any(s.exploratory for s in r.samples):
            raise ValueError(f"{name} 用了探索性样本训练，须标为探索性")
        return a, run
