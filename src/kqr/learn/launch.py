"""把开发集的一轮任务接到训练与推理：Launcher 就是 kqr.research.devset.describe 所需的 launch。

切分、标签截止与评分都由开发集执行，这里只读本轮训练样本与待答样本的切片，并核对模型确由本轮训练名单得出。
标签之外的结算组合（作废、按比例结算）不作训练目标，计入 Targets.without_target。验证段目前不用于选参或早停。
"""

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from kqr.core.canonical import digest
from kqr.data.types import DataAccess, FeatureSet, PredictionRow, Slice, UniverseRow
from kqr.learn.artifact import Artifact, runtime
from kqr.learn.fixed import fixed
from kqr.learn.linear import SoftmaxLinear
from kqr.learn.predictions import Outcomes, Predictor, abstain, check, prediction
from kqr.learn.tabular import TabularPrep
from kqr.learn.training import Permit, Scope, Split, Tally, Targets, counted, for_training, roster
from kqr.models.interface import Abstention, Label, Prediction, PredictionRequest, TrainingExample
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
    tally: Tally  # 训练须经它登记每一遍用了哪些样本：整张表用 whole，分批用 passing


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
    r.tally.whole(r.targets.ids, r.targets.y, r.targets.weight)
    prep = TabularPrep.fit(r.features, r.samples, r.scope)
    model = SoftmaxLinear(len(r.states)).fit(prep.transform(r.samples).take(r.targets.ids).x, r.targets.y, r.targets.weight)
    a = Artifact(
        model_id="table-softmax", output="settlement", states=r.states, unit="", feature_version=r.features.feature_version, fold=r.scope.fold, cutoff_ns=r.scope.cutoff_ns, scope_sha256=r.scope.digest(),
        training_digest=r.targets.digest, training_samples=len(r.targets.ids), snapshot_id=r.snapshot_id, seed=r.seed, config={"path": "table"}, preps={"static": prep.to_json()}, arrays=model.state(),
        code="kqr.learn.launch.table/1", environment=runtime(), ready_at_ns=time.time_ns(), exploratory=any(s.exploratory for s in r.samples),
    )  # fmt: skip
    return a, lambda slices: model.predict(prep.transform(slices).x)


@dataclass(frozen=True)
class Batch:
    """一次试验的一折，全部模型都作答并核对完才生成。内容只读。"""

    split: Split
    artifacts: Mapping[str, Artifact]
    rows: Mapping[str, tuple[PredictionRow, ...]]

    def __post_init__(self):
        for k in ("artifacts", "rows"):
            object.__setattr__(self, k, fixed(getattr(self, k)))


@dataclass(frozen=True)
class Results:
    """同一次试验已完成的各折，可直接交给 predictions.stack。folds 及其内容只读；下面几个投影每次新建，改动不影响留存。"""

    folds: Mapping[int, Batch]

    def __post_init__(self):
        object.__setattr__(self, "folds", fixed(self.folds))

    @property
    def artifacts(self) -> dict[str, dict[int, Artifact]]:
        return {name: {k: b.artifacts[name] for k, b in self.folds.items()} for name in self._names()}

    @property
    def rows(self) -> dict[str, list[PredictionRow]]:
        return {name: [x for b in self.folds.values() for x in b.rows[name]] for name in self._names()}

    def splits(self) -> tuple[Split, ...]:
        return tuple(b.split for b in self.folds.values())

    def _names(self) -> tuple[str, ...]:
        return tuple(next(iter(self.folds.values())).artifacts) if self.folds else ()


def _trial(job: Job) -> tuple:
    return job.evaluate_on, job.seed, tuple(sorted(job.params.items()))


@dataclass
class Launcher:
    """每轮为每个名称训练一个模型并作答，按试验（评估段、种子、参数）与折整批留存。

    同一试验的同一折重跑时先清掉旧批次，中途失败即没有这一折；别的试验不受影响。
    """

    access: DataAccess
    universe: Mapping[str, UniverseRow]  # 样本 → 全集中的一行
    states: tuple[str, ...]
    outcomes: Outcomes
    fits: Mapping[str, Fit]
    labels_version: str  # 标签库的版本，取自其发布清单，照录进取样记录。这里只能核对标签内容，不能核实这个名称
    required: tuple[str, ...] = ()  # 缺了就不作答的标量特征；其余缺失由训练段填补并另给掩码列
    _done: dict[tuple, dict[int, Batch]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        if not self.labels_version.strip():
            raise ValueError("须写明标签库的版本")
        if unknown := set(self.required) - {c.name for c in self.access.features.features}:
            raise ValueError(f"必需特征不在清单中: {sorted(unknown)}")

    def __call__(self, job: Job) -> dict[str, dict[str, Prediction | Abstention]]:
        self._clear(job)
        for_training(self.access)
        permit = Permit(self.access)

        def still(rows: Sequence[Slice] = ()) -> None:
            """读取对象与用途在一轮之内固定。不给 rows 表示样本已在 _read 核对过环境，此后没有改动。"""
            if self.access is not permit.access:
                raise PermissionError("读取对象在途中被换掉")
            permit(rows)

        scope = Scope(job.fold.index, job.fold.fit_time_ns, frozenset(job.training))
        samples = self._read(job.training, job.groups, still)
        values, excluded = {}, {}
        for s in samples:
            i = s.sample.sample_id
            y = state_of(self._named(s), job.training[i].labels)
            if why := self._missing(s) or ("settlement" if y is None else None):
                excluded.setdefault(why, []).append(i)
            else:
                values[i] = y
        intake = {"read": len(samples), "excluded": counted(excluded), **self._evidence(samples, job.training, scope)}
        targets = Targets.of(scope, values, samples)
        if not targets.ids:
            raise ValueError(f"第 {scope.fold} 轮没有可用的训练目标")
        r = Round(scope, self.access.features, samples, targets, self.states, self.access.snapshot_id, fixed(job.params), job.seed, Tally({}))
        fitted = {name: self._fit(name, fit, r, intake, still) for name, fit in self.fits.items()}  # 全部训练完才读取待答样本
        asked = self._read(job.questions, job.groups, still)
        for s in asked:  # 任何模型作答之前先核对整批，模型读的是整份切片，请求就须列全
            self._same(s, job.questions[s.sample.sample_id])
        requests, rows = [job.questions[s.sample.sample_id] for s in asked], [self.universe[s.sample.sample_id] for s in asked]
        split = Split(scope, frozenset(job.questions), {i: job.groups[i] for i in (*job.training, *job.questions)})
        out, rows_of = {}, {}
        for name, (a, run) in fitted.items():
            still()  # 样本只读入一次，交给每个模型之前都再核对现行许可
            given = Predictor(a, run, self.outcomes, lambda s: job.questions[s.sample.sample_id])(asked, mode="out_of_fold")
            made = [abstain(x, reason) if (reason := self._missing(s)) else x for (x, _), s in zip(given, asked, strict=True)]
            if made:
                check(made, asked, output=a.output, outcomes=self.outcomes, now_ns=time.time_ns(), universe=rows, requests=requests, features=self.access.features, model=a)
            rows_of[name] = tuple(made)
            out[name] = {x.sample_id: prediction(x, q, a.card()) for x, q in zip(made, requests, strict=True)}
        still()
        self._done.setdefault(_trial(job), {})[scope.fold] = Batch(split, {name: a for name, (a, _) in fitted.items()}, rows_of)
        return out

    def results(self, job: Job) -> Results:
        """job 所属试验已完成的各折，按折号排列。没有完成过的报 KeyError。"""
        return Results(dict(sorted(self._done[_trial(job)].items())))

    def _clear(self, job: Job) -> None:
        kept = self._done.pop(_trial(job), {})
        kept.pop(job.fold.index, None)
        if kept:
            self._done[_trial(job)] = kept

    def _only(self) -> Results:
        if len(self._done) > 1:
            raise ValueError("留存了不止一次试验，请用 results(job) 点名")
        return Results(dict(sorted(next(iter(self._done.values()), {}).items())))

    @property
    def artifacts(self) -> dict[str, dict[int, Artifact]]:
        return self._only().artifacts

    @property
    def rows(self) -> dict[str, list[PredictionRow]]:
        return self._only().rows

    def splits(self) -> tuple[Split, ...]:
        return self._only().splits()

    def _missing(self, s: Slice) -> str | None:
        return next((f"missing:{v.name}:{v.reason}" for v in s.values if v.name in self.required and v.value is None), None)

    def _named(self, s: Slice):
        named = self.outcomes(s)
        if tuple(name for name, _ in named) != self.states:
            raise ValueError("样本的状态表与登记的次序不符")
        return named

    def _read(self, wanted: Mapping[str, object], groups: Mapping[str, str], still: Callable[..., None]) -> tuple[Slice, ...]:
        still()
        rows = list(self.access.slices(sample_ids=frozenset(wanted))) if wanted else []
        still(rows)
        roster(s.sample.sample_id for s in rows)
        found = {s.sample.sample_id: s for s in rows}
        if extra := found.keys() - wanted.keys():
            raise ValueError(f"读到 {len(extra)} 个没有要求的样本，例如 {min(extra)}")
        if missing := wanted.keys() - found.keys():
            raise ValueError(f"开发集中有 {len(missing)} 个样本在特征数据里读不到，例如 {min(missing)}")
        source = self.access.snapshot_id, self.access.features.feature_version
        if stale := [i for i in wanted if (found[i].snapshot_id, found[i].feature_version) != source]:
            raise ValueError(f"{len(stale)} 个样本的快照或特征版本与数据集声明的不符，例如 {min(stale)}")
        for s in rows:  # 须含清单的全部列：切片与请求同缺一列时，两者仍会相符
            self.access.features.check(s)
        if moved := [i for i in wanted if found[i].group_id != groups[i]]:
            raise ValueError(f"{len(moved)} 个样本的分组与开发集冻结的不符，例如 {min(moved)}")
        return tuple(found[i] for i in wanted)

    def _same(self, s: Slice, request: PredictionRequest) -> str:
        """切片的全部特征与序列须恰为请求所列，返回请求摘要。只列一部分的请求不收，否则模型会用到没有列出的输入。"""
        i = s.sample.sample_id
        if s.request(self.universe[i], self.access.features).digest() != (asked := request.digest()):
            raise ValueError(f"样本 {i} 的完整输入与开发集冻结的请求不符。请求须列出全部特征与序列，要比较不同特征子集请各建特征清单")
        return asked

    def _evidence(self, samples: Sequence[Slice], training: Mapping[str, TrainingExample], scope: Scope) -> dict:
        """拟合时可见的输入与标签。同一样本键的标签或特征修订后摘要即不同，与读取次序无关。"""
        inputs, labels, groups, latest = [], [], [], 0
        for s in samples:
            i = s.sample.sample_id
            e = training[i]
            asked = self._same(s, e.request)
            if e.group_id != s.group_id:
                raise ValueError(f"训练样本 {i} 的分组与开发集冻结的不符")
            known = e.known_at_ns(exploratory=s.exploratory)
            if known is None or known > scope.cutoff_ns:
                raise ValueError(f"训练样本 {i} 的标签在拟合截止时还不可见")
            latest = max(latest, known)
            inputs.append([i, asked])
            groups.append([i, e.group_id])
            labels.append([i, sorted((asdict(x) for x in e.labels), key=lambda x: x["ticker"])])
        return {"inputs_sha256": digest(sorted(inputs)), "groups_sha256": digest(sorted(groups)), "labels_version": self.labels_version, "labels_sha256": digest(sorted(labels, key=lambda x: x[0])), "labels_latest_ns": latest}

    def _fit(self, name: str, fit: Fit, r: Round, intake: Mapping[str, object], still: Callable[..., None]) -> tuple[Artifact, Run]:
        still()
        a, run = fit(own := replace(r, targets=replace(r.targets), tally=Tally(r.targets.lookup(), still)))  # 各模型各拿一份，互不影响
        made = a.fold, a.cutoff_ns, a.scope_sha256, a.training_digest, a.snapshot_id, a.states
        if made != (r.scope.fold, r.scope.cutoff_ns, r.scope.digest(), r.targets.digest, r.snapshot_id, r.states):
            raise ValueError(f"{name} 的模型不是由这一轮的训练名单、标签与快照得出的")
        if a.feature_version != r.features.feature_version or a.output != "settlement" or a.ready_at_ns > time.time_ns():
            raise ValueError(f"{name} 的模型登记的特征版本、预测对象或就绪时刻与本轮不符")
        if a.seed != r.seed:
            raise ValueError(f"{name} 的模型登记的种子是 {a.seed}，本次试验是 {r.seed}。派生的子种子写进 config，seed 须照本次试验登记")
        if not a.exploratory and any(s.exploratory for s in r.samples):
            raise ValueError(f"{name} 用了探索性样本训练，须标为探索性")
        used = own.tally.settle()
        if a.training_samples != used["used"]:
            raise ValueError(f"{name} 的模型自报的样本数 {a.training_samples} 与实际登记的 {used['used']} 不符")
        everyone = roster(s.sample.sample_id for s in r.samples)
        if bad := [k for k, p in a.preps.items() if p.get("samples_sha256") not in (everyone, used["used_sha256"])]:
            raise ValueError(f"{name} 的预处理器 {'、'.join(bad)} 拟合所用的样本既不是本轮读到的全部，也不是训练实际使用的")
        return replace(a, intake={**intake, **used}), run
