"""非盲测开发集：冻结样本与切分、只读导出、描述性比较。

用途是在正式评估的同源核验完成之前，先让研究者比较概率预测。这里的结果一律是描述性的：
- 只含概率评分，没有成交、资金与收益，不给晋级结论，也不能充当开封盲测所需的测试批次；
- 盲测段由登记库给出，样本、请求与标签都不读取，只报数量；
- 先凭不含答案的可知时刻判定整组资格，再按截止时刻逐次读取标签，截止之后的修订也不返回；
- 拟合方每轮只拿到本轮的 Job 或 handout 目录，其中标签都在该轮截止前已知。全量归档 archive 只供评分端；
- 放弃、未结算、无法作答的样本都留在覆盖率分母里，并按原因列数；
- 每次运行逐轮登记，失败也算一次尝试，区间按研究族的全部尝试校正。

能力边界：样本与标签由调用方提供，这里核对时刻、键与一致性，不能证明原始数据没有问题，也不能证明模型没有另读数据。
"""

import json
import math
import os
import shutil
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Protocol

from kqr.core.canonical import digest, sha256
from kqr.core.strict import strict
from kqr.data.types import UniverseRow
from kqr.models.interface import Abstention, Label, Prediction, PredictionRequest, TrainingExample
from kqr.research.experiment import Experiment, Trial
from kqr.research.forecast import CLIP, Days, ScoreSet, compare, evaluate, group_days, named_days, score, score_events
from kqr.research.registry import Opening, Registry
from kqr.research.splits import Allocation, Fold, Unit, allocate
from kqr.research.stats import TooFewBlocks
from kqr.research.trading import text

SCHEMA = "devset/1"
MODEL = "model"
MANIFEST = "devset-manifest.json"
SCENARIO = "descriptive"  # 不是登记的必跑情景，所以这些运行凑不成开封盲测的测试批次
NOT_PREDICTORS = ("no_trade",)

Answers = Mapping[str, Mapping[str, Prediction | Abstention]]  # 预测者 → 样本键 → 应答


@dataclass(frozen=True)
@strict
class Sample:
    """样本全集中的一项：一个事件的一次决策。没有行情、规则不明等无法作答的也要列出，写明原因。"""

    sample_id: str
    series_ticker: str
    event_ticker: str | None  # 当时尚未挂牌的写空，此时须写明无法作答的原因
    group_id: str
    decision_time_ns: int
    tickers: tuple[str, ...]  # 该事件当时已知的全部市场；尚不知道市场的写空，按一项计
    request: PredictionRequest | None
    excluded: str | None = None
    resample_day: str | None = None  # 归入哪一天重采样，例如气候日 2030-01-07；不给则按组内最早的决策

    def __post_init__(self):
        if not (self.sample_id and self.series_ticker and self.group_id) or self.event_ticker == "" or len(set(self.tickers)) != len(self.tickers):
            raise ValueError("样本不完整")
        if (self.request is None) != bool(self.excluded):
            raise ValueError(f"{self.sample_id} 须恰有请求与无法作答的原因之一")
        r = self.request
        if r and (r.series_ticker, r.event_ticker, r.decision_time_ns, r.tickers) != (self.series_ticker, self.event_ticker, self.decision_time_ns, frozenset(self.tickers)):
            raise ValueError(f"{self.sample_id} 与自己的请求不符")

    @classmethod
    def from_universe(cls, row: UniverseRow, request: PredictionRequest | None = None, *, unanswerable: str | None = None, resample_day: str | None = None) -> "Sample":
        """由共享数据入口的样本全集构造，主键、分组与市场名单都以全集为准。

        request 用 kqr.data.types.Slice.request 得到。入选而得不出请求的写 unanswerable，例如条款缺失，仍计入分母。
        """
        if len(row.event_tickers) > 1:
            raise ValueError(f"{row.sample.sample_id} 含多个事件，开发集只评单个事件的样本")
        if row.excluded and unanswerable:
            raise ValueError(f"{row.sample.sample_id} 在全集中已有放弃原因，不另写")
        if request and request.environment != row.sample.environment:
            raise ValueError(f"{row.sample.sample_id} 与请求的环境不同")
        event = row.event_tickers[0] if row.event_tickers else None
        return cls(row.sample.sample_id, row.series_ticker, event, row.group_id, row.sample.decision_time_ns, row.tickers, request, row.excluded or unanswerable, resample_day)

    @property
    def weight(self) -> int:
        return max(1, len(self.tickers))


@dataclass(frozen=True)
class Job:
    """交给拟合与预测一方的一轮任务。没有任何待评分样本的标签。"""

    fold: Fold
    training: Mapping[str, TrainingExample]
    validation: Mapping[str, TrainingExample]  # 评估测试段时给出，供选参与校准；评估验证段时为空
    questions: Mapping[str, PredictionRequest]
    params: Mapping[str, str]
    seed: int
    evaluate_on: str
    groups: Mapping[str, str]  # 样本 → 冻结的分组，含训练、验证与待答样本；切分与评分都按它，拟合的权重也须按它


class Labels(Protocol):
    """标签的来源，即 kqr.data.vault.Vault 的两个方法。"""

    def known_at(self, sample_ids: Iterable[str], *, exploratory: bool = False) -> Mapping[str, int | None]:
        """各样本的结果首次齐备的时刻，不含答案。尚未结算或没有时间证据的为空。"""
        ...

    def scorer(self, known_by_ns: int, *, exploratory: bool = False) -> Callable[[Iterable[str]], Mapping[str, Sequence[Label]]]:
        """返回取标签的函数，只给出截至 known_by_ns（含）已知的最新一版；届时没有结果的样本不返回。"""
        ...


class DevSet:
    """用 freeze 构造。标签只经 job 与评分流出，轮次一律按序号指定，不接受外来的切分。"""

    def __init__(self, experiment: Experiment, samples: tuple[Sample, ...], known: Mapping[str, int | None], limits: Mapping[str, int], read: "_Reader", withheld: Sequence[tuple[str, int, Sample]], opening: Opening):
        """withheld 为没有取用的样本：(原因, 所属组的最早决策, 样本)。"""
        self.experiment, self.samples, self.withheld, self.opening = experiment, {s.sample_id: s for s in samples}, dict(sorted(Counter(reason for reason, *_ in withheld).items())), opening
        self._absent = tuple((reason, first, s.weight) for reason, first, s in withheld)
        self._first: dict[str, int] = {}
        for s in samples:
            self._first[s.group_id] = min(s.decision_time_ns, self._first.get(s.group_id, s.decision_time_ns))
        self.days = group_days(samples, experiment.resampling, named_days(samples))  # 由全集定好，谁放弃了哪次决策都不改变
        self.allocations: tuple[Allocation, ...] = allocate(experiment.split, (Unit(s.sample_id, s.group_id, s.decision_time_ns, known[s.sample_id]) for s in samples))
        self._labels = read({i: t - 1 for i, t in limits.items()})  # 评分所用，截至各组之后最近一个盲测段之前
        self._views = [{name: read({i: min(_cutoff(a.fold, name), limits[i] - 1) for i in a.ids(name)}) for name in ("train", "validation")} for a in self.allocations]
        rows = lambda found: [[i, [asdict(x) for x in found[i]]] for i in sorted(found)]  # noqa: E731
        self.digest = digest({
            "schema": SCHEMA, "experiment_id": experiment.experiment_id, "samples": [_row(s) for s in samples], "known_at_ns": dict(sorted(known.items())),
            "labels": rows(self._labels), "views": [{name: rows(v) for name, v in view.items()} for view in self._views],
        })  # fmt: skip

    def training(self, fold: int, name: str = "train") -> dict[str, TrainingExample]:
        """一轮的训练或验证样本，标签取该段结束时已知的那一版。届时结果已被撤回的不在其中。"""
        if name not in ("train", "validation"):
            raise ValueError("测试标签只供评分")
        a, found = self._at(fold), self._views[fold][name]
        out = {i: TrainingExample(self.samples[i].request, found[i], self.samples[i].group_id) for i in a.ids(name) if i in found and self.samples[i].request is not None}
        exploratory = self.experiment.scope.exploratory
        if late := [i for i, e in out.items() if (at := e.known_at_ns(exploratory=exploratory)) is None or at > _cutoff(a.fold, name)]:
            raise ValueError(f"{late[0]} 的标签在第 {fold} 轮的截止之后才可知")
        return out

    def questions(self, fold: int, name: str) -> dict[str, PredictionRequest]:
        """须作答的请求。是否已有结果不在其中说明。"""
        return {i: s.request for i in self._at(fold).ids(name) if (s := self.samples[i]).request is not None}

    def job(self, fold: int, evaluate_on: str, *, params: Mapping[str, str], seed: int) -> Job:
        if evaluate_on not in ("validation", "test"):
            raise ValueError("只能评估验证段或测试段")
        parts = self.training(fold), self.training(fold, "validation") if evaluate_on == "test" else {}, self.questions(fold, evaluate_on)
        return Job(self._at(fold).fold, *parts, dict(params), seed, evaluate_on, {i: self.samples[i].group_id for part in parts for i in part})

    def _at(self, fold: int) -> Allocation:
        if type(fold) is not int or not 0 <= fold < len(self.allocations):
            raise ValueError("轮次须为登记切分内的序号")
        return self.allocations[fold]

    def left_out(self, fold: int, name: str) -> Counter:
        """按最早决策本属这一段、却没有进入的市场决策数，按原因分列。与进入的相加即计划数。"""
        a, out = self._at(fold), Counter()
        window = getattr(a.fold, name)
        for i, reason in a.excluded.items():
            if self._first[(s := self.samples[i]).group_id] in window:
                out[reason] += s.weight
        for reason, first, weight in self._absent:
            if first in window:
                out[reason] += weight
        return out

    def score(self, fold: int, name: str, answers: Mapping[str, Prediction | Abstention]) -> tuple[list, Counter]:
        """核对一方的应答，返回可打分的各对，与不可打分的市场数。"""
        allocation, questions = self._at(fold), self.questions(fold, name)
        if missing := questions.keys() - answers.keys():
            raise ValueError(f"漏答 {len(missing)} 项，例如 {min(missing)}。不能给出概率的须写明放弃的原因")
        if extra := answers.keys() - questions.keys():
            raise ValueError(f"回答了不在本轮之内的样本: {min(extra)}")
        pairs, lost = [], Counter()
        for i, request in questions.items():
            answers[i].check(request)
            if isinstance(answers[i], Prediction) and answers[i].card.fit_time_ns > allocation.fold.fit_time_ns:
                raise ValueError(f"{i} 的预测所用模型在训练截止之后才拟合")
            if i in self._labels:
                pairs.append((TrainingExample(request, self._labels[i], self.samples[i].group_id), answers[i]))
            else:
                lost["unsettled"] += len(request.markets)
        for i in allocation.ids(name):
            if (s := self.samples[i]).request is None:
                lost[f"excluded:{s.excluded}"] += s.weight
        return pairs, lost


def freeze(registry: Registry, experiment_id: str, samples: Iterable[Sample], labels: Labels) -> DevSet:
    """取定开发集。凡从最早决策到结果齐备与盲测段有交集的组，只问过可知时刻，从不读取其标签。

    其余各组的标签只读到其后最近一个盲测段开始之前；那之后的修订不返回，也不据以改变任何结论。
    """
    e = registry.experiment(experiment_id)
    if e.kind != "forecast":
        raise ValueError("开发集只作概率比较，须登记为 forecast 实验；交易结果只能走样本外正式入口")
    samples = tuple(sorted(samples, key=lambda s: (s.decision_time_ns, s.sample_id)))
    _check(e, samples)
    opening, exploratory = registry.open_dev(experiment_id), e.scope.exploratory
    sealed = opening.sealed
    spans: dict[str, tuple[int, int]] = {}
    for s in samples:
        low, high = spans.get(s.group_id, (s.decision_time_ns, s.decision_time_ns))
        spans[s.group_id] = min(low, s.decision_time_ns), max(high, s.decision_time_ns)
    place = {g: _outside(e, sealed, *span) for g, span in spans.items()}
    wanted = tuple(s.sample_id for s in samples if place[s.group_id] is None)
    known = dict(labels.known_at(wanted, exploratory=exploratory))
    if known.keys() != set(wanted):
        raise ValueError("标签来源没有逐个回答所问样本的可知时刻")
    for s in samples:
        if (at := known.get(s.sample_id)) is not None:
            low, high = spans[s.group_id]
            spans[s.group_id] = low, max(high, at)
    place = {g: place[g] or _outside(e, sealed, *span) for g, span in spans.items()}
    kept = tuple(s for s in samples if place[s.group_id] is None)
    for s in kept:
        if (at := known[s.sample_id]) is not None and at <= s.decision_time_ns:
            raise ValueError(f"{s.sample_id} 的结果在决策时已知")
    limits = {s.sample_id: min(low for low, _ in sealed if low > spans[s.group_id][1]) for s in kept}  # 本实验的盲测段总在其后
    withheld = tuple((reason, spans[s.group_id][0], s) for s in samples if (reason := place[s.group_id]) is not None)
    return DevSet(e, kept, {s.sample_id: known[s.sample_id] for s in kept}, limits, _Reader(labels, {s.sample_id: s for s in kept}, exploratory), withheld, opening)


class _Reader:
    """按各样本自己的截止时刻读取标签，并核对来源没有多给。"""

    def __init__(self, source: Labels, samples: Mapping[str, Sample], exploratory: bool):
        self._source, self._samples, self._exploratory = source, samples, exploratory

    def __call__(self, known_by: Mapping[str, int]) -> dict[str, tuple[Label, ...]]:
        batches: dict[int, list[str]] = {}
        for i, t in known_by.items():
            batches.setdefault(t, []).append(i)
        out = {}
        for t, ids in sorted(batches.items()):
            found = self._source.scorer(t, exploratory=self._exploratory)(tuple(ids))
            if extra := found.keys() - set(ids):
                raise ValueError(f"标签来源返回了没有询问的样本: {min(extra)}")
            out |= {i: tuple(rows) for i, rows in found.items() if rows}
            for i in ids:
                if i in out:
                    self._check(self._samples[i], out[i], t)
        return out

    def _check(self, s: Sample, rows: tuple[Label, ...], known_by_ns: int) -> None:
        times = [x.known_at_ns(exploratory=self._exploratory) for x in rows]
        if None in times:
            raise ValueError(f"{s.sample_id} 的标签没有时间证据，只能用于探索实验")
        if max(times) > known_by_ns:
            raise ValueError(f"标签来源返回了 {s.sample_id} 在截止之后才可知的标签")
        if sorted(x.ticker for x in rows) != sorted(s.tickers):
            raise ValueError(f"{s.sample_id} 的标签与市场不是一一对应")
        if min(times) <= s.decision_time_ns:
            raise ValueError(f"{s.sample_id} 的结果在决策时已知")


def _cutoff(fold: Fold, name: str) -> int:
    return getattr(fold, name).end_ns


def _check(e: Experiment, samples: tuple[Sample, ...]) -> None:
    if len({s.sample_id for s in samples}) != len(samples) or len({(s.event_ticker or s.sample_id, s.decision_time_ns) for s in samples}) != len(samples):
        raise ValueError("样本键重复，或同一事件的同一次决策列了几项")
    if not samples:
        raise ValueError("样本全集为空，证据不足")
    owner: dict[str, str] = {}
    for s in samples:
        if s.series_ticker not in e.scope.series or s.request and s.request.environment != e.scope.environment:
            raise ValueError(f"{s.sample_id} 的系列或环境不在登记范围内")
        if s.request and s.request.exploratory and not e.scope.exploratory:
            raise ValueError(f"{s.sample_id} 含没有时间证据的输入，只能用于探索实验")
        if s.event_ticker and owner.setdefault(s.event_ticker, s.group_id) != s.group_id:
            raise ValueError(f"{s.event_ticker} 出现在两个分组中")
    if e.split.group_rule == "event" and len(set(owner.values())) != len(owner):
        raise ValueError("按事件分组时，一个分组只能含一个事件")


def _outside(e: Experiment, sealed: tuple[tuple[int, int], ...], first_ns: int, last_ns: int) -> str | None:
    """整组从最早决策到最后一个标签可知，与任何盲测段有交集的都不取。"""
    if any(first_ns < high and last_ns >= low for low, high in sealed):
        return "blind"
    return None if e.split.start_ns <= first_ns < e.split.end_ns else "outside_period"


# ---- 导出 ----


def archive(dev: DevSet, out: Path, *, code_commit: str) -> dict:
    """写出评分端的全量归档，返回清单。相同输入逐字节相同。

    含各轮切分与各轮训练标签。滚动切分里较早一轮的测试样本会成为较晚一轮的训练样本，所以整包不得交给任何一轮的拟合方；
    交给拟合方的用 handout。最后一次用作测试的答案不写出。
    """
    train = [{"fold": a.fold.index, "sample_id": i, "labels": [asdict(x) for x in e.labels]} for a in dev.allocations for i, e in dev.training(a.fold.index).items()]
    files = {
        "samples.jsonl": [_row(s) for s in dev.samples.values()],
        "folds.jsonl": [{"fold": a.fold.index, "sample_id": i, "set": a.sets.get(i) or a.excluded[i]} for a in dev.allocations for i in dev.samples],
        "labels-train.jsonl": train,
    }
    manifest = {
        "audience": "scorer_only", "devset_digest": dev.digest, "split": asdict(dev.experiment.split), "sealed_windows": [list(x) for x in dev.opening.sealed],
        "counts": {"samples": len(dev.samples), "groups": len({s.group_id for s in dev.samples.values()}), "unsettled": len(dev.samples.keys() - dev._labels.keys()),
                   "excluded": dict(sorted(Counter(s.excluded for s in dev.samples.values() if s.excluded).items())), "withheld": dev.withheld},
        "folds": [_windows(a.fold) | {"counts": dict(sorted(Counter((*a.sets.values(), *a.excluded.values())).items()))} for a in dev.allocations],
    }  # fmt: skip
    return _write(dev, Path(out), files, manifest, code_commit)


def handout(dev: DevSet, fold: int, out: Path, *, code_commit: str, evaluate_on: str = "test") -> dict:
    """写出一轮交给拟合方的目录：本轮训练样本与标签、待答请求；评估测试段时另有验证样本与标签。内容与 job 相同。

    不含待答样本的任何标签，也不给开发集摘要：它含全部标签，样本很少时可据以试出答案。较晚一轮的目录含较早一轮的答案，
    所以每轮只交付自己的目录，由接入方保证拟合进程读不到别的。
    """
    job = dev.job(fold, evaluate_on, params={}, seed=0)
    labelled = lambda found: [_row(dev.samples[i]) | {"labels": [asdict(x) for x in e.labels]} for i, e in found.items()]  # noqa: E731
    files = {"train.jsonl": labelled(job.training), "validation.jsonl": labelled(job.validation), "questions.jsonl": [_row(dev.samples[i]) for i in job.questions]}
    return _write(dev, Path(out), files, {"audience": "fitter", "evaluate_on": evaluate_on, "fold": _windows(job.fold), "counts": {n: len(rows) for n, rows in files.items()}}, code_commit)


def _windows(f: Fold) -> dict:
    return {"fold": f.index, "fit_time_ns": f.fit_time_ns, **{k: asdict(getattr(f, k)) for k in ("train", "validation", "test")}}


def _write(dev: DevSet, out: Path, files: Mapping[str, list], manifest: dict, code_commit: str) -> dict:
    """写成只读目录。非合成数据不得写进 Git 工作区；目录不得套在另一份导出里。"""
    e = dev.experiment
    parent = out.absolute().parent.resolve(strict=True)
    if os.path.lexists(out):
        raise ValueError("输出目录已存在，不覆盖")
    if e.scope.environment != "synthetic" and any((p / ".git").exists() for p in (parent, *parent.parents)):
        raise ValueError("非合成数据不能写进 Git 工作区")
    if any((p / MANIFEST).exists() for p in (parent, *parent.parents)):
        raise ValueError("不能写进另一份导出的目录里")
    body = {name: "".join(json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for r in rows) for name, rows in files.items()}
    manifest = {
        "schema": SCHEMA, "status": "descriptive_only", "experiment_id": e.experiment_id, "environment": e.scope.environment, "exploratory": e.scope.exploratory, "code_commit": code_commit,
        **manifest, "files": {name: sha256(x) for name, x in sorted(body.items())},
    }  # fmt: skip
    work = parent / f".{out.name}.partial-{os.getpid()}"
    work.mkdir(mode=0o700)
    try:
        for name, content in (body | {MANIFEST: json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"}).items():
            (work / name).write_text(content, encoding="utf-8")
            (work / name).chmod(0o400)
        work.rename(parent / out.name)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return manifest


def _row(s: Sample) -> dict:
    row = asdict(s)
    for f in (row["request"] or {}).get("features", ()):
        f["value"] = None if f["value"] is None else repr(float(f["value"]))  # 与请求摘要的写法相同
    return row | {"request_digest": s.request and s.request.digest()}


# ---- 描述性比较 ----


def describe(
    registry: Registry, dev: DevSet, launch: Callable[[Job], Answers], *, params: Mapping[str, str], seed: int, code_commit: str,
    alpha: float = 0.05, evaluate_on: str = "test", remaining_edges_ns: Sequence[int] = (),
) -> dict:  # fmt: skip
    """逐轮交出任务、核对应答、打分，返回可直接写成 JSON 的描述性报告。整批在登记库中有一条起止记录，汇总失败也写明。

    步长小于验证时长时各轮的验证段重叠，同一决策会计分几次，所以不能用来评估验证段；测试段按登记规则从不重叠。
    应答须含 `model` 与登记的各基准（不交易除外），另可多给。各方只在全部都打了分的决策上比较。
    """
    if evaluate_on not in ("validation", "test"):
        raise ValueError("只能评估验证段或测试段")
    e = dev.experiment
    if evaluate_on == "validation" and len(dev.allocations) > 1 and e.split.step_ns < e.split.validation_ns:
        raise ValueError("步长小于验证时长，各轮的验证段重叠，同一决策会重复计分；请改评估测试段，或另行登记步长不小于验证时长的切分")
    required = {MODEL, *(b for b in e.baselines if b not in NOT_PREDICTORS)}
    protocol = digest({"schema": SCHEMA, "devset": dev.digest, "evaluate_on": evaluate_on, "alpha": repr(alpha), "remaining_edges_ns": list(remaining_edges_ns)})
    pairs: dict[str, list] = {}
    lost, absent, per_fold = Counter(), Counter(), []
    batch, done = registry.begin_dev(e.experiment_id, protocol, dev.opening), []
    try:
        for a in dev.allocations:
            job = dev.job(a.fold.index, evaluate_on, params=params, seed=seed)
            manifest = digest({"devset": dev.digest, "fold": a.fold.index, "evaluate_on": evaluate_on, "training": sorted(job.training), "questions": sorted(job.questions)})
            trial = Trial(e.experiment_id, dict(params), evaluate_on, a.fold.index, SCENARIO, seed, code_commit, manifest, "started", exploratory=e.scope.exploratory, protocol_digest=protocol)
            attempt = registry.begin(trial)
            done.append(attempt)
            try:
                answers = launch(job)
                if missing := required - answers.keys():
                    raise ValueError(f"缺少登记的预测者: {sorted(missing)}")
                if pairs and pairs.keys() != answers.keys():
                    raise ValueError("各轮的预测者不同")
                scored = {}
                for name in sorted(answers):
                    rows, gone = dev.score(a.fold.index, evaluate_on, answers[name])
                    scored[name] = rows
                found = _fold_metrics(scored, sum(gone.values()))
                evidence = {f"forecast:{n}": digest([[i, _answer(answers[n][i])] for i in sorted(answers[n])]) for n in sorted(answers)}
            except BaseException as err:
                registry.finish(attempt, replace(trial, status="failed", failure=f"{type(err).__name__}: {err}"))
                raise
            registry.finish(attempt, replace(trial, status="completed", metrics=found, evidence=evidence))
            for name, rows in scored.items():
                pairs.setdefault(name, []).extend(rows)
            lost += gone  # 各方相同：只取决于样本与标签
            absent += (out := dev.left_out(a.fold.index, evaluate_on))
            planned = out.total() + sum(dev.samples[i].weight for i in a.ids(evaluate_on))
            per_fold.append({"fold": a.fold.index, "attempt": attempt, "training": len(job.training), "questions": len(job.questions), "planned": planned, "not_admitted": dict(sorted(out.items())), "metrics": found})
        attempts = registry.multiplicity(e.family_id)
        report = {
            "schema": "devset-report/1", "status": "descriptive_only", "limits": ["只比较概率，没有成交、费用与收益", "未作盘口、合约全集与策略输入的同源核验，不能用于晋级或开封盲测"],
            "environment": e.scope.environment, "exploratory": e.scope.exploratory, "experiment_id": e.experiment_id, "devset_digest": dev.digest, "protocol_digest": protocol, "registry_head": registry.head(),
            "params": dict(params), "seed": seed, "code_commit": code_commit, "evaluate_on": evaluate_on, "attempts": attempts, "withheld": dev.withheld, "folds": per_fold,
            **_compare(dev, pairs, lost, absent, alpha, attempts, remaining_edges_ns),
        }  # fmt: skip
        body = json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False)
    except BaseException as err:
        registry.finish_dev(batch, done, failure=f"{type(err).__name__}: {err}")
        raise
    registry.finish_dev(batch, done, report_sha256=sha256(body))
    return report


def _compare(dev: DevSet, pairs: Mapping[str, list], lost: Counter, absent: Counter, alpha: float, attempts: int, edges: Sequence[int]) -> dict:
    """`coverage` 的分母是进入这一段的决策，`planned_coverage` 的分母另含因标签迟到、未结算或盲测保护而没有进入的。"""
    e = dev.experiment
    answered = sum(len(x.request.markets) for x, _ in next(iter(pairs.values()), ()))
    total = answered + sum(lost.values())
    planned = total + absent.total()
    out = {"universe": {"planned": planned, "not_admitted": dict(sorted(absent.items())), "market_decisions": total, "not_scorable": dict(sorted(lost.items()))}, "models": {}, "differences": {}}
    if not answered:
        return out | {"insufficient": "没有可打分的样本"}
    sets = {n: score(rows) for n, rows in pairs.items()}
    keys = {n: {(r.ticker, r.decision_time_ns) for r in s.rows} for n, s in sets.items()}
    shared = set.intersection(*keys.values())
    same = {n: replace(s, rows=tuple(r for r in s.rows if (r.ticker, r.decision_time_ns) in shared)) for n, s in sets.items()}
    rows = next(iter(same.values())).rows
    out["universe"] |= {"common_scored": len(shared), "common_coverage": len(shared) / total, "planned_coverage": len(shared) / planned, "groups": len({r.group_id for r in rows}), "days": len({dev.days[r.group_id] for r in rows})}
    for n, s in sets.items():
        out["models"][n] = {"scored": len(s.rows), "coverage": len(s.rows) / total, "planned_coverage": len(s.rows) / planned, "skipped": dict(sorted(s.skipped.items()))} | _guard(lambda: _metrics(dev, same[n], alpha, attempts, edges))  # noqa: B023
    for n in sets:
        if n != MODEL:  # 同时与几方比较，也是多次检验
            own = {"only_model": len(keys[MODEL] - keys[n]), "only_baseline": len(keys[n] - keys[MODEL]), "both_scored": len(keys[MODEL] & keys[n])}  # 裁成共同样本之前
            out["differences"][f"{MODEL}_minus_{n}"] = own | _guard(lambda: {k: v for k, v in _finite(asdict(compare(same[MODEL], same[n], e.resampling, alpha=alpha, attempts=attempts * (len(sets) - 1), exploratory=e.scope.exploratory, days=dev.days))).items() if k not in ("only_model", "only_baseline")})  # noqa: B023
    return out | {"events": _events(dev, pairs, alpha, attempts)}


def _events(dev: DevSet, pairs: Mapping[str, list], alpha: float, attempts: int) -> dict:
    """整组分布的比较：同站日全部分桶作为一次多分类预测，逐市场的分数看不出概率在桶间错位了多远。"""
    sets = {n: {(r.event_ticker, r.decision_time_ns): r for r in score_events(rows)} for n, rows in pairs.items()}
    shared = sorted(set.intersection(*(set(s) for s in sets.values())), key=lambda k: (k[1], k[0]))
    kept = {n: [s[k] for k in shared] for n, s in sets.items()}
    days = lambda n, times=1: Days(kept[n], dev.experiment.resampling, alpha, attempts * times, dev.days)  # noqa: E731
    out = {"common_scored": len(shared), "models": {}, "differences": {}}
    for n, rows in kept.items():
        out["models"][n] = {"scored": len(sets[n])} | _guard(lambda: {k: asdict(days(n).interval([getattr(r, k) for r in rows])) for k in ("brier", "log_loss")} | {"clipped": sum(r.assigned < CLIP for r in rows)})  # noqa: B023
        if n != MODEL:
            out["differences"][f"{MODEL}_minus_{n}"] = _guard(lambda: {k: asdict(days(n, len(sets) - 1).interval([getattr(a, k) - getattr(b, k) for a, b in zip(kept[MODEL], rows, strict=True)])) for k in ("brier", "log_loss")})  # noqa: B023
    return out


def _metrics(dev: DevSet, s: ScoreSet, alpha: float, attempts: int, edges: Sequence[int]) -> dict:
    r = asdict(evaluate(s, dev.experiment.resampling, alpha=alpha, attempts=attempts, remaining_edges_ns=edges, days=dev.days))
    return _finite({k: r[k] for k in ("n", "groups", "days", "brier", "log_loss", "clipped", "reliability", "strata")})


def _guard(f: Callable[[], dict]) -> dict:
    """算不出区间时写明证据不足，不给零也不给单点冒充区间。"""
    try:
        return f()
    except TooFewBlocks as err:
        return {"insufficient": str(err)}


def _finite(x):
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        raise ValueError("指标不是有限数")
    return x


def _fold_metrics(scored: Mapping[str, list], lost: int) -> dict[str, str]:
    """逐轮只记各方自己打分部分的均值与覆盖率；同样本比较见汇总。"""
    out = {}
    for n, rows in scored.items():
        s = score(rows) if rows else None
        total = lost + (s.total if s else 0)
        k = len(s.rows) if s else 0
        out |= {f"coverage:{n}": text(k / total if total else 0.0), f"scored:{n}": str(k), f"universe:{n}": str(total)}
        if k:
            out |= {f"brier:{n}": text(math.fsum(r.brier for r in s.rows) / k), f"log_loss:{n}": text(math.fsum(r.log_loss for r in s.rows) / k)}
    return out


def _answer(a: Prediction | Abstention) -> list:
    if isinstance(a, Abstention):
        return ["abstained", a.request_digest, a.reason]
    return ["predicted", a.request_digest, digest(asdict(a.card)), [[s.name, repr(s.probability), sorted(s.yes_markets), s.abnormal] for s in a.states], sorted(a.strata.items()), list(a.quality_flags)]
