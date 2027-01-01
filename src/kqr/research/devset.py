"""非盲测开发集：冻结样本与切分、只读导出、描述性比较。

用途是在正式评估的同源核验完成之前，先让研究者比较概率预测。这里的结果一律是描述性的：
- 只含概率评分，没有成交、资金与收益，不给晋级结论，也不能充当开封盲测所需的测试批次；
- 盲测段由登记库给出，样本、请求与标签都不读取，只报数量；
- 标签按切分之后的样本键另行读取。拟合方只拿到截止前已知的训练标签，测试标签只在评分器手里；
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

from kqr.core.canonical import digest, sha256
from kqr.core.strict import strict
from kqr.data.types import UniverseRow
from kqr.models.interface import Abstention, Label, Prediction, PredictionRequest, TrainingExample
from kqr.research.experiment import Experiment, Trial
from kqr.research.forecast import CLIP, Days, ScoreSet, compare, evaluate, group_days, named_days, score, score_events
from kqr.research.registry import Registry
from kqr.research.splits import Allocation, Fold, Unit, allocate
from kqr.research.stats import TooFewBlocks
from kqr.research.trading import text

SCHEMA = "devset/1"
MODEL = "model"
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


class DevSet:
    """用 freeze 构造。标签只经 training 与评分流出。"""

    def __init__(self, experiment: Experiment, samples: tuple[Sample, ...], labels: Mapping[str, tuple[Label, ...]], withheld: Mapping[str, int], sealed: tuple[tuple[int, int], ...]):
        self.experiment, self.samples, self.withheld, self.sealed = experiment, {s.sample_id: s for s in samples}, dict(withheld), sealed
        self._labels = dict(labels)
        self.days = group_days(samples, experiment.resampling, named_days(samples))  # 由全集定好，谁放弃了哪次决策都不改变
        exploratory = experiment.scope.exploratory
        self.allocations: tuple[Allocation, ...] = allocate(experiment.split, (Unit(s.sample_id, s.group_id, s.decision_time_ns, _known(labels.get(s.sample_id), exploratory)) for s in samples))
        self.digest = digest({"schema": SCHEMA, "experiment_id": experiment.experiment_id, "samples": [_row(s) for s in samples], "labels": [[i, [asdict(x) for x in labels[i]]] for i in sorted(labels)]})

    def training(self, allocation: Allocation, name: str = "train") -> dict[str, TrainingExample]:
        """训练或验证样本。切分已保证其标签在该段结束前可知；测试样本的标签不从这里给出。"""
        if name not in ("train", "validation"):
            raise ValueError("测试标签只供评分")
        return {i: self._example(i) for i in allocation.ids(name) if self.samples[i].request is not None}

    def questions(self, allocation: Allocation, name: str) -> dict[str, PredictionRequest]:
        """须作答的请求。是否已有结果不在其中说明。"""
        return {i: s.request for i in allocation.ids(name) if (s := self.samples[i]).request is not None}

    def _example(self, i: str) -> TrainingExample:
        s = self.samples[i]
        return TrainingExample(s.request, self._labels[i], s.group_id)

    def score(self, allocation: Allocation, name: str, answers: Mapping[str, Prediction | Abstention]) -> tuple[list, Counter]:
        """核对一方的应答，返回可打分的各对，与不可打分的市场数。"""
        questions = self.questions(allocation, name)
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
                pairs.append((self._example(i), answers[i]))
            else:
                lost["unsettled"] += len(request.markets)
        for i in allocation.ids(name):
            if (s := self.samples[i]).request is None:
                lost[f"excluded:{s.excluded}"] += s.weight
        return pairs, lost


def freeze(registry: Registry, experiment_id: str, samples: Iterable[Sample], labels: Callable[[tuple[str, ...]], Mapping[str, Sequence[Label]]]) -> DevSet:
    """取定开发集。`labels` 只会被问到不在盲测段内的样本键，未结算的不返回即可。"""
    e = registry.experiment(experiment_id)
    if e.kind != "forecast":
        raise ValueError("开发集只作概率比较，须登记为 forecast 实验；交易结果只能走样本外正式入口")
    samples = tuple(sorted(samples, key=lambda s: (s.decision_time_ns, s.sample_id)))
    _check(e, samples)
    sealed = registry.open_dev(experiment_id)
    spans: dict[str, tuple[int, int]] = {}
    for s in samples:
        low, high = spans.get(s.group_id, (s.decision_time_ns, s.decision_time_ns))
        spans[s.group_id] = min(low, s.decision_time_ns), max(high, s.decision_time_ns)
    place = {g: _outside(e, sealed, *span) for g, span in spans.items()}
    wanted = tuple(s.sample_id for s in samples if place[s.group_id] is None)
    found = {i: tuple(rows) for i, rows in labels(wanted).items()}
    if extra := found.keys() - set(wanted):
        raise ValueError(f"标签来源返回了没有询问的样本: {min(extra)}")
    for s in samples:
        if rows := found.get(s.sample_id):
            if sorted(x.ticker for x in rows) != sorted(s.tickers):
                raise ValueError(f"{s.sample_id} 的标签与市场不是一一对应")
            if not e.scope.exploratory and any(x.tier == "V3" for x in rows):
                raise ValueError(f"{s.sample_id} 的标签没有时间证据，只能用于探索实验")
            latest = max(x.known_at_ns(exploratory=True) for x in rows)
            if min(x.known_at_ns(exploratory=True) for x in rows) <= s.decision_time_ns:
                raise ValueError(f"{s.sample_id} 的结果在决策时已知")
            low, high = spans[s.group_id]
            spans[s.group_id] = low, max(high, latest)
            place[s.group_id] = place[s.group_id] or _outside(e, sealed, *spans[s.group_id])
    kept = tuple(s for s in samples if place[s.group_id] is None)
    withheld = Counter(place[s.group_id] for s in samples if place[s.group_id] is not None)
    return DevSet(e, kept, {s.sample_id: found[s.sample_id] for s in kept if found.get(s.sample_id)}, withheld, sealed)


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


def _known(rows: Sequence[Label] | None, exploratory: bool) -> int | None:
    times = [x.known_at_ns(exploratory=exploratory) for x in rows or ()]
    return None if not times or None in times else max(times)


# ---- 导出 ----


def export(dev: DevSet, out: Path, *, code_commit: str) -> dict:
    """写出只读目录，返回清单。相同输入逐字节相同。

    测试与验证标签不写出；labels-train.jsonl 逐轮列出该轮训练段可用的标签。滚动切分里较早一轮的测试样本会成为较晚一轮的训练样本，
    所以只可取用本轮的行。非合成数据不得写进 Git 工作区。
    """
    parent, synthetic = Path(out).absolute().parent.resolve(strict=True), dev.experiment.scope.environment == "synthetic"
    if os.path.lexists(out):
        raise ValueError("输出目录已存在，不覆盖")
    if not synthetic and any((p / ".git").exists() for p in (parent, *parent.parents)):
        raise ValueError("非合成数据不能写进 Git 工作区")
    folds = [[a.fold.index, i, a.sets.get(i) or a.excluded[i]] for a in dev.allocations for i in dev.samples]
    train = [{"fold": a.fold.index, "sample_id": i, "labels": [asdict(x) for x in dev._labels[i]]} for a in dev.allocations for i in a.ids("train") if i in dev._labels]
    files = {
        "samples.jsonl": [_row(s) for s in dev.samples.values()],
        "folds.jsonl": [{"fold": f, "sample_id": i, "set": s} for f, i, s in folds],
        "labels-train.jsonl": train,
    }
    body = {name: "".join(json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for r in rows) for name, rows in files.items()}
    manifest = {
        "schema": SCHEMA, "status": "descriptive_only", "experiment_id": dev.experiment.experiment_id, "environment": dev.experiment.scope.environment, "exploratory": dev.experiment.scope.exploratory,
        "code_commit": code_commit, "devset_digest": dev.digest, "split": asdict(dev.experiment.split), "sealed_windows": [list(x) for x in dev.sealed],
        "counts": {"samples": len(dev.samples), "groups": len({s.group_id for s in dev.samples.values()}), "unsettled": len(dev.samples.keys() - dev._labels.keys()),
                   "excluded": dict(sorted(Counter(s.excluded for s in dev.samples.values() if s.excluded).items())), "withheld": dict(sorted(dev.withheld.items()))},
        "folds": [{"fold": a.fold.index, "fit_time_ns": a.fold.fit_time_ns, **{k: asdict(getattr(a.fold, k)) for k in ("train", "validation", "test")}, "counts": dict(sorted(Counter((*a.sets.values(), *a.excluded.values())).items()))} for a in dev.allocations],
        "files": {name: sha256(x) for name, x in sorted(body.items())},
    }  # fmt: skip
    work = parent / f".{Path(out).name}.partial-{os.getpid()}"
    work.mkdir(mode=0o700)
    try:
        for name, content in (body | {"manifest.json": json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"}).items():
            (work / name).write_text(content, encoding="utf-8")
            (work / name).chmod(0o400)
        work.rename(parent / Path(out).name)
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
    """逐轮交出任务、核对应答、打分，返回可直接写成 JSON 的描述性报告。

    应答须含 `model` 与登记的各基准（不交易除外），另可多给。各方只在全部都打了分的决策上比较。
    """
    if evaluate_on not in ("validation", "test"):
        raise ValueError("只能评估验证段或测试段")
    e = dev.experiment
    required = {MODEL, *(b for b in e.baselines if b not in NOT_PREDICTORS)}
    protocol = digest({"schema": SCHEMA, "devset": dev.digest, "evaluate_on": evaluate_on, "alpha": repr(alpha), "remaining_edges_ns": list(remaining_edges_ns)})
    pairs: dict[str, list] = {}
    lost, per_fold = Counter(), []
    for a in dev.allocations:
        job = Job(a.fold, dev.training(a), dev.training(a, "validation") if evaluate_on == "test" else {}, dev.questions(a, evaluate_on), dict(params), seed)
        manifest = digest({"devset": dev.digest, "fold": a.fold.index, "evaluate_on": evaluate_on, "training": sorted(job.training), "questions": sorted(job.questions)})
        trial = Trial(e.experiment_id, dict(params), evaluate_on, a.fold.index, SCENARIO, seed, code_commit, manifest, "started", exploratory=e.scope.exploratory, protocol_digest=protocol)
        attempt = registry.begin(trial)
        try:
            answers = launch(job)
            if missing := required - answers.keys():
                raise ValueError(f"缺少登记的预测者: {sorted(missing)}")
            if pairs and pairs.keys() != answers.keys():
                raise ValueError("各轮的预测者不同")
            scored = {}
            for name in sorted(answers):
                rows, gone = dev.score(a, evaluate_on, answers[name])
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
        per_fold.append({"fold": a.fold.index, "attempt": attempt, "training": len(job.training), "questions": len(job.questions), "metrics": found})
    attempts = registry.multiplicity(e.family_id)
    return {
        "schema": "devset-report/1", "status": "descriptive_only", "limits": ["只比较概率，没有成交、费用与收益", "未作盘口、合约全集与策略输入的同源核验，不能用于晋级或开封盲测"],
        "environment": e.scope.environment, "exploratory": e.scope.exploratory, "experiment_id": e.experiment_id, "devset_digest": dev.digest, "protocol_digest": protocol, "registry_head": registry.head(),
        "params": dict(params), "seed": seed, "code_commit": code_commit, "evaluate_on": evaluate_on, "attempts": attempts, "withheld": dict(sorted(dev.withheld.items())), "folds": per_fold,
        **_compare(dev, pairs, lost, alpha, attempts, remaining_edges_ns),
    }  # fmt: skip


def _compare(dev: DevSet, pairs: Mapping[str, list], lost: Counter, alpha: float, attempts: int, edges: Sequence[int]) -> dict:
    e = dev.experiment
    answered = sum(len(x.request.markets) for x, _ in next(iter(pairs.values()), ()))
    total = answered + sum(lost.values())
    out = {"universe": {"market_decisions": total, "not_scorable": dict(sorted(lost.items()))}, "models": {}, "differences": {}}
    if not answered:
        return out | {"insufficient": "没有可打分的样本"}
    sets = {n: score(rows) for n, rows in pairs.items()}
    shared = set.intersection(*({(r.ticker, r.decision_time_ns) for r in s.rows} for s in sets.values()))
    same = {n: replace(s, rows=tuple(r for r in s.rows if (r.ticker, r.decision_time_ns) in shared)) for n, s in sets.items()}
    rows = next(iter(same.values())).rows
    out["universe"] |= {"common_scored": len(shared), "common_coverage": len(shared) / total, "groups": len({r.group_id for r in rows}), "days": len({dev.days[r.group_id] for r in rows})}
    for n, s in sets.items():
        out["models"][n] = {"scored": len(s.rows), "coverage": len(s.rows) / total, "skipped": dict(sorted(s.skipped.items()))} | _guard(lambda: _metrics(dev, same[n], alpha, attempts, edges))  # noqa: B023
    for n in sets:
        if n != MODEL:  # 同时与几方比较，也是多次检验
            out["differences"][f"{MODEL}_minus_{n}"] = _guard(lambda: _finite(asdict(compare(same[MODEL], same[n], e.resampling, alpha=alpha, attempts=attempts * (len(sets) - 1), exploratory=e.scope.exploratory, days=dev.days))))  # noqa: B023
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
    return ["predicted", a.request_digest, digest(asdict(a.card)), [[s.name, repr(s.probability), sorted(s.yes_markets), s.abnormal] for s in a.states]]
