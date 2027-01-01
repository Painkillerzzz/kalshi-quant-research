"""同样本比较：模型、简单预报与市场中价。切分、登记与评分都用 kqr.research，这里只负责出题、作答与分层汇总。

样本全集取自数据集中的前向层，未列出、未映射、缺输入、未结算的都留在分母。模型按轮拟合，只用该轮训练段截止前已公布的结果；
待评分样本的标签由评分一侧读取，作答一侧拿不到。结果一律是描述性的，不含成交与收益。
"""

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from datetime import date
from decimal import Decimal
from pathlib import Path

from kqr.book.store import BookStore
from kqr.core.canonical import digest
from kqr.data.hindsight import LabelRow, TargetRow
from kqr.data.manifest import License
from kqr.data.store import Dataset as Store
from kqr.data.store import DatasetInvalid, read_rows
from kqr.data.types import UniverseRow
from kqr.data.vault import Vault
from kqr.models import interface as api
from kqr.models.weather_high import adapter
from kqr.models.weather_high import model as core
from kqr.models.weather_high.day import STATIONS, climate_day
from kqr.research import devset
from kqr.research.experiment import Experiment
from kqr.research.forecast import DAY, score, score_events
from kqr.research.registry import Registry
from kqr.research.values import Estimate, Truth, score_values
from kqr.weather import dataset, labels, slices
from kqr.weather.config import KINDS, Study
from kqr.weather.labels import TARGET
from kqr.weather.market import NAME as MARKET
from kqr.weather.market import MarketMid
from kqr.weather.sources import InputRejected, Sources

VERSION = "weather-evaluation/1"
LEVELS = ("0.05", "0.25", "0.5", "0.75", "0.95")
MARKET_PARAMS = ("market_max_age_s", "market_max_spread")


@dataclass(frozen=True)
class Plan:
    experiment: Experiment
    params: dict[str, str]  # 全部影响结果的参数，须在登记的网格内
    alpha: float

    @property
    def model(self) -> dict[str, str]:
        return {k: v for k, v in self.params.items() if k not in MARKET_PARAMS}


def parse(d: dict, s: Study) -> Plan:
    if not isinstance(d, dict) or set(d) != {"schema_version", "params", "alpha", "experiment"} or d["schema_version"] != VERSION:
        raise ValueError("评估配置的字段或版本不符")
    p = Plan(Experiment.from_dict(d["experiment"]), dict(d["params"]), float(d["alpha"]))
    e, known = p.experiment, {devset.MODEL, MARKET, *KINDS, *devset.NOT_PREDICTORS}
    checks = {
        "参数": set(p.params) == {"kind", *s.params, *MARKET_PARAMS} and e.has_configuration(p.params),
        "基准": set(e.baselines) <= known,
        "环境": e.scope.environment == s.environment and not e.scope.exploratory,
        "系列": set(e.scope.series) == {x.series for x in s.places},
        "分组": e.split.group_rule == "station_day",
        "显著性水平": 0 < p.alpha < 1,
    }
    if bad := [k for k, ok in checks.items() if not ok]:
        raise ValueError(f"评估配置不合法: {bad}")
    return p


def together(samples: Iterable[dataset.Sample], e: Experiment) -> None:
    """两城同一天须进同一段。切分按各组首次决策的时刻归段，而两城首次决策的 UTC 日期可能不同，因此各段的起止须落在两者之外。"""
    x = e.split
    if any(t % DAY for t in (x.end_ns - x.start_ns, x.blind_start_ns - x.start_ns, x.train_ns, x.validation_ns, x.test_ns, x.step_ns, x.embargo_ns)):
        raise ValueError("切分的各段须为整天，否则两城同一天会分到不同的段")
    first: dict[tuple, int] = {}
    for s in samples:
        key = s.day, s.place.station
        first[key] = min(s.decision_ns, first.get(key, s.decision_ns))
    days: dict[date, set[int]] = {}
    for (day, _), at in first.items():
        days.setdefault(day, set()).add((at - x.start_ns) // DAY)
    if bad := sorted(d for d, found in days.items() if len(found) > 1):
        raise ValueError(f"{bad[0]} 的两城首次决策会分到不同的段，须调整 start_ns")


def cells(x: dataset.Sample) -> dict[str, str]:
    """决策时已知的分层。没有可用输入的样本也有站点与时段，只有提前期写 unknown。"""
    start, end = climate_day(x.station, x.day)
    phase = "before" if x.decision_ns < start else "after" if x.decision_ns >= end else "during"
    return {"station": x.place.station, "hour": f"{x.hour:+03}", "phase": phase, "lead_h": "unknown" if isinstance(x.f, core.Absent) else str(x.f.lead_h)}


# ---- 作答 ----


class Answerer:
    """拟合与作答的一侧。只持有样本与按时点查询的来源，训练结果只取每轮交来的那些样本。"""

    def __init__(self, s: Study, src: Sources, samples: dict[str, dataset.Sample], plan: Plan, books: BookStore | None):
        self._s, self._src, self._samples, self._plan = s, src, samples, plan
        self.market = MarketMid(books, int(plan.params["market_max_age_s"]) * 10**9, plan.params["market_max_spread"])
        kind, baselines = plan.params["kind"], plan.experiment.baselines
        self.kinds = {devset.MODEL: kind, **{k: k for k in KINDS if k != kind or k in baselines}}
        self._priced = MARKET in baselines or books is not None
        self.answers: dict[str, dict[str, api.Prediction | api.Abstention]] = {}
        self.estimates: dict[str, dict[str, Estimate | str]] = {n: {} for n in self.kinds}
        self.used: dict[str, dict[str, tuple[int, int]]] = {n: {} for n in self.kinds}
        self.quotes: dict[str, list[dict]] = {}
        self.fits: list[dict] = []  # 每次拟合：各训练站日能否配上标签，及各模型对首个待答站日实际学到几天
        self.asked: dict[str, int] = {}  # 样本 → 轮次

    def launch(self, job: devset.Job) -> dict[str, dict]:
        fit, models = job.fold.fit_time_ns, {}
        out = {n: {} for n in (*self.kinds, *([MARKET] if self._priced else []))}
        for i, request in job.questions.items():
            x = self._samples[i]
            group = x.place.station, x.regime
            if group not in models:
                models[group] = self._fit(x, job, fit)
            for name, m in models[group].items():
                a = m.predict(request)
                self.estimates[name][i] = estimate(m.degrees(request)) if isinstance(a, api.Prediction) else a.reason
                if isinstance(a, api.Prediction):
                    self.used[name][i] = m.used(request)
                out[name][i] = replace(a, strata=cells(x)) if isinstance(a, api.Prediction) else a
            if self._priced:
                seen = self.market.quotes(request)
                self.quotes[i] = [asdict(q) for q in seen]
                a = self.market.predict(request, seen, fit)
                out[MARKET][i] = replace(a, strata=cells(x)) if isinstance(a, api.Prediction) else a
            self.asked[i] = job.fold.index
        for name, rows in out.items():
            self.answers.setdefault(name, {}).update(rows)
        return out

    def _fit(self, like: dataset.Sample, job: devset.Job, fit: int) -> dict[str, adapter.Model]:
        past = [x for i in job.training if (x := self._samples[i]).place == like.place and x.regime == like.regime]
        lessons, _ = dataset.teach(self._s, self._src, past, fit)
        known = {x.request.digest(): x.labels for x in job.training.values()}
        for x in lessons:
            given = known[x.request.digest()]
            if max(y.known_at_ns() for y in given) == fit:  # 开发集的截止含当刻，拟合不含，更正恰在此刻到达时两边版本本就不同
                continue
            if sorted(given, key=lambda y: y.ticker) != sorted(x.labels, key=lambda y: y.ticker):
                raise ValueError(f"{x.request.event_ticker} 的训练标签与数据集不一致")
        trainer = adapter.Trainer(STATIONS[like.place.station], like.regime, self._s.product(like.place).key)
        models = {n: trainer.fit([] if k == core.SIMPLE else lessons, fit_time_ns=fit, params={**self._plan.model, "kind": k}, seed=job.seed) for n, k in self.kinds.items()}
        # 训练段里应有的站日：标签不可用的已被切分剔除，只看交来的样本会把它们从分母里漏掉
        planned = [x for x in self._samples.values() if x.place == like.place and x.regime == like.regime and x.event and x.decision_ns in job.fold.train]
        _, judged = dataset.teach(self._s, self._src, planned, fit)
        stopped = sum(x not in (dataset.LABELLED, dataset.PARTLY, dataset.UNLABELLED) for x in judged.values())
        self.fits.append({
            "fold": job.fold.index, "station": like.place.station, "regime": like.regime, "fit_ns": fit, "labelled_samples": len(lessons), "days": dict(sorted(Counter(judged.values()).items())),
            "stopped_days": stopped, "stopped_share": stopped / len(judged) if judged else None,  # 结算矛盾、撤回或不可用而停用的，与尚无标签的分开
            "learned_days": {n: m.learned_days(like.day) for n, m in models.items()},
        })  # fmt: skip
        return models


def estimate(degrees: tuple[tuple[int, float], ...]) -> Estimate:
    """逐度分布的分位数，点值取中位数，与平均绝对误差相配。"""
    levels, out, total = list(LEVELS), {}, 0.0
    for f, p in sorted(degrees):
        total += p
        while levels and total >= float(levels[0]) - 1e-12:
            out[levels.pop(0)] = str(f)
    return Estimate(out["0.5"], out)


# ---- 标签 ----


class Results:
    """评分的一侧。只读开发集放行的样本，每组截至与开发集相同的时刻，即其后最近一个盲测段之前。"""

    def __init__(self, s: Study, src: Sources, vault: Vault, dev: devset.DevSet, samples: dict[str, dataset.Sample], ids: list[str]):
        self._s, self._src, self._vault, self._samples = s, src, vault, samples
        known, ends = vault.known_at(dev.samples), {}
        for i, x in dev.samples.items():
            ends[x.group_id] = max(ends.get(x.group_id, 0), x.decision_time_ns, known[i] or 0)
        self._limit = {i: min(low for low, _ in dev.opening.sealed if low > ends[dev.samples[i].group_id]) - 1 for i in ids}
        self.given = {i: found[i] for i in ids if samples[i].request and i in (found := vault.scorer(self._limit[i])((i,)))}

    def truth(self, i: str) -> Truth:
        x = self._samples[i]
        target = self._vault.targets((i,), TARGET, self._limit[i]).get(i)
        value = f"{Decimal(target.value_raw):f}" if target and target.value_raw is not None else None  # 停用期间取值为空
        return Truth(i, adapter.group_id(x.station, x.day), x.decision_ns, value, None if value else target.reason if target else self._reason(i), tuple(f"{k}:{v}" for k, v in cells(x).items()), resample_day=x.day.isoformat())

    def _reason(self, i: str) -> str:
        found = self._vault.scorer(self._limit[i])((i,)).get(i)
        if found is None:
            if self._vault.scorer(self._limit[i], exploratory=True)((i,)):
                return "label_without_time_evidence"
            x = self._samples[i]
            why = dataset._contradiction(self._s, self._src, [y for y in self._samples.values() if (y.place, y.day) == (x.place, x.day) and y.decision_ns <= self._limit[i]], self._limit[i])
            return f"never_valid:{why}" if why else "label_incomplete"  # 已公布而从未可用，不同于先有后撤，也不同于尚未公布
        return "abnormal_settlement" if any(y.result == "scalar" for y in found) else "no_numeric_value"


# ---- 汇总 ----


def forward(s: Study, src: Sources) -> tuple[dict[str, dataset.Sample], tuple[UniverseRow, ...], int]:
    """前向层的各样本，以共享样本键为键，连同样本全集的行与不参评的探索样本数。"""
    everything = dataset.collect(s, src)
    kept, rows = [x for x in everything if x.layer == dataset.FORWARD], slices.universe(s, src, everything)
    return {r.sample.sample_id: x for r, x in zip(rows, kept, strict=True)}, rows, len(everything) - len(kept)


def opened(root: Path, s: Study, src: Sources, licenses: Callable[[], Mapping[str, License]] | None) -> tuple[str, Vault]:
    """核对 slices 的输出确由这份输入、配置与代码生成，返回快照标识与标签。拟合属于训练，须各来源都准许。"""
    try:
        data = Store(root / "dataset", use="training", licenses=licenses)
    except DatasetInvalid as e:
        raise InputRejected(str(e)) from None
    if data.allowed() != {x.name for x in (*data.features.features, *data.features.sequences)}:
        raise InputRejected("有来源的许可登记不准许用于训练")
    _, rows, _ = forward(s, src)
    if not rows or slices.manifest(s, src, rows, data.manifest["manifest"]["commit"], {}).snapshot_id != data.snapshot_id or set(data.universe()) != set(rows):
        raise InputRejected("由采集目录重建的样本与数据集不同，须用同一份输入、配置与代码重新生成")
    made = labels.rows(s, src, dataset.collect(s, src))
    for name, cls, want in zip(("labels", "targets"), (LabelRow, TargetRow), made, strict=True):
        if {x.key: x for x in read_rows(root / "labels" / f"{name}.parquet", cls)} != {x.key: x for x in want}:
            raise InputRejected(f"{name} 与由采集目录重建的不同")
    return data.snapshot_id, Vault(root / "labels", rows)


def run(s: Study, src: Sources, vault: Vault, plan: Plan, registry: Registry, books: BookStore | None, *, seed: int, code: str) -> tuple[dict, list[dict]]:
    """返回报告与逐样本结果。"""
    samples, rows, exploratory = forward(s, src)
    together(samples.values(), plan.experiment)
    registry.register(plan.experiment)
    answerer = Answerer(s, src, samples, plan, books)
    questions = [devset.Sample.from_universe(r, samples[r.sample.sample_id].request, resample_day=r.sample.entity[2]) for r in rows]
    dev = devset.freeze(registry, plan.experiment.experiment_id, questions, vault)
    report = devset.describe(registry, dev, answerer.launch, params=plan.params, seed=seed, code_commit=code, alpha=plan.alpha)
    tested = sorted({i for a in dev.allocations for i in a.ids("test")})
    results = Results(s, src, vault, dev, samples, tested)
    truths = [results.truth(i) for i in tested]
    excluded = {i: samples[i].problem for i in tested if samples[i].request is None}
    numbers = {n: {i: excluded.get(i) or given[i] for i in tested} for n, given in answerer.estimates.items()}
    predictors = list(answerer.answers) or [*answerer.kinds]
    out = {
        "schema_version": VERSION, "model_kind": plan.params["kind"], "environment": s.environment,
        "not_evaluated": {"exploratory_samples": exploratory, "outside_test": dict(sorted(Counter(_place(dev, i) for i in samples if i not in set(tested)).items()))},
        "training": answerer.fits,
        "probability": report,
        "temperature": score_values(truths, numbers, plan.experiment.resampling, alpha=plan.alpha, attempts=report["attempts"]) | {"excluded_predictors": {MARKET: "报价只给出分桶概率，没有逐度分布"}} if tested else {"insufficient": "测试段没有样本"},
        "strata": {
            "with_market": strata(samples, tested, answerer.answers, results.given, predictors) if MARKET in predictors else None,
            "without_market": strata(samples, tested, answerer.answers, results.given, [n for n in predictors if n != MARKET]),
        },
    }  # fmt: skip
    return out, [_sample(i, samples[i], answerer, results, t) for i, t in zip(tested, truths, strict=True)]


def _place(dev: devset.DevSet, i: str) -> str:
    """不在任何测试段的样本最后归在哪里。"""
    places = {a.sets.get(i) or a.excluded.get(i) or "withheld" for a in dev.allocations}
    return next(p for p in ("train", "validation", *sorted(places)) if p in places)


def _scored(answers: Mapping[str, Mapping], given: Mapping[str, tuple], names: Iterable[str], i: str) -> bool:
    """整组都能打分：有结果、不是异常支付，且各方都给了概率。"""
    rows = [answers.get(n, {}).get(i) for n in names]
    return i in given and all(y.result != "scalar" for y in given[i]) and all(isinstance(a, api.Prediction) and a.p_abnormal < 1 for a in rows)


def strata(samples: Mapping[str, dataset.Sample], tested: list[str], answers: Mapping[str, Mapping], given: Mapping[str, tuple], names: list[str]) -> dict:
    """按站点、决策时刻、时段、提前期列出分母、作答数与各方在共同样本上的平均分数。只有均值，不作检验。"""
    groups: dict[str, list[str]] = {"all": tested}
    for i in tested:
        for k, v in cells(samples[i]).items():
            groups.setdefault(f"{k}:{v}", []).append(i)
    out = {}
    for key, ids in sorted(groups.items()):
        common = [i for i in ids if _scored(answers, given, names, i)]
        row = {"samples": len(ids), "common_scored": len(common), "common_coverage": len(common) / len(ids) if ids else None, "predictors": {}}
        for n in names:
            pairs = [(api.TrainingExample(samples[i].request, given[i], adapter.group_id(samples[i].station, samples[i].day)), answers[n][i]) for i in common]
            events, buckets = (score_events(pairs), score(pairs).rows) if pairs else ((), ())
            mean = lambda rows, k: sum(getattr(r, k) for r in rows) / len(rows) if rows else None  # noqa: E731
            row["predictors"][n] = {
                "answered": sum(isinstance(answers.get(n, {}).get(i), api.Prediction) for i in ids),
                "event_log_loss": mean(events, "log_loss"), "event_brier": mean(events, "brier"), "bucket_brier": mean(buckets, "brier"),
            }  # fmt: skip
        out[key] = row
    return out


def _sample(i: str, x: dataset.Sample, answerer: Answerer, results: Results, truth: Truth) -> dict:
    given = results.given.get(i)
    return {
        "sample_id": i, "trace_id": x.sample_id, "group_id": truth.group_id, "decision_ns": x.decision_ns, "fold": answerer.asked.get(i), "strata": list(truth.strata), "excluded": x.problem,
        "results": {y.ticker: y.result for y in given} if given else None, "final_value": truth.value, "final_missing": truth.reason, "quotes": answerer.quotes.get(i, []),
        "predictors": {n: _answer(rows[i], answerer.estimates.get(n, {}).get(i), answerer.used.get(n, {}).get(i)) for n, rows in answerer.answers.items() if i in rows},
    }  # fmt: skip


def _answer(a: api.Prediction | api.Abstention, value: Estimate | str | None, used: tuple[int, int] | None) -> dict:
    if isinstance(a, api.Abstention):
        return {"abstained": a.reason}
    return {
        "p": {x.name: x.probability for x in a.states}, "fit_ns": a.card.fit_time_ns, "training_samples": a.card.training_samples, **(dict(zip(("used_errors", "used_days"), used)) if used else {}), "model_sha256": digest(asdict(a.card)),
        "flags": list(a.quality_flags), "quantiles_f": value.quantiles if isinstance(value, Estimate) else None,
    }  # fmt: skip


def sufficient(report: dict) -> bool:
    """有共同样本，且够天数算出区间。"""
    p = report["probability"]
    return "insufficient" not in p and "insufficient" not in p["models"][devset.MODEL] and p["events"]["common_scored"] > 0


def open_books(root: Path | None, environment: str) -> BookStore | None:
    if root is None:
        return None
    books = BookStore(root)
    if books.environment != environment:
        raise InputRejected(f"盘口标准层的环境为 {books.environment}，配置为 {environment}")
    return books
