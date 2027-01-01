"""三个既有模型在同一批非盲测样本上的对照。切分、标签隔离、打分与登记都由 kqr.research.devset 完成，这里只做接入。

概率与执行后指标分成两个实验、两份报告，用同一份样本、同一切分；执行后部分见 desk.py。模型参数固定写在 PARAMS，不在样本上挑选；训练段只用来定波动分界，供分层。
候选是 PathSimulation，对照是 MarketMid 与 RandomWalk。
"""

import json
from collections.abc import Callable, Sequence
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from kqr.core.canonical import sha256
from kqr.data.store import Dataset
from kqr.data.types import Slice, UniverseRow
from kqr.data.vault import Vault
from kqr.models.btc15m.adapter import FEATURE_VERSION, PREFIX, IndexProbability, MidProbability
from kqr.models.btc15m.baselines import MarketMid, RandomWalk
from kqr.models.btc15m.forward import Missing, realised_variance
from kqr.models.btc15m.inputs import SECOND
from kqr.models.btc15m.paths import PathSimulation
from kqr.models.btc15m.settlement import Convention
from kqr.models.interface import Feature, Prediction, PredictionRequest
from kqr.research.devset import MODEL, Answers, Job, Sample, archive, describe, freeze, handout
from kqr.research.experiment import Experiment
from kqr.research.registry import Registry
from kqr.research.splits import folds
from kqr.samples.btc15m import desk, synthetic
from kqr.samples.btc15m.slices import LENGTH_S, REMAINING_S, SERIES
from kqr.samples.btc15m.synthetic import World

DAY = 86_400 * SECOND
PARAMS = {"vol_window_s": "300", "history_s": "480", "block_s": "10", "paths": "400"}
MID, WALK = "market_mid", "random_walk"
ANSWERS = {
    "sample_id": pa.string(), "fold": pa.int64(), "model": pa.string(), "model_id": pa.string(), "model_version": pa.string(), "mode": pa.string(), "train_cutoff_ns": pa.int64(),
    "request_sha256": pa.string(), "p_yes": pa.float64(), "low": pa.float64(), "high": pa.float64(), "abstained": pa.string(), "strata": pa.string(),
}  # fmt: skip


def request(piece: Slice, row: UniverseRow) -> PredictionRequest:
    """由切片还原既有模型的请求：每个可见的指数秒值一项，盘口两侧各一项，各带原有证据。"""
    index = next(q for q in piece.sequences if q.name == "index_path")
    cells = [(f"{PREFIX}{x.at_ns // SECOND}", None if x.values[0] is None else float(Decimal(x.values[0]).scaleb(-8)), x.reasons[0], x.stamp) for x in index.steps if x.stamp]
    quote = {v.name: v for v in piece.values if v.name in ("bid", "ask")}
    cells += [(f"yes_{n}_e4", None if v.value is None else float(v.value), v.reason, v.stamp) for n, v in quote.items()]
    features = tuple(Feature(n, v, why, *((s.evidence_ids, s.available_at_ns, s.tier, s.assumed_at_ns) if s else ())) for n, v, why, s in cells)
    return PredictionRequest(piece.sample.environment, row.series_ticker, row.event_tickers[0], piece.terms, piece.sample.decision_time_ns, FEATURE_VERSION, features, piece.exploratory)


def samples(d: Dataset) -> list[Sample]:
    """样本全集。数据集里没有标签。"""
    pieces = d.slices(columns=("bid", "ask", "index_path"))  # 次序与全集中入选的样本相同
    return [Sample.from_universe(r, request(next(pieces), r) if r.selected else None) for r in d.universe()]


def launcher(convention: Convention, record: list[dict], fitted: dict[int, dict]) -> Callable[[Job], Answers]:
    """record 收下逐样本的应答，供写成预测表；fitted 收下各轮的模型，执行后实验沿用，不另行拟合。"""

    def launch(job: Job) -> Answers:
        p, cut = {k: int(v) for k, v in job.params.items()}, job.fold.fit_time_ns
        strata = _cuts([x.request for x in job.training.values()], p["vol_window_s"])
        walk = RandomWalk(p["vol_window_s"], convention=convention)
        paths = PathSimulation(p["vol_window_s"], p["history_s"], p["block_s"], p["paths"], seed=job.seed, convention=convention)
        # 切片已按最后证明连续的时刻判过盘口龄期，不再按最后变动时刻重判：安静的盘口仍然有效
        models = {MODEL: IndexProbability(paths, cut, volatility_cuts=strata), WALK: IndexProbability(walk, cut, volatility_cuts=strata), MID: MidProbability(MarketMid(LENGTH_S * SECOND), cut)}
        fitted[job.fold.index] = models
        answers = {n: {i: m.predict(q) for i, q in job.questions.items()} for n, m in models.items()}
        for n, given in answers.items():
            card = models[n].card
            for i, a in given.items():
                row = dict.fromkeys(ANSWERS) | {"sample_id": i, "fold": job.fold.index, "model": n, "model_id": card.model_id, "model_version": card.model_version, "mode": "offline", "train_cutoff_ns": cut, "request_sha256": a.request_digest}
                if isinstance(a, Prediction):
                    ticker = job.questions[i].markets[0].ticker
                    row |= {"p_yes": a.p_yes(ticker), "low": a.intervals[ticker][0], "high": a.intervals[ticker][1], "strata": json.dumps(dict(a.strata), sort_keys=True)}
                else:
                    row["abstained"] = a.reason
                record.append(row)
        return answers

    return launch


def _cuts(requests: Sequence[PredictionRequest], window_s: int) -> tuple[float, ...]:
    """训练段波动率的三分位。每份合约只取最早的时刻，免得同一份重复计数。"""
    known = []
    for q in requests:
        if q.markets[0].close_time_ns - q.decision_time_ns != REMAINING_S[0] * SECOND:
            continue
        values = {int(f.name[len(PREFIX):]): f.value for f in q.features if f.name.startswith(PREFIX) and f.value is not None}
        try:
            known.append(realised_variance(values, max(values, default=0), window_s, 1)[0] ** 0.5)
        except Missing:
            continue
    known.sort()
    return tuple(sorted({known[len(known) * k // 3] for k in (1, 2)})) if len(known) >= 3 else ()


def split(first_close_ns: int, days: int) -> dict:
    """合成样本的切分，概率实验与执行后实验共用。全部对齐 UTC 零点，隔离一天，最后两天为盲测段，不开封。"""
    if days < 14:
        raise ValueError("至少需要 14 天：两轮切分 11 天，另留一天隔离与两天盲测")
    start = (first_close_ns - LENGTH_S * SECOND) // DAY * DAY
    return {"start_ns": start, "end_ns": start + (days - 3) * DAY, "train_ns": 3 * DAY, "validation_ns": 2 * DAY, "test_ns": 2 * DAY, "step_ns": 2 * DAY, "embargo_ns": DAY,
            "expanding": True, "group_rule": "event", "blind_start_ns": start + (days - 2) * DAY, "blind_end_ns": start + days * DAY}  # fmt: skip


def synthetic_experiment(split: dict, seed: int) -> Experiment:
    return Experiment.from_dict({
        "schema_version": "experiment/1", "kind": "forecast", "family_id": "SYN-BTC15M", "title": "合成：KXBTC15M 既有模型的概率对照",
        "hypothesis": {"edge_source": "合成：无，只核对实现", "counterparty": "合成：无", "valid_when": "合成路径为随机游走", "invalid_when": "不适用",
                       "predictions": [{"statement": "最后一分钟固定已实现样本后，概率在各时间层校准", "metric": "log_loss_by_remaining", "expected": "不高于随机游走"}]},
        "scope": {"environment": "synthetic", "series": [SERIES], "universe_rule": "计划内的全部刻钟", "exclusions": ["未观测到挂牌", "决策时已收盘", "合约规则不可用"],
                  "decision_interval_ns": 10 * SECOND, "evidence_levels": ["A"], "exploratory": False},
        "split": split, "baselines": ["no_trade", MID, WALK], "grid": [{"name": k, "values": [v]} for k, v in PARAMS.items()],
        "criteria": [{"metric": "brier_minus_market_mid", "op": "ge", "threshold": "0", "effect": "reject", "scenario": "base"}],
        "resampling": {"day_offset_ns": 0, "block_days": 1, "resamples": 2000, "seed": seed},
        "costs": None, "power": None, "loss_budget_e6": None, "supersedes": None,
    })  # fmt: skip


def tables(experiment: Experiment, universe: Sequence[Sample], fitted: dict[int, dict], record: Sequence[dict]) -> dict:
    """(预测者, 测试段起点) → 信号表。全集含尚未结算的合约：决策时并不知道它日后没有结果。

    同一样本在两个实验中的请求与概率须逐条相同。
    """
    scored, out = {(r["fold"], r["model"], r["sample_id"]): r for r in record}, {}
    for f in folds(experiment.split):
        rows = [s for s in universe if f.test.start_ns <= s.decision_time_ns < f.test.end_ns]
        for name, model in {"path_simulation": MODEL, WALK: WALK, MID: MID}.items():
            answers = {s.sample_id: fitted[f.index][model].predict(s.request) for s in rows if s.request}
            for s in rows:
                if was := scored.get((f.index, model, s.sample_id)):
                    a = answers[s.sample_id]
                    now = a.request_digest, a.p_yes(s.tickers[0]) if isinstance(a, Prediction) else None
                    if now != (was["request_sha256"], was["p_yes"]):
                        raise ValueError(f"{s.sample_id} 在两个实验中的概率不同")
            out[name, f.test.start_ns] = desk.signals(rows, answers)
    return out


def run(root: Path, out: Path, *, seed: int = 1, world: World | None = None) -> dict:
    """scorer/ 写登记库、全量归档、逐样本预测与描述性报告，给出 world 时另写执行后报告 execution.json；fit/fold-N/ 写交给各轮拟合方的样本。目前只接受合成样本：真实样本须先登记真实实验与盲测段。"""
    d = Dataset(root / "dataset")
    manifest = d.manifest["manifest"]
    if manifest["environment"] != "synthetic":
        raise ValueError("这里的登记只用于合成样本；真实样本须在授权环境先登记实验与盲测段")
    first, last = manifest["start_ns"] + LENGTH_S * SECOND, manifest["end_ns"]
    plan = split(first, (last - first) // DAY + 1)
    experiment, trading = synthetic_experiment(plan, seed), desk.experiment(plan, seed)
    if world is not None and dict(synthetic.manifest(world, seed=manifest["seed"], commit=manifest["commit"]).inputs) != dict(manifest["inputs"]):
        raise ValueError("给出的合成环境不是构建这份样本的那一个")
    commit, universe, record, fitted = manifest["commit"], samples(d), [], {}
    own, fit = out / "scorer", out / "fit"  # own 由评分端自留；拟合方每轮只拿到 fit 下自己的那个目录
    out.mkdir(parents=True)
    own.mkdir()
    fit.mkdir()
    with Registry(own / "registry.sqlite", sealed=own / "sealed") as registry:
        registry.register(experiment)
        registry.register(trading)  # 须先于导出开发集：导出之后不能再登记盲测段与之重叠的实验
        dev = freeze(registry, experiment.experiment_id, universe, Vault(root / "labels", d.universe()))
        archive(dev, own / "devset", code_commit=commit)
        for a in dev.allocations:
            handout(dev, a.fold.index, fit / f"fold-{a.fold.index}", code_commit=commit)
        report = describe(registry, dev, launcher(Convention(manifest["config"]["rounding"], manifest["config"]["endpoint"]), record, fitted), params=PARAMS, seed=seed, code_commit=commit,
                          remaining_edges_ns=tuple(sorted(d * SECOND for d in REMAINING_S)))  # fmt: skip
        if world is not None:
            execution = desk.run(registry, trading, world, tables(trading, universe, fitted, record), book_sha256=dict(manifest["inputs"])["books"], seed=seed, code_commit=commit)
            (own / "execution.json").write_text(json.dumps(execution | {"dataset_sha256": d.manifest["dataset_sha256"], "registry_head": registry.head()}, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    record.sort(key=lambda r: (r["fold"], r["model"], r["sample_id"]))
    pq.write_table(pa.Table.from_pylist(record, pa.schema([pa.field(k, v) for k, v in ANSWERS.items()])), own / "predictions.parquet", compression="zstd")
    report |= {"snapshot_id": d.snapshot_id, "dataset_sha256": d.manifest["dataset_sha256"], "predictions_sha256": sha256((own / "predictions.parquet").read_bytes()), "note": "合成数据只核对实现，差异不代表市场"}
    (own / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return report
