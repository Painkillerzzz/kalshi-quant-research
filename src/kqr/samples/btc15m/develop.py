"""三个既有模型在同一批非盲测样本上的对照。切分、标签隔离、打分与登记都由 kqr.research.devset 完成，这里只做接入。

概率与执行后指标分成两个实验、两份报告，用同一份样本、同一切分；执行后部分见 desk.py。模型参数固定写在 PARAMS，不在样本上挑选；训练段只用来定波动分界，供分层。
候选是 PathSimulation，对照是 MarketMid 与 RandomWalk。
"""

import json
import subprocess
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from kqr.core.canonical import digest, sha256
from kqr.data.store import Dataset
from kqr.data.types import Slice, UniverseRow
from kqr.data.vault import Vault
from kqr.models.btc15m.adapter import FEATURE_VERSION, PREFIX, IndexProbability, MidProbability
from kqr.models.btc15m.baselines import MarketMid, RandomWalk
from kqr.models.btc15m.forward import Missing, realised_variance
from kqr.models.btc15m.inputs import SECOND
from kqr.models.btc15m.paths import PathSimulation
from kqr.models.btc15m.settlement import Convention
from kqr.models.interface import Abstention, Feature, ModelCard, Prediction, PredictionRequest
from kqr.research.devset import MODEL, Answers, DevSet, Job, Sample, archive, describe, freeze, handout
from kqr.research.experiment import Experiment
from kqr.research.registry import Registry
from kqr.research.splits import folds
from kqr.samples.btc15m import desk, synthetic
from kqr.samples.btc15m.labels import settled as settled_labels
from kqr.samples.btc15m.slices import LENGTH_S, REMAINING_S, SERIES, contract_at, label_rows, mode
from kqr.samples.btc15m.synthetic import World

DAY = 86_400 * SECOND
PARAMS = {"vol_window_s": "300", "vol_step_s": "1", "history_s": "480", "block_s": "10", "paths": "400"}
MID, WALK = "market_mid", "random_walk"
MODELS = (MODEL, WALK, MID)
TABLE, TABLE_PARAMS = "table_softmax", {"table_l2": "0.001"}  # 表格基线须另装可选依赖，所以显式声明才加入
ANSWERS = {
    "sample_id": pa.string(), "fold": pa.int64(), "model": pa.string(), "model_id": pa.string(), "model_version": pa.string(), "mode": pa.string(), "train_cutoff_ns": pa.int64(),
    "request_sha256": pa.string(), "p_yes": pa.float64(), "low": pa.float64(), "high": pa.float64(), "abstained": pa.string(), "strata": pa.string(), "mapping_status": pa.string(),
}  # fmt: skip


def request(piece: Slice, row: UniverseRow) -> PredictionRequest:
    """由切片还原既有模型的请求：每个可见的指数秒值一项，盘口两侧各一项，各带原有证据。"""
    index = next(q for q in piece.sequences if q.name == "index_path")
    cells = [(f"{PREFIX}{x.at_ns // SECOND}", None if x.values[0] is None else float(Decimal(x.values[0]).scaleb(-8)), x.reasons[0], x.stamp) for x in index.steps if x.stamp]
    quote = {v.name: v for v in piece.values if v.name in ("bid", "ask")}
    cells += [(f"yes_{n}_e4", None if v.value is None else float(v.value), v.reason, v.stamp) for n, v in quote.items()]
    features = tuple(Feature(n, v, why, *((s.evidence_ids, s.available_at_ns, s.tier, s.assumed_at_ns) if s else ())) for n, v, why, s in cells)
    return PredictionRequest(piece.sample.environment, row.series_ticker, row.event_tickers[0], piece.terms, piece.sample.decision_time_ns, FEATURE_VERSION, features, piece.exploratory)


Launch = Callable[[Job], tuple[Answers, ModelCard]]  # 一个另行接入的预测者：本轮任务 → 应答与模型卡
Restored = Mapping[str, PredictionRequest]  # 冻结请求的摘要 → 既有模型读的请求


def samples(d: Dataset) -> tuple[list[Sample], Restored]:
    """样本全集，以及既有模型读的请求。数据集里没有标签。

    冻结的请求列出切片的全部特征与序列，各模型答的是同一份请求；既有模型只用其中的指数与盘口，由同一份切片还原。
    """
    pieces, out, restored = d.slices(), [], {}  # 次序与全集中入选的样本相同
    for r in d.universe():
        asked = None
        if r.selected:
            piece = next(pieces)
            asked = piece.request(r, d.features)
            restored[asked.digest()] = request(piece, r)
        out.append(Sample.from_universe(r, asked))
    return out, restored


@dataclass(frozen=True)
class OnSlice:
    """既有模型回答冻结的完整请求：计算用由同一份切片还原的请求，概率不变；证据改写为完整请求里的标识，逐秒指数以序列的内容摘要代表。"""

    model: IndexProbability | MidProbability
    restored: Restored
    feature_version: str

    @property
    def card(self) -> ModelCard:
        return replace(self.model.card, feature_version=self.feature_version)

    def predict(self, asked: PredictionRequest) -> Prediction | Abstention:
        a = self.model.predict(self.restored[asked.digest()])
        path = asked.feature("index_path").evidence_ids
        bound = {"request_digest": asked.digest(), "evidence_ids": tuple(sorted({e for i in a.evidence_ids for e in ((i,) if i in asked.evidence_ids else path)}))}
        return replace(a, **bound, card=self.card) if isinstance(a, Prediction) else replace(a, **bound)


def indexed(params: Mapping[str, str], seed: int, convention: Convention) -> tuple[RandomWalk, PathSimulation]:
    p = {k: int(params[k]) for k in PARAMS}
    w, step = p["vol_window_s"], p["vol_step_s"]
    return RandomWalk(w, step, convention=convention), PathSimulation(w, p["history_s"], p["block_s"], p["paths"], step, seed=seed, convention=convention)


def check_lookback(models: Iterable[RandomWalk | PathSimulation], steps: int) -> None:
    """窗口须整个落在切片的指数序列里，含最新秒值允许的晚到。放不下的不静默缩短。"""
    if (need := max(m.lookback_s for m in models)) >= steps:
        raise ValueError(f"模型需要最近 {need} 秒的指数，样本切片只有 {steps} 步")


def launcher(convention: Convention, feature_version: str, restored: Restored, record: list[dict], fitted: dict[int, dict], table: Launch | None = None) -> Callable[[Job], Answers]:
    """record 收下逐样本的应答，供写成预测表；fitted 收下各轮的模型，执行后实验沿用，不另行拟合。"""

    def launch(job: Job) -> Answers:
        cut, (walk, paths) = job.fold.fit_time_ns, indexed(job.params, job.seed, convention)
        strata = _cuts([restored[x.request.digest()] for x in job.training.values()], walk.vol_window_s, walk.vol_step_s)
        # 切片已按最后证明连续的时刻判过盘口龄期，不再按最后变动时刻重判：安静的盘口仍然有效
        models = {MODEL: IndexProbability(paths, cut, volatility_cuts=strata), WALK: IndexProbability(walk, cut, volatility_cuts=strata), MID: MidProbability(MarketMid(LENGTH_S * SECOND), cut)}
        fitted[job.fold.index] = models = {n: OnSlice(m, restored, feature_version) for n, m in models.items()}
        answers, cards = {n: {i: m.predict(q) for i, q in job.questions.items()} for n, m in models.items()}, {n: m.card for n, m in models.items()}
        if table:
            answers[TABLE], cards[TABLE] = table(job)
        for n, given in answers.items():
            card = cards[n]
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


def _cuts(requests: Sequence[PredictionRequest], window_s: int, step_s: int) -> tuple[float, ...]:
    """训练段波动率的三分位。每份合约只取最早的时刻，免得同一份重复计数。"""
    known = []
    for q in requests:
        if q.markets[0].close_time_ns - q.decision_time_ns != REMAINING_S[0] * SECOND:
            continue
        values = {int(f.name[len(PREFIX):]): f.value for f in q.features if f.name.startswith(PREFIX) and f.value is not None}
        try:
            known.append(realised_variance(values, max(values, default=0), window_s, step_s)[0] ** 0.5)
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


def synthetic_experiment(split: dict, seed: int, params: Mapping[str, str] | None = None, *, exploratory: bool = False) -> Experiment:
    params = PARAMS if params is None else params
    return Experiment.from_dict({
        "schema_version": "experiment/1", "kind": "forecast", "family_id": "SYN-BTC15M", "title": "合成：KXBTC15M 既有模型的概率对照",
        "hypothesis": {"edge_source": "合成：无，只核对实现", "counterparty": "合成：无", "valid_when": "合成路径为随机游走", "invalid_when": "不适用",
                       "predictions": [{"statement": "最后一分钟固定已实现样本后，概率在各时间层校准", "metric": "log_loss_by_remaining", "expected": "不高于随机游走"}]},
        "scope": {"environment": "synthetic", "series": [SERIES], "universe_rule": "计划内的全部刻钟", "exclusions": ["未观测到挂牌", "决策时已收盘", "合约规则不可用", "测试段末尾只等结算的一小时"],
                  "decision_interval_ns": desk.STEP_NS, "evidence_levels": ["A"], "exploratory": exploratory},
        "split": split, "baselines": ["no_trade", MID, WALK, *([TABLE] if TABLE_PARAMS.keys() <= params.keys() else [])], "grid": [{"name": k, "values": [v]} for k, v in params.items()],
        "criteria": [{"metric": "brier_minus_market_mid", "op": "ge", "threshold": "0", "effect": "reject", "scenario": "base"}],
        "resampling": {"day_offset_ns": 0, "block_days": 1, "resamples": 2000, "seed": seed},
        "costs": None, "power": None, "loss_budget_e6": None, "supersedes": None,
    })  # fmt: skip


def shared_scope(universe: Sequence[Sample], split) -> list[Sample]:
    """测试段末尾回放只等结算、不再决策，落在其中的时点两个实验都不作答，仍留在分母。只看时刻，与结果无关。"""
    ends = [f.test.end_ns for f in folds(split)]
    tail = lambda s: any(end - desk.TAIL_NS <= s.decision_time_ns < end for end in ends)  # noqa: E731
    return [replace(s, request=None, excluded="settlement_tail") if s.request and tail(s) else s for s in universe]


def released(dev: DevSet, universe: Sequence[Sample], world: World) -> World:
    """开发端能看的合成环境：只留测试段内已取用的合约、且在盲测段开始之前可知的结算，其余抹去结果、结算值、结算时刻与证据。

    world 与标签库由可信的一方整份生成；对账与回放只经这里取用。取舍只看合约身份与可知时刻，不读被抹去的内容，那些内容因此也影响不了运行成败。
    """
    limit, tests = min(low for low, _ in dev.opening.sealed), [f.test for f in folds(dev.experiment.split)]
    ours = {s.tickers[0] for s in universe if s.tickers and s.sample_id in dev.samples and any(t.start_ns <= s.decision_time_ns < t.end_ns for t in tests)}
    shown = lambda r: r.ticker in ours and r.known_at_ns is not None and r.known_at_ns < limit  # noqa: E731
    return replace(world, results=tuple(r if shown(r) else synthetic.OfficialResult(r.close_ns, r.event_ticker, r.ticker, None, None, None, r.known_at_ns, None, r.closed_ns, r.tier) for r in world.results))


def settlements(dev: DevSet, vault: Vault, universe: Sequence[Sample], world: World) -> list[dict]:
    """逐份核对测试段内合约的结算：评分读到的标签，与回放将要送达的结果、赔付、时刻与证据须完全相同。

    各比两次：回放结束时，以及评分所用的截止时（盲测段开始之前）。回放结束后才可知的，账本里是未结持仓，评分则用得上，在此列明。
    开发集没有取用的合约既不读标签也不读结果，只要求它在本段内不可知。
    """
    limit, world = min(low for low, _ in dev.opening.sealed), released(dev, universe, world)
    known_at = {r.ticker: r.known_at_ns for r in world.results}
    given = {r.ticker: r for r in label_rows(synthetic.ENVIRONMENT, world.plan, world.contracts(), world.results)}
    closed, contracts, out = {r.ticker: r.closed_ns for r in world.results}, world.contracts(), []
    for f in folds(dev.experiment.split):
        end = f.test.end_ns
        asked = {s.tickers[0]: s.sample_id for s in universe if s.tickers and f.test.start_ns <= s.decision_time_ns < end}
        for ticker, i in sorted(asked.items()):
            replayed = lambda by: r if (r := given.get(ticker)) and r.available_at_ns < by else None  # noqa: B023, E731
            opened = i in dev.samples
            for by in (end, limit) if opened else ():
                scored = next(iter(vault.labels((i,), by - 1)[i]), None)
                if scored != (r := replayed(by)):
                    a, b = (asdict(x) if x else {} for x in (scored, r))
                    raise ValueError(f"{ticker} 的评分标签与回放结算不一致: {sorted(k for k in a | b if a.get(k) != b.get(k))}")
            if not opened and (at := known_at.get(ticker)) is not None and at < end:
                raise ValueError(f"{ticker} 的结算不一致: 开发集没有取用，回放却在本段内得到结果")
            known = contract_at(contracts, synthetic.ENVIRONMENT, ticker, end - 1, exploratory=False)
            if not known.ok or known.value.definition.close_time_ns != closed.get(ticker):
                raise ValueError(f"{ticker} 的结算不一致: 实际收盘与合约定义不符")
            r = replayed(limit) if opened else None
            status = "not_opened" if not opened else "unsettled" if r is None else "settled_in_replay" if r.available_at_ns < end else "settled_after_replay"
            kept = {k: getattr(r, k, None) for k in ("result", "yes_value_e4", "final_value_raw", "settled_at_ns", "available_at_ns", "tier", "revision", "observation")}
            out.append({"fold": f.index, "ticker": ticker, "status": status, "closed_at_ns": closed[ticker], "definition_id": known.evidence_id, "evidence_ids": list(r.evidence_ids) if r else [], **kept})
    return out


def scored_status(dev: DevSet, vault: Vault, record: Sequence[dict], status: Mapping[str, str], expected: int) -> dict[str, int]:
    """共同评分的样本按映射状态计数：各模型都给出概率，且盲测段开始之前已有结果。合计须与报告的共同评分数相同。"""
    given, models = Counter(r["sample_id"] for r in record if r["p_yes"] is not None), len({r["model"] for r in record})
    done = vault.scorer(min(low for low, _ in dev.opening.sealed) - 1, exploratory=dev.experiment.scope.exploratory)(i for i, n in given.items() if n == models)
    out = dict(sorted(Counter(status[i] for i in done).items()))
    if sum(out.values()) != expected:
        raise ValueError(f"按映射状态计的共同评分合计 {sum(out.values())}，报告为 {expected}")
    return out


def _frozen(dev: DevSet, record: Sequence[dict]) -> dict[tuple, dict]:
    """逐样本应答，键为 (轮次, 模型, 样本)。每轮每个模型须对全部待答样本恰好各答一次，另行接入的也一样。"""
    wanted = {(a.fold.index, m, i) for a in dev.allocations for m in {*MODELS, *(r["model"] for r in record)} for i in dev.questions(a.fold.index, "test")}
    found = Counter((r["fold"], r["model"], r["sample_id"]) for r in record)
    for what, keys in (("缺少", wanted - found.keys()), ("多出", found.keys() - wanted), ("重复", {k for k, n in found.items() if n > 1})):
        if keys:
            raise ValueError(f"{what} {len(keys)} 条应答，例如 {min(keys)}")
    return {(r["fold"], r["model"], r["sample_id"]): r for r in record}


def tables(dev: DevSet, universe: Sequence[Sample], fitted: dict[int, dict], record: Sequence[dict]) -> dict:
    """(预测者, 测试段起点) → 信号表。全集含尚未结算的合约：决策时并不知道它日后没有结果。

    评分用过的样本，请求与概率须与这里逐条相同，缺行与重复行都拒绝。没有进入评分的须是开发集写明隔离的，照样决策。
    """
    scored, out = _frozen(dev, record), {}
    for a in dev.allocations:
        f = a.fold
        rows = [s for s in universe if f.test.start_ns <= s.decision_time_ns < f.test.end_ns]
        asked = dev.questions(f.index, "test").keys()
        if lost := asked - {s.sample_id for s in rows}:
            raise ValueError(f"评分过的 {min(lost)} 不在回放的全集里")
        for s in rows:
            if s.request and s.sample_id not in asked and not _isolated(dev, a, s):
                raise ValueError(f"{s.sample_id} 没有评分，也没有写明隔离的原因")
        for name, model in {"path_simulation": MODEL, WALK: WALK, MID: MID}.items():
            answers = {s.sample_id: fitted[f.index][model].predict(s.request) for s in rows if s.request}
            for s in rows:
                if s.sample_id in asked:
                    given, was = answers[s.sample_id], scored[f.index, model, s.sample_id]
                    now = (given.request_digest, given.p_yes(s.tickers[0]), None) if isinstance(given, Prediction) else (given.request_digest, None, given.reason)
                    if now != (was["request_sha256"], was["p_yes"], was["abstained"]):
                        raise ValueError(f"{s.sample_id} 在两个实验中的概率不同")
            out[name, f.test.start_ns] = desk.signals(rows, answers)
    return out


def _isolated(dev: DevSet, a, s: Sample) -> str | None:
    return "withheld" if s.sample_id not in dev.samples else a.excluded.get(s.sample_id)


def scope(dev: DevSet, universe: Sequence[Sample], settled: Sequence[Mapping], record: Sequence[dict]) -> list[dict]:
    """每轮测试段的去向：计划 = 不可决策 + 可决策，可决策 = 应隔离 + 未结算 + 可评分。另附每个模型应答的摘要。"""
    status, out = {(r["fold"], r["ticker"]): r["status"] for r in settled}, []
    answers = sorted(_frozen(dev, record).items())
    for a in dev.allocations:
        f = a.fold
        rows = [s for s in universe if f.test.start_ns <= s.decision_time_ns < f.test.end_ns]
        able, asked = [s for s in rows if s.request], dev.questions(f.index, "test").keys()
        done = sum(status[f.index, s.tickers[0]].startswith("settled") for s in able if s.sample_id in asked)
        out.append({
            "fold": f.index, "start_ns": f.test.start_ns, "last_decision_before_ns": f.test.end_ns - desk.TAIL_NS, "end_ns": f.test.end_ns, "planned": len(rows), "excluded": dict(sorted(Counter(s.excluded for s in rows if not s.request).items())),
            "decidable": len(able), "isolated": dict(sorted(Counter(_isolated(dev, a, s) for s in able if s.sample_id not in asked).items())), "unsettled": len(asked) - done, "scorable": done,
            "answers_sha256": {m: digest([[k[2], v["request_sha256"], None if v["p_yes"] is None else repr(v["p_yes"]), v["abstained"]] for k, v in answers if k[:2] == (f.index, m)]) for m in MODELS},
        })  # fmt: skip
    return out


def code_version(path: Path = Path(__file__).parents[3]) -> str:
    """正在运行的代码：提交号；该目录有未提交的改动时另加其摘要，不在 Git 里的写 unknown。"""
    git = lambda *a: subprocess.run(["git", "-C", str(path), *a], capture_output=True)  # noqa: E731
    head = git("rev-parse", "HEAD")
    if head.returncode:
        return "unknown"
    commit = head.stdout.decode().strip()
    new = sorted(x for x in git("ls-files", "-z", "--others", "--exclude-standard", "--", ".").stdout.decode().split("\0") if x)
    changed = git("diff", "--binary", "HEAD", "--", ".").stdout
    return f"{commit}+dirty.{digest([sha256(changed), [[x, sha256((path / x).read_bytes())] for x in new]])[:12]}" if changed or new else commit


def run(root: Path, out: Path, *, seed: int = 1, world: World | None = None, table: bool = False) -> dict:
    """scorer/ 写登记库、全量归档、逐样本预测与描述性报告，给出 world 时另写执行后报告 execution.json；fit/fold-N/ 写交给各轮拟合方的样本。table 为真时另加表格基线，只比较概率，须装可选依赖。目前只接受合成样本：真实样本须先登记真实实验与盲测段。"""
    d = Dataset(root / "dataset")
    manifest = d.manifest["manifest"]
    if manifest["environment"] != "synthetic":
        raise ValueError("这里的登记只用于合成样本；真实样本须在授权环境先登记实验与盲测段")
    convention = Convention(manifest["config"]["rounding"], manifest["config"]["endpoint"])
    check_lookback(indexed(PARAMS, seed, convention), next(q.max_steps for q in d.features.sequences if q.name == "index_path"))
    first, last = manifest["start_ns"] + LENGTH_S * SECOND, manifest["end_ns"]
    plan = split(first, (last - first) // DAY + 1)
    explored, seen = mode(d)  # 经探索查询得来的样本只比较概率，登记为探索实验，不回放成交
    status, vault = {s.sample_id: m for s, m in seen.items()}, settled_labels(root, d)
    world = None if explored else world
    params = PARAMS | (TABLE_PARAMS if table else {})
    experiment, trading = synthetic_experiment(plan, seed, params, exploratory=explored), desk.experiment(plan, seed)
    commit, built = code_version(), manifest["commit"]  # 运行版本与样本的构建版本分开记录
    if world is not None and dict(synthetic.manifest(world, seed=manifest["seed"], commit=built).inputs) != dict(manifest["inputs"]):
        raise ValueError("给出的合成环境不是构建这份样本的那一个")
    everyone, restored = samples(d)
    universe, record, fitted = shared_scope(everyone, experiment.split), [], {}
    extra = None
    if table:
        from kqr.samples.btc15m.table import fitter

        extra = fitter(root)
    own, fit = out / "scorer", out / "fit"  # own 由评分端自留；拟合方每轮只拿到 fit 下自己的那个目录
    out.mkdir(parents=True)
    own.mkdir()
    fit.mkdir()
    with Registry(own / "registry.sqlite", sealed=own / "sealed") as registry:
        registry.register(experiment)
        if not explored:
            registry.register(trading)  # 须先于导出开发集：导出之后不能再登记盲测段与之重叠的实验
        dev = freeze(registry, experiment.experiment_id, universe, vault)
        settled = settlements(dev, vault, universe, world) if world is not None else None  # 矛盾时到此为止，不留下任何结果
        archive(dev, own / "devset", code_commit=commit)
        for a in dev.allocations:
            handout(dev, a.fold.index, fit / f"fold-{a.fold.index}", code_commit=commit)
        report = describe(registry, dev, launcher(convention, d.features.feature_version, restored, record, fitted, extra), params=params, seed=seed, code_commit=commit,
                          remaining_edges_ns=tuple(sorted(d * SECOND for d in REMAINING_S)))  # fmt: skip
        original = json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False)
        (own / "devset-report.json").write_text(original, encoding="utf-8")  # 登记库里的报告摘要指的是这一份，下面的 report.json 另有增补
        if world is not None:
            basis = json.dumps(settled, ensure_ascii=False, indent=1, sort_keys=True) + "\n"
            (own / "settlements.json").write_text(basis, encoding="utf-8")
            book, held = dict(manifest["inputs"])["books"], {"settlements_sha256": sha256(basis)}
            execution = desk.run(registry, trading, released(dev, universe, world), tables(dev, universe, fitted, record), book_sha256=book, seed=seed, code_commit=commit, basis=held)
            execution |= held | {"settlements": dict(sorted(Counter(r["status"] for r in settled).items())), "scope": scope(dev, universe, settled, record), "code_commit": commit, "dataset_commit": built}
            (own / "execution.json").write_text(json.dumps(execution | {"dataset_sha256": d.manifest["dataset_sha256"], "registry_head": registry.head()}, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for r in record:
        r["mapping_status"] = status[r["sample_id"]]
    record.sort(key=lambda r: (r["fold"], r["model"], r["sample_id"]))
    pq.write_table(pa.Table.from_pylist(record, pa.schema([pa.field(k, v) for k, v in ANSWERS.items()])), own / "predictions.parquet", compression="zstd")
    report |= {"dataset_commit": built, "devset_report_sha256": sha256(original), "snapshot_id": d.snapshot_id, "dataset_sha256": d.manifest["dataset_sha256"], "predictions_sha256": sha256((own / "predictions.parquet").read_bytes()), "mapping_status": dict(sorted(Counter(status.values()).items())), "mapping_status_scored": scored_status(dev, vault, record, status, report["universe"].get("common_scored", 0)), "note": "合成数据只核对实现，差异不代表市场" + ("。合约经探索查询得来，规则映射可能尚未核准，只供探索与诊断，没有回放成交" if explored else "")}
    (own / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return report
