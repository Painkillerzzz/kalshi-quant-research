"""三个数据域的合成样本与两条直连路径。用来验收接入，不代表市场，任何指标都没有研究含义。

样本由本文件编造，只用数据入口的类型；真实域样本就绪后换成它们的读取对象即可，训练与推理代码不变。
"""

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

from kqr.data.types import Axis, FeatureSet, FeatureSpec, Sample, Sequence, SequenceSpec, Slice, Stamp, Step, UniverseRow, Value, shard_of
from kqr.learn.artifact import Artifact, runtime
from kqr.learn.linear import SoftmaxLinear
from kqr.learn.predictions import Predictor
from kqr.learn.sequences import Collator, SeriesPrep
from kqr.learn.tabular import TabularPrep
from kqr.learn.training import Scope, Tally, Targets
from kqr.models.interface import Label, MarketTerms, TrainingExample
from kqr.research.experiment import SplitPlan
from kqr.research.splits import assign

S = 10**9
H = 3600 * S
DAY = 24 * H
T0 = 20_000 * DAY


@dataclass(frozen=True)
class Memory:
    """内存中的 DataAccess，只供演示与测试。"""

    use = "training"  # 合成数据

    features: FeatureSet
    rows: tuple[Slice, ...]
    snapshot_id: str = "synthetic"
    _at: dict = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self):
        ordered = sorted(((s.sample.decision_time_ns, s.sample.sample_id, s) for s in self.rows), key=lambda x: x[:2])
        self._at.update({i: s for _, i, s in ordered})

    def get(self, sample_id: str) -> Slice:
        return self._at[sample_id]

    def slices(self, *, start_ns=None, end_ns=None, entities=None, sample_ids=None, columns=None, shard=(0, 1)):
        if (start_ns, end_ns, entities, columns) != (None,) * 4:
            raise NotImplementedError("演示只支持按样本键与分片读取")
        wanted = None if sample_ids is None else set(sample_ids)
        return (s for i, s in self._at.items() if (wanted is None or i in wanted) and shard_of(i, shard[1]) == shard[0])


@dataclass(frozen=True)
class World:
    access: Memory
    states: tuple[str, ...]
    outcomes: Callable[[Slice], tuple[tuple[str, tuple[str, ...]], ...]]
    labels: Mapping[str, int]  # 样本 → 状态序号
    known_at_ns: Mapping[str, int]
    plan: SplitPlan
    universe: Mapping[str, UniverseRow]  # 样本 → 全集中的一行

    def group(self, sample_id: str) -> str:
        return self.access.get(sample_id).group_id


@dataclass(frozen=True)
class Fold:
    scope: Scope
    validation: frozenset[str]
    test: frozenset[str]
    excluded: Mapping[str, int]

    @property
    def train(self) -> frozenset[str]:
        return self.scope.ids


def _spec(name: str, unit: str = "", dtype: str = "fixed", places: int = 0, **kw) -> FeatureSpec:
    return FeatureSpec(name, dtype, unit, name, ("synthetic",), places=places, **kw)


def _seen(at: int, seq: int = 0) -> Stamp:
    return Stamp((f"syn:{at}:{seq}",), "V1", at, received_at_ns=at, seq=seq)


def _value(name: str, v, at: int, reason: str = "not_yet_available") -> Value:
    return Value(name, None, reason) if v is None else Value(name, v, stamp=_seen(at))


def _sequence(name: str, steps: list[Step]) -> Sequence:
    return Sequence(name, tuple(steps)) if steps else Sequence(name, (), "not_yet_available")


def _full(at: int, values, seen: int | None = None, reason: str = "no_level") -> Step:
    values = tuple(values)
    return Step(at, values, tuple(reason if v is None else None for v in values), _seen(at if seen is None else seen))


def _terms(ticker: str, at: int, close: int) -> MarketTerms:
    return MarketTerms(ticker, "synthetic", "greater", "0", None, "synthetic", close, f"terms:{ticker}", "V1", at)


def _plan(days: int, train: int, rest: int, rule: str) -> SplitPlan:
    return SplitPlan(T0, T0 + days * DAY, train * DAY, rest * DAY, rest * DAY, rest * DAY, H, True, rule, T0 + (days + 1) * DAY, T0 + (days + 2) * DAY)


def _world(features, pieces, states, outcomes, known, plan, series) -> World:
    access = Memory(features, tuple(s for s, _ in pieces))
    labels = {s.sample.sample_id: y for s, y in pieces}
    universe = {s.sample.sample_id: UniverseRow(s.sample, series, (s.group_id,), tuple(m.ticker for m in s.terms), s.group_id, ("synthetic",)) for s, _ in pieces}
    return World(access, states, outcomes, labels, {s.sample.sample_id: known(s) for s, _ in pieces}, plan, universe)


def _btc(rng) -> World:
    """每份合约七个时点。盘口与逐笔带缺档，指数偶有缺秒。"""
    book = SequenceSpec("book", "grid", 300 * S, 6, (_spec("price", "USD", places=4), _spec("size", "contract")), step_ns=10 * S, axes=(Axis("side", ("bid", "ask")), Axis("level", ("0", "1"))))
    trades = SequenceSpec("trades", "source", 300 * S, 8, (_spec("price", "USD", places=4), _spec("side", dtype="category", categories=("yes", "no"))))
    index = SequenceSpec("index", "grid", 300 * S, 10, (_spec("value", "USD", places=2),), step_ns=5 * S)
    features = FeatureSet("demo-btc15m", "1", (_spec("gap", "USD", places=2), _spec("vol", "USD", places=2), _spec("spread", "USD", places=4), _spec("quote_ok", dtype="bool")), (book, trades, index))
    pieces = []
    for k in range(64):  # 每天 8 份，共 8 天
        close = T0 + (k // 8) * DAY + (k % 8 + 1) * 900 * S
        walk = np.cumsum(rng.normal(0, 200, 91))  # 每 10 秒一步
        for left in (840, 600, 300, 120, 60, 30, 10):
            t = close - left * S
            now, quoted = int(walk[90 - left // 10]), rng.random() > 0.1
            mid = int(10_000 / (1 + math.exp(-now / (200 * math.sqrt(left / 10)))))
            side = lambda p, n: [v for d in range(2) for v in ((p + n * d, int(rng.integers(1, 500))) if 0 < p + n * d < 10_000 and quoted else (None, None))]  # noqa: E731
            steps = [_full(t - j * 10 * S, (*side(mid - 100, -100), *side(mid + 100, 100))) for j in range(min(5, (900 - left) // 10), -1, -1)]
            fills = [_full(t - (j * 7 + 1) * S, (mid, "yes" if rng.random() * 10_000 < mid else "no")) for j in range(int(rng.integers(0, 8)), 0, -1)]
            ticks = [_full(t - j * 5 * S, (6_000_000 + now if rng.random() > 0.05 else None,), reason="not_yet_available") for j in range(9, -1, -1)]
            values = (_value("gap", now, t), _value("vol", int(200 * math.sqrt(left / 10)), t), _value("spread", 200 if quoted else None, t), _value("quote_ok", bool(quoted), t))
            sample = Sample("synthetic", "btc15m", ("slot", "SYNBTC", str(close // S)), t, "demo/1")
            pieces.append((Slice(sample, "synthetic", features.feature_version, f"SYNBTC-{k}", (_terms(f"SYNBTC-{k}-T", close - 900 * S, close),), values, (_sequence("book", steps), _sequence("trades", fills), _sequence("index", ticks))), int(walk[90] < 0)))
    return _world(features, pieces, ("yes", "no"), lambda s: (("yes", (s.terms[0].ticker,)), ("no", ())), lambda s: s.terms[0].close_time_ns + 60 * S, _plan(8, 4, 1, "event"), "SYNBTC")


def _weather(rng) -> World:
    """两站，每站日三个时点。四个状态合起来覆盖全部温度，三个分桶市场之外的空隙单列。"""
    runs = SequenceSpec("runs", "source", 48 * H, 4, (_spec("t2m", "degF", places=1), _spec("dew", "degF", places=1)), axes=(Axis("lead", ("0", "6", "12", "18")),))
    obs = SequenceSpec("obs", "source", 24 * H, 12, (_spec("temp", "degF", places=1),))
    features = FeatureSet("demo-weather", "1", (_spec("forecast_max", "degF", places=1), _spec("observed_max", "degF", places=1), _spec("lead", "h"), _spec("station", dtype="category")), (runs, obs))
    pieces = []
    for d in range(30):
        for station in ("SYNA", "SYNB"):
            normal = 60 + 5 * (station == "SYNB")
            high = normal + rng.normal(0, 6)
            bucket = 0 if high < normal - 4 else 1 if high < normal + 4 else 2 if high < normal + 9 else 3
            for hour in (6, 12, 18):
                t = T0 + d * DAY + hour * H
                guess = high + rng.normal(0, 4 - hour / 6)
                steps = []
                for back in (18, 12, 6):
                    start = t - back * H
                    gone = rng.random() < 0.1
                    curve = [None if gone and j == 3 else v for j in range(4) for v in (int(10 * (guess - 8 + 3 * j)), 400)]
                    steps.append(_full(start, [None if gone and j >= 6 else v for j, v in enumerate(curve)], seen=start + 4 * H, reason="not_yet_available"))
                seen = [_full(t - j * H, (int(10 * (high - 10 + hour / 2 - j)),), seen=t - j * H + 600 * S) for j in range(min(hour, 9) - int(rng.integers(0, 3)), 0, -1)]
                top = max((x.values[0] for x in seen), default=None) if rng.random() > 0.1 else None
                values = (_value("forecast_max", int(10 * guess), t), _value("observed_max", top, t), _value("lead", 24 - hour, t), _value("station", station, t))
                event = f"SYNHIGH-{station}-{d}"
                sample = Sample("synthetic", "weather_high", ("station_day", station, str(d)), t, "demo/1")
                terms = tuple(_terms(f"{event}-{b}", T0 + (d - 1) * DAY, T0 + (d + 1) * DAY) for b in ("LOW", "MID", "HIGH"))
                pieces.append((Slice(sample, "synthetic", features.feature_version, event, terms, values, (_sequence("runs", steps), _sequence("obs", seen))), bucket))

    def outcomes(s: Slice):
        low, mid, high = (m.ticker for m in s.terms)
        return ("low", (low,)), ("mid", (mid,)), ("high", (high,)), ("above_all", ())

    return _world(features, pieces, ("low", "mid", "high", "above_all"), outcomes, lambda s: s.terms[0].close_time_ns + 6 * H, _plan(30, 16, 5, "station_day"), "SYNHIGH")


def _nba(rng) -> World:
    """单场赛前胜负，两队同组。两队历史长短不一，赛程与盘口各带掩码。"""
    past = (_spec("margin", "point"), _spec("home", dtype="bool"), _spec("rest", "day"))
    home, away = (SequenceSpec(f"{side}_recent", "source", 60 * DAY, 5, past) for side in ("home", "away"))
    slate = SequenceSpec("slate", "source", DAY, 6, (_spec("rating_gap", "point"), _spec("postponed", dtype="bool")))  # 当日其他比赛，开赛时刻可在未来
    book = SequenceSpec("book", "grid", 6 * H, 4, (_spec("price", "USD", places=4),), step_ns=H, axes=(Axis("side", ("bid", "ask")),))
    features = FeatureSet("demo-nba", "1", (_spec("rating_gap", "point"), _spec("rest_home", "day"), _spec("rest_away", "day"), _spec("price", "USD", places=4)), (home, away, slate, book))
    strength = rng.normal(0, 6, 12)
    pieces = []
    for d in range(40):
        teams = rng.permutation(12)[:8]
        gaps = [int(round(strength[a] - strength[b] + 2)) for a, b in zip(teams[::2], teams[1::2])]
        for g, (a, b) in enumerate(zip(teams[::2], teams[1::2])):
            start, t = T0 + d * DAY + (18 + g) * H, T0 + d * DAY + 17 * H
            won, quoted = rng.normal(gaps[g], 10) > 0, rng.random() > 0.15
            price = int(10_000 / (1 + math.exp(-gaps[g] / 6)))
            recent = lambda team: [_full(t - j * 2 * DAY, (int(rng.normal(strength[team], 10)), bool(rng.integers(2)), int(rng.integers(1, 4)))) for j in range(min(d // 2, int(rng.integers(2, 6))), 0, -1)]  # noqa: E731
            others = [_full(T0 + d * DAY + (18 + j) * H, (gaps[j], bool(rng.random() < 0.1)), seen=t - 2 * H) for j in range(4) if j != g]
            quotes = [_full(t - j * H, (price - 100, price + 100) if quoted else (None, price + 100)) for j in range(3, -1, -1)]
            values = (_value("rating_gap", gaps[g], t), _value("rest_home", int(rng.integers(1, 4)), t), _value("rest_away", int(rng.integers(1, 4)), t), _value("price", price if quoted else None, t))
            event = f"SYNGAME-{d}-{g}"
            terms = tuple(_terms(f"{event}-{x}", t - DAY, start + 3 * H) for x in ("HOME", "AWAY"))
            sample = Sample("synthetic", "nba_game", ("game", f"{d}-{g}"), t, "demo/1")
            pieces.append((Slice(sample, "synthetic", features.feature_version, event, terms, values, (_sequence("home_recent", recent(a)), _sequence("away_recent", recent(b)), _sequence("slate", others), _sequence("book", quotes))), int(not won)))
    return _world(features, pieces, ("home", "away"), lambda s: (("home", (s.terms[0].ticker,)), ("away", (s.terms[1].ticker,))), lambda s: s.terms[0].close_time_ns + H, _plan(40, 24, 7, "event"), "SYNGAME")


DOMAINS = {"btc15m": _btc, "weather_high": _weather, "nba_game": _nba}


def build(name: str, *, seed: int) -> World:
    return DOMAINS[name](np.random.default_rng(seed))


# ---- 切分、训练、推理 ----


def request(w: World, s: Slice):
    return s.request(w.universe[s.sample.sample_id], w.access.features)


def example(w: World, s: Slice) -> TrainingExample:
    won, at = dict(w.outcomes(s))[w.states[w.labels[s.sample.sample_id]]], w.known_at_ns[s.sample.sample_id]
    return TrainingExample(request(w, s), tuple(Label(m.ticker, "yes" if m.ticker in won else "no", f"result:{m.ticker}", "V1", at) for m in s.terms), s.group_id)


def splits(w: World) -> tuple[Fold, ...]:
    """切分规则全部由 kqr.research.splits 执行。"""
    by_example = {id(e := example(w, s)): (s.sample.sample_id, e) for s in w.access.slices()}
    found = assign(w.plan, [e for _, e in by_example.values()])
    names = lambda part: frozenset(by_example[id(e)][0] for e in part)  # noqa: E731
    return tuple(Fold(Scope(a.fold.index, a.fold.fit_time_ns, names(a.train)), names(a.validation), names(a.test), a.excluded) for a in found)


def train(w: World, fold: Fold, path: str, *, seed: int, epochs: int = 3) -> Artifact:
    """path 为 table 或 deep。标签只取训练段。"""
    samples = tuple(w.access.slices(sample_ids=fold.scope.ids))
    targets = Targets.of(fold.scope, {i: w.labels[i] for i in fold.scope.ids}, samples)
    return _fit(w.access, fold.scope, samples, targets, w.states, path, seed=seed, epochs=epochs, tally=Tally(targets.lookup()))


def fit_round(r, path: str, *, epochs: int = 3) -> Artifact:
    """开发集一轮的训练，只用 kqr.learn.launch.Round 给出的样本、目标与登记。"""
    return _fit(Memory(r.features, r.samples, r.snapshot_id), r.scope, r.samples, r.targets, r.states, path, seed=r.seed, epochs=epochs, tally=r.tally)


def _fit(access: Memory, scope: Scope, samples: tuple[Slice, ...], targets: Targets, states: tuple[str, ...], path: str, *, seed: int, epochs: int, tally: Tally) -> Artifact:
    static = TabularPrep.fit(access.features, samples, scope)
    preps, config = {"static": static.to_json()}, {"path": path}
    if path == "table":
        x = static.transform(samples).take(targets.ids).x
        tally.whole(targets.ids, targets.y, targets.weight)
        arrays = SoftmaxLinear(len(states)).fit(x, targets.y, targets.weight).state()
    else:
        from kqr.learn import demo_net

        series = SeriesPrep.fit(access.features, samples, scope)
        preps["series"] = series.to_json()
        join = Collator(static, series)
        config |= {"epochs": epochs, "width": demo_net.WIDTH, "loader": demo_net.loader(access, join, targets, scope, seed=seed).config()}
        arrays = demo_net.fit(access, join, targets, scope, len(states), seed=seed, epochs=epochs, tally=tally)
    return Artifact(
        model_id=f"demo-{path}", output="settlement", states=states, unit="", feature_version=access.features.feature_version, fold=scope.fold, cutoff_ns=scope.cutoff_ns, scope_sha256=scope.digest(),
        training_digest=targets.digest, training_samples=len(targets.ids), snapshot_id=access.snapshot_id, seed=seed, config=config, preps=preps, arrays=arrays, code="demo", environment=runtime(),
        ready_at_ns=time.time_ns(), exploratory=False,
    )  # fmt: skip


def predict(a: Artifact, samples: list[Slice]) -> np.ndarray:
    """批量与逐时点共用。只凭保存的模型与切片，不需要训练数据。"""
    static = TabularPrep.from_json(a.preps["static"])
    if a.config["path"] == "table":
        return SoftmaxLinear.from_state(a.arrays).predict(static.transform(samples).x)
    from kqr.learn import demo_net

    return demo_net.predict(a.arrays, Collator(static, SeriesPrep.from_json(a.preps["series"]))(samples), len(a.states))


def predictor(w: World, a: Artifact) -> Predictor:
    return Predictor(a, lambda samples: predict(a, samples), w.outcomes, lambda s: request(w, s))
