"""最高温的联合分布：全天最高 = max(已观测最高 + 观测与结算之差, 剩余时段最高)。

剩余时段最高 = 单批次预报的剩余时段最高 + 误差。各模型只在误差分布上不同：EMPIRICAL 直接用同提前期的历史
残差；ROLLING 按站点、季节、提前量滚动估计偏差与方差；NOWCAST 再用同一批次当前已暴露的误差修正。各分桶由同一个分布函数求差得到，因此必然联合一致。
"""

import math
from bisect import bisect_left
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import date
from decimal import Decimal
from statistics import NormalDist

from kqr.core.canonical import digest, sha256
from kqr.core.strict import strict
from kqr.models.weather_high.buckets import Bucket
from kqr.models.weather_high.day import Station, civil_day, climate_day
from kqr.models.weather_high.inputs import NUMBER, Obs, Run, floor_f, to_f

HOUR = 3600 * 10**9
UNSPECIFIED = "unspecified"  # 未声明预报产品，只与同样未声明的样本合用
EMPIRICAL, ROLLING, NOWCAST = "empirical", "rolling", "nowcast"
SIMPLE = "simple"  # 无需历史的对照：剩余时段为预报值加固定宽度的正态误差，已观测部分为观测下限加固定的结算误差，两者取大
SIMPLE_EXCESS = [0, 1]  # 对照所设的结算减观测下限：读数舍入使下限常低一度。另有与学习型模型相同的均匀平滑，因此下限不是硬约束
VERSION = 1  # 计算方法变化时递增，进入模型编号
EXCESS = range(-3, 7)  # 结算值减观测最低可能值；超出者计入端点
RARE_COUNT, RARE_WEIGHT = 0.2, 100  # 异常结算与小数结算的先验：约千分之二，权重相当于一百个站日
MAX_RUN_AGE = 24 * HOUR  # 更早初始化的批次不再使用
ERROR_WINDOW = 3 * HOUR  # 当前误差取最近多长时间的读数
UNIT = NormalDist()
Cdf = Callable[[int], float]


@dataclass(frozen=True)
@strict
class Source:
    """某个特征或缺失的依据。at_ns 为最后一个依据的可用时刻；V3 时是假定的时刻。"""

    name: str
    evidence_ids: tuple[str, ...]
    at_ns: int
    tier: str


@dataclass(frozen=True)
@strict
class Absent:
    """不能给出概率及其原因。不以默认概率代替。"""

    reason: str
    source: Source | None = field(default=None, compare=False)  # 由哪些可见证据得出；没有任何可见证据时为空


# ---- 特征 ----


@dataclass(frozen=True)
@strict
class Features:
    station: str
    regime: str  # 结算制度，由规则映射给出
    day: date
    decision_ns: int
    phase: str  # before、during、after
    slot_h: int  # 决策时刻相对气候日开始的整小时数，向下取整
    lead_h: int | None  # 批次初始化至气候日结束的整小时数
    floor: int | None  # 已观测最高温的最低可能值
    rest_f: float | None  # 预报的剩余时段最高温
    error_f: float | None  # 最近读数减同一批次的预报，只在进行中有
    run_id: str | None
    tier: str  # 所用输入的最差可见档位
    flags: tuple[str, ...]
    sources: tuple[Source, ...]
    product: str = UNSPECIFIED  # 预报产品与步长，由取数时核对


def features(
    station: Station, day: date, regime: str, decision_ns: int, runs: Iterable[Run], observations: Iterable[Obs], *,
    max_run_age_ns: int = MAX_RUN_AGE, max_step_ns: int = 3 * HOUR, max_obs_gap_ns: int = 75 * 60 * 10**9, assumed_delay_ns: int | None = None,
    product: str = UNSPECIFIED,
) -> Features | Absent:  # fmt: skip
    """只使用决策时刻已可见的输入。assumed_delay_ns 只供探索：为没有发布证据的批次假设一个时延，结果恒为 V3。"""
    if type(decision_ns) is not int:
        raise ValueError("决策时刻须为整数纳秒")
    start, end = climate_day(station, day)
    civil_start, civil_end = civil_day(station, day)
    phase = "before" if decision_ns < start else "during" if decision_ns < end else "after"
    sources, floor, rest, error, run = [], None, None, None, None
    highs = {"standard": [], "civil": []}

    if phase != "before":
        rows = _readings(observations, min(start, civil_start), end, decision_ns)
        if isinstance(rows, Absent):
            return rows
        inside = [o for o in rows if o.observed_at_ns >= start]
        if not _dense([o.observed_at_ns for o in inside], start, min(decision_ns, end), max_obs_gap_ns):
            return Absent("observation_gap", _source("inputs", inside) if inside else None)
        floor = max(floor_f(o.temperature_c) for o in inside)
        sources.append(_source("floor", inside))
        highs["standard"].append(floor)
        highs["civil"] += [floor_f(o.temperature_c) for o in rows if civil_start <= o.observed_at_ns < civil_end]

    if phase != "after":
        visible = [(r.initialized_at_ns, at, r) for r in runs if (at := _run_available(r, assumed_delay_ns)) is not None and at <= decision_ns]
        if not visible:
            return Absent("no_visible_run")
        newest = max(x[:2] for x in visible)
        same = [r for init, at, r in visible if (init, at) == newest]
        run, run_at = min(same, key=lambda r: r.evidence_id), newest[1]
        basis = Source("inputs", tuple(sorted({r.evidence_id for r in same})), run_at, max(r.tier for r in same))
        if len({(r.run_id, r.points) for r in same}) > 1:
            return Absent("forecast_conflict", basis)
        if decision_ns - run.initialized_at_ns > max_run_age_ns:
            return Absent("run_too_old", basis)
        begin = max(start, decision_ns)
        rest = _run_max(run, begin, end, max_step_ns)
        if rest is None:
            return Absent("run_does_not_cover_day", basis)
        sources.append(Source("rest_f", (run.evidence_id,), run_at, run.tier))
        if phase == "during":
            recent = [o for o in inside if o.observed_at_ns > decision_ns - ERROR_WINDOW and o.observed_at_ns >= run.points[0][0]]
            if recent:
                error = sum(to_f(o.temperature_c, "degC") - _run_at(run, o.observed_at_ns) for o in recent) / len(recent)
                s = _source("error_f", recent)
                sources.append(Source("error_f", (*s.evidence_ids, run.evidence_id), max(s.at_ns, run_at), max(s.tier, run.tier)))
        highs["standard"].append(round(rest))
        civil_rest = _run_max(run, max(civil_start, decision_ns, run.points[0][0]), civil_end, max_step_ns)
        if civil_rest is not None:
            highs["civil"].append(round(civil_rest))

    uncertain = max(highs["standard"]) != max(highs["civil"], default=None)
    lead = None if run is None else (end - run.initialized_at_ns) // HOUR
    return Features(station.code, regime, day, decision_ns, phase, (decision_ns - start) // HOUR, lead, floor, rest, error,
                    run and run.run_id, max(s.tier for s in sources), ("day_boundary_uncertain",) if uncertain else (), tuple(sources), product)  # fmt: skip


def _source(name: str, rows: list[Obs]) -> Source:
    return Source(name, tuple(o.evidence_id for o in rows), max(o.available_at_ns for o in rows), max(o.tier for o in rows))


def _run_available(run: Run, assumed_delay_ns: int | None) -> int | None:
    if run.tier == "V3":
        return None if assumed_delay_ns is None else run.initialized_at_ns + assumed_delay_ns
    return run.available_at_ns


def _readings(observations: Iterable[Obs], start: int, end: int, decision_ns: int) -> list[Obs] | Absent:
    """每个观测时刻先取当时可见的最新版本，再判断该版本是否自相矛盾，最后去掉没有温度的。结果与读入顺序无关。"""
    latest: dict[int, list[Obs]] = {}
    for o in observations:
        if o.available_at_ns is None or o.available_at_ns > decision_ns or not start <= o.observed_at_ns < min(end, decision_ns + 1):
            continue
        old = latest.get(o.observed_at_ns)
        if old is None or o.available_at_ns > old[0].available_at_ns:
            latest[o.observed_at_ns] = [o]
        elif o.available_at_ns == old[0].available_at_ns:
            old.append(o)
    clash = [o for t in sorted(latest) if len({o.temperature_c for o in latest[t]}) > 1 for o in latest[t]]
    if clash:
        return Absent("observation_conflict", _source("inputs", sorted(clash, key=lambda o: o.evidence_id)))
    chosen = [min(latest[t], key=lambda o: o.evidence_id) for t in sorted(latest)]
    return [o for o in chosen if o.temperature_c is not None]


def _dense(times: list[int], start: int, end: int, gap: int) -> bool:
    edges = [start, *times, end]
    return bool(times) and all(b - a <= gap for a, b in zip(edges, edges[1:]))


def _run_max(run: Run, begin: int, end: int, step: int) -> float | None:
    """[begin, end] 内的最高值，两端线性插值。任何一处间隔过大或够不到端点即为空。"""
    p = run.points
    used = [i for i in range(len(p) - 1) if p[i][0] < end and p[i + 1][0] > begin]
    if begin >= end or not used or p[used[0]][0] > begin or p[used[-1] + 1][0] < end or any(p[i + 1][0] - p[i][0] > step for i in used):
        return None

    return max(_run_at(run, begin), _run_at(run, end), *(v for t, v in p if begin <= t <= end))


def _run_at(run: Run, t: int) -> float:
    """时刻须在批次范围内。"""
    (t0, v0), (t1, v1) = next((a, b) for a, b in zip(run.points, run.points[1:]) if a[0] <= t <= b[0])
    return v0 + (v1 - v0) * (t - t0) / (t1 - t0)


# ---- 训练样本 ----


def whole(value: str | None) -> int | None:
    """最终值原文为整数时的数值，小数与文本为空。"""
    m = NUMBER.fullmatch(value or "")
    return int(Decimal(value)) if m and not (m[1] or "").strip("0") else None


@dataclass(frozen=True)
@strict
class Label:
    """交易所最终值。scalar 表示标量支付，即支付无法由规则事先确定。"""

    day: date
    value: str | None  # 原文，出现过区间文本
    scalar: bool
    known_at_ns: int  # V3 时为假定的时刻
    regime: str
    tier: str
    evidence_id: str

    @property
    def kind(self) -> str:
        if self.scalar:
            return "abnormal"
        m = NUMBER.fullmatch(self.value or "")
        return "text" if not m else "gap" if (m[1] or "").strip("0") else "whole"

    @property
    def whole(self) -> int | None:
        return None if self.scalar else whole(self.value)


@dataclass(frozen=True)
@strict
class Sample:
    """一个站日在某一决策时刻的预报误差。"""

    station: str
    regime: str
    day: date
    slot_h: int
    lead_h: int
    residual: float
    error: float | None  # 决策时刻的当前误差
    known_at_ns: int
    tier: str
    product: str = UNSPECIFIED


@dataclass(frozen=True)
@strict
class Outcome:
    """一个站日的结算情况。excess 为结算值减全天观测的最低可能值，观测不全时为空。

    kind: whole 整数；gap 小数，可能落在两桶之间；text 普通结算但没有可用数值；abnormal 标量支付。
    """

    station: str
    regime: str
    day: date
    excess: int | None
    kind: str
    known_at_ns: int
    tier: str


def rest_high(f: Features, observations: Iterable[Obs], label: Label, *, max_obs_gap_ns: int = 75 * 60 * 10**9) -> tuple[int, Source] | None:
    """决策之后至气候日结束的观测最高及其依据。观测不全时为空。"""
    end = f.decision_ns - f.decision_ns % HOUR + (24 - f.slot_h) * HOUR  # 气候日边界总在整点
    rows = _readings((o for o in observations if o.observed_at_ns > f.decision_ns), f.decision_ns, end, label.known_at_ns)
    if isinstance(rows, Absent) or not _dense([o.observed_at_ns for o in rows], f.decision_ns, end, max_obs_gap_ns):
        return None
    return max(round(to_f(o.temperature_c, "degC")) for o in rows), _source("rest_high", rows)


def day_floor(station: Station, label: Label, observations: Iterable[Obs]) -> tuple[int, Source] | None:
    """标签公布时可见的全天观测最高的最低可能值。观测不全时为空。"""
    _, end = climate_day(station, label.day)
    if label.known_at_ns < end:
        return None  # 标签早于日终时，当时还没有全天观测
    f = features(station, label.day, label.regime, label.known_at_ns, [], observations)
    return None if isinstance(f, Absent) else (f.floor, f.sources[0])


def sample(f: Features, observations: Iterable[Obs], label: Label) -> Sample | None:
    """开始前以交易所最终值为目标。进行中以剩余时段的观测最高为目标，因为全天最高可能早已出现。"""
    if f.phase == "after" or label.whole is None or (label.day, label.regime) != (f.day, f.regime):
        return None
    if f.phase == "before":
        target, known, tier = label.whole, label.known_at_ns, max(f.tier, label.tier)
    elif found := rest_high(f, observations, label):
        # 是否入样取决于最终值为整数，因此同样依赖标签
        target, known, tier = found[0], max(found[1].at_ns, label.known_at_ns), max(f.tier, found[1].tier, label.tier)
    else:
        return None
    return Sample(f.station, f.regime, f.day, f.slot_h, f.lead_h, target - f.rest_f, f.error_f, known, tier, f.product)


def outcome(station: Station, label: Label, observations: Iterable[Obs]) -> Outcome:
    found = day_floor(station, label, observations) if label.whole is not None else None
    excess, tier = (label.whole - found[0], max(label.tier, found[1].tier)) if found else (None, label.tier)
    return Outcome(station.code, label.regime, label.day, excess, label.kind, label.known_at_ns, tier)


# ---- 概率 ----


@dataclass(frozen=True)
@strict
class Params:
    window_days: int
    shrink: int  # 收缩强度，以等效样本数计：季节向全窗口收缩，全窗口方差向先验收缩
    prior_sd_f: float
    min_samples: int
    regimes: tuple[str, ...]  # 已登记可以合并训练的结算制度
    confidence: float = 0.9

    def __post_init__(self):
        if self.window_days < 1 or self.shrink < 1 or not self.prior_sd_f > 0 or self.min_samples < 2 or not self.regimes or not 0 < self.confidence < 1:
            raise ValueError("参数不合法")


@dataclass(frozen=True)
@strict
class BucketProbability:
    ticker: str
    p: float
    low: float
    high: float


@dataclass(frozen=True)
@strict
class Prediction:
    model_id: str
    history_id: str
    features: Features
    buckets: tuple[BucketProbability, ...]
    p_gap: float  # 最终值为小数且落在两桶之间，全部市场为 NO
    p_abnormal: float  # 标量支付。各桶、p_gap、p_abnormal 之和为 1
    pmf: tuple[tuple[int, float], ...]  # 正常结算条件下的整数分布，两端并入尾部
    n_samples: int
    n_outcomes: int
    tier: str


def predict(kind: str, params: Params, f: Features, buckets: tuple[Bucket, ...], samples: Iterable[Sample], outcomes: Iterable[Outcome],
            fit_ns: int | None = None) -> Prediction | Absent:  # fmt: skip
    """buckets 须经 partition 核对。历史中在 fit_ns（默认为决策时刻）尚未公布的、同一站日及以后的，一律不用。"""
    fit_ns = f.decision_ns if fit_ns is None else fit_ns
    if type(fit_ns) is not int or fit_ns > f.decision_ns:
        raise ValueError("拟合时刻须为整数纳秒，且不晚于决策")
    if f.regime not in params.regimes:
        return Absent("regime_not_registered")
    if kind == NOWCAST and f.phase == "during" and f.error_f is None:
        return Absent("no_current_error")
    if kind == SIMPLE:
        samples, outcomes = (), ()
    past = _known(outcomes, params, f, fit_ns)
    seen = [o.excess for o in past if o.excess is not None]
    rows = [] if f.phase == "after" else _known((s for s in samples if (s.product, s.slot_h, s.lead_h) == (f.product, f.slot_h, f.lead_h)), params, f, fit_ns)
    if kind == NOWCAST and f.error_f is not None:
        rows = [s for s in rows if s.error is not None]
    if kind == SIMPLE:
        seen = SIMPLE_EXCESS
    elif len(past) < params.min_samples or (f.phase != "before" and len(seen) < params.min_samples) or (f.phase != "after" and len(rows) < params.min_samples):
        return Absent("insufficient_history")

    z = UNIT.inv_cdf((1 + params.confidence) / 2)
    observed = _excess_cdf(f.floor, seen) if f.floor is not None else None
    counts = [len(seen)] if observed else []  # 按频数估计的部分，区间用 Wilson 公式
    if f.rest_f is None:
        rest = [None]
    elif kind in (ROLLING, NOWCAST):
        rest = _rolling(params, f, rows, z, _slope(rows, params.shrink) if kind == NOWCAST and f.error_f is not None else 0.0)
    elif kind in (EMPIRICAL, SIMPLE):
        rest = [_empirical(params, f, rows)]
        counts.append(len(rows))
    else:
        raise ValueError(f"模型 {kind!r} 未知")

    joint = [_product(observed, r) for r in rest]  # 首个为点估计，其余只用于区间
    p_gap, p_abnormal = ((sum(o.kind == k for o in past) + RARE_COUNT) / (len(past) + RARE_WEIGHT) for k in ("gap", "abnormal"))
    out = []
    for b in buckets:
        each = [_mass(c, b) for c in joint]
        spread = [0.0, 1.0] if kind == SIMPLE else each + [w for n in counts for w in _wilson(each[0], n, z)]  # 没有样本可估误差，区间取全程
        out.append(BucketProbability(b.ticker, *((1 - p_gap - p_abnormal) * x for x in (each[0], min(spread), max(spread)))))
    model_id = digest({"model": f"weather_high/{kind}", "version": VERSION, "params": {k: repr(v) for k, v in asdict(params).items()}})
    history_id = sha256(repr((rows, past)))
    tier = max([f.tier, *(x.tier for x in rows), *(x.tier for x in past)])
    return Prediction(model_id, history_id, f, tuple(out), p_gap, p_abnormal, _pmf(joint[0], f), len(rows), len(past), tier)


def _known(rows: Iterable, params: Params, f: Features, fit_ns: int) -> list:
    """按站日排序，因此结果与读入顺序无关。"""
    kept = {}
    for x in rows:
        if x.station != f.station or x.regime not in params.regimes or x.known_at_ns >= fit_ns or not 0 < (f.day - x.day).days <= params.window_days:
            continue
        if kept.setdefault(x.day, x) != x:
            raise ValueError(f"{x.day} 有两份不同的历史样本")
    return [kept[d] for d in sorted(kept)]


def _season(day: date) -> int:
    return day.month % 12 // 3


def _slope(rows: list[Sample], shrink: int) -> float:
    """当前误差有多少会延续到剩余时段，向零收缩。"""
    n = len(rows)
    x, y = sum(s.error for s in rows) / n, sum(s.residual for s in rows) / n
    sxx = sum((s.error - x) ** 2 for s in rows)
    return sum((s.error - x) * (s.residual - y) for s in rows) / sxx * n / (n + shrink) if sxx else 0.0


def _rolling(params: Params, f: Features, rows: list[Sample], z: float, slope: float) -> list[Cdf]:
    """首个为点估计，其余由偏差与标准差的抽样误差展开，供区间使用；斜率自身的误差未计入。"""
    k, n = params.shrink, len(rows)
    left = [(s.day, s.residual - slope * s.error if slope else s.residual) for s in rows]
    mean = sum(r for _, r in left) / n
    var = (sum((r - mean) ** 2 for _, r in left) + k * params.prior_sd_f**2) / (n - 1 + k)
    own = [r for d, r in left if _season(d) == _season(f.day)]
    bias = (sum(own) + k * mean) / (len(own) + k)
    var = (sum((r - bias) ** 2 for r in own) + k * var) / (len(own) + k)
    n_eff = min(n, len(own) + k)
    sd, centre = math.sqrt(var), f.rest_f + bias + (slope * f.error_f if slope else 0.0)

    def normal(shift, scale):
        d = NormalDist(centre + shift * sd / math.sqrt(n_eff), sd * math.sqrt(1 + 1 / n_eff) * math.exp(scale / math.sqrt(2 * n_eff)))
        return lambda i: d.cdf(i + 0.5)

    grid = [z * i / 4 for i in range(-4, 5)]
    return [normal(0, 0)] + [normal(a, b) for a in grid for b in (-z, 0, z)]


def _empirical(params: Params, f: Features, rows: list[Sample]) -> Cdf:
    """历史残差的频数分布，另以一份样本的权重混入宽先验，使未出现过的误差不为零概率。"""
    values, prior = sorted(f.rest_f + s.residual for s in rows), NormalDist(f.rest_f, params.prior_sd_f)
    return lambda i: (bisect_left(values, i + 0.5) + prior.cdf(i + 0.5)) / (len(values) + 1)


def _excess_cdf(floor: int, seen: list[int]) -> Cdf:
    """观测与结算之差的频数分布，另加合计一份样本的均匀平滑。"""
    clipped = [min(max(x, EXCESS[0]), EXCESS[-1]) for x in seen]
    table = [sum((clipped.count(e) + 1 / len(EXCESS)) for e in EXCESS[: i + 1]) / (len(seen) + 1) for i in range(len(EXCESS))]
    return lambda i: 0.0 if i - floor < EXCESS[0] else 1.0 if i - floor >= EXCESS[-1] else table[i - floor - EXCESS[0]]


def _product(a: Cdf | None, b: Cdf | None) -> Cdf:
    """两个独立量取大者的分布函数。"""
    if a is None or b is None:
        return a or b
    return lambda i: a(i) * b(i)


def _mass(cdf: Cdf, b: Bucket) -> float:
    return (1.0 if b.hi is None else cdf(b.hi)) - (0.0 if b.lo is None else cdf(b.lo - 1))


def _pmf(cdf: Cdf, f: Features) -> tuple[tuple[int, float], ...]:
    known = [round(x) for x in (f.floor, f.rest_f) if x is not None]
    lo, hi = min(known), max(known)
    while cdf(lo - 1) > 1e-9:
        lo -= 1
    while cdf(lo) < 1e-9:
        lo += 1
    while cdf(hi) < 1 - 1e-9:
        hi += 1
    edges = [0.0, *(cdf(i) for i in range(lo, hi)), 1.0]
    return tuple((lo + i, b - a) for i, (a, b) in enumerate(zip(edges, edges[1:])))


def _wilson(p: float, n: int, z: float) -> tuple[float, float]:
    centre, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + (z / (2 * n)) ** 2)
    return max(0.0, (centre - half) / (1 + z * z / n)), min(1.0, (centre + half) / (1 + z * z / n))
