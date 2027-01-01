"""与公共概率模型接口的互转。计算都在 model.py，这里不改变任何数值。

站点、预报产品与结算制度写入特征版本，因此为另一站点、产品或制度构造的请求会被拒绝。
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date

from kqr.core.canonical import digest
from kqr.models import interface as api
from kqr.models.weather_high import model as core
from kqr.models.weather_high.buckets import BucketError, bucket, partition
from kqr.models.weather_high.day import Station, climate_day

VALUES = ("floor", "rest_f", "error_f")


def feature_version(station: Station, regime: str, product: str) -> str:
    return f"weather_high/{core.VERSION}/{station.code}/{product}/{regime}"


def request(
    environment: str, series: str, event: str, markets: tuple[api.MarketTerms, ...], station: Station, day: date, regime: str, product: str,
    f: core.Features | core.Absent, decision_ns: int,
) -> api.PredictionRequest:  # fmt: skip
    """day 与 regime 由决策时可见的合约定义映射而来。"""
    version = feature_version(station, regime, product)
    unproven = any(m.tier == "V3" for m in markets)
    if isinstance(f, core.Absent):
        s = f.source
        row = api.Feature("inputs", None, f.reason, s.evidence_ids, tier=s.tier, **_at(s)) if s else api.Feature("inputs", None, f.reason)
        return api.PredictionRequest(environment, series, event, markets, decision_ns, version, (row,), exploratory=unproven or row.tier == "V3")
    if (f.station, f.day, f.regime, f.product, f.decision_ns) != (station.code, day, regime, product, decision_ns):
        raise ValueError("特征与合约的站点、日期、制度，或声明的产品、决策时刻不符")
    sources = {s.name: s for s in f.sources}

    def backed(name: str, value: float, s: core.Source) -> api.Feature:
        return api.Feature(name, float(value), None, s.evidence_ids, tier=s.tier, **_at(s))

    # 日期由合约定义得出，依据与合约定义相同。
    at = max(m.assumed_at_ns if m.tier == "V3" else m.available_at_ns for m in markets)
    terms = core.Source("day", tuple(m.evidence_id for m in markets), at, max(m.tier for m in markets))
    rows = [backed("day", day.toordinal(), terms)]
    rows += [backed(n, getattr(f, n), sources[n]) if getattr(f, n) is not None else api.Feature(n, None, "not_applicable") for n in VALUES]
    if f.lead_h is not None:
        rows.append(backed("lead_h", f.lead_h, sources["rest_f"]))
    rows.append(backed("boundary_uncertain", bool(f.flags), sources["floor" if f.rest_f is None else "rest_f"]))
    return api.PredictionRequest(environment, series, event, markets, decision_ns, version, tuple(rows), exploratory=unproven or f.tier == "V3")


def _at(s: core.Source) -> dict[str, int]:
    return {"assumed_at_ns" if s.tier == "V3" else "available_at_ns": s.at_ns}


class Model:
    """在 fit_ns 冻结的模型。"""

    def __init__(self, kind: str, params: core.Params, station: Station, regime: str, product: str, fit_ns: int, samples: Iterable[core.Sample], outcomes: Iterable[core.Outcome]):
        def known(rows):
            return sorted((x for x in rows if x.known_at_ns < fit_ns and x.station == station.code and x.regime in params.regimes), key=repr)

        self._kind, self._params, self._station, self._regime, self._product = kind, params, station, regime, product
        self._samples, self._outcomes = known(s for s in samples if s.product == product), known(outcomes)
        if kind == core.SIMPLE:
            self._samples, self._outcomes = [], []
        self._last: tuple | None = None
        rows = [*self._samples, *self._outcomes]
        self.card = api.ModelCard(
            model_id=f"weather_high/{kind}", model_version=str(core.VERSION), calibration_version="raw", feature_version=feature_version(station, regime, product),
            fit_time_ns=fit_ns, params_digest=digest({k: repr(v) for k, v in asdict(params).items()}),
            training_digest=digest([repr(x) for x in rows]) if rows else None, training_samples=len(rows), exploratory=any(x.tier == "V3" for x in rows),
        )  # fmt: skip

    def predict(self, req: api.PredictionRequest) -> api.Prediction | api.Abstention:
        if req.feature_version != self.card.feature_version:
            raise ValueError("请求属于其他站点、预报产品、结算制度或特征版本")
        given = {f.name: f for f in req.features}
        if "inputs" in given:
            return api.Abstention.answer(req, given["inputs"].reason, given["inputs"].evidence_ids)
        if any(m.strike_unit != "degF" for m in req.markets):
            return api.Abstention.answer(req, "unit_not_supported")
        try:
            table = partition(bucket(m.ticker, m.strike_type, m.floor_strike_raw, m.cap_strike_raw) for m in req.markets)
        except BucketError:
            return api.Abstention.answer(req, "buckets_not_a_partition")

        evidence = tuple(dict.fromkeys(e for x in req.features for e in x.evidence_ids))
        p, f = self._run(req, table)
        if isinstance(p, core.Absent):
            return api.Abstention.answer(req, p.reason, evidence)
        states = [api.State(b.ticker, b.p, (b.ticker,)) for b in p.buckets]
        states += [api.State("between_buckets", p.p_gap), api.State("abnormal", p.p_abnormal, abnormal=True)]
        return api.Prediction.answer(
            req, card=self.card, states=tuple(states), intervals={b.ticker: (b.low, b.high) for b in p.buckets}, interval_level=None if self._kind == core.SIMPLE else str(self._params.confidence),
            evidence_ids=evidence, strata={"phase": f.phase, "slot_h": str(f.slot_h)}, quality_flags=f.flags,
        )  # fmt: skip

    def degrees(self, req: api.PredictionRequest) -> tuple[tuple[int, float], ...]:
        """正常结算条件下的逐度分布，供追溯与核对。只用于 predict 已给出概率的请求。"""
        p, _ = self._run(req, partition(bucket(m.ticker, m.strike_type, m.floor_strike_raw, m.cap_strike_raw) for m in req.markets))
        return p.pmf

    def used(self, req: api.PredictionRequest) -> tuple[int, int]:
        """这次预测实际用到的历史误差数与历史站日数。只用于 predict 已给出概率的请求。"""
        p, _ = self._run(req, partition(bucket(m.ticker, m.strike_type, m.floor_strike_raw, m.cap_strike_raw) for m in req.markets))
        return p.n_samples, p.n_outcomes

    def learned_days(self, day: date) -> int:
        """预测该日时，窗口内有多少站日留下了可用的训练事实。某次预测还会按时段与提前期再筛。"""
        return len({x.day for x in (*self._samples, *self._outcomes) if 0 < (day - x.day).days <= self._params.window_days})

    def _run(self, req: api.PredictionRequest, table: tuple) -> tuple[core.Prediction | core.Absent, core.Features]:
        """predict、degrees、used 常对同一请求接连调用，只留最近一次。请求与结果都不可变，模型拟合后也不再改。"""
        last = self._last
        if last is None or last[0] is not req:
            f = _features(self._station, self._regime, self._product, req)
            last = self._last = req, (core.predict(self._kind, self._params, f, table, self._samples, self._outcomes, self.card.fit_time_ns), f)
        return last[1]


def _features(station: Station, regime: str, product: str, req: api.PredictionRequest) -> core.Features:
    """request 的逆运算。"""
    v = {f.name: f.value for f in req.features}
    day = date.fromordinal(int(v["day"]))
    start, _ = climate_day(station, day)
    phase = "before" if v["floor"] is None else "after" if v["rest_f"] is None else "during"
    return core.Features(
        station.code, regime, day, req.decision_time_ns, phase, (req.decision_time_ns - start) // core.HOUR,
        None if v.get("lead_h") is None else int(v["lead_h"]), None if v["floor"] is None else int(v["floor"]), v["rest_f"], v["error_f"], None,
        max(x.tier for x in req.features if x.tier), ("day_boundary_uncertain",) if v["boundary_uncertain"] else (), (), product,
    )  # fmt: skip


# ---- 训练 ----

FINAL, REST_HIGH, DAY_FLOOR = "final_value", "rest_high_f", "day_floor_f"


def group_id(station: Station, day: date) -> str:
    """同一站日的全部分桶、决策时刻与高低温市场共用。"""
    return f"{station.code}/{day.isoformat()}"


def targets(station: Station, f: core.Features, observations: Sequence[core.Obs], label: core.Label) -> tuple[api.Target, ...]:
    """由决策之后的事实构造数值目标。得不到的不给，训练时按缺失处理。"""

    def target(name: str, raw: str, evidence: str, at_ns: int, tier: str) -> api.Target:
        return api.Target(name, raw, evidence, tier, *((None, at_ns) if tier == "V3" else (at_ns, None)))

    out = [target(FINAL, label.value, label.evidence_id, label.known_at_ns, label.tier)] if label.value else []
    found = {REST_HIGH: core.rest_high(f, observations, label) if f.phase == "during" else None, DAY_FLOOR: core.day_floor(station, label, observations)}
    for name, x in found.items():
        # 只登记一个证据编号：取可用最晚的那条读数，其余由站点与时段反查。
        if x and x[1].at_ns > f.decision_ns:
            out.append(target(name, str(x[0]), x[1].evidence_ids[-1], x[1].at_ns, x[1].tier))
    return tuple(out)


class Trainer:
    """同一站点、同一预报产品的训练入口，结算制度可按登记合并。估计没有随机成分，seed 不起作用。"""

    def __init__(self, station: Station, regime: str, product: str):
        self._station, self._regime, self._product = station, regime, product

    def fit(self, examples: Sequence[api.TrainingExample], *, fit_time_ns: int, params: Mapping[str, str], seed: int) -> Model:
        names = {"kind", "window_days", "shrink", "prior_sd_f", "min_samples", "regimes", "confidence"}
        if set(params) != names or params["kind"] not in (core.EMPIRICAL, core.ROLLING, core.NOWCAST, core.SIMPLE):
            raise ValueError("参数名不符或模型未知")
        p = core.Params(int(params["window_days"]), int(params["shrink"]), float(params["prior_sd_f"]), int(params["min_samples"]),
                        tuple(params["regimes"].split(",")), float(params["confidence"]))  # fmt: skip
        days: dict[tuple[date, str], list[_Lesson]] = {}
        for x in examples:
            regime = x.request.feature_version.rpartition("/")[2]
            if x.request.feature_version != feature_version(self._station, regime, self._product) or regime not in p.regimes:
                raise ValueError("样本属于其他站点、预报产品、特征版本，或未登记的结算制度")
            if any(f.name == "inputs" for f in x.request.features):
                continue  # 当时就放弃的样本没有特征可学
            f = _features(self._station, regime, self._product, x.request)
            if x.group_id != group_id(self._station, f.day):
                raise ValueError(f"分组 {x.group_id!r} 与站日不符")
            # 先按拟合时刻去掉尚不可知的事实，再归并；否则晚到的目标会改变更早的拟合。
            if all(_known_at(y) < fit_time_ns for y in x.labels):
                days.setdefault((f.day, regime), []).append(_Lesson(f, x.labels, {t.name: t for t in x.targets if _known_at(t) < fit_time_ns}))
        samples, outcomes = [], []
        for rows in days.values():
            label = _settled(rows)
            outcomes.append(_outcome(rows, label))
            samples += [s for r in rows if (s := _sample(r, label))]
        return Model(params["kind"], p, self._station, self._regime, self._product, fit_time_ns, samples, outcomes)


@dataclass(frozen=True)
class _Lesson:
    f: core.Features
    labels: tuple[api.Label, ...]
    targets: Mapping[str, api.Target]


def _known_at(x: api.Label | api.Target) -> int:
    return x.known_at_ns(exploratory=True)


def _agreed(rows: list[_Lesson], name: str) -> list[api.Target]:
    found = [r.targets[name] for r in rows if name in r.targets]
    if len({t.value_raw for t in found}) > 1:
        raise ValueError(f"{rows[0].f.day} 各样本给出的 {name} 不一致")
    return found


def _settled(rows: list[_Lesson]) -> core.Label:
    """同一站日的结算情况，依赖全部市场结果与最终值。正常与标量支付逐市场比较，并存即拒绝。"""
    final = _agreed(rows, FINAL)
    kinds = {y.result == "scalar" for r in rows for y in r.labels}
    results = {(y.ticker, y.result) for r in rows for y in r.labels}
    if len(kinds) > 1 or len(results) != len({t for t, _ in results}):
        raise ValueError(f"{rows[0].f.day} 各样本给出的结算情况不一致")
    basis = [*(y for r in rows for y in r.labels), *final]
    value = final[0].value_raw if final else None
    return core.Label(rows[0].f.day, value, kinds.pop(), max(map(_known_at, basis)), rows[0].f.regime, max(y.tier for y in basis), basis[-1].evidence_id)


def _outcome(rows: list[_Lesson], label: core.Label) -> core.Outcome:
    f, excess, known, tier = rows[0].f, None, label.known_at_ns, label.tier
    floor = _agreed(rows, DAY_FLOOR)
    if label.whole is not None and floor:
        excess, known, tier = label.whole - int(floor[0].value_raw), max(known, *map(_known_at, floor)), max(tier, *(t.tier for t in floor))
    elif label.whole is not None and (after := [r.f for r in rows if r.f.phase == "after"]):  # 日后决策时全天观测已在特征里
        last = max(after, key=lambda g: g.decision_ns)
        excess, tier = label.whole - last.floor, max(tier, last.tier)
    return core.Outcome(f.station, f.regime, f.day, excess, label.kind, known, tier)


def _sample(r: _Lesson, label: core.Label) -> core.Sample | None:
    f, goal = r.f, r.targets.get(FINAL if r.f.phase == "before" else REST_HIGH)
    if f.phase == "after" or label.whole is None or goal is None:
        return None
    value = label.whole if f.phase == "before" else int(goal.value_raw)
    known, tier = max(label.known_at_ns, _known_at(goal)), max(f.tier, label.tier, goal.tier)
    return core.Sample(f.station, f.regime, f.day, f.slot_h, f.lead_h, value - f.rest_f, f.error_f, known, tier, f.product)
