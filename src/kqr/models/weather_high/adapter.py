"""与公共概率模型接口的互转。计算都在 model.py，这里不改变任何数值。

站点与结算制度写入特征版本，因此为另一站点或另一制度构造的请求会被拒绝。
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, replace
from datetime import date

from kqr.core.canonical import digest
from kqr.models import interface as api
from kqr.models.weather_high import model as core
from kqr.models.weather_high.buckets import BucketError, bucket, partition
from kqr.models.weather_high.day import Station, climate_day

VALUES = ("floor", "rest_f", "error_f")


def feature_version(station: Station, regime: str) -> str:
    return f"weather_high/{core.VERSION}/{station.code}/{regime}"


def request(
    environment: str, series: str, event: str, markets: tuple[api.MarketTerms, ...], station: Station, day: date, regime: str,
    f: core.Features | core.Absent, decision_ns: int,
) -> api.PredictionRequest:  # fmt: skip
    """day 与 regime 由决策时可见的合约定义映射而来。"""
    version = feature_version(station, regime)
    if isinstance(f, core.Absent):
        return api.PredictionRequest(environment, series, event, markets, decision_ns, version, (api.Feature("inputs", None, f.reason),))
    if (f.station, f.day, f.regime, f.decision_ns) != (station.code, day, regime, decision_ns):
        raise ValueError("特征与合约的站点、日期、制度或决策时刻不符")
    sources = {s.name: s for s in f.sources}

    def backed(name: str, value: float, s: core.Source) -> api.Feature:
        at = {"assumed_at_ns": s.at_ns} if s.tier == "V3" else {"available_at_ns": s.at_ns}
        return api.Feature(name, float(value), None, s.evidence_ids, tier=s.tier, **at)

    # 日期来自合约定义。请求只含决策时可见的定义，故以决策时刻为其可用时刻的上界。
    terms = core.Source("day", tuple(m.definition_sha256 for m in markets), decision_ns, "V1")
    rows = [backed("day", day.toordinal(), terms)]
    rows += [backed(n, getattr(f, n), sources[n]) if getattr(f, n) is not None else api.Feature(n, None, "not_applicable") for n in VALUES]
    if f.lead_h is not None:
        rows.append(backed("lead_h", f.lead_h, sources["rest_f"]))
    rows.append(backed("boundary_uncertain", bool(f.flags), sources["floor" if f.rest_f is None else "rest_f"]))
    return api.PredictionRequest(environment, series, event, markets, decision_ns, version, tuple(rows), exploratory=f.tier == "V3")


class Model:
    """在 fit_ns 冻结的模型。"""

    def __init__(self, kind: str, params: core.Params, station: Station, regime: str, fit_ns: int, samples: Iterable[core.Sample], outcomes: Iterable[core.Outcome]):
        def known(rows):
            return sorted((x for x in rows if x.known_at_ns < fit_ns and x.station == station.code and x.regime in params.regimes), key=repr)

        self._kind, self._params, self._station, self._regime = kind, params, station, regime
        self._samples, self._outcomes = known(samples), known(outcomes)
        rows = [*self._samples, *self._outcomes]
        self.card = api.ModelCard(
            model_id=f"weather_high/{kind}", model_version=str(core.VERSION), calibration_version="raw", feature_version=feature_version(station, regime),
            fit_time_ns=fit_ns, params_digest=digest({k: repr(v) for k, v in asdict(params).items()}),
            training_digest=digest([repr(x) for x in rows]) if rows else None, training_samples=len(rows), exploratory=any(x.tier == "V3" for x in rows),
        )  # fmt: skip

    def predict(self, req: api.PredictionRequest) -> api.Prediction | api.Abstention:
        if req.feature_version != self.card.feature_version:
            raise ValueError("请求属于其他站点、结算制度或特征版本")
        given = {f.name: f for f in req.features}
        if "inputs" in given:
            return api.Abstention.answer(req, given["inputs"].reason)
        if any(m.strike_unit != "degF" for m in req.markets):
            return api.Abstention.answer(req, "unit_not_supported")
        try:
            table = partition(bucket(m.ticker, m.strike_type, m.floor_strike_raw, m.cap_strike_raw) for m in req.markets)
        except BucketError:
            return api.Abstention.answer(req, "buckets_not_a_partition")

        f = _features(self._station, self._regime, req)
        evidence = tuple(dict.fromkeys(e for x in req.features for e in x.evidence_ids))
        p = core.predict(self._kind, self._params, f, table, self._samples, self._outcomes, self.card.fit_time_ns)
        if isinstance(p, core.Absent):
            return api.Abstention.answer(req, p.reason, evidence)
        states = [api.State(b.ticker, b.p, (b.ticker,)) for b in p.buckets]
        states += [api.State("between_buckets", p.p_gap), api.State("abnormal", p.p_abnormal, abnormal=True)]
        return api.Prediction.answer(
            req, card=self.card, states=tuple(states), intervals={b.ticker: (b.low, b.high) for b in p.buckets}, interval_level=str(self._params.confidence),
            evidence_ids=evidence, strata={"phase": f.phase, "slot_h": str(f.slot_h)}, quality_flags=f.flags,
        )  # fmt: skip


def _features(station: Station, regime: str, req: api.PredictionRequest) -> core.Features:
    """request 的逆运算。"""
    v = {f.name: f.value for f in req.features}
    day = date.fromordinal(int(v["day"]))
    start, _ = climate_day(station, day)
    phase = "before" if v["floor"] is None else "after" if v["rest_f"] is None else "during"
    return core.Features(
        station.code, regime, day, req.decision_time_ns, phase, (req.decision_time_ns - start) // core.HOUR,
        None if v.get("lead_h") is None else int(v["lead_h"]), None if v["floor"] is None else int(v["floor"]), v["rest_f"], v["error_f"], None,
        max(x.tier for x in req.features if x.tier), ("day_boundary_uncertain",) if v["boundary_uncertain"] else (), (),
    )  # fmt: skip


# ---- 训练 ----

FINAL, REST_HIGH, DAY_FLOOR = "final_value", "rest_high_f", "day_floor_f"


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
    """同一站点、同一结算制度的训练入口。估计没有随机成分，seed 不起作用。"""

    def __init__(self, station: Station, regime: str):
        self._station, self._regime = station, regime

    def fit(self, examples: Sequence[api.TrainingExample], *, fit_time_ns: int, params: Mapping[str, str], seed: int) -> Model:
        names = {"kind", "window_days", "shrink", "prior_sd_f", "min_samples", "regimes", "confidence"}
        if set(params) != names or params["kind"] not in (core.EMPIRICAL, core.ROLLING, core.NOWCAST):
            raise ValueError("参数名不符或模型未知")
        p = core.Params(int(params["window_days"]), int(params["shrink"]), float(params["prior_sd_f"]), int(params["min_samples"]),
                        tuple(params["regimes"].split(",")), float(params["confidence"]))  # fmt: skip
        samples, outcomes = [], {}
        for x in examples:
            regime = x.request.feature_version.rpartition("/")[2]
            if x.request.feature_version != feature_version(self._station, regime) or regime not in p.regimes:
                raise ValueError("样本属于其他站点、特征版本，或未登记的结算制度")
            if any(f.name == "inputs" for f in x.request.features):
                continue  # 当时就放弃的样本没有特征可学
            s, o = self._row(x, regime)
            samples += [s] if s else []
            old = outcomes.get((o.day, regime), o)
            if replace(old, excess=None, tier="") != replace(o, excess=None, tier="") or (None not in (old.excess, o.excess) and old.excess != o.excess):
                raise ValueError(f"{o.day} 各决策时刻给出的结算情况不一致")
            outcomes[o.day, regime] = max(old, o, key=lambda y: (y.excess is not None, y.tier))  # 有结算差的优先，档位取较差者
        return Model(params["kind"], p, self._station, self._regime, fit_time_ns, samples, outcomes.values())

    def _row(self, x: api.TrainingExample, regime: str) -> tuple[core.Sample | None, core.Outcome]:
        f, given = _features(self._station, regime, x.request), {t.name: t for t in x.targets}
        final, rest, floor = (given.get(n) for n in (FINAL, REST_HIGH, DAY_FLOOR))
        basis = [*x.labels, *([final] if final else [])]
        label = core.Label(f.day, final and final.value_raw, any(y.result == "scalar" for y in x.labels),
                           max(y.known_at_ns(exploratory=True) for y in basis), regime, max(y.tier for y in basis), basis[-1].evidence_id)  # fmt: skip
        excess, tier = None, label.tier
        if label.whole is not None and floor:
            excess, tier = label.whole - int(floor.value_raw), max(tier, floor.tier)
        elif label.whole is not None and f.phase == "after":  # 日后决策时全天观测已在特征里
            excess, tier = label.whole - f.floor, max(tier, f.tier)
        o = core.Outcome(self._station.code, regime, f.day, excess, label.kind, label.known_at_ns, tier)
        goal = final if f.phase == "before" else rest
        if f.phase == "after" or label.whole is None or goal is None:
            return None, o
        value = label.whole if f.phase == "before" else int(goal.value_raw)
        known, worst = (label.known_at_ns, label.tier) if f.phase == "before" else (goal.known_at_ns(exploratory=True), goal.tier)
        return core.Sample(self._station.code, regime, f.day, f.slot_h, f.lead_h, value - f.rest_f, f.error_f, known, max(f.tier, worst)), o
