"""与公共概率模型接口的互转。计算都在 model.py，这里不改变任何数值。

站点与结算制度写入特征版本，因此为另一站点或另一制度构造的请求会被拒绝。
"""

from collections.abc import Iterable
from dataclasses import asdict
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
    """在 fit_ns 冻结的模型。训练样本取自本项目的样本类型；接口的训练侧还没有数值目标。"""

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
            return api.Abstention(given["inputs"].reason)
        if any(m.strike_unit != "degF" for m in req.markets):
            return api.Abstention("unit_not_supported")
        try:
            table = partition(bucket(m.ticker, m.strike_type, m.floor_strike_raw, m.cap_strike_raw) for m in req.markets)
        except BucketError:
            return api.Abstention("buckets_not_a_partition")

        f = self._features(req, {n: x.value for n, x in given.items()})
        evidence = tuple(dict.fromkeys(e for x in req.features for e in x.evidence_ids))
        p = core.predict(self._kind, self._params, f, table, self._samples, self._outcomes, self.card.fit_time_ns)
        if isinstance(p, core.Absent):
            return api.Abstention(p.reason, evidence)
        states = [api.State(b.ticker, b.p, (b.ticker,)) for b in p.buckets]
        states += [api.State("between_buckets", p.p_gap), api.State("abnormal", p.p_abnormal, abnormal=True)]
        return api.Prediction(
            self.card, req.event_ticker, req.decision_time_ns, tuple(states), {b.ticker: (b.low, b.high) for b in p.buckets}, str(self._params.confidence),
            evidence, {"phase": f.phase, "slot_h": str(f.slot_h)}, f.flags,
        )  # fmt: skip

    def _features(self, req: api.PredictionRequest, v: dict) -> core.Features:
        day = date.fromordinal(int(v["day"]))
        start, _ = climate_day(self._station, day)
        phase = "before" if v["floor"] is None else "after" if v["rest_f"] is None else "during"
        return core.Features(
            self._station.code, self._regime, day, req.decision_time_ns, phase, (req.decision_time_ns - start) // core.HOUR,
            None if v.get("lead_h") is None else int(v["lead_h"]), None if v["floor"] is None else int(v["floor"]), v["rest_f"], v["error_f"], None,
            max(x.tier for x in req.features if x.tier), ("day_boundary_uncertain",) if v["boundary_uncertain"] else (), (),
        )  # fmt: skip
