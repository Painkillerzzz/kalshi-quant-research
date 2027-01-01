"""逐站日滚动重建：样本全集、特征、预测与追溯记录，标签另放。

每个决策只用当时已收到的记录；模型在该站日首个决策时刻拟合，只见那一刻之前已公布的标签。
截止时刻之后的记录、事后修订与标签变化，都不改变已有的样本、特征与预测。
"""

from collections import Counter
from dataclasses import dataclass, replace
from datetime import date

from kqr.core.visibility import Answer
from kqr.external import gfs
from kqr.external.coverage import weather_coverage
from kqr.external.facts import WeatherFacts
from kqr.models import interface as api
from kqr.models.weather_high import adapter, facts
from kqr.models.weather_high import model as core
from kqr.models.weather_high.buckets import Bucket, bucket
from kqr.models.weather_high.day import STATIONS, Station, civil_day, climate_day
from kqr.models.weather_high.inputs import Obs, to_f
from kqr.weather.climate import maximum
from kqr.weather.config import Place, Study
from kqr.weather.sources import H, Sources, event_ticker

FORWARD, EXPLORATORY = "forward", "v3_exploratory"
TOTAL = 1e-9
ANY = (Bucket("", None, 0), Bucket("", 1, None))  # 没有可用合约时只取逐度分布，分桶不起作用


@dataclass(frozen=True)
class Sample:
    sample_id: str
    layer: str
    place: Place
    day: date
    hour: int
    decision_ns: int
    regime: str
    event: facts.Event | None
    problem: str | None  # 合约不可用的原因
    f: core.Features | core.Absent
    request: api.PredictionRequest | None

    @property
    def station(self) -> Station:
        return STATIONS[self.place.station]


class _WithBackfill:
    """在前向批次之外，把历史回补的批次当作初始化后固定延迟即可见。延迟是假定，不是证据，因此只用于 V3 探索。"""

    def __init__(self, weather: WeatherFacts, environment: str, delay_ns: int):
        self._weather, self._delay = weather, delay_ns
        self._extra = {s: weather.unproven_forecasts(environment, s) for s in STATIONS}

    def backfilled(self, station: str, decision_ns: int, since_ns: int) -> list[tuple[int, Answer]]:
        return [(x.order[0], Answer(x.value, None, x.evidence_id, None, "V3")) for x in self._extra[station] if since_ns <= x.order[0] <= decision_ns - self._delay]

    def forecasts_as_of(self, environment, station, decision_time_ns, *, since_ns=None, min_tier="V2"):
        proven = self._weather.forecasts_as_of(environment, station, decision_time_ns, since_ns=since_ns, min_tier=min_tier)
        known = {k for k, _ in proven}
        return tuple(sorted([*proven, *(x for x in self.backfilled(station, decision_time_ns, since_ns or 0) if x[0] not in known)], key=lambda x: x[0]))

    def observations_as_of(self, *args, **kw):
        return self._weather.observations_as_of(*args, **kw)


def build(s: Study, src: Sources) -> dict[str, list[dict] | dict]:
    """返回各表。labels 只供评估，写出时与预测输入分开存放。"""
    samples = collect(s, src)
    predictions, fits = _predict(s, src, samples)
    isolated = _isolated(s, src, samples)
    excluded = {r["group_id"]: r["reason"] for r in isolated}
    out = {
        "universe": [_universe(s, src, x, predictions[x.sample_id]) for x in samples],
        "features": [_features(x) for x in samples],
        "predictions": [r for x in samples for r in predictions[x.sample_id]],
        "traces": [_trace(s, src, x, predictions[x.sample_id]) for x in samples],
        "labels": [_label(s, src, p, day, excluded) for p in s.places for day in s.days],
    }
    return {**out, "coverage": _coverage(s, src, samples, out, fits, isolated)}


# ---- 样本 ----


def collect(s: Study, src: Sources) -> list[Sample]:
    return [x for p in s.places for day in s.days for x in _station_day(s, src, p, day)]


def _station_day(s: Study, src: Sources, p: Place, day: date) -> list[Sample]:
    station, out, product = STATIONS[p.station], [], s.product(p)
    start, _ = climate_day(station, day)
    wider = _WithBackfill(src.weather, s.environment, s.assumed_delay_ns) if s.assumed_delay_ns is not None else None
    for hour in s.decision_hours:
        at = start + hour * H
        if at >= s.data_until_ns:
            continue  # 尚未到来的决策不属于本次全集
        event, problem = _event(s, src, p, day, at)
        regime = event.regime if event else s.regime
        layers = [(FORWARD, src.weather, None)]
        if wider and wider.backfilled(p.station, at, at - core.MAX_RUN_AGE):
            layers.append((EXPLORATORY, wider, s.assumed_delay_ns))
        for layer, query, delay in layers:
            f = facts.features(query, s.environment, station, day, regime, at, product, assumed_delay_ns=delay)
            if layer == EXPLORATORY and (isinstance(f, core.Absent) or f.tier != "V3"):
                continue  # 没有用到回补的批次，与前向层重复
            request = adapter.request(s.environment, event.series_ticker, event.event_ticker, event.markets, station, day, regime, product.key, f, at) if event else None
            out.append(Sample(f"{s.environment}/{p.station}/{day}/{hour:+03}h/{layer}", layer, p, day, hour, at, regime, event, problem, f, request))
    return out


def _event(s: Study, src: Sources, p: Place, day: date, at: int) -> tuple[facts.Event | None, str | None]:
    ticker = event_ticker(p.series, day)
    tickers = sorted(t for t, seen in src.listed[ticker].items() if seen <= at)
    if not tickers:
        return None, "event_not_listed"
    answers = [src.contracts.contract_as_of(s.environment, t, at, max_age_ns=None) for t in tickers]
    if missing := sorted({a.reason for a in answers if not a.ok}):
        return None, "contract_" + "+".join(missing)
    try:
        e = facts.event(answers)
    except facts.Unsupported:
        return None, "contract_unsupported"
    same = (e.series_ticker, e.event_ticker, e.station.code, e.day) == (p.series, ticker, p.station, day)
    return (e, None) if same else (None, "contract_mismatch")


# ---- 预测 ----


def _predict(s: Study, src: Sources, samples: list[Sample]) -> tuple[dict[str, list[dict]], list[dict]]:
    """各样本的预测，与每次拟合对此前各站日的取舍。"""
    days: dict[tuple, list[Sample]] = {}
    for x in samples:
        days.setdefault((x.place.station, x.layer, x.day), []).append(x)
    out, fits = {}, []
    for (code, layer, day), rows in days.items():
        fit, regime = min(x.decision_ns for x in rows), rows[0].regime
        past = [x for (c, k, d), xs in days.items() if c == code and k in (FORWARD, layer) and d < day for x in xs if x.event and x.regime == regime and x.decision_ns < fit]  # 决策时刻可跨日重叠，站日更早不等于决策更早
        if layer == EXPLORATORY:  # 同一决策两层都有时，取本层那份
            past = list({(x.day, x.hour): x for x in sorted(past, key=lambda x: x.layer == layer)}.values())
        examples, judged = _teach(s, src, past, fit)
        product = s.product(rows[0].place).key
        models = {k: adapter.Trainer(STATIONS[code], regime, product).fit([] if k == core.SIMPLE else examples, fit_time_ns=fit, params={"kind": k, **s.params}, seed=0) for k in s.models}
        fits.append(_fit_row(s, rows[0], fit, {d for (c, k, d), xs in days.items() if c == code and k == FORWARD and d < day and any(_in_window(s, x, fit) for x in xs)}, examples, judged, models))
        for x in rows:
            out[x.sample_id] = [_row(s, x, kind, m) for kind, m in models.items()]
    return out, fits


LABELLED, PARTLY, UNLABELLED = "labelled", "partly_labelled", "unlabelled"


def _fit_row(s: Study, like: Sample, fit: int, candidates: set[date], examples: list[api.TrainingExample], judged: dict[date, str], models: dict[str, adapter.Model]) -> dict:
    """一次拟合的三层口径：候选站日、其中能配上标签的、各模型实际学到的。有标签而各次决策都缺特征的站日，只算前两层。"""
    n = Counter(judged.values())
    return {
        "station": like.place.station, "layer": like.layer, "day": like.day.isoformat(), "fit_ns": fit, "candidate_days": len(candidates), "labelled_days": n[LABELLED], "partly_labelled_days": n[PARTLY],
        "unlabelled_days": n[UNLABELLED], "days_without_contract": len(candidates - judged.keys()), "labelled_samples": len(examples),
        "contradictory": [{"group_id": adapter.group_id(like.station, d), "reason": v} for d, v in judged.items() if v not in (LABELLED, PARTLY, UNLABELLED)],
        "learned_days": {k: m.learned_days(like.day) for k, m in models.items()},
    }  # fmt: skip


def _in_window(s: Study, x: Sample, fit: int) -> bool:
    """候选比模型的窗口多取两天，免得首尾的决策因时刻不同被漏掉；模型自己再按站日之差收紧。拟合时尚未到来的决策，连同它当时才看到的合约，都不算。"""
    return 0 < fit - x.decision_ns <= (int(s.params["window_days"]) + 2) * 24 * H


def _examples(s: Study, src: Sources, past: list[Sample], fit: int) -> list[api.TrainingExample]:
    return _teach(s, src, past, fit)[0]


def _teach(s: Study, src: Sources, past: list[Sample], fit: int) -> tuple[list[api.TrainingExample], dict[date, str]]:
    """拟合时刻之前已公布结果的样本，连同那时可知的数值目标；以及各候选站日能否配上标签。

    选取结算与读数的版本之前就截止：恰在拟合时刻收到的更正不算已知，既不替换原有标签，也不参与矛盾判定。

    同一站日的各次决策可能看到不同的市场或定义版本，标签因此按各自请求的合约逐一判定，不互相套用。
    只看到部分市场的样本，这些市场都已有结果即可学习；各市场的结算互相矛盾时，整个站日都不用。
    """
    days: dict[date, list[Sample]] = {}
    for x in past:
        if _in_window(s, x, fit):
            days.setdefault(x.day, []).append(x)
    out, judged, before = [], {}, fit - 1
    for day, rows in days.items():
        if why := _contradiction(s, src, rows, before):
            judged[day] = why
            continue
        found = {e: y for e, y in _settled(s, src, rows, before).items() if y.day.known_at_ns < fit}
        seen, taught = _readings(s, src, rows[0].station, day, before), sum(x.event in found for x in rows)
        judged[day] = LABELLED if taught == len(rows) else PARTLY if taught else UNLABELLED
        for x in rows:
            if y := found.get(x.event):
                goals = () if isinstance(x.f, core.Absent) else adapter.targets(x.station, x.f, seen, y.day)
                out.append(api.TrainingExample(x.request, y.markets, adapter.group_id(x.station, x.day), goals))
    return out, judged


def _settled(s: Study, src: Sources, rows: list[Sample], at: int) -> dict[facts.Event, facts.Labels]:
    """一个站日的各次决策所见的每组合约，及其届时已知的结果。"""
    found = {e: facts.label(e, [src.settlements.known_at(s.environment, m.ticker, at) for m in e.markets]) for e in dict.fromkeys(x.event for x in rows if x.event)}
    return {e: y for e, y in found.items() if not isinstance(y, core.Absent)}


def _contradiction(s: Study, src: Sources, rows: list[Sample], at: int) -> str | None:
    """同一站日已公布的结算是否互相矛盾或不可用。看各次决策所见的全部市场，有一处矛盾，较早的子集也不可信；尚未公布的不算矛盾。"""
    events = list(dict.fromkeys(x.event for x in rows if x.event))
    known = {t: y for t in sorted({m.ticker for e in events for m in e.markets}) if (y := src.settlements.known_at(s.environment, t, at))}
    if bad := next((y.reason for y in known.values() if y.reason), None):
        return f"label_{bad}"
    if refused := next((r for e in events for m in e.markets if (r := src.settlements.refused_at(s.environment, m.ticker, at))), None):
        return f"label_{refused.reason}"  # 已公布而不可用，同样不同于尚未公布
    if any(src.settlements.disputed_at(s.environment, m.ticker, at) for e in events for m in e.markets):
        return "label_conflict"  # 结果首次收到时就与另一份内容撞号，从未成为可用的结果，不同于尚未公布
    if len({y.final_value for y in known.values() if y.final_value}) > 1:
        return "final_value_differs"
    results = Counter(y.result for y in known.values() if y.result)
    if results["scalar"] and len(results) > 1:
        return "abnormal_differs"  # 逐市场比较，不问哪次决策的市场已经齐备：正常与异常支付并存即矛盾
    if results["yes"] > 1 or any(facts.clash(e, [known[m.ticker] for m in e.markets if m.ticker in known]) for e in events):
        return "label_inconsistent"  # 分桶互斥，至多一个 YES，且须与最终值相符
    return None


def _readings(s: Study, src: Sources, station: Station, day: date, at: int) -> list[Obs]:
    start, end = climate_day(station, day)
    first = min(start, civil_day(station, day)[0])
    return [Obs(t, a.value.temperature_c if a.ok else None, a.available_at_ns, a.tier, a.evidence_id) for t, a in src.weather.observations_as_of(s.environment, station.code, first, end, at)]


def _row(s: Study, x: Sample, kind: str, m: adapter.Model) -> dict:
    """一个样本的一种模型。没有可用合约时，只有不需历史的对照能给出逐度分布，不映射到任何分桶。"""
    row = {
        "sample_id": x.sample_id, "model": kind, "status": "abstained", "reason": None, "fit_ns": m.card.fit_time_ns, "training_samples": m.card.training_samples, "training_sha256": m.card.training_digest, "used_errors": None, "used_days": None,
        "params_sha256": m.card.params_digest, "exploratory": x.layer == EXPLORATORY, "request_sha256": None, "buckets": [], "p_between_buckets": None, "p_abnormal": None, "p_total": None,
        "degrees_f": [], "interval_level": None, "flags": [], "evidence": [],
    }  # fmt: skip
    if isinstance(x.f, core.Absent):
        return {**row, "reason": x.f.reason}
    if x.request is None:
        if kind != core.SIMPLE:
            return {**row, "reason": x.problem}
        params = core.Params(int(s.params["window_days"]), int(s.params["shrink"]), float(s.params["prior_sd_f"]), int(s.params["min_samples"]), (x.regime,), float(s.params["confidence"]))
        p = core.predict(kind, params, x.f, ANY, (), ())
        return {**row, "status": "degrees_only", "reason": x.problem, "degrees_f": [list(d) for d in p.pmf]}
    a = m.predict(x.request)
    if isinstance(a, api.Abstention):
        return {**row, "reason": a.reason, "request_sha256": a.request_digest, "evidence": list(a.evidence_ids)}
    p = {state.name: state.probability for state in a.states}
    total = sum(p.values())
    if abs(total - 1) > TOTAL or min(p.values()) < 0:
        raise ValueError(f"{x.sample_id} 的 {kind} 概率之和为 {total}")
    buckets = []
    for b in sorted((bucket(t.ticker, t.strike_type, t.floor_strike_raw, t.cap_strike_raw) for t in x.request.markets), key=lambda b: (b.lo is not None, b.lo)):
        low, high = a.intervals[b.ticker]
        buckets.append({"ticker": b.ticker, "low_f": b.lo, "high_f": b.hi, "p": p[b.ticker], "p_lower": low, "p_upper": high})
    errors, past = m.used(x.request)
    return {
        **row, "status": "predicted", "used_errors": errors, "used_days": past, "exploratory": a.exploratory, "request_sha256": a.request_digest, "buckets": buckets, "p_between_buckets": p["between_buckets"], "p_abnormal": p["abnormal"],
        "p_total": total, "degrees_f": [list(d) for d in m.degrees(x.request)], "interval_level": a.interval_level, "flags": list(a.quality_flags), "evidence": list(a.evidence_ids),
    }  # fmt: skip


# ---- 各表的行 ----


def _universe(s: Study, src: Sources, x: Sample, rows: list[dict]) -> dict:
    """每个应有的决策都占一行。放弃与缺合约的留在分母，写明原因。"""
    done = {r["status"] for r in rows}
    return {
        "sample_id": x.sample_id, "environment": s.environment, "source": s.product(x.place).key, "version": s.schema_version, "layer": x.layer, "station": x.place.station, "day": x.day.isoformat(),
        "group_id": adapter.group_id(x.station, x.day), "series_ticker": x.place.series, "event_ticker": event_ticker(x.place.series, x.day), "decision_ns": x.decision_ns, "decision_hour": x.hour,
        "regime": x.regime, "contract_problem": x.problem, "input_problem": x.f.reason if isinstance(x.f, core.Absent) else None,
        "status": next(k for k in ("predicted", "degrees_only", "abstained") if k in done),
        "markets_listed": len(_seen(src, x)[0]), "markets": [{"ticker": m.ticker, "definition_sha256": m.definition_sha256, "evidence": m.evidence_id, "available_at_ns": m.available_at_ns, "tier": m.tier} for m in x.event.markets] if x.event else [],
    }  # fmt: skip


NAMES = ("phase", "slot_h", "lead_h", "floor", "rest_f", "error_f", "run_id", "tier")


def _features(x: Sample) -> dict:
    f = x.f
    if isinstance(f, core.Absent):
        source = f.source
        return {"sample_id": x.sample_id, "missing": f.reason, **dict.fromkeys(NAMES), "flags": [], "sources": [_source(replace(source, name="inputs"))] if source else []}
    return {"sample_id": x.sample_id, "missing": None, **{n: getattr(f, n) for n in NAMES}, "flags": list(f.flags), "sources": [_source(v) for v in f.sources]}


def _source(v: core.Source) -> dict:
    return {"name": v.name, "evidence": list(v.evidence_ids), "assumed_at_ns" if v.tier == "V3" else "available_at_ns": v.at_ns, "tier": v.tier}


# ---- 追溯 ----


def _trace(s: Study, src: Sources, x: Sample, rows: list[dict]) -> dict:
    """由原始批次到概率的全过程。只写决策时刻已可知的内容；V3 层的回补时刻除外，它恰恰说明没有可见证据。"""
    start, end = climate_day(x.station, x.day)
    civil = civil_day(x.station, x.day)
    seen = [o for o in _readings(s, src, x.station, x.day, x.decision_ns) if start <= o.observed_at_ns < end and o.temperature_c is not None]
    top = max(seen, key=lambda o: (float(o.temperature_c), -o.observed_at_ns), default=None)
    f = None if isinstance(x.f, core.Absent) else x.f
    run = next(b for b in src.batches[f.run_id] if (b.visibility_tier == "V3") == (x.layer == EXPLORATORY)) if f and f.run_id else None
    reports = [(at, a) for at, a in src.weather.climate_as_of(s.environment, x.place.climate_location, x.decision_ns) if a.ok and (m := maximum(a.value.text)) and m[0] == x.day]
    return {
        "sample_id": x.sample_id, "decision_ns": x.decision_ns,
        "day": {"climate_start_ns": start, "climate_end_ns": end, "civil_start_ns": civil[0], "civil_end_ns": civil[1], "same": (start, end) == civil},
        "batch": _batch(s, x, run) if run else None,
        "not_readable": _unreadable(s, src, x, f.run_id if f else None),
        "curve": _curve(s, src, x, run) if run else [],
        "observed": {
            "readings": len(seen), "high_c": top.temperature_c if top else None, "high_at_ns": top.observed_at_ns if top else None, "received_at_ns": top.available_at_ns if top else None,
            "evidence": top.evidence_id if top else None, "lowest_possible_high_f": f.floor if f else None,
        },
        "remaining_high_f": f.rest_f if f else None,
        "current_error_f": f.error_f if f else None,
        "climate_reports": [_report(at, a) for at, a in reports],
        "missing": x.f.reason if f is None else x.problem,
        "predictions": rows,
    }  # fmt: skip


def _batch(s: Study, x: Sample, b) -> dict:
    v3 = b.visibility_tier == "V3"
    init = gfs.run_ns(b.plan.run_id)
    modified = [i["last_modified_ns"] for i in b.inputs if i["last_modified_ns"] is not None]
    return {
        "run_id": b.plan.run_id, "plan_sha256": b.plan.plan_id, "tier": b.visibility_tier, "initialized_at_ns": init,
        "issued_at_ns": None,  # 来源不给签发时刻，不用其他时刻顶替
        "source_last_modified_ns": max(modified, default=None), "first_complete_ns": b.complete_at_ns, "usable_from_ns": b.available_at_ns,
        "assumed_from_ns": init + s.assumed_delay_ns if v3 else None, "backfilled_at_ns": max(i["backfilled_at_ns"] for i in b.inputs) if v3 else None,
        "inputs": [
            {"name": i["name"], "path": i["path"], "byte_range": i["byte_range"], "blob_sha256": i["blob_sha256"], "size_bytes": i["size_bytes"], "etag": i["etag"], "last_modified_ns": i["last_modified_ns"],
             "received_at_ns": i["received_at_ns"], "evidence": i["raw_ref"]}
            for i in b.inputs
        ],
    }  # fmt: skip


def _unreadable(s: Study, src: Sources, x: Sample, used: str | None) -> list[dict]:
    """已初始化、比所用批次更新，但决策时还没有完整收到的批次。到手几份按当时计，之后是否补齐不写在这里。"""
    since = gfs.run_ns(used) + 1 if used else x.decision_ns - core.MAX_RUN_AGE
    out = []
    for run in gfs.runs(since, x.decision_ns + 1):
        got = {i["name"] for b in src.batches.get(run, ()) if b.visibility_tier == "V1" for i in b.inputs if i["received_at_ns"] <= x.decision_ns}
        out.append({"run_id": run, "initialized_at_ns": gfs.run_ns(run), "received_inputs": len(got), "expected_inputs": len(s.capture.hours) * len(s.capture.fields)})
    return out


def _curve(s: Study, src: Sources, x: Sample, b) -> list[dict]:
    """整批的逐小时 2 米气温。remaining 标出落在剩余时段内、参与求最高的各点。"""
    init, (_, end) = gfs.run_ns(b.plan.run_id), climate_day(x.station, x.day)
    if b.visibility_tier == "V3":
        value = next(v.value for v in src.weather.unproven_forecasts(s.environment, x.place.station) if v.order[0] == init)
    else:
        value = next(a.value for k, a in src.weather.forecasts_as_of(s.environment, x.place.station, x.decision_ns, since_ns=init) if k == init)
    begin = max(climate_day(x.station, x.day)[0], x.decision_ns)
    return [{"valid_ns": v.valid_time_ns, "lead_h": (v.valid_time_ns - init) // H, "raw": v.value_raw, "unit": v.unit, "f": to_f(v.value_raw, v.unit), "remaining": begin <= v.valid_time_ns <= end, "grid_point": list(value.grid_point)} for v in value.values]  # fmt: skip


def _report(issued: int, a: Answer) -> dict:
    _, formal, high = maximum(a.value.text)
    return {"product_id": a.value.product_id, "issued_at_ns": issued, "received_at_ns": a.available_at_ns, "formal": formal, "high_f": high, "evidence": a.evidence_id}


# ---- 标签 ----


def _label(s: Study, src: Sources, p: Place, day: date, excluded: dict[str, str]) -> dict:
    """截止时刻所知的结算，以及仅供核对的观测与日报代理。以交易所结果为准，代理不同只作提示。"""
    station, at = STATIONS[p.station], s.data_until_ns - 1
    event, problem = _event(s, src, p, day, at)
    found = facts.label(event, [src.settlements.known_at(s.environment, m.ticker, at) for m in event.markets]) if event else core.Absent(problem)
    ok = None if isinstance(found, core.Absent) else found
    f = core.features(station, day, s.regime, at, [], _readings(s, src, station, day, at)) if at >= climate_day(station, day)[1] else core.Absent("day_not_over")
    observed = None if isinstance(f, core.Absent) else f.floor
    reports = [_report(t, a) for t, a in src.weather.climate_as_of(s.environment, p.climate_location, at) if a.ok and (m := maximum(a.value.text)) and m[0] == day]
    formal = [r for r in reports if r["formal"]]
    report, final = formal[-1]["high_f"] if formal else None, ok.day.whole if ok else None
    return {
        "group_id": adapter.group_id(station, day), "environment": s.environment, "station": p.station, "day": day.isoformat(), "event_ticker": event_ticker(p.series, day),
        "missing": found.reason if ok is None else None, "training_excluded": excluded.get(adapter.group_id(station, day)), "kind": ok.day.kind if ok else None, "final_value": ok.day.value if ok else None, "final_f": final,
        "known_at_ns": ok.day.known_at_ns if ok else None, "tier": ok.day.tier if ok else None, "regime": ok.day.regime if ok else None,
        "markets": [{"ticker": m.ticker, "result": m.result, "evidence": m.evidence_id, "available_at_ns": m.available_at_ns} for m in ok.markets] if ok else [],
        "proxy": {
            "observed_lowest_high_f": observed, "observed_missing": f.reason if isinstance(f, core.Absent) else None, "climate_reports": reports,
            "final_minus_observed": None if final is None or observed is None else final - observed, "final_minus_report": None if final is None or report is None else final - report,
        },
    }  # fmt: skip


# ---- 覆盖与缺口 ----


def _isolated(s: Study, src: Sources, samples: list[Sample]) -> list[dict]:
    """截止时刻看来结算互相矛盾或不可用、不用于训练的站日，附牵涉的决策数与每个市场的证据。样本全集不受影响。"""
    days, at = {}, s.data_until_ns - 1
    for x in samples:
        if x.event:
            days.setdefault(adapter.group_id(x.station, x.day), []).append(x)
    out = []
    for k, rows in days.items():
        if why := _contradiction(s, src, rows, at):
            found = (_settlement(s, src, t, at) for t in sorted({m.ticker for x in rows for m in x.event.markets}))
            out.append({"group_id": k, "reason": why, "samples": len(rows), "evidence": [e for e in found if e]})
    return out


def _settlement(s: Study, src: Sources, ticker: str, at: int) -> dict | None:
    """一个市场届时所知的结算及证据。evidence 与 available_at_ns 成对；disputed 列出其余各方证据及各自收到的时刻。"""
    y, d, r = (find(s.environment, ticker, at) for find in (src.settlements.known_at, src.settlements.disputed_at, src.settlements.refused_at))
    sides = dict(zip(d.evidence_ids, d.received_at_ns, strict=True)) if d else {}
    main = y.evidence_id if y else r.evidence_id if r else next((ref for ref, t in reversed(sides.items()) if t == d.available_at_ns), None) if d else None
    if r:
        sides |= {ref: t for ref, t in r.sides if ref != main}
    row = {"ticker": ticker, "disputed": [{"evidence": ref, "received_at_ns": t} for ref, t in sorted(sides.items(), key=lambda x: (x[1], x[0]))]}
    if y:
        return {**row, "result": y.result, "final_value": y.final_value, "reason": y.reason, "evidence": y.evidence_id, "available_at_ns": y.available_at_ns}
    if r:
        return {**row, "result": None, "final_value": None, "reason": r.reason, "evidence": r.evidence_id, "available_at_ns": r.available_at_ns}
    return {**row, "result": None, "final_value": None, "reason": "conflict", "evidence": main, "available_at_ns": d.available_at_ns} if d else None


def _seen(src: Sources, x: Sample) -> tuple[list[str], list[str]]:
    """决策时已列出的市场，与截止时刻前才补列的市场。"""
    listed = src.listed[event_ticker(x.place.series, x.day)]
    return sorted(t for t, at in listed.items() if at <= x.decision_ns), sorted(t for t, at in listed.items() if at > x.decision_ns)


def _markets(src: Sources, samples: list[Sample], predictions: list[dict]) -> tuple[list[dict], list[dict]]:
    """逐决策的市场分母。应有数按截止时刻已知的全部市场计，早时刻少看到的因此留在分母；这是事后统计，不写回样本。"""
    answered, groups, gaps = {r["sample_id"] for r in predictions if r["status"] == "predicted"}, {}, []
    for x in samples:
        now, later = _seen(src, x)
        row = groups.setdefault((x.layer, x.place.station), Counter())
        kind = "not_listed" if not now else "partly_listed" if later else "fully_listed"
        row.update({"decisions": 1, kind: 1, "contract_unusable": bool(now and x.problem), "markets_expected": len(now) + len(later), "markets_listed": len(now), "markets_predicted": len(now) if x.sample_id in answered else 0})
        if later:
            gaps.append({"sample_id": x.sample_id, "listed": len(now), "expected": len(now) + len(later), "listed_later": later})
    names = ("decisions", "fully_listed", "partly_listed", "not_listed", "contract_unusable", "markets_expected", "markets_listed", "markets_predicted")
    return [{"layer": k[0], "station": k[1], **{n: row[n] for n in names}} for k, row in sorted(groups.items())], gaps


def _period(s: Study) -> tuple[int, int]:
    bounds = [climate_day(STATIONS[p.station], d) for p in s.places for d in (s.first_day, s.last_day)]
    return min(b for b, _ in bounds), min(max(e for _, e in bounds), s.data_until_ns)


def recorded(s: Study, src: Sources) -> dict:
    """外部数据的应有与实有。"""
    judged = [(b.plan.batch, b) for run in sorted(src.batches) for b in src.batches[run]]
    return weather_coverage(lambda: src.texts, judged, {"environment": s.environment, "config": s.raw["capture"]}, *_period(s))


def _coverage(s: Study, src: Sources, samples: list[Sample], out: dict, fits: list[dict], isolated: list[dict]) -> dict:
    """应有多少由配置决定。放弃、缺合约、未结算都留在分母。"""
    (start, end), found = _period(s), recorded(s, src)
    markets, partial = _markets(src, samples, out["predictions"])
    layer = {x["sample_id"]: x for x in out["universe"]}
    count = lambda rows: [dict(zip(("layer", "station", "model", "status", "reason", "samples"), (*k, n))) for k, n in sorted(Counter(rows).items(), key=lambda kv: str(kv[0]))]  # noqa: E731
    bad = [b for b in found["batches"] if b["status"] != "usable"]
    return {
        "start_ns": start, "end_ns": end,
        "predictions": count((layer[r["sample_id"]]["layer"], layer[r["sample_id"]]["station"], r["model"], r["status"], r["reason"]) for r in out["predictions"]),
        "markets": markets,
        "training": fits,
        "gaps": {
            "batches": [{"run_id": b["batch"][4], "status": b["status"], "missing": b["missing"]} for b in bad],
            "batches_expected": len(found["batches"]),
            "observations": [{"station": o["station"], "slots": o["slots"], "without_temperature": o["slots"] - o["with_temperature"]} for o in found["observations"]],
            "climate": [{"location": c["location"], "slots": c["slots"], "unanswered": c["slots"] - c["answered"], "products_missing": sum(p["status"] != "received" for p in c["products"])} for c in found["climate"]],
            "labels": [{"group_id": r["group_id"], "reason": r["missing"]} for r in out["labels"] if r["missing"]],
            "training": isolated,
            "markets": partial,
            "contracts": [{"sample_id": r["sample_id"], "reason": r["contract_problem"]} for r in out["universe"] if r["contract_problem"]],
            "forecast_audit": [{"run_id": a["subject"][4] if isinstance(a["subject"], tuple) else a["subject"], "kind": a["kind"], "reason": a["reason"], "detail": a["detail"]} for a in src.weather.audit],
        },
        "recorded": found,
    }  # fmt: skip
