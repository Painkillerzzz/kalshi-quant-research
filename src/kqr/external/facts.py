"""由原始记录建立带版本的天气事实，按决策时刻查询。实现 external.types.WeatherQuery。

预报：一个批次的全部必需输入到齐后才成为一条事实，可见时刻取其中最晚者；不同批次从不拼接。齐套后对象再变，只列入审计。
观测：同一观测时刻的内容每次变化都是新修订，按收到先后编号；原样重复不产生事实。
日报：产品列表与正文都收到之后才可见。只留正文，不解析成结算标签。
审计项说明为何某条记录没有成为事实。它含有事后信息，不得接入策略。
"""

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal

from kqr.core.canonical import loads
from kqr.core.visibility import Answer, Fact, FactTable, _instant
from kqr.external import gfs, weather
from kqr.external.batches import Batch, assess, plan_from_record
from kqr.external.grib import GribInvalid, points
from kqr.external.types import ForecastRun, ForecastValue, StationObservation

# 纬度、经度取自 https://api.weather.gov/stations/{站号} 的 geometry，2026-12-31 核对
STATIONS = {
    "KNYC": (Decimal("40.78333"), Decimal("-73.96667")),
    "KMDW": (Decimal("41.78417"), Decimal("-87.75528")),
}
TEMPERATURE = ("TMP", "2 m above ground")
KELVIN_2M = (0, 0, 0, 103, 2)  # 学科、类别、编号、层次类型（地面以上高度）、层次值
OBSERVATION = re.compile(re.escape(weather.STATION_PATH).replace(re.escape("{}"), "([A-Z0-9]+)"))
LISTING = re.compile(re.escape(weather.LISTING_PATH).replace(re.escape("{}"), "([A-Z0-9]+)"))
PRODUCT = re.compile(re.escape(weather.PRODUCT_PATH).replace(re.escape("{}"), "([0-9a-f-]+)"))


@dataclass(frozen=True)
class ClimateReport:
    location: str
    product_id: str
    issued_at_ns: int
    text: str


class WeatherFacts:
    """只接受一种预报产品：来源、模型、时效集合都须由调用方给定。同一批次可能按多份配置采集，混用会互相冲突或悄悄换口径。

    records 须来自同一采集目录，顺序不限。blob(摘要) 返回对象正文。
    """

    def __init__(self, records: Iterable[dict], blob: Callable[[str], bytes], stations: Mapping[str, tuple[Decimal, Decimal]] = STATIONS, *,
                 horizon: str, source: str = "noaa_gfs", model: str = "gfs_0p25"):  # fmt: skip
        self._blob, self._stations, self._product, self._audit = blob, dict(stations), (source, model, horizon), []
        self._prefix = ":" + ":".join(TEMPERATURE)
        if not any(f == "@".join(TEMPERATURE) for f in horizon.partition("|")[2].split(";")):
            raise ValueError("该产品不含 2 米气温")
        kept = sorted((r for r in records if r["kind"] in ("batch_plan", "external_object", "external_text")), key=lambda r: r["ingest_seq"])
        # 先后按收到时刻，不按序号：本机时钟回拨时，编号仍只取决于当时已可见的记录
        texts = sorted((r for r in kept if r["kind"] == "external_text" and r["source"] == "nws"), key=lambda r: (r["received_at_ns"], r["ingest_seq"]))
        self._table = FactTable([*self._forecasts(kept), *self._observations(texts), *self._climate(texts)])

    @property
    def audit(self) -> tuple[dict, ...]:
        return tuple(self._audit)

    def forecasts_as_of(self, environment: str, station: str, decision_time_ns: int, *, since_ns: int | None = None, min_tier: str = "V2") -> tuple[tuple[int, Answer], ...]:
        if since_ns is not None:
            _instant(since_ns, "since_ns")
        return self._table.each_as_of((environment, "forecast", station), decision_time_ns, since=since_ns, min_tier=min_tier)

    def observations_as_of(self, environment: str, station: str, start_ns: int, end_ns: int, decision_time_ns: int, *, min_tier: str = "V2") -> tuple[tuple[int, Answer], ...]:
        _instant(start_ns, "start_ns")
        _instant(end_ns, "end_ns")
        return self._table.each_as_of((environment, "observation", station), decision_time_ns, since=start_ns, until=end_ns, min_tier=min_tier)

    def climate_as_of(self, environment: str, location: str, decision_time_ns: int, *, min_tier: str = "V2") -> tuple[tuple[int, Answer], ...]:
        """返回 (签发时刻, Answer)。同时签发的多份各自列出。"""
        return tuple((slot[0], a) for slot, a in self._table.each_as_of((environment, "climate", location), decision_time_ns, min_tier=min_tier))

    def unproven_forecasts(self, environment: str, station: str) -> tuple[Fact, ...]:
        """历史回补的批次，仅供探索。"""
        return self._table.unproven((environment, "forecast", station))

    def _note(self, what: str, subject, reason: str, evidence: Iterable[str], detail: str | None = None) -> None:
        self._audit.append({"kind": what, "subject": subject, "reason": reason, "evidence": tuple(evidence), "detail": detail})

    # ---- 预报 ----

    def _forecasts(self, records: list[dict]) -> Iterable[Fact]:
        groups, owner = {}, {}
        for r in records:
            if r["kind"] == "batch_plan":
                owner[r["plan_id"]] = plan_from_record(r).batch
                groups.setdefault(owner[r["plan_id"]], []).append(r)
        for r in records:
            if r["kind"] == "external_object" and r["plan_id"] in owner:
                groups[owner[r["plan_id"]]].append(r)
        for batch, rows in groups.items():
            if batch[1:4] != self._product:
                self._note("forecast", batch, "other_product", [rows[0]["raw_ref"]])
                continue
            for b in assess(rows, batch):
                yield from self._run(b)

    def _run(self, b: Batch) -> Iterable[Fact]:
        batch, refs = b.plan.batch, [r["raw_ref"] for r in b.inputs]
        for why, r in b.rejected:
            self._note("forecast", batch, why, [r["raw_ref"]])
        if b.changed_later:
            self._note("forecast", batch, "changed_later", [r["raw_ref"] for r in b.changed_later])
        if b.blocked or b.missing:
            return self._note("forecast", batch, b.blocked or "incomplete", refs, ", ".join(b.missing) or None)
        try:
            init, found = gfs.run_ns(b.plan.run_id), self._decode(b)
        except (GribInvalid, ValueError) as e:
            return self._note("forecast", batch, "unexpected_content", refs, str(e))
        last = max(b.inputs, key=lambda r: r["ingest_seq"])["raw_ref"]  # 使批次齐套的那一条；其余输入由 plan_id 追溯
        for station, (grid, values) in found.items():
            run = ForecastRun(station, b.plan.source, b.plan.model, b.plan.run_id, init, b.plan.plan_id, grid, tuple(sorted(values, key=lambda v: v.valid_time_ns)))
            yield Fact((b.plan.environment, "forecast", station), (init, 0), run, last, b.available_at_ns, b.visibility_tier, init)

    def _decode(self, b: Batch) -> dict[str, tuple[tuple[str, str], list[ForecastValue]]]:
        """逐条核对报文自述的变量、层次、批次与时效。任一不符即整批不用，不从中挑选。"""
        out, init = {}, gfs.run_ns(b.plan.run_id)
        for r in b.inputs:
            if not (m := re.fullmatch(r"f(\d+)" + re.escape(self._prefix), r["name"])):
                continue
            ahead = int(m[1]) * 3600 * 10**9
            for station, (f, value, grid) in zip(self._stations, points(self._blob(r["blob_sha256"]), self._stations.values()), strict=True):
                if (f.discipline, f.category, f.number, f.level_type, f.level_value) != KELVIN_2M or (f.reference_time_ns, f.forecast_ns) != (init, ahead):
                    raise GribInvalid(f"{r['name']} 的内容与清单不符")
                where = tuple(_plain(x) for x in grid)
                if out.setdefault(station, (where, []))[0] != where:
                    raise GribInvalid("各时效的格点不同")
                out[station][1].append(ForecastValue(init + ahead, _plain(value), "K"))
        return out

    # ---- 观测 ----

    def _observations(self, texts: list[dict]) -> Iterable[Fact]:
        versions = _Revisions()
        for r in texts:
            if not (m := OBSERVATION.fullmatch(r["path"])):
                continue
            station, received = m[1], r["received_at_ns"]
            o = weather.observation(r["raw"], station, received)
            if o.problem:
                self._note("observation", station, o.problem, [r["raw_ref"]])
                continue
            entity = (r["environment"], "observation", station)
            if (n := versions.next((entity, o.observed_at_ns), o.version)) is not None:
                value = StationObservation(station, o.observed_at_ns, o.temperature_c, o.version)
                yield Fact(entity, (o.observed_at_ns, n), value, r["raw_ref"], received, "V1", o.observed_at_ns)

    # ---- 日报 ----

    def _climate(self, texts: list[dict]) -> Iterable[Fact]:
        """正文不含地点，地点与签发时刻以首次列出该产品的列表为准。之后的列表若有矛盾，从收到时起按冲突处理，此前所见不变。"""
        listed, disputed, versions = {}, {}, _Revisions()
        for r in texts:
            if m := LISTING.fullmatch(r["path"]):
                items = weather.listing(r["raw"])
                if items is None:
                    self._note("climate", m[1], "invalid_listing", [r["raw_ref"]])
                for product, issued in items or ():
                    key = r["environment"], product
                    first = listed.setdefault(key, (m[1], issued, r["received_at_ns"], r["raw_ref"]))
                    if first[:2] != (m[1], issued) and key not in disputed:
                        disputed[key] = m[1], issued, r["received_at_ns"], r["raw_ref"]
                        self._note("climate", product, "listing_conflict", [first[3], r["raw_ref"]])
        for r in texts:
            if not (m := PRODUCT.fullmatch(r["path"])):
                continue
            if (r["environment"], m[1]) not in listed:
                self._note("climate", m[1], "unlisted", [r["raw_ref"]])
                continue
            location, issued, known, _ = listed[r["environment"], m[1]]
            if why := weather.product_problem(r["raw"], m[1], issued, r["received_at_ns"]):
                self._note("climate", m[1], why, [r["raw_ref"]])
                continue
            entity, text = (r["environment"], "climate", location), loads(r["raw"])["productText"]
            if (n := versions.next((entity, m[1]), text)) is not None:
                order, ready = ((issued, m[1]), n), max(known, r["received_at_ns"])
                yield Fact(entity, order, ClimateReport(location, m[1], issued, text), r["raw_ref"], ready, "V1", issued)
                if other := disputed.get((r["environment"], m[1])):  # 同一版本给出另一内容，即为冲突；每个修订都带上，免得后来的修订解除它
                    yield Fact(entity, order, ClimateReport(other[0], m[1], other[1], text), other[3], max(ready, other[2]), "V1", issued)


class _Revisions:
    """按收到先后给每次内容变化编号。与上一版相同的返回 None；改回更早的内容也是新修订。"""

    def __init__(self):
        self._last = {}

    def next(self, key, content) -> int | None:
        n, last = self._last.get(key, (-1, None))
        if n >= 0 and content == last:
            return None
        self._last[key] = (n + 1, content)
        return n + 1


def _plain(value: Decimal) -> str:
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text
