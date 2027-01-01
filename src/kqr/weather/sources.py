"""由采集目录读入并核对原始记录，建立各张事实表。只读，不联网。"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from kqr.catalog.contracts import ContractTable
from kqr.catalog.mappings import Approval
from kqr.catalog.markets import PageError, market_rows
from kqr.catalog.roster import RECEIPTS
from kqr.catalog.rules import MONTHS
from kqr.catalog.settlements import SettlementTable
from kqr.core.canonical import digest, loads, sha256
from kqr.external import gfs
from kqr.external.batches import Batch, assess, plan_from_record
from kqr.external.facts import STATIONS as SPOTS
from kqr.external.facts import WeatherFacts
from kqr.ingest.evidence import verify_evidence
from kqr.models.weather_high.day import STATIONS, climate_day
from kqr.weather.config import Study

H = 3600 * 10**9
LOOKBACK = 72 * H  # 首个决策之前再读多久的预报批次。模型最多用 24 小时前初始化的批次，其余只为如实给出“过旧”
LIFECYCLE = ("market_lifecycle_v2", "event_lifecycle")  # 目录与结算表所认的推送类型
WEATHER = ("batch_plan", "external_object", "external_text", "schedule_event")


class InputRejected(ValueError):
    """输入不完整、不一致，或与配置不符。"""


@dataclass(frozen=True)
class Sources:
    weather: WeatherFacts
    contracts: ContractTable
    settlements: SettlementTable
    batches: dict[str, list[Batch]]  # 批次编号 → 前向与回补各自的判定
    listed: dict[str, dict[str, int]]  # 事件 → 市场 → 首次在目录页看到的时刻
    texts: list[dict]
    inputs: list[dict]
    digests: tuple[tuple[str, str], ...]  # 最后一次决策及之前收到的记录的摘要。其后的结算与补列不影响决策侧内容，也不进入它的标识
    latest_ns: int  # 其中最晚的收到时刻
    approvals_sha256: str


def _received(r: dict) -> int | None:
    return r.get("received_at_ns") or r.get("backfilled_at_ns")


def _read(root: Path, role: str, s: Study, inputs: list[dict]) -> Iterator[dict]:
    """核对整个目录的证据，再逐条给出截止时刻之前收到的记录。"""
    evidence = verify_evidence(root)
    inputs.append({"role": role, "segments": len(evidence.reader.segments), "evidence_sha256": digest(evidence.files), "damaged": evidence.reader.damaged_spans(), "past_cutoff": False})
    for r in evidence.reader.records():
        if r["environment"] != s.environment:
            raise InputRejected(f"{role} 目录的环境为 {r['environment']}，配置为 {s.environment}")
        at = _received(r)
        if at is None or at < s.data_until_ns:
            yield r
        else:
            inputs[-1]["past_cutoff"] = True  # 读到了截止之后的记录，说明截止之前的段已全部封好


def _catalog(r: dict) -> bool:
    """盘口帧占录制的绝大多数，与目录无关，读入即弃。

    先看原文，只为少解码：类型名可以写成转义，凡含 \\u 的都留待解码。去留只按解码后的类型定。
    """
    if r["kind"] != "ws_frame":
        return r["kind"] in ("rest_page", "contract_terms") or r.get("event") in RECEIPTS
    if "_lifecycle" not in r["raw"] and "\\u" not in r["raw"]:
        return False
    try:
        msg = loads(r["raw"])
    except ValueError:
        return False  # 各表同样不认解不开的帧，由质量报告统计
    return isinstance(msg, dict) and msg.get("type") in LIFECYCLE


def load(weather_dir: Path, catalog_dirs: Iterable[Path], s: Study, approvals: Iterable[Approval]) -> Sources:
    return with_catalog(load_weather(weather_dir, s), catalog_dirs, s, approvals)


@dataclass(frozen=True)
class WeatherPart:
    """气象目录读出的各张表。建成后只读，可配不同的合约目录，但只限读取范围相同的配置。"""

    scope: tuple
    weather: WeatherFacts
    batches: dict[str, list[Batch]]
    texts: list[dict]
    inputs: list[dict]
    marks: list[tuple[int, str]]  # 各条记录的（收到时刻, 摘要）


def scope(s: Study) -> tuple:
    """配置中决定读哪些气象记录、怎样解读的部分：环境、最早的批次、截止、预报范围与站点。"""
    first = min(climate_day(STATIONS[p.station], s.first_day)[0] for p in s.places) + min(s.decision_hours) * H - LOOKBACK
    return s.environment, first, s.data_until_ns, gfs.horizon(s.capture.hours, s.capture.fields), tuple(sorted(p.station for p in s.places))


def load_weather(weather_dir: Path, s: Study) -> WeatherPart:
    inputs, (_, first, _, horizon, _) = [], scope(s)
    plans, rows = {}, []
    for r in _read(weather_dir, "weather", s, inputs):
        if r["kind"] == "batch_plan":
            plan = plan_from_record(r)
            if not first <= gfs.run_ns(plan.run_id) < s.data_until_ns:
                continue
            plans[plan.plan_id] = plan
        if r["kind"] in WEATHER and (r["kind"] != "external_object" or r["plan_id"] in plans):
            rows.append(r)
    root = Path(weather_dir) / "blobs"

    def blob(name: str) -> bytes:
        data = (root / name).read_bytes()
        if sha256(data) != name:
            raise InputRejected(f"对象 {name[:12]} 摘要不符")
        return data

    external = [r for r in rows if r["kind"] in ("batch_plan", "external_object")]
    batches = {}
    for r in external:
        batches.setdefault(plans[r["plan_id"]].batch, []).append(r)
    keys = sorted({p.batch for p in plans.values() if p.batch[1:4] == ("noaa_gfs", "gfs_0p25", horizon)})
    spots = {p.station: SPOTS[p.station] for p in s.places}
    texts = [r for r in rows if r["kind"] in ("external_text", "schedule_event")]
    return WeatherPart(scope(s), WeatherFacts(rows, blob, spots, horizon=horizon), {k[4]: assess(batches[k], k) for k in keys}, texts, inputs, _marks(rows))


def with_catalog(part: WeatherPart, catalog_dirs: Iterable[Path], s: Study, approvals: Iterable[Approval]) -> Sources:
    if part.scope != scope(s):
        raise InputRejected("气象数据按另一份读取范围读入，不能用于本配置")
    inputs, approvals = list(part.inputs), tuple(approvals)
    catalog = [r for i, d in enumerate(catalog_dirs) for r in _read(d, f"catalog-{i}", s, inputs) if _catalog(r)]
    last = last_decision(s)
    seen = [(n, [x for x in marks if x[0] <= last]) for n, marks in (("weather", part.marks), ("catalog", _marks(catalog)))]
    return Sources(
        part.weather, ContractTable(catalog, approvals), SettlementTable(catalog), part.batches, _listed(catalog, s), part.texts, inputs,
        tuple((n, digest(sorted(sha for _, sha in m))) for n, m in seen), max((at for _, m in seen for at, _ in m), default=0), digest([repr(a) for a in approvals]),
    )  # fmt: skip


def last_decision(s: Study) -> int:
    """截止之前最后一次应有的决策。一次也没有时为 0。"""
    times = (climate_day(STATIONS[p.station], day)[0] + h * H for p in s.places for day in s.days for h in s.decision_hours)
    return max((t for t in times if t < s.data_until_ns), default=0)


def _marks(rows: list[dict]) -> list[tuple[int, str]]:
    """摘要取每条记录的全部字段。没有收到时刻的记录总是计入。"""
    return [(_received(r) or 0, digest(r)) for r in rows]


def event_ticker(series: str, day: date) -> str:
    return f"{series}-{day:%y}{MONTHS[day.month - 1]}{day.day:02}"


def _listed(catalog: list[dict], s: Study) -> dict[str, dict[str, int]]:
    """只认现行目录页。事件实际归属的系列与观测日，由合约定义另行核对。"""
    out = {event_ticker(p.series, day): {} for p in s.places for day in s.days}
    for r in catalog:
        if r["kind"] != "rest_page" or r["path"] != "/markets":
            continue
        try:
            rows, _ = market_rows(r["raw"])
        except PageError:
            continue  # 坏页由合约表整页隔离
        for m in rows:
            if (seen := out.get(m.get("event_ticker"))) is not None:
                seen[m["ticker"]] = min(seen.get(m["ticker"], r["received_at_ns"]), r["received_at_ns"])
    return out
