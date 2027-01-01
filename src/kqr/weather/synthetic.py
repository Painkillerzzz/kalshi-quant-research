"""合成的两站天气与合约记录，写成与真实采集相同的段文件。

数值由固定公式生成，不是任何市场或站点的记录，也不代表模型表现。同一参数重复生成，文件逐字节相同。
"""

import json
import math
import struct
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from kqr.catalog.mappings import Approval
from kqr.catalog.rules import settles_yes, template
from kqr.catalog.types import DailyHighRule
from kqr.core.canonical import sha256
from kqr.external import gfs, weather
from kqr.external.capture import grib2_ok
from kqr.ingest.segments import SegmentStore
from kqr.models.weather_high.day import STATIONS, climate_day
from kqr.weather.sources import event_ticker

S = 10**9
H, MIN = 3600 * S, 60 * S
ENV, FIRST, LAST = "synthetic", date(2030, 2, 24), date(2030, 3, 12)  # 3 月 10 日起夏令时
DECISIONS = (-6, 6, 12, 15, 18)
HOURS, FIELDS = list(range(49)), [("TMP", "2 m above ground")]
TERMS_URL, TERMS = "https://assets.kalshi.com/contract_terms/SYNTHETIC.pdf", b"synthetic terms"
# 站点 → (系列, 日报地点, 基准气温, 15° 网格上的格点序号)
PLACES = {"KNYC": ("SYNHIGHNY", "NYC", 46, 3 * 24 + 19), "KMDW": ("SYNHIGHCHI", "MDW", 40, 3 * 24 + 18)}
NX, NY = 24, 13
CASES = {
    "unreadable_run": date(2030, 3, 5),  # 决策时已初始化，但尚未完整收到
    "missing_hour": date(2030, 3, 6),  # 整批缺一小时
    "revised_reading": date(2030, 3, 7),  # 读数事后被改高
    "abnormal": date(2030, 3, 8),  # 异常支付，仅纽约
    "proxy_differs": date(2030, 3, 9),  # 最终值比观测代理高两度，仅纽约
    "dst": date(2030, 3, 10),  # 夏令时开始，气候日与民用日不同
    "backfilled_run": date(2030, 3, 11),  # 只有历史回补的批次
    "no_number": date(2030, 3, 9),  # 分桶结果正常，但最终值没有写数值，仅芝加哥
}
# 盘口的反例：(站点, 日期, 决策时刻) → 情形
QUOTES = {
    ("KMDW", date(2030, 3, 7), 12): "missing",  # 没有订阅
    ("KNYC", date(2030, 3, 7), 15): "disconnected",  # 决策前已断线
    ("KNYC", date(2030, 3, 11), 6): "late",  # 报价在决策之后才到
    ("KNYC", date(2030, 3, 9), 6): "wide",  # 价差过大
}


def _u(v: int, n: int) -> bytes:
    return v.to_bytes(n, "big")


def _sec(number: int, body: bytes) -> bytes:
    return _u(len(body) + 5, 4) + _u(number, 1) + body


def grib(init_ns: int, hour: int, values: list[int]) -> bytes:
    """15° 全球网格的单场报文，值为 values / 10 开。"""
    t, e6 = datetime.fromtimestamp(init_ns // S, UTC), 10**6
    south = lambda v: _u(abs(v) | (v < 0) << 31, 4)  # noqa: E731
    parts = [
        _sec(1, _u(7, 2) + _u(0, 2) + b"\2\1\1" + _u(t.year, 2) + bytes((t.month, t.day, t.hour, 0, 0)) + b"\0\1"),
        _sec(3, b"\0" + _u(NX * NY, 4) + b"\0\0" + _u(0, 2) + b"\6" + bytes(15) + _u(NX, 4) + _u(NY, 4) + _u(0, 4) + b"\xff" * 4
             + south(90 * e6) + _u(0, 4) + b"\x30" + south(-90 * e6) + _u(345 * e6, 4) + _u(15 * e6, 4) * 2 + b"\0"),
        _sec(4, _u(0, 2) + _u(0, 2) + b"\0\0\2\0\x60" + bytes(3) + b"\1" + _u(hour, 4) + b"\x67\0" + _u(2, 4) + b"\xff" + bytes(5)),
        _sec(5, _u(NX * NY, 4) + _u(0, 2) + struct.pack(">f", 0.0) + _u(0, 2) + _u(1, 2) + b"\x10\0"),
        _sec(6, b"\xff"),
        _sec(7, b"".join(_u(v, 2) for v in values)),
    ]  # fmt: skip
    body = b"".join(parts) + b"7777"
    return b"GRIB\0\0\0\2" + _u(16 + len(body), 8) + body


def _wave(n: int, k: int) -> float:
    """有界的固定波动，替代随机数。"""
    return math.sin(n * 2.399 + k * 1.7) + 0.5 * math.sin(n * 5.13 + k)


def truth_f(station: str, t: int) -> float:
    """各站任一时刻的“真实”气温：逐日基准在相邻两日间线性过渡，叠加午后最高的日变化。"""
    local = t / H + STATIONS[station].standard_offset_h
    day, hour = divmod(local, 24)
    k = list(PLACES).index(station)
    base = lambda d: PLACES[station][2] + 6 * _wave(int(d), k)  # noqa: E731
    return base(day) * (1 - hour / 24) + base(day + 1) * hour / 24 + 9 * math.cos((hour - 15) / 24 * 2 * math.pi)


def _forecast_f(station: str, init: int, t: int) -> float:
    k = list(PLACES).index(station)
    return truth_f(station, t) + 1.2 * _wave(init // (6 * H), k + 7) + 0.6 * _wave(t // (6 * H), k + 11) * (t - init) / (24 * H)


def _iso(t: int) -> str:
    return datetime.fromtimestamp(t // S, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _rule(station: str) -> DailyHighRule:
    return DailyHighRule(f"syn-{station.lower()}", "W3", f"CLI{PLACES[station][1]}", station, STATIONS[station].standard_offset_h * 3600, "degF", "assumed_local_standard", "inferred", "Synthetic Weather")


def _series(series: str) -> dict:
    return {"ticker": series, "settlement_sources": [{"name": "Synthetic Weather"}], "contract_terms_url": TERMS_URL}


def _market(station: str, day: date, kind: str, floor: int | None, cap: int | None, now: int) -> dict:
    series, place, *_ = PLACES[station]
    start, end = climate_day(STATIONS[station], day)
    phrase = {"between": f"between {floor}-{cap}°", "less": f"less than {cap}°", "greater": f"greater than {floor}°"}[kind]
    event, long = event_ticker(series, day), f"{day:%B} {day.day:02}, {day.year}"
    return {
        "ticker": f"{event}-{'B' if kind == 'between' else 'T'}{floor if floor is not None else cap}", "event_ticker": event, "market_type": "binary", "strike_type": kind,
        "notional_value_dollars": "1.0000", "settlement_bounds_type": "default", "open_time": _iso(start - 19 * H), "close_time": _iso(end - MIN), "latest_expiration_time": _iso(end + 168 * H),
        "rules_primary": f"If the maximum temperature recorded at Testville (CLI{place}) for {day:%b} {day.day}, {day.year}, is {phrase} fahrenheit according to Synthetic Weather, then Yes.",
        "rules_secondary": "Preliminary data may be rounded.",
        "early_close_condition": f"Trading ends 11:59 PM local time on {long}; expires 7:00 AM ET after data for {long}, or one week after {long}.",
        "exchange_index": 2, "can_close_early": True, "settlement_timer_seconds": 1, "price_ranges": [{"start": "0.0000", "end": "1.0000", "step": "0.0100"}],
        "updated_time": _iso(now), "status": "active", "volume_fp": "1.00", "result": "",
        **({"floor_strike": floor} if floor is not None else {}), **({"cap_strike": cap} if cap is not None else {}),
    }  # fmt: skip


def markets(station: str, day: date, now: int) -> list[dict]:
    """四个两度宽的桶，两端各一个开区间，中心取前一日的合成预报。"""
    start, _ = climate_day(STATIONS[station], day)
    low = 2 * round(max(_forecast_f(station, start - 24 * H, start + h * H) for h in range(24)) / 2) - 4
    edges = [("less", None, low), *(("between", low + 2 * i, low + 2 * i + 1) for i in range(4)), ("greater", low + 7, None)]
    return [_market(station, day, *e, now) for e in edges]


def approvals() -> tuple[Approval, ...]:
    """合成规则的登记，只对合成环境有效。"""
    out = []
    for station, (series, *_) in PLACES.items():
        rows = {m["strike_type"]: m for m in markets(station, FIRST, 0)}
        out += [Approval(ENV, series, template(m, _series(series)).fingerprint, sha256(TERMS), _rule(station), "mapped", "synthetic") for m in rows.values()]
    return tuple(out)


def readings(station: str, day: date) -> list[tuple[int, str]]:
    """每小时 51 分一次，精确到 0.1 摄氏度。"""
    start, _ = climate_day(STATIONS[station], day)
    times = [start + h * H + 51 * MIN for h in range(24)]
    return [(t, f"{(truth_f(station, t) - 32) / 1.8:.1f}") for t in times]


def final_f(station: str, day: date) -> int:
    high = max(round(float(c) * 1.8 + 32) for _, c in readings(station, day))
    return high + (2 if station == "KNYC" and day == CASES["proxy_differs"] else 0)


def _days() -> list[date]:
    return [FIRST + timedelta(i) for i in range((LAST - FIRST).days + 1)]


def _batches() -> Iterator[tuple[int, dict]]:
    """每天 00 与 12 时各一批。正常情况下初始化后约五小时全部收到。"""
    for day in [FIRST - timedelta(1), *_days()]:
        for cycle in (0, 12):
            init = int(datetime(day.year, day.month, day.day, cycle, tzinfo=UTC).timestamp()) * S
            hours = HOURS
            ready = init + 5 * H
            if day == CASES["unreadable_run"] and cycle == 0:
                ready = init + 13 * H
            bodies = {}
            for h in hours:
                values = [2700] * (NX * NY)
                for station, (*_, at) in PLACES.items():
                    values[at] = round((_forecast_f(station, init, init + h * H) + 459.67) / 1.8 * 10)
                bodies[h] = grib(init, h, values)
            run, size = f"{day:%Y%m%d}{cycle:02}", len(bodies[0])
            index = {h: "".join(f"{i + 1}:{i * size}:d={run}:{v}:{'anl' if h == 0 else f'{h} hour fcst'}:\n" for i, v in enumerate(("TMP:2 m above ground", "END:x"))) for h in hours}
            plan = gfs.plan(ENV, run, hours, FIELDS, index)
            yield init + 4 * H, {"kind": "batch_plan", "plan_id": plan.plan_id, "plan": plan.as_dict()}
            backfill = day == CASES["backfilled_run"]
            for n, item in enumerate(plan.inputs):
                if day == CASES["missing_hour"] and cycle == 0 and n == 17:
                    continue
                data, at = bodies[n], ready - (len(hours) - 1 - n) * 20 * S + (48 * H if backfill else 0)
                lo, hi = item.byte_range
                yield at, {
                    "kind": "external_object", "source": "noaa_gfs", "plan_id": plan.plan_id, **item.as_dict(), "retrieval_mode": "backfill" if backfill else "forward", "data": data,
                    "size_bytes": len(data), "declared_size_bytes": hi - lo + 1, "served_range": [lo, hi], "object_size_bytes": 2 * size, "format_ok": grib2_ok(data),
                    "last_modified_ns": ready - 10 * MIN, "object_version": None, "etag": f'"{run}-{n}"', "received_at_ns": None if backfill else at, "backfilled_at_ns": at if backfill else None,
                    "processed_at_ns": at,
                }  # fmt: skip


def _text(path: str, body: dict) -> dict:
    return {"kind": "external_text", "source": "nws", "path": path, "retrieval_mode": "forward", "backfilled_at_ns": None, "raw": json.dumps(body)}


def _reading(station: str, at: int, celsius: str) -> dict:
    value = {"unitCode": "wmoUnit:degC", "value": float(celsius)}
    return _text(weather.STATION_PATH.format(station), {"properties": {"timestamp": _iso(at), "station": f"https://x/stations/{station}", "temperature": value}})


def _observations(station: str) -> Iterator[tuple[int, dict]]:
    for day in _days():
        for at, c in readings(station, day):
            yield at + 6 * MIN, _reading(station, at, c)
        if day == CASES["revised_reading"]:
            at, c = readings(station, day)[10]
            yield at + 30 * H, _reading(station, at, f"{float(c) + 3:.1f}")


def _climate(station: str) -> Iterator[tuple[int, dict]]:
    """当天傍晚的初步报告与次日早晨的正式报告。"""
    place = PLACES[station][1]
    for day in _days():
        _, end = climate_day(STATIONS[station], day)
        high = max(round(float(c) * 1.8 + 32) for _, c in readings(station, day))
        for n, (issued, when) in enumerate(((end - 7 * H, "TODAY"), (end + 2 * H, "YESTERDAY"))):
            product = f"{sha256(f'{station}{day}')[:8]}-0000-0000-0000-{n:012}"
            text = f"CLIMATE REPORT\n\n...THE TESTVILLE CLIMATE SUMMARY FOR {f'{day:%B}'.upper()} {day.day} {day.year}...\n\nTEMPERATURE (F)\n {when}\n  MAXIMUM         {high}\n"
            yield issued + 10 * MIN, _text(weather.LISTING_PATH.format(place), {"@graph": [{"id": product, "issuanceTime": _iso(issued)}]})
            yield issued + 11 * MIN, _text(weather.PRODUCT_PATH.format(product), {"id": product, "issuanceTime": _iso(issued), "productText": text})


def _page(path: str, body: dict, **params) -> dict:
    return {"kind": "rest_page", "source": "kalshi_rest", "path": path, "params": params, "raw": json.dumps(body)}


def _catalog(station: str) -> Iterator[tuple[int, dict]]:
    series = PLACES[station][0]
    first = climate_day(STATIONS[station], FIRST)[0] - 30 * H
    yield first, _page(f"/series/{series}", {"series": _series(series)})
    yield first, {"kind": "contract_terms", "source": "kalshi_rest", "url": TERMS_URL, "data": TERMS, "size_bytes": len(TERMS)}
    for day in _days():
        start, end = climate_day(STATIONS[station], day)
        listed, event = start - 18 * H, event_ticker(series, day)
        yield listed, _page("/events", {"events": [{"event_ticker": event, "series_ticker": series}], "cursor": ""}, series_ticker=series)
        yield listed, _page("/markets", {"markets": markets(station, day, listed), "cursor": ""}, series_ticker=series)
        if day == LAST:
            continue  # 最后一天尚未结算
        paid, value, rows = end + 9 * H, final_f(station, day), []
        for m in markets(station, day, paid):
            floor, cap = m.get("floor_strike"), m.get("cap_strike")
            yes = settles_yes(m["strike_type"], None if floor is None else str(floor), None if cap is None else str(cap), value)
            end_state = {"result": "yes" if yes else "no", "settlement_value_dollars": "1.0000" if yes else "0.0000", "expiration_value": str(value)}
            if station == "KNYC" and day == CASES["abnormal"]:
                end_state = {"result": "scalar", "settlement_value_dollars": "0.5000", "expiration_value": ""}
            if station == "KMDW" and day == CASES["no_number"]:
                end_state["expiration_value"] = ""
            rows.append({**m, "status": "finalized", "settlement_ts": _iso(paid - 5 * MIN), **end_state})
        yield paid, _page("/markets", {"markets": rows, "cursor": ""}, series_ticker=series)


def _normal(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2))


def quotes(station: str, day: date, hour: int) -> dict[str, tuple[int, int]]:
    """各桶的最优买卖价，单位美分；买价为 0 表示没有买盘，卖价为 100 表示没有卖盘。由终值加固定波动得出，只为走通流程，不代表真实市场。"""
    start, _ = climate_day(STATIONS[station], day)
    sd = 0.8 + 1.7 * (18 - hour) / 24
    mean, out = final_f(station, day) + sd * 0.8 * _wave(day.toordinal() * 7 + hour, 5), {}
    for m in markets(station, day, start):
        floor, cap = m.get("floor_strike"), m.get("cap_strike")
        low = -math.inf if floor is None else floor + (0.5 if m["strike_type"] == "greater" else -0.5)
        high = math.inf if cap is None else cap + (-0.5 if m["strike_type"] == "less" else 0.5)
        cents = round(100 * (_normal((high - mean) / sd) - _normal((low - mean) / sd)))
        half = 15 if QUOTES.get((station, day, hour)) == "wide" else 1
        out[m["ticker"]] = max(cents - half, 0), min(cents + half, 100)
    return out


def _books() -> Iterator[tuple[int, dict]]:
    """每次决策前一分钟开一个订阅，给出六个桶的快照，决策后断开。"""
    for station in PLACES:
        for day in _days():
            for hour in DECISIONS:
                case, at = QUOTES.get((station, day, hour)), climate_day(STATIONS[station], day)[0] + hour * H
                if case == "missing":
                    continue
                conn, book = f"{station}-{day}-{hour}", quotes(station, day, hour)
                about = {"source": "kalshi_ws", "connection_instance_id": conn}
                begin, end = at + (30 * S if case == "late" else -MIN), at + (-10 * S if case == "disconnected" else 2 * MIN)
                yield begin, {**about, "kind": "ws_open", "subscription": {"market_tickers": list(book), "use_yes_price": True}, "subscription_id": f"synthetic-{station}-{day}", "book_command_id": 1}
                frames = [{"type": "subscribed", "id": 1, "msg": {"channel": "orderbook_delta", "sid": 1}}]
                for n, (ticker, (bid, ask)) in enumerate(book.items(), 1):
                    sides = {"yes_dollars_fp": [[f"{bid / 100:.4f}", "10.00"]] if bid else None, "no_dollars_fp": [[f"{ask / 100:.4f}", "10.00"]] if ask < 100 else None}
                    frames.append({"type": "orderbook_snapshot", "sid": 1, "seq": n, "msg": {"market_ticker": ticker, "market_id": "", "clock": n, **{k: v for k, v in sides.items() if v}}})
                for n, f in enumerate(frames, 1):
                    raw = json.dumps(f)
                    yield begin + n * S, {**about, "kind": "ws_frame", "raw": raw, "raw_sha256": sha256(raw)}
                yield end, {**about, "kind": "ws_close", "reason": "synthetic"}


def _write(root: Path, name: str, rows: list[tuple[int, dict]]) -> None:
    rows.sort(key=lambda r: r[0])
    with SegmentStore(root, environment=ENV, clock=lambda: rows[0][0]) as store:
        store.recorder_instance_id = f"synthetic-{name}"  # 固定，使段文件与证据编号可复现
        for at, r in rows:
            data = r.pop("data", None)
            if data is not None:
                r["blob_sha256"] = store.put_blob(data)
            store.append({"received_at_ns": at, **r} if r["kind"] != "batch_plan" else r)


def write(root: Path) -> dict:
    """写出 weather、catalog 与 market 三个采集目录，返回相应的研究配置。"""
    root.mkdir(parents=True)
    _write(root / "weather", "weather", [*_batches(), *(r for s in PLACES for r in (*_observations(s), *_climate(s)))])
    _write(root / "catalog", "catalog", [r for s in PLACES for r in _catalog(s)])
    _write(root / "market", "market", list(_books()))
    return config()


def config() -> dict:
    return {
        "schema_version": "weather-study/1",
        "environment": ENV,
        "first_day": FIRST.isoformat(),
        "last_day": LAST.isoformat(),
        "data_until": _iso(climate_day(STATIONS["KMDW"], LAST)[1] + 12 * H),
        "decision_hours": list(DECISIONS),
        "capture": {"hours": HOURS, "fields": [list(f) for f in FIELDS], "stations": list(PLACES), "climate_locations": [p[1] for p in PLACES.values()], "observation_interval_s": 3600, "climate_interval_s": 43200},
        "forecast_version": "synthetic",
        "forecast_first_init": "2030-01-01T00:00:00Z",
        "forecast_until_init": None,
        "stations": [
            {"station": "KNYC", "series": "SYNHIGHNY", "climate_location": "NYC", "grid_point": ["45", "285"]},
            {"station": "KMDW", "series": "SYNHIGHCHI", "climate_location": "MDW", "grid_point": ["45", "270"]},
        ],
        "regime": "W3",
        "models": ["simple", "empirical", "rolling", "nowcast"],
        "params": {"window_days": "60", "shrink": "5", "prior_sd_f": "3", "min_samples": "5", "regimes": "W3", "confidence": "0.9"},
        "assumed_delay_s": 21600,
    }


def evaluation() -> dict:
    """与合成数据相配的评估配置。实验内容只为走通流程，没有研究含义。"""
    day = 24 * H
    origin = climate_day(STATIONS["KNYC"], FIRST)[0] - 7 * H  # 每日 22:00 UTC，早于两站当天的首次决策
    axes = {**config()["params"], "kind": "nowcast", "market_max_age_s": "300", "market_max_spread": "0.2000"}
    return {
        "schema_version": "weather-evaluation/1",
        "params": axes,
        "alpha": "0.05",
        "experiment": {
            "schema_version": "experiment/1", "kind": "forecast", "family_id": "SYN-WEATHER", "title": "合成示例：天气分桶概率",
            "hypothesis": {
                "edge_source": "合成示例，无研究含义", "counterparty": "合成示例", "valid_when": "合成示例", "invalid_when": "合成示例",
                "predictions": [{"statement": "合成示例", "metric": "brier_minus_simple", "expected": "小于零"}],
            },
            "scope": {"environment": ENV, "series": [p[0] for p in PLACES.values()], "universe_rule": "登记时段内每个站日的每个决策时刻", "exclusions": ["历史回补批次"], "decision_interval_ns": 3 * H, "evidence_levels": ["A"], "exploratory": False},
            "split": {
                "start_ns": origin, "end_ns": origin + 17 * day, "train_ns": 8 * day, "validation_ns": day, "test_ns": 2 * day, "step_ns": 2 * day, "embargo_ns": day,
                "expanding": True, "group_rule": "station_day", "blind_start_ns": origin + 18 * day, "blind_end_ns": origin + 30 * day,
            },
            "baselines": ["no_trade", "market_mid", "simple", "empirical"],
            "grid": [{"name": k, "values": [v]} for k, v in axes.items()],
            "criteria": [{"metric": "brier_minus_market_mid", "op": "ge", "threshold": "0", "effect": "reject", "scenario": "base"}],
            "resampling": {"day_offset_ns": 0, "block_days": 1, "resamples": 2000, "seed": 7},
            "costs": None, "power": None, "loss_budget_e6": None, "supersedes": None,
        },
    }  # fmt: skip
