"""外部数据的应有与实有对照。

应有多少由采集配置决定，不由收到什么决定。轮询是否成功、内容是否可用、何时可见分开报告。
"""

from kqr.external import gfs, weather
from kqr.external.batches import Batch
from kqr.external.schedule import HOUR, WeatherConfig


def weather_coverage(source, batches: list[tuple[tuple, Batch]], wanted: dict | None, start_ns: int, end_ns: int) -> dict:
    """wanted 为 {"environment": …, "config": 采集所用的同一份配置}；为空表示未要求天气，与“要求了但没有”不同。

    source 每次调用重新给出全部记录。时段之前的记录只用来判断首见与重复。
    """
    if wanted is None:
        return {"configured": False}
    config, environment = WeatherConfig.from_dict(wanted["config"]), wanted["environment"]
    texts, failures = {}, {}
    for r in source():
        if r["kind"] == "schedule_event" and r["event"] == "failed" and r["environment"] == environment and start_ns <= r["received_at_ns"] < end_ns:
            failures.setdefault(r["job"], []).append(r["received_at_ns"])
        if r["kind"] == "external_text" and r["source"] == "nws" and r["environment"] == environment and r["received_at_ns"] < end_ns:
            texts.setdefault(r["path"], []).append(r)
    return {
        "configured": True,
        "config": wanted["config"],
        "batches": _batches(batches, config, environment, start_ns, end_ns),
        "observations": [_observations(texts, failures.get(f"weather:obs:{s}", []), s, config, start_ns, end_ns) for s in config.stations],
        "unlisted_products": _unlisted(texts, start_ns),
        "climate": [_climate(texts, failures.get(f"weather:cli:{c}", []), c, config, start_ns, end_ns) for c in config.climate_locations],
    }


def _unlisted(texts: dict, start_ns: int) -> list[str]:
    """有正文而从未出现在任何已留存列表中的日报。早期版本不保存列表，这类目录的日报覆盖未知，不能当作“没有产品”。"""
    prefix, listing = weather.PRODUCT_PATH.format(""), weather.LISTING_PATH.format("")
    listed = {i for path, rows in texts.items() if path.startswith(listing) for r in rows for i, _ in weather.listing(r["raw"]) or []}
    bodies = {path.removeprefix(prefix) for path, rows in texts.items() if path.startswith(prefix) and not path.startswith(listing) and rows[-1]["received_at_ns"] >= start_ns}
    return sorted(bodies - listed)


def _slots(start_ns: int, end_ns: int, step: int) -> range:
    return range(start_ns // step, -(-end_ns // step))


def _polls(slots: range, step: int, answered: set, good: set, failures: list[int]) -> dict:
    """answered：收到过任何响应的时段；good：其中内容可用的时段。没有响应的时段再分出尝试过但失败的，其余是没有运行。"""
    failed = {t // step for t in failures}
    return {
        "slots": len(slots), "answered": len(answered), "usable": len(good),
        "unanswered_from_ns": [s * step for s in slots if s not in answered],
        "failed_from_ns": [s * step for s in slots if s not in answered and s in failed], "unusable_from_ns": [s * step for s in slots if s in answered and s not in good],
    }  # fmt: skip


def _batches(batches, config: WeatherConfig, environment: str, start_ns: int, end_ns: int) -> list[dict]:
    """按初始化时刻归入报告时段。齐套可能晚于报告结束，因此另标截至报告结束是否可见。"""
    if not config.hours:
        return []
    forward, planned = {key: b for key, b in batches if b.visibility_tier == "V1"}, {key for key, _ in batches}
    out = []
    for run in gfs.runs(start_ns, end_ns):
        key = (environment, "noaa_gfs", "gfs_0p25", gfs.horizon(config.hours, config.fields), run)
        b = forward.get(key)
        if b is None:
            status = "not_forward" if key in planned else "absent"
        else:
            status = "blocked" if b.blocked else "usable" if b.usable else "incomplete"
        available = b.available_at_ns if b else None
        out.append({"batch": list(key), "status": status, "available_at_ns": available, "available_by_end": available is not None and available < end_ns, "missing": list(b.missing) if b else None})
    return out


def _observations(texts: dict, failures: list[int], station: str, config: WeatherConfig, start_ns: int, end_ns: int) -> dict:
    """三件事分开计：answered 收到过响应，timely 其中时间合格且未超龄，with_temperature 其中确有温度。

    同一观测时间的内容变化（补值或修订）是新版本，原样重复不是。温度从实际收到合法值起才可见，修订不改写此前的版本。
    """
    step, oldest = config.observation_interval_s * 10**9, config.observation_max_age_s * 10**9
    slots, answered, timely, warm, seen = _slots(start_ns, end_ns, step), set(), set(), set(), {}
    counts = dict.fromkeys(("new", "revised", "duplicate", "stale", "future", "invalid"), 0)
    for r in texts.get(weather.STATION_PATH.format(station), []):
        received = r["received_at_ns"]
        o = weather.observation(r["raw"], station, received)
        stale, kind = o.problem is None and received - o.observed_at_ns > oldest, o.problem
        if o.problem is None:
            entry = seen.setdefault(o.observed_at_ns, {"observed_at_ns": o.observed_at_ns, "first_received_at_ns": received, "temperature_available_at_ns": None, "versions": []})
            versions = entry["versions"]
            kind = "new" if not versions else "duplicate" if versions[-1]["version"] == o.version else "revised"
            if kind != "duplicate":
                versions.append({"version": o.version, "received_at_ns": received, "raw_ref": r["raw_ref"], "temperature_c": o.temperature_c})
            if o.temperature_c is not None and entry["temperature_available_at_ns"] is None:
                entry["temperature_available_at_ns"] = received
        if received < start_ns:
            continue
        slot = received // step
        answered.add(slot)
        counts["stale" if stale else kind] += 1
        if o.problem is None and not stale:
            timely.add(slot)
            if o.temperature_c is not None:
                warm.add(slot)
    received = [{**e, "versions": inside} for _, e in sorted(seen.items()) if (inside := [v for v in e["versions"] if v["received_at_ns"] >= start_ns])]
    polls = _polls(slots, step, answered, timely, failures)
    return {
        "station": station, "slots": polls["slots"], "answered": polls["answered"], "timely": polls["usable"], "with_temperature": len(warm),
        "unanswered_from_ns": polls["unanswered_from_ns"], "failed_from_ns": polls["failed_from_ns"], "untimely_from_ns": polls["unusable_from_ns"],
        "without_temperature_from_ns": [s * step for s in slots if s in timely and s not in warm], "responses": counts, "observations": received,
    }  # fmt: skip


def _climate(texts: dict, failures: list[int], location: str, config: WeatherConfig, start_ns: int, end_ns: int) -> dict:
    """列表与正文分开：轮询失败、列表成功但没有产品、已列出但正文缺失，是三种不同情形。

    日报是外部证据，不是结算标签。
    """
    step, lookback = config.climate_interval_s * 10**9, int(config.climate_lookback_h * HOUR)
    slots, answered, good, empty, products = _slots(start_ns, end_ns, step), set(), set(), 0, {}
    for r in texts.get(weather.LISTING_PATH.format(location), []):
        received = r["received_at_ns"]
        items = weather.listing(r["raw"])
        listed = weather.recent(items or [], received, lookback)
        for product, issued in listed:
            products.setdefault(product, {"issued_at_ns": issued, "first_listed_at_ns": received, "last_listed_at_ns": received})["last_listed_at_ns"] = received
        if received >= start_ns:
            answered.add(received // step)
            if items is not None:
                good.add(received // step)
                empty += not listed
    out = []
    for product, p in sorted(products.items(), key=lambda x: (x[1]["issued_at_ns"], x[0])):
        if p["last_listed_at_ns"] < start_ns:
            continue
        verdicts = [(weather.product_problem(r["raw"], product, p["issued_at_ns"], r["received_at_ns"]), r["received_at_ns"]) for r in texts.get(weather.PRODUCT_PATH.format(product), [])]
        first = next((t for why, t in verdicts if why is None), None)
        status = "received" if first is not None else "invalid" if verdicts else "missing"
        out.append({"product": product, "issued_at_ns": p["issued_at_ns"], "first_listed_at_ns": p["first_listed_at_ns"], "first_received_at_ns": first, "status": status, "rejected": sum(why is not None for why, _ in verdicts)})
    return {"location": location, **_polls(slots, step, answered, good, failures), "empty_listings": empty, "products": out}
