"""天气定时采集。时钟、休眠与服务端全部模拟。"""

import json
import subprocess
import sys

import pytest
from helpers import HERE, http_server

from kqr.build import build, main
from kqr.core.canonical import utc_ns
from kqr.external import gfs, weather
from kqr.external.capture import ObjectClient
from kqr.external.schedule import WeatherConfig, WeatherSchedule, forever
from kqr.ingest.segments import SegmentReader, SegmentStore, StoreFailed

RUN = "2030010106"
INIT = utc_ns("2030-01-01T06:00:00Z")
MIN = 60 * 10**9
TMP = [("TMP", "2 m above ground")]


def grib(n=30, fill=b"x"):
    return b"GRIB\0\0\0\x02" + n.to_bytes(8, "big") + fill * (n - 20) + b"7777"


def index(run=RUN, hour=0, names=("PRMSL:mean sea level", "TMP:2 m above ground", "RH:2 m above ground")):
    when = "anl" if hour == 0 else f"{hour} hour fcst"
    return "".join(f"{i + 1}:{30 * i}:d={run}:{n}:{when}:\n" for i, n in enumerate(names))


def degrees(value, unit="wmoUnit:degC"):
    return {"unitCode": unit, "value": value, "qualityControl": "V"}


def report_body(name, issued, text="MAX 50"):
    return {"id": name, "issuanceTime": issued, "productText": text}


class Sky:
    """公开天气源。published 为已发布的 GFS 时效；broken 为返回 500 的路径。"""

    def __init__(self):
        self.published, self.broken, self.products, self.log = set(), set(), {}, []
        self.bodies = {}  # 路径 → 替换的正文；None 表示 404
        self.observed = "2030-01-01T05:51:00+00:00"
        self.temperature = degrees(5)
        self.object = grib() * 3
        self.index = index

    def respond(self, path, q, n):
        self.log.append(path)
        if path in self.broken:
            return 503, {}, ""
        if path in self.bodies:
            return (404, {}, "") if self.bodies[path] is None else (200, {}, self.bodies[path])
        if path.startswith("/gfs."):
            hour = int(path.removesuffix(".idx")[-3:])
            if hour not in self.published:
                return 404, {}, ""
            run = path.split("/")[1][4:] + path.split("/")[2]
            if path.endswith(".idx"):
                return 200, {}, self.index(run, hour)
            return 206, {"ETag": '"v1"', "Content-Range": f"bytes 30-59/{len(self.object)}"}, self.object[30:60].decode("latin-1")
        if path.startswith("/stations/"):
            return 200, {}, {"properties": {"timestamp": self.observed, "station": f"https://x/stations/{path.split('/')[2]}", "temperature": self.temperature}}
        if path.startswith("/products/types/"):
            return 200, {}, {"@graph": [{"id": k, "issuanceTime": t} for k, t in self.products.items()]}
        name = path.split("/")[-1]
        return 200, {}, report_body(name, self.products[name])


@pytest.fixture
def sky():
    s = Sky()
    with http_server(s.respond) as (port, _):
        s.port, s.now = port, INIT
        yield s


def schedule(store, sky, **kw):
    clock = lambda: sky.now  # noqa: E731
    clients = {n: ObjectClient(n, sky.port, clock=clock) for n in ("noaa_gfs", "nws")}
    return WeatherSchedule(store, clients, WeatherConfig(**kw), clock)


def rows(root, kind):
    return [r for r in SegmentReader(root).records() if r["kind"] == kind]


def view(root, raw, start, end):
    """raw 为采集所用的配置（JSON 形式）。"""
    return build(root, {"start_ns": start, "end_ns": end, "markets": {}, "weather": {"environment": "synthetic", "config": raw}})["external"]


# ---- 索引 ----


def test_runs_and_paths():
    assert gfs.runs(INIT, INIT + 1) == [RUN] and gfs.runs(INIT + 1, INIT + 6 * 60 * MIN) == []
    assert gfs.runs(INIT - 1, INIT + 24 * 60 * MIN) == [RUN, "2030010112", "2030010118", "2030010200"]
    assert gfs.data_path(RUN, 3) == "/gfs.20300101/06/atmos/gfs.t06z.pgrb2.0p25.f003"


def test_select_takes_exactly_one_message():
    assert gfs.select(index(), RUN, 0, *TMP[0]) == (30, 59)
    twin = index(names=("TMP:2 m above ground", "UGRD:10 m above ground", "RH:x")).replace("2:30:", "2.1:0:")  # 同一报文的子报文
    for text, run, hour, field in (
        ("", RUN, 0, TMP[0]), ("garbage\n", RUN, 0, TMP[0]), (index(), "2030010112", 0, TMP[0]), (index(), RUN, 3, TMP[0]),
        (index(), RUN, 0, ("RH", "2 m above ground")), (index(), RUN, 0, ("X", "y")), (index() + index(), RUN, 0, TMP[0]), (twin, RUN, 0, TMP[0]),
    ):  # fmt: skip
        with pytest.raises(gfs.IndexInvalid):
            gfs.select(text, run, hour, *field)


# ---- 批次 ----


def test_batch_waits_for_publication_then_completes_once(tmp_path, sky):
    with SegmentStore(tmp_path, environment="synthetic") as s:
        w = schedule(s, sky, hours=(0, 3), first_try_h=3, give_up_h=5)
        w.tick()
        assert sky.log == []  # 未到时间不请求
        sky.now = INIT + 190 * MIN
        sky.published = {0}
        w.tick()
        assert [p[-8:] for p in sky.log] == ["f003.idx"]  # 末个时效未发布，不问其余
        sky.published, sky.now = {0, 3}, INIT + 220 * MIN
        w.tick()
        done = len(sky.log)
        sky.now += 10 * MIN
        w.tick()
        assert len(sky.log) == done
    (p,) = rows(tmp_path, "batch_plan")
    objects = rows(tmp_path, "external_object")
    assert all(p["ingest_seq"] < o["ingest_seq"] and o["retrieval_mode"] == "forward" for o in objects) and len(objects) == 2
    (b,) = view(tmp_path, {"hours": [0, 3], "first_try_h": 3, "give_up_h": 5}, INIT, INIT + 1)["batches"]
    assert b["status"] == "usable" and b["available_at_ns"] == INIT + 220 * MIN  # 可见时间是实际收到时刻
    assert not b["available_by_end"]
    assert view(tmp_path, {"hours": [0, 3]}, INIT, b["available_at_ns"] + 1)["batches"][0]["available_by_end"]


def test_batch_resumes_after_failure_and_restart(tmp_path, sky):
    sky.published, sky.now = {0, 3}, INIT + 220 * MIN
    sky.broken = {gfs.data_path(RUN, 3)}
    kw = {"hours": (0, 3), "give_up_h": 5}
    with SegmentStore(tmp_path, environment="synthetic") as s:
        schedule(s, sky, **kw).tick()
    assert view(tmp_path, kw, INIT, INIT + 1)["batches"][0]["status"] == "incomplete"
    sky.broken, sky.log[:] = set(), []
    sky.now += 5 * MIN
    with SegmentStore(tmp_path, environment="synthetic") as s:
        schedule(s, sky, **kw).tick()
    assert sky.log == [gfs.data_path(RUN, 3)]  # 只补缺的，索引与清单都不重来
    b = view(tmp_path, kw, INIT, INIT + 1)["batches"][0]
    assert b["status"] == "usable" and b["available_at_ns"] == sky.now and len(rows(tmp_path, "batch_plan")) == 1
    assert [e["event"] for e in rows(tmp_path, "schedule_event") if e["job"].endswith(RUN)] == ["failed"]


def test_batch_gives_up_and_absent_runs_are_listed(tmp_path, sky):
    with SegmentStore(tmp_path, environment="synthetic") as s:
        w = schedule(s, sky, hours=(0,), give_up_h=5)
        for h in (4, 6, 7):
            sky.now = INIT + h * 60 * MIN
            w.tick()
    events = [e["job"][-10:] for e in rows(tmp_path, "schedule_event") if e["event"] == "expired"]
    assert events.count(RUN) == 1
    assert [b["status"] for b in view(tmp_path, {"hours": [0]}, INIT, INIT + 1)["batches"]] == ["absent"]


def test_truncated_object_is_retried(tmp_path, sky):
    sky.published, sky.now, good = {0}, INIT + 220 * MIN, sky.object
    sky.object = grib() + b"BAD!" + grib()[4:] + grib()
    with SegmentStore(tmp_path, environment="synthetic") as s:
        w = schedule(s, sky, hours=(0,), give_up_h=5)
        w.tick()
        sky.object = good
        w.tick()
        w.tick()
    assert [o["format_ok"] for o in rows(tmp_path, "external_object")] == [False, True]


def test_bad_index_rejects_the_run_without_stopping_others(tmp_path, sky):
    sky.published, sky.now = {0}, INIT + 220 * MIN
    sky.index = lambda run, hour: index("1999010100", hour)
    with SegmentStore(tmp_path, environment="synthetic") as s:
        w = schedule(s, sky, hours=(0,), give_up_h=5, stations=("KNYC",))
        w.tick()
        w.tick()
    assert [e["event"] for e in rows(tmp_path, "schedule_event") if e["job"].endswith(RUN)] == ["rejected"]
    assert len(rows(tmp_path, "external_text")) == 2 and not rows(tmp_path, "batch_plan")  # 索引原文与观测都已留存


# ---- 观测与日报 ----


OBS = "/stations/KNYC/observations/latest"


def polls(root, sky, minutes, kw, act=lambda m: None):
    for m in minutes:
        sky.now = INIT + m * MIN
        act(m)
        with SegmentStore(root, environment="synthetic") as s:  # 每次都是重启
            schedule(s, sky, **kw).tick()


def test_observation_slots_and_downtime(tmp_path, sky):
    kw = {"stations": ["KNYC"]}
    polls(tmp_path, sky, (0, 1, 5, 6, 20), kw)
    (o,) = view(tmp_path, kw, INIT, INIT + 25 * MIN)["observations"]
    assert (o["slots"], o["answered"], o["timely"], o["with_temperature"]) == (5, 3, 3, 3) and o["unanswered_from_ns"] == [INIT + 10 * MIN, INIT + 15 * MIN]
    # 三次轮询收到同一份观测：只有一份新观测，保留首见时间
    assert o["responses"] == {"new": 1, "revised": 0, "duplicate": 2, "stale": 0, "future": 0, "invalid": 0}
    (x,) = o["observations"]
    assert (x["observed_at_ns"], x["first_received_at_ns"], x["temperature_available_at_ns"], len(x["versions"])) == (INIT - 9 * MIN, INIT, INIT, 1)
    later = view(tmp_path, kw, INIT + 5 * MIN, INIT + 25 * MIN)["observations"][0]
    assert later["responses"]["new"] == 0 and later["observations"] == []  # 首见在时段之前


def test_g1_20_stale_and_future_observations_do_not_count_as_usable(tmp_path, sky):
    kw = {"stations": ["KNYC"], "observation_max_age_s": 1800}

    def act(m):
        sky.observed = {0: "2030-01-01T05:51:00Z", 5: "2030-01-01T10:00:00Z", 10: "2030-01-01T06:11:00Z", 60: "2030-01-01T06:11:00Z"}[m]

    polls(tmp_path, sky, (0, 5, 10, 60), kw, act)
    (o,) = view(tmp_path, kw, INIT, INIT + 65 * MIN)["observations"]
    assert o["responses"] == {"new": 2, "revised": 0, "duplicate": 0, "stale": 1, "future": 1, "invalid": 0}  # 超前 1 分钟在容差内
    assert o["answered"] == 4 and o["timely"] == 2 and o["untimely_from_ns"] == [INIT + 5 * MIN, INIT + 60 * MIN]


@pytest.mark.parametrize("body", ["", "[]", "{}", {"properties": {"timestamp": None}}, {"properties": {"timestamp": "2030-01-01T05:51:00Z", "station": "https://x/stations/KORD"}}])
def test_g1_20_bad_observation_is_kept_and_retried_within_the_slot(tmp_path, sky, body):
    kw = {"stations": ["KNYC"]}
    sky.bodies = {OBS: body}
    polls(tmp_path, sky, (0, 1), kw, lambda m: sky.bodies.clear() if m else None)
    assert [r.get("problem") for r in rows(tmp_path, "external_text")] == ["invalid", None]
    (o,) = view(tmp_path, kw, INIT, INIT + 5 * MIN)["observations"]
    assert o["responses"]["invalid"] == 1 and o["timely"] == 1


def test_g1_20_temperature_becomes_available_only_when_received(tmp_path, sky):
    """同一观测时间：缺字段 → null → 数值 → 修订 → 原样重复。"""
    kw = {"stations": ["KNYC"]}
    steps = {0: None, 5: degrees(None), 10: degrees(5), 15: degrees(5.6), 20: degrees(5.6)}
    polls(tmp_path, sky, steps, kw, lambda m: setattr(sky, "temperature", steps[m]))
    (o,) = view(tmp_path, kw, INIT, INIT + 25 * MIN)["observations"]
    assert (o["answered"], o["timely"], o["with_temperature"]) == (5, 5, 3) and o["without_temperature_from_ns"] == [INIT, INIT + 5 * MIN]
    assert o["responses"] == {"new": 1, "revised": 3, "duplicate": 1, "stale": 0, "future": 0, "invalid": 0}
    (x,) = o["observations"]
    assert x["first_received_at_ns"] == INIT and x["temperature_available_at_ns"] == INIT + 10 * MIN
    assert [(v["temperature_c"], (v["received_at_ns"] - INIT) // MIN) for v in x["versions"]] == [(None, 0), (None, 5), ("5", 10), ("5.6", 15)]
    (early,) = view(tmp_path, kw, INIT, INIT + 10 * MIN)["observations"]
    assert early["with_temperature"] == 0 and early["observations"][0]["temperature_available_at_ns"] is None  # 之后的补值不回填
    (late,) = view(tmp_path, kw, INIT + 15 * MIN, INIT + 25 * MIN)["observations"]
    assert [v["temperature_c"] for v in late["observations"][0]["versions"]] == ["5.6"] and late["observations"][0]["temperature_available_at_ns"] == INIT + 10 * MIN


@pytest.mark.parametrize("first,then", [("5", 5), (5, "5"), ({"number": "5"}, 5), (5, {"number": "5"}), (["number", 5], 5), (True, "True")])
def test_g1_25_type_correction_is_a_new_version(tmp_path, sky, first, then):
    """文本与数值字面相同，或与内部的类型标记同形，只有数值是温度；更正之后再原样重复一次。"""
    kw, steps = {"stations": ["KNYC"]}, {0: first, 5: then, 10: then}
    polls(tmp_path, sky, steps, kw, lambda m: setattr(sky, "temperature", degrees(steps[m])))
    (o,) = view(tmp_path, kw, INIT, INIT + 15 * MIN)["observations"]
    assert o["responses"] == {"new": 1, "revised": 1, "duplicate": 1, "stale": 0, "future": 0, "invalid": 0}
    texts = [r["raw_ref"] for r in rows(tmp_path, "external_text")]
    (x,) = o["observations"]
    assert [(v["temperature_c"], v["raw_ref"]) for v in x["versions"]] == [("5" if v == 5 and not isinstance(v, str) else None, ref) for v, ref in zip((first, then), texts)]
    assert x["temperature_available_at_ns"] == (INIT + (5 * MIN if then == 5 else 0) if 5 in (first, then) else None) and o["with_temperature"] == sum(v == 5 and type(v) is int for v in (first, then, then))
    (early,) = view(tmp_path, kw, INIT, INIT + 5 * MIN)["observations"]
    (late,) = view(tmp_path, kw, INIT + 5 * MIN, INIT + 15 * MIN)["observations"]
    assert early["observations"][0]["versions"] + late["observations"][0]["versions"] == x["versions"]
    assert early["with_temperature"] + late["with_temperature"] == o["with_temperature"]


@pytest.mark.parametrize("field", [None, {}, 5, degrees("5"), degrees(True), degrees(999), degrees(41, "wmoUnit:degF")])
def test_g1_20_unusable_temperature_is_not_guessed(field):
    raw = json.dumps({"properties": {"timestamp": "2030-01-01T05:51:00Z", "station": "https://x/stations/KNYC", "temperature": field}})
    o = weather.observation(raw, "KNYC", INIT)
    assert o.problem is None and o.temperature_c is None


@pytest.mark.parametrize("graph", [{}, "", None, 0])
def test_g1_20_only_an_array_can_be_an_empty_listing(tmp_path, sky, graph):
    sky.products, sky.bodies = {A: "2030-01-01T05:00:00+00:00"}, {LIST: {"@graph": graph}}
    polls(tmp_path, sky, (0,), CLI)
    c = climate(tmp_path)
    assert (c["answered"], c["usable"], c["empty_listings"]) == (1, 0, 0)
    polls(tmp_path, sky, (1,), CLI, lambda m: sky.bodies.clear())  # 同一时段内重试并恢复
    c = climate(tmp_path)
    assert c["usable"] == 1 and [p["status"] for p in c["products"]] == ["received"]


def test_g1_22_directory_from_an_earlier_version(tmp_path, sky, capsys):
    """旧版：没有列表，签发时间错误的正文已占用旧索引。"""
    old = json.dumps(report_body(A, "x"))
    with SegmentStore(tmp_path / "d", environment="synthetic") as s:
        s.append({"kind": "external_text", "source": "nws", "path": f"/products/{A}", "retrieval_mode": "forward", "issued_at": "x", "received_at_ns": INIT, "backfilled_at_ns": None, "raw": old, "index": [f"nws_product:{A}", f"/products/{A}"]})
    e = view(tmp_path / "d", CLI, INIT, INIT + 60 * MIN)
    assert e["unlisted_products"] == [A] and e["climate"][0]["products"] == []
    (tmp_path / "w.json").write_text(json.dumps(CLI))
    (tmp_path / "plan.json").write_text(json.dumps({"start_ns": INIT, "end_ns": INIT + 60 * MIN, "markets": {}}))
    assert main(["--data-dir", str(tmp_path / "d"), "--plan", str(tmp_path / "plan.json"), "--out", str(tmp_path / "o"), "--weather-config", str(tmp_path / "w.json"), "--environment", "synthetic"]) == 0
    assert "覆盖未知" in capsys.readouterr().err
    sky.products = {A: "2030-01-01T05:00:00+00:00"}
    polls(tmp_path / "d", sky, (16,), CLI)
    e = view(tmp_path / "d", CLI, INIT, INIT + 60 * MIN)
    (p,) = e["climate"][0]["products"]
    assert e["unlisted_products"] == [] and (p["status"], p["first_received_at_ns"], p["rejected"]) == ("received", INIT + 16 * MIN, 1)
    assert rows(tmp_path / "d", "external_text")[0]["raw"] == old


@pytest.mark.parametrize("start,end,failed", [(0, 2, []), (0, 4, []), (0, 5, [0]), (4, 5, [0]), (4.5, 5, [])])
def test_g1_23_failures_count_only_inside_the_window(tmp_path, sky, start, end, failed):
    """五分钟一轮，唯一一次失败在第 4 分钟；窗口与时段不对齐。"""
    sky.broken = {OBS}
    polls(tmp_path, sky, (4,), {"stations": ["KNYC"]})
    (o,) = view(tmp_path, {"stations": ["KNYC"]}, INIT + int(start * MIN), INIT + end * MIN)["observations"]
    assert o["failed_from_ns"] == [INIT + m * MIN for m in failed] and o["unanswered_from_ns"] == [INIT]


def test_failed_observation_is_retried_within_its_slot(tmp_path, sky):
    sky.broken = {OBS}
    polls(tmp_path, sky, (0, 1), {"stations": ["KNYC", "KORD"]}, lambda m: sky.broken.clear() if m else None)
    assert sorted(r["path"].split("/")[2] for r in rows(tmp_path, "external_text")) == ["KNYC", "KORD"]


A, B, OLD = (c * 8 + "-0000-0000-0000-000000000000" for c in "abc")
CLI = {"climate_locations": ["NYC"]}
LIST = "/products/types/CLI/locations/NYC"


def products(root):
    return [r for r in rows(root, "external_text") if r["path"] != LIST]


def climate(root, end=60, start=0):
    return view(root, CLI, INIT + start * MIN, INIT + end * MIN)["climate"][0]


def test_climate_reports_are_kept_once_and_corrections_too(tmp_path, sky):
    sky.products = {A: "2030-01-01T05:00:00+00:00", OLD: "2029-12-01T00:00:00+00:00"}
    polls(tmp_path, sky, (0, 16, 32), CLI, lambda m: sky.products.update({B: "2030-01-01T06:10:00+00:00"}) if m == 16 else None)
    assert [r["path"].split("/")[-1] for r in products(tmp_path)] == [A, B]
    c = climate(tmp_path)
    assert [(p["product"], p["status"], p["first_received_at_ns"]) for p in c["products"]] == [(A, "received", INIT), (B, "received", INIT + 16 * MIN)]
    assert (c["slots"], c["answered"], c["usable"]) == (4, 3, 3)


@pytest.mark.parametrize("bad", [
    "{}", "", report_body(B, "2030-01-01T05:00:00Z"), report_body(A, "2030-01-01T04:00:00Z"), report_body(A, "x"), report_body(A, "2030-01-01T05:00:00Z", " "), None,
])  # fmt: skip
def test_g1_20_bad_report_does_not_claim_its_number(tmp_path, sky, bad):
    """坏正文或 404 留证，同一时段内重启后重试；恢复后补齐。另一份不受影响。"""
    sky.products = {A: "2030-01-01T05:00:00+00:00", B: "2030-01-01T05:30:00+00:00"}
    sky.bodies = {f"/products/{A}": bad}
    polls(tmp_path, sky, (0,), CLI)
    c = climate(tmp_path)
    assert [p["status"] for p in c["products"]] == ["missing" if bad is None else "invalid", "received"]
    assert any(e["event"] == "product_unavailable" and A in e["reason"] for e in rows(tmp_path, "schedule_event"))
    polls(tmp_path, sky, (1, 2, 16), CLI, lambda m: sky.bodies.clear())
    (a, b) = climate(tmp_path)["products"]
    assert a["status"] == "received" and a["first_received_at_ns"] == INIT + MIN and a["rejected"] == (bad is not None)
    assert sum(r["path"].endswith(A) and "problem" not in r for r in products(tmp_path)) == 1


def test_g1_20_kinds_of_absence_are_distinguishable(tmp_path, sky):
    with SegmentStore(tmp_path / "off", environment="synthetic"):
        pass
    p = {"start_ns": INIT, "end_ns": INIT + 60 * MIN, "markets": {}}
    assert build(tmp_path / "off", p)["external"] == {"configured": False}
    off = climate(tmp_path / "off")
    assert (off["slots"], off["answered"], off["products"]) == (4, 0, [])  # 要求了，但整段停机
    polls(tmp_path / "none", sky, (0,), CLI)
    none = climate(tmp_path / "none")
    assert (none["usable"], none["empty_listings"], none["products"]) == (1, 1, [])  # 列表成功，暂无产品
    sky.broken = {LIST}
    polls(tmp_path / "down", sky, (0,), CLI)
    down = climate(tmp_path / "down")
    assert down["answered"] == 0 and down["failed_from_ns"] == [INIT] and off["failed_from_ns"] == []  # 试过但失败，与没有运行不同
    sky.broken = set()
    sky.bodies = {LIST: "{}"}
    polls(tmp_path / "bad", sky, (0,), CLI)
    bad = climate(tmp_path / "bad")
    assert (bad["answered"], bad["usable"], bad["empty_listings"]) == (1, 0, 0)  # 列表响应不可用


def test_g1_20_report_command_takes_the_capture_config(tmp_path, sky):
    (tmp_path / "w.json").write_text(json.dumps(CLI))
    (tmp_path / "plan.json").write_text(json.dumps({"start_ns": INIT, "end_ns": INIT + 60 * MIN, "markets": {}}))
    with SegmentStore(tmp_path / "d", environment="synthetic"):
        pass
    base = ["--data-dir", str(tmp_path / "d"), "--plan", str(tmp_path / "plan.json")]
    assert main([*base, "--out", str(tmp_path / "1"), "--weather-config", str(tmp_path / "w.json"), "--environment", "synthetic"]) == 0
    out = json.loads((tmp_path / "1").read_text())["external"]
    assert out["configured"] and out["config"] == CLI and out["climate"][0]["location"] == "NYC"
    with pytest.raises(SystemExit):
        main([*base, "--out", str(tmp_path / "2"), "--weather-config", str(tmp_path / "w.json")])


# ---- 配置、入口、停采 ----


@pytest.mark.parametrize("bad", [
    {}, {"hours": [0], "typo": 1}, {"hours": [385]}, {"hours": [0, 0]}, {"stations": ["../x"]}, {"stations": ["KNYC"], "observation_interval_s": 1},
    {"hours": [0], "fields": []}, {"hours": [0], "first_try_h": 9, "give_up_h": 8},
])  # fmt: skip
def test_bad_config_is_refused(bad):
    with pytest.raises(ValueError):
        WeatherConfig.from_dict(bad)


def test_disk_failure_stops_everything(tmp_path, sky, monkeypatch):
    s = SegmentStore(tmp_path, environment="synthetic")
    monkeypatch.setattr(s, "append", lambda rec: (_ for _ in ()).throw(StoreFailed("满")))
    with pytest.raises(StoreFailed):
        forever(schedule(s, sky, stations=("KNYC",)), sleep=lambda x: None, ticks=3)
    s.close()


def test_command_runs_once(tmp_path, sky):
    sky.observed = "2020-01-01T00:00:00Z"  # 命令使用真实时钟
    (tmp_path / "w.json").write_text(json.dumps({"stations": ["KNYC"], "climate_locations": ["NYC"]}))
    cmd = [sys.executable, "-B", "-m", "kqr.external", "--environment", "synthetic", "--loopback-port", str(sky.port), "--config", str(tmp_path / "w.json"), "--data-dir", str(tmp_path / "d"), "--once"]
    r = subprocess.run(cmd, env={"PYTHONPATH": str(HERE.parent / "src")}, capture_output=True, text=True, timeout=20)
    assert r.returncode == 0, r.stderr
    assert len(rows(tmp_path / "d", "external_text")) == 2 and "failed" not in str(rows(tmp_path / "d", "schedule_event"))


def test_example_config_is_valid():
    assert WeatherConfig.from_dict(json.loads((HERE.parent / "examples" / "weather.json").read_text())).stations == ("KNYC",)
