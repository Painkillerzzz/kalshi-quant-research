"""天气定时采集。时钟、休眠与服务端全部模拟。"""

import json
import subprocess
import sys

import pytest
from helpers import HERE, http_server

from kqr.build import build
from kqr.core.canonical import utc_ns
from kqr.external import gfs
from kqr.external.capture import ObjectClient
from kqr.external.schedule import WeatherConfig, WeatherSchedule, expected, forever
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


class Sky:
    """公开天气源。published 为已发布的 GFS 时效；broken 为返回 500 的路径。"""

    def __init__(self):
        self.published, self.broken, self.products, self.log = set(), set(), {}, []
        self.object = grib() * 3
        self.index = index

    def respond(self, path, q, n):
        self.log.append(path)
        if path in self.broken:
            return 503, {}, ""
        if path.startswith("/gfs."):
            hour = int(path.removesuffix(".idx")[-3:])
            if hour not in self.published:
                return 404, {}, ""
            run = path.split("/")[1][4:] + path.split("/")[2]
            if path.endswith(".idx"):
                return 200, {}, self.index(run, hour)
            return 206, {"ETag": '"v1"', "Content-Range": f"bytes 30-59/{len(self.object)}"}, self.object[30:60].decode("latin-1")
        if path.startswith("/stations/"):
            return 200, {}, {"properties": {"timestamp": "2030-01-01T10:00:00+00:00"}}
        if path.startswith("/products/types/"):
            return 200, {}, {"@graph": [{"id": k, "issuanceTime": t} for k, t in self.products.items()]}
        return 200, {}, {"id": path.split("/")[-1], "issuanceTime": "x", "productText": "MAX 50"}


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


def view(root, config, start, end):
    p = {"start_ns": start, "end_ns": end, "markets": {}, "external": expected(config, "synthetic", start, end)}
    return build(root, p)["external"]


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
    (b,) = view(tmp_path, w.config, INIT, INIT + 1)["batches"]
    assert b["status"] == "usable" and b["available_at_ns"] == INIT + 220 * MIN  # 可见时间是实际收到时刻


def test_batch_resumes_after_failure_and_restart(tmp_path, sky):
    sky.published, sky.now = {0, 3}, INIT + 220 * MIN
    sky.broken = {gfs.data_path(RUN, 3)}
    kw = {"hours": (0, 3), "give_up_h": 5}
    with SegmentStore(tmp_path, environment="synthetic") as s:
        schedule(s, sky, **kw).tick()
    assert view(tmp_path, WeatherConfig(**kw), INIT, INIT + 1)["batches"][0]["status"] == "incomplete"
    sky.broken, sky.log[:] = set(), []
    sky.now += 5 * MIN
    with SegmentStore(tmp_path, environment="synthetic") as s:
        schedule(s, sky, **kw).tick()
    assert sky.log == [gfs.data_path(RUN, 3)]  # 只补缺的，索引与清单都不重来
    b = view(tmp_path, WeatherConfig(**kw), INIT, INIT + 1)["batches"][0]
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
    assert [b["status"] for b in view(tmp_path, w.config, INIT, INIT + 1)["batches"]] == ["absent"]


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


def test_observation_slots_and_downtime(tmp_path, sky):
    kw = {"stations": ("KNYC",)}
    for minutes in (0, 1, 5, 6, 20):
        sky.now = INIT + minutes * MIN
        with SegmentStore(tmp_path, environment="synthetic") as s:  # 每次都是重启
            schedule(s, sky, **kw).tick()
    (t,) = view(tmp_path, WeatherConfig(**kw), INIT, INIT + 25 * MIN)["texts"]
    assert (t["slots"], t["covered"]) == (5, 3) and t["missing_from_ns"] == [INIT + 10 * MIN, INIT + 15 * MIN]
    assert len(rows(tmp_path, "external_text")) == 3


def test_failed_observation_is_retried_within_its_slot(tmp_path, sky):
    path = "/stations/KNYC/observations/latest"
    with SegmentStore(tmp_path, environment="synthetic") as s:
        w = schedule(s, sky, stations=("KNYC", "KORD"))
        sky.broken = {path}
        w.tick()
        sky.broken = set()
        sky.now += MIN
        w.tick()
    assert sorted(r["path"].split("/")[2] for r in rows(tmp_path, "external_text")) == ["KNYC", "KORD"]


def test_climate_reports_are_kept_once_and_corrections_too(tmp_path, sky):
    a, b, old = (f"{i}" * 8 + "-0000-0000-0000-000000000000" for i in "abc")
    sky.products = {a: "2030-01-01T05:00:00+00:00", old: "2029-12-01T00:00:00+00:00"}
    with SegmentStore(tmp_path, environment="synthetic") as s:
        w = schedule(s, sky, climate_locations=("NYC",))
        w.tick()
        sky.now += 16 * MIN
        sky.products[b] = "2030-01-01T06:10:00+00:00"
        w.tick()
        sky.now += 16 * MIN
        w.tick()
    assert [r["path"].split("/")[-1] for r in rows(tmp_path, "external_text")] == [a, b]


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
    (tmp_path / "w.json").write_text(json.dumps({"stations": ["KNYC"], "climate_locations": ["NYC"]}))
    cmd = [sys.executable, "-B", "-m", "kqr.external", "--environment", "synthetic", "--loopback-port", str(sky.port), "--config", str(tmp_path / "w.json"), "--data-dir", str(tmp_path / "d"), "--once"]
    r = subprocess.run(cmd, env={"PYTHONPATH": str(HERE.parent / "src")}, capture_output=True, text=True, timeout=20)
    assert r.returncode == 0, r.stderr
    assert len(rows(tmp_path / "d", "external_text")) == 1


def test_example_config_is_valid():
    assert WeatherConfig.from_dict(json.loads((HERE.parent / "examples" / "weather.json").read_text())).stations == ("KNYC",)
