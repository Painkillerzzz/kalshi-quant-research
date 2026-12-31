"""天气事实表：预报、观测与日报各按收到时刻可见。报文与正文全部合成。"""

import json
import random
from decimal import Decimal

import helpers
import pytest
from test_grib import NO_MAP, build, message, s1, s3, s4, sec, simple

from kqr.core.canonical import sha256, utc_ns
from kqr.external import gfs, weather
from kqr.external.capture import ObjectClient, capture_batch, capture_text
from kqr.external.facts import STATIONS, WeatherFacts
from kqr.ingest.segments import SegmentReader, SegmentStore

RUN, HOURS, TMP = "2030010106", [0, 3], [("TMP", "2 m above ground")]
HORIZON = gfs.horizon(HOURS, TMP)
SPOT = {"KTST": (Decimal("44.9"), Decimal("-89"))}  # 45° 网格上最近格点为北纬 45、东经 270
MIN = 60 * 10**9


def at(hhmm, day="01"):
    return utc_ns(f"2030-01-{day}T{hhmm}:00Z")


def grib(hour, x=10, when=(2030, 1, 1, 6, 0, 0), section4=None):
    """全场同值：(2500.125 + x) / 10。"""
    return build(simple([x] * 40), product=section4 or s4(hour), head=s1(when))


SIZE = len(grib(0))


def plan(run=RUN, hours=HOURS, model="gfs_0p25", fields=TMP):
    p = gfs.plan("synthetic", run, hours, fields, {h: _index(run, h, fields) for h in hours})
    return p if model == "gfs_0p25" else type(p)(p.environment, p.source, model, p.horizon, p.run_id, p.inputs)


def _index(run, h, fields):
    when = "anl" if h == 0 else f"{h} hour fcst"
    names = [*fields, ("END", "x")]
    return "".join(f"{i + 1}:{i * SIZE}:d={run}:{v}:{lev}:{when}:\n" for i, (v, lev) in enumerate(names))


class Tape:
    """直接构造已封记录，便于逐条控制收到时刻。"""

    def __init__(self):
        self.rows, self.blobs = [], {}

    def add(self, **rec):
        n = len(self.rows)
        self.rows.append({**rec, "environment": "synthetic", "ingest_seq": n, "raw_ref": f"t:{n}"})
        return self.rows[-1]

    def plan(self, p):
        return self.add(kind="batch_plan", plan_id=p.plan_id, plan=p.as_dict())

    def object(self, p, name, data, t, mode="forward", etag='"v1"'):
        item = next(i for i in p.inputs if i.name.startswith(name))
        sha = sha256(data)
        self.blobs[sha] = data
        lo, hi = item.byte_range
        fwd = mode == "forward"
        return self.add(kind="external_object", source=p.source, plan_id=p.plan_id, **item.as_dict(), retrieval_mode=mode, blob_sha256=sha, size_bytes=hi - lo + 1,
                        declared_size_bytes=hi - lo + 1, served_range=[lo, hi], object_size_bytes=10**6, format_ok=True, last_modified_ns=None, object_version=None, etag=etag,
                        received_at_ns=t if fwd else None, backfilled_at_ns=None if fwd else t, processed_at_ns=t)  # fmt: skip

    def text(self, path, body, t):
        raw = body if isinstance(body, str) else json.dumps(body)
        return self.add(kind="external_text", source="nws", path=path, retrieval_mode="forward", received_at_ns=t, backfilled_at_ns=None, raw=raw, raw_sha256=sha256(raw))

    def observe(self, t, observed, value, station="KTST", **extra):
        temperature = {"unitCode": "wmoUnit:degC", "value": value}
        return self.text(weather.STATION_PATH.format(station), {"properties": {"timestamp": observed, "station": f"https://x/stations/{station}", "temperature": temperature, **extra}}, t)

    def facts(self, **kw):
        return facts(self.rows, self.blobs, **kw)


def facts(rows, blobs, **kw):
    return WeatherFacts(rows, blobs.__getitem__, SPOT, **{"horizon": HORIZON, **kw})


def runs(f, t, **kw):
    return [(a.value.run_id, [v.value_raw for v in a.value.values]) for _, a in f.forecasts_as_of("synthetic", "KTST", t, **kw)]


def temperatures(f, t, start="00:00", end="23:00"):
    return [(o, a.value.temperature_c) for o, a in f.observations_as_of("synthetic", "KTST", at(start), at(end), t)]


def full(tape, p=None, t="08:03", x=10, when=(2030, 1, 1, 6, 0, 0), **kw):
    p = p or plan()
    tape.plan(p)
    for h in HOURS:
        tape.object(p, f"f{h:03}", grib(h, x, when), at(t), **kw)
    return p


# ---- 预报 ----


def test_d4_run_is_visible_only_once_received():
    tape = Tape()
    full(tape)
    f = tape.facts()
    assert runs(f, at("08:02")) == []  # 06 时初始化、08 时发布都不算可见
    ((init, a),) = f.forecasts_as_of("synthetic", "KTST", at("08:03"))
    assert init == at("06:00") and (a.available_at_ns, a.tier, a.evidence_id) == (at("08:03"), "V1", "t:2")
    assert (a.value.station, a.value.model, a.value.run_id, a.value.grid_point) == ("KTST", "gfs_0p25", RUN, ("45", "270"))
    assert [(v.valid_time_ns, v.value_raw, v.unit) for v in a.value.values] == [(at("06:00"), "251.0125", "K"), (at("09:00"), "251.0125", "K")]


def test_replacement_after_completion_never_rewrites_the_signal():
    tape = Tape()
    p = full(tape)
    before = tape.facts().forecasts_as_of("synthetic", "KTST", at("23:00"))
    tape.object(p, "f000", grib(0, 99), at("09:00"), etag='"v2"')
    f = tape.facts()
    assert f.forecasts_as_of("synthetic", "KTST", at("23:00")) == before
    assert [(x["reason"], x["evidence"]) for x in f.audit] == [("changed_later", ("t:3",))]


def test_missing_input_leaves_the_batch_unusable_and_audited():
    tape = Tape()
    p = plan()
    tape.plan(p)
    tape.object(p, "f000", grib(0), at("08:03"))
    f = tape.facts()
    assert runs(f, at("23:00")) == [] and [(x["reason"], x["detail"]) for x in f.audit] == [("incomplete", "f003:TMP:2 m above ground")]


def test_replacement_before_completion_blocks_the_batch():
    tape = Tape()
    p = plan()
    tape.plan(p)
    tape.object(p, "f000", grib(0), at("08:00"))
    tape.object(p, "f000", grib(0, 11), at("08:01"), etag='"v2"')
    tape.object(p, "f003", grib(3), at("08:02"))
    f = tape.facts()
    assert runs(f, at("23:00")) == [] and f.audit[0]["reason"] == "replaced_before_complete"


def test_each_answer_holds_one_run_and_the_late_older_run_stays_separate():
    tape = Tape()
    new, old = plan("2030010112"), plan(RUN)
    tape.plan(new)
    for h in HOURS:
        tape.object(new, f"f{h:03}", grib(h, 20, (2030, 1, 1, 12, 0, 0)), at("15:00"))
    full(tape, old, "15:30")
    f = tape.facts()
    assert runs(f, at("15:00")) == [("2030010112", ["252.0125"] * 2)]
    assert runs(f, at("15:30")) == [(RUN, ["251.0125"] * 2), ("2030010112", ["252.0125"] * 2)]
    assert runs(f, at("15:30"), since_ns=at("12:00")) == [("2030010112", ["252.0125"] * 2)]


def test_backfill_is_never_visible_but_listed_for_audit():
    tape = Tape()
    full(tape, t="08:03", mode="backfill")
    f = tape.facts()
    assert runs(f, at("23:00", "31")) == []
    (u,) = f.unproven_forecasts("synthetic", "KTST")
    assert (u.tier, u.available_at_ns, u.value.run_id) == ("V3", None, RUN)


@pytest.mark.parametrize("bad", [
    grib(0, when=(2030, 1, 1, 0, 0, 0)), grib(3), grib(0, section4=s4(0, level=(103, 0, 10))), grib(0, section4=s4(0, level=(1, 0, 2))), b"GRIB", grib(0)[:-1],
], ids=["run", "hour", "10 m", "surface", "junk", "cut"])  # fmt: skip
def test_a_message_that_is_not_what_the_plan_says_quarantines_the_whole_run(bad):
    tape = Tape()
    p = plan()
    tape.plan(p)
    tape.object(p, "f000", bad, at("08:03"))
    tape.object(p, "f003", grib(3), at("08:03"))
    f = tape.facts()
    assert runs(f, at("23:00")) == [] and [x["reason"] for x in f.audit] == ["unexpected_content"]


@pytest.mark.parametrize("size", [5, 19])
def test_a_consistent_but_short_section_only_loses_its_own_run(size):
    packed, tape = simple([10] * 40), Tape()
    bad = message(s1(), s3(), s4(0), sec(5, packed[0][5:size]), NO_MAP, packed[1])
    full(tape, plan("2030010100"), "02:00", when=(2030, 1, 1, 0, 0, 0))
    earlier = [tape.facts().forecasts_as_of("synthetic", "KTST", at(t)) for t in ("01:59", "02:00", "08:02")]
    p = plan()
    tape.plan(p)
    tape.object(p, "f000", bad, at("08:03"))
    tape.object(p, "f003", grib(3), at("08:03"))
    full(tape, plan("2030010112"), "14:00", when=(2030, 1, 1, 12, 0, 0))
    f = tape.facts()
    assert [(x["reason"], x["subject"][-1]) for x in f.audit] == [("unexpected_content", p.batch[-1])]
    assert [r for r, _ in runs(f, at("14:00"))] == ["2030010100", "2030010112"]
    assert [f.forecasts_as_of("synthetic", "KTST", at(t)) for t in ("01:59", "02:00", "08:02")] == earlier and earlier[1]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, 1.0, "1", (1,)], ids=repr)
@pytest.mark.parametrize("known", ["空表", "只有未来", "已可见"])
def test_range_ends_must_be_integer_nanoseconds_whatever_the_table_holds(bad, known):
    tape = Tape()
    if known != "空表":
        full(tape)
        tape.observe(at("08:03"), "2030-01-01T05:51:00Z", 5)
    f, now = tape.facts(), at("09:00" if known == "已可见" else "01:00")
    for call in (
        lambda: f.forecasts_as_of("synthetic", "KTST", now, since_ns=bad),
        lambda: f.observations_as_of("synthetic", "KTST", bad, now, now),
        lambda: f.observations_as_of("synthetic", "KTST", 0, bad, now),
        lambda: f.observations_as_of("synthetic", "KTST", 0, now, bad),
    ):
        with pytest.raises(ValueError, match="整数纳秒"):
            call()


def test_observation_range_ends_are_required():
    with pytest.raises(ValueError, match="整数纳秒"):
        Tape().facts().observations_as_of("synthetic", "KTST", None, None, at("09:00"))


def test_other_products_are_not_mixed_in_nor_treated_as_conflicts():
    tape = Tape()
    full(tape)
    full(tape, plan(model="gfs_other"), "08:10", 50)
    other = plan(hours=[0])
    tape.plan(other)
    tape.object(other, "f000", grib(0, 70), at("08:20"))
    f = tape.facts()
    assert runs(f, at("23:00")) == [(RUN, ["251.0125"] * 2)]
    assert [x["reason"] for x in f.audit] == ["other_product"] * 2
    assert runs(tape.facts(horizon=other.horizon), at("23:00")) == [(RUN, ["257.0125"])]


def test_only_temperature_inputs_are_read_and_a_horizon_without_them_is_refused():
    fields = [*TMP, ("RH", "2 m above ground")]
    tape, p = Tape(), plan(hours=[0], fields=fields)
    tape.plan(p)
    tape.object(p, "f000:TMP", grib(0), at("08:03"))
    tape.object(p, "f000:RH", b"other", at("08:04"))
    ((_, a),) = tape.facts(horizon=p.horizon).forecasts_as_of("synthetic", "KTST", at("08:04"))
    assert len(a.value.values) == 1 and a.available_at_ns == at("08:04")
    with pytest.raises(ValueError):
        tape.facts(horizon=gfs.horizon([0], fields[1:]))


# ---- 观测 ----


def test_temperature_appears_later_and_revisions_do_not_rewrite_the_past():
    tape, seen = Tape(), "2030-01-01T05:51:00+00:00"
    tape.observe(at("05:56"), seen, None)
    tape.observe(at("06:01"), seen, 5)
    tape.observe(at("06:06"), seen, 5)  # 原样重复
    tape.observe(at("06:11"), seen, 6)
    tape.observe(at("06:16"), seen, 5)  # 改回旧值也是一次修订
    f, slot = tape.facts(), at("05:51")
    assert temperatures(f, at("05:55")) == []
    assert [temperatures(f, at(t)) for t in ("05:56", "06:01", "06:06", "06:11", "06:16")] == [[(slot, x)] for x in (None, "5", "5", "6", "5")]
    ((_, a),) = f.observations_as_of("synthetic", "KTST", slot, slot + 1, at("06:10"))
    assert (a.available_at_ns, a.evidence_id) == (at("06:01"), "t:1")
    assert temperatures(f, at("07:00"), "05:52") == [] == temperatures(f, at("07:00"), "00:00", "05:51")


def test_unusable_observations_are_audited_not_returned():
    tape = Tape()
    tape.text(weather.STATION_PATH.format("KTST"), "oops", at("06:00"))
    tape.observe(at("06:00"), "2030-01-01T09:00:00Z", 5)
    tape.observe(at("06:00"), "2030-01-01T05:51:00Z", 5, station="KOTH")
    f = tape.facts()
    assert temperatures(f, at("23:00")) == [] and [x["reason"] for x in f.audit] == ["invalid", "future"]


# ---- 日报 ----

P1, P2 = "0" * 36, "1" * 36


def product(name, issued, text):
    return {"id": name, "issuanceTime": issued, "productText": text}


def test_climate_reports_need_both_listing_and_body():
    tape, issued = Tape(), "2030-01-01T06:20:00+00:00"
    listing = {"@graph": [{"id": P1, "issuanceTime": issued}, {"id": P2, "issuanceTime": issued}]}
    tape.text(weather.PRODUCT_PATH.format(P1), product(P1, issued, "MAX 50"), at("06:30"))
    tape.text(weather.LISTING_PATH.format("TST"), listing, at("06:40"))
    tape.text(weather.PRODUCT_PATH.format(P2), product(P2, issued, "MAX 51"), at("06:50"))
    tape.text(weather.PRODUCT_PATH.format(P2), product(P2, issued, " "), at("06:55"))
    tape.text(weather.PRODUCT_PATH.format("2" * 36), product("2" * 36, issued, "x"), at("06:56"))
    f = tape.facts()
    show = lambda t: [(i, a.value.product_id, a.value.text) for i, a in f.climate_as_of("synthetic", "TST", at(t))]  # noqa: E731
    assert show("06:39") == [] and show("06:40") == [(at("06:20"), P1, "MAX 50")]
    assert show("06:50") == [(at("06:20"), P1, "MAX 50"), (at("06:20"), P2, "MAX 51")] == show("23:00")  # 同时签发的两份各自保留
    assert [x["reason"] for x in f.audit] == ["empty", "unlisted"]


@pytest.mark.parametrize("where, issued", [("OTH", "2030-01-01T06:20:00+00:00"), ("TST", "2030-01-01T05:20:00+00:00")], ids=["另一地点", "另一签发时刻"])
@pytest.mark.parametrize("before_body", [False, True], ids=["正文之后", "正文之前"])
def test_a_product_listed_twice_with_different_details_is_a_traceable_conflict(where, issued, before_body):
    tape, first = Tape(), "2030-01-01T06:20:00+00:00"
    show = lambda f, t, loc="TST": [(i, a.reason or a.value.text) for i, a in f.climate_as_of("synthetic", loc, at(t))]  # noqa: E731
    tape.text(weather.LISTING_PATH.format("TST"), {"@graph": [{"id": P1, "issuanceTime": first}]}, at("06:30"))
    tape.text(weather.PRODUCT_PATH.format(P1), product(P1, first, "MAX 50"), at("06:40"))
    past = show(tape.facts(), "06:59")
    again = tape.text(weather.LISTING_PATH.format(where), {"@graph": [{"id": P1, "issuanceTime": issued}]}, at("06:35" if before_body else "07:00"))
    tape.text(weather.LISTING_PATH.format("TST"), {"@graph": [{"id": P1, "issuanceTime": first}]}, at("07:30"))
    tape.text(weather.PRODUCT_PATH.format(P1), product(P1, first, "MAX 51"), at("08:00"))
    f = tape.facts()
    assert past == [(at("06:20"), "MAX 50")] and (before_body or show(f, "06:59") == past)
    assert show(f, "06:59" if before_body else "07:00") == show(f, "23:00") == [(at("06:20"), "conflict")]  # 之后的修订也不能解除
    assert show(f, "23:00", "OTH") == []
    (_, a), = f.climate_as_of("synthetic", "TST", at("23:00"))
    assert again["raw_ref"] in (a.evidence_id, *a.related_evidence)
    assert [(x["subject"], x["reason"], x["evidence"]) for x in f.audit] == [(P1, "listing_conflict", ("t:0", again["raw_ref"]))]


# ---- 不变量 ----


def test_the_future_never_changes_the_past_and_input_order_is_irrelevant():
    rng, tape = random.Random(3), Tape()
    for run in ("2030010100", RUN, "2030010112"):
        when = (2030, 1, 1, int(run[8:]), 0, 0)
        p, t0 = plan(run), gfs.run_ns(run) + 120 * MIN
        tape.plan(p)
        for h in HOURS * 2:
            tape.object(p, f"f{h:03}", grib(h, rng.choice((10, 10, 11)), when), t0 + rng.randrange(60) * MIN, mode=rng.choice(("forward",) * 4 + ("backfill",)))
    for t in sorted(rng.randrange(5, 1380) for _ in range(120)):
        hour = rng.randrange(max(1, t // 60 - 1), t // 60 + 2)
        tape.observe(at("00:00") + t * MIN, f"2030-01-01T{min(hour, 23):02}:00:00Z", rng.choice((None, 1, 2)))
    issued = "2030-01-01T06:20:00+00:00"
    tape.text(weather.LISTING_PATH.format("TST"), {"@graph": [{"id": P1, "issuanceTime": issued}]}, at("07:00"))
    for t in ("06:30", "09:00", "10:00"):
        tape.text(weather.PRODUCT_PATH.format(P1), product(P1, issued, t), at(t))

    def view(f, t):
        return f.forecasts_as_of("synthetic", "KTST", t), f.observations_as_of("synthetic", "KTST", 0, at("23:59"), t), f.climate_as_of("synthetic", "TST", t)

    whole, mixed = tape.facts(), facts(rng.sample(tape.rows, len(tape.rows)), tape.blobs)
    assert whole.audit == mixed.audit
    seen = 0
    for t in range(at("00:00"), at("23:59"), 47 * MIN):
        past = [r for r in tape.rows if (r.get("received_at_ns") or r.get("backfilled_at_ns") or 0) <= t]
        some = past + [r for r in tape.rows if r not in past and rng.random() < 0.5]
        assert view(facts(past, tape.blobs), t) == view(facts(some, tape.blobs), t) == view(whole, t) == view(mixed, t)
        seen += len(view(whole, t)[0])
    assert seen  # 确有预报参与比较


def test_from_capture_to_query(tmp_path, monkeypatch):
    """经真实的采集与封段路径走一遍。"""
    monkeypatch.setattr(helpers, "encode_body", lambda b: b.encode("latin1") if isinstance(b, str) else json.dumps(b).encode())
    p, path = plan(hours=[0]), weather.STATION_PATH.format("KTST")
    body = {"properties": {"timestamp": "2030-01-01T07:51:00Z", "station": "x/KTST", "temperature": {"unitCode": "wmoUnit:degC", "value": 5}}}

    def respond(asked, q, n):
        return (200, {}, body) if asked == path else (206, {"Content-Range": f"bytes 0-{SIZE - 1}/{9 * SIZE}"}, grib(0).decode("latin1"))

    with helpers.http_server(respond) as (port, _), SegmentStore(tmp_path, environment="synthetic") as s:
        capture_batch(s, ObjectClient("noaa_gfs", port, clock=lambda: at("08:03")), p, retrieval_mode="forward")
        capture_text(s, ObjectClient("nws", port, clock=lambda: at("08:03")), path)
    with SegmentStore(tmp_path, environment="synthetic") as s:
        f = WeatherFacts(SegmentReader(tmp_path).records(), s.blob, SPOT, horizon=p.horizon)
    assert temperatures(f, at("08:03")) == [(at("07:51"), "5")] and temperatures(f, at("08:02")) == []
    assert runs(f, at("08:03")) == [(RUN, ["251.0125"])] and runs(f, at("08:02")) == [] and f.audit == ()


def test_default_stations_are_the_recorded_ones():
    assert set(STATIONS) == {"KNYC", "KMDW"}
