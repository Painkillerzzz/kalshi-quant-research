import json

import pytest
from helpers import http_server

from kqr.external.batches import BatchPlan, Input, assess
from kqr.external.capture import ObjectClient, capture_batch, capture_text, grib2_ok, register_plan
from kqr.ingest.rest import RequestFailed, RequestRefused
from kqr.ingest.segments import SegmentStore

A, B = "/run/a.grib2", "/run/b.grib2"


def grib(body=b""):
    return b"GRIB\x00\x00\x00\x02" + (20 + len(body)).to_bytes(8, "big") + body + b"7777"


OK, CUT = grib(b"data"), grib(b"data")[:-6]


def plan(environment="synthetic", source="noaa_gfs", b=B, run="R1", **kw):
    return BatchPlan(environment, source, "synthetic-nwp", "f000-f001", run, (Input("A", A, "grib2"), Input("B", b, "grib2", **kw)))


class Clock:
    now = 100

    def __call__(self):
        self.now += 1
        return self.now


class Site:
    """可在两次采集之间改变内容的合成对象站点。"""

    def __init__(self, root):
        self.root, self.clock, self.bodies, self.meta = root, Clock(), {}, {}

    def respond(self, path, q, n):
        if path not in self.bodies:
            return 404, {}, {}
        return 200, {"Last-Modified": "Tue, 01 Jan 2030 08:00:00 GMT", **self.meta.get(path, {})}, self.bodies[path].decode("latin1")

    def capture(self, mode="forward", p=None):
        with http_server(self.respond) as (port, _), SegmentStore(self.root, environment="synthetic") as s:
            capture_batch(s, ObjectClient("noaa_gfs", port, clock=self.clock), p or plan(), retrieval_mode=mode)
        return self.rows()

    def rows(self):
        with SegmentStore(self.root, environment="synthetic") as s:
            return list(s.records())


@pytest.fixture
def site(tmp_path, monkeypatch):
    import helpers

    # 夹具正文是二进制，按 latin1 传输
    monkeypatch.setattr(helpers, "encode_body", lambda b: b.encode("latin1") if isinstance(b, str) else json.dumps(b).encode())
    return Site(tmp_path)


def judge(rows, p=None):
    got = assess(rows, (p or plan()).batch)
    assert got == assess(rows[::-1], (p or plan()).batch)  # 正反序一致
    return got


@pytest.mark.parametrize("rounds", [
    [{A: OK}], [{A: OK}, {A: OK}], [{A: OK, B: CUT}], [{A: OK, B: b""}], [{A: OK, B: b"GRIB....7777"}],
])  # fmt: skip
def test_g1_02_incomplete_batches_are_never_usable(site, rounds):
    for site.bodies in rounds:
        rows = site.capture()
    (b,) = judge(rows)
    assert not b.usable and b.missing == ("B",) and b.complete_at_ns is None


def test_g1_02_usable_only_after_last_file_is_received_and_processed(site):
    site.bodies = {A: OK, B: CUT}
    site.capture()
    site.bodies = {A: OK, B: OK}  # 与 A 内容相同的合法独立对象也可用
    rows = site.capture()
    (b,) = judge(rows)
    last = rows[-1]
    assert last["name"] == "B" and b.complete_at_ns == last["received_at_ns"] < b.available_at_ns == last["processed_at_ns"]
    assert last["path"] == B and last["last_modified_ns"] == 1893484800 * 10**9


@pytest.mark.parametrize("meta", [{}, {"ETag": "v2"}])
def test_g1_02_replacement_before_completion_blocks_the_batch(site, meta):
    site.meta = {A: {"ETag": "v1"}} if meta else {}
    site.bodies = {A: OK}
    site.capture()
    site.meta = {A: meta}
    site.bodies = {A: OK if meta else grib(b"new"), B: OK}  # 内容变，或仅对象标识变
    (b,) = judge(site.capture())
    assert not b.usable and b.blocked == "replaced_before_complete" and b.missing == ()


def test_g1_02_replacement_in_the_completing_round_blocks_even_when_seen_truncated(site):
    site.meta = {A: {"ETag": "v1"}}
    site.bodies = {A: OK}
    site.capture()
    site.meta, site.bodies = {A: {"ETag": "v2"}}, {A: CUT, B: OK}
    assert judge(site.capture())[0].blocked


def test_g1_02_revision_after_completion_does_not_rewrite(site):
    site.bodies = {A: OK, B: OK}
    (first,) = judge(site.capture())
    site.bodies = {A: grib(b"new"), B: OK}
    (b,) = judge(site.capture())
    assert b.usable and (b.available_at_ns, b.inputs) == (first.available_at_ns, first.inputs)
    assert [c["name"] for c in b.changed_later] == ["A"]


def test_g1_02_same_object_cannot_stand_for_two_inputs():
    with pytest.raises(ValueError):
        plan(b=A)
    BatchPlan("synthetic", "noaa_gfs", "m", "h", "r", (Input("A", A, "grib2", (0, 9)), Input("B", A, "grib2", (10, 19))))  # 同文件不同范围合法


@pytest.mark.parametrize("change,why", [
    ({"path": A}, "wrong_object"), ({"byte_range": [0, 5]}, "wrong_object"), ({"source": "nws"}, "wrong_source"),
    ({"environment": "prod"}, "wrong_environment"), ({"ingest_seq": -1}, "before_plan"),
])  # fmt: skip
def test_g1_02_mislabelled_evidence_is_rejected(site, change, why):
    site.bodies = {A: OK, B: OK}
    rows = [{**r, **change} if r.get("name") == "B" else r for r in site.capture()]
    (b,) = judge(rows)
    assert not b.usable and b.missing == ("B",) and [w for w, _ in b.rejected] == [why]


def test_g1_02_capture_refuses_wrong_source_environment_or_changed_plan(site, tmp_path):
    with SegmentStore(tmp_path, environment="synthetic") as s:
        for client, p in ((ObjectClient("nws", 1), plan()), (ObjectClient("noaa_gfs", 1), plan("prod")), (ObjectClient("noaa_gfs"), plan())):
            with pytest.raises(ValueError):
                capture_batch(s, client, p, retrieval_mode="forward")
        register_plan(s, plan())
        register_plan(s, plan())
        with pytest.raises(ValueError):
            register_plan(s, plan(b="/run/c.grib2"))
        assert [r["plan_id"] for r in s.records()] == [plan().plan_id]


def test_g1_02_plan_is_required_and_verified(site):
    site.bodies = {A: OK, B: OK}
    rows = site.capture()
    assert judge([r for r in rows if r["kind"] != "batch_plan"]) == []
    forged = [{**r, "plan": {**r["plan"], "run_id": "R2"}} if r["kind"] == "batch_plan" else r for r in rows]
    with pytest.raises(ValueError):
        assess(forged, plan(run="R2").batch)


def test_g1_01_same_bytes_forward_then_backfill(site, tmp_path):
    site.bodies = {A: OK, B: grib(b"other")}
    (v1,) = judge(site.capture())
    site.capture("backfill")
    for _ in range(2):  # 重启重放
        rows = [r for r in site.rows() if r["kind"] == "external_object"]
        assert len(list((tmp_path / "blobs").iterdir())) == 2
        assert len(rows) == 4 == len({(r["recorder_instance_id"], r["ingest_seq"]) for r in rows})
        got = judge(site.rows())
        assert [b.visibility_tier for b in got] == ["V1", "V3"]
        assert got[0] == v1 and not got[1].usable
        assert len({tuple(i["blob_sha256"] for i in b.inputs) for b in got}) == 1  # 同一业务事实


def test_byte_range_must_be_honoured(tmp_path):
    good = {"Content-Range": "bytes 10-19/100"}
    for status, headers, ok in ((206, good, True), (200, {}, False), (206, {"Content-Range": "bytes 0-9/100"}, False)):
        with http_server(lambda *a, r=(status, headers, "0123456789"): r) as (port, seen):
            c = ObjectClient("noaa_gfs", port)
            if ok:
                assert c.fetch("/x", (10, 19))["declared_size_bytes"] == 10 and seen[0][3]["Range"] == "bytes=10-19"
            else:
                with pytest.raises(RequestFailed):
                    c.fetch("/x", (10, 19))


def test_grib2_framing():
    assert grib2_ok(OK) and grib2_ok(OK + grib(b"second"))
    for bad in (b"", CUT, OK + b"x", OK[1:], OK.replace(b"\x02", b"\x01", 1), b"GRIB....7777", OK + CUT):
        assert not grib2_ok(bad)


def test_a7_cli_keeps_issue_and_receive_times(tmp_path):
    body = {"issuanceTime": "2030-01-02T06:30:00+00:00", "productText": "SYNTHETIC"}
    with http_server(lambda *a: (200, {}, body)) as (port, _), SegmentStore(tmp_path, environment="synthetic") as s:
        r = capture_text(s, ObjectClient("nws", port, clock=Clock()), "/products/SYN", "issuanceTime")
    assert r["issued_at"] == body["issuanceTime"] and r["received_at_ns"] == 101 and json.loads(r["raw"]) == body


def test_external_redirect_and_hosts():
    with pytest.raises(RequestRefused):
        ObjectClient("elsewhere")
    with http_server(lambda *a: (200, {}, {})) as (other, reached):
        with http_server(lambda *a: (302, {"Location": f"http://127.0.0.1:{other}/"}, {})) as (port, _), pytest.raises(RequestRefused):
            ObjectClient("nws", port).fetch("/x")
    assert reached == []
