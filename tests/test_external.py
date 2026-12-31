import json

import pytest
from helpers import http_server

from kqr.external.batches import RequiredSet, assess
from kqr.external.capture import ObjectClient, capture_batch, capture_text
from kqr.ingest.rest import RequestRefused
from kqr.ingest.segments import SegmentStore

NEED = RequiredSet("noaa_gfs", "synthetic-nwp", "f000-f001", ("A", "B"))
PATHS = {"A": "/run/a.grib2", "B": "/run/b.grib2"}
OK = b"GRIB....7777"


class Clock:
    now = 100

    def __call__(self):
        self.now += 1
        return self.now


def capture(root, bodies, mode="forward", clock=None, rounds=1):
    """bodies: 路径 -> 正文或 (声明长度, 正文)；缺项返回 404。"""

    def respond(path, q, n):
        if path not in bodies:
            return 404, {}, {}
        return 200, {"Last-Modified": "Tue, 01 Jan 2030 08:00:00 GMT", "x-amz-version-id": "v1"}, bodies[path].decode("latin1")

    clock = clock or Clock()
    with http_server(respond) as (port, _), SegmentStore(root, environment="synthetic") as s:
        for _ in range(rounds):
            capture_batch(s, ObjectClient("noaa_gfs", port, clock=clock), NEED, "R1", PATHS, retrieval_mode=mode)
        s.seal()
        return list(s.records())


@pytest.mark.parametrize("bodies,rounds", [
    ({PATHS["A"]: OK}, 1),  # 仅 A
    ({PATHS["A"]: OK}, 2),  # A 收到两次
    ({PATHS["A"]: OK, PATHS["B"]: b"GRIB..."}, 1),  # B 残缺
    ({PATHS["A"]: OK, PATHS["B"]: b""}, 1),
])
def test_g1_02_incomplete_batches_are_never_usable(tmp_path, bodies, rounds):
    (b,) = assess(NEED, "R1", capture(tmp_path, bodies, rounds=rounds))
    assert not b.usable and b.missing == ("B",) and b.complete_at_ns is None


def test_g1_02_usable_only_after_last_file_is_received_and_processed(tmp_path):
    clock = Clock()
    capture(tmp_path, {PATHS["A"]: OK, PATHS["B"]: b"GRIB..."}, clock=clock)
    rows = capture(tmp_path, {PATHS["A"]: OK, PATHS["B"]: OK}, clock=clock)
    (b,) = assess(NEED, "R1", rows)
    last = rows[-1]
    assert last["name"] == "B" and b.complete_at_ns == last["received_at_ns"] < b.available_at_ns == last["processed_at_ns"]
    assert last["object_version"] == "v1" and last["last_modified_ns"] == 1893484800 * 10**9
    assert assess(NEED, "R1", rows[::-1]) == [b]


def test_declared_length_mismatch_is_incomplete():
    base = {"kind": "external_object", "run_id": "R1", "required_set_id": NEED.required_set_id, "retrieval_mode": "forward", "recorder_instance_id": "r",
            "received_at_ns": 1, "processed_at_ns": 2, "format_ok": True, "blob_sha256": "x", "size_bytes": 5}  # fmt: skip
    rows = [{**base, "name": "A", "declared_size_bytes": 5, "ingest_seq": 0}, {**base, "name": "B", "declared_size_bytes": 9, "ingest_seq": 1}]
    assert assess(NEED, "R1", rows)[0].missing == ("B",)


def test_g1_01_same_bytes_forward_then_backfill(tmp_path):
    clock, bodies = Clock(), {PATHS["A"]: OK, PATHS["B"]: OK + b"7777"}
    v1 = assess(NEED, "R1", capture(tmp_path, bodies, clock=clock))[0]
    capture(tmp_path, bodies, mode="backfill", clock=clock)
    for _ in range(2):  # 重启重放
        with SegmentStore(tmp_path, environment="synthetic") as s:
            rows = list(s.records())
            assert len(list((tmp_path / "blobs").iterdir())) == 2 and s.blob(rows[0]["blob_sha256"]) == OK
        assert len(rows) == 4 == len({(r["recorder_instance_id"], r["ingest_seq"]) for r in rows})
        for order in (rows, rows[::-1]):
            got = assess(NEED, "R1", order)
            assert [b.visibility_tier for b in got] == ["V1", "V3"]
            assert got[0] == v1 and got[1].available_at_ns is None
            assert len({(b.run_id, tuple(i["blob_sha256"] for i in b.inputs)) for b in got}) == 1  # 同一业务事实


def test_changed_content_is_flagged_not_mixed(tmp_path):
    clock = Clock()
    capture(tmp_path, {PATHS["A"]: OK, PATHS["B"]: OK}, clock=clock)
    (b,) = assess(NEED, "R1", capture(tmp_path, {PATHS["A"]: b"GRIBnew.7777", PATHS["B"]: OK}, clock=clock))
    assert [c["name"] for c in b.changed_later] == ["A"] and b.usable and b.inputs[0]["blob_sha256"] != b.changed_later[0]["blob_sha256"]


def test_required_set_is_fixed_before_capture(tmp_path):
    with pytest.raises(ValueError):
        RequiredSet("s", "m", "h", ())
    with SegmentStore(tmp_path, environment="synthetic") as s, pytest.raises(ValueError):
        capture_batch(s, ObjectClient("noaa_gfs", 1), NEED, "R1", {"A": "/a"}, retrieval_mode="forward")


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
