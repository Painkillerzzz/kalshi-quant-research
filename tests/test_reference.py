"""参考数据留存：费率公告、系列页、事件页与合约条款。服务端为本机模拟。"""

import json

import pytest
from helpers import http_server

from kqr.core.canonical import sha256
from kqr.ingest.evidence import verify_evidence
from kqr.ingest.reference import TermsClient, capture_reference, main
from kqr.ingest.rest import Endpoint, ReadClient, RequestRefused
from kqr.ingest.segments import SegmentReader, SegmentStore, StoreFailed

PDF = "%PDF-1.7 synthetic"
URL = "https://assets.kalshi.com/contract_terms/SYN.pdf"


def site(broken=(), terms=URL, pdf=(200, {}, PDF), pages=2):
    def respond(path, q, n):
        if path in broken:
            return broken[path] if isinstance(broken, dict) else (404, {}, {})
        if path.startswith("/contract_terms/"):
            return pdf
        if path == "/series/fee_changes":
            return 200, {}, {"series_fee_change_arr": []}
        if path == "/events/fee_changes":
            at = int(q.get("cursor", "p0")[1:])
            row = {"id": f"c{at}", "event_ticker": f"SYNA-E{at}", "series_ticker": "SYNA", "fee_type_override": None, "fee_multiplier_override": 2, "scheduled_ts": "2030-01-01T00:00:00Z"}
            return 200, {}, {"event_fee_changes": [row], "cursor": f"p{at + 1}" if at + 1 < pages else ""}
        if path == "/events":
            return 200, {}, {"events": [{"event_ticker": q["series_ticker"] + "-E0", "series_ticker": q["series_ticker"]}], "cursor": ""}
        return 200, {}, {"series": {"ticker": path.split("/")[-1], "fee_type": "quadratic", "fee_multiplier": 1, "contract_terms_url": terms}}

    return respond


def run(root, port, series=("SYNA", "SYNB")):
    with SegmentStore(root, environment="synthetic") as store:
        failed = capture_reference(store, ReadClient(Endpoint("synthetic", port), sleep=lambda s: None), TermsClient(port), list(series))
    return failed, list(verify_evidence(root).reader.records())


def test_everything_needed_is_kept_and_can_be_verified(tmp_path):
    with http_server(site()) as (port, seen):
        failed, rows = run(tmp_path, port)
    assert failed == []
    assert [r["path"] for r in rows if r["kind"] == "rest_page"] == ["/series/fee_changes", "/events/fee_changes", "/events/fee_changes", "/series/SYNA", "/events", "/series/SYNB", "/events"]
    (t,) = [r for r in rows if r["kind"] == "contract_terms"]  # 两个系列共用同一份条款，一轮只取一次
    assert (t["url"], t["blob_sha256"], t["size_bytes"], t["source"], t["environment"]) == (URL, sha256(PDF), len(PDF), "kalshi_terms", "synthetic") and t["received_at_ns"] > 0
    assert (tmp_path / "blobs" / t["blob_sha256"]).read_bytes() == PDF.encode()
    assert {q.get("min_close_ts", "0") != "0" for _, p, q, _ in seen if p.endswith("/events")} == {True}


def test_one_failure_is_recorded_and_the_rest_continues(tmp_path):
    with http_server(site(broken=("/series/SYNA", "/events/fee_changes"))) as (port, _):
        failed, rows = run(tmp_path, port)
    assert failed == ["event_fee_changes", "series:SYNA"]
    assert [(r["job"], r["event"]) for r in rows if r["kind"] == "schedule_event"] == [("reference:event_fee_changes", "failed"), ("reference:series:SYNA", "failed")]
    assert {"/series/SYNB", "/series/fee_changes"} <= {r.get("path") for r in rows} and any(r["kind"] == "contract_terms" for r in rows)


@pytest.mark.parametrize("pdf", [(301, {"Location": "http://127.0.0.1:1/x"}, ""), (404, {}, ""), (200, {}, "<html>"), (500, {}, "")])
def test_unusable_terms_are_not_kept(tmp_path, pdf):
    with http_server(site(pdf=pdf)) as (port, seen):
        failed, rows = run(tmp_path, port, ["SYNA"])
    assert failed == [f"terms:{URL}"] and not [r for r in rows if r["kind"] == "contract_terms"] and len([p for _, p, *_ in seen if "contract_terms" in p]) == 1


@pytest.mark.parametrize("url", ["http://assets.kalshi.com/contract_terms/a.pdf", "https://assets.kalshi.com.evil.example/a.pdf", "https://assets.kalshi.com:444/a.pdf", "https://u" + "@assets.kalshi.com/a.pdf",
                                 "https://assets.kalshi.com/../a.pdf", "https://assets.kalshi.com/a.pdf?x=1", "https://assets.kalshi.com//a.pdf", None, 5, ["x"]])  # fmt: skip
def test_only_the_terms_host_is_contacted(tmp_path, url):
    with http_server(site(terms=url)) as (port, seen):
        failed, _ = run(tmp_path, port, ["SYNA"])
        with pytest.raises(RequestRefused):
            TermsClient(port).fetch(url)
    assert len(failed) == 1 and not [p for _, p, *_ in seen if p.endswith(".pdf")]


def test_oversize_and_truncated_terms_are_refused(tmp_path):
    from kqr.ingest.rest import RequestFailed

    with http_server(site()) as (port, _), pytest.raises(RequestFailed):
        TermsClient(port, max_bytes=5).fetch(URL)


def test_disk_failure_stops(tmp_path):
    def fault(point):
        if point == "before_fsync":
            raise OSError("disk full")

    with http_server(site()) as (port, _):
        store = SegmentStore(tmp_path, environment="synthetic", fault=fault)
        with pytest.raises(StoreFailed):
            capture_reference(store, ReadClient(Endpoint("synthetic", port)), TermsClient(port), ["SYNA"])
        store.close()


def test_command_line_repeats_and_reports(tmp_path, capsys):
    args = ["--environment", "synthetic", "--data-dir", str(tmp_path), "--series", "SYNA", "--interval-s", "60"]
    with http_server(site()) as (port, _):
        naps = []
        assert main([*args, "--loopback-port", str(port)], sleep=naps.append, rounds=2) == 0
        assert len(naps) == 1 and 0 <= naps[0] <= 60
    assert sum(r["kind"] == "contract_terms" for r in SegmentReader(tmp_path).records()) == 2
    assert json.loads(next((tmp_path / "sealed").glob("*.jsonl")).read_text().splitlines()[0])["config"]["reference"] == {"series": ["SYNA"], "interval_s": 60}
    with pytest.raises(SystemExit):
        main([*args[:-1], "5", "--loopback-port", "1"])
