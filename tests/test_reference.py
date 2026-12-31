"""参考数据留存：费率公告、系列页、事件页与合约条款。服务端为本机模拟。"""

import json
from http.server import BaseHTTPRequestHandler

import pytest
from helpers import http_server

from kqr.core.canonical import sha256
from kqr.ingest.evidence import verify_evidence
from kqr.ingest.reference import TermsClient, capture_reference, main, pdf_problem
from kqr.ingest.rest import Endpoint, ReadClient, RequestRefused
from kqr.ingest.segments import SegmentReader, SegmentStore, StoreFailed

HEAD = "%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>\nendobj\n"
PDF = f"{HEAD}xref\n0 2\n0000000000 65535 f \n0000000009 00000 n \ntrailer\n<< /Size 2 /Root 1 0 R >>\nstartxref\n{len(HEAD)} \n%%EOF\n"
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


def pdf(objects=("<< /Type /Catalog >>",), prev="", tail="%%EOF\n", root="1 0 R", close="\nendobj\n"):
    body, at = "%PDF-1.7\n", []
    for n, x in enumerate(objects, 1):
        at.append(len(body))
        body += f"{n} 0 obj\n{x}{close}"
    rows = "".join(f"{x:010} 00000 n \n" for x in at)
    return f"{body}xref\n0 {len(at) + 1}\n0000000000 65535 f \n{rows}trailer\n<< /Size {len(at) + 1} /Root {root}{prev} >>\nstartxref\n{len(body)}\n{tail}"


ROOT = "<< /Type /Catalog >>"
CUT = {
    "对象缺结束符": pdf(close="\n"), "对象缺主体": pdf([""]), "字典未闭合": pdf(["<< /Type /Catalog /X << >>"]), "字典未打开": pdf(["/Type /Catalog >>"]), "根对象不是目录": pdf(["<< /Type /Pages >>"]),
    "目录在字符串里": pdf(["(/Type /Catalog)"]), "目录在注释里": pdf(["<< /A 1 % /Type /Catalog\n >>"]), "目录在嵌套字典里": pdf(["<< /A << /Type /Catalog >> >>"]), "目录是别的键的值": pdf(["<< /A /Type /B /Catalog >>"]),
    "目录在数组里": pdf(["[/Type /Catalog]"]), "目录键重复": pdf(["<< /Type /Catalog /Type /Pages >>"]), "根引用在注释里": PDF.replace("/Root 1 0 R", "% /Root 1 0 R\n"),
    "根引用在嵌套字典里": PDF.replace("/Root 1 0 R", "/A << /Root 1 0 R >>"), "流长在注释里": pdf([ROOT, "<< % /Length 4\n >>\nstream\n1234\nendstream"]), "流长在嵌套字典里": pdf([ROOT, "<< /A << /Length 4 >> >>\nstream\n1234\nendstream"]),
    "嵌套过深": pdf([ROOT, "[" * 5000 + "]" * 5000]), "第二个对象缺结束符": pdf([ROOT, "<< /A 1 >>"]).replace("<< /A 1 >>\nendobj", "<< /A 1 >>\n      "), "第二个对象缺主体": pdf([ROOT, " "]),
    "主体有两个值": pdf([ROOT, "1 2"]), "未知词": pdf([ROOT, "<< /A what >>"]), "字符串未闭合": pdf([ROOT, "(a"]), "吞并下一对象": pdf([ROOT, "<< >>", "<< >>"]).replace("<< >>\nendobj", "<< >>\n      ", 1),
    "流缺结束标记": pdf([ROOT, "<< /Length 4 >>\nstream\n1234\n"]), "流长不符": pdf([ROOT, "<< /Length 9 >>\nstream\n1234\nendstream"]), "流长未给": pdf([ROOT, "<< >>\nstream\n1234\nendstream"]),
    "流长所指对象不是数字": pdf([ROOT, "<< /Length 1 0 R >>\nstream\n1234\nendstream"]),
    "偏移指向普通对象": f"{HEAD}startxref\n9\n%%EOF\n",
    "空交叉引用表": f"{HEAD}xref\n0 0\ntrailer\n<< /Size 0 /Root 1 0 R >>\nstartxref\n{len(HEAD)}\n%%EOF\n",
    "只有空闲条目": PDF.replace("00000 n", "00000 f"), "没有 xref 条目": f"{HEAD}xref\nstartxref\n{len(HEAD)}\n%%EOF\n", "没有 trailer": PDF.replace("trailer", "tr"),
    "没有 Root": PDF.replace("/Root 1 0 R", ""), "Root 不在表中": PDF.replace("/Root 1 0 R", "/Root 5 0 R"), "条目指错位置": PDF.replace("0000000009", "0000000010"),
    "条目数不足": PDF.replace("0 2\n", "0 3\n"),
    "交叉引用流缺流体": f"{HEAD}2 0 obj\n<< /Type /XRef /Size 2 /Root 1 0 R /W [1 2 1] /Length 12 >>\nendobj\nstartxref\n{len(HEAD)}\n%%EOF\n",
    "交叉引用流": f"{HEAD}2 0 obj\n<< /Type /XRef /Size 2 /Root 1 0 R /W [1 2 1] /Length 4 >>\nstream\n1234\nendstream\nendobj\nstartxref\n{len(HEAD)}\n%%EOF\n",
    "只剩文件头": "%PDF-1.7\n", "缺尾部": PDF[:-20], "少末字符": PDF[:-2], "尾部无偏移": PDF.replace("startxref", "startxxxx"), "偏移越界": PDF.replace(f"{len(HEAD)} ", "9999999 "),
    "偏移不指向交叉引用表": PDF.replace(f"{len(HEAD)} ", "3 "), "中间缺一段": PDF.replace("<< /Type /Catalog >>", ""), "尾部后有多余内容": PDF + "x", "网页": "<html>",
}  # fmt: skip


@pytest.mark.parametrize("declared", [True, False], ids=["长度自洽", "未声明长度"])
@pytest.mark.parametrize("name", CUT)
def test_incomplete_terms_are_isolated_and_reported(tmp_path, monkeypatch, name, declared):
    if not declared:
        send = BaseHTTPRequestHandler.send_header
        monkeypatch.setattr(BaseHTTPRequestHandler, "send_header", lambda h, k, v: None if k == "Content-Length" and "contract_terms" in h.path else send(h, k, v))
    with http_server(site(pdf=(200, {}, CUT[name]))) as (port, _):
        failed, rows = run(tmp_path, port)
    assert failed == [f"terms:{URL}"] and not [r for r in rows if r["kind"] == "contract_terms"]
    (bad,) = [r for r in rows if r["kind"] == "contract_terms_rejected"]
    assert (bad["url"], bad["blob_sha256"], bad["size_bytes"]) == (URL, sha256(CUT[name]), len(CUT[name].encode())) and bad["reason"]
    assert (tmp_path / "blobs" / bad["blob_sha256"]).read_bytes() == CUT[name].encode()
    assert [r["job"] for r in rows if r.get("event") == "failed"] == [f"reference:terms:{URL}"]
    assert {"/series/SYNA", "/series/SYNB", "/events"} <= {r.get("path") for r in rows}


def test_one_bad_document_does_not_stop_the_next(tmp_path):
    good = URL.replace("SYN", "SYNB")

    def respond(path, q, n):
        if path == "/series/SYNB":
            return 200, {}, {"series": {"ticker": "SYNB", "contract_terms_url": good}}
        return (200, {}, PDF[:30]) if path.endswith("/SYN.pdf") else site()(path, q, n)

    with http_server(respond) as (port, _):
        failed, rows = run(tmp_path, port)
    assert failed == [f"terms:{URL}"] and [r["url"] for r in rows if r["kind"] == "contract_terms"] == [good]


@pytest.mark.parametrize("body", [pdf(tail="%%EOF"), pdf(tail="%%EOF\r\n"), pdf(["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /T (a\\)b>>(c) << endobj) /H <4e> >>"]),
                                  pdf([ROOT, "<< /Length 4 >>\nstream\n1>>4\nendstream", "<< /Length 4 0 R >>\nstream\r\n12\n4\nendstream", "4", "[1 0 R (x)]"]),
                                  pdf(["<< /A << /Type /X >> % /Type /Y\n /Type/Catalog /S (/Type /Z) >>"])],
                         ids=["无换行", "回车换行", "两个对象", "流与间接长度", "顶层目录另有干扰"])  # fmt: skip
def test_structurally_complete_terms_are_kept_as_structure_checked_only(tmp_path, body):
    with http_server(site(pdf=(200, {}, body))) as (port, _):
        failed, rows = run(tmp_path, port)
    assert failed == [] and [(r["blob_sha256"], r["checked"]) for r in rows if r["kind"] == "contract_terms"] == [(sha256(body), "structure")]


def test_an_updated_document_is_checked_through_its_earlier_sections():
    old = pdf()
    at = len(old)
    entry = f"2 1\n{at:010} 00000 n \n"
    new = lambda prev: f"{old}2 0 obj\n<< >>\nendobj\nxref\n{entry}trailer\n<< /Size 3 /Root 1 0 R /Prev {prev} >>\nstartxref\n{at + 21}\n%%EOF\n"  # noqa: E731
    assert pdf_problem(new(len(HEAD)).encode()) is None
    assert pdf_problem(new(at + 21).encode()) and pdf_problem(new(3).encode())  # 自指或指错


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


@pytest.mark.parametrize("name", ["目录在字符串里", "目录在注释里", "目录在嵌套字典里"])
def test_a_false_catalog_is_isolated_and_the_next_document_is_still_taken(tmp_path, name):
    good = URL.replace("SYN", "SYNB")

    def respond(path, q, n):
        if path == "/series/SYNB":
            return 200, {}, {"series": {"ticker": "SYNB", "contract_terms_url": good}}
        return (200, {}, CUT[name]) if path.endswith("/SYN.pdf") else site()(path, q, n)

    with http_server(respond) as (port, _):
        failed, rows = run(tmp_path, port)
    assert failed == [f"terms:{URL}"] and [r["url"] for r in rows if r["kind"] == "contract_terms_rejected"] == [URL]
    assert [r["url"] for r in rows if r["kind"] == "contract_terms"] == [good]


def test_a_document_replaced_between_rounds_keeps_both_versions_and_their_times(tmp_path):
    one, two, served = PDF, pdf([ROOT, "<< /B 1 >>"]), []

    def respond(path, q, n):
        if path.endswith("/SYN.pdf"):
            served.append(path)
            return 200, {}, one if len(served) == 1 else two
        return site()(path, q, n)

    with http_server(respond) as (port, _):
        assert run(tmp_path, port)[0] == []
        failed, rows = run(tmp_path, port)
    kept = [r for r in rows if r["kind"] == "contract_terms"]
    assert failed == [] and [r["blob_sha256"] for r in kept] == [sha256(one), sha256(two)] and {r["url"] for r in kept} == {URL}
    assert kept[0]["received_at_ns"] < kept[1]["received_at_ns"]
    assert [(tmp_path / "blobs" / r["blob_sha256"]).read_bytes() for r in kept] == [one.encode(), two.encode()]
