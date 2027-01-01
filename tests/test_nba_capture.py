"""NBA 轻量留存：服务端为本机模拟。"""

from helpers import http_server
from nba_synthetic import APPROVED, SOURCES, event, milestone, pair_markets
from test_reference import PDF

from kqr.core.canonical import sha256
from kqr.ingest.evidence import verify_evidence
from kqr.ingest.reference import TermsClient
from kqr.ingest.rest import Endpoint, ReadClient
from kqr.ingest.segments import SegmentStore
from kqr.nba.capture import Capture, main
from kqr.nba.fixtures import SERIES, NbaCatalog

URL = "https://assets.kalshi.com/contract_terms/SYN.pdf"


def site(pairs, broken=()):
    def respond(path, q, n):
        if path in broken or q.get("related_event_ticker") in broken:
            return 404, {}, {}
        if path.startswith("/contract_terms/"):
            return 200, {}, PDF
        if path == "/markets":
            return 200, {}, {"markets": [m for p in pairs for m in pair_markets(p)], "cursor": ""}
        if path == "/milestones":
            return 200, {}, {"milestones": [milestone(p) for p in pairs if event(p) == q["related_event_ticker"]], "cursor": ""}
        return 200, {}, {"series": {"ticker": SERIES, "settlement_sources": [{"name": s} for s in SOURCES], "contract_terms_url": URL}}

    return respond


def rounds(tmp_path, pairs, n=1, broken=(), grow=None):
    with http_server(site(pairs, broken)) as (port, seen), SegmentStore(tmp_path / "d", environment="synthetic") as store:
        c = Capture(store, ReadClient(Endpoint("synthetic", port), sleep=lambda s: None), TermsClient(port))
        failed = []
        for i in range(n):
            failed.append(c.round())
            if grow and not i:
                pairs.append(grow)
    return failed, [(p.rsplit("/", 1)[-1], q.get("related_event_ticker", "")[-6:]) for _, p, q, _ in seen], list(verify_evidence(tmp_path / "d").reader.records())


def test_每轮取报价而赛程只在到期或新上市时取(tmp_path):
    failed, seen, rows = rounds(tmp_path, ["AAABBB"], n=3, grow="CCCDDD")
    assert failed == [[], [], []]
    assert seen == [(SERIES, ""), ("SYN.pdf", ""), ("markets", ""), ("milestones", "AAABBB"), ("markets", ""), ("milestones", "CCCDDD"), ("markets", "")]
    c = NbaCatalog(rows, "synthetic", APPROVED)
    assert c.rejected == [] and len(c.events(2**62)) == 2
    assert [r["blob_sha256"] for r in rows if r["kind"] == "contract_terms"] == [sha256(PDF)]


def test_单项失败留痕后继续并在下一轮补取(tmp_path):
    failed, seen, rows = rounds(tmp_path, ["AAABBB", "CCCDDD"], n=2, broken=(event("AAABBB"),))
    assert failed == [[f"fixture:{event('AAABBB')}"]] * 2
    assert seen.count(("milestones", "AAABBB")) == 2 and seen.count(("milestones", "CCCDDD")) == 1
    assert [r["job"] for r in rows if r["kind"] == "schedule_event"] == [f"nba:fixture:{event('AAABBB')}"] * 2


def test_目录失败时不误认为已取过(tmp_path):
    failed, seen, _ = rounds(tmp_path, ["AAABBB"], n=2, broken=("/markets",))
    assert failed == [["markets"]] * 2 and seen.count((SERIES, "")) == 2


def test_入口只取一轮并以退出码表示失败(tmp_path):
    for broken, code in (((), 0), (("/markets",), 2)):
        with http_server(site(["AAABBB"], broken)) as (port, _):
            assert main(["--environment", "synthetic", "--data-dir", str(tmp_path / str(code)), "--loopback-port", str(port), "--once"]) == code
