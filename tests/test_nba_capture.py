"""NBA 轻量留存：服务端为本机模拟。"""

from helpers import http_server
from kqr.nba.synthetic import APPROVED, SOURCES, event, milestone, pair_markets
from test_reference import PDF

from kqr.core.canonical import sha256
from kqr.ingest.evidence import verify_evidence
from kqr.ingest.reference import TermsClient
from kqr.ingest.rest import Endpoint, ReadClient
from kqr.ingest.segments import SegmentStore
from kqr.nba.capture import GAP_S, Capture, main
from kqr.nba.fixtures import SERIES, EntryPolicy, NbaCatalog

URL = "https://assets.kalshi.com/contract_terms/SYN.pdf"


def site(pairs, broken=(), pdf=PDF, cursor=None, series=None):
    def respond(path, q, n):
        if "limit" in broken and path == "/milestones":
            return 429, {}, {}
        if path in broken or q.get("related_event_ticker") in broken:
            return 404, {}, {}
        if path.startswith("/contract_terms/"):
            return 200, {}, pdf
        if path == "/markets":
            return 200, {}, {"markets": [m for p in pairs for m in pair_markets(p)], "cursor": ""}
        if path == "/milestones":
            return 200, {}, {"milestones": [milestone(p) for p in pairs if event(p) == q["related_event_ticker"]], **(cursor if cursor is not None else {"cursor": ""})}
        if series is not None:
            return 200, {}, series
        return 200, {}, {"series": {"ticker": SERIES, "settlement_sources": [{"name": s} for s in SOURCES], "contract_terms_url": URL}}

    return respond


def rounds(tmp_path, pairs, n=1, broken=(), grow=None, naps=None, pdf=PDF, cursor=None, series=None, **kw):
    with http_server(site(pairs, broken, pdf, cursor, series)) as (port, seen), SegmentStore(tmp_path / "d", environment="synthetic") as store:
        c = Capture(store, ReadClient(Endpoint("synthetic", port), sleep=lambda s: None), TermsClient(port), sleep=(naps if naps is not None else []).append, **kw)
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


def test_目录失败时没有赛程可取_已取得的系列页不重复请求(tmp_path):
    failed, seen, _ = rounds(tmp_path, ["AAABBB"], n=2, broken=("/markets",))
    assert failed == [["markets"]] * 2 and seen.count((SERIES, "")) == 1 and not any(p for _, p in seen)


def test_赛程分摊到各轮_相邻请求留间隔(tmp_path):
    naps = []
    failed, seen, _ = rounds(tmp_path, ["AAABBB", "CCCDDD", "EEEFFF"], n=3, batch=2, naps=naps)
    assert failed == [[], [], []] and [p for _, p in seen if p] == ["AAABBB", "CCCDDD", "EEEFFF"]
    assert [p for p, _ in seen].count("markets") == 3 and naps == [GAP_S] * 4


def test_被限流即停下本轮_不再请求其余各场(tmp_path):
    failed, seen, _ = rounds(tmp_path, ["AAABBB", "CCCDDD"], broken=("limit",))
    assert failed == [[f"fixture:{event('AAABBB')}"]] and not any(p == "CCCDDD" for _, p in seen)


def test_条款文件校验失败不算刷新成功_下一轮重取(tmp_path):
    failed, seen, rows = rounds(tmp_path, ["AAABBB"], n=2, pdf="<html>denied</html>")
    assert failed == [["series"]] * 2 and seen.count(("SYN.pdf", "")) == 2 and seen.count(("milestones", "AAABBB")) == 1  # 其余项目照常
    assert [r["kind"] for r in rows if r["kind"].startswith("contract_terms")] == ["contract_terms_rejected"] * 2
    assert len([r for r in rows if r["kind"] == "schedule_event" and r["job"] == "nba:series"]) == 2


def test_系列页读不出时留下原文并算失败_其余项目照常(tmp_path):
    for n, page in enumerate(({}, {"series": None}, {"series": {"ticker": SERIES, "contract_terms_url": URL}})):
        failed, seen, rows = rounds(tmp_path / str(n), ["AAABBB"], n=2, series=page)
        assert failed == [["series"]] * 2 and ("SYN.pdf", "") not in seen and seen.count(("markets", "")) == 2
        assert NbaCatalog(rows, "synthetic", APPROVED).entry(event("AAABBB"), 2**62, EntryPolicy(max_listing_age_ns=2**62, max_fixture_age_ns=2**62, max_series_age_ns=2**62)).game is None
        assert len([r for r in rows if r.get("path") == f"/series/{SERIES}"]) == 2


def test_不能证明完整的赛程页留下原文_下一轮重取且不挤占其他场次(tmp_path):
    for n, cursor in enumerate(({}, {"cursor": "x"}, {"cursor": 0})):
        failed, seen, rows = rounds(tmp_path / str(n), ["AAABBB", "CCCDDD"], n=3, batch=1, cursor=cursor)
        assert [len(f) for f in failed] == [1, 1, 1] and [p for _, p in seen if p] == ["AAABBB", "CCCDDD", "AAABBB"]
        assert len([r for r in rows if r.get("path") == "/milestones"]) == 3


def test_入口只取一轮并以退出码表示失败(tmp_path):
    for broken, code in (((), 0), (("/markets",), 2)):
        with http_server(site(["AAABBB"], broken)) as (port, _):
            assert main(["--environment", "synthetic", "--data-dir", str(tmp_path / str(code)), "--loopback-port", str(port), "--once"]) == code
    for n, kw in enumerate(({"pdf": "x"}, {"cursor": {}})):
        with http_server(site(["AAABBB"], **kw)) as (port, _):
            assert main(["--environment", "synthetic", "--data-dir", str(tmp_path / f"bad{n}"), "--loopback-port", str(port), "--once"]) == 2
