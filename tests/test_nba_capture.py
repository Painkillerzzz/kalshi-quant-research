"""NBA 轻量留存：服务端为本机模拟。"""

import threading
from dataclasses import replace
from email.utils import formatdate

import pytest
from helpers import http_server
from test_reference import PDF

from kqr.catalog.settlements import SettlementTable
from kqr.core.canonical import sha256, utc_ns
from kqr.ingest.evidence import verify_evidence
from kqr.ingest.reference import TermsClient
from kqr.ingest.rest import Endpoint, ReadClient
from kqr.ingest.segments import SegmentStore
from kqr.nba.capture import GAP_S, WINDOW_MAX, WINDOW_S, Capture, Stopped, Throttle, main
from kqr.nba.fixtures import SERIES, EntryPolicy, NbaCatalog
from kqr.nba.synthetic import APPROVED, SOURCES, T0, event, iso, milestone, pair_markets

CUT = T0 - 60 * 86_400 * 10**9
URL = "https://assets.kalshi.com/contract_terms/SYN.pdf"


def site(pairs, broken=(), pdf=PDF, cursor=None, series=None):
    def respond(path, q, n):
        if "limit" in broken and path == "/milestones":
            return 429, {}, {}
        if path == "/historical/cutoff":
            return 200, {}, {"market_settled_ts": iso(CUT)}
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


class World:
    """虚拟时钟：等待只拨钟，不真等。at_ns 自 T0 起。"""

    def __init__(self):
        self.s = 0.0

    def sleep(self, s):
        self.s += s

    def ns(self):
        return T0 + round(self.s * 10**9)

    def capture(self, store, port, **kw):
        client = ReadClient(Endpoint("synthetic", port), max_attempts=3, base_delay_s=5.0, sleep=self.sleep, clock=self.ns)
        return Capture(store, client, TermsClient(port, clock=self.ns), throttle=Throttle(lambda: self.s, self.sleep), **kw)


def rounds(tmp_path, pairs, n=1, broken=(), grow=None, pdf=PDF, cursor=None, series=None, **kw):
    with http_server(site(pairs, broken, pdf, cursor, series)) as (port, seen), SegmentStore(tmp_path / "d", environment="synthetic") as store:
        c = World().capture(store, port, **kw)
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


def test_赛程分摊到各轮(tmp_path):
    failed, seen, _ = rounds(tmp_path, ["AAABBB", "CCCDDD", "EEEFFF"], n=3, batch=2)
    assert failed == [[], [], []] and [p for _, p in seen if p] == ["AAABBB", "CCCDDD", "EEEFFF"]
    assert [p for p, _ in seen].count("markets") == 3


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


E, POLICY = event("AAABBB"), EntryPolicy()
MAPPED = tuple(replace(a, terms_sha256=sha256(PDF)) for a in APPROVED)
ALL = [m for p in ("AAABBB", "CCCDDD") for m in pair_markets(p)]
MOVED = [{**m, "ticker": f"{E}-AAA"} if m["ticker"].endswith("CCC") else m for m in pair_markets("CCCDDD")]  # A 场的一个市场改属 C 场


def replayed(tmp_path, *pages):
    """每轮一分钟，第 i 轮的目录按 pages[i] 逐页返回；每页是 (状态, 正文)。走采集、落盘、段回读、时点目录。返回 (目录, 各轮时刻, 各轮失败, 记录)。"""
    world, queue, ends, failed = World(), [], [], []

    def respond(path, q, n):
        return (lambda x: (x[0], {}, x[1]))(queue.pop(0)) if path == "/markets" else site(["AAABBB", "CCCDDD"])(path, q, n)

    with http_server(respond) as (port, _), SegmentStore(tmp_path / "d", environment="synthetic") as store:
        c = world.capture(store, port, fixtures_s=60)
        for i, chain in enumerate(pages):
            world.s = max(world.s, 60.0 * i)
            queue[:] = chain
            failed.append(c.round())
            ends.append(world.ns())
    rows = list(verify_evidence(tmp_path / "d").reader.records())
    return NbaCatalog(rows, "synthetic", MAPPED), ends, failed, rows


def good(rows=ALL, cursor=""):
    return 200, {"markets": rows, "cursor": cursor}


@pytest.mark.parametrize("flip", [1, -1], ids=["正序", "倒序"])
@pytest.mark.parametrize("junk", [{}, {"event_ticker": E}, 7, None, [], {"ticker": ""}], ids=str)
def test_分页器拒绝的页照样留存_其中的归属冲突从采集贯通到目录(tmp_path, flip, junk):
    c, ends, failed, rows = replayed(tmp_path, [good()], [(200, {"markets": [*MOVED, junk][::flip], "cursor": ""})], [good()])
    alone, *_ = replayed(tmp_path / "alone", [good()])
    assert failed == [[], ["markets"], []] and c.entry(E, ends[0], POLICY).game
    assert replace(c.entry(E, ends[0], POLICY).game, evidence_ids=()) == replace(alone.entry(E, ends[0], POLICY).game, evidence_ids=()) and c.owner_at(f"{E}-AAA", ends[0]).value == (E, "team-AAA")
    kept = [x for x in rows if x.get("path") == "/markets"]
    assert len(kept) == 3 and [x["event"] for x in rows if x.get("job") == "nba:markets"] == ["failed"]
    for at in ends[1:]:
        e = c.entry(E, at, POLICY)
        assert (e.game, e.reason, c.owner_at(f"{E}-AAA", at).reason) == (None, "market_identity_conflict", "conflict")
        assert {x["raw_ref"] for x in kept[:2]} <= set(e.evidence_ids)


@pytest.mark.parametrize("body", ['{"markets": [{"ticker": "x', "[]", {"markets": [1], "cursor": ""}, {"markets": None, "cursor": ""}, {}], ids=str)
def test_涉及哪些比赛不明的页_暂停各场并逐场恢复_不算归属冲突(tmp_path, body):
    c, ends, failed, rows = replayed(tmp_path, [good()], [(200, body)], [good(pair_markets("AAABBB"))], [good()])
    assert failed == [[], ["markets"], [], []] and len([x for x in rows if x.get("path") == "/markets"]) == 4
    reasons = [[c.entry(event(p), at, POLICY).reason for p in ("AAABBB", "CCCDDD")] for at in ends]
    assert reasons == [[None, None], ["listing_page_unreadable"] * 2, [None, "listing_page_unreadable"], [None, None]]
    assert all(c.owner_at(m["ticker"], ends[-1]).ok for m in ALL)


def test_坏游标返回首页不算新的快照_真正的新快照照常(tmp_path):
    a, b = pair_markets("AAABBB"), pair_markets("CCCDDD")
    chains = [[good(a, "x"), good(b)], [good(a, "x"), good(a)], [good(a, "x"), good(b)], [good(a, "x"), good([*b, a[0]])]]
    c, ends, failed, rows = replayed(tmp_path, *chains)
    assert failed == [[], ["markets"], [], ["markets"]] and len([x for x in rows if x.get("path") == "/markets"]) == 8
    got = [[c.entry(event(p), at, POLICY).reason for p in ("AAABBB", "CCCDDD")] for at in ends]
    assert got == [[None, None], ["listing_page_repeated", None], [None, None], ["listing_page_repeated"] * 2]
    assert all(c.owner_at(m["ticker"], ends[-1]).ok for m in ALL)


def windows(sent):
    assert all(b - a >= GAP_S - 1e-9 for a, b in zip(sent, sent[1:]))
    return max(sum(t <= x < t + WINDOW_S for x in sent) for t in sent)


@pytest.mark.parametrize("fault", [None, "/markets", "/milestones", "/series/" + SERIES, "pdf"])
def test_按实际请求限速_含翻页条款重试与跨轮(tmp_path, fault):
    """四页目录、十二场赛程，连续多轮不留空隙；fault 一路每三次有两次被限流。"""
    world, sent, hits, pairs = World(), [], [], [f"{a}{a}{a}{b}{b}{b}" for a, b in zip("ABCDEFGHIJKL", "MNOPQRSTUVWX")]
    rows = [m for p in pairs for m in pair_markets(p)]

    def respond(path, q, n):
        sent.append(world.s)
        name = "pdf" if path.startswith("/contract_terms/") else path
        if name == fault:
            hits.append(1)
            if len(hits) % 3:
                return 429, {"Retry-After": "0"} if len(hits) % 2 else {}, {}
        if path == "/markets":
            i = int(q.get("cursor", 0))
            return 200, {}, {"markets": rows[i * 6 : i * 6 + 6], "cursor": str(i + 1) if i < 3 else ""}
        if path == "/milestones":
            return 200, {}, {"milestones": [], "cursor": ""}
        return site(())(path, q, n)

    with http_server(respond) as (port, seen), SegmentStore(tmp_path / "d", environment="synthetic") as store:
        c = world.capture(store, port, fixtures_s=60)
        for _ in range(5):
            c.round()
            world.s += c.throttle.remaining()
    assert len(sent) == len(seen) >= 2 * WINDOW_MAX and windows(sent) <= WINDOW_MAX
    assert windows(sent) == WINDOW_MAX or fault  # 界限确实顶到，不是碰巧没超


def test_节流器按发出时刻计_叫停后不再发出():
    world = World()
    gate, sent = Throttle(lambda: world.s, world.sleep), []
    for pause in [0, 0, 1, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 70, 0]:
        world.s += pause
        gate()
        sent.append(world.s)
    assert windows(sent) == WINDOW_MAX and sent[1] - sent[0] < GAP_S + 0.01 and sent[11] - sent[0] >= WINDOW_S
    halted = Throttle(lambda: 0.0, lambda s: None)  # 等待立即返回而时间没走，即被叫停
    halted()
    with pytest.raises(Stopped):
        halted()


def held(tmp_path, respond, until, interval_s=60, slow_s=0.0, timeout_s=10.0):
    """按主循环的节奏跑到虚拟时刻 until。respond(路径, 该路径第几次, 此刻) 返回 None 即正常答复；每个请求耗时 slow_s。返回 (收到各请求的时刻与路径, 记录, 采集器)。"""
    world, sent, counts = World(), [], {}

    def server(path, q, n):
        sent.append((world.s, path))
        world.s += slow_s
        counts[path] = counts.get(path, 0) + 1
        return respond(path, counts[path], world.s) or site(["AAABBB"])(path, q, n)

    with http_server(server) as (port, _), SegmentStore(tmp_path / "d", environment="synthetic") as store:
        c = world.capture(store, port, interval_s=interval_s)
        c.client.client.timeout_s = timeout_s
        while world.s < until:
            began = world.s
            c.round()
            world.s += max(c.pause_s(world.s - began), 0.001)
    return sent, list(verify_evidence(tmp_path / "d").reader.records()), c


SERIES_PATH = f"/series/{SERIES}"


def header(now, asked, dated):
    """(Retry-After 的写法, 它对应的最早重发时刻)。HTTP 日期只到秒，向上取整，期限按日期本身算。"""
    at = -(-(T0 / 1e9 + now + asked) // 1)
    return (formatdate(at, usegmt=True), at - T0 / 1e9) if dated else (str(asked), now + asked)


@pytest.mark.parametrize("asked", [300, 3600])  # 后者超过本地 10 分钟上限
@pytest.mark.parametrize("dated", [False, True])
@pytest.mark.parametrize("slow_s", [0.0, 50.0])
@pytest.mark.parametrize("where", ["首次", "末次重试", "条款", "目录"])
def test_服务端要求的最早重试时刻跨轮有效_到期前一次请求也不发(tmp_path, asked, dated, slow_s, where):
    path, nth = {"首次": (SERIES_PATH, 1), "末次重试": (SERIES_PATH, 3), "条款": ("/contract_terms/SYN.pdf", 1), "目录": ("/markets", 1)}[where]
    answered = []

    def respond(p, i, now):
        if p != path or i > nth:
            return None
        if i < nth:
            return 429, {}, {}
        text, due = header(now, asked, dated)
        answered.append(due)
        return 429, {"Retry-After": text}, {}

    sent, rows, _ = held(tmp_path, respond, asked + 1500, slow_s=slow_s)
    (due,) = answered
    later = sent[[p for _, p in sent].index(path) + nth :]
    assert due - 1e-5 <= later[0][0] <= due + 62  # 不提前，到期后一个间隔内恢复
    assert any(p == path for _, p in later)
    assert sum(r["kind"] == "rest_page" for r in rows) == sum(p != "/contract_terms/SYN.pdf" for _, p in sent) - nth * (where != "条款")  # 等待前后取得的都留着
    assert len([r for r in rows if r["kind"] == "schedule_event"]) == 1


@pytest.mark.parametrize("status", [429, 503])
@pytest.mark.parametrize("dated", [False, True])
@pytest.mark.parametrize("broken", ["中断", "超时"])
@pytest.mark.parametrize("path, nth", [(SERIES_PATH, 1), (SERIES_PATH, 3), ("/markets", 1), ("/milestones", 3)])
def test_已收到等待要求而正文中断或超时_期限照样有效(tmp_path, status, dated, broken, path, nth):
    answered, gone = [], threading.Event()

    def respond(p, i, now):
        if p != path or i > nth:
            return None
        if i < nth:
            return status, {}, {}
        asked, due = header(now, 300, dated)
        answered.append(due)
        return status, {"Retry-After": asked} | ({"Content-Length": "500"} if broken == "中断" else {}), "{" if broken == "中断" else lambda: gone.wait(0.5)

    try:
        sent, rows, _ = held(tmp_path, respond, 1500, timeout_s=0.25 if broken == "超时" else 10.0)
    finally:
        gone.set()
    (due,) = answered
    later = sent[[i for i, (_, p) in enumerate(sent) if p == path][nth - 1] + 1 :]
    assert due - 1e-5 <= later[0][0] <= due + 62 and any(p == path for _, p in later)
    assert len([r for r in rows if r["kind"] == "schedule_event"]) == 1
    assert sum(r["kind"] == "rest_page" for r in rows) == sum(p != "/contract_terms/SYN.pdf" for _, p in sent) - nth


def test_正文中断的_200_不算取到_也不留作证据(tmp_path):
    cut = lambda p, i, now: (200, {"Content-Length": "500"}, '{"markets": []') if p == "/markets" and i <= 3 else None  # noqa: E731
    sent, rows, _ = held(tmp_path, cut, 100)
    assert [p for _, p in sent].count("/markets") == 4 and len([r for r in rows if r.get("path") == "/markets"]) == 1
    assert [r["job"] for r in rows if r["kind"] == "schedule_event"] == ["nba:markets"]


def test_没有等待头时逐轮加倍退避_恢复后回到原间隔(tmp_path):
    sent, _, _ = held(tmp_path, lambda p, i, now: (429, {}, {}) if p == SERIES_PATH and i <= 18 else None, 4200)
    tries = [t for t, p in sent if p == SERIES_PATH][:19]
    gaps = [b - a for a, b in zip(tries[2::3], tries[3::3])]
    assert all(want - 1e-6 <= got <= want + 62 for want, got in zip([120, 240, 480, 600, 600, 600], gaps, strict=True))
    quotes = [t for t, p in sent if p == "/markets"]
    assert quotes[0] > tries[18] and all(b - a < 70 for a, b in zip(quotes, quotes[1:]))  # 每十分钟有一轮先取系列页与条款，多六秒


def test_服务端以_503_要求等待同样照办(tmp_path):
    sent, _, _ = held(tmp_path, lambda p, i, now: (503, {"Retry-After": "300"}, {}) if p == "/markets" and i == 1 else None, 600)
    first, second = [t for t, p in sent if p == "/markets"][:2]
    assert second - first >= 300 and not any(first < t < first + 300 for t, _ in sent)


def test_等待中停止不再发出请求_已取得的照样落盘(tmp_path):
    def server(path, q, n):
        return (429, {"Retry-After": "40"}, {}) if path == "/markets" else site(["AAABBB"])(path, q, n)

    with http_server(server) as (port, seen), SegmentStore(tmp_path / "d", environment="synthetic") as store:
        world = World()
        c = world.capture(store, port)
        c.throttle.sleep = lambda s: world.sleep(s if s < 30 else 1)  # 较长的那次等待中途被叫停
        assert c.round() == [] and sum(p.endswith("/markets") for _, p, *_ in seen) == 1
        assert c.throttle.remaining() > 30 and c.round() == [] and sum(p.endswith("/markets") for _, p, *_ in seen) == 1
    kinds = [r["kind"] for r in verify_evidence(tmp_path / "d").reader.records()]
    assert kinds.count("rest_page") == 1 and kinds.count("contract_terms") == 1


def test_中途叫停时已取得的照样落盘(tmp_path):
    with http_server(site(["AAABBB"])) as (port, seen), SegmentStore(tmp_path / "d", environment="synthetic") as store:
        world = World()
        c = world.capture(store, port)
        c.throttle.sleep = lambda s: None
        assert c.round() == [] and len(seen) == 1
    assert [x["path"] for x in verify_evidence(tmp_path / "d").reader.records() if x["kind"] == "rest_page"] == [f"/series/{SERIES}"]


def test_入口只取一轮并以退出码表示失败(tmp_path):
    for broken, code in (((), 0), (("/markets",), 2)):
        with http_server(site(["AAABBB"], broken)) as (port, _):
            assert main(["--environment", "synthetic", "--data-dir", str(tmp_path / str(code)), "--loopback-port", str(port), "--once"]) == code
    for n, kw in enumerate(({"pdf": "x"}, {"cursor": {}})):
        with http_server(site(["AAABBB"], **kw)) as (port, _):
            assert main(["--environment", "synthetic", "--data-dir", str(tmp_path / f"bad{n}"), "--loopback-port", str(port), "--once"]) == 2


def test_已结算市场按间隔另取_收盘后不再在售的一场也留下结果(tmp_path):
    """第二轮起 A 场收盘，目录页不再给出它，只有按结算时刻查的页里有。"""
    asked, world = [], World()

    def respond(path, q, n):
        if path != "/markets":
            return site(["AAABBB", "CCCDDD"])(path, q, n)
        if "min_settled_ts" in q:
            asked.append((world.s, q))
            return 200, {}, {"markets": [{**m, "status": "finalized", "result": "yes" if m["ticker"].endswith("AAA") else "no", "settlement_value_dollars": "1.0000" if m["ticker"].endswith("AAA") else "0.0000", "settlement_ts": iso(T0), "updated_time": iso(T0 + 60 * 10**9)} for m in pair_markets("AAABBB")] if len(asked) > 1 else [], "cursor": ""}
        return 200, {}, {"markets": [m for p in (["CCCDDD"] if len(asked) > 1 else ["AAABBB", "CCCDDD"]) for m in pair_markets(p)], "cursor": ""}

    with http_server(respond) as (port, _), SegmentStore(tmp_path / "d", environment="synthetic") as store:
        c = world.capture(store, port, results_s=180)
        for i in range(5):
            world.s = max(world.s, 60.0 * i)
            assert c.round() == []
    rows = list(verify_evidence(tmp_path / "d").reader.records())
    assert len(asked) == 2 and asked[1][0] - asked[0][0] >= 180 - GAP_S * 4
    assert int(asked[0][1]["min_settled_ts"]) == CUT // 10**9 and sum(r.get("path") == "/historical/cutoff" for r in rows) == 1
    assert 0 <= T0 // 10**9 + asked[1][0] - 7 * 86_400 - int(asked[1][1]["min_settled_ts"]) <= GAP_S + 1 and set(asked[1][1]) == {"series_ticker", "min_settled_ts", "limit"}
    table = SettlementTable(rows)
    assert [table.history("synthetic", f"{E}-{t}")[-1].result for t in ("AAA", "BBB")] == ["yes", "no"]
    cat = NbaCatalog(rows, "synthetic", MAPPED)
    assert cat.rejected == [] and cat.entry(E, world.ns(), POLICY).reason == "market_not_open" and cat.entry(event("CCCDDD"), world.ns(), POLICY).game


def test_结算页取不到或读不出_报价照常且下一轮重取(tmp_path):
    for n, bad in enumerate(((404, {}, {}), (200, {}, {"markets": [1], "cursor": ""}))):
        hits, world = [], World()

        def respond(path, q, i, bad=bad, hits=hits):
            if "min_settled_ts" in q:
                hits.append(1)
                return bad if len(hits) == 1 else (200, {}, {"markets": [], "cursor": ""})
            return site(["AAABBB"])(path, q, i)

        with http_server(respond) as (port, _), SegmentStore(tmp_path / str(n), environment="synthetic") as store:
            c = world.capture(store, port, results_s=3600)
            assert c.round() == ["results"]
            first = world.ns()
            assert (c.round(), c.round(), len(hits)) == ([], [], 2)
        rows = list(verify_evidence(tmp_path / str(n)).reader.records())
        assert NbaCatalog(rows, "synthetic", MAPPED).entry(E, first, POLICY).game


def settled(pair, at, value="1.0000"):
    return [{**m, "status": "finalized", "result": "yes" if v == "1.0000" else "no", "settlement_value_dollars": v, "settlement_ts": iso(at), "updated_time": iso(at)} for m, v in zip(pair_markets(pair), (value, "0.0000"), strict=True)]


def archive(rows, hits, *, per_page=2, cutoff=CUT, broken=()):
    """现行端点: 按 min_settled_ts 过滤并分页，早于分界的已移走。broken 为第几次结算请求失败。"""

    def respond(path, q, n):
        if path == "/historical/cutoff":
            return 200, {}, {"market_settled_ts": iso(cutoff)} if cutoff else {}
        if "min_settled_ts" not in q:
            return site([])(path, q, n)
        hits.append(q)
        if len(hits) in broken:
            return 404, {}, {}
        left = [m for m in rows if utc_ns(m["settlement_ts"]) >= max(int(q["min_settled_ts"]) * 10**9, cutoff)]
        at = int(q.get("cursor") or 0)
        return 200, {}, {"markets": left[at : at + per_page], "cursor": str(at + per_page) if at + per_page < len(left) else ""}

    return respond


DAY = 86_400 * 10**9


def test_停录八天后重启_仍在现行端点上的由分界取起_跨窗分页_收到起才可知(tmp_path):
    rows, hits, world = settled("AAABBB", T0 - 8 * DAY) + settled("CCCDDD", T0 - DAY) + settled("EEEFFF", CUT - DAY), [], World()
    with http_server(archive(rows, hits)) as (port, _), SegmentStore(tmp_path / "d", environment="synthetic") as store:
        assert world.capture(store, port, results_s=3600).round() == []
    assert len(hits) == 2 and all(int(q["min_settled_ts"]) == CUT // 10**9 for q in hits)
    table = SettlementTable(list(verify_evidence(tmp_path / "d").reader.records()))
    got = {p: [table.history("synthetic", m["ticker"]) for m in pair_markets(p)] for p in ("AAABBB", "CCCDDD", "EEEFFF")}
    assert [[h[0].result for h in got[p]] for p in ("AAABBB", "CCCDDD")] == [["yes", "no"]] * 2 and got["EEEFFF"] == [(), ()]
    assert all(h[0].available_at_ns >= T0 for h in got["AAABBB"])


def test_运行中断取超过窗口_下一次改由分界取起_窗口内仍只取近几天(tmp_path):
    hits, world = [], World()
    with http_server(archive([], hits)) as (port, _), SegmentStore(tmp_path / "d", environment="synthetic") as store:
        c = world.capture(store, port, results_s=3600)
        for days in (0, 1, 9):
            world.s = max(world.s, days * 86_400.0)
            assert c.round() == []
    assert [int(q["min_settled_ts"]) == CUT // 10**9 for q in hits] == [True, False, True]


@pytest.mark.parametrize("broken, cutoff", [((2,), CUT), ((), None)], ids=["第二页失败", "分界读不出"])
def test_翻页中途失败或分界读不出_下一轮从头再取_重复收到的结果只算一次(tmp_path, broken, cutoff):
    rows, hits, world, now = settled("AAABBB", T0 - 8 * DAY) + settled("CCCDDD", T0 - DAY), [], World(), {"cutoff": cutoff}
    with http_server(lambda *a: archive(rows, hits, broken=broken, cutoff=now["cutoff"])(*a)) as (port, _), SegmentStore(tmp_path / "d", environment="synthetic") as store:
        c = world.capture(store, port, results_s=3600)
        assert c.round() == ["results"]
        now["cutoff"] = CUT
        assert c.round() == []
        world.s += 3600
        assert c.round() == []  # 第三次又收到一遍近几天的
    table = SettlementTable(list(verify_evidence(tmp_path / "d").reader.records()))
    for p in ("AAABBB", "CCCDDD"):
        assert [(len(h), h[0].revision, h[0].result) for h in (table.history("synthetic", m["ticker"]) for m in pair_markets(p))] == [(1, 0, "yes"), (1, 0, "no")]


def test_结算间隔与窗口写入留存的配置(tmp_path):
    with http_server(site(["AAABBB"])) as (port, _):
        assert main(["--environment", "synthetic", "--data-dir", str(tmp_path / "d"), "--loopback-port", str(port), "--once", "--results-s", "900"]) == 0
    text = b"".join(p.read_bytes() for p in (tmp_path / "d").rglob("*.jsonl"))
    assert b'"results_s":900' in text.replace(b" ", b"") and b'"results_window_days":7' in text.replace(b" ", b"")
