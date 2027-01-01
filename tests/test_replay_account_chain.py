"""第二轮联调：正式订单账户（风控、状态机、账本）与正式费率表接入回放和模拟交易所（G4-CHAIN-01、G3-FEE-06）。

只检验链路与证据能否反查，数据全部为合成，不是阶段验收，也不代表收益。
"""

import json
from dataclasses import replace

import pytest
from replay_stubs import ENV, MS, visible_books
from test_book import store  # noqa: F401 夹具
from test_fees import SCHEDULE, T0, H, Polls
from test_oms_ledger import CASH, CUT, HIKE, SOURCES, Fixed, config
from test_replay_full_chain import TICKER as LISTED
from test_replay_full_chain import books, catalog  # noqa: F401 夹具
from test_replay_full_chain import run as run_listed

from kqr.book.types import Book as Depth
from kqr.catalog.fees import FeeTable
from kqr.core.canonical import digest, sha256
from kqr.core.visibility import Answer
from kqr.ledger.types import CancelRequested, Determination, Intent, MarketRef, OrderClosed, SettlementPaid
from kqr.oms.ports import Scopes
from kqr.oms.replay_account import ReplayAccount
from kqr.replay.api import Event, Kind, LatencyModel, Tier, TiePolicy
from kqr.replay.baselines import FixedIntents
from kqr.replay.engine import ReplayConfig, replay
from kqr.replay.record import lines
from kqr.research.export import Source, export_run
from kqr.sim.evidence import Grade
from kqr.sim.taker import PriceGrid
from kqr.sim.venue import MarketRules, SimVenue

TICKER = "SYN-E-A"
REF = MarketRef(TICKER, "SYN-E", "SYN", 0, 1, "binary_1usd")
RULES = MarketRules(PriceGrid(((0, 10_000, 100),)), 1, 0, T0 + 6 * H)
SEE, CHANGE = T0 + 2 * H, T0 + 3 * H  # 决策时刻；费率变更的生效时刻
LATENCY = LatencyModel(10 * MS, 40 * MS, 30 * MS)
BASE = Polls().quiet(H).quiet(2 * H)  # 成交送达时最近一次轮询不超过一小时，费率状态才仍是已核实


@pytest.fixture
def desk(tmp_path):
    opened = []

    def build(polls=BASE, *, path=None, fee_environment=ENV, **limits):
        table = FeeTable(polls.rows, SCHEDULE) if isinstance(polls, Polls) else polls
        if path is None:
            path = tmp_path / f"{len(opened)}.db"
        opened.append(ReplayAccount(path, environment=ENV, account="SYN", cash_e6={0: CASH}, fees=table, fee_environment=fee_environment, precision_e6=100,
                                    precision_verified=False, sources=SOURCES, scopes=lambda t: Scopes(t.rpartition("-")[0], None, "SYN-U"), risk=config(**limits), start_ns=T0 if isinstance(table, FeeTable) else 0))  # fmt: skip
        return opened[-1]

    yield build
    for account in opened:
        account.close()


def ev(seq, at_ns, kind, payload=None, stream="book", seen_ns=None):
    return Event(stream, seq, kind, (ENV, TICKER), at_ns, MS, at_ns + 50 * MS if seen_ns is None else seen_ns, Tier.V1, f"{stream}:{seq}", payload)


BOOK = ev(1, T0, Kind.BOOK, Depth(((5000, 1000),), ((5400, 200), (5600, 300)), 0, 0, None, "snap", "lane"))


def life(result_seen=T0 + 7 * H, paid_seen=T0 + 8 * H):
    return [ev(1, T0 + 7 * H - H // 2, Kind.RESULT, Determination(ENV, TICKER, 0, 10_000, T0 + 7 * H - H // 2, "result"), "life", result_seen),
            ev(2, T0 + 7 * H, Kind.FUNDS_AVAILABLE, SettlementPaid(ENV, TICKER, 0, T0 + 7 * H, "paid"), "life", paid_seen)]  # fmt: skip


def intent(at=SEE, tif="ioc", name="i1", until=None):
    return Intent(ENV, name, "fixed", REF, "yes", 5500, 400, tif, at, until or at + 2 * H, ("synthetic",), None)


def settings(start=SEE, latency=LATENCY, policy=TiePolicy.ADVERSE_FIRST):
    return ReplayConfig(ENV, start, start + 8 * H, H, latency, policy, 1, {}, {"book": "0" * 64}, "test")


def run(account, plan=None, *, start=SEE, events=None, latency=LATENCY, policy=TiePolicy.ADVERSE_FIRST, rules=lambda *_: RULES, venue_type=SimVenue):
    events = [BOOK, *life()] if events is None else events
    cfg = settings(start, latency, policy)
    venue = venue_type(data_environment=ENV, rules=rules, grade=lambda *_: Grade.C, gtc="rest")
    r = replay(cfg, events, {"book": visible_books(events)}, FixedIntents({start: (intent(start),)} if plan is None else plan, cfg.decision_times()), venue, account)
    account.ledger.audit()
    return r, venue


def trail(r):
    """每条依据与它前面的那条记录。"""
    out = []
    for before, t in zip(r.trace, r.trace[1:], strict=False):
        if t["type"] == "evidence":
            assert (before["type"], before["at_ns"]) == (t["cause"], t["at_ns"])
            out += [(before, row) for row in t["rows"]]
    return out


def end(account):
    s = account.ledger.shard(0)
    return s.available_e6, s.reserved_e6, account.ledger.positions()


def test_每笔冻结与成交都能从轨迹反查到费率公告与当时所知(desk):
    account = desk()
    r, _ = run(account)
    (gate, reserve), (report, fill) = trail(r)
    assert (reserve["used_for"], reserve["intent_id"], reserve["known_as_of_ns"]) == ("reserve", "i1", gate["at_ns"]) and gate["at_ns"] == SEE
    assert [s["request_id"] for s in gate["submissions"]] == [reserve["intent_id"]]
    assert (fill["used_for"], fill["ref"], fill["known_as_of_ns"]) == ("fill", report["report"]["body"]["fill_id"], report["at_ns"])
    for row in (reserve, fill):
        assert (row["evidence_id"], row["tier"], row["taker_rate"], row["status"], row["fee_environment"]) == ("r0", "V1", "0.07", "verified", ENV)
        assert row["available_at_ns"] <= row["known_as_of_ns"]
    assert [row for _, row in trail(r)] == account.fee_evidence()
    assert r.manifest["account"]["config"]["fees_sha256"] == FeeTable(BASE.rows, SCHEDULE).sha256
    assert end(account) == (CASH - 1_114_800 + 2_000_000, 0, {})


def test_费率数值相同但公告不同时资金相同而清单与轨迹不同(desk):
    other = Polls().quiet(H).quiet(2 * H)
    other.rows = [x | {"raw_ref": "other-" + x["raw_ref"]} for x in other.rows]
    a, b = desk(), desk(other)
    (ra, _), (rb, _) = run(a), run(b)
    assert end(a) == end(b) and ra.outcome_sha256 == rb.outcome_sha256
    assert ra.manifest_sha256 != rb.manifest_sha256 and ra.trace_sha256 != rb.trace_sha256
    assert {row["evidence_id"] for _, row in trail(rb)} == {"other-r0"}


@pytest.mark.parametrize("early_ns, rate", [(1, "0.07"), (0, "0.14")])
def test_恰在生效时刻成交用新费率_前一纳秒用旧费率(desk, early_ns, rate):
    account = desk(Polls().quiet(H, HIKE))
    start = CHANGE - 50 * MS - early_ns
    r, venue = run(account, start=start)
    assert venue.record("i1").arrived_at_ns == CHANGE - early_ns
    rows = [row for _, row in trail(r)]
    assert [(x["used_for"], x["taker_rate"]) for x in rows] == [("reserve", "0.07"), ("reserve", "0.14"), ("fill", rate)]  # 有效期跨过生效时刻，两段都预留
    assert account.ledger.incidents() == []


@pytest.mark.parametrize("change, code", [(CUT, "fee_version_changed"), (HIKE, "fee_above_reserved")])
def test_决策之后才公布的调费不改变决策与冻结_只影响其后送达的成交(desk, change, code):
    """公告于请求在途时收到，生效于请求到达之前；决策仍在 2 小时。"""
    slow = LatencyModel(0, H + 10 * MS, 30 * MS)
    plain, later = desk(), desk(Polls().quiet(H).quiet(2 * H + 1, change))
    (ra, _), (rb, _) = run(plain, latency=slow), run(later, latency=slow)
    pick = lambda r, kind: [t for t in r.trace if t["type"] == kind]  # noqa: E731
    assert pick(ra, "gate") == pick(rb, "gate") and trail(ra)[0] == trail(rb)[0]
    fill = trail(rb)[-1][1]
    assert fill["used_for"] == "fill" and fill["known_as_of_ns"] > fill["available_at_ns"] == SEE + 1
    assert [i.code for i in later.ledger.incidents()] == [code] and plain.ledger.incidents() == []


def test_费率来自别的环境时不下单也没有依据(desk):
    account = desk(fee_environment="demo")
    r, venue = run(account)
    assert [t["rejections"] for t in r.trace if t["type"] == "gate"] == [[["i1", "fee_unknown"]]]
    assert venue.records() == () and trail(r) == [] and end(account) == (CASH, 0, {})


@pytest.mark.parametrize("policy", TiePolicy)
@pytest.mark.parametrize("report_h, order", [(0, "回报、结果、到账"), (5, "结果、回报、到账"), (6, "结果、到账、回报")])
def test_结算早到或晚到时最终资金相同(desk, policy, report_h, order):
    account = desk()
    r, _ = run(account, latency=replace(LATENCY, report_ns=report_h * H + H // 2), policy=policy)
    names = {"report": "回报", "result": "结果", "funds_available": "到账"}
    seen = list(dict.fromkeys(names[t["kind"] if t["type"] == "account_event" else "report"] for t in r.trace if t["type"] in ("report", "account_event")))
    assert "、".join(seen) == order
    assert end(account) == (CASH - 1_114_800 + 2_000_000, 0, {})


@pytest.mark.parametrize("policy", TiePolicy)
def test_挂单重复撤销只释放一次(desk, policy):
    """第一次撤单在途时再撤，两次都会到达，后一次被交易所拒绝；终态送达之后再撤，本地拒绝。"""
    account, slow = desk(), LatencyModel(0, H + H // 2, H // 4)
    cancel = (CancelRequested(ENV, "i1", "user"),)
    r, venue = run(account, {SEE: (intent(tif="gtc", until=T0 + 9 * H),), SEE + 2 * H: cancel, SEE + 3 * H: cancel, SEE + 5 * H: cancel}, latency=slow, policy=policy,
                   rules=lambda *_: replace(RULES, close_ns=T0 + 20 * H), events=[BOOK])  # fmt: skip
    gates = [t["rejections"] for t in r.trace if t["type"] == "gate"]
    assert gates == [[], [], [], [["i1", "order_not_live"]]]
    assert (venue.record("i1").cause, venue.record("i1").filled_e2) == ("user", 200)
    assert [t["report"]["kind"] for t in r.trace if t["type"] == "report"] == ["accepted", "fill", "rested", "closed", "cancel_rejected"]
    assert end(account) == (CASH - 1_114_800, 0, {TICKER: 200}) and account.oms.order("i1").state == "CANCELED"


def test_收盘提前的规则变更使正式账户按时释放预留(desk):
    account, early = desk(), T0 + 4 * H
    events = [BOOK, ev(1, T0 + 3 * H, Kind.MARKET_RULES, stream="rules")]
    r, venue = run(account, {SEE: (intent(tif="gtc", until=T0 + 9 * H),)}, events=events, rules=lambda t, at: replace(RULES, close_ns=early) if at >= T0 + 3 * H else RULES)
    assert (venue.record("i1").closed_at_ns, venue.record("i1").cause) == (early, "market_closed")
    assert [t["at_ns"] for t in r.trace if t["type"] == "report" and t["report"]["kind"] == "closed"] == [early + 30 * MS]
    assert end(account)[1:] == (0, {TICKER: 200})


@pytest.mark.parametrize("stop_at", ["fill", "closed"])
def test_中途中断不产生结果_不得接着用半途的库_重来与未中断逐字节相同(desk, tmp_path, stop_at):
    whole, _ = run(desk())
    path = tmp_path / "broken.db"
    account = desk(path=path)
    deliver = account.on_report

    def crash(report, now_ns):
        deliver(report, now_ns)
        if report.kind == stop_at:
            raise OSError("synthetic")

    account.on_report = crash
    with pytest.raises(OSError):
        run(account)
    kept = account.fee_evidence()
    assert [row["used_for"] for row in kept] == ["reserve", "fill"]  # 已送达的内容连同依据都已落库
    account.close()
    with pytest.raises(ValueError, match="空库"):
        desk(path=path)
    again, _ = run(desk())
    assert (again.manifest_sha256, again.trace_sha256) == (whole.manifest_sha256, whole.trace_sha256)


@pytest.mark.parametrize("policy", TiePolicy)
def test_从发现市场到到账_换成正式账户后与手算一致且可重跑(desk, books, policy):  # noqa: F811
    results = []
    for _ in range(2):
        account = desk(Fixed("0.07"))
        r, ledger, venue, _ = run_listed(books, catalog(1500), policy, account=account)
        assert venue.record("i1").filled_e2 == 200 and end(account) == (CASH - 1_114_800 + 2_000_000, 0, {})
        assert [row["used_for"] for _, row in trail(r)] == ["reserve", "fill"] and account.oms.order("i1").intent.market.ticker == LISTED
        results.append((r.manifest_sha256, r.trace_sha256, [e.to_row() for e in ledger.entries]))
    assert results[0] == results[1]


def test_正式账户的费率依据在研究导出时逐条与费率表核对(desk):
    """G3-FEE-06：换一张费率相同、公告不同的表，导出拒绝。"""
    day = 24 * H
    begin = T0 - T0 % day
    account, events = desk(), [BOOK, *life()]
    r, venue = run(account, events=events)
    facts = [(fact, max(at, begin)) for fact, at in account.facts()]
    other = Polls().quiet(H).quiet(2 * H)
    other.rows = [x | {"raw_ref": "other-" + x["raw_ref"]} for x in other.rows]

    def export(polls):
        fresh = SimVenue(data_environment=ENV, rules=lambda *_: RULES, grade=lambda *_: Grade.C, gtc="rest")
        source = Source(r, settings(), tuple(events), fresh, lambda *_: Grade.C, FeeTable(polls.rows, SCHEDULE))
        return export_run(account.ledger, facts, source, start_ns=begin, end_ns=begin + day, group_of=lambda m: m.event_ticker, max_quote_age_ns=day)
    out = export(BASE)
    assert [p.net_e6 for p in out.positions] == [2_000_000 - 1_114_800] and "fee_table_unbound" not in out.issues
    with pytest.raises(ValueError, match="费率表"):
        export(other)


def test_恰好全部成交的订单以该笔成交记终态_导出认可_改了依据则拒绝(desk):
    """订单管理在成交满额时即记终态，依据是那笔成交，不等同刻随后的终态回报。"""
    day = 24 * H
    begin, account, events = T0 - T0 % day, desk(), [BOOK, *life()]
    plan = {SEE: (replace(intent(), count_e2=200),)}
    r, _ = run(account, plan, events=events)
    facts = [(fact, max(at, begin)) for fact, at in account.facts()]
    (closed,) = [f for f, _ in facts if isinstance(f, OrderClosed)]
    assert closed.reason == "filled" and closed.evidence_id in {t["report"]["body"]["evidence_id"] for t in r.trace if t["type"] == "report" and t["report"]["kind"] == "fill"}

    def export(facts):
        source = Source(r, settings(), tuple(events), SimVenue(data_environment=ENV, rules=lambda *_: RULES, grade=lambda *_: Grade.C, gtc="rest"), lambda *_: Grade.C, FeeTable(BASE.rows, SCHEDULE))
        return export_run(account.ledger, facts, source, start_ns=begin, end_ns=begin + day, group_of=lambda m: m.event_ticker, max_quote_age_ns=day)
    assert [(o.requested_e2, o.filled_e2) for o in export(facts).orders] == [(200, 200)]
    with pytest.raises(ValueError):
        export([(replace(f, evidence_id="other") if f is closed else f, at) for f, at in facts])


class Twice(SimVenue):
    """每笔成交回报送两次，成交标识相同、回报标识不同。"""

    def on_submission(self, submission, at_ns):
        return [x for r in super().on_submission(submission, at_ns) for x in ((r, replace(r, report_id=r.report_id + "-again")) if r.kind == "fill" else (r,))]


def test_成交回报重复送达时只计一次_全部成交的订单照常导出(desk):
    """两档 2 张与 1 张合成 3 张。若把重复的第一笔再计一次，累计会越过委托数量，真正补满的那笔就对不上。"""
    day = 24 * H
    begin, account, events = T0 - T0 % day, desk(), [BOOK, *life()]
    r, _ = run(account, {SEE: (replace(intent(), count_e2=300, limit_yes_e4=5700),)}, events=events, venue_type=Twice)
    fills = [t["report"]["body"]["fill_id"] for t in r.trace if t["type"] == "report" and t["report"]["kind"] == "fill"]
    assert (len(fills), len(set(fills))) == (4, 2)
    source = Source(r, settings(), tuple(events), Twice(data_environment=ENV, rules=lambda *_: RULES, grade=lambda *_: Grade.C, gtc="rest"), lambda *_: Grade.C, FeeTable(BASE.rows, SCHEDULE))
    out = export_run(account.ledger, [(f, max(at, begin)) for f, at in account.facts()], source, start_ns=begin, end_ns=begin + day, group_of=lambda m: m.event_ticker, max_quote_age_ns=day)
    assert [(o.requested_e2, o.filled_e2) for o in out.orders] == [(300, 300)]


class Gap(FeeTable):
    """费率查询在 [since, until) 之间没有答复，前后相同。"""

    def __init__(self, since, until):
        super().__init__(BASE.rows, SCHEDULE)
        self.since, self.until = since, until
        self.sha256 = digest([self.sha256, since, until])

    def fee_as_of(self, environment, series, event, trade_ns, known_ns):
        return Answer(reason="stale") if self.since <= known_ns < self.until else super().fee_as_of(environment, series, event, trade_ns, known_ns)


def test_搁置的成交在之后的回报中入账_依据随实际入账的回调核对(desk):
    """甲成交一半，送达时查不到费率而搁置；乙没有成交，其首个回报到来时重试入账。导出接受这一位置，不接受别的。"""
    slow = replace(LATENCY, jitter_ns=10_000 * MS)
    events = [BOOK, *life()]
    early, late = "i1", "i8"  # 抖动由标识决定：i8 的首个回报晚于 i1 的成交
    plan = {SEE: tuple(intent(name=n, tif="gtc", until=T0 + 9 * H) for n in (early, late))}
    probe, _ = run(desk(), plan, events=events, latency=slow)
    seen = [(t["at_ns"], t["report"]["body"]["intent_id"], t["report"]["kind"]) for t in probe.trace if t["type"] == "report"]
    first = {n: min(at for at, name, _ in seen if name == n) for n in (early, late)}
    assert next(at for at, name, kind in seen if (name, kind) == (early, "fill")) < first[late]
    table = Gap(SEE + 1, first[late])
    account = desk(table)
    r, venue = run(account, plan, events=events, latency=slow)
    (_, _), (_, _), (parent, row), *_ = trail(r)
    assert (row["used_for"], row["intent_id"], parent["at_ns"], parent["report"]["body"]["intent_id"]) == ("fill", early, first[late], late)

    day = 24 * H
    begin = T0 - T0 % day
    facts = [(fact, max(t, begin)) for fact, t in account.facts()]

    def export(edit=lambda trace: None, keep=facts):
        trace = json.loads(json.dumps(r.trace))
        trace = [t | {"seq": n} for n, t in enumerate(edit(trace) or trace)]
        fresh = SimVenue(data_environment=ENV, rules=lambda *_: RULES, grade=lambda *_: Grade.C, gtc="rest")
        source = Source(replace(r, trace=tuple(trace), trace_sha256=sha256(lines(trace))), settings(latency=slow), tuple(events), fresh, lambda *_: Grade.C, table)
        return export_run(account.ledger, keep, source, start_ns=begin, end_ns=begin + day, group_of=lambda m: m.event_ticker, max_quote_age_ns=day)
    out = export()
    assert sum(o.filled_e2 for o in out.orders) == sum(row["used_for"] == "fill" and venue.record(row["intent_id"]).filled_e2 for _, row in trail(r)) > 0
    assert any(i.startswith("incident") for i in out.issues)  # 曾经搁置，不可认证

    def move(kind, name):
        def edit(trace):
            notes = [t for t in trace if t["type"] == "evidence"]
            trace.remove(notes[1])
            i = trace.index(next(t for t in trace if t["type"] == "report" and t["report"]["kind"] == kind and t["report"]["body"]["intent_id"] == name))
            trace.insert(i + 1, notes[1])
        return edit
    for target in (("fill", early), ("rested", early), ("accepted", early), ("closed", late)):
        with pytest.raises(ValueError, match="费率依据"):
            export(move(*target))


def test_已知限制_补满订单的成交曾被搁置时_导出拒绝而不是放行(desk):
    """成交送达时查不到费率而搁置，稍后由别的订单的回报带动入账，终态时刻因此晚于成交送达时刻。导出对不上，整次运行不能用：偏严，不会放过错的。"""
    other = "i52"  # 抖动由标识决定：i52 的首个回报落在 i1 的成交与它自己的终态回报之间，由它带动入账
    slow, day = replace(LATENCY, jitter_ns=10_000 * MS), 24 * H
    events, begin = [BOOK, *life()], T0 - T0 % day
    plan = {SEE: (replace(intent(name="i1", tif="gtc", until=T0 + 9 * H), count_e2=200), replace(intent(name=other, tif="gtc", until=T0 + 9 * H), limit_yes_e4=5000))}
    probe, _ = run(desk(), plan, events=events, latency=slow)
    table = Gap(SEE + 1, min(t["at_ns"] for t in probe.trace if t["type"] == "report" and t["report"]["body"]["intent_id"] == other))
    account = desk(table)
    r, _ = run(account, plan, events=events, latency=slow)
    (at,) = [at for f, at in account.facts() if isinstance(f, OrderClosed) and f.intent_id == "i1" and f.reason == "filled"]
    assert at > max(t["at_ns"] for t in r.trace if t["type"] == "report" and t["report"]["kind"] == "fill" and t["report"]["body"]["intent_id"] == "i1")
    source = Source(r, settings(latency=slow), tuple(events), SimVenue(data_environment=ENV, rules=lambda *_: RULES, grade=lambda *_: Grade.C, gtc="rest"), lambda *_: Grade.C, table)
    with pytest.raises(ValueError, match="i1 的成交或终态不在"):
        export_run(account.ledger, [(f, max(t, begin)) for f, t in account.facts()], source, start_ns=begin, end_ns=begin + day, group_of=lambda m: m.event_ticker, max_quote_age_ns=day)
