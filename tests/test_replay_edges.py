"""同一样本取规则变更的早晚两端各跑一遍后的逐单比较。全部为合成数据。"""

from dataclasses import replace

import pytest
import test_replay_account_chain as official
import test_replay_chain as simple
import test_replay_full_chain as chain
from test_book import store  # noqa: F401 夹具
from test_contracts import Tape, common
from test_replay_account_chain import desk  # noqa: F401 夹具
from test_replay_book_chain import quiet_until, recorded_for
from test_replay_chain import CASH, ENV, MS, LedgerAccount, RepeatAll, conserved, intent
from test_replay_full_chain import TICKER
from test_sim_contracts import RestWhenDiscovered, shortened

from kqr.ledger.book import Book
from kqr.ledger.types import CashMove, Determination, Fill, OrderClosed, Reserve, SettlementPaid
from kqr.replay.api import Kind, LatencyModel, TiePolicy
from kqr.replay.baselines import FixedIntents, NeverTrade
from kqr.replay.edges import _held, _orders, _replayed, compare_edges
from kqr.replay.engine import ReplayConfig
from kqr.replay.provenance import Unverified, ledger_row, replay_from_books
from kqr.sim.contracts import Edge, ExchangeRules, VisibleContracts
from kqr.sim.evidence import Grade
from kqr.sim.venue import SimVenue


class Watched(LedgerAccount):
    """每次送达之后另记账本当时为各单占用的预留，用来与比较结果逐时对齐。"""

    def __init__(self):
        super().__init__()
        self.ledger.held = {}
        self.kept, apply = [(CashMove(ENV, "deposit", "external_flow", 0, CASH, "synthetic"), 0)], self.ledger.apply
        self.ledger.apply = lambda fact, at: self.kept.append((fact, at)) or apply(fact, at)

    def facts(self):
        return self.kept

    def note(self, at):
        for name in self.ledger.intents():
            self.ledger.held.setdefault(name, {})[at] = self.ledger.order(name).reserved_e6

    def on_intents(self, intents, now_ns):
        out = super().on_intents(intents, now_ns)
        self.note(now_ns)
        return out

    def on_report(self, report, now_ns):
        super().on_report(report, now_ns)
        self.note(now_ns)


@pytest.fixture
def both(store):  # noqa: F811
    books = store(recorded_for(TICKER, lambda t: quiet_until(t, 8, 2, TICKER)))

    def go(close_s, seed=1, edges=(Edge.LATE, Edge.EARLY), bound=True, strategy=lambda edge: RestWhenDiscovered(), venue_type=SimVenue, jitter_ns=0, end_s=4, account_type=Watched, latency=(10, 40, 30), max_age_ns=None):
        """收盘原为 5 秒，3 秒时发出改动，改为 close_s 秒。委托 2.05 秒到达，先成交一半，余量挂单。"""
        t = Tape()
        t.markets(0, common({**chain.ROW, "close_time": "1970-01-01T00:00:05Z"}, exchange_index=0), series="SYNHIGH")
        rows = [{**r, "received_at_ns": 1500 * MS if r.get("path") == "/markets" else 0} for r in t.rows]
        contracts = chain.table(shortened(rows, 3000, 7500, close_s), approvals=chain.APPROVED)
        config = ReplayConfig(ENV, 1000 * MS, end_s * 1000 * MS, 1000 * MS, LatencyModel(*(x * MS for x in latency), jitter_ns=jitter_ns), TiePolicy.ADVERSE_FIRST, seed, {}, {"contract": "1" * 64}, "test")
        out = []
        for edge in edges:
            rules = ExchangeRules(contracts, ENV, [TICKER], edge)
            venue = venue_type.from_contracts(rules, lambda *_: Grade.C, gtc="rest") if bound else SimVenue(data_environment=ENV, rules=rules.rules, grade=lambda *_: Grade.C, gtc="rest")
            account = account_type()
            pair = replay_from_books(config, books.root, books.manifest["books_sha256"], [TICKER], 8000 * MS, [], {"contract": VisibleContracts(contracts)}, strategy(edge), venue, account, max_age_ns=max_age_ns)
            go.ledgers[id(pair[0])] = account.ledger
            out.append((*pair, list(getattr(account, "kept", ()))))
        return out

    go.ledgers = {}
    return go


def at_two(*orders):
    """各单都在 2 秒决策。"""
    orders = [replace(o, market=replace(o.market, ticker=o.market.ticker if o.market.ticker != intent().market.ticker else TICKER), decided_at_ns=2000 * MS, valid_until_ns=3500 * MS) for o in orders]
    return FixedIntents({2000 * MS: tuple(orders)}, range(1000 * MS, 4000 * MS, 1000 * MS))


def aligned(row, ledger):
    """比较给出的预留变动须与账本当时的逐次占用相同。"""
    path = dict(row["reservation"])
    held = 0
    for at, amount in ledger.held[row["intent"]["intent_id"]].items():
        held = path.get(at, held)
        assert held == amount
    assert (row["released_at_ns"] is None) == bool(held)


def test_两端都成交时不列差异(both):
    got = compare_edges(*both(4))
    assert (got["orders"], got["decisions"], got["decisions_differing"], got["differing"]) == (1, 3, 0, [])
    assert got["late"]["valid_runs"] == got["early"]["valid_runs"] == {TICKER: [[1, 3]]}
    assert got["late"]["trace_sha256"] != "" and got["late"]["rules_events_sha256"] != got["early"]["rules_events_sha256"]


def test_只有释放时刻不同也列出(both):
    """改到 3 秒：早端恰在 3 秒收盘，晚端要到改动的区间结束才终结。"""
    (row,) = compare_edges(*both(3))["differing"]
    assert (row["intent_id"], row["late"]["intent"]["market"]["ticker"]) == ("i1", TICKER)
    assert row["fields"] == ["ended_at_ns", "end_received_at_ns", "reservation", "released_at_ns"]
    assert (row["early"]["ended_at_ns"], row["late"]["ended_at_ns"]) == (3000 * MS, 3001 * MS + 1)
    assert [row[e]["released_at_ns"] - row[e]["ended_at_ns"] for e in ("late", "early")] == [30 * MS] * 2
    assert row["late"]["filled_e2"] == row["early"]["filled_e2"] == 200


def test_成交分歧两端并列_不择优(both):
    """改到 2 秒：晚端先成交一半，早端到达时已收盘。"""
    got = compare_edges(*both(2))
    (row,) = got["differing"]
    assert row["fields"] == ["fills", "filled_e2", "yes_notional_e6", "end", "ended_at_ns", "end_received_at_ns", "reservation", "released_at_ns"]
    assert [(row[e]["filled_e2"], row[e]["yes_notional_e6"], row[e]["end"]) for e in ("late", "early")] == [(200, 200 * 5400, "cancelled"), (0, 0, "rejected")]
    assert (got["late"]["valid_runs"], got["early"]["valid_runs"]) == ({TICKER: [[1, 3]]}, {TICKER: []})  # 早端自 1 秒后即收盘，有效决策不同也要看得见
    assert not {"best", "worst", "pnl"} & got.keys()


def test_空仓时仍列出两端各自的有效决策(both):
    """没有委托可比，规则不同带来的有效决策差别仍须看得见，分母不变。"""
    got = compare_edges(*both(2, strategy=lambda edge: NeverTrade()))
    assert (got["orders"], got["differing"], got["decisions"], got["decisions_differing"]) == (0, [], 3, 0)
    assert (got["late"]["valid_runs"], got["early"]["valid_runs"]) == ({TICKER: [[1, 3]]}, {TICKER: []})


def test_不是同一样本的两端或记录不可核对时拒绝(both):
    late, early = both(2)
    for args, reason in (((early, late), "早晚两端"), ((late, late), "早晚两端"), ((late, both(2, seed=2)[1]), "不是同一样本"), ((late, both(3)[1]), "不是同一份"),
                         ((late, (early[0], late[1], early[2])), "不属于这次运行"), (both(2, bound=False), "早晚两端"), ((late, (early[0], {}, early[2])), "同源记录")):  # fmt: skip
        with pytest.raises(Unverified, match=reason):
            compare_edges(*args)


@pytest.mark.parametrize("seed", range(6))
def test_回报重复送达不重复计量_时刻取首次(both, seed):
    """G4-EDGE-170-01：每条回报送三遍，抖动使各遍先后不定。"""
    late, early = both(2, seed=seed, venue_type=RepeatAll, jitter_ns=20 * MS)
    (row,) = compare_edges(late, early)["differing"]
    assert [(row[e]["filled_e2"], row[e]["yes_notional_e6"], len(row[e]["fills"])) for e in ("late", "early")] == [(200, 1_080_000, 1), (0, 0, 0)]
    for e, (r, *_) in (("late", late), ("early", early)):
        ledger = both.ledgers[id(r)]
        ends = [t["at_ns"] for t in r.trace if t["type"] == "report" and t["report"]["kind"] in ("closed", "rejected")]
        assert row[e]["end_received_at_ns"] == ends[0]
        conserved(ledger)
        aligned(row[e], ledger)


def splitting(change):
    """把一笔成交拆成两条回报，change 给出第二条的成交内容。"""

    class Split(SimVenue):
        def on_submission(self, submission, at_ns):
            out = []
            for r in super().on_submission(submission, at_ns):
                if isinstance(r.body, Fill):
                    half = replace(r.body, count_e2=100)
                    out += [replace(r, body=half), replace(r, report_id=r.report_id + "-b", body=change(half))]
                else:
                    out.append(r)
            return out

    return Split


def test_同价同量而成交号不同的两笔都保留(both):
    got = compare_edges(*both(2, venue_type=splitting(lambda f: replace(f, fill_id=f.fill_id + "-b", exec_seq=f.exec_seq + 1))))
    late = got["differing"][0]["late"]
    assert (late["filled_e2"], late["yes_notional_e6"], [f["count_e2"] for f in late["fills"]]) == (200, 1_080_000, [100, 100])


def test_同一成交号内容不同时拒绝(both):
    with pytest.raises(Unverified, match="异常|不一致"):
        compare_edges(*both(2, venue_type=splitting(lambda f: replace(f, yes_price_e4=5300))))


def test_末笔成交迟到时收到终态不算释放预留(both):
    """G4-EDGE-170-02：终态先到而成交未入账，账本仍占用预留，归零要等成交入账。"""
    seen = set()
    for seed in range(12):
        runs = both(3, seed=seed, jitter_ns=20 * MS, strategy=lambda edge: at_two(intent(count=400)))
        for (r, *_), row in zip(runs, rows(runs), strict=True):
            aligned(row, both.ledgers[id(r)])
            order = [t["report"]["kind"] for t in r.trace if t["type"] == "report" and t["report"]["kind"] in ("fill", "closed")]
            seen.add(tuple(order))
            fill_at = next(t["at_ns"] for t in r.trace if t["type"] == "report" and t["report"]["kind"] == "fill")
            assert row["released_at_ns"] == max(fill_at, row["end_received_at_ns"])
    assert seen == {("fill", "closed"), ("closed", "fill")}


def rows(runs):
    """两端全部委托的明细，不论有无差异。"""
    return [next(iter(_orders(*run).values())) for run in runs]


def test_成交先耗尽预留时释放早于收到终态(both):
    early_release = 0
    for seed in range(8):
        runs = both(3, seed=seed, jitter_ns=20 * MS, strategy=lambda edge: at_two(intent(count=200)))
        for (r, *_), row in zip(runs, rows(runs), strict=True):
            aligned(row, both.ledgers[id(r)])
            assert row["filled_e2"] == 200
            early_release += row["released_at_ns"] < row["end_received_at_ns"]
    assert early_release


@pytest.mark.parametrize("field, change", [
    ("intent.outcome_side", lambda i: replace(i, outcome_side="no")),
    ("intent.count_e2", lambda i: replace(i, count_e2=300)),
    ("intent.limit_yes_e4", lambda i: replace(i, limit_yes_e4=5200)),
    ("intent.market", lambda i: replace(i, market=replace(i.market, ticker="SYN-OTHER"))),
])  # fmt: skip
def test_同号而内容不同的委托逐字段列出(both, field, change):
    """G4-EDGE-170-03：两端都没有成交、到达时刻相同，也不能当作没有差别或只说到达时刻不同。"""
    base = intent(count=200)
    base = replace(base, limit_yes_e4=5300)

    def made(edge):  # 配置相同，只是所见不同而给出不同的委托
        s = at_two(base if edge is Edge.LATE else change(base))
        s.config = {}
        return s

    (row,) = compare_edges(*both(4, strategy=made))["differing"]
    assert field in row["fields"] and not {"arrived_at_ns", "submitted_at_ns", "filled_e2"} & set(row["fields"])
    assert row["late"]["intent"] != row["early"]["intent"]


def test_事实不是这次运行留下的或没有留下摘要时拒绝(both):
    late, early = both(2)
    for other in (early[2], [], late[2][:-1]):
        with pytest.raises(Unverified, match="不是这次运行留下的"):
            compare_edges((*late[:2], other), early)
    with pytest.raises(Unverified, match="没有留下账户事实"):
        compare_edges(*both(2, account_type=LedgerAccount))


def test_内容与余额都相同而只有释放时刻不同的事实互换时拒绝(both):
    """G4-EDGE-170-05：同一挂单零成交、最终撤销，只有终态送达的时刻不同。"""
    order = replace(intent(count=200, tif="gtc"), limit_yes_e4=5300)
    (a, early), (b, _) = (both(4, seed=n, jitter_ns=20 * MS, strategy=lambda edge: at_two(order)) for n in (1, 2))
    one, two = (both.ledgers[id(run[0])] for run in (a, b))
    (x,), (y,) = ([e.at_ns for e in book.entries if e.cause_type == "release"] for book in (one, two))
    assert one.snapshot() == two.snapshot() and x != y
    compare_edges(a, early)  # 正配不受影响
    (row,) = rows([a])
    assert (row["filled_e2"], row["hold"], row["released_at_ns"]) == (0, "released", x)
    with pytest.raises(Unverified, match="不是这次运行留下的"):
        compare_edges((*a[:2], b[2]), early)


def test_只有费率不同的事实互换时拒绝(both, monkeypatch):
    """G4-EDGE-170-07：同一挂单、同时送达、零成交、没有缩量，冻结额却不同。"""
    order = replace(intent(count=200, tif="gtc"), limit_yes_e4=5300)
    b, _ = both(4, strategy=lambda edge: at_two(order))
    monkeypatch.setattr(simple, "FEE", replace(simple.FEE, taker_rate="0"))
    a, early = both(4, strategy=lambda edge: at_two(order))
    (x,), (y,) = rows([a]), rows([b])
    assert {k for k in x if x[k] != y[k]} == {"reservation", "peak_reserved_e6"} and x["reservation"][0][1] < y["reservation"][0][1]
    with pytest.raises(Unverified, match="不是这次运行留下的"):
        compare_edges((*a[:2], b[2]), early)


def test_缩量后送出量相同而申请量不同时拒绝():
    def facts(count):
        return [(CashMove(ENV, "deposit", "external_flow", 0, 1_200_000, "synthetic"), 0), (Reserve(intent(count=count), (simple.FEE,), True, "i1"), 1000 * MS)]

    def book(rows):
        out = Book(ENV, 100, False)
        for fact, at in rows:
            out.apply(fact, at)
        return out

    one, two = book(facts(400)), book(facts(600))
    assert one.entries == two.entries and one.order("i1") == two.order("i1") and 0 < one.order("i1").approved_e2 < 400
    record = {"ledger": ledger_row(one, facts(400))}
    assert _replayed(record, facts(400))[0].intents()["i1"].count_e2 == 400
    with pytest.raises(Unverified, match="不是这次运行留下的"):
        _replayed(record, facts(600))


def held_position(side, *later):
    """2 秒先建仓 200（side 一侧）并了结，再下 later 各单：(决策秒, 名称, 方向, 限价, 数量, 类型)。"""
    limit = {"yes": 5500, "no": 4900}
    plan = {}
    for second, name, where, price, count, tif in ((2, "open", side, limit[side], 200, "ioc"), *later):
        i = intent(name, count, tif)
        plan.setdefault(second * 1000 * MS, []).append(
            replace(i, market=replace(i.market, ticker=TICKER), outcome_side=where, limit_yes_e4=price, decided_at_ns=second * 1000 * MS, valid_until_ns=5500 * MS)
        )
    return FixedIntents({at: tuple(v) for at, v in plan.items()}, range(1000 * MS, 6000 * MS, 1000 * MS))


@pytest.mark.parametrize("side, other, cross, rest", [("yes", "no", 4900, 5300), ("no", "yes", 5500, 5100)])
@pytest.mark.parametrize("fills", [True, False])
def test_唯一的纯平仓单从未占用预留(both, side, other, cross, rest, fills):
    """G4-EDGE-170-04：成交或撤销都没有预留分录，不是错账，也不能编出释放时刻。"""
    close = (3, "close", other, cross if fills else rest, 200, "ioc" if fills else "gtc")
    runs = both(8, end_s=6, strategy=lambda edge: held_position(side, close))
    assert compare_edges(*runs)["orders"] == 2
    for run in runs:
        row = _orders(*run)["close"]
        assert (row["filled_e2"], row["end"] is not None) == (200 if fills else 0, True)
        assert (row["reservation"], row["hold"], row["released_at_ns"]) == ([], "never", None)


@pytest.mark.parametrize("side, other, rest", [("yes", "no", 5300), ("no", "yes", 5100)])
def test_后来另有挂单时平仓单才首次占用(both, side, other, rest):
    """首次占用晚于送出，时刻取第二张单预留之时。"""
    runs = both(8, end_s=6, strategy=lambda edge: held_position(side, (3, "close", other, rest, 200, "gtc"), (4, "more", other, rest, 100, "gtc")))
    for run in runs:
        row = _orders(*run)["close"]
        assert row["submitted_at_ns"] == 3000 * MS and row["reservation"][0][0] == 4000 * MS and row["reservation"][0][1] > 0
        assert row["hold"] == "released" and row["released_at_ns"] >= 4000 * MS
        aligned(row, both.ledgers[id(run[0])])
    compare_edges(*runs)


def test_运行结束时仍未终结的委托显示仍占用(both):
    order = replace(intent(count=200, tif="gtc"), limit_yes_e4=5300)
    for result, _, facts in both(8, strategy=lambda edge: at_two(order)):
        cut = replace(result, trace=tuple(t for t in result.trace if t["type"] != "report"))
        book = Book(ENV, 100, False)
        for fact, at in facts[:2]:
            book.apply(fact, at)
        row = _orders(cut, {"ledger": ledger_row(book, facts[:2])}, facts[:2])["i1"]
        assert (row["hold"], row["released_at_ns"], row["end"]) == ("held", None, None)


@pytest.mark.parametrize("count, filled", [(400, 200), (200, 200)])
def test_正式账户所存的事实可直接核对(desk, count, filled):  # noqa: F811
    """经 OMS 入账，抖动使终态与成交先后不定。全部成交时 OMS 以末笔成交记终态，可以早于终态回报。"""
    seen, earlier = set(), 0
    for name in ("i1", "i2", "i3", "i4", "i5", "i6"):  # 抖动随委托号而变
        account = desk()
        r, _ = official.run(account, {official.SEE: (replace(official.intent(name=name), count_e2=count),)}, latency=LatencyModel(10 * MS, 40 * MS, 30 * MS, jitter_ns=20 * MS))
        row = _orders(r, {"ledger": ledger_row(account.ledger, account.facts())}, account.facts())[name]
        seen.add(next(t["report"]["kind"] for t in r.trace if t["type"] == "report" and t["report"]["kind"] in ("fill", "closed")))
        earlier += row["released_at_ns"] < row["end_received_at_ns"]
        assert (row["filled_e2"], row["hold"]) == (filled, "released")
    assert seen == {"fill", "closed"} and bool(earlier) == (count == filled)


def test_漏掉后续改判或到账时拒绝_重送不影响(desk):  # noqa: F811
    """G4-EDGE-170-08：初判、同号重送、同刻送达的两版、改判与再到账，删去任一条真正的事实都不再是这次运行。"""
    hour, at = official.H, official.T0 + 7 * official.H
    kinds = [(Kind.RESULT, 0, at), (Kind.RESULT, 0, at + 1), (Kind.FUNDS_AVAILABLE, 0, at + 2), (Kind.RESULT_CORRECTION, 1, at + hour), (Kind.RESULT_CORRECTION, 2, at + hour), (Kind.FUNDS_AVAILABLE, 2, at + hour + 1)]
    life = [
        official.ev(n, at - hour, kind, SettlementPaid(ENV, official.TICKER, rev, at - hour, "paid") if kind is Kind.FUNDS_AVAILABLE
                    else Determination(ENV, official.TICKER, rev, 10_000 if rev != 1 else 0, at - hour, "result"), "life", seen)
        for n, (kind, rev, seen) in enumerate(kinds, 1)
    ]  # fmt: skip
    account = desk()
    r, _ = official.run(account, events=[official.BOOK, *life])
    facts = account.facts()
    record = {"ledger": ledger_row(account.ledger, facts)}
    assert sum(t["type"] == "account_event" for t in r.trace) == 6
    settled = [n for n, (f, _) in enumerate(facts) if isinstance(f, (Determination, SettlementPaid))]
    assert len(settled) == 5  # 重送的一条不另入账
    assert _orders(r, record, facts)["i1"]["filled_e2"] == 200
    for n in settled:
        with pytest.raises(Unverified, match="不是这次运行留下的"):
            _orders(r, record, facts[:n] + facts[n + 1 :])


class Broken(NeverTrade):
    """指明的决策序号上抛错，其余不交易；另可按指定龄期上限查询盘口。"""

    def __init__(self, bad=(), age=None):
        super().__init__()
        self.bad, self.age, self.config = bad, age, {}

    def decide(self, clock, state, account, params):
        if self.age:
            state.as_of((ENV, "book", TICKER), max_age_ns=self.age)
        if clock.decision_index in self.bad:
            raise KeyError("x")
        return super().decide(clock, state, account, params)


@pytest.mark.parametrize("late, early", [((1,), (1,)), ((1, 2), ()), ((), (2,)), ((), ())])
def test_策略出错分端列明_不显示成没有分歧(both, late, early):
    """G4-EDGE-170-09：两端同错时委托与决策差异都为零，也须看得见。早端始终没有有效规则，这本身不算问题。"""
    got = compare_edges(*both(2, strategy=lambda edge: Broken(late if edge is Edge.LATE else early)))
    for name, bad in (("late", late), ("early", early)):
        assert got[name]["strategy_errors"] == [[n, "strategy_error:KeyError"] for n in bad]
    assert got["decisions_differing"] == len(set(late) ^ set(early)) and got["orders"] == 0
    assert got["attribution"] == ("blocked" if late or early else "unproven")
    assert got["early"]["valid_runs"] == {TICKER: []} and got["decisions"] == 3


def test_策略实际用的龄期上限与登记不同时列明(both):
    got = compare_edges(*both(4, strategy=lambda edge: Broken(age=5000 * MS), max_age_ns=9000 * MS))
    assert [got[e]["other_ages_ns"] for e in ("late", "early")] == [[5000 * MS]] * 2 and got["late"]["strategy_errors"] == [] and got["attribution"] == "blocked"
    got = compare_edges(*both(4, strategy=lambda edge: Broken(age=9000 * MS), max_age_ns=9000 * MS))
    assert [got[e]["other_ages_ns"] for e in ("late", "early")] == [[]] * 2 and got["attribution"] == "unproven"


def test_零延迟下同刻冻结后归零仍看得到峰值(both):
    """G4-EDGE-170-10。"""
    for run in both(8, strategy=lambda edge: at_two(intent(count=200)), latency=(0, 0, 0)):
        row = _orders(*run)["i1"]
        assert {at for at, _ in row["reservation"]} == {2000 * MS} and row["reservation"][-1][1] == 0
        assert row["peak_reserved_e6"] == row["reservation"][0][1] > 0 and row["hold"] == "released"


def test_同刻先释放再冻结_与从未占用可区分():
    def order(name, side, price, tif="gtc"):
        return Reserve(replace(intent(name, 200, tif), outcome_side=side, limit_yes_e4=price), (simple.FEE,), False, name)

    book, t = Book(ENV, 100, False), 1000 * MS
    opening = simple.FillBooking(Fill(ENV, "f", "open", "KXSYN-A", "yes", 5400, 200, "taker", t, 1, "f"), simple.FEE)
    for fact, at in ((CashMove(ENV, "d", "external_flow", 0, CASH, "d"), 0), (order("open", "yes", 5500, "ioc"), t), (opening, t), (OrderClosed(ENV, "open", 200, "filled", "c"), t),
                     (order("close", "no", 5300), t + 1), (order("b", "no", 5300), t + 2), (OrderClosed(ENV, "b", 0, "cancelled", "c"), t + 3), (order("d", "no", 5300), t + 3)):  # fmt: skip
        assert book.apply(fact, at).status == "applied"
    held = _held(book.entries)
    a, b, c = held["close"]
    assert [x[0] for x in (a, b, c)] == [t + 2, t + 3, t + 3] and a[1] == c[1] > b[1] == 0
    assert "close" not in _held([e for e in book.entries if e.at_ns <= t + 1])
