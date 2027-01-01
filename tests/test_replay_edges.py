"""同一样本取规则变更的早晚两端各跑一遍后的逐单比较。全部为合成数据。"""

from dataclasses import replace

import pytest
import test_replay_full_chain as chain
from test_book import store  # noqa: F401 夹具
from test_contracts import Tape, common
from test_replay_book_chain import quiet_until, recorded_for
from test_replay_chain import ENV, MS, LedgerAccount, RepeatAll, conserved, intent
from test_replay_full_chain import TICKER
from test_sim_contracts import RestWhenDiscovered, shortened

from kqr.ledger.types import Fill
from kqr.replay.api import LatencyModel, TiePolicy
from kqr.replay.baselines import FixedIntents, NeverTrade
from kqr.replay.edges import _orders, compare_edges
from kqr.replay.engine import ReplayConfig
from kqr.replay.provenance import Unverified, replay_from_books
from kqr.sim.contracts import Edge, ExchangeRules, VisibleContracts
from kqr.sim.evidence import Grade
from kqr.sim.venue import SimVenue


class Watched(LedgerAccount):
    """每次送达之后另记账本当时为各单占用的预留，用来与比较结果逐时对齐。"""

    def __init__(self):
        super().__init__()
        self.ledger.held = {}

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

    def go(close_s, seed=1, edges=(Edge.LATE, Edge.EARLY), bound=True, strategy=lambda edge: RestWhenDiscovered(), venue_type=SimVenue, jitter_ns=0):
        """收盘原为 5 秒，3 秒时发出改动，改为 close_s 秒。委托 2.05 秒到达，先成交一半，余量挂单。"""
        t = Tape()
        t.markets(0, common({**chain.ROW, "close_time": "1970-01-01T00:00:05Z"}, exchange_index=0), series="SYNHIGH")
        rows = [{**r, "received_at_ns": 1500 * MS if r.get("path") == "/markets" else 0} for r in t.rows]
        contracts = chain.table(shortened(rows, 3000, 7500, close_s), approvals=chain.APPROVED)
        config = ReplayConfig(ENV, 1000 * MS, 4000 * MS, 1000 * MS, LatencyModel(10 * MS, 40 * MS, 30 * MS, jitter_ns=jitter_ns), TiePolicy.ADVERSE_FIRST, seed, {}, {"contract": "1" * 64}, "test")
        out = []
        for edge in edges:
            rules = ExchangeRules(contracts, ENV, [TICKER], edge)
            venue = venue_type.from_contracts(rules, lambda *_: Grade.C, gtc="rest") if bound else SimVenue(data_environment=ENV, rules=rules.rules, grade=lambda *_: Grade.C, gtc="rest")
            account = Watched()
            pair = replay_from_books(config, books.root, books.manifest["books_sha256"], [TICKER], 8000 * MS, [], {"contract": VisibleContracts(contracts)}, strategy(edge), venue, account)
            out.append((*pair, account.ledger))
        return out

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
    for e, (r, _, ledger) in (("late", late), ("early", early)):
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
        for (r, _, ledger), row in zip(runs, rows(runs), strict=True):
            aligned(row, ledger)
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
        for (_, _, ledger), row in zip(runs, rows(runs), strict=True):
            aligned(row, ledger)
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


def test_账本与运行不配对时拒绝(both):
    late, early = both(2)
    for book in (early[2], LedgerAccount().ledger):
        with pytest.raises(Unverified, match="账本"):
            compare_edges((*late[:2], book), early)
