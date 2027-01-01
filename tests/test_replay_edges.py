"""同一样本取规则变更的早晚两端各跑一遍后的逐单比较。全部为合成数据。"""

import pytest
import test_replay_full_chain as chain
from test_book import store  # noqa: F401 夹具
from test_contracts import Tape, common
from test_replay_book_chain import quiet_until, recorded_for
from test_replay_chain import ENV, MS, LedgerAccount
from test_replay_full_chain import TICKER
from test_sim_contracts import RestWhenDiscovered, shortened

from kqr.replay.api import LatencyModel, TiePolicy
from kqr.replay.baselines import NeverTrade
from kqr.replay.edges import compare_edges
from kqr.replay.engine import ReplayConfig
from kqr.replay.provenance import Unverified, replay_from_books
from kqr.sim.contracts import Edge, ExchangeRules, VisibleContracts
from kqr.sim.evidence import Grade
from kqr.sim.venue import SimVenue


@pytest.fixture
def both(store):  # noqa: F811
    books = store(recorded_for(TICKER, lambda t: quiet_until(t, 8, 2, TICKER)))

    def go(close_s, seed=1, edges=(Edge.LATE, Edge.EARLY), bound=True, strategy=RestWhenDiscovered):
        """收盘原为 5 秒，3 秒时发出改动，改为 close_s 秒。委托 2.05 秒到达，先成交一半，余量挂单。"""
        t = Tape()
        t.markets(0, common({**chain.ROW, "close_time": "1970-01-01T00:00:05Z"}, exchange_index=0), series="SYNHIGH")
        rows = [{**r, "received_at_ns": 1500 * MS if r.get("path") == "/markets" else 0} for r in t.rows]
        contracts = chain.table(shortened(rows, 3000, 7500, close_s), approvals=chain.APPROVED)
        config = ReplayConfig(ENV, 1000 * MS, 4000 * MS, 1000 * MS, LatencyModel(10 * MS, 40 * MS, 30 * MS), TiePolicy.ADVERSE_FIRST, seed, {}, {"contract": "1" * 64}, "test")
        out = []
        for edge in edges:
            rules = ExchangeRules(contracts, ENV, [TICKER], edge)
            venue = SimVenue.from_contracts(rules, lambda *_: Grade.C, gtc="rest") if bound else SimVenue(data_environment=ENV, rules=rules.rules, grade=lambda *_: Grade.C, gtc="rest")
            out.append(replay_from_books(config, books.root, books.manifest["books_sha256"], [TICKER], 8000 * MS, [], {"contract": VisibleContracts(contracts)}, strategy(), venue, LedgerAccount()))
        return out

    return go


def test_两端都成交时不列差异(both):
    got = compare_edges(*both(4))
    assert (got["orders"], got["decisions"], got["decisions_differing"], got["differing"]) == (1, 3, 0, [])
    assert got["late"]["valid_runs"] == got["early"]["valid_runs"] == {TICKER: [[1, 3]]}
    assert got["late"]["trace_sha256"] != "" and got["late"]["rules_events_sha256"] != got["early"]["rules_events_sha256"]


def test_只有释放时刻不同也列出(both):
    """改到 3 秒：早端恰在 3 秒收盘，晚端要到改动的区间结束才终结。"""
    (row,) = compare_edges(*both(3))["differing"]
    assert (row["request_id"], row["market"], row["fields"]) == ("i1", TICKER, ["ended_at_ns", "released_at_ns"])
    assert (row["early"]["ended_at_ns"], row["late"]["ended_at_ns"]) == (3000 * MS, 3001 * MS + 1)
    assert [row[e]["released_at_ns"] - row[e]["ended_at_ns"] for e in ("late", "early")] == [30 * MS] * 2
    assert row["late"]["filled_e2"] == row["early"]["filled_e2"] == 200


def test_成交分歧两端并列_不择优(both):
    """改到 2 秒：晚端先成交一半，早端到达时已收盘。"""
    got = compare_edges(*both(2))
    (row,) = got["differing"]
    assert row["fields"] == ["filled_e2", "yes_notional_e6", "end", "ended_at_ns", "released_at_ns"]
    assert [(row[e]["filled_e2"], row[e]["yes_notional_e6"], row[e]["end"]) for e in ("late", "early")] == [(200, 200 * 5400, "cancelled"), (0, 0, "rejected")]
    assert (got["late"]["valid_runs"], got["early"]["valid_runs"]) == ({TICKER: [[1, 3]]}, {TICKER: []})  # 早端自 1 秒后即收盘，有效决策不同也要看得见
    assert not {"best", "worst", "pnl"} & got.keys()


def test_空仓时仍列出两端各自的有效决策(both):
    """没有委托可比，规则不同带来的有效决策差别仍须看得见，分母不变。"""
    got = compare_edges(*both(2, strategy=NeverTrade))
    assert (got["orders"], got["differing"], got["decisions"], got["decisions_differing"]) == (0, [], 3, 0)
    assert (got["late"]["valid_runs"], got["early"]["valid_runs"]) == ({TICKER: [[1, 3]]}, {TICKER: []})


def test_不是同一样本的两端或记录不可核对时拒绝(both):
    late, early = both(2)
    for args, reason in (((early, late), "早晚两端"), ((late, late), "早晚两端"), ((late, both(2, seed=2)[1]), "不是同一样本"), ((late, both(3)[1]), "不是同一份"),
                         ((late, (early[0], late[1])), "不属于这次运行"), (both(2, bound=False), "早晚两端"), ((late, (early[0], {})), "同源记录")):  # fmt: skip
        with pytest.raises(Unverified, match=reason):
            compare_edges(*args)
