"""G2 盘口重建：断档失效与恢复、标准层输出、按决策时刻查询。全部为合成数据。"""

import copy
import json
import os
import random
import shutil
import subprocess
import sys
from bisect import bisect_right
from collections import Counter
from dataclasses import replace
from itertools import islice
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from helpers import Tape
from replay_stubs import StubAccount, StubVenue, buy, visible_books

import kqr
from kqr.book.build import main, write_books
from kqr.book.rebuild import rebuild_rows
from kqr.book.rules import BUILDER_SHA256, builder_files, builder_sha256
from kqr.book.store import BookStore, StoreInvalid
from kqr.core.canonical import digest
from kqr.ingest.segments import SegmentStore
from kqr.replay.api import LatencyModel, TiePolicy
from kqr.replay.baselines import FixedIntents
from kqr.replay.engine import ReplayConfig, replay
from kqr.replay.timeline import book_events, by_stream, exchange_line
from kqr.standard.continuity import judge_frames, ordered
from kqr.standard.quality import quality_report
from kqr.standard.trades import merge_trades

M1, M2 = "SYN-M1", "SYN-M2"
S = 10**9
LEVELS = {"yes": [["0.4000", "10.00"]], "no": [["0.5000", "5.00"]]}
EVIDENCE = "e" * 64  # 合成输入的证据摘要


class Books(Tape):
    """双侧盘口。unified 与订阅元数据一致：NO 侧以 YES 价还是 NO 价报出。"""

    def open(self, t, conn="c1", markets=(M1, M2), sub="a", unified=False):
        self.add(t, "ws_open", conn, subscription={"market_tickers": list(markets), "use_yes_price": unified}, subscription_id=sub, book_command_id=1)
        self.frame(t, {"type": "subscribed", "id": 1, "msg": {"channel": "orderbook_delta", "sid": 1}}, conn)
        return self

    def snap(self, t, seq, m=M1, conn="c1", levels=LEVELS):
        body = {"market_ticker": m, "clock": seq, **{f"{k}_dollars_fp": v for k, v in levels.items() if v}}
        return self.frame(t, {"type": "orderbook_snapshot", "sid": 1, "seq": seq, "msg": body}, conn)

    def delta(self, t, seq, m=M1, conn="c1", d="1.00", price="0.4000", side="yes", **extra):
        body = {"market_ticker": m, "clock": seq, "price_dollars": price, "delta_fp": d, "side": side, "ts_ms": int(t * 1000), **extra}
        return self.frame(t, {"type": "orderbook_delta", "sid": 1, "seq": seq, "msg": body}, conn)

    def trade(self, t, trade_id, seq, m=M1, conn="c1", price="0.4100", count="2.00", **extra):
        body = {"trade_id": trade_id, "market_ticker": m, "yes_price_dollars": price, "count_fp": count, "taker_outcome_side": "yes", "ts_ms": int(t * 1000), **extra}
        return self.frame(t, {"type": "trade", "sid": 2, "seq": seq, "msg": body}, conn)

    def rest_trades(self, t, ids, path="/markets/trades"):
        rows = [{"trade_id": i, "ticker": M1, "yes_price_dollars": "0.4100", "count_fp": "2.00", "taker_outcome_side": "yes", "created_time": "1970-01-01T00:00:05Z"} for i in ids]
        rec = self.add(t, "rest_page", None, path=path, params={}, raw=json.dumps({"trades": rows}), raw_sha256="0" * 64)
        rec["source"] = "kalshi_rest"
        return rec


@pytest.fixture
def store(tmp_path):
    n = iter(range(10**6))

    def make(tape, damages=(), rows=None):
        out = tmp_path / str(next(n))
        write_books(tape.rows if rows is None else rows, out, damages, {"evidence_sha256": EVIDENCE})
        return BookStore(out)

    return make


TIES = 1000  # 同一纳秒收到的记录依次推迟 1 纳秒；查询放在整批之后


def ask(s, t, m=M1, max_age=None, tier="V2"):
    return s.as_of(("synthetic", "book", m), int(t * S) + TIES, max_age_ns=None if max_age is None else int(max_age * S), min_tier=tier)


def why(answer):
    return answer.reason, answer.detail


# ---- 建簿与时点 ----


def test_book_at_each_decision_time_uses_only_what_had_arrived(store):
    t = Books().open(0)
    snap = t.snap(1, 1)
    d1 = t.delta(2, 2)
    t.delta(3, 3, d="-11.00")
    s = store(t)
    assert why(ask(s, -1)) == ("not_yet_available", None)
    assert why(ask(s, 0.5)) == ("invalid_book", "awaiting_snapshot")
    first = ask(s, 1)
    assert (first.value.bids, first.value.asks) == (((4000, 1000),), ((5000, 500),))
    assert (first.evidence_id, first.available_at_ns, first.tier) == (snap["raw_ref"], S, "V1")
    second = ask(s, 2.9)
    assert second.value.bids == ((4000, 1100),) and second.evidence_id == d1["raw_ref"] and second.value.snapshot_ref == snap["raw_ref"]
    assert ask(s, 3).value.bids == () and ask(s, 3).value.asks == ((5000, 500),)


def test_bids_descend_and_asks_ascend(store):
    t = Books().open(0)
    t.snap(1, 1, levels={"yes": [["0.1000", "1.00"], ["0.3000", "2.00"], ["0.2000", "3.00"]], "no": [["0.1000", "1.00"], ["0.4000", "2.00"]]})
    v = ask(store(t), 1).value
    assert v.bids == ((3000, 200), (2000, 300), (1000, 100)) and v.asks == ((6000, 200), (9000, 100))


def test_later_and_never_give_the_same_reason(store):
    t = Books().open(0, markets=(M1,))
    t.snap(1, 1)
    s = store(t)
    assert ask(s, 0 - 1) == ask(s, 5, m="SYN-NEVER")


def test_age_counts_from_last_proof_of_continuity_not_last_change(store):
    """M1 安静，M2 的帧证明同一订阅连续。"""
    t = Books().open(0)
    t.snap(1, 1)
    t.snap(1, 2, M2)
    t.delta(50, 3, M2)
    s = store(t)
    a = ask(s, 55, max_age=10)
    assert a.ok and a.value.changed_at_ns == 1 * S and a.value.proved_at_ns == 50 * S
    assert why(ask(s, 61, max_age=10)) == ("stale", None)
    assert why(ask(s, 49, max_age=10)) == ("stale", None)


def test_crossed_book_is_not_tradable(store):
    t = Books().open(0)
    t.snap(1, 1)
    t.delta(2, 2, price="0.5500")
    t.delta(3, 3, price="0.5500", d="-1.00")
    s = store(t)
    assert why(ask(s, 2)) == ("invalid_book", "crossed_book") and ask(s, 3).ok


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), 5.0 * S, True, None, "5"])
def test_every_query_accepts_only_integer_nanoseconds(store, bad):
    """NaN 与任何数比较都为假，会越过二分查找与龄期检查，取到未来的簿或成交。"""
    t = Books().open(0, markets=(M1,))
    t.snap(1, 1)
    t.trade(6, "T1", 1)
    s, book = store(t), ("synthetic", "book", M1)
    for query in (
        lambda: s.as_of(book, bad, max_age_ns=None),
        lambda: s.as_of(("synthetic", "book", "SYN-NEVER"), bad, max_age_ns=None),
        lambda: s.certified_as_of(M1, bad),
        lambda: s.trades_as_of(M1, bad),
        lambda: s.exchange_changes(M1, bad, 9 * S),  # 调用时即拒绝，不等到取第一条
        lambda: s.exchange_changes(M1, 0, bad),
        lambda: s.update_times(M1, bad, 9 * S),
        lambda: s.update_times(M1, 0, bad),
    ) + (() if bad is None else (lambda: s.as_of(book, 5 * S, max_age_ns=bad), lambda: s.trades_as_of(M1, 5 * S, since_ns=bad))):  # fmt: skip
        with pytest.raises(ValueError, match="整数纳秒"):
            query()


def test_integer_boundaries_are_inclusive_at_the_decision_and_half_open_for_windows(store):
    t = Books().open(0, markets=(M1,))
    t.snap(1, 1)
    t.trade(6, "T1", 1)
    t.delta(8, 2)  # 证明快照所在时段连续
    s, book = store(t), ("synthetic", "book", M1)
    assert not s.as_of(book, S - 1, max_age_ns=0).ok and s.as_of(book, S, max_age_ns=0).ok
    assert s.trades_as_of(M1, 6 * S - 1) == () and len(s.trades_as_of(M1, 6 * S, since_ns=6 * S)) == 1
    assert s.trades_as_of(M1, 9 * S, since_ns=6 * S + 1) == ()
    assert S in s.update_times(M1, S, S + 1) and S not in s.update_times(M1, 0, S)
    first = next(s.exchange_changes(M1, S, S + 1))
    assert first.available_at_ns == S and not list(s.exchange_changes(M1, 0, S))


# ---- D2 断档、重连、旧连接 ----


def test_d2_gap_invalidates_every_market_and_each_waits_for_its_own_snapshot(store):
    t = Books().open(0)
    t.snap(1, 1)
    t.snap(1, 2, M2)
    t.delta(5, 4, M2)
    t.snap(7, 5, M1)
    t.delta(8, 6, M2)
    t.snap(9, 7, M2)
    s = store(t)
    assert ask(s, 4.9).ok and ask(s, 4.9, M2).ok
    assert why(ask(s, 5)) == why(ask(s, 5, M2)) == ("invalid_book", "awaiting_snapshot")
    assert ask(s, 7).ok and why(ask(s, 8, M2)) == ("invalid_book", "awaiting_snapshot") and ask(s, 9, M2).ok
    assert ask(s, 9, M2).value.bids == ((4000, 1000),)


def test_d2_reconnect_resets_and_late_frames_of_the_old_connection_are_isolated(store):
    t = Books().open(0)
    t.snap(1, 1)
    t.open(10, "c2")
    late = t.delta(11, 2, d="100.00")
    t.snap(12, 1, conn="c2")
    late2 = t.delta(13, 3, d="100.00")
    t.delta(14, 2, conn="c2")
    s = store(t)
    assert ask(s, 9).ok and why(ask(s, 10)) == ("invalid_book", "awaiting_snapshot") and not ask(s, 11).ok
    assert ask(s, 13).value.bids == ((4000, 1000),) and ask(s, 14).value.bids == ((4000, 1100),)
    assert {late["raw_ref"], late2["raw_ref"]} <= {r["raw_ref"] for r in s.table("quarantine")}


def test_closed_connection_invalidates_when_known(store):
    t = Books().open(0)
    t.snap(1, 1)
    t.add(20, "ws_close", reason="closed_1006")
    s = store(t)
    assert ask(s, 19).ok and why(ask(s, 20)) == ("invalid_book", "connection_closed")


def test_redundant_subscription_takes_over_without_mixing_deltas(store):
    t = Books().open(0, "c1", sub="a").open(0, "c2", sub="b")
    t.snap(1, 1, conn="c1")
    t.snap(1, 1, conn="c2")
    t.delta(2, 2, conn="c1")
    t.delta(2, 2, conn="c2")
    t.delta(5, 9, conn="c1")
    s = store(t)
    assert ask(s, 2).value.lane != ask(s, 5).value.lane
    assert ask(s, 2).value.bids == ask(s, 5).value.bids == ((4000, 1100),)


def test_determined_market_is_closed_not_empty(store):
    t = Books().open(0)
    t.snap(1, 1)
    t.frame(5, {"type": "market_lifecycle_v2", "sid": 3, "seq": 1, "msg": {"market_ticker": M1, "event_type": "determined"}})
    t.snap(6, 2, levels={})
    s = store(t)
    assert ask(s, 5).ok and why(ask(s, 6)) == ("invalid_book", "book_closed") == why(ask(s, 100))


def test_sudden_empty_snapshot_is_not_an_empty_book(store):
    t = Books().open(0)
    t.snap(1, 1)
    t.snap(5, 2, levels={})
    t.delta(9, 3)
    s = store(t)
    assert why(ask(s, 5)) == ("invalid_book", "empty_unexplained")
    assert ask(s, 9).value.bids == ((4000, 100),) and ask(s, 9).value.asks == ()


def test_conflicting_frame_counts_only_once_the_conflict_has_arrived(store):
    t = Books().open(0)
    t.snap(1, 1)
    t.delta(2, 2)
    t.delta(4, 2, d="9.00")
    s = store(t)
    assert ask(s, 3).value.bids == ((4000, 1100),) and why(ask(s, 4)) == ("invalid_book", "awaiting_snapshot")


def test_exact_redelivery_changes_nothing(store):
    t = Books().open(0)
    t.snap(1, 1)
    t.delta(2, 2)
    t.delta(3, 2, ts_ms=2000)
    assert ask(store(t), 3).value.bids == ((4000, 1100),)


@pytest.mark.parametrize("bad", [{"d": "-99.00"}, {"d": 1}, {"price": "1.0000"}, {"side": "maybe"}, {"d": "9" * 30 + ".00"}])
def test_impossible_delta_invalidates_only_that_market(store, bad):
    t = Books().open(0)
    t.snap(1, 1)
    t.snap(1, 2, M2)
    t.delta(3, 3, **bad)
    t.delta(4, 4, M2)
    t.snap(6, 5)
    s = store(t)
    assert why(ask(s, 3)) == ("invalid_book", "awaiting_snapshot") and ask(s, 4, M2).value.bids == ((4000, 1100),) and ask(s, 6).ok


def test_oversized_snapshot_is_rejected_without_stopping_the_rebuild(store):
    t = Books().open(0)
    t.snap(1, 1, levels={"yes": [["0.4000", "9" * 30]]})
    t.snap(2, 2)
    s = store(t)
    assert not ask(s, 1).ok and ask(s, 2).ok


@pytest.mark.parametrize("ts", [None, True, 1.5, "7", 10**30])
def test_unusable_source_time_is_left_empty(store, ts):
    t = Books().open(0)
    t.snap(1, 1)
    t.delta(2, 2, ts_ms=ts)
    v = ask(store(t), 2)
    assert v.ok and v.value.event_time_ns is None


def test_damaged_segment_blocks_until_a_new_snapshot(store):
    t = Books().open(0)
    t.snap(1, 1)
    t.open(30, "c2")
    t.snap(31, 1, conn="c2")
    s = store(t, damages=[{"name": "x-3.jsonl", "start_ns": 10 * S, "end_ns": 20 * S}])
    assert ask(s, 9).ok and why(ask(s, 10)) == why(ask(s, 29)) == ("invalid_book", "damaged_segment")
    assert why(ask(s, 30)) == ("invalid_book", "awaiting_snapshot") and ask(s, 31).ok


def test_damaged_segment_after_the_last_record_still_blocks(store):
    t = Books().open(0)
    t.snap(1, 1)
    assert why(ask(store(t, damages=[{"name": "x-3.jsonl", "start_ns": 10 * S, "end_ns": 20 * S}]), 15)) == ("invalid_book", "damaged_segment")


def test_damage_of_unknown_extent_refuses_to_build(tmp_path):
    with pytest.raises(ValueError, match="时段未知"):
        write_books(Books().open(0).rows, tmp_path / "o", [{"name": "x", "start_ns": None, "end_ns": None}])
    assert list(tmp_path.iterdir()) == []


def test_damage_is_placed_by_sequence_even_when_the_clock_stepped_back(store):
    t = Books().open(55)
    t.snap(56, 1)
    t.open(58, "c2")
    s = store(t, damages=[{"name": "x-3.jsonl", "start_ns": 50 * S, "end_ns": 52 * S}])
    assert why(ask(s, 57)) == ("invalid_book", "damaged_segment") == why(s.certified_as_of(M1, 57 * S))


def test_clock_stepping_back_never_makes_a_frame_visible_early(store):
    t = Books().open(0)
    t.snap(10, 1)
    t.delta(5, 2)
    s = store(t)
    assert ask(s, 9).reason and ask(s, 10).value.bids == ((4000, 1100),)


def test_one_clock_for_every_kind_of_record(store):
    """REST 页先在 20 秒收到，其后时钟回拨：盘口与逐笔都不得早于 20 秒可见。"""
    t = Books().open(0)
    t.snap(1, 1)
    t.rest_trades(20, ["A"])
    t.delta(12, 2)
    t.trade(12, "B", 1)
    s = store(t)
    assert ask(s, 15).value.bids == ((4000, 1000),) and ask(s, 20).value.bids == ((4000, 1100),)
    assert s.trades_as_of(M1, 15 * S) == () and len(s.trades_as_of(M1, 21 * S)) == 2


def test_backfilled_page_out_of_order_does_not_break_partitions(store):
    t = Books().open(0)
    t.trade(3700, "A", 1)
    t.rest_trades(3590, ["H"], path="/historical/trades")
    t.trade(3701, "B", 2)
    t.rest_trades(7300, ["I"], path="/historical/trades")
    assert [x.trade_id for x in store(t).trades_as_of(M1, 10**4 * S)] == ["A", "B"]


@pytest.mark.parametrize("raw", ['{"type":"x","v":1e99999999999999999999}', "[" * 200_000, '{"type":"orderbook_delta","sid":1,"seq":2e99999999999999999999}'])
def test_frame_that_defeats_the_parser_breaks_the_book_not_the_rebuild(store, raw):
    t = Books().open(0)
    t.snap(1, 1)
    bad = t.frame(2, raw)
    t.snap(3, 2)
    s = store(t)
    assert ask(s, 1).ok and not ask(s, 2).ok and ask(s, 3).ok and bad["raw_ref"] in {r["raw_ref"] for r in s.table("quarantine")}


def test_subscription_number_too_large_to_store_is_never_a_book(store):
    t = Books()
    t.add(0, "ws_open", subscription={"market_tickers": [M1], "use_yes_price": True}, subscription_id="a", book_command_id=1)
    t.frame(0, {"type": "subscribed", "id": 1, "msg": {"channel": "orderbook_delta", "sid": 2**64}})
    t.frame(1, {"type": "orderbook_snapshot", "sid": 2**64, "seq": 1, "msg": {"market_ticker": M1, "yes_dollars_fp": [["0.4000", "1.00"]]}})
    assert not ask(store(t), 1).ok


GOOD = {"market_tickers": [M1], "use_yes_price": True}


@pytest.mark.parametrize("bad", [
    {"subscription": None}, {"subscription": {}}, {"subscription": {**GOOD, "market_tickers": M1}}, {"subscription": {**GOOD, "market_tickers": [M1, None]}},
    {"subscription": {**GOOD, "market_tickers": []}}, {"subscription": {**GOOD, "use_yes_price": "false"}}, {"subscription": {"market_tickers": [M1]}},
    {"subscription": GOOD, "subscription_id": ""}, {"subscription": GOOD, "subscription_id": 1}, {"subscription": GOOD, "received_at_ns": None}, {"subscription": GOOD, "received_at_ns": -1},
])  # fmt: skip
def test_recorder_metadata_that_cannot_be_trusted_stops_the_rebuild(tmp_path, bad):
    t = Books()
    t.add(0, "ws_open", **bad)
    with pytest.raises(ValueError, match="字段不合法"):
        write_books(t.rows, tmp_path / "o")
    assert list(tmp_path.iterdir()) == []


# ---- D3 逐笔 ----


def test_d3_same_time_price_size_with_two_ids_plus_a_repeat_is_two_trades(store):
    t = Books().open(0)
    t.trade(5, "A", 1)
    t.trade(5, "B", 2)
    t.trade(6, "A", 3, ts_ms=5000)
    t.rest_trades(7, ["A"])
    s = store(t)
    got = s.trades_as_of(M1, 100 * S)
    assert [(x.trade_id, x.available_at_ns) for x in got] == [("A", 5 * S), ("B", 5 * S + 1)]  # 同一纳秒收到的，按采集次序推迟 1 纳秒
    assert len(list(s.table("trade_evidence"))) == 4


def test_trade_disputed_later_was_visible_before_the_dispute(store):
    t = Books().open(0)
    t.trade(5, "A", 1)
    t.trade(9, "A", 2, price="0.4200")
    s = store(t)
    assert len(s.trades_as_of(M1, 8 * S)) == 1 and s.trades_as_of(M1, 9 * S) == ()


def test_same_trade_id_in_two_markets_is_disputed_in_both(store):
    t = Books().open(0)
    t.trade(5, "A", 1)
    t.trade(9, "A", 2, m=M2)
    s = store(t)
    assert len(s.trades_as_of(M1, 8 * S)) == 1 and s.trades_as_of(M1, 9 * S) == s.trades_as_of(M2, 9 * S) == ()


def test_trade_frame_conflict_withdraws_only_from_when_it_is_known(store):
    t = Books().open(0)
    t.trade(5, "A", 1)
    t.trade(9, "B", 1)
    t.rest_trades(12, ["A"])
    s = store(t)
    ids = lambda at: [x.trade_id for x in s.trades_as_of(M1, at * S)]  # noqa: E731
    assert (ids(8), ids(9), ids(12)) == (["A"], [], ["A"])


def test_backfilled_trades_have_no_visible_time(store):
    t = Books().open(0)
    t.rest_trades(7, ["A"], path="/historical/trades")
    s = store(t)
    assert s.trades_as_of(M1, 100 * S) == () and [r["visibility_tier"] for r in s.table("trade_evidence")] == ["V3"]


@pytest.mark.parametrize("bad", [{"ts_ms": 123.5}, {"ts_ms": True}, {"ts_ms": None}, {"ts_ms": "5"}, {"ts_ms": 10**30}, {"count": "9" * 30}, {"price": "x"}, {"m": "\ud800"}, {"trade_id": "\ud800"}])
def test_bad_trade_is_quarantined_between_good_ones(store, bad):
    t = Books().open(0)
    t.trade(1, "A", 1)
    row = t.trade(2, **{"trade_id": "X", "seq": 2, **bad})
    t.trade(3, "B", 3)
    s = store(t)
    assert [x.trade_id for x in s.trades_as_of(M1, 9 * S)] == ["A", "B"]
    assert row["raw_ref"] in {r["raw_ref"] for r in s.table("quarantine")}


def test_block_trades_are_marked_and_since_bounds_the_window(store):
    t = Books().open(0)
    t.trade(1, "A", 1)
    t.trade(2, "B", 2, is_block_trade=True)
    s = store(t)
    assert [x.is_block_trade for x in s.trades_as_of(M1, 9 * S)] == [False, True]
    assert [x.trade_id for x in s.trades_as_of(M1, 9 * S, since_ns=2 * S)] == ["B"]


# ---- D5 方向 ----


def test_d5_native_no_bid_and_unified_axis_give_one_and_the_same_book(store):
    """NO 买 0.37 即 YES 卖 0.63；统一轴订阅直接报 0.63，不得再次反转。"""
    t = Books().open(0, "c1", sub="a", unified=False).open(0, "c2", sub="b", unified=True)
    yes = [["0.6000", "3.00"]]
    t.snap(1, 1, conn="c1", levels={"yes": yes, "no": [["0.3700", "4.00"]]})
    t.snap(1, 1, conn="c2", levels={"yes": yes, "no": [["0.6300", "4.00"]]})
    t.delta(2, 2, conn="c1", side="no", price="0.3700", d="1.50")
    t.delta(2, 2, conn="c2", side="no", price="0.6300", d="1.50")
    t.add(3, "ws_close", "c1", reason="x")
    s = store(t)
    native, unified = ask(s, 2).value, ask(s, 3).value
    assert native.lane != unified.lane
    assert (native.bids, native.asks) == (unified.bids, unified.asks) == (((6000, 300),), ((6300, 550),))
    rows = [(r["book_side"], r["yes_price_e4"], r["source_price_scale"], r["price_raw"]) for r in s.table("book_deltas")]
    assert rows == [("ask", 6300, "no_leg", "0.3700"), ("ask", 6300, "yes_leg", "0.6300")]


# ---- 事后判定与撮合 ----


def test_matching_refuses_a_book_later_shown_wrong_while_the_strategy_still_saw_it(store):
    t = Books().open(0)
    t.snap(1, 1)
    t.snap(10, 2, levels={"yes": [["0.4000", "7.00"]], "no": LEVELS["no"]})
    t.delta(12, 3)
    s = store(t)
    assert ask(s, 5).value.bids == ((4000, 1000),)
    assert why(s.certified_as_of(M1, 5 * S)) == ("invalid_book", "snapshot_mismatch")
    assert s.certified_as_of(M1, 11 * S).value.bids == ((4000, 700),)
    assert why(s.certified_as_of(M1, 12 * S)) == ("invalid_book", "unproven_tail")


def test_matching_checks_the_very_subscription_whose_book_it_uses(store):
    """a 路事后证明有错，b 路始终可信：撮合改用 b 路的簿，不能拿 b 路的结论为 a 路担保。"""
    t = Books().open(0, "c1", sub="a").open(0, "c2", sub="b")
    t.snap(1, 1, conn="c1")
    t.snap(1, 1, conn="c2", levels={"yes": [["0.4000", "7.00"]]})
    t.snap(10, 2, conn="c1", levels={"yes": [["0.4000", "7.00"]]})
    t.snap(10, 2, conn="c2", levels={"yes": [["0.4000", "7.00"]]})
    s = store(t)
    assert ask(s, 5).value.bids == ((4000, 1000),) and s.certified_as_of(M1, 5 * S).value.bids == ((4000, 700),)


def path(s, a=-1, b=1000, m=M1):
    return [(c.cause or c.book.bids, c.exchange_at_ns, c.available_at_ns) for c in s.exchange_changes(m, a * S, b * S)]


def test_exchange_line_orders_by_source_time_and_dates_a_gap_from_the_last_proof(store):
    t = Books().open(0)
    t.snap(1, 1)
    t.delta(5, 2, ts_ms=4000)
    t.delta(6, 3, ts_ms=4500)
    t.delta(9, 5, ts_ms=8000)
    t.snap(12, 6)
    t.delta(20, 7, M2)
    s = store(t)
    assert path(s) == [
        (((4000, 1000),), None, 1 * S),
        (((4000, 1100),), 4 * S, 5 * S),
        ("sequence_gap", 4_500_000_000, 9 * S),
        (((4000, 1000),), None, 12 * S),
        ("unproven_tail", 20 * S, 20 * S + 1),
    ]
    every = list(s.exchange_changes(M1, -S, 1000 * S))
    assert [c.seq for c in every] == [0, 1, 2, 3, 4] and list(s.exchange_changes(M1, 4 * S, 5 * S)) == every[1:3]
    assert {c.exchange_precision_ns for c in every if c.book and c.exchange_at_ns} == {10**6}


def test_source_time_stepping_back_never_brings_depth_forward_in_a_window(store):
    """后一条增量的来源时间更早。单看它会落进前一个窗口，而它的簿已含前一条，等于提前用到深度。"""
    t = Books().open(0)
    t.snap(1, 1)
    t.delta(5, 2, ts_ms=4000)
    t.delta(6, 3, ts_ms=3000)
    t.delta(7, 4, ts_ms=4000)  # 与第一条同一毫秒
    t.delta(9, 5, M2)
    s = store(t)
    assert path(s, 3, 4) == []
    assert path(s, 4, 5) == path(s)[1:4] == [(((4000, 1100),), 4 * S, 5 * S), (((4000, 1200),), 3 * S, 6 * S), (((4000, 1300),), 4 * S, 7 * S)]  # 原时刻保留


def test_snapshot_shares_the_window_of_the_delta_that_dates_it(store):
    """快照没有来源时间，收到时已含来源时间更早的变化，与随后的增量同进同出。"""
    t = Books().open(0)
    t.snap(5, 1)
    t.delta(6, 2, ts_ms=4900)
    t.delta(9, 3, M2)
    s = store(t)
    assert len(path(s, 4, 5)) == 2 and path(s, 5, 6) == []


def placed(changes):
    return exchange_line(by_stream(book_events(("synthetic", M1), changes)), False, Counter())


def times(p):
    return p.event.source_seq, p.earliest_ns, p.settled_ns


def depth_at(line, at):
    return max((p.event.source_seq for p in line if p.settled_ns <= at), default=-1)


@pytest.mark.parametrize("seed", range(6))
def test_windows_tile_the_whole_line_and_replay_to_the_same_depth(store, seed):
    t, r = noisy(seed), random.Random(seed)
    for rec in t.rows:
        msg = json.loads(rec["raw"]) if rec["kind"] == "ws_frame" else {}
        if msg.get("type") == "orderbook_delta":  # 来源时间随机回拨，同一内容回拨相同
            msg["msg"]["ts_ms"] = max(0, msg["msg"]["ts_ms"] - random.Random(rec["raw"]).choice([0, 0, 20, 900, 4000]))
            rec["raw"] = json.dumps(msg)
    s, end = store(t), 10**6 * S
    every = list(s.exchange_changes(M1, -S, end))
    whole = placed(every)
    assert [*map(times, whole)] == [*map(times, placed([replace(c, earliest_ns=None, settled_ns=None) for c in every]))]  # 与回放自己按全段推出的一致
    assert sum(b.exchange_at_ns < a.exchange_at_ns for a, b in zip(every, every[1:]) if a.exchange_at_ns and b.exchange_at_ns) > 2
    starts = sorted(p.earliest_ns for p in whole)
    for cut in r.sample(starts, 8) + [(a + b) // 2 for a, b in r.sample([*zip(starts, starts[1:])], 8)]:
        before, after = list(s.exchange_changes(M1, -S, cut)), list(s.exchange_changes(M1, cut, end))
        assert before + after == every
        assert len(before) == sum(x < cut for x in starts)
        assert [p for p in map(times, whole) if p[1] >= cut] == [*map(times, placed(after))]  # 只回放窗口，时刻与全段相同
        assert [p for p in map(times, whole) if p[1] < cut] == [*map(times, placed(before))]


@pytest.mark.parametrize("seed", range(3))
def test_two_readers_going_opposite_ways_answer_like_a_fresh_one(store, seed):
    """折叠结果缓存在读取实例内。来回查询、交错读取交易所线，答案都与只查一次的新实例逐档相同。"""
    t = noisy(seed)
    first = store(t)
    second = BookStore(first.root)
    asked = sorted({r["received_at_ns"] / S for r in t.rows})[::12]
    fresh = {at: everything(BookStore(first.root), at) for at in asked}
    line = list(BookStore(first.root).exchange_changes(M1, -S, 10**6 * S))
    going, coming = first.exchange_changes(M1, -S, 10**6 * S), second.exchange_changes(M1, -S, 10**6 * S)
    seen = [], []
    for up, down in zip(asked, reversed(asked), strict=True):
        assert (everything(first, up), everything(second, down), everything(first, down)) == (fresh[up], fresh[down], fresh[down])
        for out, it in zip(seen, (going, coming), strict=True):  # 读到一半的交易所线不受其间查询影响
            out.extend(islice(it, 3))
    assert [seen[0] + list(going), seen[1] + list(coming)] == [line, line]


def test_gap_then_untimed_snapshot_with_source_time_stepping_back_trades_nothing_inside_the_gap(store):
    """断档后的快照没有来源时间，随后的增量来源时间早于缺口起点。两者都不得把簿带回缺口之内。"""
    t = Books().open(0)
    t.snap(1, 1)
    t.delta(5, 2, ts_ms=4000)
    t.delta(9, 4, ts_ms=8000)  # 缺 3 号，缺口自 4 秒起
    t.snap(12, 5)
    t.delta(13, 6, ts_ms=3000)
    t.delta(14, 7, ts_ms=12500)
    t.delta(20, 8, M2)
    s = store(t)
    every = list(s.exchange_changes(M1, -S, 1000 * S))
    assert [c.cause or c.book.bids[0][1] for c in every] == [1000, "sequence_gap", 1000, 1100, 1200, "unproven_tail"]
    whole = placed(every)
    for cut in (4 * S, 5 * S, 9 * S, 12 * S, 13 * S):
        assert list(s.exchange_changes(M1, -S, cut)) + list(s.exchange_changes(M1, cut, 1000 * S)) == every
    known = every[1].available_at_ns
    assert (every[1].exchange_at_ns, known) == (4 * S, 9 * S)
    assert [p.event.source_seq for p in whole if p.earliest_ns < 12 * S] == [0, 1] and known == 9 * S  # 收到快照之前没有恢复的簿
    assert depth_at(whole, 4 * S + 1) == depth_at(whole, 12 * S) == 1


@pytest.mark.parametrize("policy", TiePolicy)
@pytest.mark.parametrize("cut", [5 * S, 10 * S, 12 * S])
def test_a_window_opening_inside_the_gap_trades_exactly_like_the_whole_line(store, cut, policy):
    """断档在 4 秒起、9 秒发现，恢复快照 12 秒收到。只取其后的窗口，失效事件在窗外。"""
    t = Books().open(0)
    t.snap(1, 1)
    t.delta(5, 2, ts_ms=4000)
    t.delta(9, 4, ts_ms=8000)
    t.snap(12, 5)
    t.delta(13, 6, ts_ms=3000, side="no", price="0.5000")
    t.delta(20, 7, side="no", price="0.5000")
    t.delta(30, 8, M2)
    s = store(t)
    whole, part = (list(s.exchange_changes(M1, a, 1000 * S)) for a in (-S, cut))
    assert whole[1].cause == "sequence_gap" and part == whole[2:]
    assert [*map(times, placed(part))] == [*map(times, placed(whole))][2:]
    at = [cut, 10 * S, 12 * S - 1, 12 * S, 12 * S + 1, 12 * S + 10**6, 20 * S - 1, 20 * S, 20 * S + 10**6]  # 含毫秒精度的两端
    config = ReplayConfig(environment="synthetic", start_ns=min(at), end_ns=40 * S, step_ns=1, latency=LatencyModel(0, 0, 0), tie_policy=policy,
                          seed=7, params={}, inputs={"book": "0" * 64}, code_version="test")  # fmt: skip
    got = [[fills(changes, a, config) for a in at] for changes in (whole, part)]
    assert got[0] == got[1]
    assert not any(n for a, n in zip(at, got[1], strict=True) if a < 12 * S) and got[1][5] > 0


def fills(changes, at, config):
    """一张 at 时刻到达的买单成交多少。"""
    events, venue = list(book_events(("synthetic", M1), changes)), StubVenue()
    r = replay(replace(config, start_ns=at, end_ns=at + 1), events, {"book": visible_books(events)}, FixedIntents({at: (buy(ticker=M1, count=2000),)}, [at]), venue, StubAccount())
    return sum(x["report"]["body"]["count_e2"] for x in r.trace if x["type"] == "report")


def test_exchange_line_omits_the_whole_stretch_a_snapshot_disproved(store):
    t = Books().open(0)
    t.snap(1, 1)
    t.delta(5, 2)
    t.snap(10, 3, levels={"yes": [["0.4000", "7.00"]]})
    t.delta(12, 4)
    t.delta(13, 5, M2)
    s = store(t)
    assert [x[0] for x in path(s)] == [((4000, 700),), ((4000, 800),), "unproven_tail"]


def test_disproof_within_the_same_nanosecond_or_after_a_clock_step_still_disproves(store):
    right = {"yes": [["0.4000", "7.00"]], "no": LEVELS["no"]}
    t = Books().open(0)
    t.snap(1, 1)
    t.delta(10, 2)
    t.snap(10, 3, levels=right)
    t.delta(20, 4, M2)
    assert path(store(t))[0][0] == ((4000, 700),)
    t = Books().open(0, "c1", sub="a").open(0, "c2", sub="b")
    t.snap(1, 1)
    t.delta(20, 1, M2, "c2")  # b 路，随后时钟回拨
    t.delta(11, 2)
    t.snap(12, 3, levels=right)
    t.delta(30, 4, M2)
    s = store(t)
    assert path(s)[0][0] == ((4000, 700),) and {why(s.certified_as_of(M1, at * S)) for at in (5, 12, 19)} == {("invalid_book", "snapshot_mismatch")}


def test_exchange_line_uses_the_longest_proven_subscription_only(store):
    t = Books().open(0, "c1", sub="a").open(0, "c2", sub="b")
    t.snap(1, 1, conn="c1")
    t.snap(1, 1, conn="c2")
    t.add(3, "ws_close", "c1", reason="x")
    t.delta(8, 2, conn="c2")
    t.delta(9, 3, M2, conn="c2")
    assert [x[0] for x in path(store(t))] == [((4000, 1000),), ((4000, 1100),), "unproven_tail"]


def test_exchange_line_ends_when_any_subscription_learns_the_market_closed(store):
    t = Books().open(0, "c1", sub="a").open(0, "c2", sub="b")
    t.snap(1, 1, conn="c1")
    t.snap(1, 1, conn="c2")
    t.frame(5, {"type": "market_lifecycle_v2", "sid": 3, "seq": 1, "msg": {"market_ticker": M1, "event_type": "determined"}}, "c1")
    t.snap(6, 2, levels={}, conn="c1")
    t.delta(8, 2, conn="c2")
    t.delta(9, 3, M2, conn="c2")
    s = store(t)
    assert path(s) == [(((4000, 1000),), None, S + 1), ("book_closed", 6 * S, 6 * S)] and why(ask(s, 8)) == ("invalid_book", "book_closed")


def test_exchange_line_of_a_closed_or_crossed_or_unknown_market(store):
    t = Books().open(0)
    t.snap(1, 1)
    t.delta(2, 2, price="0.5500")
    t.delta(3, 3, price="0.5500", d="-1.00")
    t.frame(5, {"type": "market_lifecycle_v2", "sid": 3, "seq": 1, "msg": {"market_ticker": M1, "event_type": "determined"}})
    t.snap(6, 4, levels={})
    s = store(t)
    assert [x[0] for x in path(s)] == [((4000, 1000),), "crossed_book", ((4000, 1000),), "book_closed"] and path(s, m="SYN-X") == []


def test_update_times_cover_every_change_of_the_answer(store):
    t = Books().open(0)
    t.snap(1, 1)
    t.delta(2, 2)
    t.delta(5, 4, M2)
    t.snap(6, 5)
    s = store(t)
    assert s.update_times(M1, 0, 100 * S) == (0, S, 2 * S, 5 * S, 6 * S) and s.update_times(M1, S, 5 * S) == (S, 2 * S)


# ---- 性质：随机流 ----


def noisy(seed):
    """两路冗余、两个市场，随机注入断号、重复、冲突、非法增量、错误快照、断线、清空、判定与逐笔。"""
    r, t, truth = random.Random(seed), Books(), {m: {("yes", "0.4000"): 1000, ("no", "0.5000"): 500} for m in (M1, M2)}
    lanes, at, n = {"a": None, "b": None}, 0.0, 0
    text = lambda x: f"{x // 100}.{x % 100:02d}"  # noqa: E731
    levels = lambda m, off=0: {s: [[p, text(c + off)] for (k, p), c in truth[m].items() if k == s and c + off > 0] for s in ("yes", "no")}  # noqa: E731
    for step in range(160):
        at += r.choice([0, 0, 0.5, 1, 3])
        for sub, c in lanes.items():
            if c is None or r.random() < 0.03:
                n += 1
                if c and r.random() < 0.5:
                    t.add(at, "ws_close", c["conn"], reason="x")
                c = lanes[sub] = {"conn": f"c{n}", "seq": 0, "tseq": 0, "due": [M1, M2]}
                t.open(at, c["conn"], sub=sub)
        m = r.choice((M1, M2))
        side, price = r.choice([("yes", "0.4000"), ("yes", "0.3900"), ("no", "0.5000"), ("no", "0.4900")])
        change = r.choice([100, 250, -100])
        if truth[m].get((side, price), 0) + change < 0:
            change = 100
        truth[m][side, price] = truth[m].get((side, price), 0) + change
        for c in lanes.values():
            x = r.random()
            c["seq"] += 2 if x < 0.02 else 1
            sent = t.delta(at, c["seq"], m, c["conn"], text(change) if change > 0 else "-" + text(-change), price, side) if x > 0.05 else t.delta(at, c["seq"], m, c["conn"], "-999.00")
            if r.random() < 0.02:
                t.frame(at, sent["raw"], c["conn"])
            if r.random() < 0.02:
                t.delta(at, c["seq"], m, c["conn"], "3.00")
            if c["due"] or r.random() < 0.08:
                k = c["due"].pop() if c["due"] else r.choice((M1, M2))
                c["seq"] += 1
                t.snap(at, c["seq"], k, c["conn"], {} if r.random() < 0.05 else levels(k, 100 if r.random() < 0.1 else 0))
            if r.random() < 0.15:
                c["tseq"] += r.choice([0, 1, 1, 1])
                t.trade(at, f"T{step // 3}", max(c["tseq"], 1), m if r.random() < 0.1 else M1, c["conn"], count=r.choice(["2.00", "2.00", "2.00", "3.00"]), ts_ms=1)
        if r.random() < 0.004:
            t.frame(at, {"type": "market_lifecycle_v2", "sid": 3, "seq": step + 1, "msg": {"market_ticker": m, "event_type": "determined"}}, lanes["a"]["conn"])
    return t


def everything(s, at):
    return [ask(s, at, m, age) for m in (M1, M2) for age in (None, 2)] + [s.trades_as_of(m, int(at * S) + TIES) for m in (M1, M2)]


@pytest.mark.parametrize("seed", range(6))
def test_rewriting_the_future_never_changes_the_past(store, seed):
    t = noisy(seed)
    full = store(t)
    times = sorted({r["received_at_ns"] / S for r in t.rows})
    r = random.Random(seed)
    for cut in r.sample(times, 6):
        known = [x for x in t.rows if x["received_at_ns"] <= cut * S]
        other = noisy(seed + 1000).rows  # 换成另一条完全不同的后续
        later = [{**x, "ingest_seq": len(known) + i, "raw_ref": f"o:{i}", "received_at_ns": x["received_at_ns"] + int(cut * S) + 10**6} for i, x in enumerate(other)]
        alone, changed = store(t, rows=known), store(t, rows=known + later)
        for at in [x for x in times if x <= cut][-25:]:
            assert everything(full, at) == everything(alone, at) == everything(changed, at)


@pytest.mark.parametrize("seed", range(6))
def test_exchange_line_agrees_with_the_certified_view(store, seed):
    """同一路上，交易所线给出的每份簿都出现在事后有效的时段内，失效之后没有遗漏恢复。"""
    s = store(noisy(seed))
    for m in (M1, M2):
        changes = list(s.exchange_changes(m, -S, 10**9 * S))
        assert [c.seq for c in changes] == list(range(len(changes)))
        assert all(a.book or b.book for a, b in zip(changes, changes[1:]))
        for c in changes:
            if c.book:
                seen = s.certified_as_of(m, c.available_at_ns)  # 空快照事后由增量证实仍在交易的，当时不可用，事后可用
                assert (seen.ok or seen.detail == "empty_unexplained") and c.book.changed_at_ns == c.available_at_ns
            else:
                assert c.exchange_at_ns <= c.available_at_ns


@pytest.mark.parametrize("seed", range(6))
def test_every_usable_book_equals_an_independent_fold_of_its_own_connection(store, seed):
    t = noisy(seed)
    s, by_ref, usable = store(t), {r["raw_ref"]: r for r in t.rows}, 0
    for at in sorted({r["received_at_ns"] / S for r in t.rows}):
        for m in (M1, M2):
            a = ask(s, at, m)
            if not a.ok:
                continue
            usable += 1
            base, last = by_ref[a.value.snapshot_ref], by_ref[a.evidence_id]
            assert base["connection_instance_id"] == last["connection_instance_id"]
            book, seqs = {}, set()
            for rec in t.rows[base["ingest_seq"] : last["ingest_seq"] + 1]:
                msg = json.loads(rec["raw"]) if rec["kind"] == "ws_frame" and rec["connection_instance_id"] == base["connection_instance_id"] else {}
                if msg.get("sid") != 1 or msg["seq"] in seqs:
                    continue
                seqs.add(msg["seq"])
                if msg["msg"]["market_ticker"] != m:
                    continue
                if msg["type"] == "orderbook_snapshot":
                    book = {(k, p): round(float(c) * 100) for k in ("yes", "no") for p, c in msg["msg"].get(f"{k}_dollars_fp", [])}
                else:
                    key = msg["msg"]["side"], msg["msg"]["price_dollars"]
                    book[key] = book.get(key, 0) + round(float(msg["msg"]["delta_fp"]) * 100)
            want = lambda k: {(round(float(p) * 10**4) if k == "yes" else 10**4 - round(float(p) * 10**4), c) for (x, p), c in book.items() if x == k and c}  # noqa: E731
            assert set(a.value.bids) == want("yes") and set(a.value.asks) == want("no")
            assert seqs == set(range(min(seqs), max(seqs) + 1))  # 所依据的一段没有断号
    assert usable > 50


@pytest.mark.parametrize("seed", range(6))
def test_final_trades_agree_with_the_single_merge_path(store, seed):
    t = noisy(seed)
    facts = merge_trades(t.rows, judge_frames(ordered(t.rows))).facts
    facts = dict(facts() if callable(facts) else facts)
    s = store(t)
    got = {x.trade_id: (x.yes_price_e4, x.count_e2) for m in (M1, M2) for x in s.trades_as_of(m, 10**18)}
    assert got == {k[2]: (f["yes_price_e4"], f["count_e2"]) for k, f in facts.items()} and got


# ---- 标准层输出 ----


def test_same_input_gives_identical_bytes_whatever_the_order_of_reading(tmp_path):
    t = noisy(3)
    shuffled = t.rows[:]
    random.Random(1).shuffle(shuffled)
    a, b = (write_books(rows, tmp_path / n) for rows, n in ((t.rows, "a"), (shuffled, "b")))
    assert a == b and a["files"]
    files = sorted(p.relative_to(tmp_path / "a") for p in (tmp_path / "a").rglob("*") if p.is_file())
    assert files and all((tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes() for f in files)


def test_answers_carry_across_hourly_partitions(store):
    t = Books().open(3590)
    t.snap(3595, 1)
    t.delta(3605, 2)
    t.snap(3605, 3, M2)
    t.delta(7300, 4, M2)
    s = store(t)
    assert ask(s, 3604).value.bids == ((4000, 1000),) and ask(s, 7300, max_age=1).value.bids == ((4000, 1100),)
    assert {f.split("/")[-2] for f in s.manifest["files"] if f.startswith("book_deltas/")} == {"hour=01", "hour=02"}


def test_tampered_or_missing_file_is_refused(tmp_path):
    t = Books().open(0)
    t.snap(1, 1)
    out = tmp_path / "o"
    m = write_books(t.rows, out)
    target = out / next(f for f in m["files"] if f.startswith("book_snapshots/"))
    data = target.read_bytes()
    target.chmod(0o600)
    target.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(StoreInvalid):
        BookStore(out)
    target.unlink()
    with pytest.raises(StoreInvalid):
        BookStore(out)


def test_query_for_another_environment_or_kind_is_refused(store):
    s = store(Books().open(0))
    with pytest.raises(ValueError):
        s.as_of(("prod", "book", M1), 0, max_age_ns=None)
    assert s.as_of(("synthetic", "forecast", M1), 0, max_age_ns=None).reason == "unsupported"
    for wrong in ({"max_age_ns": -1}, {"max_age_ns": None, "min_tier": "V3"}):
        with pytest.raises(ValueError):
            s.as_of(("synthetic", "book", M1), 0, **wrong)


def test_failed_build_leaves_nothing_behind(tmp_path):
    t = Books().open(0)
    t.snap(1, 1)
    with pytest.raises(ValueError):
        write_books([*t.rows, {**t.rows[-1], "ingest_seq": 99, "environment": "demo"}], tmp_path / "o")
    assert list(tmp_path.iterdir()) == []


def test_command_line_builds_from_sealed_segments_and_never_overwrites(tmp_path, capsys):
    t = Books().open(1)
    t.snap(2, 1)
    t.delta(3, 2)
    data, out = tmp_path / "data", tmp_path / "out"
    with SegmentStore(data, environment="synthetic") as store:
        for i, r in enumerate(t.rows):
            store.append({k: v for k, v in r.items() if k not in ("ingest_seq", "raw_ref", "environment")})
            if i == 2:
                store.seal()
    assert main(["--data-dir", str(data), "--out", str(out)]) == 0
    s = BookStore(out)
    a = ask(s, 3)
    assert a.value.bids == ((4000, 1100),) and a.evidence_id.split(":")[0] in s.manifest["segments"] and len(s.manifest["segments"]) == 2
    assert pq.read_table(out / next(f for f in s.manifest["files"] if f.startswith("book_deltas/"))).num_rows == 1
    assert main(["--data-dir", str(data), "--out", str(out)]) == 1 and "不覆盖" in capsys.readouterr().err
    assert main(["--data-dir", str(data), "--out", str(data / "sealed" / "x")]) == 1


# ---- 清单的保留字段与版本 ----


@pytest.mark.parametrize("name", ["records_through_ns", "schema_version", "environment", "damaged", "files", "rows", "books_sha256", "markets", "unknown"])
def test_input_list_cannot_replace_what_the_build_states(tmp_path, name):
    """输入清单只说明读了哪些段；其余字段由构建得出，冒名即拒绝，且不留输出。"""
    t = Books().open(0)
    t.snap(1, 1)
    with pytest.raises(ValueError, match=name):
        write_books(t.rows, tmp_path / "o", inputs={"segments": ["s"], name: 9 * S})
    assert list(tmp_path.iterdir()) == []
    m = write_books(t.rows, tmp_path / "o", inputs={"segments": ["s"], "evidence_sha256": "e"})
    assert (m["segments"], m["evidence_sha256"], m["records_through_ns"]) == (["s"], "e", S)


@pytest.mark.parametrize("change", [
    lambda given, damages: given.update(records_through_ns=9 * S),
    lambda given, damages: given.update(environment="prod"),
    lambda given, damages: given["segments"].append("later"),
    lambda given, damages: given.clear(),
    lambda given, damages: damages[0].update(name="else"),
    lambda given, damages: damages.clear(),
])  # fmt: skip
def test_input_list_is_fixed_before_the_first_record_is_read(tmp_path, change):
    """数据源在被读取时改动调用方手里的清单。发布的是入口时的内容，截止时刻仍由记录得出。"""
    t = Books().open(0)
    t.snap(1, 1)
    given, damages = {"segments": ["s"], "evidence_sha256": "e"}, [{"name": "d-9.jsonl", "start_ns": 5 * S, "end_ns": 6 * S}]
    expected = write_books(t.rows, tmp_path / "plain", copy.deepcopy(damages), copy.deepcopy(given))
    changed = []

    def records():
        for r in t.rows:
            if not changed:
                changed.append(change(given, damages))
            yield r

    m = write_books(records, tmp_path / "o", damages, given)
    assert changed and m == expected == BookStore(tmp_path / "o").manifest
    assert (m["segments"], m["environment"], m["records_through_ns"], m["damaged"][0]["name"]) == (["s"], "synthetic", S, "d-9.jsonl")


def _shifting(rows, first, later):
    """第一轮与之后各轮给出不同内容的数据源。"""
    rounds = []

    def records():
        rounds.append(1)
        yield from (first if len(rounds) == 1 else later)(copy.deepcopy(rows))

    return records


same = lambda rows: rows  # noqa: E731


@pytest.mark.parametrize("first, later", [
    (lambda rows: [*rows, {**rows[-1], "ingest_seq": 99, "raw_ref": "late", "received_at_ns": 9 * S}], same),  # 首轮多一条较晚的，之后消失
    (same, lambda rows: rows[:-1]),
    (same, lambda rows: [*rows[:-1], {**rows[-1], "received_at_ns": 5 * S}]),
    (same, lambda rows: [*rows[:-1], {**rows[-1], "raw": rows[-1]["raw"].replace("0.4000", "0.4100")}]),  # 正文变了而自报摘要没变
    (same, lambda rows: [{**rows[0], "subscription_id": "z"}, *rows[1:]]),
])  # fmt: skip
def test_source_that_changes_between_passes_is_refused(tmp_path, first, later):
    """重建要把记录读多轮。各轮内容不同则截止时刻与盘口可能来自不同输入，拒绝且不发布。"""
    t = Books().open(0)
    t.snap(1, 1)
    with pytest.raises(ValueError, match="各轮"):
        write_books(_shifting(t.rows, first, later), tmp_path / "o")
    assert list(tmp_path.iterdir()) == []


def test_change_in_the_very_last_record_of_the_last_pass_is_refused_and_a_retry_succeeds(tmp_path):
    t = Books().open(0)
    t.snap(1, 1)
    passes = []

    def records(changed_pass=None):
        passes.append(1)
        *head, last = copy.deepcopy(t.rows)
        yield from head
        yield last | ({"received_at_ns": 9 * S} if len(passes) == changed_pass else {})

    want = write_books(records, tmp_path / "steady")["books_sha256"]
    total = len(passes)
    assert total > 3
    passes.clear()
    with pytest.raises(ValueError, match="各轮"):
        write_books(lambda: records(total), tmp_path / "o")
    assert len(passes) == total and [p.name for p in tmp_path.iterdir()] == ["steady"]
    assert write_books(records, tmp_path / "o")["books_sha256"] == want


def test_pass_that_stops_early_is_never_published(tmp_path, monkeypatch):
    """只读了一部分的一轮没有与首轮比对过，不能当作一致。"""
    t = Books().open(0)
    t.snap(1, 1)

    def peeking(source, damages):
        yield from rebuild_rows(source, damages)
        next(iter(source()))

    monkeypatch.setattr("kqr.book.build.rebuild_rows", peeking)
    with pytest.raises(ValueError, match="没有读到末尾"):
        write_books(t.rows, tmp_path / "o")
    assert list(tmp_path.iterdir()) == []


def test_swallowed_mismatch_still_blocks_publication(tmp_path, monkeypatch):
    """读取方吞掉差异异常后继续，也不能发布。"""
    t = Books().open(0)
    t.snap(1, 1)
    shifted = []

    def records():
        *head, last = copy.deepcopy(t.rows)
        yield from head
        yield last | ({"received_at_ns": 9 * S} if shifted else {})

    def swallowing(source, damages):
        yield from rebuild_rows(source, damages)
        shifted.append(1)
        with pytest.raises(ValueError, match="各轮"):
            list(source())

    monkeypatch.setattr("kqr.book.build.rebuild_rows", swallowing)
    with pytest.raises(ValueError, match="未与首轮比对一致"):
        write_books(records, tmp_path / "o")
    assert list(tmp_path.iterdir()) == []


def test_steady_source_gives_the_same_digest_every_time(tmp_path):
    t = Books().open(0)
    t.snap(1, 1)
    made = [write_books(_shifting(t.rows, same, same), tmp_path / n)["books_sha256"] for n in "ab"]
    assert made == [write_books(t.rows, tmp_path / "c")["books_sha256"]] * 2


@pytest.mark.parametrize("missing", [("records_through_ns",), ()])
def test_store_of_the_previous_version_must_be_rebuilt(tmp_path, missing):
    """上一版没有记录截止时刻，部分旧库虽有也不可依赖。摘要自洽也不接受，不补默认值。"""
    t = Books().open(0)
    t.snap(1, 1)
    m = write_books(t.rows, tmp_path / "o")
    old = {k: v for k, v in m.items() if k not in (*missing, "books_sha256")} | {"schema_version": "book-tables/1"}
    (tmp_path / "o" / "manifest.json").write_text(json.dumps(old | {"books_sha256": digest(old)}))
    with pytest.raises(StoreInvalid, match="重建"):
        BookStore(tmp_path / "o")


# ---- 收到不及时的时段：认证、选路、交易所线与策略各如何对待（G1-WRITE-03）----


def note(t, at, event, **x):
    rec = t.add(at, "storage_event", None, event=event, recorder_instance_id="r1", **x)
    rec["source"] = "recorder"


def faulty(fault, conn="c1", sub="a", t=None):
    """0 秒建簿，12 至 20 秒没有及时收到，30 秒起连续。"""
    t = t or Books()
    t.open(0, conn, markets=(M1,), sub=sub)
    t.snap(0, 1, conn=conn)
    seq = 2
    if fault == "received_late":
        t.delta(20, 2, conn=conn, ts_ms=12_000)
        seq = 3
    elif fault == "receive_paused":
        t.add(12, "ws_event", conn, event="receive_paused", state="started")
        t.add(20, "ws_event", conn, event="receive_paused", state="ended")
    elif fault == "receive_stalled":
        note(t, 20, "receive_stalled", lasted_ms=7750)
    elif fault == "write_backlog_open":
        note(t, 20, "write_backlog", state="started", late_ms=8000)
    t.delta(30, seq, conn=conn)
    t.delta(40, seq + 1, conn=conn)
    return t


def in_order(t):
    rows = sorted(t.rows, key=lambda r: r["received_at_ns"])
    return [{**r, "ingest_seq": i, "raw_ref": f"t:{i}"} for i, r in enumerate(rows)]


def reported(rows, end, markets=(M1,)):
    return quality_report(rows, {"start_ns": 0, "end_ns": end * S, "markets": {m: [[0, end * S]] for m in markets}})["markets"]


@pytest.mark.parametrize("fault", ["received_late", "receive_paused", "receive_stalled", "write_backlog_open"])
def test_g1_write_03_certificates_refuse_what_the_report_refuses(store, fault):
    rows = in_order(faulty(fault))
    s = store(None, rows=rows)
    gap = ("invalid_book", fault)
    assert s.certified_as_of(M1, 11 * S).ok and why(s.certified_as_of(M1, 15 * S)) == gap
    for at, ok in ((12 * S - 1, True), (12 * S, False), (20 * S - 1, False), (20 * S + TIES, fault != "write_backlog_open"), (35 * S, fault != "write_backlog_open")):
        assert s.certified_as_of(M1, at).ok is ok
    spans = [(x["start_ns"], x["state"], x["cause"]) for x in reported(rows, 40)[M1]["intervals"]]
    assert spans == [(0, "valid", None), (12 * S, "gap", fault)] + ([] if fault == "write_backlog_open" else [(20 * S, "valid", None)])
    # 策略当时并不知道，照常看到过时的簿；交易所当时的深度仍然可知，晚到的变化按来源时间入线、按收到时刻得知
    assert ask(s, 15).value.bids == ((4000, 1000),)
    line = path(s)
    assert not [x for x in line if isinstance(x[0], str) and x[0] != "unproven_tail"]
    if fault == "received_late":
        assert line[1] == (((4000, 1100),), 12 * S, 20 * S)


@pytest.mark.parametrize("fault", ["received_late", "receive_paused"])
def test_g1_write_03_certificates_fall_back_to_the_timely_lane(store, fault):
    t = faulty(fault)
    faulty(None, "c2", "b", t)
    rows = in_order(t)
    s = store(None, rows=rows)
    lanes = {at: s.certified_as_of(M1, at * S).value.lane[0] for at in (11, 15, 25)}
    assert lanes == {11: "a", 15: "b", 25: "a"} and ask(s, 15).value.lane[0] == "a"
    assert {x["state"] for x in reported(rows, 40)[M1]["intervals"]} == {"valid"}


def states(intervals):
    """[(起, 状态, 原因)]，相邻同状态同原因的合并；起点取整到毫秒，以略去为排序而推迟的纳秒。"""
    out = []
    for x in sorted(intervals, key=lambda x: x["start_ns"]):
        row = round(x["start_ns"] / 1e6), x["state"], x["cause"]
        if round(x["end_ns"] / 1e6) > row[0] and (not out or out[-1][1:] != row[1:]):
            out.append(row)
    return out


@pytest.mark.parametrize("extra,late", [(0, False), (1, True)])
@pytest.mark.parametrize("crowd", [1, 50])
def test_g1_write_03_ordering_never_makes_a_delta_late(store, extra, late, crowd):
    """同一纳秒先收到若干条无关记录，再收到恰好晚 5 秒的增量：排序推迟的纳秒不计入延迟；真实多 1 纳秒则两侧都降级。"""
    t = Books().open(0, markets=(M1,))
    t.snap(0, 1)
    at = 17 * S + extra
    for _ in range(crowd):
        note(t, 17, "heartbeat")
        t.rows[-1]["received_at_ns"] = at
    t.delta(17, 2, ts_ms=12_000)
    t.rows[-1]["received_at_ns"] = at
    t.delta(30, 3)
    rows = in_order(t)
    s = store(None, rows=rows)
    assert s.certified_as_of(M1, 15 * S).ok is not late
    (report,) = reported(rows, 30).values()
    assert states(report["intervals"]) == states(r for r in s.table("certified_intervals") if r["start_ns"] < 30 * S)
    assert report["receive_delay"][0]["over_5s"] == late


def test_g1_write_03_a_clock_set_back_is_refused_by_both(store):
    """20 秒后回拨到 17 秒：两侧同样从 12 秒起不可用，到读数追上为止。策略线的时刻仍严格递增。"""
    t = Books().open(0, markets=(M1,))
    t.snap(0, 1)
    t.delta(20, 2)
    t.delta(17, 3, ts_ms=13_000)
    t.delta(18, 4, ts_ms=18_000)
    t.delta(30, 5)
    s = store(t)
    assert {why(s.certified_as_of(M1, at * S)) for at in (13, 16, 19)} == {("invalid_book", "clock_went_back")}
    assert s.certified_as_of(M1, 11 * S).ok and s.certified_as_of(M1, 20 * S + TIES).ok
    (report,) = reported(t.rows, 30).values()
    assert states(report["intervals"]) == states(r for r in s.table("certified_intervals") if r["start_ns"] < 30 * S) == [(0, "valid", None), (12_000, "gap", "clock_went_back"), (20_000, "valid", None)]
    times = [r["available_at_ns"] for r in s.table("book_deltas")]
    assert times == sorted(set(times))


def test_g1_write_14_certificates_need_a_known_time(store):
    """20 秒收到没有时刻的变化：上一次变化之后都不能证明及时，认证与报告一致；另一路能证明的用另一路。策略当时照常看到。"""
    def lane(t, conn, sub, **x):
        t.open(0, conn, markets=(M1,), sub=sub)
        t.snap(0, 1, conn=conn)
        t.delta(12, 2, conn=conn)
        t.delta(20, 3, conn=conn, **x)
        t.delta(30, 4, conn=conn)
        return t

    rows = in_order(lane(Books(), "c1", "a", ts_ms=None))
    s = store(None, rows=rows)
    assert why(s.certified_as_of(M1, 15 * S)) == ("invalid_book", "received_untimed")
    assert s.certified_as_of(M1, 11 * S).ok and s.certified_as_of(M1, 20 * S + TIES).ok and ask(s, 15).ok
    assert states(reported(rows, 30)[M1]["intervals"]) == states(r for r in s.table("certified_intervals") if r["start_ns"] < 30 * S) == [(0, "valid", None), (12_000, "gap", "received_untimed"), (20_000, "valid", None)]
    both = lane(lane(Books(), "c1", "a", ts_ms=None), "c2", "b")
    assert store(None, rows=in_order(both)).certified_as_of(M1, 15 * S).value.lane[0] == "b"
    neither = lane(lane(Books(), "c1", "a", ts_ms=None), "c2", "b", ts_ms=None)
    assert not store(None, rows=in_order(neither)).certified_as_of(M1, 15 * S).ok


@pytest.mark.parametrize("before", [0, 1, 50])
@pytest.mark.parametrize("over", [0, 1])
def test_g1_write_14_records_in_the_same_nanosecond_do_not_shift_the_opening(store, before, over):
    """开连接之前同一纳秒有若干条记录，盘口库里开连接的可见时刻被推后；是否超过 5 秒仍按原读数，两边结论相同。"""
    t = Books()
    for i in range(before):
        note(t, 10, "compactor_restarted")
    t.open(10, markets=(M1,))
    t.snap(11, 1)
    t.delta(15, 2, ts_ms=None)
    t.rows[-1]["received_at_ns"] += over
    rest = t.add(12.1, "rest_page", None, path=f"/markets/{M1}/orderbook", requested_at_ns=12 * S, raw=json.dumps({"orderbook_fp": {"yes_dollars": LEVELS["yes"], "no_dollars": LEVELS["no"]}}))
    t.delta(20, 3)
    t.delta(21, 4)
    s, seen = store(None, rows=in_order(t)), reported(in_order(t), 21)[M1]
    gap = any(a["start_ns"] <= 12 * S < a["end_ns"] and a["cause"] == "received_untimed" for a in seen["intervals"])
    assert gap is bool(over) and s.certified_as_of(M1, 12 * S).ok is not gap and s.certified_as_of(M1, 16 * S).ok
    assert ask(s, 12).ok  # 当时并不知道
    assert seen["snapshot_checks"]["rest"]["incomparable"] == 1 and rest  # 窗口起点 10 秒时还没有快照


@pytest.mark.parametrize("source", ["倒置的抽检", "抽检失败"])
def test_g1_write_13_ordered_readings_reveal_a_setback_to_both(store, source):
    def lane(t, conn, sub):
        t.open(0, conn, markets=(M1,), sub=sub)
        t.snap(0, 1, conn=conn)
        t.delta(10, 2, conn=conn)

    t = Books()
    lane(t, "c1", "a")
    lane(t, "c2", "b")
    t.rows = in_order(t)
    if source == "倒置的抽检":
        t.add(17, "rest_page", None, path=f"/markets/{M1}/orderbook", requested_at_ns=20 * S, raw="{}")
        t.delta(17.1, 3, ts_ms=13_000)
    else:
        t.delta(20, 3)
        t.add(17, "rest_event", None, event="spot_check_failed", reason="x")
    t.delta(30, 4)
    t.delta(30, 3, conn="c2")
    s = store(t)
    assert why(s.certified_as_of(M1, 15 * S)) == ("invalid_book", "clock_went_back")
    assert states(reported(t.rows, 30)[M1]["intervals"]) == states(r for r in s.table("certified_intervals") if r["start_ns"] < 30 * S)


def test_g1_write_16_between_two_setbacks_is_still_certified(store):
    from test_quality import two_setbacks

    rows = two_setbacks()
    s = store(None, rows=rows)
    assert [s.certified_as_of(M1, t * S).ok for t in (15, 21, 23, 25, 35)] == [True, False, True, False, True]
    assert states(reported(rows, 40)[M1]["intervals"]) == states(r for r in s.table("certified_intervals") if r["start_ns"] < 40 * S)


def test_g1_write_13_an_alarm_reveals_a_setback_to_both(store):
    t = Books().open(0, markets=(M1,))
    t.snap(0, 1)
    t.delta(10, 2)
    note(t, 20, "receive_stalled", lasted_ms=2000)
    t.delta(17, 3, ts_ms=13_000)
    t.delta(30, 4)
    s = store(t)
    assert why(s.certified_as_of(M1, 15 * S)) == ("invalid_book", "clock_went_back")
    assert states(reported(t.rows, 30)[M1]["intervals"]) == states(r for r in s.table("certified_intervals") if r["start_ns"] < 30 * S)


def test_g1_write_03_certificates_match_the_report_on_random_faults(store):
    """随机的两路记录：任一时刻报告认为有效，当且仅当有一路的认证有效。"""
    rng = random.Random(7)
    seen = Counter()
    for _ in range(12):
        t = Books()
        for conn, sub in (("c1", "a"), ("c2", "b")):
            t.open(0, conn, markets=(M1,), sub=sub)
            t.snap(0, 1, conn=conn)
            at, seq = 0.0, 1
            while at < 60:
                at += rng.choice((rng.uniform(0.5, 6), 1.0))  # 两路常在同一刻收到
                at = round(at, rng.choice((0, 3)))
                kind = rng.random()
                if kind < 0.15:
                    t.add(at, "ws_event", conn, event="receive_paused", state="started")
                    at += rng.uniform(0.1, 8)
                    t.add(at, "ws_event", conn, event="receive_paused", state="ended")
                elif kind < 0.2:
                    at += 9
                    note(t, at, "receive_stalled", lasted_ms=rng.choice((3000, 7000)))
                else:
                    seq += 2 if kind < 0.27 else 1
                    t.delta(at, seq, conn=conn, ts_ms=int((at - rng.choice((0.1, 0.1, 4, 5, 7))) * 1000) if rng.random() < 0.9 else None)
                    if kind < 0.27:
                        seq += 1
                        t.snap(at + 0.2, seq, conn=conn)
        rows = in_order(t)
        s, spans = store(None, rows=rows), reported(rows, 60)[M1]["intervals"]
        certified = [r for r in s.table("certified_intervals")]
        for x in spans:
            for at in {x["start_ns"] + 2000, (x["start_ns"] + x["end_ns"]) // 2}:
                if x["start_ns"] + 2000 <= at < x["end_ns"] - 2000:
                    own = {r["state"] for r in certified if r["start_ns"] <= at < r["end_ns"]}
                    assert (x["state"] == "valid") == ("valid" in own), (at, x, own)
                    seen[x["cause"]] += 1
    assert {"received_late", "receive_paused", "receive_stalled", "received_untimed", None} <= set(seen)


# ---- 构建规则的摘要：同一版本、摘要自洽但由旧逻辑生成的库一律拒绝（G1-WRITE-17）----


def restated(root, **changes):
    """改写清单并重算摘要。值为 None 的字段去掉。"""
    m = json.loads((root / "manifest.json").read_text())
    m = {k: v for k, v in {**m, **changes}.items() if k != "books_sha256" and v is not None}
    (root / "manifest.json").write_text(json.dumps(m | {"books_sha256": digest(m)}))


@pytest.mark.parametrize("told", [None, "0" * 64])
def test_g1_write_17_tables_built_by_other_logic_are_refused(store, told):
    s = store(faulty("received_late"))
    BookStore(s.root)
    restated(s.root, builder_sha256=told)
    with pytest.raises(StoreInvalid, match="原始段重建"):
        BookStore(s.root)


def test_g1_write_17_a_build_by_changed_rules_is_refused(tmp_path, monkeypatch):
    """构建规则的任一文件改动后，先前构建的库即不再接受；只改查询、回放等其他代码不受影响。"""
    source = Path(kqr.__file__).parent
    shutil.copytree(source, tmp_path / "kqr")
    assert builder_sha256(tmp_path) == BUILDER_SHA256
    for name, same in (("book/store.py", True), ("replay/engine.py", True), ("standard/quality.py", False)):
        with open(tmp_path / "kqr" / name, "a") as f:
            f.write("# x\n")
        assert (builder_sha256(tmp_path) == BUILDER_SHA256) is same, name
    monkeypatch.setattr("kqr.book.build.BUILDER_SHA256", builder_sha256(tmp_path))
    write_books(faulty(None).rows, tmp_path / "o")
    with pytest.raises(StoreInvalid, match="原始段重建"):
        BookStore(tmp_path / "o")


def test_g1_write_17_the_rules_cover_every_module_a_build_loads():
    """实际载入的每个 kqr 模块都在摘要范围内；唯一例外及其带入的模块只提供输出目录检查。"""
    root = Path(kqr.__file__).parent.parent
    run = "import sys, types; sys.modules['kqr.build'] = m = types.ModuleType('kqr.build'); m._safe_output = None; import kqr.book.build; print(*[x for x in sys.modules if x.split('.')[0] == 'kqr'])"
    loaded = subprocess.run([sys.executable, "-B", "-c", run], env={"PYTHONPATH": str(root)}, capture_output=True, text=True, check=True).stdout.split()
    assert set(loaded) - {"kqr.build"} == set(builder_files(root))


def test_rules_follow_relative_and_local_imports(tmp_path):
    for name, text in {"__init__": "", "a": "def f():\n    from . import b\n", "b": "from .p.c import x\nimport json\n", "p/__init__": "from ..d import y\n", "p/c": "x = 1\n", "d": "y = 1\n", "e": ""}.items():
        path = tmp_path / "kqr" / f"{name}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    assert set(builder_files(tmp_path, "kqr.a")) == {"kqr", "kqr.a", "kqr.b", "kqr.p", "kqr.p.c", "kqr.d"}


# ---- 逐笔订阅自己的连续证明 ----


def cover(s, at, m=M1):
    """(起, 止, 哪一路) 以秒计；不成立时为原因。"""
    a = s.trade_coverage_as_of(m, int(at * S) + TIES)
    return (a.value.since_ns / S, a.value.proved_ns / S, a.value.lane.split("|")[0]) if a.ok else (a.reason, a.detail)


def test_trade_coverage_ends_at_the_last_trade_whatever_else_arrives(store):
    t = Books().open(0)
    t.snap(1, 1)
    t.trade(10, "a", 7)  # 首条序号不必为 1，从它起算
    t.trade(11, "b", 8)
    t.trade(40, "c", 9, m=M2)  # 同一订阅的其他市场也推进证明
    t.delta(90, 2)
    s = store(t)
    assert cover(s, 5) == ("not_yet_available", "awaiting_trade") and cover(s, 10)[0] == cover(s, 11)[0] == "not_yet_available"
    assert cover(s, 39) == ("not_yet_available", "awaiting_trade")
    assert cover(s, 40) == cover(s, 200) == (11.0, 39.0, "a")  # 两端各让出 1 秒乱序余量；盘口帧与静默不推进
    assert cover(s, 40, M2) == (11.0, 39.0, "a") and s.trade_coverage_as_of("SYN-M9", 50 * S).reason == "not_yet_available"
    a = s.trade_coverage_as_of(M1, 200 * S)
    assert (a.available_at_ns // S, a.evidence_id, a.tier) == (40, t.rows[5]["raw_ref"], "V1")


@pytest.mark.parametrize("fault", ["断号", "重号", "没有序号", "断连", "内容不合法", "退订", "换了标识"])
def test_trade_coverage_restarts_after_any_break(store, fault):
    t = Books().open(0)
    for i, at in enumerate((1, 5, 10), 1):
        t.trade(at, f"a{i}", i)
    seq, sid, conn = 4, 2, "c1"
    if fault == "断号":
        seq = 5
    elif fault == "重号":
        t.trade(20, "x", 3)
    elif fault == "没有序号":
        t.trade(20, "x", None)
    elif fault == "断连":
        t.add(20, "ws_close", "c1", reason="closed")
        t.open(21, conn := "c2")
        seq = 1
    elif fault == "内容不合法":
        t.trade(20, "x", 4, price="bad")
        seq = 5
    elif fault == "退订":
        t.frame(20, {"type": "unsubscribed", "sid": 2, "seq": 4})
        seq = 5
    else:
        sid, seq = 3, 1
    for i, at in enumerate((30, 50)):
        t.trade(at, f"b{i}", seq + i, conn=conn)
        t.rows[-1]["raw"] = t.rows[-1]["raw"].replace('"sid": 2', f'"sid": {sid}')
    s = store(t)
    assert cover(s, 10) == (2.0, 9.0, "a") and cover(s, 30)[0] == "not_yet_available" and cover(s, 50) == (31.0, 49.0, "a")
    causes = {"断号": "sequence_gap", "重号": "sequence_conflict", "没有序号": "missing_seq", "断连": "awaiting_trade", "内容不合法": "invalid_trade", "退订": "unsubscribed", "换了标识": "subscription_changed"}
    assert cover(s, 30)[1] == causes[fault] and (fault != "断连" or cover(s, 20.5)[1] == "connection_closed")


@pytest.mark.parametrize("heard", [False, True])
def test_trade_coverage_ends_when_its_channel_degrades(store, heard):
    """G2-TRD-136-01：证明建立之后频道降级即作废；恢复之前收到的逐笔不算，恢复后从新的首条起算。其他频道降级无关。"""
    event = lambda at, name, channel="trade": t.add(at, "ws_event", "c1", event=name, channel=channel, reason="x")  # noqa: E731
    t = Books().open(0)
    for i, at in enumerate((1, 5, 10), 1):
        t.trade(at, f"a{i}", i)
    event(12, "channel_degraded", "market_lifecycle_v2")
    event(20, "channel_degraded")
    if heard:
        t.trade(22, "h1", 4)
        t.trade(28, "h2", 5)
    event(30, "channel_recovered", "market_lifecycle_v2")
    event(31, "channel_recovered")
    for i, at in enumerate((40, 50), 6 if heard else 4):  # 序号即使与降级前相接，也不接续
        t.trade(at, f"b{i}", i)
    s = store(t)
    assert cover(s, 15) == (2.0, 9.0, "a")
    assert {cover(s, at) for at in (20, 25, 29, 30)} == {("not_yet_available", "channel_degraded")}
    assert cover(s, 35) == cover(s, 40) == ("not_yet_available", "awaiting_trade") and cover(s, 50) == (41.0, 49.0, "a")


def test_trade_coverage_ignores_an_identical_redelivery_and_other_channels(store):
    t = Books().open(0)
    t.trade(1, "a", 1)
    t.trade(9, "b", 2)
    t.rows.append({**t.rows[-1], "ingest_seq": len(t.rows), "raw_ref": "again", "received_at_ns": 10 * S})
    t.frame(11, {"type": "ok", "id": 5, "sid": 1, "seq": 9, "msg": {}})
    t.frame(12, {"type": "ok", "id": 6, "sid": 2, "seq": 3, "msg": {}})  # 占用逐笔序号的回复
    t.trade(20, "c", 4)
    assert cover(store(t), 20) == (2.0, 19.0, "a")


def test_trade_coverage_gives_way_to_the_disorder_it_has_seen(store):
    """成交时刻的乱序超过 1 秒时，两端都让出实际见过的最大乱序；大宗补报不算乱序，远在未来的时刻不推进。"""
    t = Books().open(0)
    t.trade(1, "a", 1)
    t.trade(20, "b", 2)
    t.trade(21, "c", 3, ts_ms=17_000)
    t.trade(22, "d", 4, ts_ms=1_000, is_block_trade=True)
    t.trade(23, "e", 5, ts_ms=900_000)
    s = store(t)
    assert cover(s, 20) == (2.0, 19.0, "a") and cover(s, 21) == cover(s, 23) == (4.001, 16.999, "a")


def test_trade_coverage_says_so_when_disorder_empties_the_proof(store):
    t = Books().open(0)
    t.trade(1, "a", 1)
    t.trade(20, "b", 2)
    t.trade(21, "c", 3, ts_ms=1_500)
    t.trade(60, "d", 4)
    s = store(t)
    assert cover(s, 1) == ("not_yet_available", "awaiting_trade") and cover(s, 20) == (2.0, 19.0, "a")
    assert cover(s, 21) == ("not_yet_available", "excess_disorder") and cover(s, 60) == (19.501, 41.499, "a")


def test_trade_coverage_starts_after_a_disputed_trade(store):
    """争议成交不计入 trades_as_of，含它的时段因此不能算收全。得知争议之前照当时所知回答。"""
    t = Books().open(0).open(0, "c2", sub="b")
    for conn in ("c1", "c2"):
        t.trade(1, "a", 1, conn=conn)
        t.trade(5, "x", 2, conn=conn, count="2.00" if conn == "c1" else "9.00")
    t.trade(9, "b", 3)
    t.trade(9, "b", 3, conn="c2")
    t.rows[5], t.rows[6] = t.rows[5], t.rows[6]
    rows = in_order(t)
    s = store(None, rows=rows)
    assert cover(s, 9) == (5.001, 8.0, "a")
    assert cover(s, 9, M2) == (2.0, 8.0, "a")


def test_trd_136_03_reused_sequence_numbers_never_rebuild_a_proof_over_withdrawn_trades(store):
    """同一连接把一段序号重新用了一遍：相互矛盾的帧已从逐笔中撤回，证明也不得由它们建立或延伸。"""
    t = Books().open(0)
    for i, (at, seq) in enumerate(((1, 1), (5, 2), (10, 3), (20, 1), (30, 2), (35, 3), (40, 4), (50, 5))):
        t.trade(at, f"t{i}", seq)
    s = store(t)
    assert cover(s, 10) == cover(s, 15) == (2.0, 9.0, "a")  # 得知冲突之前的答案不变
    assert {cover(s, at) for at in (20, 30, 35, 40)} == {("not_yet_available", "sequence_conflict")}
    assert [x.trade_id for x in s.trades_as_of(M1, 40 * S + TIES)] == ["t6"]  # 35 秒那笔已撤回
    assert cover(s, 50) == (41.0, 49.0, "a")  # 序号超过此前见过的最大值，才是没有争议的新段


def test_trade_coverage_counts_sequence_numbers_used_while_the_channel_was_down(store):
    t = Books().open(0)
    t.trade(1, "a", 1)
    t.add(5, "ws_event", "c1", event="channel_degraded", channel="trade", reason="x")
    t.trade(6, "b", 2)
    t.trade(7, "c", 3)
    t.add(8, "ws_event", "c1", event="channel_recovered", channel="trade", reason="x")
    for at, name, seq in ((10, "d", 2), (20, "e", 3), (30, "f", 4), (40, "g", 5)):
        t.trade(at, name, seq)
    s = store(t)
    assert cover(s, 20)[0] == cover(s, 30)[0] == "not_yet_available" and cover(s, 40) == (31.0, 39.0, "a")


def test_trade_coverage_ignores_an_identical_redelivery_of_any_earlier_frame(store):
    t = Books().open(0)
    for at, seq in ((1, 1), (5, 2), (9, 3)):
        t.trade(at, f"t{seq}", seq)
    t.rows.append({**t.rows[-3], "ingest_seq": len(t.rows), "raw_ref": "again", "received_at_ns": 10 * S})
    t.trade(20, "t4", 4)
    s = store(t)
    assert cover(s, 10) == (2.0, 8.0, "a") and cover(s, 20) == (2.0, 19.0, "a")


def test_trade_coverage_never_spans_a_withdrawn_trade_dated_inside_a_later_proof(store):
    t = Books().open(0)
    t.trade(1, "a", 1)
    t.trade(10, "b", 2)
    t.trade(20, "x", 2, ts_ms=23_000)  # 与上一条冲突，成交时刻略超前
    t.trade(21, "c", 3)
    t.trade(40, "d", 4)
    a = store(t).trade_coverage_as_of(M1, 40 * S + TIES)
    assert (a.value.since_ns, a.value.proved_ns) == (23_001 * 10**6, 39 * S)


def test_trd_136_04_a_dispute_dates_the_shortened_proof_by_when_it_was_learned(store):
    t = Books().open(0).open(0, "c2", sub="b")
    for at, name, seq in ((1, "a", 1), (5, "x", 2), (10, "b", 3)):
        t.trade(at, name, seq)
    old, proof = t.rows[-2]["raw_ref"], t.rows[-1]["raw_ref"]
    t.trade(12, "x", 1, conn="c2", count="9.00", ts_ms=5000)
    new, s = t.rows[-1]["raw_ref"], store(t)
    for at, since, known, related in ((10, 2000, 10, ()), (11, 2000, 10, ()), (12, 5001, 12, (old, new)), (30, 5001, 12, (old, new))):
        (a, *_) = s.trade_coverages_as_of(M1, at * S + TIES).values()
        assert (a.value.since_ns // 10**6, a.value.proved_ns // S, a.available_at_ns // S, a.evidence_id, a.related_evidence) == (since, 9, known, proof, related)


def test_trade_coverage_never_spans_a_trade_left_out_however_frames_collide(store):
    """随机重用序号、原样重发、同编号不同内容：凡收到过而成交时刻落在证明之内的，同一时刻都查得到；答案在其标注的可见时刻就已成立。"""
    rng, proven, shortened = random.Random(11), 0, 0
    for _ in range(40):
        t, at, seqs, got = Books().open(0).open(0, "c2", sub="b"), 1.0, {"c1": 0, "c2": 0}, []
        for i in range(50):
            at = round(at + rng.uniform(0.1, 1.5), 3)
            for conn in seqs:
                x = rng.random()
                if x < 0.03 and seqs[conn] > 3:
                    seqs[conn] -= rng.randrange(1, 4)  # 之后的序号与先前的相撞
                elif x < 0.06 and (mine := [r for r in t.rows if r["kind"] == "ws_frame" and r["connection_instance_id"] == conn and '"trade"' in r["raw"]]):
                    t.rows.append({**rng.choice(mine), "ingest_seq": len(t.rows), "raw_ref": f"again{len(t.rows)}", "received_at_ns": int(at * S)})
                    continue
                seqs[conn] += 1
                made = int((at - rng.choice((0.01, 0.3, 0.9))) * 1000)
                t.trade(at, f"t{i}" if rng.random() < 0.95 else f"{conn}-{i}", seqs[conn], conn=conn, ts_ms=made if rng.random() < 0.05 else int(at * 1000), count=rng.choice(["2.00"] * 30 + ["3.00"]))
                got.append((t.rows[-1]["received_at_ns"], json.loads(t.rows[-1]["raw"])["msg"]))
        s = store(t)
        for k in rng.sample(range(len(t.rows)), 20):
            asked = t.rows[k]["received_at_ns"] + TIES
            seen = {x.trade_id for x in s.trades_as_of(M1, asked)}
            for lane, a in s.trade_coverages_as_of(M1, asked).items():
                if a.ok:
                    proven += 1
                    shortened += bool(a.related_evidence)
                    assert {m["trade_id"] for when, m in got if when <= asked and a.value.since_ns <= m["ts_ms"] * 10**6 < a.value.proved_ns} <= seen
                    assert s.trade_coverages_as_of(M1, a.available_at_ns)[lane] == a and a.available_at_ns <= asked
    assert proven > 200 and shortened > 20


def test_trade_coverage_takes_the_lane_proven_furthest_and_lists_all(store):
    t = Books().open(0).open(0, "c2", sub="b")
    for at, conn, seq in ((1, "c1", 1), (1, "c2", 1), (9, "c1", 2), (15, "c2", 2)):
        t.trade(at, f"{conn}{seq}", seq, conn=conn)
    s = store(t)
    assert cover(s, 9) == (2.0, 8.0, "a") and cover(s, 15) == (2.0, 14.0, "b")
    every = s.trade_coverages_as_of(M1, 15 * S + TIES)
    assert [(k.split("|")[0], a.value.proved_ns // S) for k, a in every.items()] == [("a", 8), ("b", 14)]


def test_trade_coverage_keeps_its_promise_on_random_records(store):
    """承诺：成交时刻落在 [起, 止) 的非大宗逐笔，到那时都已可见。答案也不随之后的记录改变。"""
    rng, proven = random.Random(5), 0
    for _ in range(25):
        t, sent, seqs, at = Books().open(0).open(0, "c2", sub="b"), [], {"c1": 0, "c2": 0}, 1.0
        for i in range(60):
            at = round(at + rng.uniform(0.05, 1.5), 3)
            made = round(at - rng.choice((0.01, 0.05, 0.3, 0.9)), 3)  # 乱序不足 1 秒
            sent.append((int(made * 1000), f"t{i}", m := rng.choice((M1, M2)), at))
            for conn in seqs:
                seqs[conn] += 1
                if rng.random() > 0.06:  # 两路各自漏收
                    t.trade(at, f"t{i}", seqs[conn], m=m, conn=conn, ts_ms=int(made * 1000))
        s, cut = store(t), None
        for k in rng.sample(range(len(t.rows)), 15):
            asked = t.rows[k]["received_at_ns"] + TIES
            for m in (M1, M2):
                seen = {x.trade_id for x in s.trades_as_of(m, asked)}
                for a in s.trade_coverages_as_of(m, asked).values():
                    if a.ok:
                        proven += 1
                        due = {i for ms, i, where, _ in sent if where == m and a.value.since_ns <= ms * 10**6 < a.value.proved_ns}
                        assert due <= seen and a.available_at_ns <= asked
            cut = asked
        past = store(None, rows=[r for r in t.rows if r["received_at_ns"] + TIES <= cut])
        assert all(past.trade_coverages_as_of(m, cut) == s.trade_coverages_as_of(m, cut) for m in (M1, M2))
    assert proven > 200


@pytest.mark.parametrize("damage", ["改成别的内容", "截断", "删除"])
def test_a_file_changed_after_opening_is_refused_when_read(store, damage):
    """打开时核对过，不等于之后读到的还是那一份。损坏的与仍可解析但内容已变的都要拒绝，不得返回数据。"""
    def reads(s):
        entity = ("synthetic", "book", M1)
        return {"book_deltas": lambda: s.as_of(entity, 15 * S, max_age_ns=None), "book_proofs": lambda: s.as_of(entity, 15 * S, max_age_ns=None), "certified_intervals": lambda: s.certified_as_of(M1, 15 * S),
                "trade_evidence": lambda: s.trades_as_of(M1, 15 * S), "trade_proofs": lambda: s.trade_coverage_as_of(M1, 15 * S), "quarantine": lambda: list(s.table("quarantine"))}  # fmt: skip

    t = Books().open(0)
    t.snap(1, 1)
    t.delta(5, 2)
    t.trade(6, "a", 1)
    t.frame(7, {"type": "orderbook_delta", "sid": 9, "seq": 1, "msg": {"market_ticker": M1}})
    for name in reads(None):
        s = store(t)
        before = reads(s)[name]()
        assert before
        s = BookStore(s.root)
        parts = [f for f in s.manifest["files"] if f.startswith(f"{name}/")]
        assert parts
        for f in parts:
            path = s.root / f
            path.chmod(0o600)
            if damage == "删除":
                path.parent.chmod(0o700)
                path.unlink()
            elif damage == "截断":
                path.write_bytes(path.read_bytes()[:-9])
            else:
                rows = pq.ParquetFile(path).read()
                pq.write_table(rows.slice(0, 0), path)
        with pytest.raises(StoreInvalid, match="打开之后"):
            reads(s)[name]()


def test_an_audit_cut_short_by_a_later_bad_file_is_not_a_result(store):
    """拒绝以文件为单位：坏文件的行一条也不交出，遍历报错，收集整张表的调用方得不到结论。"""
    t = Books().open(0)
    t.snap(1, 1)
    t.delta(5, 2)
    t.delta(4000, 3)  # 下一个小时，另一份文件
    s = store(t)
    last = sorted(f for f in s.manifest["files"] if f.startswith("book_deltas/"))
    assert len(last) > 1
    whole = list(s.table("book_deltas"))
    path = s.root / last[-1]
    good = sum(pq.ParquetFile(s.root / f).metadata.num_rows for f in last[:-1])
    path.chmod(0o600)
    path.write_bytes(path.read_bytes()[:-9])
    given, published = [], None
    with pytest.raises(StoreInvalid, match="打开之后"):
        for r in s.table("book_deltas"):
            given.append(r)
    assert given == whole[:good]
    with pytest.raises(StoreInvalid, match="打开之后"):
        published = list(s.table("book_deltas"))
    assert published is None


def test_answers_already_in_memory_outlive_a_changed_file_but_reopening_refuses(store):
    t = Books().open(0)
    t.snap(1, 1)
    t.delta(5, 2)
    s, entity = store(t), ("synthetic", "book", M1)
    before = s.as_of(entity, 15 * S, max_age_ns=None)
    assert before.ok
    for f in s.manifest["files"]:
        if f.startswith("book_states/"):
            (s.root / f).chmod(0o600)
            pq.write_table(pq.ParquetFile(s.root / f).read().slice(0, 0), s.root / f)
    assert s.as_of(entity, 15 * S, max_age_ns=None) == before
    with pytest.raises(StoreInvalid):
        BookStore(s.root)


def test_a_process_that_read_the_books_can_exit(store):
    """读表时若有 Arrow 线程持有 Python 的字节，退出时约四成会卡住。逐个跑十几个进程，漏检的机会约千分之二。"""
    t = Books().open(0)
    t.snap(1, 1)
    t.delta(5, 2)
    root = store(t).root
    code = "import sys; from pathlib import Path; from kqr.book.store import BookStore; assert BookStore(Path(sys.argv[1])).as_of(('synthetic', 'book', sys.argv[2]), 15 * 10**9, max_age_ns=None).ok"
    env = os.environ | {"PYTHONPATH": str(Path(kqr.__file__).parents[1])}
    for _ in range(12):
        subprocess.run([sys.executable, "-B", "-c", code, str(root), M1], env=env, check=True, timeout=60)


def test_策略查询落后于交易所线时不从快照重新折叠(store, monkeypatch):
    """回放里交易所线总比策略所见超前；两者共用一份进度时，每次查询都要重折一遍，耗时随增量数平方增长。"""
    t, count = Books().open(0.05), 400
    t.snap(0.1, 1)
    for k in range(count):
        t.delta(1 + k, 2 + k, d="1.00" if k % 2 == 0 else "-1.00")
    s = store(t)
    alone = [s.as_of(("synthetic", "book", M1), int((1 + k) * S), max_age_ns=None) for k in range(count)]

    class Rows(list):
        read = 0

        def __getitem__(self, i):
            if isinstance(i, slice):
                Rows.read += len(range(*i.indices(len(self))))
            return super().__getitem__(i)

    s = BookStore(s.root)
    (lane,) = s._lanes(M1)
    lane.events.rows = Rows(lane.events.rows)
    line, got = lane.changes(None), []
    next(line), next(line)  # 开盘快照与首个增量
    for k in range(count):
        next(line, None)  # 交易所线先读到下一条
        got.append(s.as_of(("synthetic", "book", M1), int((1 + k) * S), max_age_ns=None))
    assert got == alone
    assert Rows.read < 5 * count


def test_交错读取与各自单独读取答案一致(store):
    """两路交易所线与落后的时点查询交错进行，互不改动对方折叠到一半的簿；中途另有一份快照。"""
    t = Books().open(0.05)
    t.snap(0.1, 1)
    for k in range(60):
        if k == 30:
            t.snap(30.5, 32)  # 此时恰回到开盘的簿，与折叠结果相符
        t.delta(1 + k, 2 + k + (k >= 30), d="-1.00" if k % 2 else "1.00", price=f"0.{20 + k // 2 % 7}00")
    root, entity = store(t).root, ("synthetic", "book", M1)
    fresh = lambda: BookStore(root)  # noqa: E731
    line = list(fresh().exchange_changes(M1, 0, 100 * S))
    answers = [fresh().as_of(entity, k * S, max_age_ns=None) for k in range(1, 61)]
    assert len(line) == 62 and len({a.value for a in answers}) > 50

    s = fresh()
    a, b = s.exchange_changes(M1, 0, 100 * S), s.exchange_changes(M1, 0, 100 * S)
    one, two, asked = [next(a) for _ in range(5)], [], []
    for k in range(1, 61):
        one += [x for x in [next(a, None)] if x]
        asked.append(s.as_of(entity, k * S, max_age_ns=None))
        two += [x for x in [next(b, None)] if x]
        assert s.as_of(entity, max(k - 9, 1) * S, max_age_ns=None) == answers[max(k - 9, 1) - 1]  # 往回查
    assert (one + list(a), two + list(b), asked) == (line, line, answers)
