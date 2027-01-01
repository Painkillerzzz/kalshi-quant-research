"""事后质量认证：只标记样本，不改切片、不减分母。重点是录制时钟在两段之间回拨。只用合成数据。"""

from dataclasses import replace

import pytest
from test_book import M1, TIES, Books, S, store  # noqa: F401

from kqr.data.audit import audit, audited
from kqr.data.hindsight import AuditRow
from kqr.data.store import read_rows, write_rows
from kqr.data.types import FeatureSet, FeatureSpec, Sample, Sequence, SequenceSpec, Step, UniverseRow, Value
from kqr.data.view import build, stamp_of
from kqr.models.interface import MarketTerms

ENV, SNAP, METHOD = "synthetic", "s" * 64, "book-tables/3"
TERMS = (MarketTerms(M1, "d" * 64, "greater", "1", None, "USD", 100 * S, "terms:1", "V1", 0),)
BID = FeatureSpec("bid", "fixed", "USD", "最优买价", ("book",), places=4)


class Quotes:
    """当前最优买价与最近 3 秒的逐秒买价；trades 为真时另查逐笔。"""

    features = FeatureSet("audit", "1", (BID,), (SequenceSpec("path", "grid", 3 * S, 3, (BID,), step_ns=S),))

    def __init__(self, trades=False, max_age_ns=None):
        self.trades, self.age = trades, max_age_ns

    def extract(self, row, view):
        if self.trades:
            view.trades(M1, since_ns=view.now_ns - S)
        cell = lambda a: (a.value.bids[0][0], None) if a.ok else (None, a.reason)  # noqa: E731
        now = view.as_of((ENV, "book", M1), max_age_ns=self.age)
        steps = []
        for back in (2, 1, 0):
            at = view.now_ns - back * S
            a = view.book_at(M1, at, max_age_ns=self.age)
            value, reason = cell(a)
            steps.append(Step(at, (value,), (reason,), stamp_of(a)))
        return TERMS, (Value("bid", *cell(now), stamp_of(now)),), (Sequence("path", tuple(steps)),)


def row(t, **kw):
    return UniverseRow(Sample(ENV, "quotes", ("event", "E"), int(t * S) + TIES, "q/1"), "SYN", ("E",), (M1,), "g", ("book",), **kw)


def segment(t, start, deltas, conn, sub, price="0.4000"):
    t.open(start, conn, markets=(M1,), sub=sub)
    t.snap(start, 1, conn=conn, levels={"yes": [[price, "10.00"]], "no": [["0.5000", "5.00"]]})
    for i, at in enumerate(deltas):
        t.delta(at, 2 + i, conn=conn, price=price)
    return t


def restarted(back):
    """第一段录到 20 秒，买价 0.40；重启后另起一段，买价 0.41，本机读数比前一段末尾低 back 秒。"""
    t = segment(Books(), 0, (10, 20), "c1", "a")
    t.add(20, "ws_close", "c1")
    return segment(t, 20.5 - back, (21 - back, 30, 40), "c2", "a", price="0.4100")


def run(s, rows, trades=False, max_age_ns=None):
    return audit(rows, lambda: (Quotes(trades, max_age_ns), {"book": s}), SNAP, METHOD)


def summed(rows, audits, source="book"):
    return audited(rows, audits, source, snapshot_id=SNAP, method=METHOD)


def states(rows, audits):
    found = {a.sample_id: (a.state, a.cause) for a in audits if a.source == "book"}
    return [found.get(r.sample.sample_id) for r in rows]


def test_a_clock_set_back_between_segments_is_never_certified(store):  # noqa: F811
    rows = [row(t) for t in (9, 16, 18, 19.5, 28)]
    audits = list(run(store(restarted(4)), rows))
    back = ("gap", "clock_went_back")
    assert states(rows, audits) == [("valid", None), back, back, back, ("valid", None)]
    assert states(rows, run(store(restarted(0)), rows)) == [("valid", None)] * 5  # 同样重启而时钟未动的对照


def test_the_look_back_counts_not_only_the_decision_time(store):  # noqa: F811
    """决策在读数追上之后，回看的两步仍落在回拨时段内。"""
    rows = [row(21.5), row(24)]
    assert states(rows, run(store(restarted(4)), rows)) == [("gap", "clock_went_back"), ("valid", None)]


def test_audits_change_neither_slices_nor_the_denominator(store):  # noqa: F811
    s = store(restarted(4))
    rows = [*(row(t) for t in (9, 16, 28)), row(17, excluded="halted", excluded_known_at_ns=S)]
    before = [x.content_sha256() for x in build(rows, lambda: (Quotes(), {"book": s}), SNAP)]
    audits = list(run(s, rows))
    assert before == [x.content_sha256() for x in build(rows, lambda: (Quotes(), {"book": s}), SNAP)]
    out = summed(rows, audits)
    assert out == {"snapshot_id": SNAP, "method": METHOD, "samples": 4, "excluded": 1, "valid": 2, "not_valid": {"gap:clock_went_back": 1}, "unaudited": 0}
    assert summed(rows, audits[1:])["unaudited"] == 1  # 没有认证的单列，不当作有效


def test_trades_are_reported_as_unproven(store):  # noqa: F811
    """盘口连续不能证明逐笔没有漏收，所以逐笔另立一行。"""
    audits = list(run(store(restarted(0)), [row(9)], trades=True))
    assert [(a.source, a.state, a.cause) for a in audits] == [("book", "valid", None), ("book.trades", "unproven", "trades_not_certified")]


def test_the_book_that_was_used_must_itself_be_certified(store):  # noqa: F811
    """当时用的一路收到偏晚，事后另一路有效，也不能替它作证。"""
    from test_book import faulty, in_order

    t = faulty("received_late")
    faulty(None, "c2", "b", t)
    s = store(None, rows=in_order(t))
    assert s.certified_as_of(M1, 15 * S).ok
    rows = [row(11), row(16)]
    assert states(rows, run(s, rows)) == [("valid", None), ("gap", "received_late")]


@pytest.mark.parametrize("bad", [{"c1"}, {"c2"}, {"c1", "c2"}, set()], ids=["先一路被推翻", "后一路被推翻", "都被推翻", "都获认证"])
def test_the_lane_is_the_one_read_under_the_age_limit(store, bad):  # noqa: F811
    """先一路证明到 8 秒，后一路到 12 秒，上限 6 秒：13 秒读先一路，17 秒读后一路。"""
    t, good = Books().open(0, "c1", markets=(M1,), sub="a").open(0, "c2", markets=(M1,), sub="b"), {"yes": [["0.4000", "7.00"]]}
    for at, conn in ((8, "c1"), (12, "c2")):
        t.snap(at, 1, conn=conn, levels=good)
    for conn in ("c1", "c2"):
        t.snap(20, 2, conn=conn, levels={"yes": [["0.4000", "1.00"]]} if conn in bad else good)
    for conn in ("c1", "c2"):
        t.delta(40, 3, conn=conn)
    rows = [row(13), row(17)]
    wrong = ("gap", "snapshot_mismatch")
    assert states(rows, run(store(t), rows, max_age_ns=6 * S)) == [wrong if conn in bad else ("valid", None) for conn in ("c1", "c2")]


def test_a_book_too_old_to_be_read_is_not_certified(store):  # noqa: F811
    rows = [row(19)]
    assert states(rows, run(store(segment(Books(), 0, (10, 40), "c1", "a")), rows, max_age_ns=6 * S)) == [("gap", "stale")]


def test_no_records_yet_is_a_gap_and_a_proven_close_is_not(store):  # noqa: F811
    rows = [row(2)]
    late = segment(Books(), 5, (10, 20), "c1", "a")
    assert states(rows, run(store(late), rows)) == [("gap", "not_yet_available")]
    done = segment(Books(), 0, (10,), "c1", "a")
    done.frame(12, {"type": "market_lifecycle_v2", "sid": 3, "seq": 1, "msg": {"market_ticker": M1, "event_type": "determined"}})
    done.snap(12.5, 3, levels={})
    rows = [row(15)]
    assert states(rows, run(store(done), rows)) == [("valid", None)]


def test_audit_rows_round_trip(store, tmp_path):  # noqa: F811
    audits = list(run(store(restarted(4)), [row(9), row(16)]))
    key = lambda a: (a.sample_id, a.snapshot_id, a.source)  # noqa: E731
    write_rows(tmp_path / "audits.parquet", AuditRow, audits, key)
    assert sorted(read_rows(tmp_path / "audits.parquet", AuditRow), key=key) == sorted(audits, key=key)


def test_audits_of_another_source_or_twice_are_not_mixed(store):  # noqa: F811
    rows = [row(9)]
    (a,) = run(store(restarted(0)), rows)
    with pytest.raises(ValueError, match="重复"):
        summed(rows, [a, a])
    assert summed(rows, [a], "index")["unaudited"] == 1


@pytest.mark.parametrize("other", [{"snapshot_id": "old"}, {"method": "book-tables/2"}])
def test_audits_of_another_snapshot_or_method_do_not_fill_in(store, other):  # noqa: F811
    """样本不重叠时也拒绝：旧快照或另一口径的有效结论不能补上本批缺的认证。"""
    rows = [row(9), row(11)]
    a, b = run(store(restarted(0)), rows)
    with pytest.raises(ValueError, match="快照或认证方法"):
        summed(rows, [a, replace(b, **other)])
    out = summed(rows, [a])
    assert (out["samples"], out["valid"], out["unaudited"]) == (2, 1, 1)
