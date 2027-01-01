import itertools
import json
import os
import random
import shutil
import sqlite3
from pathlib import Path

import pytest
from helpers import Tape, delta, http_server, market, snapshot
from test_rest import client, pages

from kqr.book.store import BookStore
from kqr.build import build, main
from kqr.core.canonical import ListDigest, digest, sha256, utc_ns
from kqr.external.batches import BatchPlan, Input
from kqr.external.capture import ObjectClient, capture_batch
from kqr.ingest import backup as backup_module
from kqr.ingest import evidence as evidence_module
from kqr.ingest.backup import backup, restore
from kqr.ingest.catalog import capture_series, verify_runs
from kqr.ingest.evidence import verify_evidence
from kqr.ingest.rest import Endpoint, PaginationError, RequestFailed, RequestRefused
from kqr.ingest.segments import FOREVER, SCHEMA, SegmentReader, SegmentStore, StoreFailed
from kqr.standard.continuity import join_span, judge_frames, ordered
from kqr.standard.quality import Setbacks, quality_report

M1, M2 = "SYN-M1", "SYN-M2"
S = 10**9


def plan(end, markets=(M1, M2), start=0, maintenance=(), opened=None):
    return {"start_ns": start * S, "end_ns": end * S, "maintenance": [[a * S, b * S] for a, b in maintenance],
            "markets": {m: [[a * S, b * S] for a, b in (opened or [(start, end)])] for m in markets}}  # fmt: skip


def opened(tape, t, conn="c1", markets=(M1, M2), sub=None):
    tape.add(t, "ws_open", conn, subscription={"market_tickers": list(markets)}, **({"subscription_id": sub} if sub else {}))
    tape.frame(t, {"type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": 1}}, conn)
    for i, m in enumerate(markets, 1):
        tape.snap(t, i, m, conn)
    return tape


def seconds(report, m=M1):
    return [(s["state"], s["cause"], s["start_ns"] / S, s["end_ns"] / S) for s in report["markets"][m]["intervals"]]


# ---- B1、B2 守恒与分母 ----


def test_b1_downtime_counts_in_the_denominator_and_seconds_add_up():
    tape = opened(Tape(), 0)
    tape.delta(600, 3, M1)
    tape.add(620, "ws_open", "c2", subscription={"market_tickers": [M1, M2]})
    tape.frame(620, {"type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": 1}}, "c2")
    tape.snap(640, 1, M1, "c2")
    tape.snap(660, 2, M2, "c2")
    tape.delta(900, 3, M1, "c2")
    r = quality_report(tape.rows, plan(900))
    assert r["markets"][M1]["time_ns"] == {"valid": 860 * S, "gap": 20 * S, "resync": 20 * S, "maintenance": 0, "not_open": 0}
    assert r["markets"][M2]["time_ns"]["valid"] == 840 * S and r["markets"][M2]["lost_ns"] == {"awaiting_snapshot": 40 * S, "recorder_killed": 20 * S}
    assert r["total"]["coverage_ppm"] == 1700 * 1_000_000 // 1800 and r["total"]["unknown_gap_ns"] == 0
    assert quality_report(tape.rows[::-1], plan(900)) == r


def test_b1_schedule_and_maintenance_are_separate_from_losses():
    tape = opened(Tape(), 0)
    tape.delta(50, 3, M1)
    tape.add(60, "ws_close", reason="x")
    opened(tape, 80, "c2")
    tape.delta(100, 3, M1, "c2")
    r = quality_report(tape.rows, plan(100, maintenance=[(55, 70)], opened=[(10, 90)]))
    assert seconds(r) == [
        ("not_open", "outside_schedule", 0, 10), ("valid", None, 10, 50), ("gap", "connection_closed", 50, 55),
        ("maintenance", "scheduled", 55, 70), ("gap", "connection_closed", 70, 80), ("valid", None, 80, 90), ("not_open", "outside_schedule", 90, 100),
    ]  # fmt: skip
    assert r["markets"][M1]["expected_ns"] == 65 * S


def test_b2_unsubscribed_market_and_silent_tail_are_not_valid():
    tape = opened(Tape(), 0, markets=(M1,))
    tape.delta(30, 2, M1)
    r = quality_report(tape.rows, plan(100))
    assert seconds(r, M2) == [("gap", "never_subscribed", 0, 100)]
    assert seconds(r) == [("valid", None, 0, 30), ("gap", "unproven_tail", 30, 100)] and r["markets"][M1]["unproven_tail_ns"] == 70 * S


def test_b2_nothing_planned_open_has_no_coverage_figure():
    r = quality_report(opened(Tape(), 0).rows, plan(10, opened=[(20, 30)]))
    assert r["total"]["coverage_ppm"] is None and r["total"]["expected_ns"] == 0


def test_b2_unlisted_cause_is_counted_as_unknown(monkeypatch):
    import kqr.standard.quality as q

    monkeypatch.setattr(q, "KNOWN_CAUSES", q.KNOWN_CAUSES - {"unproven_tail"})
    tape = opened(Tape(), 0)
    tape.delta(30, 3, M1)
    assert quality_report(tape.rows, plan(100))["markets"][M1]["unknown_gap_ns"] == 70 * S


def test_report_window_inside_the_data():
    tape = opened(Tape(), 0)
    for i, t in enumerate((10, 20, 30, 40), 3):
        tape.delta(t, i, M1)
    r = quality_report(tape.rows, plan(35, start=15))
    assert seconds(r) == [("valid", None, 15, 35)]


def test_changing_subscriptions_hand_over_per_market():
    """换期：第二个订阅只含 M2。M1 停在第一个订阅的末尾，M2 由任一有效订阅证明。"""
    tape = opened(Tape(), 0)
    tape.delta(20, 3, M1)
    tape.add(21, "ws_close", reason="x")
    opened(tape, 25, "c2", markets=(M2,))
    tape.delta(40, 2, M2, "c2")
    r = quality_report(tape.rows, plan(40))
    assert seconds(r, M2) == [("valid", None, 0, 20), ("gap", "connection_closed", 20, 25), ("valid", None, 25, 40)]
    assert seconds(r, M1)[-1] == ("gap", "connection_closed", 20, 40)


# ---- G1-13 并行订阅 ----


def healthy(tape, times, conn, first=3):
    for i, t in enumerate(times, first):
        tape.delta(t, i, M1, conn)


def single(end=100):
    tape = opened(Tape(), 0)
    healthy(tape, range(10, end + 1, 10), "c1")
    return quality_report(tape.rows, plan(end))["total"]["time_ns"]


def interleaved(other):
    """c1 每 10 秒一帧，始终连续；other 在各时刻向另一个声明为冗余的订阅写入。"""
    tape = opened(Tape(), 0, sub="a")
    for i, t in enumerate(range(10, 101, 10), 3):
        for act in other.get(t, []):
            act(tape, t)
        tape.delta(t, i, M1)
    return tape


def b_open(tape, t, conn="c2", sub="b"):
    """只打开连接，没有快照。"""
    opened(tape, t, conn, sub=sub)
    del tape.rows[-2:]


@pytest.mark.parametrize("other", [
    {30: [b_open]},  # 一直没有快照
    {30: [b_open], 40: [lambda x, t: x.snap(t, 1, M1, "c2")], 50: [lambda x, t: x.delta(t, 9, M1, "c2")]},  # 断号
    {30: [b_open], 40: [lambda x, t: x.snap(t, 1, M1, "c2")], 60: [lambda x, t: x.add(t, "ws_close", "c2", reason="x")], 70: [lambda x, t: b_open(x, t, "c3")]},
    {30: [lambda x, t: opened(x, t, "c2", sub="b")], 40: [lambda x, t: x.delta(t, 3, M1, "c2", d="99.00")]},  # 同 sid、同 seq、不同内容
])  # fmt: skip
def test_g1_13_second_connection_cannot_hurt_a_healthy_one(other):
    r = quality_report(interleaved(other).rows, plan(100))
    assert r["total"]["time_ns"] == single() and r["markets"][M1]["lost_ns"] == {}


def test_g1_13_either_side_covers_and_only_common_loss_is_a_gap():
    tape = opened(opened(Tape(), 0, sub="a"), 5, "c2", sub="b")
    for i, t in enumerate(range(10, 101, 10), 3):
        if t <= 50:
            tape.delta(t, i, M1)
        if t <= 30 or t >= 80:
            tape.delta(t, i, M1, "c2")
        if t == 30:
            tape.add(31, "ws_close", "c2", reason="x")
        if t == 50:
            tape.add(51, "ws_close", "c1", reason="x")
        if t == 70:
            opened(tape, 70, "c3", sub="a")
            tape.delta(100, 3, M1, "c3")
    r = quality_report(resequenced(tape.rows), plan(100))  # 采集序号与收到先后一致，否则等于时钟回拨
    assert seconds(r) == [("valid", None, 0, 50), ("gap", "connection_closed", 50, 70), ("valid", None, 70, 100)]


def test_g1_13_increments_are_never_stitched_across_connections():
    """c1 断在 seq 4，缺的那一帧只有 c2 收到；c2 没有快照，因此两边都不能证明。"""
    tape = opened(Tape(), 0, sub="a")
    b_open(tape, 1)
    tape.delta(10, 3, M1)
    tape.delta(20, 4, M1, "c2")
    tape.delta(30, 5, M1)
    tape.delta(40, 6, M1)
    tape.delta(40, 5, M1, "c2")
    r = quality_report(tape.rows, plan(40))
    assert r["markets"][M1]["time_ns"]["valid"] == 10 * S


def test_g1_13_reconnect_keeps_state_and_isolates_late_frames():
    """收盘证据在第一代连接，空快照在第二代；第一代关闭后的迟到帧不起作用。"""
    tape = opened(Tape(), 0)
    tape.frame(10, {"type": "market_lifecycle_v2", "sid": 9, "seq": 1, "msg": {"market_ticker": M1, "event_type": "determined"}})
    tape.delta(20, 3, M2)
    tape.add(21, "ws_close", reason="x")
    tape.add(30, "ws_open", "c2", subscription={"market_tickers": [M1, M2]})
    tape.frame(30, {"type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": 1}}, "c2")
    tape.snap(40, 1, M1, "c2", yes=())
    tape.delta(41, 4, M2)
    tape.snap(42, 2, M2, "c2")
    tape.delta(50, 3, M2, "c2")
    r = quality_report(tape.rows, plan(50))
    assert seconds(r)[-1] == ("not_open", "book_closed", 40, 50)
    assert seconds(r, M2) == [("valid", None, 0, 20), ("gap", "connection_closed", 20, 30), ("resync", "awaiting_snapshot", 30, 42), ("valid", None, 42, 50)]


def late_tape(a, b, markets=(M1, M2)):
    """A 第 10 秒收到 seq 3，无关闭记录；B 第 20 秒打开、30 秒收到快照；第 25 秒到达 A 的 seq 4。"""
    tape = opened(Tape(), 0, sub=a)
    tape.delta(10, 3, M1)
    b_open(tape, 20, sub=b)
    tape.rows[-2]["subscription"] = {"market_tickers": list(markets)}
    tape.delta(25, 4, M1)
    tape.snap(30, 1, M1, "c2")
    tape.delta(40, 2, M1, "c2")
    return tape


@pytest.mark.parametrize("a,b,reason", [("p", "p", "same_subscription"), (None, None, "identity_undeclared"), ("p", None, "identity_undeclared"), (None, "p", "identity_undeclared")])
@pytest.mark.parametrize("markets", [(M1, M2), (M1,)])
def test_g1_13_late_frame_does_not_prove_the_old_connection_alive(a, b, reason, markets):
    r = quality_report(late_tape(a, b, markets).rows, plan(40))
    assert seconds(r) == [("valid", None, 0, 10), ("gap", "recorder_killed", 10, 20), ("resync", "awaiting_snapshot", 20, 30), ("valid", None, 30, 40)]
    assert r["late_connections"] == [{"connection": "c1", "superseded_by": "c2", "late_frames": 1, "reason": reason}]


def test_g1_13_declared_redundancy_lets_the_old_connection_testify():
    r = quality_report(late_tape("a", "b").rows, plan(40))
    assert seconds(r)[0] == ("valid", None, 0, 25) and seconds(r)[-1] == ("valid", None, 30, 40) and r["late_connections"] == []


def test_g1_13_late_conflicting_frame_still_revokes():
    """迟到帧不能作证，但与旧帧同键异文时，旧帧的证据仍须撤回。"""
    tape = late_tape("p", "p")
    late = next(x for x in tape.rows if x["received_at_ns"] == 25 * S)
    late["raw"] = late["raw"].replace('"seq": 4', '"seq": 3').replace("1.00", "9.00")
    late["raw_sha256"] = sha256(late["raw"])
    assert seconds(quality_report(tape.rows, plan(40))) == [
        ("gap", "sequence_conflict", 0, 20), ("resync", "awaiting_snapshot", 20, 30), ("valid", None, 30, 40),
    ]  # fmt: skip


def test_g1_13_undeclared_connections_on_other_markets_are_untouched():
    tape = opened(Tape(), 0, markets=(M1,))
    opened(tape, 5, "c2", markets=(M2,))
    tape.delta(20, 2, M1)
    tape.delta(20, 2, M2, "c2")
    r = quality_report(tape.rows, plan(20))
    assert seconds(r) == [("valid", None, 0, 20)] and seconds(r, M2)[-1] == ("valid", None, 5, 20)


def test_g1_13_proven_close_holds_for_every_subscription():
    tape = opened(Tape(), 0, sub="a")
    opened(tape, 1, "c2", sub="b")
    tape.frame(10, {"type": "market_lifecycle_v2", "sid": 9, "seq": 1, "msg": {"market_ticker": M1, "event_type": "determined"}})
    tape.snap(20, 3, M1, yes=())
    for i, t in enumerate((20, 30), 3):
        tape.delta(t, i, M2, "c2")
    r = quality_report(tape.rows, plan(30))
    assert seconds(r) == [("valid", None, 0, 20), ("not_open", "book_closed", 20, 30)]


@pytest.mark.parametrize("damage,lost", [((22, 24), (22, 30)), ((None, None), (0, 40))])
def test_damaged_segment_is_never_valid(damage, lost):
    """损坏段覆盖的时段到下一条已封记录为止；范围未知时整个报告时段不可认证。"""
    tape = opened(Tape(), 0)
    for i, t in enumerate((10, 20, 30, 40), 3):
        tape.delta(t, i, M1)
    a, b = (x if x is None else x * S for x in damage)
    r = quality_report(tape.rows, plan(40), [{"name": "d", "start_ns": a, "end_ns": b}])
    bad = [s for s in seconds(r) if s[0] == "gap"]
    assert bad == [("gap", "damaged_segment", *lost)] and r["total"]["unknown_gap_ns"] == 0
    assert sum(r["markets"][M1]["time_ns"].values()) == 40 * S


def test_damage_on_disk_reaches_the_report(tmp_path):
    clock = itertools.count(1 * S, S)
    s = SegmentStore(tmp_path, environment="synthetic", clock=lambda: 100 * S)
    for t in range(1, 5):
        s.append({"kind": "note", "raw": f"r{t}", "received_at_ns": (100 + t) * S})
    s.flush()
    path, data = s._path, bytearray(s._path.read_bytes())
    s._file.close()
    s.db.close()
    s._lock.close()
    data[data.index(b'"r2"') + 1] ^= 0xFF
    path.write_bytes(data)
    SegmentStore(tmp_path, environment="synthetic", clock=lambda: next(clock)).close()
    (d,) = SegmentReader(tmp_path).damaged_spans()
    assert (d["start_ns"], d["end_ns"]) == (0, FOREVER)  # 前后都没有完好的段
    r = build(tmp_path, plan(200, start=90))
    assert seconds(r["quality"]) == [("gap", "damaged_segment", 90, 200)]


@pytest.mark.parametrize("old,new", [(b'"received_at_ns":12000000000', b'"received_at_ns":19000000000'), (b'"received_at_ns":28000000000', b'"received_at_ns":21000000000')], ids=["最早后移", "最晚前移"])
@pytest.mark.parametrize("stuck", [False, True])
@pytest.mark.parametrize("lost", [False, True], ids=["清单保留", "首次重启前清单丢失"])
def test_g1_109_01_a_damaged_segment_is_bounded_by_its_intact_neighbours(tmp_path, monkeypatch, old, new, stuck, lost):
    """段内时刻不可信：从上一条已封记录（10 秒）到下一段首条（30 秒）都是缺口。报告与盘口库一致，重建清单后也一样。"""
    from kqr.book.build import main

    root, real = tmp_path / "d", os.replace
    tape = Tape()
    opened(tape, 0, markets=(M1,), sub="a")
    tape.rows[0]["subscription"]["use_yes_price"] = False
    for i, t in enumerate((10, 12, 20, 28, 30, 40), 2):
        tape.delta(t, i, M1)
    parts = [tape.rows[:-5], tape.rows[-5:-2], tape.rows[-2:]]
    strip = lambda rec: {k: v for k, v in rec.items() if k not in ("ingest_seq", "raw_ref", "raw_sha256", "environment", "recorder_instance_id")}  # noqa: E731
    late = lambda: 10**18  # 积压时段头晚于其中的记录  # noqa: E731
    with pytest.raises(StoreFailed), SegmentStore(root, environment="synthetic", clock=late) as s:
        for x in parts[0]:
            s.append(strip(x))
        s.seal()
        promote = s._promote
        s._promote = lambda path: (path.write_bytes(path.read_bytes().replace(old, new)), promote(path))[1]
        if stuck:
            monkeypatch.setattr(os, "replace", lambda a, b: (_ for _ in ()).throw(OSError(5, "I/O error")) if Path(b).parent.name == "damaged" else real(a, b))
        for x in parts[1]:
            s.append(strip(x))
        s.seal()
    monkeypatch.setattr(os, "replace", real)
    if lost:
        fresh_manifest(root)
    with SegmentStore(root, environment="synthetic", clock=late) as s:
        rest = opened(Tape(), 30, conn="c2", markets=(M1,), sub="a")
        rest.rows[0]["subscription"]["use_yes_price"] = False
        rest.delta(40, 2, M1, "c2")
        for x in rest.rows:
            s.append(strip(x))
    for again in range(2):
        if again:
            fresh_manifest(root)
            SegmentStore(root, environment="synthetic").close()
        (d,) = SegmentReader(root).damaged_spans()
        assert d["start_ns"] == 10 * S and 30 * S - 1 <= d["end_ns"]
        r = build(root, plan(40, (M1,)))["quality"]
        lost = [(c, a, b) for state, c, a, b in seconds(r) if state != "valid"]
        assert lost[0][:2] == ("damaged_segment", 10) and lost[-1][2] == 30 and all(a[2] == b[1] for a, b in zip(lost, lost[1:]))
        out = tmp_path / f"book{again}"
        assert main(["--data-dir", str(root), "--out", str(out)]) == 0
        book = BookStore(out)
        assert [book.as_of(("synthetic", "book", M1), t * S + 1000, max_age_ns=None, min_tier="V2").ok for t in (9, 11, 15, 25, 29, 31)] == [True, False, False, False, False, True]


def test_g1_109_01_no_report_or_book_when_the_damaged_directory_cannot_be_listed(tmp_path, monkeypatch):
    """损坏段列不出时不出报告，也不建盘口库，不能当作没有损坏。"""
    from test_writer import unreadable

    from kqr.book.build import main as build_book

    tape = Tape()
    opened(tape, 0, markets=(M1,), sub="a")
    tape.rows[0]["subscription"]["use_yes_price"] = False
    root = tmp_path / "d"
    with SegmentStore(root, environment="synthetic") as s:
        for x in tape.rows:
            s.append({k: v for k, v in x.items() if k not in ("ingest_seq", "raw_ref", "raw_sha256", "environment", "recorder_instance_id")})
    wanted = plan(40, (M1,))
    for nth in range(1, 10):
        with monkeypatch.context() as m:
            seen = unreadable(m, root / "damaged", nth)
            try:
                build(root, wanted)
            except StoreFailed:
                continue
            assert len(seen) < nth
            break
    assert nth > 1
    unreadable(monkeypatch, root / "damaged", 1)
    try:
        code = build_book(["--data-dir", str(root), "--out", str(tmp_path / "book")])
    except StoreFailed:
        code = 1
    assert code != 0 and not (tmp_path / "book").exists()


# ---- G1-08 流式判定与全量定义一致 ----


def brute(rows):
    groups = {}
    for r in sorted(rows, key=lambda r: r["ingest_seq"]):
        m = json.loads(r["raw"])
        groups.setdefault((r["connection_instance_id"], m["sid"], m["seq"]), []).append(r)
    dup, bad = set(), set()
    for g in groups.values():
        if len({r["raw_sha256"] for r in g}) == 1:
            dup |= {r["raw_ref"] for r in g[1:]}
        else:
            bad |= {r["raw_ref"] for r in g}
    return dup, bad


def test_g1_08_streaming_verdicts_match_the_full_definition():
    rng = random.Random(7)
    for _ in range(200):
        tape = Tape()
        for t in range(rng.randint(1, 25)):
            tape.frame(t, {"sid": rng.randint(1, 2), "seq": rng.randint(1, 8), "v": rng.randint(0, 1)}, rng.choice(("c1", "c2")))
        for rows in (tape.rows, tape.rows[::-1], lambda t=tape: iter(t.rows)):
            v = judge_frames(ordered(rows))
            assert (v.duplicates, v.conflicts) == brute(tape.rows)


def test_streaming_source_must_be_in_order():
    tape = opened(Tape(), 0)
    with pytest.raises(ValueError):
        judge_frames(ordered(lambda: iter(tape.rows[::-1])))


# ---- 切点移动、续传、G1-09 ----


class Exchange:
    """两侧目录。市场可在任意请求之后从实时侧迁往历史侧，切点随之前移。每页一个市场。"""

    def __init__(self, live, past=()):
        self.live, self.past, self.cut, self.fail_at, self.hooks = list(live), list(past), 1, None, {}

    def settle(self, name):
        self.live.remove(name)
        self.past.insert(0, name)  # 插在最前，续传若只从断点往后读就会漏掉
        self.cut += 1

    def respond(self, path, q, n):
        if n == self.fail_at:
            return 400, {}, {}
        if path == "/historical/cutoff":
            body = {"market_settled_ts": f"2030-01-0{self.cut}T00:00:00Z"}
        else:
            names = self.live if path == "/markets" else self.past
            after = q.get("cursor")
            at = 0 if after is None else next((i + 1 for i, x in enumerate(names) if x == after), 0)
            row = names[at : at + 1]
            body = {"markets": [market(f"SYN-{x}") for x in row], "cursor": row[0] if at + 1 < len(names) else ""}
        if hook := self.hooks.pop(n, None):
            hook()
        return 200, {}, body


@pytest.mark.parametrize("fail_at", [3, 4, 6, 7])
def test_a1_cutoff_moves_while_interrupted(tmp_path, fail_at):
    """第 fail_at 次请求中断，期间一个市场从实时迁往历史，再续传。每个市场至少出现一次，且能由段文件证明。"""
    ex = Exchange("ABC", "XYZ")
    ex.fail_at = fail_at
    with http_server(ex.respond) as (port, seen):
        with SegmentStore(tmp_path, environment="synthetic") as s, pytest.raises(RequestFailed):
            capture_series(s, client(port), "SYN", pages_per_segment=1)
        (run,) = verify_runs(SegmentReader(tmp_path).records()).values()
        assert run["problems"]  # 中断时不得声称完整
        ex.fail_at = None
        ex.settle("C")
        with SegmentStore(tmp_path, environment="synthetic") as s:
            capture_series(s, client(port), "SYN", pages_per_segment=1)
    (run,) = verify_runs(SegmentReader(tmp_path).records()).values()
    assert run["problems"] == [] and run["cutoff_moved"]
    assert run["tickers"] == [f"SYN-{x}" for x in "ABCXYZ"]


def test_a1_stale_cursor_abandons_the_run_instead_of_jamming(tmp_path):
    ex = Exchange("ABC", "X")
    ex.fail_at = 4
    with http_server(ex.respond) as (port, _):
        def go():
            with SegmentStore(tmp_path, environment="synthetic") as s:
                return capture_series(s, client(port), "SYN", pages_per_segment=1)

        with pytest.raises(RequestFailed):
            go()
        ex.live, ex.fail_at = ["C", "D"], None  # 断点所在的市场消失，旧游标被静默当成第一页
        with pytest.raises(PaginationError):
            go()
        go()
    old, new = verify_runs(SegmentReader(tmp_path).records()).values()
    assert old["problems"] and new["problems"] == [] and new["tickers"] == ["SYN-C", "SYN-D", "SYN-X"]


def test_a1_finished_run_is_followed_by_a_fresh_one(tmp_path):
    ex = Exchange("AB", "X")
    with http_server(ex.respond) as (port, _):
        for _ in range(2):
            with SegmentStore(tmp_path, environment="synthetic") as s:
                capture_series(s, client(port), "SYN")
            ex.settle("B") if "B" in ex.live else None
    runs = list(verify_runs(SegmentReader(tmp_path).records()).values())
    assert len(runs) == 2 and all(r["problems"] == [] and r["tickers"] == ["SYN-A", "SYN-B", "SYN-X"] for r in runs)


def test_a1_proof_rejects_missing_or_misordered_evidence(tmp_path):
    ex = Exchange("AB", "XY")
    with http_server(ex.respond) as (port, _), SegmentStore(tmp_path, environment="synthetic") as s:
        capture_series(s, client(port), "SYN")
    rows = list(SegmentReader(tmp_path).records())
    problems = lambda rs: next(iter(verify_runs(rs).values()))["problems"]  # noqa: E731
    assert [r["path"] for r in rows] == ["/historical/cutoff", "/markets", "/markets", "/historical/markets", "/historical/markets", "/historical/cutoff"]
    assert problems(rows) == []
    assert problems(rows[:2] + rows[3:]) == ["incomplete:/markets"] and problems(rows[:4] + rows[5:]) == ["incomplete:/historical/markets"]
    assert problems(rows[:1] + rows[2:]) == ["broken_chain:/markets", "incomplete:/markets"]
    assert problems(rows[:-1]) == ["cutoff_not_bracketed"]
    assert problems([{**r, "ingest_seq": 1.5} if i == 3 else r for i, r in enumerate(rows)]) == ["historical_before_live_finished"]
    assert problems([{**r, "raw": '{"market_settled_ts":"2029-01-01T00:00:00Z"}'} if i == 5 else r for i, r in enumerate(rows)]) == ["cutoff_moved_back"]


# ---- G1-12 真实发生的链 ----


def run_rows(*steps):
    """步骤：("cut", 时间) 或 (侧, 游标, 下一游标, 市场…)。"""
    out = []
    for n, (side, *x) in enumerate(steps):
        rec = {"kind": "rest_page", "ingest_seq": n, "run_id": "r", "series": "SYN"}
        if side == "cut":
            out.append({**rec, "path": "/historical/cutoff", "params": {}, "raw": json.dumps({"market_settled_ts": x[0]})})
            continue
        cursor, following, *names = x
        params = {"series_ticker": "SYN", "limit": 1, "cursor": cursor}
        body = {"markets": [{"ticker": t} for t in names], "cursor": following}
        out.append({**rec, "path": {"L": "/markets", "H": "/historical/markets"}[side], "params": params, "raw": json.dumps(body)})
    return out


def proof(rows):
    return verify_runs(rows)["r"]


T0, T1 = "2030-01-01T00:00:00Z", "2030-01-02T00:00:00Z"
LIVE, PAST = [("L", None, "a", "A"), ("L", "a", "", "B")], [("H", None, "", "X")]


def test_g1_12_first_cutoff_must_precede_the_live_side():
    assert proof(run_rows(("cut", T0), *LIVE, *PAST, ("cut", T0)))["problems"] == []
    assert proof(run_rows(*LIVE, ("cut", T0), *PAST, ("cut", T1)))["problems"] == ["cutoff_not_bracketed"]


def test_g1_12_pages_out_of_real_order_do_not_chain():
    r = proof(run_rows(("cut", T0), *LIVE[::-1], *PAST, ("cut", T0)))
    assert not r["chain_complete"] and "broken_chain:/markets" in r["problems"]


def test_g1_12_old_branch_counts_as_observed_only():
    r = proof(run_rows(("cut", T0), LIVE[0], ("L", "a", "b", "B"), ("L", "b", "", "OLD"), ("cut", T0), ("L", "a", "", "B"), *PAST, ("cut", T0)))
    assert r["chain_complete"] and r["tickers"] == ["A", "B", "X"] and r["observed"] == ["A", "B", "OLD", "X"]
    # 旧分支曾走到尽头，不能替未走完的新分支作证
    r = proof(run_rows(("cut", T0), *LIVE, ("cut", T0), ("L", None, "a", "A"), *PAST, ("cut", T0)))
    assert r["problems"] == ["incomplete:/markets"]


def test_g1_12_plain_retry_of_a_page_is_fine():
    r = proof(run_rows(("cut", T0), LIVE[0], LIVE[1], ("cut", T0), LIVE[1], *PAST, ("cut", T1)))
    assert r["chain_complete"] and r["cutoff_moved"] and not r["universe_verified"]


@pytest.mark.parametrize("a,b,bad", [
    ("2030-01-01T00:00:00Z", "2030-01-01T00:00:00.5Z", None), ("2030-01-01T00:00:00.5Z", "2030-01-01T00:00:00Z", "cutoff_moved_back"),
    ("2030-01-01T00:00:00.000000001Z", "2030-01-01T00:00:00.000000002Z", None), ("2030-01-01T02:00:00+02:00", "2030-01-01T00:00:00Z", None),
    ("2030-01-01T00:00:00", "2030-01-01T00:00:00Z", "cutoff_unreadable"), (None, "2030-01-01T00:00:00Z", "cutoff_unreadable"),
])  # fmt: skip
def test_g1_12_cutoffs_compare_as_times(a, b, bad):
    assert proof(run_rows(("cut", a), *LIVE, *PAST, ("cut", b)))["problems"] == ([bad] if bad else [])


@pytest.mark.parametrize("change", [{"series_ticker": "OTHER"}, {"status": "open"}, {"limit": 2}])
def test_g1_12_every_page_keeps_series_and_filters(change):
    rows = run_rows(("cut", T0), *LIVE, *PAST, ("cut", T0))
    rows[2]["params"] |= change
    assert proof(rows)["problems"] == ["filter_changed"]


def test_g1_12_silently_ignored_cursor_is_not_a_chain():
    r = proof(run_rows(("cut", T0), LIVE[0], ("L", "a", "", "A"), *PAST, ("cut", T0)))
    assert r["problems"] == ["cursor_ignored:/markets"]


BAD = [{}, {"cursor": None}, {"cursor": False}, {"cursor": 0}]


@pytest.mark.parametrize("bad", BAD)
@pytest.mark.parametrize("side", ["/markets", "/historical/markets"])
def test_g1_12_only_an_empty_string_ends_a_side(tmp_path, side, bad):
    """坏页在中间出现：采集端不推进到下一侧，且原文留证；离线端据已有记录判为不完整；下一次采集正常完成。"""
    ex, broken = Exchange("ABC", "XYZ"), [True]

    def respond(path, q, n):
        status, headers, body = ex.respond(path, q, n)
        if path == side and "cursor" in q and broken[0]:
            body = {"markets": body["markets"], **bad}
        return status, headers, body

    with http_server(respond) as (port, seen):
        with SegmentStore(tmp_path, environment="synthetic") as s, pytest.raises(PaginationError):
            capture_series(s, client(port), "SYN")
        paths = [p.removeprefix("/trade-api/v2") for _, p, _, _ in seen]
        assert paths[-1] == side and paths.count(side) == 2
        broken[0] = False
        with SegmentStore(tmp_path, environment="synthetic") as s:
            capture_series(s, client(port), "SYN")
    old, new = verify_runs(SegmentReader(tmp_path).records()).values()
    assert {f"incomplete:{side}", f"no_end_evidence:{side}"} <= set(old["problems"]) and not old["chain_complete"]
    assert new["chain_complete"] and new["tickers"] == [f"SYN-{x}" for x in "ABCXYZ"]


@pytest.mark.parametrize("bad", BAD)
@pytest.mark.parametrize("at,side", [(2, "/markets"), (3, "/historical/markets")])
def test_g1_12_existing_bad_records_are_never_complete(at, side, bad):
    """其余一切正常，包括首尾切点与另一侧。"""
    rows = run_rows(("cut", T0), *LIVE, *PAST, ("cut", T0))
    assert proof(rows)["chain_complete"]
    rows[at]["raw"] = json.dumps({"markets": json.loads(rows[at]["raw"])["markets"], **bad})
    assert proof(rows)["problems"] == [f"incomplete:{side}", f"no_end_evidence:{side}"]


@pytest.mark.parametrize("raw", ["", "[]", "{}", '{"markets": null, "cursor": ""}', '{"markets": [1], "cursor": ""}'])
def test_g1_12_unreadable_page_is_a_finding_not_a_crash(raw):
    rows = run_rows(("cut", T0), *LIVE, *PAST, ("cut", T0))
    rows[2]["raw"] = raw
    assert "incomplete:/markets" in proof(rows)["problems"]


def test_utc_ns_is_exact():
    assert utc_ns("1970-01-01T00:00:01.000000001Z") == 10**9 + 1 and utc_ns("1970-01-01T01:00:00+01:00") == 0


def test_g1_09_switching_source_between_pages_is_refused(tmp_path):
    good, other = Exchange("ABC", "X"), Exchange("PQR", "Q")
    with http_server(other.respond) as (alien, _), http_server(good.respond) as (port, _):
        c = client(port)
        good.hooks[2] = lambda: setattr(c, "endpoint", Endpoint("synthetic", alien))
        with SegmentStore(tmp_path, environment="synthetic") as s:
            with pytest.raises(RequestRefused):
                capture_series(s, c, "SYN", pages_per_segment=1)
            before = s.checkpoint("catalog:SYN")
        assert before["page"]["page_key"] == "SYN-A" and before["side"] == 0
        stored = [m["ticker"] for r in SegmentReader(tmp_path).records() if r["path"] != "/historical/cutoff" for m in json.loads(r["raw"])["markets"]]
        assert stored == ["SYN-A"]
        with SegmentStore(tmp_path, environment="synthetic") as s:
            capture_series(s, client(port), "SYN", pages_per_segment=1)
    (run,) = verify_runs(SegmentReader(tmp_path).records()).values()
    assert run["problems"] == [] and run["tickers"] == ["SYN-A", "SYN-B", "SYN-C", "SYN-X"]


# ---- B3、B7 重建与备份 ----


@pytest.fixture
def filled(tmp_path):
    """含行情帧、目录、天气批次、孤段接管与损坏段的数据目录。"""
    root = tmp_path / "data"
    now = itertools.count(1)
    with SegmentStore(root, environment="synthetic") as s:
        def frame(kind, conn="c1", **kw):
            s.append({"kind": kind, "source": "kalshi_ws", "connection_instance_id": conn, "received_at_ns": next(now) * S, **kw})

        frame("ws_open", subscription={"market_tickers": [M1, M2]})
        for m in ({"type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": 1}}, snapshot(1, M1), snapshot(2, M2), delta(3, M1), delta(5, M1)):
            frame("ws_frame", raw=json.dumps(m))
            s.seal()
        with http_server(pages({"/markets": {"": ([market("SYN-A")], "")}, "/historical/markets": {"": ([], "")}})) as (port, _):
            capture_series(s, client(port), "SYN")
        with http_server(lambda *a: (200, {}, "body")) as (port, _):
            p = BatchPlan("synthetic", "noaa_gfs", "m", "h", "R1", (Input("A", "/a"), Input("B", "/b")))
            capture_batch(s, ObjectClient("noaa_gfs", port), p, retrieval_mode="forward")
    return root


def test_b3_b7_rebuild_twice_and_from_backup(filled, tmp_path):
    first = build(filled, plan(20))
    assert build(filled, plan(20)) == first
    assert first["counts"] == {"definitions": 1, "trades": 0, "trade_evidence": 0, "trade_conflicts": 0, "batches": 1}
    catalog = backup(filled, tmp_path / "bak")
    restore(catalog, tmp_path / "back")
    assert build(tmp_path / "back", plan(20)) == first
    with SegmentStore(tmp_path / "back", environment="synthetic") as a, SegmentStore(filled, environment="synthetic") as b:
        for table in ("raw_segments", "checkpoints", "record_index", "adoptions", "damages"):
            assert a.db.execute(f"SELECT * FROM {table} ORDER BY 1,2").fetchall() == b.db.execute(f"SELECT * FROM {table} ORDER BY 1,2").fetchall()
        a.append({"kind": "note", "raw": "x", "received_at_ns": 1})  # 恢复后可继续录制


def test_b7_backup_while_recording_and_incrementally(filled, tmp_path):
    with SegmentStore(filled, environment="synthetic") as s:
        s.append({"kind": "note", "raw": "unsealed", "received_at_ns": 1})
        one = backup(filled, tmp_path / "bak")
        s.seal()
        two = backup(filled, tmp_path / "bak")
    for n, (c, extra) in enumerate(((one, 0), (two, 1))):
        restore(c, tmp_path / f"r{n}")
        SegmentStore(tmp_path / f"r{n}", environment="synthetic").close()
        assert len([r for r in SegmentReader(tmp_path / f"r{n}").records() if r["kind"] == "note"]) == extra


@pytest.mark.parametrize("part", ["sealed", "blobs", "manifest"])
@pytest.mark.parametrize("how", ["flip", "remove"])
def test_b7_damaged_backup_is_refused(filled, tmp_path, part, how):
    catalog = backup(filled, tmp_path / "bak")
    victim = next((tmp_path / "bak").glob("manifest-*") if part == "manifest" else (tmp_path / "bak" / part).iterdir())
    if how == "remove":
        victim.unlink()
    else:
        data = bytearray(victim.read_bytes())
        data[len(data) // 2] ^= 0xFF
        victim.write_bytes(data)
    with pytest.raises(StoreFailed):
        restore(catalog, tmp_path / "back")
    assert not (tmp_path / "back").exists() and not list(tmp_path.glob("*restoring*"))
    if part == "manifest":
        return
    if how == "flip":  # 备份盘上已被改动的文件不得被静默沿用或覆盖
        with pytest.raises(StoreFailed):
            backup(filled, tmp_path / "bak")
        assert len(list((tmp_path / "bak").glob("backup-*.json"))) == 1
    else:  # 被删的文件由下次备份补齐
        restore(backup(filled, tmp_path / "bak"), tmp_path / "again")
        assert build(tmp_path / "again", plan(20)) == build(filled, plan(20)) and victim.exists()


# ---- G1-10 原始证据齐全 ----


def drop_blob(root):
    next((root / "blobs").iterdir()).unlink()


def change_blob(root):
    p = next((root / "blobs").iterdir())
    p.chmod(0o644)
    p.write_bytes(b"BODY")


def drop_last_segment(root):
    (root / "sealed" / f"{SegmentReader(root).segments[-1]}.jsonl").unlink()


def drop_segment_and_row(root):
    """清单由段文件重建过，已不记得少了哪一段；序号断开仍可发现。"""
    (root / "sealed" / f"{SegmentReader(root).segments[2]}.jsonl").unlink()
    for p in root.glob("manifest.sqlite3*"):
        p.unlink()
    SegmentStore(root, environment="synthetic").close()


def drop_manifest(root):
    (root / "manifest.sqlite3").unlink()


def link_blob(root):
    p = next((root / "blobs").iterdir())
    p.rename(root.parent / "elsewhere")
    p.symlink_to(root.parent / "elsewhere")


@pytest.mark.parametrize("harm", [drop_blob, change_blob, drop_last_segment, drop_segment_and_row, drop_manifest, link_blob])
def test_g1_10_missing_evidence_is_refused_before_publishing(filled, tmp_path, harm):
    harm(filled)
    with pytest.raises(StoreFailed):
        build(filled, plan(20))
    with pytest.raises(StoreFailed):
        backup(filled, tmp_path / "bak")
    left = [p for p in (tmp_path / "bak").iterdir() if p.is_file()] if (tmp_path / "bak").exists() else []
    assert left == []
    (tmp_path / "plan.json").write_text(json.dumps(plan(20)))
    assert main(["--data-dir", str(filled), "--plan", str(tmp_path / "plan.json"), "--out", str(tmp_path / "out.json")]) == 1
    assert not (tmp_path / "out.json").exists()


def rewrite(catalog, change, sign=True):
    c = json.loads(catalog.read_text())
    c.pop("catalog_sha256")
    old = digest(c)
    change(c)
    catalog.write_text(json.dumps({**c, "catalog_sha256": digest(c) if sign else old}))


@pytest.mark.parametrize("sign", [True, False])
@pytest.mark.parametrize("part", ["sealed/", "blobs/"])
def test_g1_10_catalog_missing_an_entry_is_refused(filled, tmp_path, part, sign):
    catalog = backup(filled, tmp_path / "bak")
    rewrite(catalog, lambda c: c["files"].pop(next(n for n in c["files"] if n.startswith(part))), sign)
    with pytest.raises(StoreFailed):
        restore(catalog, tmp_path / "back")
    assert not (tmp_path / "back").exists() and not list(tmp_path.glob("*restoring*"))


def test_g1_10_shared_object_reads_back_after_restore(filled, tmp_path):
    refs = [r["blob_sha256"] for r in SegmentReader(filled).records() if r["kind"] == "external_object"]
    assert len(refs) == 2 and len(set(refs)) == 1
    restore(backup(filled, tmp_path / "bak"), tmp_path / "back")
    with SegmentStore(tmp_path / "back", environment="synthetic") as s:
        assert s.blob(refs[0]) == b"body"


def test_g1_10_sealing_while_copying(filled, tmp_path, monkeypatch):
    copy, calls = backup_module._copy, []
    with SegmentStore(filled, environment="synthetic") as s:

        def slow(*a):
            if not calls:
                s.append({"kind": "external_object", "blob_sha256": s.put_blob(b"new"), "size_bytes": 3, "received_at_ns": 1})
                s.seal()
            calls.append(a)
            copy(*a)

        monkeypatch.setattr(backup_module, "_copy", slow)
        before = len(SegmentReader(filled).segments)
        catalog = backup(filled, tmp_path / "bak")
    restore(catalog, tmp_path / "back")
    assert len(SegmentReader(tmp_path / "back").segments) == before == len(SegmentReader(filled).segments) - 1


def test_g1_10_sealed_but_unregistered_segment_is_adoptable(filled, tmp_path):
    db = sqlite3.connect(filled / "manifest.sqlite3")
    last = SegmentReader(filled).segments[-1]
    with db:
        db.execute("DELETE FROM raw_segments WHERE sha256=?", (last,))
    db.close()
    restore(backup(filled, tmp_path / "bak"), tmp_path / "back")
    with SegmentStore(tmp_path / "back", environment="synthetic") as s:
        assert s.db.execute("SELECT 1 FROM raw_segments WHERE sha256=?", (last,)).fetchone()


def test_g1_10_adopted_and_damaged_originals_are_required(tmp_path):
    root = tmp_path / "data"
    for n, tail in enumerate((b'{"half', b'BAD\n{"kind":"note","ingest_seq":9}\n')):
        s = SegmentStore(root, environment="synthetic")
        s.append({"kind": "note", "raw": f"r{n}", "received_at_ns": 1})
        s.flush()
        path = s._path
        s._file.close()
        s.db.close()
        s._lock.close()
        with open(path, "ab") as f:
            f.write(tail)
    SegmentStore(root, environment="synthetic").close()
    for part in ("adopted", "damaged"):
        copy = tmp_path / part
        shutil.copytree(root, copy)
        restore(backup(copy, tmp_path / f"{part}-bak"), tmp_path / f"{part}-back")
        (victim,) = (copy / part).iterdir()
        victim.unlink()
        with pytest.raises(StoreFailed):
            backup(copy, tmp_path / f"{part}-bak")


@pytest.mark.parametrize("part", ["adopted", "damaged"])
@pytest.mark.parametrize("name", ["note.json", "x.jsonl", ".hidden"])
def test_g1_10_foreign_file_is_refused_at_the_source(filled, tmp_path, part, name):
    (filled / part / name).write_text("{}")
    with pytest.raises(StoreFailed, match="不属于"):
        build(filled, plan(20))
    with pytest.raises(StoreFailed, match="不属于"):
        backup(filled, tmp_path / "bak")
    assert not list((tmp_path / "bak").glob("*.*"))
    (filled / part / name).unlink()
    restore(backup(filled, tmp_path / "bak"), tmp_path / "back")
    assert build(tmp_path / "back", plan(20)) == build(filled, plan(20))


def test_g1_10_catalog_the_restore_side_rejects_is_never_published(filled, tmp_path, monkeypatch):
    monkeypatch.setattr(backup_module, "member_ok", lambda name: False)
    with pytest.raises(StoreFailed):
        backup(filled, tmp_path / "bak")
    assert not list((tmp_path / "bak").glob("*.*"))


@pytest.mark.parametrize("part", ["sealed", "adopted", "damaged", "blobs"])
def test_g1_10_special_files_fail_at_once(filled, tmp_path, part):
    names = {"sealed": "0" * 64 + ".jsonl", "blobs": next((filled / "blobs").iterdir()).name}
    target = filled / part / names.get(part, "0" * 8 + "-0000-0000-0000-" + "0" * 12 + "-1.jsonl")
    target.unlink(missing_ok=True)
    os.mkfifo(target)
    for action in (lambda: build(filled, plan(20)), lambda: backup(filled, tmp_path / "bak")):
        with pytest.raises(StoreFailed):
            action()


# ---- G1-11 写入范围 ----


def tree(root):
    return sorted((str(p), p.is_symlink(), p.read_bytes() if p.is_file() else None) for p in root.rglob("*"))


@pytest.mark.parametrize("target", ["data/manifest.sqlite3", "data/new.json", "data/sealed/new.json", "alias/new.json", "plan.json", "link.json", "gone/new.json"])
def test_g1_11_report_never_lands_on_inputs(filled, tmp_path, target):
    (tmp_path / "plan.json").write_text(json.dumps(plan(20)))
    (tmp_path / "alias").symlink_to(filled / "blobs")
    (tmp_path / "link.json").symlink_to(tmp_path / "outside")
    before = tree(tmp_path)
    assert main(["--data-dir", str(filled), "--plan", str(tmp_path / "plan.json"), "--out", str(tmp_path / target)]) == 1
    assert tree(tmp_path) == before


def test_g1_11_report_refuses_relocated_segments(filled, tmp_path):
    (filled / "sealed").rename(tmp_path / "other")
    (filled / "sealed").symlink_to(tmp_path / "other")
    (tmp_path / "plan.json").write_text(json.dumps(plan(20)))
    before = tree(tmp_path)
    assert main(["--data-dir", str(filled), "--plan", str(tmp_path / "plan.json"), "--out", str(tmp_path / "other" / "r.json")]) == 1
    assert tree(tmp_path) == before


@pytest.mark.parametrize("name", ["../outside", "sealed/../../outside", "/tmp/outside", "writer.lock", "open/x.jsonl", "blobs/x/y", "sealed/x.jsonl", "manifest.sqlite3"])
def test_g1_11_illegal_member_is_refused(filled, tmp_path, name):
    catalog = backup(filled, tmp_path / "bak")
    (tmp_path / "outside").write_bytes(b"evil")
    rewrite(catalog, lambda c: c["files"].update({name: sha256(b"evil")}))
    before = tree(tmp_path)
    with pytest.raises(StoreFailed):
        restore(catalog, tmp_path / "back")
    assert tree(tmp_path) == before


@pytest.mark.parametrize("text", ["", "[]", "{}", '{"format":"backup/1","files":[],"catalog_sha256":"x"}', '{"catalog_sha256":1,"files":{"a":1}}'])
def test_g1_11_malformed_catalog_is_refused(tmp_path, text):
    (tmp_path / "bak").mkdir()
    (tmp_path / "bak" / "c.json").write_text(text)
    with pytest.raises(StoreFailed):
        restore(tmp_path / "bak" / "c.json", tmp_path / "back")


@pytest.mark.parametrize("what", ["member", "directory", "catalog", "target"])
def test_g1_11_links_are_refused(filled, tmp_path, what):
    catalog = backup(filled, tmp_path / "bak")
    victim = {"member": next((tmp_path / "bak" / "blobs").iterdir()), "directory": tmp_path / "bak" / "sealed", "catalog": catalog, "target": tmp_path / "back"}[what]
    if what == "target":
        (tmp_path / "moved").mkdir()
    else:
        victim.rename(tmp_path / "moved")
    victim.symlink_to(tmp_path / "moved")
    before = tree(tmp_path)
    with pytest.raises(StoreFailed):
        restore(catalog, tmp_path / "back")
    assert tree(tmp_path) == before
    if what in ("member", "directory"):
        with pytest.raises(StoreFailed):
            backup(filled, tmp_path / "bak")


def test_g1_11_interrupted_restore_leaves_no_result_and_can_retry(filled, tmp_path, monkeypatch):
    catalog = backup(filled, tmp_path / "bak")
    monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: None)  # 被强杀时来不及清理
    monkeypatch.setattr(backup_module, "verify_evidence", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        restore(catalog, tmp_path / "back")
    assert not (tmp_path / "back").exists() and list(tmp_path.glob(".back.restoring-*"))
    monkeypatch.undo()
    restore(catalog, tmp_path / "back")
    assert build(tmp_path / "back", plan(20)) == build(filled, plan(20))


def test_g1_11_target_filled_meanwhile_is_kept(filled, tmp_path, monkeypatch):
    catalog, verify = backup(filled, tmp_path / "bak"), backup_module.verify_evidence

    def slow(root):
        (tmp_path / "back").mkdir()
        (tmp_path / "back" / "mine").write_text("x")
        return verify(root)

    monkeypatch.setattr(backup_module, "verify_evidence", slow)
    with pytest.raises(StoreFailed):
        restore(catalog, tmp_path / "back")
    assert os.listdir(tmp_path / "back") == ["mine"] and not list(tmp_path.glob("*restoring*"))


def test_b7_restore_needs_an_empty_target(filled, tmp_path):
    catalog = backup(filled, tmp_path / "bak")
    with pytest.raises(StoreFailed):
        restore(catalog, filled)
    with pytest.raises(ValueError):
        backup(filled, filled / "bak")


def test_build_command_is_deterministic_and_read_only(filled, tmp_path, capsys):
    (tmp_path / "plan.json").write_text(json.dumps(plan(20)))
    before = sorted((p, p.stat().st_mtime_ns) for p in filled.rglob("*"))
    for n in "12":
        assert main(["--data-dir", str(filled), "--plan", str(tmp_path / "plan.json"), "--out", str(tmp_path / n)]) == 0
    assert (tmp_path / "1").read_bytes() == (tmp_path / "2").read_bytes()
    assert sorted((p, p.stat().st_mtime_ns) for p in filled.rglob("*")) == before
    assert main(["--data-dir", str(tmp_path / "none"), "--plan", str(tmp_path / "plan.json"), "--out", str(tmp_path / "3")]) == 1


# ---- G1-14 读取次数与异常帧归集 ----


def test_g1_14_reads_do_not_grow_with_subscriptions_or_damage():
    def reads(lanes, damaged):
        tape, n = Tape(), [0]
        for i in range(lanes):
            opened(tape, i, f"c{i}", markets=(f"SYN-{i}",), sub=f"s{i}")

        def source():
            n[0] += 1
            return iter(tape.rows)

        damages = [{"name": str(i), "start_ns": i * S, "end_ns": i * S + 1} for i in range(damaged)]
        quality_report(source, plan(lanes, markets=[f"SYN-{i}" for i in range(lanes)]), damages)
        return n[0]

    assert reads(1, 0) == reads(20, 20) <= 5


def test_g1_14_anomalies_are_counted_per_market_and_hour():
    hour = 3600
    tape = opened(Tape(), 0)
    for t, seq, m in ((10, 3, M1), (hour + 10, 4, M2)):
        first = tape.delta(t, seq, m)
        tape.frame(t + 1, first["raw"])
        tape.frame(t + 2, first["raw"])
    tape.delta(2 * hour + 10, 5, M1)
    tape.delta(2 * hour + 11, 5, M1, d="7.00")
    other = tape.frame(2 * hour + 20, {"type": "ticker", "sid": 9, "seq": 1, "msg": {"market_ticker": "SYN-X"}})
    tape.frame(2 * hour + 21, other["raw"])
    r = quality_report(tape.rows, plan(3 * hour))
    row = lambda h, d, c: {"hour_ns": h * hour * S, "duplicates": d, "conflicts": c}  # noqa: E731
    assert r["markets"][M1]["frame_anomalies"] == [row(0, 2, 0), row(2, 0, 2)] and r["markets"][M2]["frame_anomalies"] == [row(1, 2, 0)]
    assert r["other_frame_anomalies"] == {"SYN-X": [row(2, 1, 0)]}
    part = quality_report(tape.rows, plan(hour + 12, start=12))  # 第 11 秒的重复在时段之前，第 3612 秒恰在结束处
    assert part["markets"][M1]["frame_anomalies"] == [row(0, 1, 0)] and part["markets"][M2]["frame_anomalies"] == [row(1, 1, 0)]


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("apart", [0, 3600])
def test_g1_31_unnamed_and_blank_markets_share_one_bucket(swap, apart):
    tape = opened(Tape(), 0)
    bodies = [{}, {"market_ticker": ""}]
    for i, body in enumerate(bodies[::-1] if swap else bodies):
        for k in range(2 + i):
            tape.frame(10 + i * apart + k, {"type": "ticker", "sid": 9, "seq": i + 1, "msg": body})
    r = quality_report(tape.rows, plan(7200))
    counts = [(x["hour_ns"] // (3600 * S), x["duplicates"]) for x in r["other_frame_anomalies"][""]]
    assert counts == ([(0, 1), (1, 2)] if apart else [(0, 3)]) and set(r["other_frame_anomalies"]) == {""}


def test_g1_14_damage_ends_at_the_next_record_in_any_order():
    tape = opened(Tape(), 0, markets=(M1,))
    for t, seq in ((10, 2), (30, 3), (50, 4)):
        tape.delta(t, seq, M1)
    spans = [(31, 40), (5, 8), (11, 12), (None, None)]
    damages = [{"name": str(i), "start_ns": None if a is None else a * S, "end_ns": None if b is None else b * S} for i, (a, b) in enumerate(spans)]
    r = quality_report(tape.rows, plan(50, markets=(M1,)), damages[:3])
    assert [(a, b) for state, cause, a, b in seconds(r) if cause == "damaged_segment"] == [(5, 10), (11, 30), (31, 50)]
    assert quality_report(tape.rows, plan(50, markets=(M1,)), damages)["markets"][M1]["time_ns"]["valid"] == 0


def broken_segment(root, at):
    """写一段后崩溃且中部损坏，再次打开时移入 damaged/。"""
    s = SegmentStore(root, environment="synthetic")
    for i in range(4):
        s.append({"kind": "ws_event", "received_at_ns": at + i})
    s.flush()
    path = s._path
    for x in (s._file, s.db, s._lock):
        x.close()
    lines = path.read_bytes().split(b"\n")
    lines[2] = b"\0"
    path.write_bytes(b"\n".join(lines))


def one_segment(root, at):
    with SegmentStore(root, environment="synthetic") as s:
        s.append({"kind": "ws_event", "received_at_ns": at})


def test_g1_29_backup_boundary_excludes_damage_that_happens_later(tmp_path, monkeypatch):
    """列出已封段之后、列出损坏段之前，录制器又封一段并留下一个损坏段。"""
    root = tmp_path / "d"
    one_segment(root, 1)
    broken_segment(root, 2)
    one_segment(root, 10)
    before = {p.name for p in (root / "damaged").iterdir()}
    real, raced = evidence_module.SegmentReader, []

    def racing(path):
        reader = real(path)
        reader.segments
        if not raced:
            raced.append(1)
            one_segment(root, 20)
            broken_segment(root, 21)
            one_segment(root, 30)
        return reader

    monkeypatch.setattr(evidence_module, "SegmentReader", racing)
    files = json.loads(backup(root, tmp_path / "b").read_text())["files"]
    assert {k for k in files if k.startswith("damaged/")} == {f"damaged/{n}" for n in before} and sum(k.startswith("sealed/") for k in files) == 2
    monkeypatch.undo()
    restore(next((tmp_path / "b").glob("backup-*.json")), tmp_path / "r")
    later = json.loads(backup(root, tmp_path / "b2").read_text())["files"]
    assert sum(k.startswith("damaged/") for k in later) == 2 and sum(k.startswith("sealed/") for k in later) == 4


def test_g1_29_damage_after_missing_segments_is_not_mistaken_for_a_race(tmp_path):
    root = tmp_path / "d"
    one_segment(root, 1)
    one_segment(root, 2)
    broken_segment(root, 3)
    one_segment(root, 10)
    for name in SegmentReader(root).segments[1:]:
        (root / "sealed" / f"{name}.jsonl").unlink()
    (root / "manifest.sqlite3").unlink()
    with sqlite3.connect(root / "manifest.sqlite3") as db:
        db.executescript(SCHEMA)
    with pytest.raises(StoreFailed, match="其间的段缺失"):
        verify_evidence(root)


def test_list_digest_equals_the_digest_of_the_whole_list():
    items = [{"b": 1, "a": None}, ["中", 1.0, ""], 3, "x"]
    for n in range(len(items) + 1):
        d = ListDigest()
        for x in items[:n]:
            d.add(x)
        assert d.hexdigest() == digest(items[:n]) and d.count == n


def orphan(root, n, tail=b'{"half', records=1):
    """崩溃留下的未封段：若干完整记录加半行，随后由下一次启动接管。返回原件名与内容。"""
    s = SegmentStore(root, environment="synthetic")
    for i in range(records):
        s.append({"kind": "note", "raw": f"r{n}-{i}", "received_at_ns": n})
    if not records:
        s._open_segment(s._seq)
    s.flush()
    path = s._path
    s._file.close(), s.db.close(), s._lock.close()
    with open(path, "ab") as f:
        f.write(tail)
    return path.name, path.read_bytes()


def fresh_manifest(root, rebuilt=True):
    """清单丢失；rebuilt 时像早期版本那样只补回段，不补接管登记。"""
    (root / "manifest.sqlite3").unlink()
    with sqlite3.connect(root / "manifest.sqlite3") as db:
        db.executescript(SCHEMA)
    if rebuilt:
        s = SegmentStore.__new__(SegmentStore)
        s.root, s.db = root, sqlite3.connect(root / "manifest.sqlite3", isolation_level=None)
        s.rebuild_manifest()
        s.db.close()


@pytest.mark.parametrize("rebuilt", [False, True])
def test_g1_50_surviving_original_of_a_lost_segment_is_never_dropped(tmp_path, rebuilt):
    """B 的封段与清单都丢失，只剩接管原件，其首序号恰等于 A 之后：备份拒绝，原件不动；重新启动由原件封回同一段。"""
    root = tmp_path / "d"
    one_segment(root, 1)
    name, data = orphan(root, 2, records=2)
    SegmentStore(root, environment="synthetic").close()
    a, b = SegmentReader(root).segments
    kept = (root / "sealed" / f"{b}.jsonl").read_bytes()
    (root / "sealed" / f"{b}.jsonl").unlink()
    fresh_manifest(root, rebuilt)
    with pytest.raises(StoreFailed, match="原件须保留"):
        backup(root, tmp_path / "bad")
    assert (root / "adopted" / name).read_bytes() == data
    for _ in range(2):  # 重启幂等
        SegmentStore(root, environment="synthetic").close()
        assert SegmentReader(root).segments == [a, b] and (root / "sealed" / f"{b}.jsonl").read_bytes() == kept
    restore(backup(root, tmp_path / "bak"), tmp_path / "back")
    assert (tmp_path / "back" / "adopted" / name).read_bytes() == data and SegmentReader(tmp_path / "back").segments == [a, b]


@pytest.mark.parametrize("rebuilt", [False, True])
def test_g1_50_original_without_records_is_kept_as_evidence(tmp_path, rebuilt):
    root = tmp_path / "d"
    one_segment(root, 1)
    name, data = orphan(root, 2, records=0)
    SegmentStore(root, environment="synthetic").close()
    fresh_manifest(root, rebuilt)
    restore(backup(root, tmp_path / "bak"), tmp_path / "back")
    assert (tmp_path / "back" / "adopted" / name).read_bytes() == data
    for _ in range(2):
        with SegmentStore(tmp_path / "back", environment="synthetic") as s:
            assert s.db.execute("SELECT original, segment_sha256 FROM adoptions").fetchall() == [(name, None)]


def test_g1_50_adoption_during_the_backup_is_left_for_the_next_one(tmp_path, monkeypatch):
    root = tmp_path / "d"
    one_segment(root, 1)
    name, data = orphan(root, 2)
    real, raced = evidence_module.SegmentReader, []

    def racing(path):
        reader = real(path)
        if not raced:
            raced.append(1)
            SegmentStore(root, environment="synthetic").close()  # 列出已封段之后才接管
        return reader

    monkeypatch.setattr(evidence_module, "SegmentReader", racing)
    files = json.loads(backup(root, tmp_path / "b").read_text())["files"]
    assert raced and not any(k.startswith("adopted/") for k in files) and sum(k.startswith("sealed/") for k in files) == 1
    monkeypatch.undo()
    later = json.loads(backup(root, tmp_path / "b").read_text())["files"]
    assert later[f"adopted/{name}"] == sha256(data) and sum(k.startswith("sealed/") for k in later) == 2


def spoil_line(path, n, by=b"\0"):
    lines = path.read_bytes().split(b"\n")
    lines[n] = by
    path.write_bytes(b"\n".join(lines))


@pytest.mark.parametrize("line", [0, 1, 2, 3], ids=["段头", "首条", "中间", "末条"])
@pytest.mark.parametrize("sealed", [True, False], ids=["段在", "段失"])
def test_g1_55_original_damaged_after_adoption_never_yields_another_segment(tmp_path, line, sealed):
    """三条记录加半行，接管后原件再受损，清单又丢失。完整的段在则以段为准，不增加缺口；不在则隔离并标出缺口。两次重启结果相同。"""
    root = tmp_path / "d"
    one_segment(root, 1)
    name, _ = orphan(root, 5, records=3)
    SegmentStore(root, environment="synthetic").close()
    a, b = SegmentReader(root).segments
    spoil_line(root / "adopted" / name, line)
    data = (root / "adopted" / name).read_bytes()
    if not sealed:
        (root / "sealed" / f"{b}.jsonl").unlink()
    fresh_manifest(root)
    with pytest.raises(StoreFailed, match="原件须保留"):
        backup(root, tmp_path / "bad")
    assert (root / "adopted" / name).read_bytes() == data
    for _ in range(2):
        with SegmentStore(root, environment="synthetic") as s:
            assert [d[:2] for d in s.damages] == [(name, sha256(data))] and s._seq == (4 if sealed else 1)
        assert SegmentReader(root).segments == ([a, b] if sealed else [a]) and (root / "damaged" / name).read_bytes() == data and not list((root / "adopted").iterdir())
    spans = SegmentReader(root).damaged_spans()
    assert spans == ([] if sealed else [{"name": name, "start_ns": 1, "end_ns": FOREVER}])
    one_segment(root, 9)
    spans = SegmentReader(root).damaged_spans()
    restore(backup(root, tmp_path / "bak"), tmp_path / "back")
    assert (tmp_path / "back" / "damaged" / name).read_bytes() == data and SegmentReader(tmp_path / "back").damaged_spans() == spans
    seqs = [r["ingest_seq"] for r in SegmentReader(tmp_path / "back").records()]
    assert seqs == list(range(len(seqs)))


def test_g1_55_original_whose_sequence_is_already_taken_is_set_aside(tmp_path):
    """段与清单丢失后，早期版本没有补登，新记录已占用同样的序号。原件完好也不得再封出重叠的段。"""
    root = tmp_path / "d"
    one_segment(root, 1)
    name, data = orphan(root, 5, records=2)
    SegmentStore(root, environment="synthetic").close()
    b = SegmentReader(root).segments[1]
    (root / "sealed" / f"{b}.jsonl").unlink()
    held = (root / "adopted" / name).rename(tmp_path / name)
    fresh_manifest(root)
    one_segment(root, 9)
    held.rename(root / "adopted" / name)
    for _ in range(2):
        SegmentStore(root, environment="synthetic").close()
        assert len(SegmentReader(root).segments) == 2 and (root / "damaged" / name).read_bytes() == data
    assert [d["name"] for d in SegmentReader(root).damaged_spans()] == [name]
    restore(backup(root, tmp_path / "bak"), tmp_path / "back")


def test_g1_55_whole_bad_line_present_at_adoption_still_matches_its_segment(tmp_path):
    """接管时就带着一整行坏数据、其后没有完好记录：段在则照常登记，备份照常通过。"""
    root = tmp_path / "d"
    name, data = orphan(root, 5, tail=b"BAD\n", records=2)
    SegmentStore(root, environment="synthetic").close()
    fresh_manifest(root)
    backup(root, tmp_path / "bak")
    SegmentStore(root, environment="synthetic").close()
    assert (root / "adopted" / name).read_bytes() == data and SegmentReader(root).damaged_spans() == []


# ---- 收到时刻是否及时（G1-WRITE-03）----


class Timed(Tape):
    """带交易所时刻的增量，以及录制进程自己的记录。"""

    def late(self, t, seq, sent, conn="c1", m="SYN-M1"):
        body = delta(seq, m)
        body["msg"]["ts_ms"] = round(sent * 1000)
        return self.frame(t, body, conn)

    def note(self, t, event, instance="r1", **x):
        rec = self.add(t, "storage_event", None, event=event, recorder_instance_id=instance, **x)
        rec["source"] = "recorder"
        return rec


def timely(tape, end, start=0):
    """[(起, 止, 原因)]，只列一个市场。"""
    r = quality_report(tape.rows, {"start_ns": int(start * 10**9), "end_ns": int(end * 10**9), "markets": {"SYN-M1": [[int(start * 10**9), int(end * 10**9)]]}})
    assert r["total"]["unknown_gap_ns"] == 0
    return [(s["start_ns"] / 1e9, s["end_ns"] / 1e9, s["cause"]) for s in r["markets"]["SYN-M1"]["intervals"]], r["markets"]["SYN-M1"]


def begun(conn="c1", t=0, lane="x"):
    tape = Timed()
    tape.open(t, conn)
    tape.rows[-2]["subscription"], tape.rows[-2]["subscription_id"] = {"market_tickers": ["SYN-M1"]}, lane
    tape.snap(t, 1, "SYN-M1", conn)
    return tape


def test_g1_write_03_continuous_but_late_is_not_valid():
    """序号全部连续，接收停顿 8 秒：变化发生到收到之间不算有效，两端照旧。"""
    tape = begun()
    tape.late(10, 2, 9.9)
    for i, sent in enumerate((12, 13, 19.5)):  # 20 秒时一起读到
        tape.late(20, 3 + i, sent)
    tape.late(30, 6, 26)  # 晚 4 秒，在门槛之内
    spans, m = timely(tape, 30)
    assert spans == [(0, 12, None), (12, 20, "received_late"), (20, 30, None)]
    assert m["receive_delay"] == [{"subscription_id": "x", "hour_ns": 0, "deltas": 4, "untimed": 0, "unverified": 0, "rejected": 0, "p50_ms": 500, "p95_ms": 8000, "p99_ms": 8000, "max_ms": 8000, "over_5s": 2}]  # 恰在报告结束时收到的不计入本报告


def test_late_periods_join_and_never_start_before_the_connection():
    tape = begun(t=5)
    tape.late(12, 2, 1)  # 早于连接打开：快照已含此前的变化
    tape.late(18, 3, 11)
    tape.late(40, 4, 30)
    tape.late(41, 5, 20)  # 较早的变化更晚才到，把前一段并进来
    spans, _ = timely(tape, 41)
    assert spans == [(0, 5, "not_connected"), (5, 18, "received_late"), (18, 20, None), (20, 41, "received_late")]


def test_another_timely_copy_covers_a_late_one():
    tape = begun()
    other = begun("c2", lane="y")
    tape.late(20, 2, 10)
    other.late(10.1, 2, 10, "c2")
    other.late(20, 3, 19.9, "c2")
    tape.delta(21, 3, "SYN-M1")
    rows = sorted(tape.rows + other.rows, key=lambda r: r["received_at_ns"])
    tape.rows = [{**r, "ingest_seq": i, "raw_ref": f"t:{i}"} for i, r in enumerate(rows)]
    spans, m = timely(tape, 20.5)
    assert [c for *_, c in spans] == [None] * len(spans) and [(x["subscription_id"], x["deltas"], x["over_5s"]) for x in m["receive_delay"]] == [("x", 1, 1), ("y", 2, 0)]


def untimed(tape, t, seq, conn="c1"):
    return tape.frame(t, delta(seq, "SYN-M1"), conn)


def test_g1_write_14_a_delta_of_unknown_time_leaves_its_past_unproven():
    """20 秒收到没有时刻的增量：它可能 12 秒就已发生，也可能更早。收到之后重新可证。"""
    tape = begun()
    untimed(tape, 20, 2)
    tape.late(30, 3, 29.9)
    spans, m = timely(tape, 30)
    assert spans == [(0, 20, "received_untimed"), (20, 30, None)] and m["receive_delay"][0]["untimed"] == 1


@pytest.mark.parametrize("before,after,expected", [
    (11, 20, [(0, 11, None), (11, 20, "received_untimed"), (20, 30, None)]),  # 变化按次序送达，不会早于上一次变化
    (17, 20, [(0, 30, None)]),  # 就算紧接在上一次之后，也没有超过门槛
    (15, 20, [(0, 30, None)]),  # 恰好 5 秒
])
def test_g1_write_14_the_previous_change_bounds_an_unknown_time(before, after, expected):
    tape = begun()
    tape.late(before, 2, before)
    untimed(tape, after, 3)
    tape.late(30, 4, 29.9)
    assert timely(tape, 30)[0] == expected


@pytest.mark.parametrize("read,ahead_ns,expected", [
    (20 * 10**9, 5 * 10**9, [(0, 30, None)]),  # 恰好 5 秒
    (20 * 10**9 - 1, 5 * 10**9 + 1, [(0, 20, "received_untimed"), (20, 30, None)]),  # 多 1 纳秒，取整后看不出
    (20 * 10**9, 5 * 10**9 + 10**6, [(0, 20, "received_untimed"), (20, 30, None)]),
])
@pytest.mark.parametrize("then", [22, 26])
def test_g1_write_15_future_times_are_judged_in_nanoseconds_and_bound_nothing(read, ahead_ns, expected, then):
    """收到时刻之后的来源时刻不能抬高其后变化的下界：26 秒收到的无时刻增量，最早可能紧接在 20 秒之后。"""
    tape = begun()
    tape.late(20, 2, 0)
    tape.rows[-1]["received_at_ns"] = read
    raw = json.loads(tape.rows[-1]["raw"])
    raw["msg"]["ts_ms"] = (read + ahead_ns) // 10**6
    tape.rows[-1]["raw"] = json.dumps(raw)
    untimed(tape, then, 3)
    tape.late(30, 4, 29.9)
    if then == 26:
        expected = [(0, 20, None), (20, 26, "received_untimed"), (26, 30, None)] if expected[0][2] is None else [(0, 26, "received_untimed"), (26, 30, None)]
    elif expected[0][2]:
        expected = [(0, 22, "received_untimed"), (22, 30, None)]  # 连接以来没有一次可信的时刻
    assert [(round(a), round(b), c) for a, b, c in timely(tape, 30)[0]] == expected


def test_g1_write_15_a_source_time_that_goes_back_lowers_the_bound():
    """来源时刻倒退，说明它不能当作单调的下界：以最近一次为准。"""
    tape = begun()
    tape.late(12, 2, 12)
    tape.late(12.5, 3, 9)
    untimed(tape, 16, 4)
    tape.late(30, 5, 29.9)
    assert timely(tape, 30)[0] == [(0, 9, None), (9, 16, "received_untimed"), (16, 30, None)]


def test_g1_write_14_a_time_far_in_the_future_proves_nothing():
    tape = begun()
    tape.late(20, 2, 26)
    untimed(tape, 22, 3)
    tape.late(30, 4, 29.9)
    assert timely(tape, 30)[0] == [(0, 22, "received_untimed"), (22, 30, None)]


@pytest.mark.parametrize("both", [False, True])
def test_g1_write_14_only_a_lane_that_proves_its_timeliness_is_adopted(both):
    tape = begun()
    untimed(tape, 20, 2)
    other = begun("c2", lane="y")
    untimed(other, 20, 2, "c2") if both else other.late(20, 2, 19.9, "c2")
    for lane, conn in ((tape, "c1"), (other, "c2")):
        lane.late(30, 3, 29.9, conn)
    rest_check(tape, 15.1, 15, [["0.4000", "10.00"]])
    tape.rows = resequenced(tape.rows + other.rows)
    spans, m = timely(tape, 30)
    assert {c for a, b, c in spans if b <= 20} == ({"received_untimed"} if both else {None})
    assert m["snapshot_checks"]["rest"] == {"agreed": int(not both), "differed": 0, "incomparable": int(both)}


@pytest.mark.parametrize("lasted,expected", [(7000, [(0, 22.75, None), (22.75, 30, "receive_stalled"), (30, 40, None)]), (2000, [(0, 40, None)])])
def test_a_recorded_stall_counts_even_when_the_market_is_quiet(lasted, expected):
    tape = begun()
    tape.note(30, "receive_stalled", lasted_ms=lasted)
    tape.snap(40, 2, "SYN-M1")
    assert timely(tape, 40)[0] == expected


def test_a_backlog_that_caught_up_does_not_count():
    tape = begun()
    tape.note(10, "write_backlog", state="started", late_ms=5000)
    tape.note(25, "write_backlog", state="ended", late_ms=20000)
    tape.snap(40, 2, "SYN-M1")
    assert timely(tape, 40)[0] == [(0, 40, None)]


def paused(tape, t, state, conn="c1"):
    return tape.add(t, "ws_event", conn, event="receive_paused", state=state)


def test_every_pause_counts_for_the_connection_that_paused():
    """停读再短也不算有效，只影响停读的那一路；另一路没有停的，采用另一路。"""
    tape = begun()
    for a, b in ((10, 10.15), (12, 18)):
        paused(tape, a, "started")
        paused(tape, b, "ended")
    tape.snap(40, 2, "SYN-M1")
    alone, _ = timely(tape, 40)
    assert alone == [(0, 10, None), (10, 10.15, "receive_paused"), (10.15, 12, None), (12, 18, "receive_paused"), (18, 40, None)]
    r = quality_report(tape.rows, {"start_ns": 0, "end_ns": 15 * 10**9, "markets": {"SYN-M1": [[0, 15 * 10**9]]}})
    assert r["receive_pauses"] == [{"subscription_id": "x", "markets": ["SYN-M1"], "pauses": 2, "paused_ns": 3_150_000_000, "longest_ns": 3 * 10**9}]
    other = begun("c2", lane="y")
    other.snap(40, 2, "SYN-M1", "c2")
    rows = sorted(tape.rows + other.rows, key=lambda r: r["received_at_ns"])
    tape.rows = [{**r, "ingest_seq": i, "raw_ref": f"t:{i}"} for i, r in enumerate(rows)]
    assert {c for *_, c in timely(tape, 40)[0]} == {None}


@pytest.mark.parametrize("closed", [True, False])
def test_a_pause_without_an_end_lasts_until_the_connection_is_gone(closed):
    """停读中断开、取消或进程中断：没有终点，到该连接结束；新连接取得快照后照常有效。"""
    tape = begun()
    paused(tape, 20, "started")
    tape.late(25, 2, 24.9)
    if closed:
        tape.add(30, "ws_close", "c1", reason="cancelled")
    tape.open(60, "c2")
    tape.rows[-2] |= {"subscription": {"market_tickers": ["SYN-M1"]}, "subscription_id": "x"}
    tape.snap(70, 1, "SYN-M1", "c2")
    tape.late(80, 2, 79.9, "c2")
    spans, _ = timely(tape, 80)
    assert spans[:2] == [(0, 20, None), (20, 25, "receive_paused")] and spans[-2:] == [(60, 70, "awaiting_snapshot"), (70, 80, None)]
    assert not any(c is None for a, _, c in spans if 20 <= a < 70)


def test_a_killed_recorder_with_an_open_backlog_is_not_certified_until_a_new_snapshot():
    tape = begun()
    tape.note(20, "write_backlog", state="started", late_ms=5000)
    tape.late(25, 2, 24.9)  # 已落盘的一部分；其后的队列随进程丢失
    tape.open(60, "c2")
    tape.rows[-2] |= {"subscription": {"market_tickers": ["SYN-M1"]}, "subscription_id": "x"}
    tape.snap(70, 1, "SYN-M1", "c2")
    tape.late(80, 2, 79.9, "c2")
    for r in tape.rows:
        r["recorder_instance_id"] = "r2" if r["received_at_ns"] >= 60 * 10**9 else "r1"
    assert timely(tape, 80)[0] == [(0, 15, None), (15, 25, "write_backlog_open"), (25, 60, "recorder_killed"), (60, 70, "awaiting_snapshot"), (70, 80, None)]


def test_alarms_still_open_at_the_end_of_the_report_reach_the_end():
    for add, cause in ((lambda t: paused(t, 20, "started"), "receive_paused"), (lambda t: t.note(20, "write_backlog", state="started", late_ms=0), "write_backlog_open")):
        tape = begun()
        add(tape)
        tape.snap(40, 2, "SYN-M1")
        assert timely(tape, 40)[0] == [(0, 20, None), (20, 40, cause)]


def test_delay_percentiles_are_observed_values_per_subscription_and_hour():
    tape = begun()
    for i in range(100):
        tape.late(10 + i, 2 + i, 10 + i - (i + 1) / 100)  # 晚 10 至 1000 毫秒，各一条
    tape.late(3600, 102, 3593)
    untimed(tape, 3601, 103)
    _, m = timely(tape, 3602)
    assert m["receive_delay"] == [
        {"subscription_id": "x", "hour_ns": 0, "deltas": 100, "untimed": 0, "unverified": 0, "rejected": 0, "p50_ms": 500, "p95_ms": 950, "p99_ms": 990, "max_ms": 1000, "over_5s": 0},
        {"subscription_id": "x", "hour_ns": 3600 * 10**9, "deltas": 2, "untimed": 1, "unverified": 0, "rejected": 0, "p50_ms": 7000, "p95_ms": 7000, "p99_ms": 7000, "max_ms": 7000, "over_5s": 1},
    ]


def test_lost_tail_without_any_alarm_stays_a_gap():
    """进程被杀时连告警也没有落盘：最后一条已落盘的连续帧之后，到新快照为止都不算有效。"""
    tape = begun()
    tape.late(25, 2, 24.9)
    tape.open(60, "c2")
    tape.rows[-2] |= {"subscription": {"market_tickers": ["SYN-M1"]}, "subscription_id": "x"}
    tape.snap(70, 1, "SYN-M1", "c2")
    assert timely(tape, 70)[0][:3] == [(0, 25, None), (25, 60, "recorder_killed"), (60, 70, "awaiting_snapshot")]


def test_a_first_session_that_never_reached_the_disk_is_still_a_gap():
    """第一次录制的打开记录还没落盘写盘就失败：段内只剩恢复记录。恢复后的首个快照之前全程是缺口，留在分母。"""
    tape = Timed()
    tape.note(50, "recovered", "r2", interrupted_at_ns=20 * 10**9, unconfirmed_since_ns=5 * 10**9, reason="x")
    tape.open(60, "c2")
    tape.rows[-2] |= {"subscription": {"market_tickers": ["SYN-M1"]}, "subscription_id": "x"}
    tape.snap(70, 1, "SYN-M1", "c2")
    tape.late(80, 2, 79.9, "c2")
    spans, m = timely(tape, 80)
    assert spans == [(0, 60, "not_connected"), (60, 70, "awaiting_snapshot"), (70, 80, None)] and m["expected_ns"] == 80 * 10**9


def test_a_market_missed_while_the_directory_was_skipped_stays_in_the_denominator():
    """应录名单来自独立的目录采集，不从录制结果推断：跳过目录期间漏掉的新市场全程是缺口。"""
    tape = begun()
    tape.note(10, "discovery_skipped", state="started", series="SYN", since_ns=9 * 10**9)
    tape.late(40, 2, 39.9)
    r = quality_report(tape.rows, {"start_ns": 0, "end_ns": 40 * 10**9, "markets": {"SYN-M1": [[0, 40 * 10**9]], "SYN-NEW": [[10 * 10**9, 40 * 10**9]]}})
    assert r["markets"]["SYN-NEW"]["lost_ns"] == {"never_subscribed": 30 * 10**9} and r["total"]["expected_ns"] == 70 * 10**9


@pytest.mark.parametrize("extra_ns,over", [(0, 0), (1, 1), (10**6, 1)])
def test_g1_write_11_the_gap_and_the_count_use_one_criterion(extra_ns, over):
    tape = begun()
    rec = tape.late(20, 2, 15)
    rec["received_at_ns"] = 20 * 10**9 + extra_ns
    tape.late(30, 3, 29.9)
    spans, m = timely(tape, 30)
    assert m["receive_delay"][0]["over_5s"] == over == [c for *_, c in spans].count("received_late")
    assert m["receive_delay"][0]["max_ms"] == 5000 + over


def test_deltas_received_while_waiting_for_a_snapshot_count_and_still_expose_lateness():
    """断号后等快照时收到的增量也计入负载；它若晚到，断号之前那段同样不是当时可见。"""
    tape = begun()
    tape.late(15, 2, 14.9)
    tape.late(20, 4, 12)
    tape.snap(30, 5, "SYN-M1")
    spans, m = timely(tape, 30)
    assert spans[:2] == [(0, 12, None), (12, 15, "received_late")] and [m["receive_delay"][0][k] for k in ("deltas", "unverified")] == [2, 1]


def rest_check(tape, at, asked, levels):
    rec = tape.add(at, "rest_page", None, path="/markets/SYN-M1/orderbook", params={}, requested_at_ns=int(asked * 10**9), raw=json.dumps({"orderbook_fp": {"yes_dollars": levels, "no_dollars": []}}), raw_sha256="0" * 64)
    rec["source"] = "kalshi_rest"


def late_lane(tape):
    tape.late(20, 2, 12)


def paused_lane(tape):
    paused(tape, 12, "started")
    paused(tape, 20, "ended")


def stalled(tape):
    tape.note(20, "receive_stalled", lasted_ms=7750)


def backlogged(tape):
    tape.note(20, "write_backlog", state="started", late_ms=8000)


@pytest.mark.parametrize("fault,lane_only", [(late_lane, True), (paused_lane, True), (stalled, False), (backlogged, False)])
@pytest.mark.parametrize("asked,at,usable", [(15, 15.1, False), (8, 9.9, True), (8, 10.5, False)])
def test_g1_write_10_a_spot_check_never_relies_on_a_late_lane(fault, lane_only, asked, at, usable):
    """12 至 20 秒没有及时收到。容差窗碰到这段即不下结论；另一路及时的，只采用另一路的结论。"""
    tape = begun()
    fault(tape)
    tape.late(40, 3 if fault is late_lane else 2, 39.9)
    other = begun("c2", lane="y")
    other.late(40, 2, 39.9, "c2")
    rest_check(tape, at, asked, [["0.4000", "10.00"]])
    tape.rows = resequenced(tape.rows)
    _, m = timely(tape, 40)
    assert m["snapshot_checks"]["rest"] == {"agreed": int(usable), "differed": 0, "incomparable": int(not usable)}
    tape.rows = resequenced(tape.rows + other.rows)
    _, m = timely(tape, 40)
    good = usable or lane_only
    assert m["snapshot_checks"]["rest"] == {"agreed": int(good), "differed": 0, "incomparable": int(not good)}


def resequenced(rows):
    rows = sorted(rows, key=lambda r: r["received_at_ns"])
    return [{**r, "ingest_seq": i, "raw_ref": f"t:{i}"} for i, r in enumerate(rows)]


def test_g1_write_10_the_timely_lane_decides_even_when_it_differs():
    tape = begun()
    late_lane(tape)
    other = begun("c2", lane="y")
    other.late(12.1, 2, 12, "c2")
    for t, seq, lane, conn in ((30, 3, tape, "c1"), (30, 3, other, "c2")):
        lane.late(t, seq, 29.9, conn)
    rest_check(tape, 15.1, 15, [["0.4000", "10.00"]])  # 与晚到那一路此刻仍未变化的簿相同，与及时那一路不同
    tape.rows = resequenced(tape.rows + other.rows)
    _, m = timely(tape, 30)
    assert m["snapshot_checks"]["rest"] == {"agreed": 0, "differed": 1, "incomparable": 0}


@pytest.mark.parametrize("edge", ["before", "after"])
def test_g1_write_10_the_window_looks_past_the_edges_of_the_report(edge):
    """容差窗越出报告时段的部分同样要可信：停读恰在报告开始前结束，或恰在报告结束后开始。"""
    tape = begun()
    if edge == "before":
        paused(tape, 5, "started")
        paused(tape, 9.5, "ended")
        rest_check(tape, 10.2, 10.1, [["0.4000", "10.00"]])
    else:
        rest_check(tape, 29.9, 29.8, [["0.4000", "10.00"]])
        paused(tape, 30.5, "started")
    tape.snap(40, 2, "SYN-M1")
    _, m = timely(tape, 30, start=10)
    assert m["snapshot_checks"]["rest"]["incomparable"] == 1


def test_g1_write_12_every_delta_is_counted_once_and_quarantined_ones_apart():
    """正常、负深度而迟到、等待快照、原样重复、同号冲突混合。隔离的不进延迟统计，但它暴露的迟到仍然降级。"""
    tape = begun()
    good = [tape.late(5, 2, 4.9)]
    bad = tape.late(20, 3, 12)
    body = json.loads(bad["raw"])
    body["msg"]["delta_fp"] = "-50.00"
    bad["raw"] = json.dumps(body)
    bad["raw_sha256"] = sha256(bad["raw"])
    waiting = [tape.late(21, 4, 20.8)]
    tape.rows.append({**waiting[0], "received_at_ns": 22 * 10**9, "ingest_seq": len(tape.rows), "raw_ref": f"t:{len(tape.rows)}"})
    tape.snap(25, 5, "SYN-M1")
    good += [tape.late(26, 6, 25.7), untimed(tape, 27, 7)]
    tape.late(30, 8, 29.9)
    spans, m = timely(tape, 30)
    assert spans[:2] == [(0, 5, None), (5, 20, "inconsistent_book")] or spans[:2] == [(0, 12, None), (12, 20, "received_late")]
    assert not any(c is None and b > 12 and a < 25 for a, b, c in spans)
    d = m["receive_delay"][0]
    assert (d["deltas"], d["unverified"], d["rejected"], d["untimed"], d["over_5s"], d["max_ms"]) == (len(good) + len(waiting), len(waiting), 1, 1, 0, 300)
    assert m["frame_anomalies"][0]["duplicates"] == 1


@pytest.mark.parametrize("back,expected", [(0, [(0, 40, None)]), (3, [(0, 12, None), (12, 20, "clock_went_back"), (20, 40, None)])])
def test_a_clock_set_back_makes_the_ambiguous_period_a_gap(back, expected):
    """20 秒后回拨到 17 秒。真实晚了 7 秒的一条只测得 4 秒，因此缺口还要再往前 5 秒。"""
    tape = begun()
    tape.late(20, 2, 19.9)
    tape.late(20 - back, 3, 13 if back else 19.9)
    tape.late(40, 4, 39.9)
    spans, _ = timely(tape, 40)
    assert spans == expected
    r = quality_report(tape.rows, {"start_ns": 0, "end_ns": 40 * 10**9, "markets": {"SYN-M1": [[0, 40 * 10**9]]}})
    assert r["clock_setbacks"] == ([{"from_ns": 17 * 10**9, "to_ns": 20 * 10**9, "unusable_from_ns": 12 * 10**9, "evidence_ref": "t:4"}] if back else [])
    rest_check(tape, 10.2, 10.1, [["0.4000", "10.00"]])
    tape.rows.insert(3, tape.rows.pop())
    tape.rows = [{**x, "ingest_seq": i, "raw_ref": f"t:{i}"} for i, x in enumerate(tape.rows)]
    assert timely(tape, 40)[1]["snapshot_checks"]["rest"] == ({"agreed": 0, "differed": 0, "incomparable": 1} if back else {"agreed": 1, "differed": 0, "incomparable": 0})


def test_setbacks_do_not_depend_on_where_the_records_are_split():
    rng = random.Random(3)
    for _ in range(300):
        at, rows = 50, []
        for i in range(30):
            at = max(0, at + rng.choice((0, 1, 2, 3, 3, 5, -4, -9)))
            rows.append({"kind": rng.choice(("ws_frame", "ws_event", "storage_event", "rest_page", "rest_page")), "received_at_ns": at, "ingest_seq": i, "raw_ref": f"t:{i}", **({"requested_at_ns": at - rng.choice((0, 2, 2, -1, -6))} if rng.random() < 0.3 else {})})
        whole = Setbacks()
        for x in rows:
            whole.saw(x)
        joined, cuts = Setbacks(), sorted(rng.choices(range(31), k=4))
        for a, b in zip([0, *cuts], [*cuts, 30]):
            part = Setbacks()
            for x in rows[a:b]:
                part.saw(x)
            joined.then(part)
        assert joined == whole


def earlier_evidence(tape, source):
    """20 秒的读数不在推送连接里，只在录制进程的告警或随后写入的 REST 页里；其后推送的读数回到 17 秒。"""
    tape.late(10, 2, 9.9)
    if source == "告警":
        tape.note(20, "receive_stalled", lasted_ms=2000)
    else:
        rest_check(tape, 20, 19.9, [["0.4000", "11.00"]])
    tape.late(17, 3, 13)
    tape.late(30, 4, 29.9)


@pytest.mark.parametrize("source", ["告警", "REST"])
def test_g1_write_13_any_earlier_reading_reveals_a_setback(source):
    tape = begun()
    earlier_evidence(tape, source)
    rest_check(tape, 30.2, 30.1, [["0.4000", "13.00"]])
    spans, _ = timely(tape, 30)
    assert spans == [(0, 12, None), (12, 20, "clock_went_back"), (20, 30, None)]
    other = begun("c2", lane="y")
    for t, seq in ((10.5, 2), (17.5, 3), (30, 4)):
        other.late(t, seq, t - 0.1, "c2")
    at = {"c1": tape.rows, "c2": other.rows}
    rows = at["c1"][:4] + at["c2"][:4] + at["c1"][4:6] + at["c2"][4:5] + at["c1"][6:7] + at["c2"][5:] + at["c1"][7:]
    tape.rows = [{**r, "ingest_seq": i, "raw_ref": f"t:{i}"} for i, r in enumerate(rows)]
    assert any(a < 15 < b and c == "clock_went_back" for a, b, c in timely(tape, 30)[0])  # 对各路都成立


@pytest.mark.parametrize("source", ["倒置的抽检", "抽检失败"])
def test_g1_write_13_ordered_readings_reveal_a_setback_no_push_shows(source):
    """推送的读数本身单调：回拨只见于同一次抽检的请求与收到，或只见于抽检失败的记录。"""
    tape = begun()
    tape.late(10, 2, 9.9)
    if source == "倒置的抽检":
        rest_check(tape, 17, 20, [["0.4000", "11.00"]])
        tape.late(17.1, 3, 13)
    else:
        tape.late(20, 3, 19.9)
        tape.add(17, "rest_event", None, event="spot_check_failed", reason="x")
    tape.late(30, 4, 29.9)
    spans, m = timely(tape, 30)
    assert spans == [(0, 12, None), (12, 20, "clock_went_back"), (20, 30, None)]
    assert m["snapshot_checks"]["rest"]["agreed"] == m["snapshot_checks"]["rest"]["differed"] == 0
    r = quality_report(tape.rows, {"start_ns": 0, "end_ns": 16 * 10**9, "markets": {"SYN-M1": [[0, 16 * 10**9]]}})
    assert [(x["from_ns"], x["to_ns"]) for x in r["clock_setbacks"]] == [(17 * 10**9, 20 * 10**9)]


def test_g1_write_13_an_inverted_check_is_incomparable_wherever_it_falls():
    """请求与收到只差 1 纳秒也说明回拨，窗口不可信。"""
    tape = begun()
    rest_check(tape, 20, 20, [["0.4000", "10.00"]])
    tape.rows[-1]["requested_at_ns"] += 1
    tape.late(30, 2, 29.9)
    assert timely(tape, 30)[1]["snapshot_checks"]["rest"] == {"agreed": 0, "differed": 0, "incomparable": 1}


@pytest.mark.parametrize("added,expected", [
    ([(29, 30), (21, 22)], [(21, 22), (29, 30)]),  # 倒序，不相交
    ([(21, 22), (29, 30)], [(21, 22), (29, 30)]),
    ([(22, 30), (21, 22)], [(21, 30)]),  # 相接
    ([(20, 30), (22, 25)], [(20, 30)]),  # 嵌套
    ([(22, 25), (20, 30)], [(20, 30)]),
    ([(25, 30), (21, 26)], [(21, 30)]),  # 重叠
    ([(29, 30), (21, 22), (10, 11), (22, 29)], [(10, 11), (21, 30)]),  # 补上中间，连起两侧
])
def test_g1_write_16_spans_are_a_true_union_in_any_order(added, expected):
    clock, joined = Setbacks(), []
    for i, (low, high) in enumerate(added):
        clock._add((low, i, f"t:{i}"), high)
        join_span(joined, low, high, f"t:{i}")
    assert [(a, b) for a, b, *_ in clock.spans] == [(a, b) for a, b, _ in joined] == expected
    assert [ref for *_, ref in clock.spans] == [min((low, i, f"t:{i}") for i, (low, _) in enumerate(added) if a <= low <= b)[2] for a, b in expected]


def two_setbacks():
    """23 秒夹在两次回拨之间：22→21 秒见于延后写入的抽检，30→29 秒见于告警。"""
    tape = begun()
    tape.rows[0]["subscription"]["use_yes_price"] = False
    for i, t in enumerate((10, 15, 20, 25), 2):
        tape.late(t, i, t - 0.1)
    tape.note(30, "compactor_restarted")
    rest_check(tape, 21, 22, [["0.4000", "14.00"]])
    tape.note(29, "compactor_restarted")
    tape.late(40, 6, 39.9)
    return tape.rows


def test_g1_write_16_two_separate_setbacks_stay_separate_however_the_records_are_split():
    rows = two_setbacks()
    whole = Setbacks()
    for x in rows:
        whole.saw(x)
    assert [(a // S, b // S) for a, b, *_ in whole.spans] == [(21, 22), (29, 30)]
    cut = next(i for i, x in enumerate(rows) if x["kind"] == "rest_page")
    for parts in ([rows], [rows[:cut], rows[cut:]], *([rows[:i], rows[i:]] for i in range(1, len(rows))), [[x] for x in rows]):
        joined = Setbacks()
        for part in parts:
            one = Setbacks()
            for x in part:
                one.saw(x)
            joined.then(one)
        assert joined == whole
    r = quality_report(rows, plan(40, (M1,)))
    assert [(s["start_ns"] // S, s["end_ns"] // S) for s in r["markets"][M1]["intervals"] if s["state"] != "valid"] == [(16, 22), (24, 30)] and len(r["clock_setbacks"]) == 2


def test_g1_write_13_a_page_written_late_is_not_a_setback():
    """目录页先取时刻、收齐后才写入，读数低于其前的推送是正常的。"""
    tape = begun()
    tape.late(20, 2, 19.9)
    rest_check(tape, 14, 13.9, [["0.4000", "10.00"]])
    tape.late(30, 3, 29.9)
    r = quality_report(tape.rows, {"start_ns": 0, "end_ns": 30 * 10**9, "markets": {"SYN-M1": [[0, 30 * 10**9]]}})
    assert r["clock_setbacks"] == [] and r["total"]["coverage_ppm"] == 1_000_000


def test_g1_write_13_a_setback_after_the_report_ends_is_still_listed_when_it_matters():
    """报告止于 16 秒，回拨的最低读数为 17 秒，但不可用时段从 12 秒起：影响了报告，就要列出。"""
    tape = begun()
    earlier_evidence(tape, "告警")
    for end, listed in ((16, 1), (12, 0)):
        r = quality_report(tape.rows, {"start_ns": 0, "end_ns": end * 10**9, "markets": {"SYN-M1": [[0, end * 10**9]]}})
        assert len(r["clock_setbacks"]) == listed and r["markets"]["SYN-M1"]["lost_ns"] == ({"clock_went_back": 4 * 10**9} if listed else {})
