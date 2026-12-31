import itertools
import json
import random

import pytest
from helpers import Tape, delta, http_server, market, snapshot
from test_rest import client, pages

from kqr.build import build, main
from kqr.external.batches import BatchPlan, Input
from kqr.external.capture import ObjectClient, capture_batch
from kqr.ingest.backup import backup, restore
from kqr.ingest.catalog import capture_series, verify_runs
from kqr.ingest.rest import Endpoint, PaginationError, RequestFailed, RequestRefused
from kqr.ingest.segments import SegmentReader, SegmentStore, StoreFailed
from kqr.standard.continuity import judge_frames, ordered
from kqr.standard.quality import quality_report

M1, M2 = "SYN-M1", "SYN-M2"
S = 10**9


def plan(end, markets=(M1, M2), start=0, maintenance=(), opened=None):
    return {"start_ns": start * S, "end_ns": end * S, "maintenance": [[a * S, b * S] for a, b in maintenance],
            "markets": {m: [[a * S, b * S] for a, b in (opened or [(start, end)])] for m in markets}}  # fmt: skip


def opened(tape, t, conn="c1", markets=(M1, M2)):
    tape.add(t, "ws_open", conn, subscription={"market_tickers": list(markets)})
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
    assert (d["start_ns"], d["end_ns"]) == (100 * S, 104 * S)
    r = build(SegmentReader(tmp_path), plan(200, start=90))
    assert seconds(r["quality"]) == [("gap", "never_subscribed", 90, 100), ("gap", "damaged_segment", 100, 200)]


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
    assert problems(rows[:-1]) == ["cutoff_not_bracketed"]
    assert problems([{**r, "ingest_seq": -1} if i == 3 else r for i, r in enumerate(rows)]) == ["historical_before_live_finished"]
    assert problems([{**r, "raw": '{"market_settled_ts":"2029-01-01T00:00:00Z"}'} if i == 5 else r for i, r in enumerate(rows)]) == ["cutoff_moved_back"]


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
    first = build(SegmentReader(filled), plan(20))
    assert build(SegmentReader(filled), plan(20)) == first
    assert first["counts"] == {"definitions": 1, "trades": 0, "trade_conflicts": 0, "batches": 1}
    catalog = backup(filled, tmp_path / "bak")
    restore(catalog, tmp_path / "back")
    assert build(SegmentReader(tmp_path / "back"), plan(20)) == first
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
    assert not (tmp_path / "back").exists() and not list(tmp_path.glob("*.restoring"))
    if part != "manifest":
        with pytest.raises((StoreFailed, AssertionError)):
            backup(filled, tmp_path / "bak")
            assert how == "flip"  # 被删的文件会在下次备份时补齐，被改的必须报错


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
