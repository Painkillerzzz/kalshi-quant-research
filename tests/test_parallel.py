"""多进程两遍读取与逐遍单进程读取的对照：帧判定、连接取代、损坏范围与质量报告必须逐项相同，且与进程数、封段位置无关。"""

import json
import random

import pytest
from helpers import snapshot

import kqr.standard.parallel as parallel
from kqr.build import build, main
from kqr.ingest.compact import compact
from kqr.ingest.evidence import verify_evidence
from kqr.ingest.segments import SegmentReader, SegmentStore, StoreFailed
from kqr.standard.continuity import judge_frames, ordered
from kqr.standard.parallel import Pool, Scan
from kqr.standard.quality import _survey, quality_report
from kqr.standard.trades import merge_trades

S = 10**9
MARKETS = ["SYN-A", "SYN-B", "SYN-C"]


def tape(rng: random.Random, n: int) -> list[dict]:
    """三路订阅交错，含重复、冲突、倒退、断号、坏帧、换连接、未声明身份、被取代后的迟到帧、空连接标识与抽检。"""
    out, at, made = [], 0, 0
    live, old = {}, []

    def put(kind, conn=None, **x):
        out.append({"kind": kind, "source": "kalshi_ws", **({"connection_instance_id": conn} if conn else {}), **x, "received_at_ns": at})

    def connect(lane):
        nonlocal made
        made += 1
        conn, markets = f"c{made}", [["SYN-A"], ["SYN-A", "SYN-B"], ["SYN-C"]][lane]
        identity = {} if rng.random() < 0.3 else {"subscription_id": f"lane{lane}"}
        put("ws_open", conn, book_command_id=1, subscription={"market_tickers": markets, "use_yes_price": rng.random() < 0.5}, **identity)
        if lane in live:
            old.append(live[lane])
        live[lane] = {"conn": conn, "markets": markets, "seq": 0, "sent": []}
        put("ws_frame", conn, raw=json.dumps({"id": 1, "type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": 1}}))
        for m in markets:
            book(live[lane], m)

    def book(c, m):
        c["seq"] += 1
        frame(c, snapshot(c["seq"], m, 1))

    def frame(c, body):
        raw = body if isinstance(body, str) else json.dumps(body)
        c["sent"].append(raw)
        put("ws_frame", c["conn"], raw=raw)

    for lane in range(3):
        connect(lane)
    for i in range(n):
        at += rng.randrange(S // 2)
        c, x = live[rng.randrange(3)], rng.random()
        m = rng.choice(c["markets"])
        if x < 0.55:
            c["seq"] += 1
            frame(c, {"type": "orderbook_delta", "sid": 1, "seq": c["seq"], "msg": {"market_ticker": m, "price_dollars": "0.4000", "delta_fp": "1.00", "side": "yes"}})
        elif x < 0.62:
            frame(c, {"type": "trade", "sid": 2, "seq": i + 1, "msg": {"trade_id": f"t{rng.randrange(40)}", "market_ticker": m, "yes_price_dollars": "0.5000", "count_fp": f"{rng.randrange(1, 3)}.00", "taker_outcome_side": "yes", "ts_ms": 1}})
        elif x < 0.70:
            book(c, m)
        elif x < 0.76:  # 原样重复，可能隔着几段
            frame(c, rng.choice(c["sent"]))
        elif x < 0.80:  # 同键不同内容
            frame(c, {"type": "orderbook_delta", "sid": 1, "seq": rng.randrange(1, c["seq"] + 1), "msg": {"market_ticker": m, "price_dollars": "0.4100", "delta_fp": f"{i}.00", "side": "no"}})
        elif x < 0.82:
            c["seq"] += rng.randrange(1, 4)
        elif x < 0.84:
            frame(c, rng.choice(["不是 JSON", "[]", '{"type":"\\u0074rade","msg":{}}', '{"sid":true,"seq":1,"type":"ok"}']))
        elif x < 0.87 and old:
            frame(rng.choice(old), {"type": "ok", "sid": 1, "seq": 900 + i, "msg": {}})
        elif x < 0.90:
            put("ws_event", c["conn"], event="snapshot_check", markets=c["markets"])
        elif x < 0.92:
            put("ws_frame", raw='{"type":"ok"}')
        elif x < 0.95:
            put("rest_page", path=f"/markets/{m}/orderbook", raw=json.dumps({"orderbook_fp": {"yes_dollars": [["0.4000", "5.00"]], "no_dollars": []}}), requested_at_ns=max(0, at - S))
        else:
            if rng.random() < 0.5:
                put("ws_close", c["conn"], reason="cancelled")
            connect(rng.randrange(3))
    return out


def recorded(root, rows, rng, sealed=0.04):
    with SegmentStore(root, environment="synthetic") as s:
        for r in rows:
            s.append(r)
            if rng.random() < sealed:
                s.seal()
    if rng.random() < 0.5:
        compact(root, set())
    return SegmentReader(root)


def plan_for(rows, rng):
    end = rows[-1]["received_at_ns"] + 1
    start, stop = sorted(rng.sample(range(end + 1), 2)) if rng.random() < 0.6 else (0, end)
    return {"start_ns": start, "end_ns": stop, "markets": {m: [[start, stop]] for m in [*MARKETS[: rng.randrange(1, 4)], "SYN-无人订阅"]}}


def damage(rows, rng):
    times = [r["received_at_ns"] for r in rows]
    out = [{"name": "x", "start_ns": None, "end_ns": None}] if rng.random() < 0.2 else []
    for i in range(rng.randrange(4)):
        a, b = sorted(rng.choices(times, k=2))
        out.append({"name": f"d{i}", "start_ns": a, "end_ns": b + rng.randrange(2)})
    return out


def unread():
    raise AssertionError("给出 scan 后不应再逐遍读取")


@pytest.fixture(scope="module")
def pools():
    with Pool(1) as one, Pool(3) as three:
        yield one, three


@pytest.mark.parametrize("seed", range(40))
def test_two_passes_equal_the_single_process_functions(tmp_path, pools, seed):
    rng = random.Random(seed)
    rows = tape(rng, 160)
    reader, plan, damages = recorded(tmp_path / "d", rows, rng), plan_for(rows, rng), damage(rows, rng)
    verdicts = judge_frames(ordered(reader.records))
    connections = _survey(ordered(reader.records), damages, plan["start_ns"], plan["end_ns"])
    report = quality_report(reader.records, plan, damages)
    others = [r for r in reader.records() if r["kind"] != "ws_frame"]
    with merge_trades(reader.records, verdicts) as t:
        trades = list(t.facts()), t.evidence_sha256, t.conflicts, t.rejected
    for pool in pools if seed % 4 == 0 else pools[:1]:
        rest, frames = [], []
        scan = Scan(pool, reader, plan["start_ns"], plan["end_ns"], rest.append, frames.append)
        plain, seen = verify_evidence(tmp_path / "d"), verify_evidence(tmp_path / "d", scan=lambda _, s=scan: s.evidence())
        assert (seen.files, seen.unregistered) == (plain.files, plain.unregistered)
        assert rest == others
        assert scan.verdicts() == verdicts
        assert scan.survey(damages) == connections
        assert quality_report(unread, plan, damages, verdicts, lambda: iter(rest), scan) == report
        with merge_trades(sorted(rest + frames, key=lambda r: r["ingest_seq"]), verdicts) as t:
            assert (list(t.facts()), t.evidence_sha256, t.conflicts, t.rejected) == trades


def test_the_generated_tapes_reach_every_difficult_case():
    """对照只有在两边都真的遇到难处时才有意义。"""
    reached = {"跨段重复": 0, "冲突": 0, "迟到": 0, "取代": 0}
    for seed in range(40):
        rows = [{**r, "ingest_seq": i, "raw_ref": str(i), "raw_sha256": r.get("raw"), "environment": "synthetic"} for i, r in enumerate(tape(random.Random(seed), 160))]
        v = judge_frames(ordered(rows))
        connections, _ = _survey(ordered(rows), [], 0, 10**18)
        reached["跨段重复"] += bool(v.duplicates)
        reached["冲突"] += bool(v.conflicts)
        reached["迟到"] += any(c["late_frames"] for c in connections)
        reached["取代"] += any(c["superseded_by"] for c in connections)
    assert min(reached.values()) >= 30, reached


def test_supersession_is_seen_from_a_segment_without_own_records(tmp_path, pools):
    """取代自己的连接在另一段打开，那一段没有自己的任何记录，分到另一组时也必须读到。"""
    def opened(conn, at):
        return [{"kind": "ws_open", "source": "kalshi_ws", "connection_instance_id": conn, "subscription": {"market_tickers": ["SYN-A"] if conn == "a" else ["SYN-A", "SYN-B"]}, "received_at_ns": at},
                *(frame(conn, x, at) for x in ({"type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": 1}}, snapshot(1, "SYN-A", 1)))]  # fmt: skip

    def frame(conn, body, at):
        return {"kind": "ws_frame", "source": "kalshi_ws", "connection_instance_id": conn, "raw": json.dumps(body), "received_at_ns": at}

    with SegmentStore(tmp_path / "d", environment="synthetic") as s:
        for part in (opened("a", S), opened("b", 5 * S), [frame("a", snapshot(2, "SYN-A", 1), 9 * S)]):
            for r in part:
                s.append(r)
            s.seal()
    reader, plan = SegmentReader(tmp_path / "d"), {"start_ns": 0, "end_ns": 10 * S, "markets": {"SYN-A": [[0, 10 * S]]}}
    expected = quality_report(reader.records, plan)
    assert expected["late_connections"][0]["late_frames"] == 1 and expected["total"]["coverage_ppm"] == 0
    for pool in pools:
        rest = []
        scan = Scan(pool, reader, 0, 10 * S, rest.append, lambda _: None)
        list(scan.evidence())
        assert quality_report(unread, plan, (), scan.verdicts(), lambda r=rest: iter(r), scan) == expected


def test_a_segment_compressed_between_the_passes_is_checked_again(tmp_path):
    rng = random.Random(3)
    rows = tape(rng, 120)
    with SegmentStore(tmp_path / "d", environment="synthetic") as s:
        for i, r in enumerate(rows):
            s.append(r)
            if i % 40 == 39:
                s.seal()
    reader, plan = SegmentReader(tmp_path / "d"), {"start_ns": 0, "end_ns": rows[-1]["received_at_ns"] + 1, "markets": {m: [[0, 1]] for m in MARKETS}}
    expected = quality_report(reader.records, plan)
    with Pool(1) as pool:
        rest = []
        scan = Scan(pool, reader, plan["start_ns"], plan["end_ns"], rest.append, lambda _: None)
        list(scan.evidence())
        assert compact(tmp_path / "d", set())[0] > 0
        assert quality_report(unread, plan, (), scan.verdicts(), lambda: iter(rest), scan) == expected


def test_a_segment_changed_between_the_passes_is_refused(tmp_path):
    rng = random.Random(3)
    rows = tape(rng, 60)
    with SegmentStore(tmp_path / "d", environment="synthetic") as s:
        for r in rows:
            s.append(r)
    reader = SegmentReader(tmp_path / "d")
    with Pool(1) as pool:
        rest = []
        scan = Scan(pool, reader, 0, 10**18, rest.append, lambda _: None)
        list(scan.evidence())
        path = next((tmp_path / "d" / "sealed").glob("*.jsonl"))
        path.chmod(0o600)
        path.write_bytes(path.read_bytes().replace(b"0.4000", b"0.4001", 1))
        with pytest.raises(StoreFailed, match="摘要不符"):
            quality_report(unread, {"start_ns": 0, "end_ns": 10**18, "markets": {"SYN-A": [[0, 1]]}}, (), scan.verdicts(), lambda: iter(rest), scan)


def test_command_output_is_the_same_for_any_number_of_processes(tmp_path):
    rng = random.Random(5)
    rows = tape(rng, 200)
    recorded(tmp_path / "d", rows, rng)
    (tmp_path / "plan.json").write_text(json.dumps(plan_for(rows, rng)))
    for jobs in ("1", "3"):
        assert main(["--data-dir", str(tmp_path / "d"), "--plan", str(tmp_path / "plan.json"), "--out", str(tmp_path / f"{jobs}.json"), "--jobs", jobs]) == 0
    assert (tmp_path / "1.json").read_bytes() == (tmp_path / "3.json").read_bytes()


@pytest.mark.parametrize("jobs", [0, -1, True, 1.5])
def test_process_count_must_be_a_positive_integer(tmp_path, jobs):
    with pytest.raises(ValueError, match="进程数"):
        build(tmp_path, {}, jobs=jobs)


def test_a_damaged_segment_stops_a_parallel_build(tmp_path, capsys):
    rng = random.Random(6)
    rows = tape(rng, 200)
    with SegmentStore(tmp_path / "d", environment="synthetic") as s:
        for i, r in enumerate(rows):
            s.append(r)
            if i % 50 == 49:
                s.seal()
    (tmp_path / "plan.json").write_text(json.dumps(plan_for(rows, rng)))
    path = sorted((tmp_path / "d" / "sealed").glob("*.jsonl"))[1]
    path.chmod(0o600)
    path.write_bytes(path.read_bytes().replace(b"0.4000", b"0.4001", 1))
    assert main(["--data-dir", str(tmp_path / "d"), "--plan", str(tmp_path / "plan.json"), "--out", str(tmp_path / "o.json"), "--jobs", "2"]) == 1
    assert "摘要不符" in capsys.readouterr().err and not (tmp_path / "o.json").exists()


def test_waiting_results_are_bounded(monkeypatch):
    """未取走的结果不随任务数增长。"""
    submitted = []

    class Done:
        def __init__(self, x):
            self.x = x

        def result(self):
            return self.x

    class Fake:
        def submit(self, fn, *a):
            submitted.append(a)
            return Done(fn(*a))

    pool = parallel.Pool(3)
    pool._pool = Fake()
    results = pool.map(lambda x: x, ((i,) for i in range(1000)))
    assert [next(results) for _ in range(5)] == [0, 1, 2, 3, 4] and len(submitted) <= 5 + 6
