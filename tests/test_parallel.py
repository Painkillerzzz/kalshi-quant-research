"""多进程两遍读取与逐遍单进程读取的对照：帧判定、连接取代、损坏范围与质量报告必须逐项相同，且与进程数、封段位置无关。"""

import json
import random
import shutil

import pytest
from helpers import snapshot

import kqr.parallel as parallel
from kqr.build import build, main
from kqr.ingest.compact import compact
from kqr.ingest.evidence import verify_evidence
from kqr.ingest.segments import SegmentReader, SegmentStore, StoreFailed
from kqr.parallel import Pool, Scan
from kqr.standard.continuity import judge_frames, ordered
from kqr.standard.quality import _survey, quality_report
from kqr.standard.trades import merge_trades

S = 10**9
MARKETS = ["SYN-A", "SYN-B", "SYN-C"]


def tape(rng: random.Random, n: int) -> list[dict]:
    """三路订阅交错，含重复、冲突、倒退、断号、坏帧、换连接、时钟回拨、未声明身份、被取代后的迟到帧、空连接标识与抽检。"""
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
        live[lane] = {"conn": conn, "markets": markets, "seq": 0, "sent": [], "timed": rng.random() < 0.6}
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
        if rng.random() < 0.02:  # 时钟回拨
            at = max(0, at - rng.randrange(8 * S))
        c, x = live[rng.randrange(3)], rng.random()
        m = rng.choice(c["markets"])
        if x < 0.55:
            c["seq"] += 1
            frame(c, {"type": "orderbook_delta", "sid": 1, "seq": c["seq"], "msg": {"market_ticker": m, "price_dollars": "0.4000", "delta_fp": "1.00", "side": "yes", "ts_ms": at // 10**6 - rng.choice([0, 0, 40, 900, 6000, 20_000]) if c["timed"] and rng.random() < 0.9 else None}})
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
        elif x < 0.905:
            put("storage_event", event="receive_stalled", lasted_ms=rng.choice([2000, 7000]))
        elif x < 0.91:
            put("storage_event", event="write_backlog", state=rng.choice(["started", "ended"]), late_ms=5000)
        elif x < 0.93:
            put("ws_event", c["conn"], event="receive_paused", state=rng.choice(["started", "ended"]))
        elif x < 0.935:
            put("ws_frame", raw='{"type":"ok"}')
        elif x < 0.95:
            put("rest_page", path=f"/markets/{m}/orderbook", raw=json.dumps({"orderbook_fp": {"yes_dollars": [["0.4000", "5.00"]], "no_dollars": []}}), requested_at_ns=max(0, at - S) if rng.random() < 0.9 else at + S)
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


@pytest.mark.parametrize("cuts", ["不切", "两次之间", "逐条"])
def test_g1_write_16_two_setbacks_stay_separate_across_segments(tmp_path, pools, cuts):
    """第一段末尾读数 30 秒；第二段以延后写入的倒置抽检（22→21 秒）开头，随后才是 29 秒。23 秒不受影响。"""
    from test_quality import two_setbacks

    with SegmentStore(tmp_path / "d", environment="synthetic") as s:
        for r in two_setbacks():
            if cuts == "逐条" or cuts == "两次之间" and r["kind"] == "rest_page":
                s.seal()
            s.append({k: v for k, v in r.items() if k not in ("ingest_seq", "raw_ref", "raw_sha256", "environment", "recorder_instance_id")})
    reader, plan = SegmentReader(tmp_path / "d"), {"start_ns": 0, "end_ns": 40 * S, "markets": {"SYN-M1": [[0, 40 * S]]}}
    assert len(reader.segments) == {"不切": 1, "两次之间": 2}.get(cuts, len(two_setbacks()))
    single = quality_report(reader.records, plan)
    for pool in pools:
        rest = []
        scan = Scan(pool, reader, 0, 40 * S, rest.append, lambda _: None)
        list(scan.evidence())
        assert quality_report(unread, plan, [], scan.verdicts(), lambda: iter(rest), scan) == single
    assert [(x["from_ns"] // S, x["to_ns"] // S) for x in single["clock_setbacks"]] == [(21, 22), (29, 30)]
    assert [(x["start_ns"] // S, x["end_ns"] // S) for x in single["markets"]["SYN-M1"]["intervals"] if x["state"] != "valid"] == [(16, 22), (24, 30)]


def test_the_generated_tapes_reach_every_difficult_case():
    """对照只有在两边都真的遇到难处时才有意义。"""
    reached = {"跨段重复": 0, "冲突": 0, "迟到": 0, "取代": 0, "收到偏晚": 0, "停读": 0, "回拨": 0, "时刻不明": 0}
    for seed in range(40):
        rows = [{**r, "ingest_seq": i, "raw_ref": str(i), "raw_sha256": r.get("raw"), "environment": "synthetic"} for i, r in enumerate(tape(random.Random(seed), 160))]
        v = judge_frames(ordered(rows))
        connections, _, clock = _survey(ordered(rows), [], 0, 10**18)
        reached["跨段重复"] += bool(v.duplicates)
        reached["冲突"] += bool(v.conflicts)
        reached["迟到"] += any(c["late_frames"] for c in connections)
        end = rows[-1]["received_at_ns"] + 1
        lost = quality_report(rows, {"start_ns": 0, "end_ns": end, "markets": {m: [[0, end]] for m in MARKETS}})["total"]["lost_ns"]
        reached["收到偏晚"] += "received_late" in lost
        reached["回拨"] += bool(clock.spans)
        reached["时刻不明"] += "received_untimed" in lost
        reached["停读"] += "receive_paused" in lost
        reached["取代"] += any(c["superseded_by"] for c in connections)
    assert reached.pop("停读") >= 10 and reached.pop("时刻不明") >= 10 and min(reached.values()) >= 30, reached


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


def test_command_output_is_the_same_for_any_number_of_processes(tmp_path, capsys):
    rng = random.Random(5)
    rows = tape(rng, 200)
    recorded(tmp_path / "d", rows, rng)
    (tmp_path / "plan.json").write_text(json.dumps(plan_for(rows, rng)))
    for jobs in ("1", "3"):
        assert main(["--data-dir", str(tmp_path / "d"), "--plan", str(tmp_path / "plan.json"), "--out", str(tmp_path / f"{jobs}.json"), "--jobs", jobs]) == 0
        effort = json.loads(capsys.readouterr().err.split("读取量）：")[1])
        assert sum(effort["reads"].values()) == effort["segments"] > 0 and effort["stored_bytes"] > 0  # 读取量随进程数变化，只在标准错误输出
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


def message(conn, at, body):
    return {"kind": "ws_frame", "source": "kalshi_ws", "connection_instance_id": conn, "raw": json.dumps(body), "received_at_ns": at * S}


def opening(conn, at, markets, lane):
    return [{"kind": "ws_open", "source": "kalshi_ws", "connection_instance_id": conn, "subscription_id": lane, "book_command_id": 1, "subscription": {"market_tickers": markets, "use_yes_price": True}, "received_at_ns": at * S},
            message(conn, at, {"id": 1, "type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": 1}})]  # fmt: skip


def step(conn, at, seq, market="SYN-A", size="1.00"):
    return message(conn, at, {"type": "orderbook_delta", "sid": 1, "seq": seq, "msg": {"market_ticker": market, "price_dollars": "0.4000", "delta_fp": size, "side": "yes"}})


def trade(conn, at, seq, name, count):
    return message(conn, at, {"type": "trade", "sid": 2, "seq": seq, "msg": {"trade_id": name, "market_ticker": "SYN-A", "yes_price_dollars": "0.5000", "count_fp": count, "taker_outcome_side": "yes", "ts_ms": 1}})


def stored_as(root, segments):
    with SegmentStore(root, environment="synthetic") as s:
        for rows in segments:
            for r in rows:
                s.append(r)
            s.seal()
    return SegmentReader(root)


def scanned(root, pool, plan, damages=()):
    """完整走一遍，给出报告、判定与 Scan。"""
    rest, frames = [], []
    scan = Scan(pool, SegmentReader(root), plan["start_ns"], plan["end_ns"], rest.append, frames.append)
    list(scan.evidence())
    verdicts = scan.verdicts()
    with merge_trades(frames, verdicts) as t:
        trades = [(key[-1], fact["count_e2"]) for key, fact in t.facts()], t.evidence_count, len(t.conflicts), len(t.rejected)
    return quality_report(unread, plan, list(damages), verdicts, lambda: iter(rest), scan), trades, scan


FIXED = [
    [*opening("a", 1, ["SYN-A"], "x"), message("a", 1, snapshot(1, "SYN-A", 1)), step("a", 2, 2), trade("a", 2, 1, "t1", "1.00")],
    [step("a", 3, 2), step("a", 4, 3), trade("a", 4, 2, "t1", "1.00")],  # 第 3 秒是第 2 秒的原样重复，隔了一段
    [step("a", 6, 5), message("a", 8, snapshot(6, "SYN-A", 1))],  # 缺序号 4，第 8 秒的快照恢复
    [step("a", 9, 7), step("a", 10, 7, size="2.00"), message("a", 11, snapshot(8, "SYN-A", 1))],  # 同键两种内容
    [*opening("b", 14, ["SYN-A"], "x"), message("b", 15, snapshot(1, "SYN-A", 1))],  # 同一订阅换连接，取代 a
    [step("a", 16, 9), step("b", 17, 2), trade("b", 17, 1, "t2", "3.00"), trade("b", 17, 2, "t3", "1.00"), trade("b", 17, 3, "t3", "2.00")],  # 被取代之后的迟到帧
]


def test_a_hand_worked_recording_gives_the_expected_report(tmp_path, pools):
    """期望值由录制规则手工推出，不来自任何被测函数，防止串行与并行共用的判定一起出错。"""
    stored_as(tmp_path / "d", FIXED)
    plan = {"start_ns": 0, "end_ns": 20 * S, "markets": {"SYN-A": [[0, 20 * S]]}}
    for pool in pools:
        report, trades, _ = scanned(tmp_path / "d", pool, plan, [{"name": "x", "start_ns": 12 * S, "end_ns": 12 * S + S // 2}])
        market = report["markets"]["SYN-A"]
        assert [(s["start_ns"] / S, s["end_ns"] / S, s["cause"]) for s in market["intervals"]] == [
            (0, 1, "not_connected"),
            (1, 4, None),  # 重复帧不影响
            (4, 6, "sequence_gap"),  # 从最后一次可信到发现缺号
            (6, 8, "awaiting_snapshot"),
            (8, 10, "sequence_conflict"),  # 两份都不可信，从第 8 秒的快照之后起算
            (10, 11, "awaiting_snapshot"),
            (11, 12, "recorder_killed"),  # a 此后没有任何记录，直到被取代
            (12, 14, "damaged_segment"),  # 损坏段之后的下一条记录在第 14 秒
            (14, 15, "awaiting_snapshot"),
            (15, 17, None),
            (17, 20, "unproven_tail"),
        ]
        assert market["frame_anomalies"] == [{"hour_ns": 0, "duplicates": 1, "conflicts": 2}]
        assert [(c["connection"], c["superseded_by"], c["late_frames"]) for c in report["late_connections"]] == [("a", "b", 1)]
        assert (report["total"]["coverage_ppm"], report["total"]["unknown_gap_ns"]) == (250_000, 0)
        facts, evidence, conflicts, rejected = trades
        assert (facts, evidence, conflicts, rejected) == ([("t1", 100), ("t2", 300)], 5, 2, 0)  # t3 的两份内容不同，两条证据都列为冲突，不进事实


SHARED = [[*opening("a", 1, ["SYN-A"], "x"), *opening("b", 1, ["SYN-B"], "y"), *opening("c", 1, ["SYN-C"], "z"),
           *(message(c, 1, snapshot(1, m, 1)) for c, m in zip("abc", MARKETS))],
          [step(c, 2, 2, m) for c, m in zip("abc", MARKETS)],
          [step("a", 3, 3)]]  # fmt: skip
BACKWARDS = [[*opening("a", 1, ["SYN-A"], "x"), message("a", 1, snapshot(1, "SYN-A", 1)), step("a", 2, 2), step("a", 3, 5)], [step("a", 4, 3), step("a", 5, 4)], [step("a", 6, 6)]]
INSIDE = [[*opening("a", 1, ["SYN-A"], "x"), message("a", 1, snapshot(1, "SYN-A", 1))], [step("a", 2, 2), step("a", 6, 3)], [step("a", 7, 4)]]


@pytest.mark.parametrize(
    "segments, damages, one, three",
    [
        (SHARED, [], [2, 2, 2], [4, 4, 2]),  # 三个订阅共用的段由三组各读一次
        (BACKWARDS, [], [3, 4, 2], [3, 4, 2]),  # 键都不重复，但倒退的段要再读两次查明，前一段的键值范围与之相交，也再读一次
        (INSIDE, [{"name": "x", "start_ns": 3 * S, "end_ns": 4 * S}], [2, 3, 2], [2, 3, 2]),
    ],
    ids=["三个订阅共段", "倒退但键唯一", "损坏区间终点落在段内"],
)
def test_the_reported_reads_are_the_real_ones(tmp_path, monkeypatch, pools, segments, damages, one, three):
    names = stored_as(tmp_path / "d", segments).segments
    plan = {"start_ns": 0, "end_ns": 8 * S, "markets": {m: [[0, 8 * S]] for m in MARKETS}}
    texts = {json.dumps(scanned(tmp_path / "d", pool, plan, damages)[0]) for pool in pools}
    assert len(texts) == 1
    sealed = lambda: [next((tmp_path / "d" / "sealed").glob(f"{n}*")).stat().st_size for n in names]  # noqa: E731
    seen, stored, plain = [], parallel._stored, sealed()
    monkeypatch.setattr(parallel, "_stored", lambda root, name: seen.append(name) or stored(root, name))
    monkeypatch.setattr(SegmentReader, "segment", unread)
    for form in ("原文", "压缩"):
        if form == "压缩":
            assert compact(tmp_path / "d", set())[0] == 3
            assert all(a < b for a, b in zip(sealed(), plain))
        for jobs, expected in ((1, one), (3, three)):
            seen.clear()
            report, _, scan = scanned(tmp_path / "d", Pool(jobs), plan, damages)  # 不启动进程，按同样的分组在本进程执行，才数得到读取
            assert json.dumps(report) in texts
            assert [seen.count(n) for n in names] == [scan.reads[n] for n in names] == expected
            assert scan.effort() == {
                "segments": 3,
                "reads": {n: expected.count(n) for n in set(expected)},
                "stored_bytes": sum(n * b for n, b in zip(expected, sealed())),
                "content_bytes": sum(n * b for n, b in zip(expected, plain)),
            }


def test_bytes_are_counted_as_found_when_segments_are_compressed_midway(tmp_path, monkeypatch, pools):
    """首遍读原文，此后每次读到的都是压缩文件：字节数按每次实际读到的计，不按首遍的大小推算，也没有额外的核对读取。"""
    plan, damages = {"start_ns": 0, "end_ns": 8 * S, "markets": {"SYN-A": [[0, 8 * S]]}}, [{"name": "x", "start_ns": 4 * S, "end_ns": 4 * S + 1}]
    seen, stored = [], parallel._stored

    def watched(root, name):
        found = stored(root, name)
        seen.append(len(found[0]))
        return found

    monkeypatch.setattr(parallel, "_stored", watched)  # 只数得到本进程内的读取，另起的进程与它逐字节对照
    efforts = []
    for i, pool in enumerate([Pool(1), Pool(3), *pools]):
        root, rest = tmp_path / str(i), []
        reader = stored_as(root, BACKWARDS)
        expected = quality_report(reader.records, plan, damages)
        size = lambda r=root, names=reader.segments: [next((r / "sealed").glob(f"{n}*")).stat().st_size for n in names]  # noqa: E731
        seen.clear()
        scan = Scan(pool, reader, 0, 8 * S, rest.append, lambda _: None)
        list(scan.evidence())
        plain = size()
        assert compact(root, set())[0] == 3
        packed = size()
        assert quality_report(unread, plan, damages, scan.verdicts(), lambda r=rest: iter(r), scan) == expected
        assert [scan.reads[n] for n in reader.segments] == [3, 5, 2]
        assert scan.effort()["stored_bytes"] == sum(plain) + 2 * packed[0] + 4 * packed[1] + packed[2]
        assert scan.effort()["content_bytes"] == 3 * plain[0] + 5 * plain[1] + 2 * plain[2]
        if i < 2:
            assert (len(seen), sum(seen)) == (10, scan.effort()["stored_bytes"])
        efforts.append(scan.effort()["reads"])
    assert efforts == [{2: 1, 3: 1, 5: 1}] * 4


def test_the_command_reports_the_same_when_segments_are_compressed_midway(tmp_path, monkeypatch):
    """压缩替换发生在两阶段之间时，业务报告及其摘要不变。"""
    rng = random.Random(5)
    rows = tape(rng, 200)
    plan = plan_for(rows, rng)
    with SegmentStore(tmp_path / "d", environment="synthetic") as s:
        for i, r in enumerate(rows):
            s.append(r)
            if i % 50 == 49:
                s.seal()
    expected, verdicts = build(tmp_path / "d", plan), Scan.verdicts
    copies = {jobs: tmp_path / f"copy{jobs}" for jobs in (1, 3)}
    for c in copies.values():
        shutil.copytree(tmp_path / "d", c)
    for jobs, root in copies.items():
        done = []
        monkeypatch.setattr(Scan, "verdicts", lambda self, r=root, d=done: d.append(compact(r, set())[0]) or verdicts(self))
        assert build(root, plan, jobs=jobs) == expected and done[0] > 0
