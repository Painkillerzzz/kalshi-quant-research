"""结算复算命令：从两个目录读取，只输出份数。指数与合约全部合成。"""

import functools
import importlib.util
import json
import random
import shutil
from decimal import ROUND_HALF_UP, Decimal, localcontext
from pathlib import Path

import pytest
from test_cfbench import keys  # noqa: F401  夹具
from test_cfbench_history import START, Source, iso, run, span  # noqa: F401  夹具

from kqr.external import cfbench_history
from kqr.ingest import absence
from kqr.ingest.absence import event_name
from kqr.ingest.segments import SegmentStore

spec = importlib.util.spec_from_file_location("reconcile_btc15m", Path(__file__).parents[1] / "tools/reconcile_btc15m.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

QUARTER, FIRST = 900, START + 3600  # 前一小时只供开盘前的窗口


def walk(hours=3):
    rng, value, out = random.Random(5), 6_000_000, {}
    for ms in range(START * 1000, (START + hours * 3600) * 1000, 200):
        value += rng.randrange(-300, 301)
        out[ms] = value
    # 把一个窗口的均值调成恰好半分且前一位为偶数，否则分不出两种四舍五入
    end = FIRST + QUARTER
    total = sum(out[s * 1000] for s in range(end - 59, end + 1))
    out[end * 1000] += (30 - total) % 120
    # 复算只看每个刻钟边界前后的点；其余时段每 10 秒留一点，免得每例都反复读几兆原文
    near = lambda ms: abs((ms // 1000 - START + QUARTER // 2) % QUARTER - QUARTER // 2) <= 90  # noqa: E731
    return {ms: f"{v // 100}.{v % 100:02}" for ms, v in out.items() if near(ms) or ms % 10_000 == 0}


INDEX = walk()


def average(end):
    """(收盘−60, 收盘] 内 60 个整秒点的均值，四舍五入到两位。"""
    total = sum(Decimal(INDEX[s * 1000]) for s in range(end - 59, end + 1))
    return str((total / 60).quantize(Decimal("0.01"), ROUND_HALF_UP))


def contract(end, **kw):
    target, final = average(end - QUARTER), average(end)
    return {"ticker": f"KXBTC15M-T{end}", "event_ticker": event_name("KXBTC15M", end), "open_time": iso(end - QUARTER), "close_time": iso(end), "floor_strike": json.loads(target, parse_float=float),
            "expiration_value": final, "result": "yes" if Decimal(final) >= Decimal(target) else "no", "status": "finalized", "settlement_ts": iso(end + 5), **kw}  # fmt: skip


ENDS = range(FIRST + QUARTER, FIRST + 3600 + 1, QUARTER)


def capture(store, *pages, live=(), asked=FIRST + 90000, run="r", drop=(), **params):
    """与 kqr.ingest 所写同形的一次目录采集：切点、实时侧、历史侧、切点。pages 为历史侧各页，drop 为没有留存的步骤。"""
    steps, cursor = [("/historical/cutoff", None, {"market_settled_ts": iso(FIRST + 86400)}), ("/markets", None, {"markets": list(live), "cursor": ""})], None
    for n, rows in enumerate(pages or [[]], 1):
        following = f"p{n}" if n < len(pages) else ""
        steps.append(("/historical/markets", cursor, {"markets": rows, "cursor": following}))
        cursor = following
    for n, (path, cursor, body) in enumerate([*steps, steps[0]]):
        if n not in drop:
            query = {} if "cutoff" in path else {"series_ticker": "KXBTC15M", "limit": 1000, "cursor": cursor, **params}
            times = {} if asked is None else {"requested_at_ns": (asked + n) * 10**9}
            store.append({"kind": "rest_page", "source": "kalshi_rest", "path": path, "params": query, **times, "received_at_ns": ((asked or FIRST + 90000) + n) * 10**9 + 1, "raw": json.dumps(body), "run_id": run, "series": "KXBTC15M"})


@pytest.fixture(scope="module")
def made():
    """已生成的指数目录，按抓取范围与指数内容区分。只供复制，不直接交给用例。"""
    return {}


@functools.cache
def parsed_once(text, start_s):
    """真实解析，同一份原文每个进程只做一次。存成元组，用例改不到。"""
    rows, unreadable, extra = parse(text, start_s)
    return tuple(rows), unreadable, tuple(extra.items())


parse = cfbench_history.points


@pytest.fixture
def check(tmp_path, run, capsys, made, tmp_path_factory, monkeypatch):  # noqa: F811
    def points(text, start_s):
        rows, unreadable, extra = parsed_once(text, start_s)
        return list(rows), unreadable, dict(extra)

    monkeypatch.setattr(cfbench_history, "points", points)

    def go(rows, *args, hours=(0, 3), index=None, env="synthetic", before=lambda: None, first=FIRST, last=FIRST + 3600, digits=28, path="/historical/markets", since=FIRST + 86400, captures=(), evidence=None):
        made_as, here = (hours, None if index is None else tuple(index.items())), tmp_path / "i"
        if made_as in made and (index is None or not here.exists()):  # 同一份指数目录只生成一次，各用例拿副本
            if not here.exists():
                shutil.copytree(made[made_as], here)
        else:
            fresh = not here.exists()
            source = Source()
            for h in range(3):
                start = START + h * 3600
                source.answers[start] = {"data": {"payload": [{"time": ms, "value": v} for ms, v in (index or INDEX).items() if start * 1000 <= ms < (start + 3600) * 1000]}}
            assert run(source, *span(*hours), "--data-dir", here) == 0
            if fresh:
                made[made_as] = shutil.copytree(here, tmp_path_factory.mktemp("made") / "i")
        with SegmentStore(tmp_path / "c", environment=env) as s:
            for n, page in enumerate(rows if isinstance(rows[0], list) else [rows]):  # path 可逐页给出；第 n 页在 since 之后 n 秒收到
                s.append({"kind": "rest_page", "source": "kalshi_rest", "path": path if isinstance(path, str) else path[n], "params": {}, "received_at_ns": (since + n) * 10**9, "raw": json.dumps({"markets": page, "cursor": ""})})
            for c in captures:
                capture(s, **c)
        if evidence is not None:
            with SegmentStore(tmp_path / "a", environment=env) as s:
                prove_absent(s, **evidence)
            args = (*args, "--absence-dir", str(tmp_path / "a"))
        capsys.readouterr()
        t = lambda s: contract(s)["close_time"]  # noqa: E731
        before()
        window = ["--from", t(first), "--to", t(last)]
        with localcontext(prec=digits):  # 只有被测的工具在这个精度下运行
            code = tool.main(["--index-dir", str(tmp_path / "i"), "--catalog-dir", str(tmp_path / "c"), *window, *args])
        text = capsys.readouterr().out
        return code, json.loads(text) if text else None, text

    go.at = tmp_path
    return go


TRUTH = "last,close_inclusive,half_up"


def test_the_convention_used_is_found_and_no_value_is_printed(check):
    code, out, text = check([contract(e) for e in ENDS])
    assert (code, out["convention"], out["contracts"], out["compared"], out["quarters"]) == (0, TRUTH, 4, 4, 4)
    assert out["agrees_with_every_contract"] and out["covers_every_quarter"] and (out["verdict"], out["anomalous_contracts"], out["anomaly_denominator"]) == ("unique", 0, 4) and out["sample_complete"] and len(out["candidates"]) == 18
    assert out["candidates"][TRUTH] == {"matched": 4, "mismatched": 0, "unresolved": {}, "target_mismatched": 0, "target_unresolved": 0}
    values = {v for e in (*ENDS, FIRST) for v in (average(e), average(e).split(".")[0])}
    hashes = [v["sha256"] for v in out["inputs"].values() if v]  # 摘要每次不同，其中可能碰巧出现同样的五位数字
    for h in hashes:
        text = text.replace(h, "")
    assert hashes and not [v for v in values if v in text]


def test_a_frozen_convention_is_judged_alone(check):
    rows = [contract(e) for e in ENDS]
    code, out, _ = check(rows, "--frozen", TRUTH)
    assert (code, out["mode"], list(out["candidates"])) == (0, "holdout", [TRUTH])


def test_a_wrong_frozen_convention_fails(check):
    code, out, _ = check([contract(e) for e in ENDS], "--frozen", "first,close_exclusive,down")
    assert code == 3 and not out["agrees_with_every_contract"] and list(out["candidates"]) == ["first,close_exclusive,down"]


def test_hours_never_fetched_are_excluded_and_counted_apart_from_missing_points(check):
    code, out, _ = check([contract(e) for e in ENDS], hours=(0, 2))  # 最后一份的收盘点在第三个小时
    assert (code, out["contracts"], out["compared"], out["index_not_fetched"], out["covers_every_quarter"]) == (3, 4, 3, 1, False) and not out["sample_complete"]


HIDDEN = {"verdict", "agrees_with_every_contract", "result_mismatched", "anomaly_items", "anomalous_contracts", "anomaly_denominator", "candidates", "compared"}
EXCLUSIVE = "first,close_exclusive,half_up"
without = lambda *ms: {k: v for k, v in INDEX.items() if k not in ms}  # noqa: E731
EDGE = (FIRST - 60) * 1000  # 首份开盘窗口的左端：左闭右开的窗口要用，左开右闭的不用


@pytest.mark.parametrize("frozen", [TRUTH, EXCLUSIVE])
@pytest.mark.parametrize("index", [None, without(EDGE)])
def test_the_readiness_check_says_nothing_about_agreement(check, frozen, index):
    """公布值全部相符、结算值或目标价不符、与任何口径都不符，只查齐全的输出与退出码都一样，只有输入版本不同。"""
    a, *rest = (contract(e) for e in ENDS)
    said = []
    for change in ({}, {"expiration_value": "1.00"}, {"floor_strike": 2}, {"result": "no" if a["result"] == "yes" else "yes"}):
        shutil.rmtree(check.at / "c", ignore_errors=True)
        shutil.rmtree(check.at / "i", ignore_errors=True)
        code, out, _ = check([{**a, **change}, *rest], "--frozen", frozen, "--check-inputs", index=index)
        assert not HIDDEN & set(out) and (out["mode"], out["convention"]) == ("inputs_only", frozen)
        said.append((code, {k: v for k, v in out.items() if k != "inputs"}))
    assert said == [said[0]] * 4
    whole = index is None or frozen == TRUTH  # 只看冻结的口径：别的候选缺点与它无关，它自己缺点则不完整
    assert (said[0][0], said[0][1]["sample_complete"], said[0][1]["comparable"], said[0][1]["target_comparable"]) == ((0, True, 4, 4) if whole else (3, False, 4, 3))


def test_the_readiness_check_never_compares(check, monkeypatch):
    def refuse(*_):
        raise AssertionError("只查齐全时不得比对")

    monkeypatch.setattr(tool, "reconcile", refuse)
    monkeypatch.setattr("kqr.models.btc15m.reconcile.round_e2", refuse)
    monkeypatch.setattr("kqr.models.btc15m.reconcile.mean_of", refuse)
    assert check([contract(e) for e in ENDS], "--frozen", TRUTH, "--check-inputs")[0] == 0


def test_the_readiness_check_needs_a_frozen_convention(capsys):
    with pytest.raises(SystemExit) as e:
        tool.main(["--index-dir", "x", "--catalog-dir", "y", "--from", iso(FIRST), "--to", iso(FIRST + 3600), "--check-inputs"])
    assert e.value.code == 2 and "--frozen" in capsys.readouterr().err


@pytest.mark.parametrize("frozen", [TRUTH, EXCLUSIVE, "all,close_exclusive,down"])
@pytest.mark.parametrize("how", ["closing_hour", "closing_points", "opening_points", "contract", "not_final", "result", "target", "extra_point"])
def test_the_readiness_check_finds_what_would_make_the_sample_incomplete(check, frozen, how):
    """末份收盘恰在回补终点时，收盘秒所在的小时没有抓取，即使冻结的口径不用那一秒。完整与否须与正式复算一致。"""
    a, *rest = (contract(e) for e in ENDS)
    a = {**a, **{"not_final": {"status": "determined"}, "result": {"expiration_value": "x"}, "target": {"floor_strike": "1.005"}}.get(how, {})}
    index = {"closing_points": without((FIRST + QUARTER - 10) * 1000), "opening_points": without((FIRST - 10) * 1000), "extra_point": INDEX | {(FIRST + QUARTER - 10) * 1000 + 1: "1.00"}}.get(how)
    rows = rest if how == "contract" else [a, *rest]
    kw = {"hours": (0, 2)} if how == "closing_hour" else {"index": index}
    code, out, _ = check(rows, "--frozen", frozen, "--check-inputs", **kw)
    assert (code, out["sample_complete"]) == (3, False) and not HIDDEN & set(out)
    # 收盘窗口缺点的那份，次份的开盘窗口也随之缺
    assert (out["comparable"], out["target_comparable"]) == {"opening_points": (4, 3)}.get(how, (3, 3))
    assert out["index_not_fetched"] == (how == "closing_hour")
    shutil.rmtree(check.at / "c")
    shutil.rmtree(check.at / "i")
    final = check(rows, "--frozen", frozen, **kw)[1]
    assert (final["compared"], final["sample_complete"]) == (out["comparable"], False) and all(final[k] == out[k] for k in out.keys() & final.keys() - {"mode", "inputs"})


def test_missing_points_are_unresolved_not_a_mismatch(check):
    gap = {ms: v for ms, v in INDEX.items() if ms != (FIRST + QUARTER - 10) * 1000}
    code, out, _ = check([contract(e) for e in ENDS], index=gap)
    assert code == 3 and out["convention"] is out["anomalous_contracts"] is None and out["verdict"] == "incomplete" and out["compared"] == 3 and out["index_not_fetched"] == 0
    assert out["candidates"][TRUTH]["matched"] == 3 and out["candidates"][TRUTH]["unresolved"] == {"local_incomplete": 1}


def test_unusual_contracts_are_counted_never_silently_dropped(check):
    a, b, c, d = (contract(e) for e in ENDS)
    code, out, _ = check([a, {**b, "result": "", "expiration_value": ""}, c, {**d, "close_time": "x"}, {**a, "ticker": "Z", "event_ticker": "KXBTC-1"}])
    assert code == 3 and out["skipped"] == {"not_settled": 1, "unreadable_time": 1} and out["contracts"] == 2 and not out["covers_every_quarter"]


def test_a_repeated_contract_counts_once(check):
    """完全重复，或只差写法与结算前的页，都只算一份。"""
    a, *rest = (contract(e) for e in ENDS)
    code, out, _ = check([[{**a, "result": "", "expiration_value": "", "floor_strike": None}], [a, a, *rest], [{**a, "expiration_value": a["expiration_value"] + "00"}]])
    assert (code, out["contracts"], out["anomaly_denominator"], out["skipped"]) == (0, 4, 4, {})


@pytest.mark.parametrize("change", [{"expiration_value": "1.00"}, {"result": "void"}, {"floor_strike": 1}, {"open_time": iso(FIRST - 900)}, {"close_time": iso(FIRST + 7200)}, {"result": "", "expiration_value": ""}])
@pytest.mark.parametrize("swap", [False, True])
def test_a_contract_with_conflicting_settlements_is_refused(check, change, swap):
    a, *rest = (contract(e) for e in ENDS)
    pages = [[a, *rest], [{**a, **change}]]
    code, out, _ = check(pages[::-1] if swap else pages)
    if swap and change.get("result") == "":  # 先未结算后结算是正常次序
        assert (code, out["contracts"], out["skipped"]) == (0, 4, {})
    else:
        assert (code, out["contracts"], out["compared"], out["anomaly_denominator"], out["skipped"], out["covers_every_quarter"]) == (3, 3, 3, None, {"published_conflict": 1}, False)


def test_equally_good_conventions_are_reported_as_ambiguous_and_none_is_picked(check):
    flat = dict.fromkeys(INDEX, "60000.00")
    rows = [{**contract(e), "floor_strike": 60000.0, "expiration_value": "60000.00", "result": "yes"} for e in ENDS]
    code, out, _ = check(rows, index=flat)
    assert (code, out["verdict"], out["convention"], out["anomalous_contracts"]) == (3, "ambiguous", None, None)


@pytest.mark.parametrize("frozen", [(), ("--frozen", TRUTH)])
def test_anomalies_block_the_verdict_and_each_contract_counts_once(check, frozen):
    """同一份合约的目标价与结果都不对：两项异常，一份合约。"""
    rows = [contract(e) for e in ENDS]
    final = Decimal(rows[1]["expiration_value"])
    rows[1] |= {"floor_strike": float(final + 1), "result": "yes"}
    code, out, _ = check(rows, *frozen)
    assert (code, out["convention"], out["agrees_with_every_contract"], out["anomaly_items"], out["anomalous_contracts"], out["anomaly_denominator"]) == (3, TRUTH, True, 2, 1, 4)


@pytest.mark.parametrize("frozen", [(), ("--frozen", TRUTH)])
def test_a_missing_quarter_is_not_offset_by_a_second_contract_of_another(check, frozen):
    """四份都逐份相符，但末刻钟缺、首刻钟有两个代码。"""
    rows = [contract(e) for e in ENDS[:3]]
    code, out, _ = check([*rows, {**rows[0], "ticker": "KXBTC15M-AGAIN"}], *frozen)
    assert (code, out["compared"], out["agrees_with_every_contract"], out["convention"]) == (3, 4, True, TRUTH)
    assert (out["covers_every_quarter"], out["quarters_missing"], out["contracts_repeated_or_off_quarter"]) == (False, 1, 1)


@pytest.mark.parametrize("frozen", [(), ("--frozen", TRUTH)])
@pytest.mark.parametrize(("change", "counted"), [({"close_time": iso(ENDS[2] - 60)}, "contracts_repeated_or_off_quarter"), ({"open_time": iso(ENDS[1] - 60)}, "contracts_of_other_length")])
def test_contracts_off_the_quarter_or_of_another_length_break_the_coverage(check, change, counted, frozen):
    rows = [contract(e) for e in ENDS]
    rows[2] |= change
    code, out, _ = check(rows, *frozen)
    assert code == 3 and not out["covers_every_quarter"] and out[counted] == 1


def pause(monkeypatch, a, b):
    monkeypatch.setattr(absence, "maintenance", lambda start, end: [[a * 10**9, b * 10**9]])


@pytest.fixture
def second_quarter_paused(monkeypatch):
    """第二个刻钟恰在维护内。"""
    pause(monkeypatch, ENDS[0], ENDS[1])


def prove_absent(store, listed, quiet=(ENDS[1],), asked=FIRST + 90000, run_id="a"):
    """与 kqr.ingest.absence 所写同形：枚举一页，再点查候选与两侧对照。listed 为交易所实有的收盘。"""
    event = lambda c: {"event_ticker": event_name("KXBTC15M", c), "series_ticker": "KXBTC15M", "strike_date": iso(c)}  # noqa: E731
    run = {"source": "kalshi_rest", "run_id": run_id, "series": "KXBTC15M", "requested_at_ns": asked * 10**9, "received_at_ns": asked * 10**9 + 1}
    store.append({"kind": "rest_page", "path": "/events", "params": {"series_ticker": "KXBTC15M", "limit": 200}, "raw": json.dumps({"events": [event(c) for c in listed], "cursor": ""}), **run})
    for c in sorted({*quiet, *absence.controls(set(quiet))}):
        path = f"/events/{event_name('KXBTC15M', c)}"
        store.append({"kind": "rest_page", "path": path, "params": {}, "raw": json.dumps({"event": event(c)}), **run} if c in listed else {"kind": "rest_event", "event": "not_found", "path": path, "status": 404, **run})


def ends(*absent):
    return [s for n, s in enumerate(ENDS) if n not in absent]


def but(*absent):
    return [contract(s) for n, s in enumerate(ENDS) if n not in absent]


frozen_or_not = pytest.mark.parametrize("frozen", [(), ("--frozen", TRUTH)])


@frozen_or_not
@pytest.mark.parametrize(("absent", "inside", "missing"), [((1,), 0, 0), ((), 1, 0), ((1, 3), 0, 1), ((3,), 1, 1)])
def test_only_quarters_proven_unlisted_may_be_absent(check, second_quarter_paused, frozen, absent, inside, missing):
    """两种证据齐全，缺了才不算缺；有则照常取用；别处的缺一份仍不通过。"""
    rows = but(*absent)
    code, out, _ = check(rows, *frozen, captures=[{"live": rows}], evidence={"listed": ends(*absent)})
    assert (code, out["quarters"], out["quarters_in_maintenance"], out["contracts_in_maintenance"], out["quarters_missing"]) == (3 if missing else 0, 4, 1, inside, missing)
    assert out["quarters_unobserved"] == out["quarters_confirmed_unlisted"] == (1 in absent) and len(out["inputs"]["absence"]["sha256"]) == 64
    assert (out["covers_every_quarter"], out["sample_complete"], out["anomaly_denominator"]) == ((False, False, None) if missing else (True, True, 4 - len(absent)))


@frozen_or_not
def test_a_whole_market_list_without_the_contract_is_not_proof(check, second_quarter_paused, frozen, tmp_path):
    """同一日历、同一份走到末页而没有见到该合约的目录：没有独立证据不豁免；独立证据查到它不豁免；证实没有才豁免。"""
    rows, got = but(1), []
    for evidence in (None, {"listed": ENDS}, {"listed": ends(1)}):
        for d in ("c", "a"):
            shutil.rmtree(tmp_path / d, ignore_errors=True)
        code, out, _ = check(rows, *frozen, captures=[{"live": rows}], evidence=evidence)
        got.append((code, out["quarters_unobserved"], out["quarters_confirmed_unlisted"], out["quarters_missing"], out["anomaly_denominator"], out["absence_problems"]))
    assert got == [(3, 1, 0, 1, None, ["no_evidence"]), (3, 1, 0, 1, None, ["event_exists", "events_disagree_with_markets"]), (0, 1, 1, 0, 3, [])]


@frozen_or_not
def test_the_calendar_alone_never_proves_that_nothing_was_listed(check, second_quarter_paused, frozen, tmp_path):
    """同一日历，同样少一份，独立证据都说没有：漏读尾页时不完整，走完确无合约才豁免，补页出现异常合约则计入异常。"""
    rows, odd = but(1), contract(ENDS[1])
    odd |= {"result": "no" if odd["result"] == "yes" else "yes"}
    got = []
    for pages in ([rows, []], [rows], [rows, [odd]]):
        for d in ("c", "a"):
            shutil.rmtree(tmp_path / d, ignore_errors=True)
        with SegmentStore(tmp_path / "c", environment="synthetic") as s:
            capture(s, *pages, drop=() if got else (3, 4))
        code, out, _ = check([[]], *frozen, evidence={"listed": ends(1)})
        got.append((code, out["quarters_in_maintenance"], out["quarters_unobserved"], out["quarters_confirmed_unlisted"], out["quarters_missing"], out["anomaly_denominator"], out["result_mismatched"]))
    assert got == [(3, 1, 0, 0, 1, None, 0), (0, 1, 1, 1, 0, 3, 0), (3, 1, 0, 0, 0, 4, 1)]


@pytest.mark.parametrize("how", [
    {"drop": (0,)}, {"drop": (1,)}, {"drop": (2,)}, {"drop": (3,)}, {"min_close_ts": FIRST}, {"series_ticker": "KXBTC"}, {"asked": None}, {"asked": ENDS[1] + 3599}, {"limit": 0}, {"limit": None}, {"limit": True},
    {"live": [{**contract(ENDS[0]), "ticker": "OTHER-1", "event_ticker": "OTHER-1"}]},
])  # fmt: skip
def test_a_capture_that_proves_less_than_the_whole_list_excuses_nothing(check, second_quarter_paused, how):
    """缺切点、缺一侧、带其他条件、没有请求时刻、收盘未满一小时就已开始、每页条数不为正，或混有别的系列。另一次完整的采集不受影响。"""
    code, out, _ = check(but(1), captures=[how], evidence={"listed": ends(1)})
    assert (code, out["quarters_in_maintenance"], out["quarters_unobserved"], out["quarters_confirmed_unlisted"], out["quarters_missing"], out["anomaly_denominator"]) == (3, 1, 0, 0, 1, None)
    code, out, _ = check(but(1), captures=[{"run": "whole", "asked": ENDS[1] + 3600}])
    assert (code, out["quarters_unobserved"]) == (3, 1)
    code, out, _ = check(but(1), evidence={"listed": ends(1), "run_id": "b"})
    assert (code, out["quarters_confirmed_unlisted"], out["anomaly_denominator"]) == (0, 1, 3)


@frozen_or_not
@pytest.mark.parametrize("first", [True, False])
def test_one_capture_that_saw_the_event_outweighs_another_that_did_not(check, second_quarter_paused, frozen, first, tmp_path):
    """见到它的那次点查没有写明时间，因而不成立；另一次一切正常。仍缺一份，没有分母。"""
    rows, name = but(1), event_name("KXBTC15M", ENDS[1])
    with SegmentStore(tmp_path / "a", environment="synthetic") as s:
        if not first:
            prove_absent(s, ends(1), run_id="b")
        s.append({"kind": "rest_page", "path": f"/events/{name}", "params": {}, "run_id": "x", "series": "KXBTC15M", "requested_at_ns": 1, "received_at_ns": 2, "raw": json.dumps({"event": {"event_ticker": name, "series_ticker": "KXBTC15M"}})})
        if first:
            prove_absent(s, ends(1), run_id="b")
    code, out, _ = check(rows, *frozen, "--absence-dir", str(tmp_path / "a"), captures=[{"live": rows}])
    assert (code, out["quarters_unobserved"], out["quarters_confirmed_unlisted"], out["quarters_missing"], out["anomaly_denominator"]) == (3, 1, 0, 1, None) and "event_exists" in out["absence_problems"]


@frozen_or_not
def test_a_market_filed_under_the_event_of_a_paused_quarter_is_not_excused(check, second_quarter_paused, frozen):
    """市场目录里有一份挂在该事件名下，收盘却写在范围之外。"""
    rows = but(1)
    stray = {**contract(ENDS[3]), "ticker": "KXBTC15M-STRAY", "event_ticker": event_name("KXBTC15M", ENDS[1]), "close_time": iso(ENDS[3] + 86400)}
    code, out, _ = check(rows, *frozen, captures=[{"live": [*rows, stray]}], evidence={"listed": ends(1)})
    assert (code, out["quarters_unobserved"], out["quarters_confirmed_unlisted"], out["anomaly_denominator"]) == (3, 0, 0, None)


def test_evidence_from_another_environment_is_refused(check, second_quarter_paused, tmp_path):
    with SegmentStore(tmp_path / "a", environment="demo") as s:
        prove_absent(s, ends(1))
    assert check(but(1), "--absence-dir", str(tmp_path / "a"), captures=[{}])[:2] == (1, None)


@frozen_or_not
@pytest.mark.parametrize("change", [{"status": "determined"}, {"result": ""}, {"open_time": "x"}, {"close_time": "x"}, {"close_time": iso(ENDS[1] - 60)}, {"expiration_value": "x"}])
def test_a_listed_contract_that_cannot_be_used_is_never_excused(check, second_quarter_paused, frozen, change):
    rows = but(1)
    code, out, _ = check([*rows, {**contract(ENDS[1]), **change}], *frozen, captures=[{"live": rows}], evidence={"listed": ends(1)})
    assert (code, out["quarters_confirmed_unlisted"], out["sample_complete"], out["anomaly_denominator"]) == (3, 0, False, None)


@frozen_or_not
def test_maintenance_does_not_hide_a_repeated_contract(check, second_quarter_paused, frozen):
    rows = but()
    code, out, _ = check([*rows, {**rows[1], "ticker": "KXBTC15M-AGAIN"}], *frozen, captures=[{}])
    assert code == 3 and (out["contracts_repeated_or_off_quarter"], out["contracts_in_maintenance"]) == (1, 2)


@frozen_or_not
@pytest.mark.parametrize(("rows", "span"), [(but(1), (ENDS[0], ENDS[1])), ([contract(ENDS[3])], (FIRST, ENDS[2]))])
def test_a_sample_without_a_single_comparable_contract_is_not_complete(check, monkeypatch, frozen, rows, span):
    """整个范围都在维护内，也证实了没有挂牌：刻钟齐了，但一份也没有比过。"""
    pause(monkeypatch, *span)
    quiet, listed = range(span[0] + QUARTER, span[1] + 1, QUARTER), {FIRST, *(ENDS if len(rows) > 1 else ENDS[3:])} - {ENDS[1]}
    code, out, _ = check([rows], *frozen, first=span[0], last=span[1], captures=[{"live": rows}], evidence={"listed": listed, "quiet": quiet})
    assert (code, out["contracts"], out["compared"], out["covers_every_quarter"], out["sample_complete"], out["anomaly_denominator"], out["agrees_with_every_contract"]) == (3, 0, 0, True, False, None, False)


@frozen_or_not
def test_a_single_comparable_contract_is_a_sample(check, second_quarter_paused, frozen):
    rows = but(1)
    code, out, _ = check(rows, *frozen, last=ENDS[1], captures=[{"live": rows}], evidence={"listed": ends(1)})
    assert (out["quarters"], out["compared"], out["sample_complete"]) == (2, 1, True)
    assert (code, out["verdict"], out["anomaly_denominator"]) == ((0, "holdout", 1) if frozen else (3, "ambiguous", None))  # 一份分不出口径


@pytest.mark.parametrize("partly", [(-1, 0), (0, 1)])
def test_a_quarter_only_partly_inside_maintenance_is_still_due(check, monkeypatch, partly):
    a, b = partly
    pause(monkeypatch, ENDS[0] + (b and 1), ENDS[1] + a)
    code, out, _ = check([contract(s) for n, s in enumerate(ENDS) if n != 1])
    assert (code, out["quarters_in_maintenance"], out["quarters_missing"]) == (3, 0, 1)


def test_the_input_version_changes_with_the_content(check):
    rows = [contract(e) for e in ENDS]
    first = check(rows)[1]["inputs"]
    again = check(rows)[1]["inputs"]
    assert first["index"]["segments"] and len(first["index"]["sha256"]) == 64 and first["catalog"] != again["catalog"]  # 又采了一页，目录版本随之改变


def test_directories_of_different_environments_are_refused(check):
    assert check([contract(e) for e in ENDS], env="demo")[:2] == (1, None)


@pytest.mark.parametrize("where", ["i", "c"])
def test_a_damaged_segment_blocks_the_verdict(check, tmp_path, where):
    code, out, _ = check([contract(e) for e in ENDS], before=lambda: (tmp_path / where / "damaged" / "lost-000000000999.jsonl").write_bytes(b"{broken"))
    assert code == 3 and out["damaged_segments"] == 1 and out["agrees_with_every_contract"]


@pytest.mark.parametrize("frozen", [(), ("--frozen", TRUTH)])
@pytest.mark.parametrize("where", ["i", "c"])
@pytest.mark.parametrize("late", [False, True])
def test_a_segment_sealed_while_reading_stops_the_run(check, tmp_path, monkeypatch, where, late, frozen):
    """不得用旧版本的摘要报告新数据的结果。"""
    real = tool.read

    def grow():
        with SegmentStore(tmp_path / where, environment="synthetic") as s:
            s.append({"kind": "rest_event", "event": "x", "received_at_ns": 9})

    def reading(root):
        if not late:
            grow()
        yield from real(root)
        if late:
            grow()

    monkeypatch.setattr(tool, "read", reading)
    assert check([contract(e) for e in ENDS], *frozen)[:2] == (1, None)


@pytest.mark.parametrize("frozen", [(), ("--frozen", TRUTH)])
def test_an_unreadable_page_blocks_the_verdict(check, frozen, tmp_path):
    def spoil():
        with SegmentStore(tmp_path / "c", environment="synthetic") as s:
            s.append({"kind": "rest_page", "source": "kalshi_rest", "path": "/markets", "params": {}, "received_at_ns": (FIRST + 90000) * 10**9, "raw": "{"})

    code, out, _ = check([contract(e) for e in ENDS], *frozen, before=spoil)
    assert code == 3 and out["skipped"] == {"unreadable_page": 1} and out["agrees_with_every_contract"] and out["covers_every_quarter"]


@pytest.mark.parametrize("how", ["缺目录", "坏段"])
def test_an_unreadable_directory_is_refused_without_its_path(check, tmp_path, capsys, how):
    check([contract(e) for e in ENDS])
    if how == "坏段":
        segment = next((tmp_path / "c" / "sealed").iterdir())
        segment.chmod(0o644)  # 已封段是只读文件
        segment.write_bytes(b"{")
    args = ["--index-dir", str(tmp_path / "i"), "--catalog-dir", str(tmp_path / ("none" if how == "缺目录" else "c")), "--from", iso(FIRST), "--to", iso(FIRST + 3600)]
    assert tool.main(args) == 1 and capsys.readouterr() == ("", "输入不可用：StoreFailed\n")


EXTRA = {"ticker": "KXBTC15M-EXTRA"}


@pytest.mark.parametrize("frozen", [(), ("--frozen", TRUTH)])
@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize(("one", "two", "reason"), [
    ({}, {"expiration_value": "1.00"}, "published_conflict"), ({"result": ""}, None, "not_settled"), ({"open_time": "x"}, None, "unreadable_time"), ({"event_ticker": "KXBTC-1"}, None, "series_unclear"),
])  # fmt: skip
def test_a_full_set_of_quarters_does_not_hide_an_unusable_extra_contract(check, frozen, swap, one, two, reason):
    """每个刻钟都有正常合约，另有一份有争议或不能取用的：不得通过，也不给分母。"""
    rows = [contract(e) for e in ENDS]
    extra = {**rows[0], **EXTRA, **one}
    pages = [[*rows, extra], [{**extra, **(two or {})}]]
    code, out, _ = check(pages[::-1] if swap else pages, *frozen)
    assert (code, out["compared"], out["anomaly_denominator"], out["covers_every_quarter"], out["sample_complete"], out["agrees_with_every_contract"]) == (3, 4, None, True, False, True)
    assert list(out["skipped"]) == [reason]


@pytest.mark.parametrize("frozen", [(), ("--frozen", TRUTH)])
@pytest.mark.parametrize("change", [{"expiration_value": ""}, {"expiration_value": "60000.123"}, {"expiration_value": "x"}, {"floor_strike": None}, {"floor_strike": 60000.123}])
def test_a_contract_without_a_usable_published_value_is_not_counted_as_compared(check, frozen, change):
    """结果、时刻、指数都正常，只有公布值不能用：没有比过，就不能算进比例。"""
    a, *rest = (contract(e) for e in ENDS)
    code, out, _ = check([{**a, **change}, *rest], *frozen)
    assert (code, out["contracts"], out["compared"], out["unusable"].popitem()[1]) == (3, 4, 3, 1)
    assert out["covers_every_quarter"] and not out["sample_complete"] and out["anomaly_denominator"] is None


LONG = "0" * 30 + "1"


@pytest.mark.parametrize("frozen", [(), ("--frozen", TRUTH)])
@pytest.mark.parametrize("key", ["expiration_value", "floor_strike"])
@pytest.mark.parametrize("digits", [6, 28, 60])
def test_digits_beyond_the_cent_are_never_rounded_away(check, frozen, key, digits):
    """超出默认计算精度的非零尾数也算超精度，与当时的 Decimal 精度无关。"""
    a, *rest = (contract(e) for e in ENDS)
    odd = {**a, key: f"{Decimal(str(a[key])):.2f}{LONG}"}
    code, out, _ = check([odd, *rest], *frozen, digits=digits)
    assert (code, out["compared"], out["unusable"], out["sample_complete"], out["anomaly_denominator"]) == (3, 3, {"unexpected_precision": 1}, False, None)


@pytest.mark.parametrize("frozen", [(), ("--frozen", TRUTH)])
@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("key", ["expiration_value", "floor_strike"])
def test_a_copy_with_a_long_tail_is_a_conflict(check, frozen, swap, key):
    rows = [contract(e) for e in ENDS]
    copy = lambda tail: [{**rows[0], key: f"{Decimal(str(rows[0][key])):.2f}{tail}"}]  # noqa: E731
    pages = [rows, copy(LONG)]
    code, out, _ = check(pages[::-1] if swap else pages, *frozen)
    assert (code, out["skipped"], out["sample_complete"], out["anomaly_denominator"]) == (3, {"published_conflict": 1}, False, None)


@pytest.mark.parametrize("frozen", [(), ("--frozen", TRUTH)])
@pytest.mark.parametrize("key", ["expiration_value", "floor_strike"])
@pytest.mark.parametrize("tail", [".", "..0"])
@pytest.mark.parametrize("copies", ["only", "after", "before"])
def test_a_malformed_number_is_never_tidied_into_a_valid_one(check, frozen, key, tail, copies):
    """在正常数值后多写一点东西：单独出现时不可用，与正常副本并存时是冲突，都不得算作比过。"""
    a, *rest = (contract(e) for e in ENDS)
    odd = {**a, key: f"{Decimal(str(a[key])):.2f}{tail}"}
    code, out, _ = check({"only": [odd, *rest], "after": [[a, *rest], [odd]], "before": [[odd], [a, *rest]]}[copies], *frozen)
    assert (code, out["compared"], out["sample_complete"], out["anomaly_denominator"]) == (3, 3, False, None)
    assert (out["unusable"], out["skipped"]) == (({"unexpected_precision": 1}, {}) if copies == "only" else ({}, {"published_conflict": 1}))


@pytest.mark.parametrize("digits", [6, 28])
@pytest.mark.parametrize("key", ["expiration_value", "floor_strike"])
def test_trailing_zeros_do_not_make_another_value(check, digits, key):
    rows = [contract(e) for e in ENDS]
    code, out, _ = check([rows, [{**rows[0], key: f"{Decimal(str(rows[0][key])):.2f}{'0' * 40}"}]], digits=digits)
    assert (code, out["anomaly_denominator"], out["skipped"]) == (0, 4, {})


@pytest.mark.parametrize(("value", "text"), [
    (None, ""), ("60000.00", "60000"), ("60000", "60000"), (60000, "60000"), ("0.10", "0.1"), (Decimal("60000.10" + LONG), "60000.10" + LONG), (Decimal("6E+4"), "60000"),
    ("6E4", "6E4"), ("60000.", "60000."), ("60000.10.", "60000.10."), ("60000..0", "60000..0"), (" 60000.10", " 60000.10"), ("60000.10\n", "60000.10\n"), ("1_0.10", "1_0.10"), ("x.0", "x.0"), (".10", ".10"), (True, "True"), ([1.0], "[1.0]"),
])  # fmt: skip
def test_numbers_are_compared_as_text(value, text):
    assert tool.number(value) == text


@pytest.mark.parametrize("at", [FIRST - 10, FIRST + QUARTER - 10])
def test_a_frozen_run_with_missing_points_gives_no_ratio_but_keeps_the_diagnosis(check, at):
    """缺的是首个开盘窗口时只有目标价没核对，缺的是收盘窗口时那份没有比过。"""
    code, out, _ = check([contract(e) for e in ENDS], "--frozen", TRUTH, index={ms: v for ms, v in INDEX.items() if ms != at * 1000})
    row = out["candidates"][TRUTH]
    assert code == 3 and not out["sample_complete"] and out["anomaly_denominator"] is None and row["target_unresolved"] == 1
    assert (out["compared"], row["unresolved"]) == ((4, {}) if at < FIRST else (3, {"local_incomplete": 1}))


OPEN = {"result": "", "expiration_value": "", "status": "closed", "settlement_ts": None}
EARLY = {"status": "determined", "settlement_ts": None}
AMENDED = {"status": "amended", "settlement_ts": None}
both = pytest.mark.parametrize("path", ["/markets", "/historical/markets"])


@both
@pytest.mark.parametrize("frozen", [(), ("--frozen", TRUTH)])
@pytest.mark.parametrize("change", [EARLY, AMENDED, {"status": "disputed"}, {"status": None}, {"status": "determined"}, {"settlement_ts": None}, {"settlement_ts": "x"}, {"settlement_ts": iso(FIRST)}])
def test_a_result_that_can_still_change_is_not_a_settlement(check, frozen, change, path):
    """数值与结果都正确，但状态不是终态，或没有不早于收盘的结算时刻。"""
    a, *rest = (contract(e) for e in ENDS)
    code, out, _ = check([{**a, **change}, *rest], *frozen, path=path)
    assert (code, out["contracts"], out["skipped"], out["sample_complete"], out["anomaly_denominator"]) == (3, 3, {"not_final": 1}, False, None)


@both
def test_only_the_final_result_is_used_after_determination_and_amendment(check, path):
    a, *rest = (contract(e) for e in ENDS)
    wrong = {"expiration_value": "1.00", "result": "no"}
    code, out, _ = check([[{**a, **OPEN}, *rest], [{**a, **wrong, **EARLY}], [{**a, **AMENDED}], [a], [a]], path=path)
    assert (code, out["contracts"], out["anomalous_contracts"], out["anomaly_denominator"], out["skipped"]) == (0, 4, 0, 4, {})


@both
@pytest.mark.parametrize("later", [EARLY, AMENDED, OPEN, {"settlement_ts": iso(FIRST + 3600)}, {"expiration_value": "1.00"}])
@pytest.mark.parametrize("restored", [False, True])
def test_going_back_from_the_final_result_or_changing_it_is_a_conflict(check, later, restored, path):
    a, *rest = (contract(e) for e in ENDS)
    code, out, _ = check([[a, *rest], [{**a, **later}], *([[a]] if restored else [])], path=path)
    assert (code, out["skipped"], out["sample_complete"], out["anomaly_denominator"]) == (3, {"published_conflict": 1}, False, None)


LAST = FIRST + 3600 + 5  # 四份合约中最晚的结算时刻


@both
@pytest.mark.parametrize(("since", "code"), [(LAST - 1, 3), (LAST, 0), (LAST + 1, 0)])
def test_a_page_cannot_report_a_settlement_that_has_not_happened(check, since, code, path):
    """本机时钟偏慢也会这样，不留余量：过后再采一次即可。"""
    got, out, _ = check([contract(e) for e in ENDS], path=path, since=since)
    assert (got, out["skipped"], out["sample_complete"]) == (code, {"not_final": 1} if code else {}, not code)


def test_the_same_settlement_seen_again_after_it_happened_is_accepted(check):
    rows = [contract(e) for e in ENDS]
    assert check([rows, rows], since=LAST - 1)[0] == 0


@pytest.mark.parametrize("paths", [("/markets", "/historical/markets") * 2, ("/historical/markets", "/markets") * 2])
@pytest.mark.parametrize("texts", [("05Z", "05.000Z", "05+00:00", "05.000000000+00:00"), ("05.25Z", "05.250Z", "05.250000+00:00", "05.25+00:00")])
def test_both_sources_interleaved_count_each_settlement_once(check, paths, texts):
    """两个接口交错给出同一终态，时刻的写法不同但相等。"""
    rows = [contract(e) for e in ENDS]
    pages = [[{**c, "settlement_ts": c["settlement_ts"].replace("05Z", t)} for c in rows] for t in texts]
    code, out, _ = check(pages, path=paths)
    assert (code, out["contracts"], out["anomaly_denominator"], out["skipped"]) == (0, 4, 4, {})


@pytest.mark.parametrize("args", [["--from", "2030-01-01T00:00:01Z", "--to", "2030-01-01T01:00:00Z"], ["--from", "2030-01-01T01:00:00Z", "--to", "2030-01-01T01:00:00Z"],
                                  ["--from", "2030-01-01T00:00:00Z", "--to", "2030-01-01T01:00:00Z", "--frozen", "last"]])  # fmt: skip
def test_bad_arguments_are_refused(args):
    with pytest.raises(SystemExit) as e:
        tool.main(["--index-dir", "x", "--catalog-dir", "y", *args])
    assert e.value.code == 2
