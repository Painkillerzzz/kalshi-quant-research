"""结算与读数在何时、凭哪些证据进入训练：推送帧、撞号、混合支付与拟合边界。全部为合成数据。"""

import json
import re
import shutil
from dataclasses import replace
from datetime import UTC, date, datetime
from functools import cache

import pytest
from test_weather_study import GROWN, SHORT, H, brief, grow, label, load, root, scores  # noqa: F401

from kqr.catalog.rules import settles_yes
from kqr.core.canonical import sha256
from kqr.models.weather_high.day import STATIONS, climate_day
from kqr.weather import config, dataset, sources, synthetic

SCALAR = {"result": "scalar", "settlement_value_dollars": "0.5000", "expiration_value": ""}
NYC = {**SHORT, "stations": [p for p in synthetic.config()["stations"] if p["station"] == "KNYC"]}  # 芝加哥不受影响另有用例核对
ALONE = {**NYC, "first_day": "2030-03-01"}  # 只看这一站日的取舍，不比较预测
WEEK = {**SHORT, "last_day": "2030-03-09"}


def mixed(scalar_first):
    return {"early": lambda m: {**m, **SCALAR}} if scalar_first else {"change": lambda i, m: {**m, **SCALAR}}


@pytest.fixture(scope="module")
def unsettled(root, tmp_path_factory):
    """第二批结算始终没有公布的对照，只读共用。"""
    return {first: dataset.build(*grow(root, tmp_path_factory.mktemp("never") / "catalog", listed=(6, 6, 6), gap=2000 * H, **WEEK, **mixed(first))) for first in (False, True)}


@pytest.fixture(scope="module")
def week(root):
    return rebuild_with(root / "weather", root / "catalog", **WEEK)


@pytest.mark.parametrize("offset", [-1, 0, 1])
@pytest.mark.parametrize("scalar_first", [False, True])
def test_normal_and_scalar_results_on_one_day_are_a_contradiction(root, week, unsettled, tmp_path, scalar_first, offset):
    """六个市场从一开始就列齐，没有哪次决策只见到正常结算的市场。两批一正常一异常，按哪种次序到达都不得当作异常站日来学。"""
    day = date(2030, 3, 5)  # 首个决策在 GROWN 起始后 66 小时，第一批结算在 33 小时
    edits = mixed(scalar_first)
    made, never = dataset.build(*grow(root, tmp_path / "mixed", listed=(6, 6, 6), gap=33 * H + offset, **WEEK, **edits)), unsettled[scalar_first]
    content = lambda tables, d: {k: v for k, v in scores(tables, "KNYC").items() if f"/{d}/" in k[0]}  # noqa: E731
    left_out = [{"group_id": f"KNYC/{GROWN}", "reason": "abnormal_differs"}]
    now, later = one_fit(made, day)[0], one_fit(made, date(2030, 3, 6))[0]
    assert now["contradictory"] == (left_out if offset < 0 else []) and later["contradictory"] == left_out
    for d in (date(2030, 3, 4), day, date(2030, 3, 6), date(2030, 3, 9)):  # 与始终没有结算的情形相同，即毫无贡献
        assert content(made, d) == content(never, d) and one_fit(made, d)[0]["learned_days"] == one_fit(never, d)[0]["learned_days"]
    (gap,) = made["coverage"]["gaps"]["training"]
    assert (gap["group_id"], gap["reason"], gap["samples"], len(gap["evidence"])) == (f"KNYC/{GROWN}", "abnormal_differs", 5, 6)
    assert {e["result"] == "scalar" for e in gap["evidence"]} == {True, False} and all(e["evidence"] and e["available_at_ns"] for e in gap["evidence"])
    assert (label(made, GROWN)["training_excluded"], label(made, GROWN)["missing"]) == ("abnormal_differs", "label_inconsistent")
    assert len([r for r in made["universe"] if r["group_id"] == f"KNYC/{GROWN}" and r["layer"] == "forward"]) == 5
    others = scores(week, "KMDW")
    assert scores(made, "KMDW") == others and {k[0].split("/")[2] for k in others} == {str(d) for d in config.parse({**synthetic.config(), **WEEK}).days}


@pytest.mark.parametrize("listed,settled,value,offset", [
    ((2, 4, 6), (2, 6), "0.333333", -1), ((2, 4, 6), (2, 6), "0.333333", 0), ((2, 4, 6), (2, 6), "0.333333", 1),
    ((6, 6, 6), (5, 6), "0.333333", -1), ((2, 4, 6), (2, 3), "0.333333", 0), ((2, 4, 6), (2, 6), "0.500000", -1),
])  # fmt: skip
def test_a_payout_too_fine_to_store_is_neither_rounded_nor_taken_for_unpublished(root, tmp_path, listed, settled, value, offset):
    """后一批市场的异常支付细到万分之一美元存不下。它已公布，整个站日从收到后的下一次拟合起退出训练；等值的四位写法照常读取。"""
    day, fine = date(2030, 3, 5), value == "0.333333"
    s, src = grow(root, tmp_path / "catalog", listed=listed, settled=settled, gap=33 * H + offset, change=lambda i, m: {**m, **SCALAR, "settlement_value_dollars": value}, **ALONE)
    late = [m["ticker"] for m in synthetic.markets("KNYC", GROWN, 0)][settled[0] : settled[1]]
    found = [src.settlements.known_at(s.environment, t, s.data_until_ns - 1) for t in late]
    assert found == [None] * len(late) if fine else {y.yes_value_e4 for y in found} == {5000}
    made, reason = dataset.build(s, src), "label_value_finer_than_stored" if fine else "abnormal_differs"
    left_out = [{"group_id": f"KNYC/{GROWN}", "reason": reason}]
    assert [one_fit(made, d)[0]["contradictory"] for d in (day, date(2030, 3, 6))] == [left_out if offset < 0 else [], left_out]
    (gap,) = made["coverage"]["gaps"]["training"]
    assert (gap["reason"], gap["samples"], len(gap["evidence"])) == (reason, 5, settled[1]) and all(e["evidence"] and e["available_at_ns"] for e in gap["evidence"])
    assert [e["reason"] for e in gap["evidence"] if e["ticker"] in late] == ["value_finer_than_stored" if fine else None] * len(late)
    row = label(made, GROWN)
    assert row["training_excluded"] == reason and row["missing"] and row["kind"] is None and row["final_value"] is None


@pytest.mark.parametrize("fine_first,offset", [(True, -1), (True, 0), (True, 1), (False, -1), (False, 0)])
def test_a_blank_page_of_the_same_moment_does_not_bring_the_day_back(root, tmp_path, fine_first, offset):
    """第三个市场的同一来源时刻有两页：存不下的异常支付与空白。不论先后，两页都收到后早期样本不得教学；更晚 1 纳秒的空白页只影响收到之后的拟合。"""
    start, day, after = climate_day(STATIONS["KNYC"], GROWN)[0], date(2030, 3, 5), date(2030, 3, 6)
    (row,) = [m for m in synthetic.markets("KNYC", GROWN, start + 40 * H)][2:3]
    blank = {**row, "status": "closed", "updated_time": synthetic._iso(start + 40 * H)}
    fine = {**blank, **SCALAR, "settlement_value_dollars": "0.333333", "status": "finalized"}
    page = lambda at, m: (at, synthetic._page("/markets", {"markets": [m], "cursor": ""}, series_ticker="SYNHIGHNY"))  # noqa: E731
    first, second = (fine, blank) if fine_first else (blank, fine)
    fit = start + 66 * H
    pages = [page(start + 41 * H, first), page(fit - 2 if fine_first else fit + offset, second)]
    if fine_first:
        pages.append(page(fit + offset, {**blank, "updated_time": synthetic._iso(start + 40 * H)[:-1] + ".000000001Z"}))
    made = dataset.build(*grow(root, tmp_path / "catalog", listed=(2, 6, 6), settled=(2, 2), gap=2000 * H, extra=pages, **ALONE))
    left_out = [{"group_id": f"KNYC/{GROWN}", "reason": "label_value_finer_than_stored"}]
    now, later = (one_fit(made, d)[0] for d in (day, after))
    refused = [left_out if fine_first == (offset >= 0) else [], [] if fine_first else left_out]
    assert [now["contradictory"], later["contradictory"]] == refused
    assert [x["partly_labelled_days"] for x in (now, later)] == [0 if x else 1 for x in refused]
    assert len([r for r in made["universe"] if r["group_id"] == f"KNYC/{GROWN}" and r["layer"] == "forward"]) == 5
    gaps = made["coverage"]["gaps"]["training"]
    assert bool(gaps) != fine_first
    for gap in gaps:
        (e,) = [e for e in gap["evidence"] if e["ticker"] == row["ticker"]]
        assert e["available_at_ns"] == fit + offset and [x["received_at_ns"] for x in e["disputed"]] == [start + 41 * H]


# ---- 推送帧的筛选 ----


def pushed(at, seq, body, kind="market_lifecycle_v2", escaped=False, sid=1, conn="synthetic-1"):
    """一条推送帧。escaped 时类型名的下划线写作 \\u005f，含义不变。"""
    raw = json.dumps({"type": kind, "sid": sid, "seq": seq, "sending_ts_ms": at // 10**6, "msg": body})
    raw = raw.replace(kind, kind.replace("_", "\\u005f")) if escaped else raw
    assert json.loads(raw)["type"] == kind
    return at, {"kind": "ws_frame", "source": "kalshi_ws", "connection_instance_id": conn, "raw": raw, "raw_sha256": sha256(raw)}


def determined(at, seq, place, result, value, escaped):
    """纽约该站日按分桶次序第 place 个市场的结果。"""
    return pushed(at, seq, {"market_ticker": synthetic.markets("KNYC", GROWN, 0)[place]["ticker"], "event_type": "determined", "result": result, "settlement_value": value, "determination_ts": at // 10**9}, escaped=escaped)


def outcome(made):
    """不含证据编号的全部结论。编号含文件摘要，编码一变就不同，只数个数。"""
    drop = lambda rows: [{**r, "evidence": [{**e, "evidence": bool(e["evidence"]), "disputed": len(e["disputed"])} for e in r["evidence"]]} for r in rows]  # noqa: E731
    gaps = {**made["coverage"]["gaps"], "training": drop(made["coverage"]["gaps"]["training"])}
    labels = [(r["group_id"], r["missing"], r["training_excluded"], r["final_f"]) for r in made["labels"]]
    return scores(made, "KNYC", "KMDW"), made["coverage"]["training"], made["coverage"]["markets"], gaps, labels


@pytest.mark.parametrize("offset", [-1, 0, 1])
@pytest.mark.parametrize("frame_first", [False, True])
def test_an_escaped_frame_counts_exactly_like_a_plain_one(root, tmp_path, frame_first, offset):
    """两桶由目录页正常结算，第三桶只由推送帧得知异常支付。后到的一方落在拟合时刻前后，帧的写法不得影响任何结论。"""
    start, day = climate_day(STATIONS["KNYC"], GROWN)[0], date(2030, 3, 5)
    early, late = start + 33 * H, start + 66 * H + offset
    made = []
    for escaped in (False, True):
        frame = determined(early if frame_first else late, 7, 2, "scalar", "0.5000", escaped)
        made.append(dataset.build(*grow(root, tmp_path / f"catalog-{escaped}", wait=late - early if frame_first else 0, gap=2000 * H, extra=[frame], **NYC)))
    assert outcome(made[0]) == outcome(made[1])
    left_out = [{"group_id": f"KNYC/{GROWN}", "reason": "abnormal_differs"}]
    assert [one_fit(made[1], d)[0]["contradictory"] for d in (day, date(2030, 3, 6))] == [left_out if offset < 0 else [], left_out]
    (gap,) = made[1]["coverage"]["gaps"]["training"]
    assert (gap["reason"], gap["samples"], len(gap["evidence"])) == ("abnormal_differs", 5, 3) and all(e["evidence"] for e in gap["evidence"])


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_an_unusable_correction_without_a_source_time_removes_the_day(root, tmp_path, offset):
    """六桶都已正常结算，其后收到一份没写发出时刻、支付存不下的更正：自收到后的下一次拟合起整日退出训练，此前的拟合不变。"""
    fit, day = climate_day(STATIONS["KNYC"], GROWN)[0] + 66 * H, date(2030, 3, 5)
    at, frame = determined(fit + offset, 7, 2, "scalar", "0.333333", False)
    raw = json.dumps({k: v for k, v in json.loads(frame["raw"]).items() if k != "sending_ts_ms"})
    made, never = (dataset.build(*grow(root, tmp_path / n, listed=(6, 6, 6), settled=(6, 6), extra=extra, **ALONE)) for n, extra in (("made", [(at, {**frame, "raw": raw, "raw_sha256": sha256(raw)})]), ("never", [])))
    left_out = [{"group_id": f"KNYC/{GROWN}", "reason": "label_invalid"}]
    assert [one_fit(made, d)[0]["contradictory"] for d in (day, date(2030, 3, 6))] == [left_out if offset < 0 else [], left_out]
    assert (one_fit(made, day) == one_fit(never, day)) == (offset >= 0) and never["coverage"]["gaps"]["training"] == []
    (gap,) = made["coverage"]["gaps"]["training"]
    (e,) = [e for e in gap["evidence"] if e["reason"]]
    assert (gap["samples"], len(gap["evidence"]), e["available_at_ns"], e["disputed"]) == (5, 6, fit + offset, [])


def test_a_gap_shows_what_moved_the_boundary_of_a_refusal(root, tmp_path):
    """两份同原因的不可用结果：第二份推迟了边界，来源时刻介于两者之间的空白页因此不解除，缺口列出第二份的证据。"""
    start, (row,) = climate_day(STATIONS["KNYC"], GROWN)[0], synthetic.markets("KNYC", GROWN, 0)[2:3]
    page = lambda h, source, **kw: (start + h * H, synthetic._page("/markets", {"markets": [{**row, "updated_time": synthetic._iso(start + source * H), **kw}], "cursor": ""}, series_ticker="SYNHIGHNY"))  # noqa: E731
    fine = {**SCALAR, "settlement_value_dollars": "0.333333", "status": "finalized"}
    pages = [page(41, 40, **fine), page(45, 44, **fine), page(50, 42, status="closed")]
    made = dataset.build(*grow(root, tmp_path / "catalog", listed=(6, 6, 6), settled=(2, 2), extra=pages, **ALONE))
    (gap,) = made["coverage"]["gaps"]["training"]
    (e,) = [e for e in gap["evidence"] if e["ticker"] == row["ticker"]]
    assert gap["reason"] == "label_value_finer_than_stored" and e["available_at_ns"] == start + 41 * H and [x["received_at_ns"] for x in e["disputed"]] == [start + 45 * H]


def undated(at, seq, value="0.333333"):
    """第三桶的异常支付帧，没写发出时刻。"""
    at, frame = determined(at, seq, 2, "scalar", value, False)
    raw = json.dumps({k: v for k, v in json.loads(frame["raw"]).items() if k != "sending_ts_ms"})
    return at, {**frame, "raw": raw, "raw_sha256": sha256(raw)}


@cache
def settled_row():
    ticker = synthetic.markets("KNYC", GROWN, 0)[2]["ticker"]
    pages = (json.loads(r["raw"]).get("markets", []) for _, r in synthetic._catalog("KNYC") if r.get("path") == "/markets")
    return next(m for rows in pages for m in rows if m["ticker"] == ticker and m["status"] == "finalized")


def paged(at, source, **kw):
    """第三桶正常结算后的现行目录页，更新时刻改为 source，kw 改动其余字段。"""
    row = settled_row()
    return at, synthetic._page("/markets", {"markets": [{**row, "updated_time": synthetic._iso(source), **kw}], "cursor": ""}, series_ticker="SYNHIGHNY")


OPEN = {"status": "active", "result": "", "settlement_value_dollars": None, "expiration_value": "", "settlement_ts": None}


@pytest.mark.parametrize("source,back", [(45, False), (50, False), (51, True)])
def test_a_result_received_during_a_dispute_keeps_the_day_out_until_a_later_page(root, tmp_path, source, back):
    """两帧撞号后又收到没写时刻的异常支付：来源时刻不晚于它收到时刻的目录页不能让该站日重新参与拟合。"""
    start, day = climate_day(STATIONS["KNYC"], GROWN)[0], date(2030, 3, 5)
    extra = [determined(start + 40 * H, 7, 2, "no", "0.0000", False), determined(start + 41 * H, 7, 2, "yes", "1.0000", False), undated(start + 50 * H, 8), paged(start + 60 * H, start + source * H)]
    made = dataset.build(*grow(root, tmp_path / "catalog", listed=(6, 6, 6), settled=(6, 6), extra=extra, **ALONE))
    got = one_fit(made, day)[0]
    assert got["contradictory"] == ([] if back else [{"group_id": f"KNYC/{GROWN}", "reason": "label_conflict"}])
    gaps = made["coverage"]["gaps"]["training"]
    assert bool(gaps) != back
    for gap in gaps:
        (e,) = [e for e in gap["evidence"] if e["reason"]]
        assert gap["samples"] == 5 and start + 50 * H in [x["received_at_ns"] for x in e["disputed"]]


@pytest.mark.parametrize("until,times", [(49, []), (50, [50]), (54, [50]), (55, [50, 55]), (58, [50, 55]), (70, None)])
def test_a_gap_after_a_withdrawal_lists_the_result_that_blocks_recovery(root, tmp_path, until, times):
    """撤回后又收到没写时刻的异常支付，随后较早的页不能恢复：缺口以撤回为主项，另列首次拒绝与当前边界；重送不重复，恢复后缺口消失。"""
    start = climate_day(STATIONS["KNYC"], GROWN)[0]
    first, second = undated(start + 50 * H, 8), undated(start + 55 * H, 9)
    extra = [paged(start + 45 * H, start + 44 * H, **OPEN), first, (start + 52 * H, first[1]), second, (start + 56 * H, second[1]), paged(start + 57 * H, start + 53 * H), paged(start + 70 * H, start + 69 * H)]
    s, src = grow(root, tmp_path / "catalog", listed=(6, 6, 6), settled=(6, 6), extra=extra, **ALONE)
    ticker = synthetic.markets("KNYC", GROWN, 0)[2]["ticker"]
    row = lambda at: dataset._settlement(s, src, ticker, at)  # noqa: E731
    e = row(start + until * H)
    if times is None:
        assert e["reason"] is None and e["disputed"] == [] and dataset.build(s, src)["coverage"]["gaps"]["training"] == []
        assert row(start + until * H - 1)["reason"] == "withdrawn"
        return
    assert (e["reason"], e["available_at_ns"]) == ("withdrawn", start + 45 * H) and [x["received_at_ns"] for x in e["disputed"]] == [start + t * H for t in times]
    assert len({e["evidence"], *(x["evidence"] for x in e["disputed"])}) == 1 + len(times)
    if until in (50, 55):
        assert len(row(start + until * H - 1)["disputed"]) == len(times) - 1


def test_the_training_gap_itself_carries_the_refusal_after_a_withdrawal(root, tmp_path):
    start = climate_day(STATIONS["KNYC"], GROWN)[0]
    extra = [paged(start + 45 * H, start + 44 * H, **OPEN), undated(start + 50 * H, 8), paged(start + 57 * H, start + 48 * H)]
    made = dataset.build(*grow(root, tmp_path / "catalog", listed=(6, 6, 6), settled=(6, 6), extra=extra, **ALONE))
    (gap,) = made["coverage"]["gaps"]["training"]
    (e,) = [e for e in gap["evidence"] if e["reason"]]
    assert (e["reason"], e["available_at_ns"], [x["received_at_ns"] for x in e["disputed"]]) == ("withdrawn", start + 45 * H, [start + 50 * H]) and all(x["evidence"] for x in e["disputed"])
    assert one_fit(made, date(2030, 3, 5))[0]["contradictory"] == [{"group_id": f"KNYC/{GROWN}", "reason": gap["reason"]}]


def test_conflicting_frames_are_found_whichever_of_them_is_escaped(root, tmp_path):
    """同一连接、同一序号而内容不同的两帧都不能作证。漏读其中一帧，另一帧就会被当真。"""
    at, seen = climate_day(STATIONS["KNYC"], GROWN)[0] + 40 * H, []
    for n, (a, b) in enumerate([(False, False), (True, False), (False, True), (True, True)]):
        frames = [determined(at, 7, 2, "no", "0.0000", a), determined(at + H, 7, 2, "scalar", "0.5000", b)]
        seen.append(outcome(dataset.build(*grow(root, tmp_path / f"catalog-{n}", gap=2000 * H, extra=frames, **SHORT))))
    assert seen[0] == seen[1] == seen[2] == seen[3]
    (gap,) = seen[0][3]["training"]
    assert gap["reason"] == "label_conflict" and seen[0][3]["training"][0]["samples"] == 5


@pytest.mark.parametrize("escaped", [False, True])
def test_a_series_proven_only_by_an_event_frame_is_read(root, brief, tmp_path, escaped):
    """事件所属系列也可能只由推送帧给出，不能在读入时丢掉。"""
    event, rows = sources.event_ticker("SYNHIGHNY", GROWN), []
    for at, r in (x for s in synthetic.PLACES for x in synthetic._catalog(s)):
        alone = r.get("path") == "/events" and event in r["raw"]
        rows.append(pushed(at, 1, {"event_ticker": event, "series_ticker": "SYNHIGHNY"}, "event_lifecycle", escaped) if alone else (at, r))
    synthetic._write(tmp_path / "catalog", "catalog", rows)
    made = rebuild_with(root / "weather", tmp_path / "catalog", **SHORT)
    assert {r["contract_problem"] for r in made["universe"] if r["group_id"] == f"KNYC/{GROWN}"} == {None}
    assert one_fit(made, date(2030, 3, 5)) == one_fit(brief, date(2030, 3, 5))


LATE = {**NYC, "data_until": "2030-03-07T18:00:00Z"}


def collided(root, out, at, event_first, escaped=False, extra=(), **other):
    """前五桶由目录页结算，第六桶只由推送帧给出；at 时另一类帧以同一个帧键到来。other 可改第二类帧的订阅或连接。"""
    start = climate_day(STATIONS["KNYC"], GROWN)[0]
    value = synthetic.final_f("KNYC", GROWN)
    last = synthetic.markets("KNYC", GROWN, 0)[5]
    won = settles_yes(last["strike_type"], *(None if last.get(k) is None else str(last[k]) for k in ("floor_strike", "cap_strike")), value)
    result = ("yes", "1.0000") if won else ("no", "0.0000")
    created = lambda t, **kw: pushed(t, 7, {"event_ticker": "SYNHIGHNY-30MAR30", "series_ticker": "SYNHIGHNY"}, "event_lifecycle", escaped, **kw)  # noqa: E731
    early = start + 40 * H
    frames = [created(early, **other), determined(at, 7, 5, *result, escaped)] if event_first else [determined(early, 7, 5, *result, escaped), created(at, **other)]
    return dataset.build(*grow(root, out, listed=(6, 6, 6), settled=(5, 5), gap=2000 * H, extra=[*frames, *extra], **LATE))


@pytest.mark.parametrize("offset", [-1, 0, 1])
@pytest.mark.parametrize("event_first", [False, True])
def test_a_result_frame_colliding_with_an_event_frame_teaches_nothing(root, tmp_path, event_first, offset):
    """两类帧同在一个频道。同一帧键给出两份内容时，结果帧也不能作证；冲突收到之前的拟合不变。"""
    at, day = climate_day(STATIONS["KNYC"], GROWN)[0] + 66 * H + offset, date(2030, 3, 5)
    made, same = (collided(root, tmp_path / str(e), at, event_first, e) for e in (False, True))
    assert outcome(made) == outcome(same)
    left_out = [{"group_id": f"KNYC/{GROWN}", "reason": "label_conflict"}]
    now, later = one_fit(made, day)[0], one_fit(made, date(2030, 3, 6))[0]
    assert now["contradictory"] == (left_out if offset < 0 else []) and later["contradictory"] == left_out
    assert now["labelled_days"] == (5 if offset >= 0 and not event_first else 4) and later["labelled_days"] == 5  # 其余站日照常
    (gap,) = made["coverage"]["gaps"]["training"]
    (row,) = [e for e in gap["evidence"] if e["reason"]]
    assert (gap["reason"], gap["samples"], len(gap["evidence"])) == ("label_conflict", 5, 6)
    assert (row["reason"], row["result"], row["available_at_ns"]) == ("conflict", None, at) and len({x["evidence"] for x in row["disputed"]}) == 2


@pytest.mark.parametrize("other", [{"sid": 2}, {"conn": "synthetic-2"}])
def test_the_same_number_on_another_subscription_is_not_a_collision(root, tmp_path, other):
    made = collided(root, tmp_path / "catalog", climate_day(STATIONS["KNYC"], GROWN)[0] + 50 * H, False, **other)
    assert made["coverage"]["gaps"]["training"] == [] and one_fit(made, date(2030, 3, 5))[0]["labelled_days"] == 5


def test_a_newer_page_restores_the_day_only_once_received(root, tmp_path):
    """冲突之后才生成的目录页能独立证明结果，从收到时起恢复，不回溯。"""
    start = climate_day(STATIONS["KNYC"], GROWN)[0]
    page_at = start + 70 * H
    rows = [r for s in synthetic.PLACES for r in synthetic._catalog(s)]
    final = next(json.loads(r["raw"])["markets"] for _, r in rows if r.get("path") == "/markets" and sources.event_ticker("SYNHIGHNY", GROWN) in r["raw"] and '"finalized"' in r["raw"])
    page = synthetic._page("/markets", {"markets": [{**m, "updated_time": synthetic._iso(page_at)} for m in final], "cursor": ""}, series_ticker="SYNHIGHNY")
    made = collided(root, tmp_path / "catalog", start + 50 * H, False, extra=[(page_at, page)])
    assert [len(one_fit(made, d)[0]["contradictory"]) for d in (date(2030, 3, 5), date(2030, 3, 6))] == [1, 0] and made["coverage"]["gaps"]["training"] == []


@pytest.mark.parametrize("third,listed,expected", [(21, 20, (1, 0)), (18, 18, (1, 0)), (17, 17, (0, 1))])
def test_a_fit_never_counts_a_decision_that_had_not_happened(root, tmp_path, third, listed, expected):
    """决策时刻可跨日重叠。前一日第三次决策不早于本日首次拟合时，不论数据截到何时都不进该次拟合的统计。"""
    start, tables = climate_day(STATIONS["KNYC"], GROWN)[0], {}
    for until in (19, 22, 60):
        for hours in ([-6, 6, third], [third, 6, -6]):
            text = datetime.fromtimestamp((start + until * H) // 10**9, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            made = dataset.build(*grow(root, tmp_path / f"{hours[0]}-{until}", listed=(0, 6, 6), times=(listed, listed), decision_hours=hours, data_until=text, first_day=SHORT["first_day"], last_day="2030-03-04"))
            tables[hours[0], until] = made
    early = lambda t, *stations: [r for r in t["coverage"]["training"] if r["station"] in stations and r["fit_ns"] < start + 19 * H]  # noqa: E731
    for t in tables.values():
        row = next(r for r in early(t, "KNYC") if r["day"] == "2030-03-03" and r["layer"] == "forward")
        assert row["fit_ns"] == start + 18 * H and (row["days_without_contract"], row["unlabelled_days"]) == expected
        key = lambda r: (r["station"], r["layer"], r["day"])  # noqa: E731
        assert sorted(early(t, "KNYC", "KMDW"), key=key) == sorted(early(tables[-6, 19], "KNYC", "KMDW"), key=key)
        mine = {k: v for k, v in scores(t, "KNYC", "KMDW").items() if v[2] < start + 19 * H and k in scores(tables[-6, 19], "KNYC", "KMDW")}
        assert mine == {k: v for k, v in scores(tables[-6, 19], "KNYC", "KMDW").items() if k in mine} and mine


# ---- 拟合时刻的边界 ----


def amended(root, out, at, **edit):
    """纽约一个已正常结算的站日，at 时收到一份更正。给出 tickers 时只改这些市场。"""
    event, only = sources.event_ticker("SYNHIGHNY", GROWN), edit.pop("only", None)
    rows = [r for s in synthetic.PLACES for r in synthetic._catalog(s)]
    final = next(json.loads(r["raw"])["markets"] for _, r in rows if r.get("path") == "/markets" and event in r["raw"] and '"finalized"' in r["raw"])
    page = [{**m, "updated_time": synthetic._iso(at), **edit} for i, m in enumerate(final) if only is None or i == only]
    synthetic._write(out, "catalog", [*rows, (at, synthetic._page("/markets", {"markets": page, "cursor": ""}, series_ticker="SYNHIGHNY"))])
    return rebuild_with(root / "weather", out, **SHORT)


def rebuild_with(weather, catalog, **changes):
    s = config.parse({**synthetic.config(), **changes})
    return dataset.build(s, load(weather, catalog, s))


def one_fit(tables, day, station="KNYC"):
    """某站日首个决策时的那次拟合：取舍统计、训练摘要与全部预测。证据编号含文件摘要，文件多一行就变，不比。"""
    fit = next(r for r in tables["coverage"]["training"] if (r["station"], r["layer"], r["day"]) == (station, "forward", str(day)))
    return fit, [{k: v for k, v in r.items() if k not in ("evidence", "request_sha256")} for r in tables["predictions"] if r["sample_id"].startswith(f"synthetic/{station}/{day}/") and r["sample_id"].endswith("/forward")]


@pytest.mark.parametrize("edit", [{"only": 0, "expiration_value": "-40"}, {}], ids=["conflicting", "consistent"])
@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_an_amendment_counts_only_when_received_before_the_fit(root, brief, tmp_path, edit, offset):
    """拟合前 1 纳秒收到的更正生效；恰在拟合时刻或之后收到的不改变本轮，下一轮才生效。"""
    day, event = date(2030, 3, 5), sources.event_ticker("SYNHIGHNY", GROWN)
    fit = climate_day(STATIONS["KNYC"], day)[0] - 6 * H
    if not edit:  # 换成同一分桶内的另一个度数，各桶结果不变
        won = next(b for b in synthetic.markets("KNYC", GROWN, 0) if b["ticker"] == next(m["ticker"] for m in label(brief, GROWN)["markets"] if m["result"] == "yes"))
        edit = {"expiration_value": str(next(v for v in (synthetic.final_f("KNYC", GROWN) + 1, synthetic.final_f("KNYC", GROWN) - 1) if won.get("floor_strike", -999) <= v <= won.get("cap_strike", 999)))}
    made, conflict = amended(root, tmp_path / "catalog", fit + offset, **edit), "only" in edit
    assert (one_fit(made, day) == one_fit(brief, day)) == (offset >= 0)
    after = one_fit(made, date(2030, 3, 6))
    assert after != one_fit(brief, date(2030, 3, 6))
    left_out = [{"group_id": f"KNYC/{GROWN}", "reason": "final_value_differs"}] if conflict else []
    assert after[0]["contradictory"] == left_out and one_fit(made, day)[0]["contradictory"] == (left_out if offset < 0 else [])
    assert event in json.dumps(made["labels"]) and one_fit(made, day, "KMDW") == one_fit(brief, day, "KMDW")


@cache
def everything():
    """全部合成气象记录。编码报文最费时，只生成一次；写出时会改动记录，各例用副本。"""
    return (*synthetic._batches(), *(r for s in synthetic.PLACES for r in (*synthetic._observations(s), *synthetic._climate(s))))


def weather(root, out, keep=lambda at, r: True, extra=(), edit=lambda at, r: (at, r), **changes):
    shutil.copytree(root / "weather/blobs", out / "blobs")  # 报文对象按内容命名，已有的不必逐份再写盘同步
    synthetic._write(out, "weather", [edit(at, dict(r)) for at, r in everything() if keep(at, r)] + list(extra))
    return rebuild_with(out, root / "catalog", **(changes or SHORT))


@pytest.mark.parametrize("offset", [-1, 0])
def test_a_revised_reading_counts_only_when_received_before_the_fit(root, brief, tmp_path, offset):
    day = date(2030, 3, 5)
    at, c = synthetic.readings("KNYC", GROWN)[15]
    made = weather(root, tmp_path / "weather", extra=[(climate_day(STATIONS["KNYC"], day)[0] - 6 * H + offset, synthetic._reading("KNYC", at, f"{float(c) + 4:.1f}"))])
    assert [scores(x, "KNYC")[f"synthetic/KNYC/{day}/+18h/forward", "empirical"] for x in (made, brief)].count(scores(brief, "KNYC")[f"synthetic/KNYC/{day}/+18h/forward", "empirical"]) == (2 if offset == 0 else 1)


def test_candidates_labels_and_learned_days_are_counted_apart(root, tmp_path):
    """有标签而全天缺特征的站日，以及候选窗口里超出模型窗口的站日，都不算学到。"""
    start, _ = climate_day(STATIONS["KNYC"], GROWN)
    gone = lambda at, r: not (r["kind"] in ("batch_plan", "external_object") and start - 44 * H <= at <= start + 19 * H)  # noqa: E731
    day, span = date(2030, 3, 7), {"last_day": "2030-03-07"}  # 须有满十个已结算的站日，从头算起
    made, whole = weather(root, tmp_path / "weather", keep=gone, **span), rebuild_with(root / "weather", root / "catalog", **span)
    blank = [d for d in (date(2030, 3, 1), GROWN) if all(r["missing"] for r in made["features"] if r["sample_id"].startswith(f"synthetic/KNYC/{d}/"))]
    assert blank == [date(2030, 3, 1), GROWN]  # 前一天也靠这些批次
    now, before = one_fit(made, day)[0], one_fit(whole, day)[0]
    assert now["labelled_days"] == before["labelled_days"] == 10 and before["learned_days"] == {"simple": 0, "empirical": 10, "rolling": 10, "nowcast": 10}
    assert now["learned_days"] == {"simple": 0, "empirical": 8, "rolling": 8, "nowcast": 8}
    for r in one_fit(whole, day)[1]:
        assert (r["used_days"] == 0 and r["used_errors"] == 0) if r["model"] == "simple" else (r["status"] != "predicted" or 0 < r["used_errors"] <= r["used_days"] <= 10)
    short = rebuild_with(root / "weather", root / "catalog", **span, params={**synthetic.config()["params"], "window_days": "6"})
    fit = one_fit(short, day)[0]
    assert (fit["candidate_days"], fit["labelled_days"], fit["unlabelled_days"], fit["learned_days"]["empirical"]) == (9, 8, 1, 5)


def test_an_unreadable_report_keeps_its_source_but_gives_no_number(root, brief, tmp_path):
    def cut(at, r):
        day = f"SUMMARY FOR MARCH {GROWN.day} 2030"
        return at, {**r, "raw": re.sub(r"(MAXIMUM +-?\d+)", r"\1.5", r["raw"])} if day in r.get("raw", "") else r

    row, before = (label(t, GROWN)["proxy"] for t in (weather(root, tmp_path / "weather", edit=cut), brief))
    assert [x["high_f"] for x in row["climate_reports"]] == [None, None] and [x["product_id"] for x in row["climate_reports"]] == [x["product_id"] for x in before["climate_reports"]]
    assert all(x["evidence"] for x in row["climate_reports"]) and row["final_minus_report"] is None and before["final_minus_report"] is not None
