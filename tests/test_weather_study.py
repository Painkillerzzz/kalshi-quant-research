"""由原始段文件重建站日样本，追溯到概率。全部为合成数据。"""

import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from kqr.catalog.rules import settles_yes
from kqr.core.canonical import sha256
from kqr.external.facts import STATIONS as SPOTS
from kqr.external.grib import point
from kqr.ingest.segments import SegmentReader, SegmentStore
from kqr.models.weather_high.day import STATIONS, climate_day
from kqr.models.weather_high.inputs import to_f
from kqr.weather import config, dataset, output, sources, story, synthetic
from kqr.weather.__main__ import main
from kqr.weather.climate import maximum

H, CASES = 3600 * 10**9, synthetic.CASES


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    out = tmp_path_factory.mktemp("weather") / "raw"
    synthetic.write(out)
    return out


def rebuild(root, approvals=None, **changes):
    s = config.parse({**synthetic.config(), **changes})
    src = sources.load(root / "weather", [root / "catalog"], s, synthetic.approvals() if approvals is None else approvals)
    return dataset.build(s, src)


@pytest.fixture(scope="module")
def built(root):
    return rebuild(root)


def find(built, table, day, hour=6, station="KNYC", layer="forward"):
    return next(r for r in built[table] if r["sample_id"] == f"synthetic/{station}/{day}/{hour:+03}h/{layer}")


def label(built, day, station="KNYC"):
    return next(r for r in built["labels"] if r["group_id"] == f"{station}/{day}")


def moments(x, skip=("decision_ns", "valid_ns", "climate_start_ns", "climate_end_ns", "civil_start_ns", "civil_end_ns")):
    """追溯记录中全部带证据的时刻。"""
    if isinstance(x, dict):
        return [t for k, v in x.items() if k not in skip for t in ([v] if k.endswith("_ns") and v is not None else moments(v, skip))]
    return [t for v in x for t in moments(v, skip)] if isinstance(x, list) else []


@pytest.mark.parametrize("station", ["KNYC", "KMDW"])
def test_a_station_day_is_traced_from_the_raw_batch_to_its_distribution(root, built, station):
    """从原始对象重新解码，与追溯记录逐项对上；证据编号须能在段文件中找到。"""
    t = find(built, "traces", date(2030, 3, 4), 12, station)
    records = {r["raw_ref"]: r for r in SegmentReader(root / "weather").records()}
    assert len(t["batch"]["inputs"]) == len(t["curve"]) == 49
    for item, v in zip(t["batch"]["inputs"], t["curve"], strict=True):
        assert records[item["evidence"]]["blob_sha256"] == item["blob_sha256"]
        data = (root / "weather" / "blobs" / item["blob_sha256"]).read_bytes()
        field, value, grid = point(data, *SPOTS[station])
        assert sha256(data) == item["blob_sha256"] and Decimal(v["raw"]) == value and v["f"] == to_f(str(value), "K")
        assert [Decimal(g) for g in v["grid_point"]] == list(grid) and field.reference_time_ns + field.forecast_ns == v["valid_ns"]
    left = [v["f"] for v in t["curve"] if v["remaining"]]
    assert t["remaining_high_f"] == pytest.approx(max(left), abs=0.5) and t["remaining_high_f"] >= max(left)
    b = t["batch"]
    assert b["initialized_at_ns"] < b["first_complete_ns"] <= b["usable_from_ns"] <= t["decision_ns"] and b["issued_at_ns"] is None
    assert b["first_complete_ns"] == max(i["received_at_ns"] for i in b["inputs"])
    seen = json.loads(records[t["observed"]["evidence"]]["raw"])["properties"]["temperature"]["value"]
    assert float(t["observed"]["high_c"]) == seen
    for p in t["predictions"]:
        assert p["status"] == "predicted" and sum(b["p"] for b in p["buckets"]) + p["p_between_buckets"] + p["p_abnormal"] == pytest.approx(1)
        assert sum(q for _, q in p["degrees_f"]) == pytest.approx(1) and p["fit_ns"] <= t["decision_ns"]
        for b in p["buckets"]:  # 逐度分布与分桶同源
            inside = sum(q for d, q in p["degrees_f"] if (b["low_f"] is None or d >= b["low_f"]) and (b["high_f"] is None or d <= b["high_f"]))
            assert b["p"] == pytest.approx(inside * (1 - p["p_between_buckets"] - p["p_abnormal"]), abs=1e-6)


def test_nothing_in_a_forward_trace_is_later_than_the_decision(built):
    for t in built["traces"]:
        if t["sample_id"].endswith("/forward"):
            assert all(x <= t["decision_ns"] for x in moments(t)), t["sample_id"]


def test_an_initialised_run_is_not_used_before_it_is_complete(built):
    t = find(built, "traces", CASES["unreadable_run"])
    assert t["batch"]["run_id"] == "2030030412"
    late = {r["run_id"]: r for r in t["not_readable"]}["2030030500"]
    assert late["initialized_at_ns"] < t["decision_ns"] and late["received_inputs"] < late["expected_inputs"] == 49
    assert find(built, "traces", CASES["unreadable_run"], 12)["batch"]["run_id"] == "2030030512"  # 恰在决策时刻收齐，算可用


def test_a_run_missing_one_hour_is_never_filled_from_another(built):
    runs = {t["batch"]["run_id"] for t in built["traces"] if t["batch"]}
    assert "2030030600" not in runs
    gap = next(b for b in built["coverage"]["gaps"]["batches"] if b["run_id"] == "2030030600")
    assert gap == {"run_id": "2030030600", "status": "incomplete", "missing": ["f017:TMP:2 m above ground"]}
    late = {r["run_id"]: r for r in find(built, "traces", CASES["missing_hour"])["not_readable"]}["2030030600"]
    assert (late["received_inputs"], late["expected_inputs"]) == (48, 49)


@pytest.mark.parametrize("until", ["2030-03-07T20:30:00Z", "2030-03-09T10:00:00Z"])
def test_later_records_change_no_earlier_row(root, built, until):
    """事后修订、晚到的批次、回补与结算，都不改变截止之前的样本、特征、预测与追溯。"""
    early = rebuild(root, data_until=until)
    for name in ("universe", "features", "predictions", "traces"):
        whole = {(r["sample_id"], r.get("model")): r for r in built[name]}
        rows = [r for r in early[name] if r["sample_id"].endswith("/forward")]
        assert rows and all(whole[r["sample_id"], r.get("model")] == r for r in rows), name


def test_a_revised_reading_is_used_only_after_it_arrives(built):
    day = CASES["revised_reading"]
    before = find(built, "traces", day, 18)["observed"]["lowest_possible_high_f"]
    assert label(built, day)["proxy"]["observed_lowest_high_f"] > before


def test_dst_moves_the_civil_day_but_not_the_climate_day(built):
    t, before = find(built, "traces", CASES["dst"])["day"], find(built, "traces", CASES["proxy_differs"])["day"]
    assert before["same"] and not t["same"]
    assert t["climate_end_ns"] - t["climate_start_ns"] == 24 * H and t["civil_end_ns"] - t["civil_start_ns"] == 23 * H
    assert t["climate_end_ns"] - t["civil_end_ns"] == H


def test_abnormal_payment_has_no_number(built):
    r = label(built, CASES["abnormal"])
    assert (r["kind"], r["final_f"], {m["result"] for m in r["markets"]}) == ("abnormal", None, {"scalar"})


def test_learned_abnormal_rate_uses_only_settled_days(built):
    rate = lambda d: next(p for p in find(built, "traces", date(2030, 3, d))["predictions"] if p["model"] == "rolling")["p_abnormal"]  # noqa: E731
    assert rate(10) > rate(4)


def test_the_exchange_value_wins_over_the_proxies(built):
    r = label(built, CASES["proxy_differs"])
    assert r["proxy"]["final_minus_observed"] == r["proxy"]["final_minus_report"] == 2
    won = next(m["ticker"] for m in r["markets"] if m["result"] == "yes")
    b = next(b for b in find(built, "traces", CASES["proxy_differs"])["predictions"][0]["buckets"] if b["ticker"] == won)
    assert (b["low_f"] is None or b["low_f"] <= r["final_f"]) and (b["high_f"] is None or r["final_f"] <= b["high_f"])


def test_backfilled_runs_stay_in_their_own_exploratory_layer(built):
    day = CASES["backfilled_run"]
    forward = find(built, "traces", day, 15)
    assert forward["batch"] is None and forward["missing"] == "run_too_old"
    t = find(built, "traces", day, 15, layer="v3_exploratory")
    assert t["batch"]["tier"] == "V3" and t["batch"]["first_complete_ns"] is None and t["batch"]["backfilled_at_ns"] > t["decision_ns"]
    assert t["batch"]["assumed_from_ns"] == t["batch"]["initialized_at_ns"] + 6 * H
    for r in built["predictions"]:
        assert r["exploratory"] == r["sample_id"].endswith("/v3_exploratory")
    assert all(s["tier"] == "V1" for r in built["features"] if r["sample_id"].endswith("/forward") for s in r["sources"])


def test_without_an_assumed_delay_there_is_no_exploratory_layer(root, built):
    only = rebuild(root, assumed_delay_s=None, last_day="2030-03-12")
    assert {r["layer"] for r in only["universe"]} == {"forward"}
    assert [r for r in built["predictions"] if r["sample_id"].endswith("/forward")] == only["predictions"]


def test_unapproved_rules_give_degrees_but_no_bucket(root):
    out = rebuild(root, tuple(replace(a, status="proposed") for a in synthetic.approvals()), last_day="2030-02-25")
    rows = [r for r in out["predictions"] if r["model"] == "simple"]
    assert rows and all(r["status"] == "degrees_only" and r["reason"] == "contract_needs_mapping" and not r["buckets"] for r in rows)
    assert all(sum(q for _, q in r["degrees_f"]) == pytest.approx(1) for r in rows)
    assert all(r["status"] == "abstained" for r in out["predictions"] if r["model"] != "simple")
    assert {r["missing"] for r in out["labels"]} == {"contract_needs_mapping"}


def test_every_expected_decision_stays_in_the_universe(root, built):
    """目录里没有的日子也占行并写明原因，不悄悄消失。"""
    assert len([r for r in built["universe"] if r["layer"] == "forward"]) == 2 * 17 * 5
    assert len(built["labels"]) == 34 and [r["group_id"] for r in built["labels"] if r["missing"]] == ["KNYC/2030-03-12", "KMDW/2030-03-12"]
    later = rebuild(root, first_day="2030-03-12", last_day="2030-03-13", data_until="2030-03-14T18:00:00Z")
    missing = [r for r in later["universe"] if r["day"] == "2030-03-13"]
    assert len(missing) >= 10 and {r["contract_problem"] for r in missing} == {"event_not_listed"}


def test_the_same_group_covers_every_bucket_of_a_station_day(built):
    rows = [r for r in built["universe"] if r["group_id"] == "KMDW/2030-03-04"]
    assert len(rows) == 5 and {len(r["markets"]) for r in rows} == {6} and len({r["event_ticker"] for r in rows}) == 1


# ---- 同一站日的市场逐次列出、逐次结算 ----

GROWN = date(2030, 3, 2)


def grow(root, out, listed=(2, 4, 6), settled=(2, 6), change=lambda n, m: m, early=lambda m: m, gap=30 * H, wait=0, extra=(), times=(8, 13), **changes):
    """纽约一个站日的市场分三次列出，在 +6h、+12h 两个决策之后各补一次；结算分两次公布，第二次晚 gap。early、change 分别改动第一次与第二次公布的结算，wait 推迟两次公布，extra 为另加的记录，times 为两次补列的时刻。"""
    start, _ = climate_day(STATIONS["KNYC"], GROWN)
    event = sources.event_ticker("SYNHIGHNY", GROWN)

    def rows():
        for station in synthetic.PLACES:
            for at, r in synthetic._catalog(station):
                found = json.loads(r["raw"]).get("markets") if r.get("path") == "/markets" else None
                if not found or found[0]["event_ticker"] != event:
                    yield at, r
                    continue
                page = lambda ms: synthetic._page("/markets", {"markets": ms, "cursor": ""}, series_ticker="SYNHIGHNY")  # noqa: E731
                if at < start:
                    for n, when in zip(listed, (at, *(start + h * H for h in times)), strict=True):
                        yield when, page(found[:n])
                else:
                    first, last = settled
                    yield at + wait, page([early(m) for m in found[:first]])
                    yield at + wait + gap, page([change(i, m) for i, m in enumerate(found[first:last])])

    synthetic._write(out, "catalog", [*rows(), *extra])
    s = config.parse({**synthetic.config(), **changes})
    return s, sources.load(root / "weather", [out], s, synthetic.approvals())


def lessons(s, src, after):
    """此后第几日首个决策拟合时，从该站日学到的各样本的决策时刻与市场数。"""
    start, _ = climate_day(STATIONS["KNYC"], GROWN)
    past = [x for x in dataset.collect(s, src) if x.layer == "forward" and x.place.station == "KNYC" and x.day == GROWN]
    found = dataset._examples(s, src, past, start + after * 24 * H - 6 * H)
    assert all(sorted(x.request.tickers) == sorted(y.ticker for y in x.labels) for x in found)
    return [((x.request.decision_time_ns - start) // H, len(x.labels)) for x in found]


def scores(tables, *stations):
    """与证据编号无关的预测内容。"""
    names = ("status", "reason", "fit_ns", "training_samples", "buckets", "p_abnormal", "degrees_f")
    return {(r["sample_id"], r["model"]): [r[n] for n in names] for r in tables["predictions"] if r["sample_id"].split("/")[1] in stations}


def test_markets_added_during_the_day_are_paired_with_the_labels_of_their_own_request(root, built, tmp_path):
    """首次决策看到两个市场，其后四个、六个。全部结算后，各样本都按自己当时的市场取标签。"""
    s, src = grow(root, tmp_path / "catalog", settled=(6, 6))
    assert lessons(s, src, 2) == [(-6, 2), (6, 2), (12, 4), (15, 6), (18, 6)]
    made = dataset.build(s, src)
    sizes = [len(find(made, "universe", GROWN, h)["markets"]) for h in (-6, 6, 12, 15, 18)]
    assert sizes == [2, 2, 4, 6, 6] and len(made["universe"]) == len(built["universe"])
    early = [r for r in made["predictions"] if r["sample_id"].startswith(f"synthetic/KNYC/{GROWN}/+06h")]
    assert {r["reason"] for r in early} == {"buckets_not_a_partition"}
    assert scores(made, "KMDW") == scores(built, "KMDW")
    later = {k: v for k, v in scores(made, "KNYC").items() if str(GROWN) not in k[0]}
    assert later == {k: v for k, v in scores(built, "KNYC").items() if str(GROWN) not in k[0]}


def test_a_partly_settled_day_teaches_only_what_is_proven(root, tmp_path):
    """第二批结算公布前，只有看到头两个市场的样本有完整标签；公布后其余样本补上。"""
    s, src = grow(root, tmp_path / "catalog")
    assert lessons(s, src, 2) == [(-6, 2), (6, 2)]
    assert lessons(s, src, 3) == [(-6, 2), (6, 2), (12, 4), (15, 6), (18, 6)]
    c = dataset.build(s, src)["coverage"]
    assert c["gaps"]["training"] == []
    fits = {r["day"]: r for r in c["training"] if (r["station"], r["layer"]) == ("KNYC", "forward")}
    counts = lambda day: [fits[day][k] for k in ("candidate_days", "labelled_days", "partly_labelled_days", "unlabelled_days", "days_without_contract")]  # noqa: E731
    assert counts("2030-03-04") == [6 + 2, 6, 1, 1, 0] and counts("2030-03-05") == [9, 8, 0, 1, 0]  # 前一日总是尚未结算
    assert all(r["candidate_days"] == r["labelled_days"] + r["partly_labelled_days"] + r["unlabelled_days"] + r["days_without_contract"] + len(r["contradictory"]) for r in c["training"])


def test_markets_missing_at_a_decision_stay_in_the_denominator(root, built, tmp_path):
    """早时刻少看到的市场计入应有数；样本行只写当时所见，不被后来的目录改写。"""
    s, src = grow(root, tmp_path / "catalog", settled=(6, 6))
    made = dataset.build(s, src)
    row = lambda tables, station: next(r for r in tables["coverage"]["markets"] if (r["layer"], r["station"]) == ("forward", station))  # noqa: E731
    now, before = row(made, "KNYC"), row(built, "KNYC")
    assert before["fully_listed"] == before["decisions"] == 85 and before["markets_expected"] == before["markets_listed"] == 85 * 6
    assert (now["decisions"], now["partly_listed"], now["markets_expected"], now["markets_listed"]) == (85, 3, 85 * 6, 85 * 6 - 4 - 4 - 2)
    assert before["markets_predicted"] - now["markets_predicted"] == 3 * 6 and row(made, "KMDW") == row(built, "KMDW")
    gaps = made["coverage"]["gaps"]["markets"]
    assert [(g["sample_id"].split("/")[3], g["listed"], g["expected"], len(g["listed_later"])) for g in gaps] == [("-06h", 2, 6, 4), ("+06h", 2, 6, 4), ("+12h", 4, 6, 2)]
    assert [find(made, "universe", GROWN, h)["markets_listed"] for h in (-6, 6, 12, 15)] == [2, 2, 4, 6]


def test_markets_listed_later_change_no_earlier_row(root, tmp_path):
    s, src = grow(root, tmp_path / "catalog")
    whole = dataset.build(s, src)
    for hour in (7, 12 + 24, 60):
        until = datetime.fromtimestamp((climate_day(STATIONS["KNYC"], GROWN)[0] + hour * H) // 10**9, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        cut = config.parse({**synthetic.config(), "data_until": until})
        part = dataset.build(cut, sources.load(root / "weather", [tmp_path / "catalog"], cut, synthetic.approvals()))
        for name in ("universe", "features", "predictions", "traces"):
            every = {(r["sample_id"], r.get("model")): r for r in whole[name]}
            rows = [r for r in part[name] if r["sample_id"].endswith("/forward")]
            assert rows and all(every[r["sample_id"], r.get("model")] == r for r in rows), (hour, name)


@pytest.mark.parametrize("change,reason", [
    (lambda i, m: {**m, "result": "scalar", "settlement_value_dollars": "0.5000", "expiration_value": ""}, "abnormal_differs"),
    (lambda i, m: {**m, "expiration_value": "-40"}, "final_value_differs"),
])  # fmt: skip
def test_a_day_whose_settlements_contradict_is_left_out_of_training(root, tmp_path, change, reason):
    """两批结算互相矛盾时整个站日不用于训练，仍留在样本全集，并列出原因。"""
    s, src = grow(root, tmp_path / "catalog", change=change)
    assert lessons(s, src, 2) == [(-6, 2), (6, 2)] and lessons(s, src, 3) == []
    made = dataset.build(s, src)
    (gap,) = made["coverage"]["gaps"]["training"]
    assert (gap["group_id"], gap["reason"], gap["samples"]) == (f"KNYC/{GROWN}", reason, 5)
    assert len(gap["evidence"]) == 6 and all(e["evidence"] and e["available_at_ns"] for e in gap["evidence"]) and len({(e["result"] == "scalar", e["final_value"]) for e in gap["evidence"]}) == 2
    assert label(made, GROWN)["training_excluded"] == reason and label(made, date(2030, 3, 12))["training_excluded"] is None and label(made, date(2030, 3, 12))["missing"] == "label_incomplete"
    later = next(r for r in made["coverage"]["training"] if (r["station"], r["layer"], r["day"]) == ("KNYC", "forward", "2030-03-06"))
    assert later["contradictory"] == [{"group_id": f"KNYC/{GROWN}", "reason": reason}]
    assert len([r for r in made["universe"] if r["group_id"] == f"KNYC/{GROWN}" and r["layer"] == "forward"]) == 5


def wrong_winner(place):
    """第二批结算中第 place 个本不应获胜的市场改为 YES，赔付同步改成 1 美元，最终值不动。"""
    seen = []

    def change(i, m):
        if m["result"] == "no":
            seen.append(i)
            if len(seen) == place + 1:
                return {**m, "result": "yes", "settlement_value_dollars": "1.0000"}
        return m

    return change


@pytest.mark.parametrize("settled", [(2, 6), (2, 5)], ids=["all_settled", "one_still_missing"])
@pytest.mark.parametrize("place", [0, 1])
def test_buckets_that_contradict_their_common_final_value_leave_the_day_out(root, built, tmp_path, settled, place):
    """每个市场的结果与赔付自洽，最终值也只有一种，但多出一个 YES。头两个市场的子集不得再用于训练，哪怕还有市场没有结果。"""
    s, src = grow(root, tmp_path / "catalog", settled=settled, change=wrong_winner(place))
    assert lessons(s, src, 2) == [(-6, 2), (6, 2)] and lessons(s, src, 3) == []
    made = dataset.build(s, src)
    (gap,) = made["coverage"]["gaps"]["training"]
    assert (gap["group_id"], gap["reason"], gap["samples"]) == (f"KNYC/{GROWN}", "label_inconsistent", 5)
    assert len(gap["evidence"]) == settled[1] and len({e["final_value"] for e in gap["evidence"]}) == 1 and all(e["reason"] is None and e["evidence"] for e in gap["evidence"])
    assert label(made, GROWN)["training_excluded"] == "label_inconsistent" and label(made, GROWN)["missing"]
    left_out = {r["day"]: r["contradictory"] for r in made["coverage"]["training"] if (r["station"], r["layer"]) == ("KNYC", "forward")}
    assert left_out["2030-03-04"] == [] and left_out["2030-03-05"] == left_out["2030-03-06"] == [{"group_id": f"KNYC/{GROWN}", "reason": "label_inconsistent"}]
    assert len([r for r in made["universe"] if r["group_id"] == f"KNYC/{GROWN}" and r["layer"] == "forward"]) == 5 and scores(made, "KMDW") == scores(built, "KMDW")


def test_a_scalar_result_taints_the_earlier_subset_before_every_market_is_settled(root, tmp_path):
    """晚列的市场只公布了一个异常支付、其余仍无结果时，正常结算的子集已不可信。"""
    s, src = grow(root, tmp_path / "catalog", settled=(2, 3), change=lambda i, m: {**m, "result": "scalar", "settlement_value_dollars": "0.5000", "expiration_value": ""})
    assert lessons(s, src, 2) == [(-6, 2), (6, 2)] and lessons(s, src, 3) == []


SCALAR = {"result": "scalar", "settlement_value_dollars": "0.5000", "expiration_value": ""}


@pytest.mark.parametrize("offset", [-1, 0, 1])
@pytest.mark.parametrize("scalar_first", [False, True])
def test_normal_and_scalar_results_on_one_day_are_a_contradiction(root, built, tmp_path, scalar_first, offset):
    """六个市场从一开始就列齐，没有哪次决策只见到正常结算的市场。两批一正常一异常，按哪种次序到达都不得当作异常站日来学。"""
    day = date(2030, 3, 5)  # 首个决策在 GROWN 起始后 66 小时，第一批结算在 33 小时
    edits = {"early": lambda m: {**m, **SCALAR}} if scalar_first else {"change": lambda i, m: {**m, **SCALAR}}
    made = dataset.build(*grow(root, tmp_path / "mixed", listed=(6, 6, 6), gap=33 * H + offset, **edits))
    never = dataset.build(*grow(root, tmp_path / "never", listed=(6, 6, 6), gap=2000 * H, **edits))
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
    assert len([r for r in made["universe"] if r["group_id"] == f"KNYC/{GROWN}" and r["layer"] == "forward"]) == 5 and scores(made, "KMDW") == scores(built, "KMDW")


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


SHORT = {"last_day": "2030-03-06"}


@pytest.mark.parametrize("offset", [-1, 0, 1])
@pytest.mark.parametrize("frame_first", [False, True])
def test_an_escaped_frame_counts_exactly_like_a_plain_one(root, tmp_path, frame_first, offset):
    """两桶由目录页正常结算，第三桶只由推送帧得知异常支付。后到的一方落在拟合时刻前后，帧的写法不得影响任何结论。"""
    start, day = climate_day(STATIONS["KNYC"], GROWN)[0], date(2030, 3, 5)
    early, late = start + 33 * H, start + 66 * H + offset
    made = []
    for escaped in (False, True):
        frame = determined(early if frame_first else late, 7, 2, "scalar", "0.5000", escaped)
        made.append(dataset.build(*grow(root, tmp_path / f"catalog-{escaped}", wait=late - early if frame_first else 0, gap=2000 * H, extra=[frame], **SHORT)))
    assert outcome(made[0]) == outcome(made[1])
    left_out = [{"group_id": f"KNYC/{GROWN}", "reason": "abnormal_differs"}]
    assert [one_fit(made[1], d)[0]["contradictory"] for d in (day, date(2030, 3, 6))] == [left_out if offset < 0 else [], left_out]
    (gap,) = made[1]["coverage"]["gaps"]["training"]
    assert (gap["reason"], gap["samples"], len(gap["evidence"])) == ("abnormal_differs", 5, 3) and all(e["evidence"] for e in gap["evidence"])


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
def test_a_series_proven_only_by_an_event_frame_is_read(root, built, tmp_path, escaped):
    """事件所属系列也可能只由推送帧给出，不能在读入时丢掉。"""
    event, rows = sources.event_ticker("SYNHIGHNY", GROWN), []
    for at, r in (x for s in synthetic.PLACES for x in synthetic._catalog(s)):
        alone = r.get("path") == "/events" and event in r["raw"]
        rows.append(pushed(at, 1, {"event_ticker": event, "series_ticker": "SYNHIGHNY"}, "event_lifecycle", escaped) if alone else (at, r))
    synthetic._write(tmp_path / "catalog", "catalog", rows)
    made = rebuild_with(root / "weather", tmp_path / "catalog", **SHORT)
    assert {r["contract_problem"] for r in made["universe"] if r["group_id"] == f"KNYC/{GROWN}"} == {None}
    assert one_fit(made, date(2030, 3, 5)) == one_fit(built, date(2030, 3, 5))


LATE = {"last_day": "2030-03-06", "data_until": "2030-03-07T18:00:00Z"}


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
    assert now["labelled_days"] == (8 if offset >= 0 and not event_first else 7) and later["labelled_days"] == 8  # 其余站日照常
    (gap,) = made["coverage"]["gaps"]["training"]
    (row,) = [e for e in gap["evidence"] if e["reason"]]
    assert (gap["reason"], gap["samples"], len(gap["evidence"])) == ("label_conflict", 5, 6)
    assert (row["reason"], row["result"], row["available_at_ns"]) == ("conflict", None, at) and len(set(row["disputed"])) == 2


@pytest.mark.parametrize("other", [{"sid": 2}, {"conn": "synthetic-2"}])
def test_the_same_number_on_another_subscription_is_not_a_collision(root, tmp_path, other):
    made = collided(root, tmp_path / "catalog", climate_day(STATIONS["KNYC"], GROWN)[0] + 50 * H, False, **other)
    assert made["coverage"]["gaps"]["training"] == [] and one_fit(made, date(2030, 3, 5))[0]["labelled_days"] == 8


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
    for hours in ([-6, 6, third], [third, 6, -6]):
        for until in (19, 22, 60):
            text = datetime.fromtimestamp((start + until * H) // 10**9, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            made = dataset.build(*grow(root, tmp_path / f"{hours[0]}-{until}", listed=(0, 6, 6), times=(listed, listed), decision_hours=hours, data_until=text, last_day="2030-03-04"))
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
    return rebuild_with(root / "weather", out)


def rebuild_with(weather, catalog, **changes):
    s = config.parse({**synthetic.config(), **changes})
    return dataset.build(s, sources.load(weather, [catalog], s, synthetic.approvals()))


def one_fit(tables, day, station="KNYC"):
    """某站日首个决策时的那次拟合：取舍统计、训练摘要与全部预测。证据编号含文件摘要，文件多一行就变，不比。"""
    fit = next(r for r in tables["coverage"]["training"] if (r["station"], r["layer"], r["day"]) == (station, "forward", str(day)))
    return fit, [{k: v for k, v in r.items() if k not in ("evidence", "request_sha256")} for r in tables["predictions"] if r["sample_id"].startswith(f"synthetic/{station}/{day}/") and r["sample_id"].endswith("/forward")]


@pytest.mark.parametrize("edit", [{"only": 0, "expiration_value": "-40"}, {}], ids=["conflicting", "consistent"])
@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_an_amendment_counts_only_when_received_before_the_fit(root, built, tmp_path, edit, offset):
    """拟合前 1 纳秒收到的更正生效；恰在拟合时刻或之后收到的不改变本轮，下一轮才生效。"""
    day, event = date(2030, 3, 5), sources.event_ticker("SYNHIGHNY", GROWN)
    fit = climate_day(STATIONS["KNYC"], day)[0] - 6 * H
    if not edit:  # 换成同一分桶内的另一个度数，各桶结果不变
        won = next(b for b in synthetic.markets("KNYC", GROWN, 0) if b["ticker"] == next(m["ticker"] for m in label(built, GROWN)["markets"] if m["result"] == "yes"))
        edit = {"expiration_value": str(next(v for v in (synthetic.final_f("KNYC", GROWN) + 1, synthetic.final_f("KNYC", GROWN) - 1) if won.get("floor_strike", -999) <= v <= won.get("cap_strike", 999)))}
    made, conflict = amended(root, tmp_path / "catalog", fit + offset, **edit), "only" in edit
    assert (one_fit(made, day) == one_fit(built, day)) == (offset >= 0)
    after = one_fit(made, date(2030, 3, 6))
    assert after != one_fit(built, date(2030, 3, 6))
    left_out = [{"group_id": f"KNYC/{GROWN}", "reason": "final_value_differs"}] if conflict else []
    assert after[0]["contradictory"] == left_out and one_fit(made, day)[0]["contradictory"] == (left_out if offset < 0 else [])
    assert event in json.dumps(made["labels"]) and one_fit(made, day, "KMDW") == one_fit(built, day, "KMDW")


def weather(root, out, keep=lambda at, r: True, extra=(), edit=lambda at, r: (at, r)):
    synthetic._write(out, "weather", [edit(*x) for x in (*synthetic._batches(), *(r for s in synthetic.PLACES for r in (*synthetic._observations(s), *synthetic._climate(s)))) if keep(*x)] + list(extra))
    return rebuild_with(out, root / "catalog")


@pytest.mark.parametrize("offset", [-1, 0])
def test_a_revised_reading_counts_only_when_received_before_the_fit(root, built, tmp_path, offset):
    day = date(2030, 3, 5)
    at, c = synthetic.readings("KNYC", GROWN)[15]
    made = weather(root, tmp_path / "weather", extra=[(climate_day(STATIONS["KNYC"], day)[0] - 6 * H + offset, synthetic._reading("KNYC", at, f"{float(c) + 4:.1f}"))])
    assert [scores(x, "KNYC")[f"synthetic/KNYC/{day}/+18h/forward", "empirical"] for x in (made, built)].count(scores(built, "KNYC")[f"synthetic/KNYC/{day}/+18h/forward", "empirical"]) == (2 if offset == 0 else 1)


def test_candidates_labels_and_learned_days_are_counted_apart(root, built, tmp_path):
    """有标签而全天缺特征的站日，以及候选窗口里超出模型窗口的站日，都不算学到。"""
    start, _ = climate_day(STATIONS["KNYC"], GROWN)
    gone = lambda at, r: not (r["kind"] in ("batch_plan", "external_object") and start - 44 * H <= at <= start + 19 * H)  # noqa: E731
    made = weather(root, tmp_path / "weather", keep=gone)
    blank = [d for d in (date(2030, 3, 1), GROWN) if all(r["missing"] for r in made["features"] if r["sample_id"].startswith(f"synthetic/KNYC/{d}/"))]
    assert blank == [date(2030, 3, 1), GROWN]  # 前一天也靠这些批次
    day = date(2030, 3, 7)
    now, before = one_fit(made, day)[0], one_fit(built, day)[0]
    assert now["labelled_days"] == before["labelled_days"] == 10 and before["learned_days"] == {"simple": 0, "empirical": 10, "rolling": 10, "nowcast": 10}
    assert now["learned_days"] == {"simple": 0, "empirical": 8, "rolling": 8, "nowcast": 8}
    for r in one_fit(built, day)[1]:
        assert (r["used_days"] == 0 and r["used_errors"] == 0) if r["model"] == "simple" else (r["status"] != "predicted" or 0 < r["used_errors"] <= r["used_days"] <= 10)
    short = rebuild_with(root / "weather", root / "catalog", params={**synthetic.config()["params"], "window_days": "6"})
    fit = one_fit(short, day)[0]
    assert (fit["candidate_days"], fit["labelled_days"], fit["unlabelled_days"], fit["learned_days"]["empirical"]) == (9, 8, 1, 5)


# ---- 命令 ----


def test_the_code_digest_covers_every_module_the_command_loads():
    code = "import sys, kqr.weather.__main__, kqr.weather.output as o; print(*[m.__file__ for n, m in sys.modules.items() if n.startswith('kqr') and getattr(m, '__file__', None)], sep='\\n')"
    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}).stdout.split()
    packages = {p for p in loaded if p.endswith("__init__.py") and not Path(p).read_text().strip()}  # 空的包文件不影响结果
    assert set(loaded) - packages <= {str(p) for p in output.sources()}


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    base = tmp_path_factory.mktemp("cli")
    assert main(["synthetic", "--out", str(base / "raw")]) == 0
    assert build(base, "a") == 0
    return base


def build(base, name, study=None, raw="raw"):
    path = base / f"{name}.json"
    path.write_text(json.dumps(study or synthetic.config()))
    return main(["build", "--weather-dir", str(base / raw / "weather"), "--catalog-dir", str(base / raw / "catalog"), "--config", str(path), "--out", str(base / name)])


def content(path):
    return {str(p.relative_to(path)): p.read_bytes() for p in path.rglob("*") if p.is_file()}


def test_rebuilding_gives_the_same_bytes_and_later_records_leave_the_tables_alone(made):
    assert build(made, "b") == 0 and content(made / "a") == content(made / "b")
    shutil.copytree(made / "raw", made / "grown")
    with SegmentStore(made / "grown" / "weather", environment="synthetic") as s:
        s.append({"kind": "schedule_event", "source": "weather", "job": "x", "event": "failed", "reason": "", "received_at_ns": climate_day(STATIONS["KNYC"], date(2030, 4, 1))[0]})
    assert build(made, "c", raw="grown") == 0
    a, c = (json.loads((made / x / "manifest.json").read_text()) for x in "ac")
    assert a["tables"] == c["tables"] and a["inputs"] != c["inputs"] and a["code_sha256"] == c["code_sha256"]


def test_labels_are_kept_apart_and_tampering_is_noticed(made, tmp_path):
    shutil.copytree(made / "a", tmp_path / "d")
    data = output.Dataset(tmp_path / "d")
    with pytest.raises(sources.InputRejected):
        data.table("labels")
    assert len(data.labels()) == 34 and not {"final_value", "result", "final_f"} & {k for t in ("universe", "features", "predictions", "traces") for r in data.table(t) for k in r}
    (tmp_path / "d" / "features.jsonl").write_text("")
    with pytest.raises(sources.InputRejected):
        data.table("features")


def test_trace_command_prints_every_step(made, capsys):
    assert main(["trace", "--dataset", str(made / "a"), "--sample", f"synthetic/KNYC/{CASES['dst']}/+12h/forward"]) == 0
    text = capsys.readouterr().out
    for part in ("初始化", "首次收齐", "两者不同", "预报曲线", "剩余时段预报最高", "桶间空隙", "异常支付", "拟合时刻"):
        assert part in text
    assert main(["trace", "--dataset", str(made / "a"), "--sample", "nope"]) == 2


def test_trace_of_an_abstention_says_why(built):
    i = next(i for i, t in enumerate(built["traces"]) if t["missing"] == "run_too_old")
    assert "没有可用批次。原因: run_too_old" in story.render(built["universe"][i], built["traces"][i])


def test_bad_input_leaves_no_output(made, tmp_path, capsys):
    assert build(made, "a") == 2  # 已存在
    assert build(made, "d", {**synthetic.config(), "environment": "demo"}) == 2
    assert build(made, "e", {**synthetic.config(), "typo": 1}) == 2
    shutil.copytree(made / "raw", made / "broken")
    blob = next((made / "broken" / "weather" / "blobs").iterdir())
    blob.chmod(0o600)
    blob.write_bytes(b"x")
    assert build(made, "f", raw="broken") == 2
    assert not [x for x in "def" if (made / x).exists()] and not list(made.glob(".*.tmp"))
    assert "输入不合格" in capsys.readouterr().err


def test_an_empty_result_is_reported_as_insufficient_evidence(made):
    study = {**synthetic.config(), "first_day": "2030-03-20", "last_day": "2030-03-20", "data_until": "2030-03-22T00:00:00Z"}
    assert build(made, "empty", study) == 3
    assert json.loads((made / "empty" / "manifest.json").read_text())["data_state"]["usable_for_prediction"] == {"forward": 0}


def test_real_output_never_lands_in_a_git_tree_or_a_data_directory(tmp_path):
    (tmp_path / ".git").mkdir()
    with pytest.raises(sources.InputRejected):
        output.target(tmp_path / "x", "prod", [])
    assert output.target(tmp_path / "x", "synthetic", [])
    with pytest.raises(sources.InputRejected):
        output.target(tmp_path / "x", "synthetic", [tmp_path])


@pytest.mark.parametrize("change", [{"decision_hours": []}, {"decision_hours": [6, 6]}, {"stations": []}, {"models": ["other"]}, {"assumed_delay_s": -1}, {"first_day": "2031-01-01"}, {"schema_version": "x"}])
def test_bad_configuration_is_refused(change):
    with pytest.raises(ValueError):
        config.parse({**synthetic.config(), **change})


def test_the_example_matches_the_nearest_grid_points():
    """0.25° 网格上离两站最近的格点。"""
    s = config.parse(json.loads((Path(__file__).parents[1] / "examples" / "weather-study.json").read_text()))
    for p in s.places:
        lat, lon = SPOTS[p.station]
        assert abs(Decimal(p.grid_point[0]) - lat) <= Decimal("0.125") and abs(Decimal(p.grid_point[1]) - (lon + 360)) <= Decimal("0.125")


@pytest.mark.parametrize(("edit", "expected"), [
    (lambda t: t, (date(2030, 1, 5), True, 41)),
    (lambda t: t.replace("YESTERDAY", "TODAY"), (date(2030, 1, 5), False, 41)),
    (lambda t: t.replace("41", "-41"), (date(2030, 1, 5), True, -41)),
    (lambda t: t.replace("41", "41   1:51 PM  60    1932  39"), (date(2030, 1, 5), True, 41)),
    *((lambda t, v=v: t.replace("41", v), (date(2030, 1, 5), True, None)) for v in ("MM", "41.5", "-41.5", "41/42", "٤١")),
    (lambda t: t.replace("         41", ""), (date(2030, 1, 5), None, None)),
    (lambda t: t + t[t.index("TEMPERATURE"):], (date(2030, 1, 5), None, None)),
    (lambda t: t + t, None),
    (lambda t: t.replace("JANUARY 5", "JANUARY 35"), None),
])  # fmt: skip
def test_climate_report_maximum(edit, expected):
    text = "...THE CLIMATE SUMMARY FOR JANUARY 5 2030...\n\nTEMPERATURE (F)\n YESTERDAY\n  MAXIMUM         41\n"
    assert maximum(edit(text)) == expected


def test_an_unreadable_report_keeps_its_source_but_gives_no_number(root, built, tmp_path):
    def cut(at, r):
        day = f"SUMMARY FOR MARCH {GROWN.day} 2030"
        return at, {**r, "raw": re.sub(r"(MAXIMUM +-?\d+)", r"\1.5", r["raw"])} if day in r.get("raw", "") else r

    row, before = (label(t, GROWN)["proxy"] for t in (weather(root, tmp_path / "weather", edit=cut), built))
    assert [x["high_f"] for x in row["climate_reports"]] == [None, None] and [x["product_id"] for x in row["climate_reports"]] == [x["product_id"] for x in before["climate_reports"]]
    assert all(x["evidence"] for x in row["climate_reports"]) and row["final_minus_report"] is None and before["final_minus_report"] is not None


def test_a_build_before_the_cutoff_is_refused(tmp_path, root, capsys):
    """截止之前记录还在到达，同一配置前后两次会不同。"""
    raw = {**synthetic.config(), "environment": "prod", "data_until": "2999-01-01T00:00:00Z"}
    (tmp_path / "study.json").write_text(json.dumps(raw))
    args = ["build", "--weather-dir", str(root / "weather"), "--catalog-dir", str(root / "catalog"), "--config", str(tmp_path / "study.json"), "--out", str(tmp_path / "out")]
    assert main(args) == 2 and "data_until" in capsys.readouterr().err and not (tmp_path / "out").exists()


def test_inputs_say_whether_they_reach_past_the_cutoff(root):
    for until, reached in (("2030-03-05T00:00:00Z", True), (synthetic.config()["data_until"], False)):
        s = config.parse({**synthetic.config(), "data_until": until})
        assert {i["past_cutoff"] for i in sources.load(root / "weather", [root / "catalog"], s, ()).inputs} == {reached}


def test_a_decision_at_the_cutoff_is_not_part_of_the_universe(root):
    """恰在决策时刻收到的记录算可见，但截止时刻的记录不读，因此不能列入。"""
    at = next(r for r in rebuild(root)["universe"] if r["sample_id"] == "synthetic/KNYC/2030-03-05/+06h/forward")["decision_ns"]
    ids = lambda ns: {r["sample_id"] for r in rebuild(root, data_until=datetime.fromtimestamp(ns // 10**9, UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))["universe"]}  # noqa: E731
    assert "synthetic/KNYC/2030-03-05/+06h/forward" not in ids(at) and "synthetic/KNYC/2030-03-05/+06h/forward" in ids(at + 10**9)
