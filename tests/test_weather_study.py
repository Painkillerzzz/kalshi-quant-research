"""由原始段文件重建站日样本，追溯到概率。全部为合成数据。"""

import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest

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


_parts = {}


def load(weather, catalog, s):
    """同一气象目录、同样的读取范围只读一次，各例另配自己的合约目录。表建成后只读，由 test_cases_sharing_one_weather_part_are_as_if_loaded_alone 核对。"""
    key = weather, sources.scope(s)
    if key not in _parts:
        while len(_parts) >= 3:  # 只留最近三份
            del _parts[next(iter(_parts))]
        _parts[key] = sources.load_weather(weather, s)
    return sources.with_catalog(_parts[key], [catalog], s, synthetic.approvals())


def rebuild(root, approvals=None, **changes):
    s = config.parse({**synthetic.config(), **changes})
    src = sources.load(root / "weather", [root / "catalog"], s, synthetic.approvals() if approvals is None else approvals)
    return dataset.build(s, src)


@pytest.fixture(scope="module")
def built(root):
    return rebuild(root)


SHORT = {"first_day": "2030-02-27", "last_day": "2030-03-06"}  # 逐次列出、逐次结算的用例只看 3 月 2 日前后，不必每例都重算十七天


@pytest.fixture(scope="module")
def brief(root):
    return rebuild(root, **SHORT)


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
    assert len(built["labels"]) == 34 and [(r["group_id"], r["missing"], r["training_excluded"]) for r in built["labels"] if r["missing"]] == [(f"{s}/2030-03-12", "label_incomplete", None) for s in ("KNYC", "KMDW")]
    later = rebuild(root, first_day="2030-03-12", last_day="2030-03-13", data_until="2030-03-14T18:00:00Z")
    missing = [r for r in later["universe"] if r["day"] == "2030-03-13"]
    assert len(missing) >= 10 and {r["contract_problem"] for r in missing} == {"event_not_listed"}


def test_the_same_group_covers_every_bucket_of_a_station_day(built):
    rows = [r for r in built["universe"] if r["group_id"] == "KMDW/2030-03-04"]
    assert len(rows) == 5 and {len(r["markets"]) for r in rows} == {6} and len({r["event_ticker"] for r in rows}) == 1


# ---- 同一站日的市场逐次列出、逐次结算 ----

GROWN = date(2030, 3, 2)


def grow(root, out, listed=(2, 4, 6), settled=(2, 6), change=lambda n, m: m, early=lambda m: m, gap=30 * H, wait=0, extra=(), times=(8, 13), **changes):
    """纽约一个站日的市场分三次列出，在 +6h、+12h 两个决策之后各补一次；结算分两次公布，第二次晚 gap。early、change 分别改动第一次与第二次公布的结算，wait 推迟两次公布，extra 为另加的记录，times 为两次补列的时刻。配置起止日之外的市场不写。"""
    start, _ = climate_day(STATIONS["KNYC"], GROWN)
    event = sources.event_ticker("SYNHIGHNY", GROWN)
    s = config.parse({**synthetic.config(), **changes})
    wanted = {sources.event_ticker(p.series, day) for p in s.places for day in s.days}

    def rows():
        for station in (p.station for p in s.places):
            for at, r in synthetic._catalog(station):
                found = json.loads(r["raw"]).get("markets") if r.get("path") == "/markets" else None
                if found and found[0]["event_ticker"] not in wanted:
                    continue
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
    return s, load(root / "weather", out, s)


def lessons(s, src, after):
    """此后第几日首个决策拟合时，从该站日学到的各样本的决策时刻与市场数。"""
    start, _ = climate_day(STATIONS["KNYC"], GROWN)
    past = [x for x in dataset.collect(s, src) if x.layer == "forward" and x.place.station == "KNYC" and x.day == GROWN]
    found, _ = dataset.teach(s, src, past, start + after * 24 * H - 6 * H)
    assert all(sorted(x.request.tickers) == sorted(y.ticker for y in x.labels) for x in found)
    return [((x.request.decision_time_ns - start) // H, len(x.labels)) for x in found]


def scores(tables, *stations):
    """与证据编号无关的预测内容。"""
    names = ("status", "reason", "fit_ns", "training_samples", "buckets", "p_abnormal", "degrees_f")
    return {(r["sample_id"], r["model"]): [r[n] for n in names] for r in tables["predictions"] if r["sample_id"].split("/")[1] in stations}


def test_markets_added_during_the_day_are_paired_with_the_labels_of_their_own_request(root, brief, tmp_path):
    """首次决策看到两个市场，其后四个、六个。全部结算后，各样本都按自己当时的市场取标签。"""
    s, src = grow(root, tmp_path / "catalog", settled=(6, 6), **SHORT)
    assert lessons(s, src, 2) == [(-6, 2), (6, 2), (12, 4), (15, 6), (18, 6)]
    made = dataset.build(s, src)
    sizes = [len(find(made, "universe", GROWN, h)["markets"]) for h in (-6, 6, 12, 15, 18)]
    assert sizes == [2, 2, 4, 6, 6] and len(made["universe"]) == len(brief["universe"])
    early = [r for r in made["predictions"] if r["sample_id"].startswith(f"synthetic/KNYC/{GROWN}/+06h")]
    assert {r["reason"] for r in early} == {"buckets_not_a_partition"}
    assert scores(made, "KMDW") == scores(brief, "KMDW")
    later = {k: v for k, v in scores(made, "KNYC").items() if str(GROWN) not in k[0]}
    assert later == {k: v for k, v in scores(brief, "KNYC").items() if str(GROWN) not in k[0]}


def test_a_partly_settled_day_teaches_only_what_is_proven(root, tmp_path):
    """第二批结算公布前，只有看到头两个市场的样本有完整标签；公布后其余样本补上。"""
    s, src = grow(root, tmp_path / "catalog", last_day="2030-03-06")
    assert lessons(s, src, 2) == [(-6, 2), (6, 2)]
    assert lessons(s, src, 3) == [(-6, 2), (6, 2), (12, 4), (15, 6), (18, 6)]
    c = dataset.build(s, src)["coverage"]
    assert c["gaps"]["training"] == []
    fits = {r["day"]: r for r in c["training"] if (r["station"], r["layer"]) == ("KNYC", "forward")}
    counts = lambda day: [fits[day][k] for k in ("candidate_days", "labelled_days", "partly_labelled_days", "unlabelled_days", "days_without_contract")]  # noqa: E731
    assert counts("2030-03-04") == [6 + 2, 6, 1, 1, 0] and counts("2030-03-05") == [9, 8, 0, 1, 0]  # 前一日总是尚未结算
    assert all(r["candidate_days"] == r["labelled_days"] + r["partly_labelled_days"] + r["unlabelled_days"] + r["days_without_contract"] + len(r["contradictory"]) for r in c["training"])


def test_markets_missing_at_a_decision_stay_in_the_denominator(root, brief, tmp_path):
    """早时刻少看到的市场计入应有数；样本行只写当时所见，不被后来的目录改写。"""
    s, src = grow(root, tmp_path / "catalog", settled=(6, 6), **SHORT)
    made = dataset.build(s, src)
    row = lambda tables, station: next(r for r in tables["coverage"]["markets"] if (r["layer"], r["station"]) == ("forward", station))  # noqa: E731
    now, before = row(made, "KNYC"), row(brief, "KNYC")
    assert before["fully_listed"] == before["decisions"] == 40 and before["markets_expected"] == before["markets_listed"] == 40 * 6
    assert (now["decisions"], now["partly_listed"], now["markets_expected"], now["markets_listed"]) == (40, 3, 40 * 6, 40 * 6 - 4 - 4 - 2)
    assert before["markets_predicted"] - now["markets_predicted"] == 3 * 6 and row(made, "KMDW") == row(brief, "KMDW")
    gaps = made["coverage"]["gaps"]["markets"]
    assert [(g["sample_id"].split("/")[3], g["listed"], g["expected"], len(g["listed_later"])) for g in gaps] == [("-06h", 2, 6, 4), ("+06h", 2, 6, 4), ("+12h", 4, 6, 2)]
    assert [find(made, "universe", GROWN, h)["markets_listed"] for h in (-6, 6, 12, 15)] == [2, 2, 4, 6]


def test_markets_listed_later_change_no_earlier_row(root, tmp_path):
    s, src = grow(root, tmp_path / "catalog", **SHORT)
    whole = dataset.build(s, src)
    for hour in (7, 12 + 24, 60):
        until = datetime.fromtimestamp((climate_day(STATIONS["KNYC"], GROWN)[0] + hour * H) // 10**9, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        cut = config.parse({**synthetic.config(), **SHORT, "data_until": until})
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
    s, src = grow(root, tmp_path / "catalog", change=change, **SHORT)
    assert lessons(s, src, 2) == [(-6, 2), (6, 2)] and lessons(s, src, 3) == []
    made = dataset.build(s, src)
    (gap,) = made["coverage"]["gaps"]["training"]
    assert (gap["group_id"], gap["reason"], gap["samples"]) == (f"KNYC/{GROWN}", reason, 5)
    assert len(gap["evidence"]) == 6 and all(e["evidence"] and e["available_at_ns"] for e in gap["evidence"]) and len({(e["result"] == "scalar", e["final_value"]) for e in gap["evidence"]}) == 2
    assert label(made, GROWN)["training_excluded"] == reason and all(r["training_excluded"] is None for r in made["labels"] if r["group_id"] != f"KNYC/{GROWN}")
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
def test_buckets_that_contradict_their_common_final_value_leave_the_day_out(root, brief, tmp_path, settled, place):
    """每个市场的结果与赔付自洽，最终值也只有一种，但多出一个 YES。头两个市场的子集不得再用于训练，哪怕还有市场没有结果。"""
    s, src = grow(root, tmp_path / "catalog", settled=settled, change=wrong_winner(place), **SHORT)
    assert lessons(s, src, 2) == [(-6, 2), (6, 2)] and lessons(s, src, 3) == []
    made = dataset.build(s, src)
    (gap,) = made["coverage"]["gaps"]["training"]
    assert (gap["group_id"], gap["reason"], gap["samples"]) == (f"KNYC/{GROWN}", "label_inconsistent", 5)
    assert len(gap["evidence"]) == settled[1] and len({e["final_value"] for e in gap["evidence"]}) == 1 and all(e["reason"] is None and e["evidence"] for e in gap["evidence"])
    assert label(made, GROWN)["training_excluded"] == "label_inconsistent" and label(made, GROWN)["missing"]
    left_out = {r["day"]: r["contradictory"] for r in made["coverage"]["training"] if (r["station"], r["layer"]) == ("KNYC", "forward")}
    assert left_out["2030-03-04"] == [] and left_out["2030-03-05"] == left_out["2030-03-06"] == [{"group_id": f"KNYC/{GROWN}", "reason": "label_inconsistent"}]
    assert len([r for r in made["universe"] if r["group_id"] == f"KNYC/{GROWN}" and r["layer"] == "forward"]) == 5 and scores(made, "KMDW") == scores(brief, "KMDW")


def test_a_scalar_result_taints_the_earlier_subset_before_every_market_is_settled(root, tmp_path):
    """晚列的市场只公布了一个异常支付、其余仍无结果时，正常结算的子集已不可信。"""
    s, src = grow(root, tmp_path / "catalog", settled=(2, 3), change=lambda i, m: {**m, "result": "scalar", "settlement_value_dollars": "0.5000", "expiration_value": ""}, **SHORT)
    assert lessons(s, src, 2) == [(-6, 2), (6, 2)] and lessons(s, src, 3) == []


def test_cases_sharing_one_weather_part_are_as_if_loaded_alone(root, tmp_path):
    """共用的气象表先后配两个目录、建两次，与各自单独读入的结果逐行相同。"""
    for name, settled in (("a", (2, 6)), ("b", (6, 6))):
        s, src = grow(root, tmp_path / name, settled=settled, first_day="2030-03-01", last_day="2030-03-05")
        alone = sources.load(root / "weather", [tmp_path / name], s, synthetic.approvals())
        assert src.inputs == alone.inputs and src.weather is not alone.weather
        assert dataset.build(s, src) == dataset.build(s, alone) == dataset.build(s, src)


@pytest.fixture(scope="module")
def part(root):
    return sources.load_weather(root / "weather", config.parse(synthetic.config()))


@pytest.mark.parametrize("changes", [{"data_until": "2030-03-10T18:00:00Z"}, {"first_day": "2030-03-01"}, {"decision_hours": [0, 6]}, {"stations": synthetic.config()["stations"][:1]}, {"environment": "demo"}])
def test_a_weather_part_is_refused_under_another_reading_scope(root, part, changes):
    s = config.parse(synthetic.config())
    other = replace(s, environment="demo") if "environment" in changes else config.parse({**synthetic.config(), **changes})
    with pytest.raises(sources.InputRejected, match="读取范围"):
        sources.with_catalog(part, [root / "catalog"], other, synthetic.approvals())
    hours = replace(s, capture=replace(s.capture, hours=s.capture.hours[:-1]))
    assert sources.scope(hours) != sources.scope(s)  # 预报范围


# ---- 命令 ----


@pytest.mark.parametrize("modules,parts", [("__main__", output.CODE), ("slices", output.SHARED), ("evaluate", output.EVALUATION)])
def test_the_code_digest_covers_every_module_the_command_loads(modules, parts):
    code = f"import sys, kqr.weather.{modules}; print(*[m.__file__ for n, m in sys.modules.items() if n.startswith('kqr') and getattr(m, '__file__', None)], sep='\\n')"
    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}).stdout.split()
    packages = {p for p in loaded if p.endswith("__init__.py") and not Path(p).read_text().strip()}  # 空的包文件不影响结果
    assert set(loaded) - packages <= {str(p) for p in output.sources(parts)}


@pytest.mark.parametrize("name", ["standard/relay.py", "catalog/settlements.py", "models/weather_high/model.py"])
def test_changing_one_shared_module_changes_the_code_digest(tmp_path, monkeypatch, name):
    shutil.copytree(Path(output.kqr.__file__).parent, tmp_path / "kqr", ignore=shutil.ignore_patterns("__pycache__"))
    before = output.code_sha256()
    monkeypatch.setattr(output.kqr, "__file__", str(tmp_path / "kqr" / "__init__.py"))
    assert output.code_sha256() == before
    with open(tmp_path / "kqr" / name, "a") as f:
        f.write("# 只改这一个文件\n")
    assert output.code_sha256() != before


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
    a, c = (json.loads((made / x / "evaluation/manifest.json").read_text()) for x in "ac")
    assert a["tables"] == c["tables"] and a["inputs"] != c["inputs"] and content(made / "a/prediction") == content(made / "c/prediction")


def test_labels_are_kept_apart_and_tampering_is_noticed(made, tmp_path):
    """预测目录单独交出即可读；标签与覆盖报告只能连同配套的评估目录读取。"""
    shutil.copytree(made / "a/prediction", tmp_path / "d")
    data = output.Dataset(tmp_path / "d")
    for name in ("labels", "coverage"):
        with pytest.raises(sources.InputRejected):
            data.table(name)
    graded = output.Evaluation(made / "a/evaluation", data)
    assert len(graded.labels()) == 34 and graded.coverage()["gaps"] and not {"final_value", "result", "final_f"} & {k for t in ("universe", "features", "predictions", "traces") for r in data.table(t) for k in r}
    (tmp_path / "d" / "features.jsonl").write_text("")
    with pytest.raises(sources.InputRejected):
        data.table("features")
    (tmp_path / "d" / "manifest.json").write_text(json.dumps(data.manifest))
    with pytest.raises(sources.InputRejected, match="不是同一次生成"):
        output.Evaluation(made / "a/evaluation", output.Dataset(tmp_path / "d"))


def test_what_is_learned_after_the_last_decision_reaches_only_the_evaluation_side(root, tmp_path):
    """最后一次决策之后才到的结算更正与补列市场：预测目录逐字节不变，决策侧的输入标识也不变，评估目录能指出差别。"""
    first, _ = grow(root, tmp_path / "base", listed=(5, 5, 5), settled=(5, 5), first_day="2030-02-27", last_day="2030-03-03")
    after, rows = sources.last_decision(first) + H, synthetic.markets("KNYC", GROWN, 0)
    page = lambda m: {**synthetic._page("/markets", {"markets": [{**m, "updated_time": synthetic._iso(after)}], "cursor": ""}, series_ticker="SYNHIGHNY"), "received_at_ns": after}  # noqa: E731
    paid = lambda value: page({**rows[2], "status": "finalized", "result": "scalar", "settlement_value_dollars": value, "expiration_value": ""})  # noqa: E731
    sides = {}
    for name, extra in (("none", []), ("fine", [paid("0.333333")]), ("scalar", [paid("0.5000")]), ("listed", [page(rows[5])])):
        shutil.copytree(tmp_path / "base", tmp_path / name / "catalog")
        if extra:
            with SegmentStore(tmp_path / name / "catalog", environment="synthetic") as store:
                for r in extra:
                    store.append(r)
        src = load(root / "weather", tmp_path / name / "catalog", first)
        output.write(tmp_path / name / "out", first, src.inputs, dataset.build(first, src))
        data = output.Dataset(tmp_path / name / "out/prediction")
        sides[name] = content(data.root), (src.digests, src.latest_ns), output.Evaluation(tmp_path / name / "out/evaluation", data)
    gaps = {k: v[2].coverage()["gaps"] for k, v in sides.items()}
    assert all(v[:2] == sides["none"][:2] for v in sides.values())
    assert [[g["reason"] for g in gaps[k]["training"]] for k in sides] == [[], ["label_invalid"], ["abnormal_differs"], []]
    assert [len(gaps[k]["markets"]) for k in sides] == [0, 0, 0, 5]
    assert sides["fine"][2].labels() != sides["none"][2].labels() != sides["scalar"][2].labels()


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
    assert json.loads((made / "empty/evaluation/manifest.json").read_text())["data_state"]["usable_for_prediction"] == {"forward": 0}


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


def test_a_decision_at_the_cutoff_is_not_part_of_the_universe(root, built):
    """恰在决策时刻收到的记录算可见，但截止时刻的记录不读，因此不能列入。"""
    at = next(r for r in built["universe"] if r["sample_id"] == "synthetic/KNYC/2030-03-05/+06h/forward")["decision_ns"]
    ids = lambda ns: {r["sample_id"] for r in rebuild(root, first_day="2030-03-04", last_day="2030-03-06", data_until=datetime.fromtimestamp(ns // 10**9, UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))["universe"]}  # noqa: E731
    assert "synthetic/KNYC/2030-03-05/+06h/forward" not in ids(at) and "synthetic/KNYC/2030-03-05/+06h/forward" in ids(at + 10**9)
