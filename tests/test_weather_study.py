"""由原始段文件重建站日样本，追溯到概率。全部为合成数据。"""

import json
import shutil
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


# ---- 命令 ----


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
    (lambda t: t.replace("41", "MM"), None),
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


def test_a_decision_at_the_cutoff_is_not_part_of_the_universe(root):
    """恰在决策时刻收到的记录算可见，但截止时刻的记录不读，因此不能列入。"""
    at = next(r for r in rebuild(root)["universe"] if r["sample_id"] == "synthetic/KNYC/2030-03-05/+06h/forward")["decision_ns"]
    ids = lambda ns: {r["sample_id"] for r in rebuild(root, data_until=datetime.fromtimestamp(ns // 10**9, UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))["universe"]}  # noqa: E731
    assert "synthetic/KNYC/2030-03-05/+06h/forward" not in ids(at) and "synthetic/KNYC/2030-03-05/+06h/forward" in ids(at + 10**9)
