"""天气线写入共享数据入口：样本键、特征、序列、标签与清单。全部为合成数据。"""

import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_weather_fits import pushed
from test_weather_study import GROWN, grow

from kqr.catalog.settlements import Settlement, SettlementTable
from kqr.data.hindsight import history, known_by
from kqr.data.manifest import License
from kqr.data.store import Dataset
from kqr.data.vault import Vault, write_labels
from kqr.data.view import build, build_slice
from kqr.ingest.segments import SegmentStore
from kqr.models.weather_high.day import STATIONS, climate_day
from kqr.weather import config, dataset, labels, slices, sources, synthetic
from kqr.weather.__main__ import main

CASES, H = synthetic.CASES, 3600 * 10**9


class World:
    def __init__(self, root, approvals=None, **changes):
        self.s = config.parse({**synthetic.config(), **changes})
        self.src = sources.load(root / "weather", [root / "catalog"], self.s, synthetic.approvals() if approvals is None else approvals)
        self.samples = dataset.collect(self.s, self.src)
        self.universe = slices.universe(self.s, self.src, self.samples)
        self.extractor = slices.WeatherExtractor(self.s)

    def slices(self, snapshot="snapshot"):
        return {key(x.sample): x for x in build(self.universe, lambda: (self.extractor, slices.tables(self.src)), snapshot)}


def key(sample):
    _, station, day = sample.entity
    hour = (sample.decision_time_ns - climate_day(STATIONS[station], date.fromisoformat(day))[0]) // H
    return station, day, hour


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    out = tmp_path_factory.mktemp("slices") / "raw"
    synthetic.write(out)
    return out


@pytest.fixture(scope="module")
def world(root):
    return World(root)


@pytest.fixture(scope="module")
def built(world):
    return world.slices()


def value(piece, name):
    return next(v for v in piece.values if v.name == name)


def sequence(piece, name):
    return next(q for q in piece.sequences if q.name == name)


def test_every_forward_decision_is_listed(world):
    """两站、十七天、五个时刻，含缺预报与未结算的。"""
    assert len(world.universe) == 2 * 17 * 5 == len({r.sample.sample_id for r in world.universe}) and all(r.selected for r in world.universe)
    assert {r.group_id for r in world.universe} == {f"{r.sample.entity[1]}/{r.sample.entity[2]}" for r in world.universe}


def test_model_inputs_equal_those_of_the_study(world, built):
    for x in world.samples:
        if x.layer != dataset.FORWARD:
            continue
        piece = built[x.place.station, x.day.isoformat(), x.hour]
        for name in ("floor", "rest_f", "error_f", "lead_h"):
            assert value(piece, name).value == getattr(x.f, name, None), (x.sample_id, name)
        assert {m.ticker for m in piece.terms} == {m.ticker for m in x.request.markets}


def test_missing_inputs_keep_their_own_reason(built):
    day = CASES["backfilled_run"].isoformat()
    lost = [v for (_, d, _), p in built.items() if d == day for v in p.values if v.name == "rest_f" and v.value is None and v.reason != "not_applicable"]
    assert lost and {(v.reason, v.quality_flags) for v in lost} == {("stale", ("run_too_old",))} and all(v.stamp for v in lost)
    before = built["KNYC", "2030-03-04", -6]
    assert value(before, "floor").reason == value(before, "error_f").reason == "not_applicable" and value(before, "rest_f").value is not None


def test_sequences_hold_only_what_was_visible(world, built):
    day = CASES["revised_reading"]
    at = climate_day(STATIONS["KNYC"], day)[0] + 10 * H + 51 * 60 * 10**9
    first = next(s for s in sequence(built["KNYC", day.isoformat(), 18], "observations").steps if s.at_ns == at)
    later = [s for (st, _, _), p in built.items() if st == "KNYC" for s in sequence(p, "observations").steps if s.at_ns == at]
    assert {s.values for s in later} == {first.values}  # 修订晚三十小时，回看范围内的样本都没见到
    for p in built.values():
        for q in p.sequences:
            assert all(s.stamp.visible_at_ns <= p.sample.decision_time_ns for s in q.steps)


def test_an_incomplete_run_never_appears(built):
    day = CASES["missing_hour"]
    init = climate_day(STATIONS["KNYC"], day)[0] - 5 * H
    assert all(s.at_ns != init for p in built.values() for s in sequence(p, "forecast_runs").steps)
    curve = sequence(built["KNYC", "2030-03-04", 6], "forecast_runs").steps[-1]
    assert len(curve.values) == 49 and None not in curve.values


@pytest.mark.parametrize("until", ["2030-03-05T13:00:00Z", "2030-03-09T13:00:00Z"])
def test_later_records_change_neither_keys_nor_content(root, built, until):
    early = World(root, data_until=until).slices("another")
    assert early and all(p.content_sha256() == built[k].content_sha256() and p.sample == built[k].sample for k, p in early.items())


def test_point_lookup_equals_the_batch(world, built):
    row = next(r for r in world.universe if key(r.sample) == ("KMDW", "2030-03-10", 12))
    assert build_slice(row, world.extractor, slices.tables(world.src), "snapshot") == built["KMDW", "2030-03-10", 12]


def test_a_slice_becomes_a_prediction_request(world, built):
    row = next(r for r in world.universe if key(r.sample) == ("KNYC", "2030-03-04", 12))
    request = built["KNYC", "2030-03-04", 12].request(row, world.extractor.features)
    assert request.tickers == frozenset(row.tickers) and request.feature("rest_f").value is not None and not request.exploratory


def test_unmapped_contracts_stay_in_the_denominator(root):
    w = World(root, approvals=())
    assert len(w.universe) == 170 and {r.excluded for r in w.universe} == {"contract_needs_mapping"} and all(len(r.tickers) == 6 for r in w.universe) and not w.slices()


def test_another_product_is_another_feature_version(world):
    other = config.parse({**synthetic.config(), "forecast_version": "next"})
    assert slices.feature_set(other).feature_version != world.extractor.features.feature_version


# ---- 标签 ----


def test_targets_come_from_the_exchange_and_are_never_guessed(world):
    made, targets = labels.rows(world.s, world.src, world.samples)
    found = {r.entity[1:]: r for r in targets}
    assert found["KNYC", CASES["proxy_differs"].isoformat()].value_raw == str(synthetic.final_f("KNYC", CASES["proxy_differs"]))
    assert ("KNYC", CASES["abnormal"].isoformat()) not in found and ("KNYC", "2030-03-12") not in found
    scalar = [r for r in made if r.result == "scalar"]
    assert len(scalar) == 6 and {r.yes_value_e4 for r in scalar} == {5000}


def test_later_observations_of_a_settlement(tmp_path):
    """先公布结果，一小时后补最终值，再一小时更正为别的温度。结果可知时刻不后移；补齐是同一修订，更正是新修订。"""
    raw, day, records = tmp_path / "raw", date(2030, 3, 4), [r for s in synthetic.PLACES for r in synthetic._catalog(s)]
    synthetic._write(raw / "weather", "weather", [(1, {"kind": "schedule_event", "source": "weather", "job": "x", "event": "failed", "reason": ""})])
    event = sources.event_ticker("SYNHIGHNY", day)
    n, (paid, final) = next((i, r) for i, r in enumerate(records) if r[1].get("path") == "/markets" and event in r[1]["raw"] and '"finalized"' in r[1]["raw"])
    page, right = json.loads(final["raw"]), synthetic.final_f("KNYC", day)

    def version(hours, **edit):
        rows = [{**m, "updated_time": synthetic._iso(paid + hours * H), **edit} for m in page["markets"]]
        return paid + hours * H, {**final, "raw": json.dumps({**page, "markets": rows})}

    # 更正只改一个普通分桶内的度数，各桶结果不变
    yes = next(m for m in page["markets"] if m["result"] == "yes")
    other = next(t for t in (right - 1, right + 1) if yes.get("floor_strike", -999) <= t <= yes.get("cap_strike", 999))
    records[n : n + 1] = [version(0, expiration_value=""), version(1), version(2, expiration_value=str(other))]
    synthetic._write(raw / "catalog", "catalog", records)
    w = World(raw)
    made, targets = labels.rows(w.s, w.src, w.samples)
    mine = [r for r in made if r.ticker == yes["ticker"]]
    assert [(r.revision, r.observation, r.final_value_raw, r.available_at_ns) for r in mine] == [(0, 0, None, paid), (0, 1, str(right), paid + H), (1, 0, str(other), paid + 2 * H)]
    assert known_by(mine, paid).result == "yes" and known_by(mine, w.s.data_until_ns).final_value_raw == str(other)
    assert [(r.revision, r.value_raw, r.available_at_ns) for r in targets if r.entity[1:] == ("KNYC", day.isoformat())] == [(0, str(right), paid + H), (1, str(other), paid + 2 * H)]


def test_settlement_times_keep_their_precision():
    """帧只到秒，目录页补足同一秒之内的精度：同一修订的下一次观测，可知时刻各自保留。"""
    base = Settlement("synthetic", "T", "E", 0, "yes", 10_000, "50", None, 7 * 10**9, "a", 10 * 10**9, "V1", settled_at_coarse=True)
    exact = replace(base, settled_at_ns=7 * 10**9 + 5, settled_at_coarse=False, evidence_id="b", available_at_ns=20 * 10**9)
    seen = [SimpleNamespace(event=SimpleNamespace(environment="synthetic", event_ticker="E", regime="W3"), decision_ns=0)]
    made = history(r for r, _ in labels._versions(seen, "T", [base, exact]))
    assert [(r.revision, r.observation, r.settled_at_ns, r.settled_at_coarse) for r in made] == [(0, 0, 7 * 10**9, True), (0, 1, 7 * 10**9 + 5, False)]
    assert history(r for r, _ in labels._versions(seen, "T", [base, replace(exact, settled_at_ns=7 * 10**9)]))[1].settled_at_coarse is False


def test_written_labels_carry_the_settlement_time(world):
    made, _ = labels.rows(world.s, world.src, world.samples)
    assert made and all(r.settled_at_ns is not None and r.settled_at_ns < r.available_at_ns for r in made if r.result)


class Settled:
    """纽约一个站日，市场分三次列出（2、4、6 个），其后逐条给出目录页或推送帧。可按任一时刻截断重建标签。"""

    def __init__(self, root, out, steps, hours=(-6, 6, 12, 15, 18), listed=(2, 4, 6)):
        self.start = climate_day(STATIONS["KNYC"], GROWN)[0]
        first, src = grow(root, out, listed=listed, settled=(0, 0), extra=[self._page(at, rows) if isinstance(rows, dict) else rows for at, rows in steps], last_day="2030-03-03", decision_hours=list(hours))
        self.s, self.src, self.samples = first, src, dataset.collect(first, src)
        self.records = list(sources._read(out, "catalog", first, []))

    def _page(self, at, rows):
        """rows 为分桶次序到改动，更新时刻即收到时刻。"""
        good = {m["ticker"]: m for _, r in synthetic._catalog("KNYC") if r.get("path") == "/markets" for m in json.loads(r["raw"])["markets"] if m["status"] == "finalized"}
        names = [m["ticker"] for m in synthetic.markets("KNYC", GROWN, 0)]
        when = self.start + at * H
        return when, synthetic._page("/markets", {"markets": [{**good[names[n]], "updated_time": synthetic._iso(when), **edit} for n, edit in rows.items()], "cursor": ""}, series_ticker="SYNHIGHNY")

    def rows(self, until=None):
        """until 为截断时刻，不含。"""
        until = until or self.s.data_until_ns
        table = SettlementTable([r for r in self.records if sources._received(r) < until])
        made, targets = labels.rows(replace(self.s, data_until_ns=until), replace(self.src, settlements=table), [x for x in self.samples if x.decision_ns < until])
        mine = ("station_day", "KNYC", GROWN.isoformat())
        return [r for r in made if r.event_ticker == sources.event_ticker("SYNHIGHNY", GROWN)], [r for r in targets if r.entity == mine]

    def moments(self):
        return sorted({t for r in self.records if r["kind"] in ("rest_page", "ws_frame") and (t := sources._received(r)) >= self.start - 7 * H} | {x.decision_ns for x in self.samples if x.day == GROWN})


ALL = dict.fromkeys(range(6), {})
BLANK = {"status": "active", "result": "", "settlement_value_dollars": None, "expiration_value": "", "settlement_ts": None}
SCALAR = {"result": "scalar", "settlement_value_dollars": "0.5000", "expiration_value": ""}


def read(rows, t):
    r = known_by(history(rows), t)
    return r and (r.value_raw, r.reason, r.available_at_ns, r.evidence_ids, r.revision)


@pytest.mark.parametrize("steps,want", [
    ([(40, ALL), (50, {2: BLANK}), (60, {2: {}})], [(40, None), (50, "label_withdrawn"), (60, None)]),  # 撤回后恢复同值
    ([(40, ALL), (50, {2: SCALAR}), (60, {n: SCALAR for n in range(6)}), (70, ALL)], [(40, None), (50, "abnormal_differs"), (60, "abnormal_settlement"), (70, None)]),
    ([(40, ALL), (50, {1: {**SCALAR, "settlement_value_dollars": "0.333333"}}), (60, {1: {}})], [(40, None), (50, "label_invalid"), (60, None)]),
    ([(40, ALL), (50, {0: {"expiration_value": "99"}}), (55, {0: {}})], [(40, None), (50, "final_value_differs"), (55, None)]),  # 一桶先更正
    ([(14, {0: {}, 1: {}}), (16, {n: SCALAR for n in (4, 5)}), (40, ALL)], [(14, None), (16, "abnormal_differs"), (40, None)]),  # 先列的两桶先结算，后列的与之矛盾
], ids=["撤回恢复", "异常支付", "存不下", "跨桶更正", "后列市场"])  # fmt: skip
def test_a_target_read_at_any_moment_equals_a_rebuild_cut_at_that_moment(root, tmp_path, steps, want):
    """停用、恢复都留在历史里。三次不同截止导出，按任一时刻回读都与当时截断重建相同，证据与修订号也相同。"""
    w = Settled(root, tmp_path / "catalog", steps)
    _, whole = w.rows()
    assert [((r.available_at_ns - w.start) // H, r.reason) for r in whole] == want and all((r.value_raw is None) == (r.reason is not None) for r in whole)
    times = w.moments()
    for cut in (None, w.start + want[1][0] * H + 1, w.start + want[-1][0] * H):
        made, targets = w.rows(cut)
        for t in (t + d for t in times for d in (-1, 0) if t + d < (cut or w.s.data_until_ns)):
            then, now = w.rows(t + 1)
            assert read(targets, t) == read(now, t), (cut, (t - w.start) / H)
            for x in (x for x in w.samples if x.day == GROWN and x.decision_ns <= t):
                for ticker in {m.ticker for m in x.event.markets}:
                    assert known_by([r for r in made if r.ticker == ticker], t) == known_by([r for r in then if r.ticker == ticker], t)


def test_colliding_frames_stop_the_target_and_the_vault_says_why(root, tmp_path):
    """两帧撞号：停用自收到第二帧起，更晚的目录页恢复同值。写盘后由标签库回读，停用期间返回停用的那一行。"""
    ticker = synthetic.markets("KNYC", GROWN, 0)[2]["ticker"]
    start = climate_day(STATIONS["KNYC"], GROWN)[0]
    frame = lambda h, result, value: (h, pushed(start + h * H, 7, {"market_ticker": ticker, "event_type": "determined", "result": result, "settlement_value": value, "determination_ts": start // 10**9}))  # noqa: E731
    w = Settled(root, tmp_path / "catalog", [(40, ALL), frame(50, "no", "0.0000"), frame(51, "yes", "1.0000"), (60, {2: {}})])
    universe = [r for r in slices.universe(w.s, w.src, w.samples) if r.sample.entity[1:] == ("KNYC", GROWN.isoformat())]
    write_labels(tmp_path / "labels", *w.rows())
    vault, i = Vault(tmp_path / "labels", universe), universe[-1].sample.sample_id
    got = {h: vault.targets([i], labels.TARGET, start + h * H).get(i) for h in (39, 40, 51, 59, 60)}
    assert got[39] is None and got[40].value_raw == got[60].value_raw == str(synthetic.final_f("KNYC", GROWN)) and got[60].revision > got[40].revision
    assert got[51] == got[59] and got[51].value_raw is None and got[51].reason == "label_conflict"


def test_labels_do_not_depend_on_the_order_of_decision_hours(root, tmp_path):
    """市场逐次多列。最早的决策排在最后时，晚挂牌的四个市场也须有标签，它们带来的矛盾也须计入。"""
    steps = [(14, {0: {}, 1: {}}), (40, ALL), (50, {5: SCALAR}), (60, {5: {}})]
    made = [Settled(root, tmp_path / str(n), steps, hours=h).rows() for n, h in enumerate([(-6, 6, 12, 15, 18), (18, 15, 12, 6, -6), (12, -6, 18, 6, 15)])]
    assert made[0] == made[1] == made[2]
    assert len({r.ticker for r in made[0][0]}) == 6 and [r.reason for r in made[0][1]] == [None, "abnormal_differs", None]

def outcome(w, h, place, result, value, seq):
    ticker = synthetic.markets("KNYC", GROWN, 0)[place]["ticker"]
    at = w + h * H
    return h, pushed(at, seq, {"market_ticker": ticker, "event_type": "determined", "result": result, "settlement_value": value, "determination_ts": w // 10**9})


@pytest.mark.parametrize("hours", [(-6, 6, 12, 15, 18), (18, 15, 12, 6, -6)])
def test_a_result_pushed_before_its_rules_are_known_waits_for_them(root, tmp_path, hours):
    """第五个市场 10 时推送结果，13 时才列出，15 时的决策才见到合约定义。此前按市场直接查询不得给出结果，更不得给出制度；原收到时刻另行保留。"""
    start = climate_day(STATIONS["KNYC"], GROWN)[0]
    w = Settled(root, tmp_path / "catalog", [outcome(start, 10, 4, "no", "0.0000", 7), outcome(start, 16, 0, "no", "0.0000", 8)], hours=hours)
    late, seen = (synthetic.markets("KNYC", GROWN, 0)[n]["ticker"] for n in (4, 0))
    made, _ = w.rows()
    assert {r.ticker: (r.available_at_ns - start) / H for r in made} == {seen: 16, late: 15} and len(made) == 2
    write_labels(tmp_path / "labels", *w.rows())
    vault = Vault(tmp_path / "labels", [])
    for t in (t + d for t in w.moments() for d in (-1, 0, 1)):
        assert vault.settlements("synthetic", [late, seen], t) == Vault(_written(tmp_path / str(t), w.rows(t + 1)), []).settlements("synthetic", [late, seen], t)
    assert not vault.settlements("synthetic", [late], start + 15 * H - 1) and vault.settlements("synthetic", [late], start + 15 * H)
    row = next(r for r in made if r.ticker == late)
    assert labels.held(w.s, w.src, w.samples) == [{"ticker": late, "revision": 0, "observation": 0, "evidence_id": row.evidence_ids[0], "received_at_ns": start + 10 * H, "rules_known_at_ns": start + 15 * H}]


def _written(root, rows):
    write_labels(root, *rows)
    return root


def test_every_version_before_the_rules_waits_and_later_rules_do_not_reach_back():
    """规则可知之前的结果与更正都等到规则可知，次序不变；规则中途改变，只用于其后的修订。从无可用规则的不写。"""
    def y(revision, at, result, **kw):
        return Settlement("synthetic", "T", "E", revision, result, {"yes": 10_000, "no": 0}[result], "50", None, 1, f"e{at}", at, "V1", **kw)

    seen = [SimpleNamespace(event=SimpleNamespace(environment="synthetic", event_ticker="E", regime=g), decision_ns=at) for at, g in ((20, "W2"), (40, "W3"))]
    made = history(r for r, _ in labels._versions(seen, "T", [y(0, 5, "yes"), y(1, 9, "no"), y(2, 30, "yes"), y(3, 50, "no")]))
    assert [(r.revision, r.regime, r.available_at_ns, r.evidence_ids) for r in made] == [(0, "W2", 20, ("e5",)), (1, "W2", 20, ("e9",)), (2, "W2", 30, ("e30",)), (3, "W3", 50, ("e50",))]
    assert known_by(made, 19) is None and known_by(made, 20).result == "no"


def test_nothing_is_written_without_usable_rules(root):
    w = World(root, approvals=())
    assert labels.rows(w.s, w.src, w.samples) == ([], []) and labels.held(w.s, w.src, w.samples) == []



# ---- 命令 ----


@pytest.fixture(scope="module")
def written(root, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    args = ["slices", "--weather-dir", str(root / "weather"), "--catalog-dir", str(root / "catalog"), "--config", str(out / "study.json"), "--commit", "synthetic"]
    (out / "study.json").write_text(json.dumps(synthetic.config()))
    assert main([*args, "--out", str(out / "a")]) == 0 and main([*args, "--out", str(out / "b")]) == 0
    return out, args


def test_written_data_reads_back(written, world, built):
    data = Dataset(written[0] / "a/dataset")
    back = {key(p.sample): p for p in data.slices()}
    assert back.keys() == built.keys() and all(p.content_sha256() == built[k].content_sha256() for k, p in back.items())
    vault = Vault(written[0] / "a/labels", data.universe())
    ids = [r.sample.sample_id for r in world.universe if r.sample.entity[2] == "2030-03-04"]
    assert all(vault.known_at(ids).values()) and len(vault.targets(ids, labels.TARGET, world.s.data_until_ns)) == len(ids)


def test_rebuilding_gives_the_same_snapshot(written):
    a, b = (json.loads((written[0] / x / "dataset/manifest.json").read_text()) for x in "ab")
    assert a == b
    assert json.loads((written[0] / "a/held.json").read_text()) == []  # 合成样本的规则都先于结果可知


def test_growth_after_the_cutoff_keeps_the_snapshot(written, root, tmp_path):
    shutil.copytree(root, tmp_path / "raw")
    with SegmentStore(tmp_path / "raw/weather", environment="synthetic") as s:
        s.append({"kind": "schedule_event", "source": "weather", "job": "x", "event": "failed", "reason": "", "received_at_ns": climate_day(STATIONS["KNYC"], date(2030, 4, 1))[0]})
    args = [x.replace(str(root), str(tmp_path / "raw")) for x in written[1]]
    assert main([*args, "--out", str(tmp_path / "c")]) == 0
    a, c = (json.loads((p / "dataset/manifest.json").read_text()) for p in (written[0] / "a", tmp_path / "c"))
    assert a["snapshot_id"] == c["snapshot_id"] and a["content_sha256"] == c["content_sha256"]


def test_any_input_record_is_part_of_the_snapshot(root, world):
    early = World(root, data_until="2030-03-12T00:00:00Z")
    one, two = (slices.manifest(w.s, w.src, w.universe, "c", {}) for w in (world, early))
    assert dict(one.inputs)["weather"] != dict(two.inputs)["weather"] and one.cutoff_ns > two.cutoff_ns


def test_unregistered_licences_are_unknown(world):
    m = slices.manifest(world.s, world.src, world.universe, "c", {"forecast": License(local_use="allowed", basis="x")})
    assert m.source("forecast").license.allows("local_use") and not m.source("observation").license.allows("local_use") and not m.source("contract").license.allows("training")


def test_real_data_is_not_written_without_a_registered_permission(tmp_path, monkeypatch, capsys):
    """以合成内容冒充正式环境：登记缺失、缺一个来源、途中撤回，都返回 2 且不留下任何产出；全部准许才写出。"""
    monkeypatch.setattr(synthetic, "ENV", "prod")
    monkeypatch.setattr("kqr.weather.__main__._ended", lambda s: None)
    synthetic.write(tmp_path / "raw")
    (tmp_path / "study.json").write_text(json.dumps({**synthetic.config(), "last_day": "2030-02-26", "data_until": "2030-02-28T00:00:00Z"}))
    args = ["slices", "--weather-dir", str(tmp_path / "raw/weather"), "--catalog-dir", str(tmp_path / "raw/catalog"), "--config", str(tmp_path / "study.json"), "--commit", "0" * 40, "--out", str(tmp_path / "x")]
    full, given = {n: {"local_use": "allowed", "store": "allowed", "basis": "测试"} for n in slices.SOURCES}, tmp_path / "licenses.json"
    assert main(args) == 2 and not (tmp_path / "x").exists()
    given.write_text(json.dumps({k: v for k, v in full.items() if k != "observation"}))
    assert main([*args, "--licenses", str(given)]) == 2 and not (tmp_path / "x").exists() and "observation" in capsys.readouterr().err
    given.write_text(json.dumps(full))
    rows = labels.rows

    def withdrawn(*a):
        given.write_text("{}")
        return rows(*a)

    monkeypatch.setattr(labels, "rows", withdrawn)
    assert main([*args, "--licenses", str(given)]) == 2 and not (tmp_path / "x").exists()
    for name in slices.SOURCES:  # 决策侧写完之后只撤回一个来源，标签本身只出自 contract
        def one(*a, name=name):
            given.write_text(json.dumps({**full, name: {"local_use": "allowed", "store": "denied", "basis": "撤回"}}))
            return rows(*a)

        given.write_text(json.dumps(full))
        monkeypatch.setattr(labels, "rows", one)
        assert main([*args, "--licenses", str(given)]) == 2 and name in capsys.readouterr().err
        assert sorted(p.name for p in tmp_path.iterdir()) == ["licenses.json", "raw", "study.json"]
    monkeypatch.setattr(labels, "rows", rows)
    given.write_text(json.dumps(full))
    assert main([*args, "--licenses", str(given)]) == 3  # 正式规则映射未获批准，只有全集，没有特征
    assert json.loads((tmp_path / "x/dataset/manifest.json").read_text())["manifest"]["universe_sources"] == ["contract"]


def test_exit_codes(written, root, tmp_path):
    out, args = written
    assert main([*args, "--out", str(out / "a")]) == 2
    empty = {**synthetic.config(), "data_until": "2030-02-20T00:00:00Z"}
    (tmp_path / "study.json").write_text(json.dumps(empty))
    args = [str(tmp_path / "study.json") if x.endswith("study.json") else x for x in args]
    assert main([*args, "--out", str(tmp_path / "x")]) == 3 and not (tmp_path / "x").exists()


def test_a_failed_or_beaten_run_leaves_nothing_behind(written, tmp_path, monkeypatch, capsys):
    """标签写失败不留半份；写的途中别处已发布同一目录时拒绝，并保留对方的结果；暂存删不掉时写明位置。"""
    out, rows = tmp_path / "x", labels.rows
    args = [*written[1], "--out", str(out)]

    def broken(*a):
        raise OSError("磁盘已满")

    monkeypatch.setattr(labels, "rows", broken)
    assert main(args) == 2 and not list(tmp_path.iterdir())

    def beaten(*a):
        (out / "dataset").mkdir(parents=True)
        (out / "dataset/theirs").write_text("1")
        return rows(*a)

    monkeypatch.setattr(labels, "rows", beaten)
    assert main(args) == 2 and "已存在" in capsys.readouterr().err
    assert [str(p.relative_to(tmp_path)) for p in sorted(tmp_path.rglob("*"))] == ["x", "x/dataset", "x/dataset/theirs"]
    shutil.rmtree(out)
    monkeypatch.setattr(labels, "rows", broken)
    monkeypatch.setattr("kqr.data.store.shutil.rmtree", lambda path, onexc: onexc(None, path, OSError("占用")))
    assert main(args) == 2 and "须人工删除" in capsys.readouterr().err and not out.exists()


def test_features_never_load_labels_and_the_other_commands_need_no_parquet():
    code = "import sys; import {}; print(sorted({{'kqr.data.hindsight', 'kqr.data.vault', 'kqr.weather.labels', 'pyarrow'}} & sys.modules.keys()))"
    for name in ("kqr.weather.slices", "kqr.weather.__main__"):
        done = subprocess.run([sys.executable, "-c", code.format(name)], capture_output=True, text=True, check=True, env={**os.environ, "PYTHONPATH": str(Path(slices.__file__).parents[2])})
        assert done.stdout.strip() == "[]", name
