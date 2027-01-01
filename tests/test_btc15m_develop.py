"""KXBTC15M 三个模型的同样本对照。全部为合成数据，只核对接入是否正确。"""

import json
import shutil
from dataclasses import replace
from functools import cache
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest

from kqr.models.btc15m.adapter import IndexProbability
from kqr.models.btc15m.baselines import RandomWalk
from kqr.models.btc15m.inputs import SECOND, Strike, Window15m
from kqr.models.interface import Abstention, Prediction
from kqr.data.store import Dataset
from kqr.data.vault import Vault, write_labels
from kqr.samples.btc15m import develop, synthetic
from kqr.samples.btc15m.__main__ import main, make
from kqr.samples.btc15m.slices import label_rows

KINDS = ("normal", "strike_late", "unobserved", "closed_early", "unsettled", "index_gap_in_window")
FAST = develop.PARAMS | {"paths": "20"}


@cache
def samples(path):
    return develop.samples(Dataset(path / "dataset"))


def build(path, **kw):
    make(path, **kw)
    return synthetic.world(**kw)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    path = tmp_path_factory.mktemp("btc") / "data"
    return path, build(path, days=14, quarters=6, scenarios=KINDS)


@pytest.fixture(scope="module")
def done(root, tmp_path_factory):
    with pytest.MonkeyPatch.context() as m:
        m.setattr(develop, "PARAMS", FAST)
        out = tmp_path_factory.mktemp("run") / "out"
        return out, develop.run(root[0], out)


def test_request_rebuilt_from_files_gives_the_same_probability_as_raw_ticks(root):
    """从落盘的特征与序列还原出的请求，与直接用原始逐秒记录计算，概率完全相同。"""
    path, w = root
    close = next(c for c, k in w.scenarios.items() if k == "normal")
    walk = RandomWalk(300)
    asked = {s.decision_time_ns: s.request for s in samples(path) if s.group_id == f"KXBTC15M@{close // SECOND}"}
    assert len(asked) == 7
    for t, q in asked.items():
        m = q.markets[0]
        whole, cents = m.floor_strike_raw.split(".")
        window = Window15m(m.ticker, close - 900 * SECOND, close, Strike(int(whole + cents), m.available_at_ns, "metadata", "k"))
        raw = walk.predict(window, [x for x in w.ticks if abs(x.second - close // SECOND) < 2000], t)
        assert IndexProbability(walk, 0).predict(q).p_yes(m.ticker) == raw.probability


def test_every_planned_row_is_a_sample_and_unpublished_strike_is_abstained_not_dropped(root):
    path, w = root
    rows = samples(path)
    assert len(rows) == len(w.plan) * 7
    why = {s.excluded for s in rows}
    assert why == {None, "unobserved_listing", "closed_early"}
    late = next(c for c, k in w.scenarios.items() if k == "strike_late")
    early = next(s for s in rows if s.group_id == f"KXBTC15M@{late // SECOND}" and s.decision_time_ns == late - 840 * SECOND)
    answer = IndexProbability(RandomWalk(300), 0).predict(early.request)
    assert isinstance(answer, Abstention) and answer.reason == "strike_not_visible"


def test_labels_are_read_only_for_the_samples_asked(root):
    path, w = root
    universe = samples(path)
    ask = Vault(path / "labels", Dataset(path / "dataset").universe()).scorer(2**62)
    one = next(s for s in universe if w.scenarios[int(s.group_id.split("@")[1]) * SECOND] == "normal")
    assert set(ask((one.sample_id,))) == {one.sample_id}
    unsettled = next(s for s in universe if w.scenarios[int(s.group_id.split("@")[1]) * SECOND] == "unsettled")
    assert ask((unsettled.sample_id,)) == {}


def test_models_are_compared_on_the_same_samples_and_everything_stays_in_the_denominator(done):
    out, report = done
    u = report["universe"]
    assert report["status"] == "descriptive_only" and set(report["models"]) == {"model", "market_mid", "random_walk"}
    assert {m["n"] for m in report["models"].values()} == {u["common_scored"]}
    assert u["market_decisions"] == len(report["folds"]) * 2 * 6 * 7
    assert set(u["not_scorable"]) == {"unsettled", "excluded:unobserved_listing", "excluded:closed_early"}
    assert report["withheld"] == {"blind": 84, "outside_period": 42}  # 盲测两天，另有盲测前隔离一天
    rows = pq.read_table(out / "scorer/predictions.parquet").to_pylist()
    for f in report["folds"]:  # 每轮拟合方拿到的待答请求，就是各模型作答的那些
        handed = [json.loads(x)["sample_id"] for x in (out / f"fit/fold-{f['fold']}/questions.jsonl").read_text().splitlines()]
        assert sorted(handed) == sorted(r["sample_id"] for r in rows if (r["fold"], r["model"]) == (f["fold"], "model"))
    by_model = {m: {r["sample_id"] for r in rows if r["model"] == m} for m in report["models"]}
    assert len({frozenset(v) for v in by_model.values()}) == 1 and len(rows) == 3 * len(by_model["model"])
    assert all((r["p_yes"] is None) == (r["abstained"] is not None) for r in rows) and {r["mode"] for r in rows} == {"offline"}


def test_predictions_do_not_change_when_outcomes_change(root, done, tmp_path, monkeypatch):
    monkeypatch.setattr(develop, "PARAMS", FAST)
    _, w = root
    flipped = replace(w, results=tuple(replace(r, result={"yes": "no", "no": "yes"}.get(r.result)) for r in w.results))
    shutil.copytree(root[0] / "dataset", tmp_path / "data/dataset")
    write_labels(tmp_path / "data/labels", label_rows("synthetic", flipped.plan, flipped.contracts(), flipped.results))
    report = develop.run(tmp_path / "data", tmp_path / "out")
    assert report["predictions_sha256"] == done[1]["predictions_sha256"]
    assert report["models"]["random_walk"]["log_loss"] != done[1]["models"]["random_walk"]["log_loss"]


def test_strata_come_from_training_samples_only(root):
    requests = [s.request for s in samples(root[0]) if s.request]
    cuts = develop._cuts(requests, 300)
    assert len(cuts) == 2 and cuts[0] < cuts[1]
    assert develop._cuts(requests[:0], 300) == ()
    answer = IndexProbability(RandomWalk(300), 0, volatility_cuts=cuts).predict(next(q for q in requests if q.decision_time_ns))
    assert isinstance(answer, Prediction) and answer.strata["volatility"] in ("v0", "v1", "v2")


def test_only_synthetic_data_is_accepted_and_short_periods_are_refused(tmp_path, monkeypatch):
    build(tmp_path / "short", quarters=1, days=2)
    with pytest.raises(ValueError, match="14 天"):
        develop.run(tmp_path / "short", tmp_path / "out")
    assert main(["compare", "--root", str(tmp_path / "short"), "--out", str(tmp_path / "out")]) == 1
    assert not (tmp_path / "out").exists()
    real = SimpleNamespace(manifest={"manifest": {"environment": "prod"}})
    monkeypatch.setattr(develop, "Dataset", lambda _: real)
    with pytest.raises(ValueError, match="合成"):
        develop.run(tmp_path / "short", tmp_path / "out")


def test_clean_world_has_no_gaps_and_days_are_independent():
    w = synthetic.world(quarters=2, days=2, scenarios=("normal",))
    assert set(w.scenarios.values()) == {"normal"} and len(w.plan) == 4 and all(r.result for r in w.results)
    assert synthetic.world(quarters=2, days=1, scenarios=("normal",)).ticks == w.ticks[: len(w.ticks) // 2]
    with pytest.raises(ValueError):
        synthetic.world(quarters=91)
