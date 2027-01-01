"""KXBTC15M 三个模型的同样本对照。全部为合成数据，只核对接入是否正确。"""

import contextlib
import json
import shutil
import sqlite3
from collections import Counter
from dataclasses import replace
from functools import cache
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest
from helpers import btc15m_samples_read_once

from kqr.models.btc15m.adapter import IndexProbability
from kqr.models.btc15m.baselines import RandomWalk
from kqr.models.btc15m.paths import PathSimulation
from kqr.models.btc15m.inputs import SECOND, Strike, Window15m
from kqr.models.interface import Abstention, Prediction
from kqr.data.store import Dataset, DatasetInvalid
from kqr.data.vault import Vault, write_labels
from kqr.research.devset import freeze, handout
from kqr.research.registry import Registry
from kqr.research.splits import folds
from kqr.samples.btc15m import develop, synthetic
from kqr.samples.btc15m.__main__ import main, make
from kqr.samples.btc15m.labels import write_settled
from kqr.samples.btc15m.slices import Spec, label_rows

KINDS = ("normal", "strike_late", "unobserved", "closed_early", "unsettled", "index_gap_in_window", "book_break")
FAST = develop.PARAMS | {"paths": "20"}


@cache
def read(path):
    return develop.samples(Dataset(path / "dataset"))


def samples(path):
    return read(path)[0]


def restored(path, sample):
    return read(path)[1][sample.request.digest()]


@pytest.fixture(scope="module", autouse=True)
def samples_read_once():
    with btc15m_samples_read_once():
        yield


def build(path, **kw):
    make(path, **kw)
    return synthetic.world(**kw)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    path = tmp_path_factory.mktemp("btc") / "data"
    return path, build(path, days=14, quarters=len(KINDS), scenarios=KINDS)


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
    asked = {s.decision_time_ns: restored(path, s) for s in samples(path) if s.group_id == f"KXBTC15M@{close // SECOND}"}
    assert len(asked) == 7
    for t, q in asked.items():
        m = q.markets[0]
        whole, cents = m.floor_strike_raw.split(".")
        window = Window15m(m.ticker, close - 900 * SECOND, close, Strike(int(whole + cents), m.available_at_ns, "metadata", "k"))
        raw = walk.predict(window, [x for x in w.ticks if abs(x.second - close // SECOND) < 2000], t)
        assert IndexProbability(walk, 0).predict(q).p_yes(m.ticker) == raw.probability


def test_frozen_request_lists_every_input_and_answers_keep_the_probability(root):
    """冻结的请求列出切片的全部特征与序列；既有模型照旧只用指数与盘口，概率、区间与分层不变，证据都能在冻结的请求里找到。"""
    path, _ = root
    d, (rows, inner) = Dataset(path / "dataset"), read(path)
    names = {f.name for f in d.features.features} | {q.name for q in d.features.sequences}
    told = Counter()
    for model in (IndexProbability(RandomWalk(300), 0, volatility_cuts=(1e-5, 2e-5)), develop.MidProbability(develop.MarketMid(900 * SECOND), 0)):
        bound = develop.OnSlice(model, inner, d.features.feature_version)
        for s in rows:
            if s.request is None:
                continue
            assert names <= {f.name for f in s.request.features}
            was, now = model.predict(inner[s.request.digest()]), bound.predict(s.request)
            now.check(s.request)
            told[type(now).__name__, bool(now.evidence_ids)] += 1
            if isinstance(was, Prediction):
                assert (now.states, now.intervals, now.strata, now.interval_level) == (was.states, was.intervals, was.strata, was.interval_level) and now.evidence_ids
            else:
                assert now.reason == was.reason
    assert told["Prediction", True] and told["Abstention", False]
    with pytest.raises(KeyError):
        bound.predict(replace(s.request, features=s.request.features[1:]))


def test_every_planned_row_is_a_sample_and_unpublished_strike_is_abstained_not_dropped(root):
    path, w = root
    rows = samples(path)
    assert len(rows) == len(w.plan) * 7
    why = {s.excluded for s in rows}
    assert why == {None, "unobserved_listing", "closed_early"}
    late = next(c for c, k in w.scenarios.items() if k == "strike_late")
    early = next(s for s in rows if s.group_id == f"KXBTC15M@{late // SECOND}" and s.decision_time_ns == late - 840 * SECOND)
    answer = IndexProbability(RandomWalk(300), 0).predict(restored(path, early))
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
    assert u["market_decisions"] == len(report["folds"]) * 2 * len(KINDS) * 7
    assert set(u["not_scorable"]) == {"unsettled", "excluded:unobserved_listing", "excluded:closed_early"}
    assert report["withheld"] == {"blind": 2 * len(KINDS) * 7, "outside_period": len(KINDS) * 7}  # 盲测两天，另有盲测前隔离一天
    rows = pq.read_table(out / "scorer/predictions.parquet").to_pylist()
    for f in report["folds"]:  # 每轮拟合方拿到的待答请求，就是各模型作答的那些
        handed = [json.loads(x)["sample_id"] for x in (out / f"fit/fold-{f['fold']}/questions.jsonl").read_text().splitlines()]
        assert sorted(handed) == sorted(r["sample_id"] for r in rows if (r["fold"], r["model"]) == (f["fold"], "model"))
    by_model = {m: {r["sample_id"] for r in rows if r["model"] == m} for m in report["models"]}
    assert len({frozenset(v) for v in by_model.values()}) == 1 and len(rows) == 3 * len(by_model["model"])
    assert all((r["p_yes"] is None) == (r["abstained"] is not None) for r in rows) and {r["mode"] for r in rows} == {"offline"}


def registered(path):
    """登记库中与结算无关的部分：登记的实验、开发集范围，以及每次评估所依据的各模型作答摘要。"""
    with contextlib.closing(sqlite3.connect(path)) as db:
        rows = [(kind, json.loads(body)) for kind, body in db.execute("SELECT kind, body FROM log ORDER BY seq")]
    return [(kind, body["evidence"] if kind == "finish" else body) for kind, body in rows if kind in ("experiment", "dev_open", "finish")]


def test_predictions_do_not_change_when_outcomes_change(root, done, tmp_path, monkeypatch):
    monkeypatch.setattr(develop, "PARAMS", FAST)
    _, w = root
    flipped = replace(w, results=tuple(replace(r, result={"yes": "no", "no": "yes"}.get(r.result)) for r in w.results))
    shutil.copytree(root[0], tmp_path / "data", ignore=shutil.ignore_patterns("labels"))
    write_settled(tmp_path / "data/labels", Dataset(root[0] / "dataset").snapshot_id, label_rows("synthetic", flipped.plan, flipped.contracts(), flipped.results), flipped.contracts())
    monkeypatch.setattr(develop, "samples", develop.samples.uncached)  # 这一遍不走用例共用的样本，与走缓存的 done 比，作答、放弃与请求摘要逐条相同
    report = develop.run(tmp_path / "data", tmp_path / "out")
    assert report["predictions_sha256"] == done[1]["predictions_sha256"]
    assert report["models"]["random_walk"]["log_loss"] != done[1]["models"]["random_walk"]["log_loss"]
    old, new = (registered(x / "scorer/registry.sqlite") for x in (done[0], tmp_path / "out"))
    assert old == new and [k for k, _ in old].count("finish") == 2


def scene(root, group):
    return root[1].scenarios[int(group.split("@")[1]) * SECOND]


def handed(out, fold):
    """第 fold 轮交给拟合方的训练、验证与待答内容。"""
    return {n: [json.loads(x) for x in (out / f"fit/fold-{fold}/{n}.jsonl").read_text().splitlines()] for n in ("train", "validation", "questions")}


def test_seven_times_of_one_contract_stay_on_one_side_of_every_fold(root, done):
    """PM #132：同一合约的七个时点不跨组。入选的合约七个时点同进同出，训练、验证、待答三处没有共同的合约。"""
    for f in done[1]["folds"]:
        parts = {n: Counter(r["group_id"] for r in rows) for n, rows in handed(done[0], f["fold"]).items()}
        assert all(parts.values()) and sum(len(c) for c in parts.values()) == len(set().union(*parts.values()))
        short = {g for c in parts.values() for g, n in c.items() if n != 7}
        whole = {g for c in parts.values() for g, n in c.items() if n == 7}
        assert whole and {scene(root, g) for g in short} <= {"closed_early", "unobserved"}  # 这两种有未入选的时点，由排除原因计数


def test_samples_without_a_book_stay_in_the_denominator(root, done):
    """PM #132：缺盘口的样本保留在分母。收盘前 130 至 40 秒没有盘口，120 与 60 秒两个时点照样出题，市场中价放弃并写明原因。"""
    rows = pq.read_table(done[0] / "scorer/predictions.parquet").to_pylist()
    close = {s.sample_id: (s.group_id, int(s.group_id.split("@")[1]) * SECOND - s.decision_time_ns) for s in samples(root[0])}
    cut = [r for r in rows if scene(root, close[r["sample_id"]][0]) == "book_break" and close[r["sample_id"]][1] in (120 * SECOND, 60 * SECOND)]
    mid = [r for r in cut if r["model"] == "market_mid"]
    assert len(mid) == 2 * 2 * len(done[1]["folds"]) and {r["abstained"] for r in mid} == {"invalid_book"}
    assert all(r["p_yes"] is not None for r in cut if r["model"] == "random_walk")  # 指数模型照常作答，缺的只是盘口
    u = done[1]["universe"]
    assert u["planned"] == u["market_decisions"] == len(done[1]["folds"]) * 2 * len(KINDS) * 7


def hand_out(path, labels, out):
    """只做到交给拟合方为止，不运行模型。"""
    d = Dataset(path / "dataset")
    e = develop.synthetic_experiment(develop.split(d.manifest["manifest"]["start_ns"] + 900 * SECOND, 14), 1)
    (out / "fit").mkdir(parents=True)
    with Registry(out / "r.sqlite", sealed=out / "sealed") as registry:
        registry.register(e)
        dev = freeze(registry, e.experiment_id, develop.shared_scope(samples(path), e.split), Vault(labels, d.universe()))
        for k in (0, 1):
            handout(dev, k, out / f"fit/fold-{k}", code_commit="A")


def test_later_settlements_do_not_change_what_a_fold_is_given(root, done, tmp_path):
    """PM #132：第一轮训练截止后才公布的结算全部翻转，该轮训练内容逐字节不变；
    测试段开始后才公布的全部翻转，连验证与待答也不变，晚一轮的验证标签则随之改变。"""
    path, w = root
    m = Dataset(path / "dataset").manifest["manifest"]
    first = folds(develop.synthetic_experiment(develop.split(m["start_ns"] + 900 * SECOND, 14), 1).split)[0]

    def same(name, since_ns):
        later = {r.ticker for r in w.results if r.known_at_ns is None or r.known_at_ns > since_ns}
        assert 0 < len(later) < len(w.results)
        flipped = replace(w, results=tuple(replace(r, result={"yes": "no", "no": "yes"}.get(r.result)) if r.ticker in later else r for r in w.results))
        write_labels(tmp_path / f"{name}-labels", label_rows("synthetic", flipped.plan, flipped.contracts(), flipped.results))
        hand_out(path, tmp_path / f"{name}-labels", tmp_path / name)
        return {(k, n) for k in (0, 1) for n in ("train", "validation", "questions") if handed(tmp_path / name, k)[n] == handed(done[0], k)[n]}
    fitted = same("fit", first.fit_time_ns)
    assert (0, "train") in fitted and (0, "validation") not in fitted  # 验证标签本来就在训练截止之后公布
    used = same("test", first.test.start_ns)
    assert {(0, "train"), (0, "validation"), (0, "questions"), (1, "questions")} <= used and (1, "validation") not in used


def test_strata_come_from_training_samples_only(root):
    requests = list(read(root[0])[1].values())
    cuts = develop._cuts(requests, 300, 1)
    assert len(cuts) == 2 and cuts[0] < cuts[1]
    assert develop._cuts(requests[:0], 300, 1) == ()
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


def test_a_window_longer_than_the_stored_index_is_refused_before_registration(root, tmp_path, monkeypatch):
    """切片只带 600 步指数。窗口放不下时不能静默缩短，也不能让每个样本都以历史不足放弃。"""
    monkeypatch.setattr(develop, "PARAMS", FAST | {"vol_window_s": "900"})
    with pytest.raises(ValueError, match="905 秒.*600 步"):
        develop.run(root[0], tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(("window", "step", "history", "block"), [(w, s, 570, b) for w in (300, 570) for s in (1, 5, 15) for b in (15, 30)])
def test_every_configuration_in_the_design_fits_the_stored_index(window, step, history, block):
    """取值与 research/experiments/btc15m.md 的参数网格相同。最新秒值恰晚到上限时，窗口起点仍在 600 步之内。"""
    models = RandomWalk(window, vol_step_s=step), PathSimulation(window, history, block, 4000, seed=1, vol_step_s=step)
    develop.check_lookback(models, Spec().index_steps)
    need = max(m.lookback_s for m in models)
    develop.check_lookback(models, need + 1)  # 两端都要：窗口 n 个收益须有 n + 1 个秒值
    with pytest.raises(ValueError, match=f"{need} 秒"):
        develop.check_lookback(models, need)


def test_common_scores_are_counted_by_status_sample_by_sample():
    """BTC-180-06：缺答、未结算与被排除的都不计；样本翻倍后各状态也翻倍，与逐个核对相同。"""
    for copies in (1, 2):
        ids = [f"{i}-{k}" for i in range(copies) for k in ("a", "b", "c", "unanswered", "unsettled")]  # 被排除的没有请求，不在预测表里
        status = {i: "proposed" if i.endswith("b") else "mapped" for i in [*ids, "excluded"]}
        record = [{"sample_id": i, "model": m, "p_yes": None if i.endswith("unanswered") and m == "y" else 0.5} for i in ids for m in ("x", "y", "z")]
        dev = SimpleNamespace(opening=SimpleNamespace(sealed=[(10, 20)]), experiment=SimpleNamespace(scope=SimpleNamespace(exploratory=True)))
        vault = SimpleNamespace(scorer=lambda by, *, exploratory: lambda asked: {i: () for i in asked if by == 9 and not i.endswith("unsettled")})
        assert develop.scored_status(dev, vault, record, status, 3 * copies) == {"mapped": 2 * copies, "proposed": copies}
        with pytest.raises(ValueError, match="共同评分合计"):
            develop.scored_status(dev, vault, record, status, 3 * copies + 1)


def launched(root, **params):
    """经实际启动路径拟合一轮：(各模型, 随机游走的概率)。训练与待答样本固定，只换参数。"""
    asked = {s.sample_id: s.request for s in samples(root[0]) if s.request and scene(root, s.group_id) == "normal"}
    first = dict(list(asked.items())[:14])
    job = SimpleNamespace(fold=SimpleNamespace(index=0, fit_time_ns=0), params=FAST | params, seed=1, training={i: SimpleNamespace(request=q) for i, q in asked.items()}, questions=first)
    fitted = {}
    version = next(iter(asked.values())).feature_version
    given = develop.launcher(develop.Convention("half_up", "close_exclusive"), version, read(root[0])[1], [], fitted)(job)["random_walk"]
    return {n: m.model for n, m in fitted[0].items()}, [given[i].p_yes(q.markets[0].ticker) for i, q in first.items()]


def test_every_configuration_in_the_design_reaches_the_models_it_names(root):
    """BTC-180-03：六组波动与两组路径配置都从启动路径走一遍。窗口、步长与块长确实到了模型和分层，各组版本、概率互不相同。"""
    walks = {(w, s): launched(root, vol_window_s=str(w), vol_step_s=str(s), history_s="570", block_s="15") for w in (300, 570) for s in (1, 5, 15)}
    for (w, s), (models, p) in walks.items():
        walk, paths = models["random_walk"], models["model"]
        assert (walk.core.vol_window_s, walk.core.vol_step_s, paths.core.vol_window_s, paths.core.vol_step_s, paths.core.history_s) == (w, s, w, s, 570)
        requests = [restored(root[0], q) for q in samples(root[0]) if q.request and scene(root, q.group_id) == "normal"]
        assert walk.volatility_cuts == paths.volatility_cuts == develop._cuts(requests, w, s) != ()
        direct = [IndexProbability(RandomWalk(w, s, convention=walk.core.convention), 0).predict(q).p_yes(q.markets[0].ticker) for q in requests[:14]]
        assert p == direct
    assert len({m["random_walk"].card.model_version for m, _ in walks.values()}) == len({tuple(p) for _, p in walks.values()}) == len({m["random_walk"].volatility_cuts for m, _ in walks.values()}) == 6
    blocks = [launched(root, history_s="570", block_s=b)[0]["model"] for b in ("15", "30")]
    assert [m.core.block_s for m in blocks] == [15, 30] and blocks[0].card.model_version != blocks[1].card.model_version


def test_clean_world_has_no_gaps_and_days_are_independent():
    w = synthetic.world(quarters=2, days=2, scenarios=("normal",))
    assert set(w.scenarios.values()) == {"normal"} and len(w.plan) == 4 and all(r.result for r in w.results)
    assert synthetic.world(quarters=2, days=1, scenarios=("normal",)).ticks == w.ticks[: len(w.ticks) // 2]
    with pytest.raises(ValueError):
        synthetic.world(quarters=91)


def test_the_kept_samples_equal_a_fresh_read_and_damaged_files_are_refused(tmp_path):
    """PM G0-CI-176-02：本文件的用例共用已解析的样本，所以另以不走缓存的读法核对：内容相同；文件损坏则打不开，轮不到缓存。"""
    make(tmp_path / "a", days=1, quarters=2, scenarios=("normal", "unobserved"))
    d = Dataset(tmp_path / "a/dataset")
    kept, asked = develop.samples(d)
    kept.append(None)
    asked.clear()  # 调用方改动自己那份，不影响下一次
    assert develop.samples(d) == develop.samples.uncached(d) and {s.excluded for s in develop.samples(d)[0]} == {None, "unobserved_listing"}
    for p in sorted((tmp_path / "a/dataset").rglob("*.parquet")):
        whole = p.read_bytes()
        p.write_bytes(whole[: len(whole) // 2] + bytes([whole[len(whole) // 2] ^ 1]) + whole[len(whole) // 2 + 1 :])
        with pytest.raises(DatasetInvalid):  # 每次打开都逐文件核对摘要，先于缓存，所以缓存遮不住损坏
            Dataset(tmp_path / "a/dataset")
        p.write_bytes(whole)
