"""表格基线接进 KXBTC15M 的同一份对照。全部为合成数据，只核对接入是否正确。须装可选依赖。"""

import json
import shutil
from collections import defaultdict
from dataclasses import replace

import pytest
from helpers import btc15m_samples_read_once
from learn_samples import HAVE, needs

pytestmark = needs("numpy", "pyarrow")
if HAVE["numpy"] and HAVE["pyarrow"]:
    import pyarrow.parquet as pq

    from kqr.data.store import Dataset
    from kqr.learn.launch import Launcher
    from kqr.research.splits import folds
    from kqr.samples.btc15m import develop, synthetic
    from kqr.samples.btc15m.__main__ import make
    from kqr.samples.btc15m.labels import write_settled
    from kqr.samples.btc15m.slices import label_rows

KINDS = ("normal", "strike_late", "book_break")


@pytest.fixture(scope="module", autouse=True)
def read_once():
    with btc15m_samples_read_once():
        yield


@pytest.fixture(scope="module", autouse=True)
def few_paths():
    with pytest.MonkeyPatch.context() as m:
        m.setattr(develop, "PARAMS", develop.PARAMS | {"paths": "20"})
        yield


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    path = tmp_path_factory.mktemp("btc") / "data"
    given = {"days": 14, "quarters": len(KINDS), "scenarios": KINDS}
    make(path, **given)
    return path, synthetic.world(**given)


def answers(out):
    kept = defaultdict(dict)
    for r in pq.read_table(out / "scorer/predictions.parquet").to_pylist():
        kept[r["model"]][r["fold"], r["sample_id"]] = r
    return kept


@pytest.fixture(scope="module")
def done(root, tmp_path_factory):
    at = tmp_path_factory.mktemp("run")
    return (at / "with", develop.run(root[0], at / "with", table=True)), (at / "without", develop.run(root[0], at / "without"))


def test_table_answers_the_same_frozen_questions_and_changes_nothing_else(done):
    (out, report), (bare, plain) = done
    given, before = answers(out), answers(bare)
    table = given.pop(develop.TABLE)
    assert given == before and develop.TABLE not in plain["models"]  # 三个既有模型逐行相同
    assert {k: r["request_sha256"] for k, r in table.items()} == {k: r["request_sha256"] for k, r in before["model"].items()}
    assert {m["n"] for m in report["models"].values()} == {report["universe"]["common_scored"]} and report["models"].keys() == plain["models"].keys() | {develop.TABLE}
    assert len({r["model_version"] for r in table.values()}) == len(report["folds"])  # 每轮各训练一个
    for f in report["folds"]:
        assert {r["train_cutoff_ns"] for r in table.values() if r["fold"] == f["fold"]} == {r["train_cutoff_ns"] for r in before["model"].values() if r["fold"] == f["fold"]}


def test_registered_attempt_names_the_table_and_its_only_configuration(done):
    (_, report), (_, plain) = done
    assert report["params"] == develop.PARAMS | develop.TABLE_PARAMS and plain["params"] == develop.PARAMS
    plan = develop.split(synthetic.START_S * 10**9, 14)
    e = develop.synthetic_experiment(plan, 1, develop.PARAMS | develop.TABLE_PARAMS)
    assert develop.TABLE in e.baselines and e.configurations == 1
    assert develop.TABLE not in develop.synthetic_experiment(plan, 1).baselines


def test_only_an_unpublished_strike_makes_the_table_abstain(root, done):
    """目标价未公布时各模型都放弃；缺盘口时中价放弃，表格照常作答并用缺失列标明。"""
    given = answers(done[0][0])
    gone = {k for k, r in given[develop.TABLE].items() if r["abstained"]}
    assert gone and {given[develop.TABLE][k]["abstained"] for k in gone} == {"missing:strike:strike_pending"}
    assert {given["random_walk"][k]["abstained"] for k in gone} == {"strike_not_visible"}
    assert any(r["abstained"] == "invalid_book" and given[develop.TABLE][k]["p_yes"] is not None for k, r in given["market_mid"].items())


def test_table_sees_no_label_known_after_its_cutoff(root, done, tmp_path):
    """第一轮截止之后才公布的结算全部翻转：第一轮的模型与概率逐条不变；第二轮训练用到其中一部分，随之改变。"""
    path, w = root
    d = Dataset(path / "dataset").manifest["manifest"]
    first = folds(develop.synthetic_experiment(develop.split(d["start_ns"] + 900 * 10**9, 14), 1).split)[0]
    flip = lambda r: replace(r, result={"yes": "no", "no": "yes"}.get(r.result)) if r.known_at_ns and r.known_at_ns > first.fit_time_ns else r  # noqa: E731
    shutil.copytree(path, tmp_path / "data", ignore=shutil.ignore_patterns("labels"))
    write_settled(tmp_path / "data/labels", Dataset(path / "dataset").snapshot_id, label_rows("synthetic", w.plan, w.contracts(), [flip(r) for r in w.results]), w.contracts())
    develop.run(tmp_path / "data", tmp_path / "out", table=True)
    was, now = (answers(x)[develop.TABLE] for x in (done[0][0], tmp_path / "out"))
    versions = lambda rows, fold: {r["model_version"] for (k, _), r in rows.items() if k == fold}  # noqa: E731
    same = lambda fold: {i: r["p_yes"] for (k, i), r in was.items() if k == fold} == {i: r["p_yes"] for (k, i), r in now.items() if k == fold}  # noqa: E731
    assert same(0) and not same(1) and versions(was, 1) != versions(now, 1)


def test_mapping_status_never_reaches_the_weights(tmp_path, monkeypatch):
    """待核准的样本可以训练，模型随之标为探索；映射状态一列不进权重。"""
    kept = []
    call = Launcher.__call__

    def watched(self, job):
        out = call(self, job)
        kept.append(self.results(job).artifacts[develop.TABLE][job.fold.index])
        return out

    monkeypatch.setattr(Launcher, "__call__", watched)
    make(tmp_path / "data", days=14, quarters=1, scenarios=("normal",), mapping="proposed")
    report = develop.run(tmp_path / "data", tmp_path / "out", table=True)
    assert report["exploratory"] is True and kept and all(a.exploratory for a in kept)
    for a in kept:
        columns = a.preps["static"]["columns"]
        assert "mapping_status" in {c["name"] for c in columns}
        assert a.arrays["w"].shape[0] == 2 * (len(columns) - 1) + 1  # 其余每列一个值、一个缺失标记，另有截距
    assert json.loads((tmp_path / "out/scorer/report.json").read_text())["mapping_status"] == {"proposed": 98}
