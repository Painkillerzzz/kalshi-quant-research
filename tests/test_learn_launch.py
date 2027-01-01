"""开发集每轮的任务直接训练模型并交回评分。三域、表格与深度两条路径，全部为合成数据。"""

import json
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import pytest
from learn_samples import HAVE, needs

pytestmark = needs("numpy")
if HAVE["numpy"]:
    from kqr.learn import demo
    from kqr.learn.launch import Launcher, state_of, table
    from kqr.learn.predictions import Base, stack
    from kqr.models.interface import Abstention, Label
    from kqr.research.devset import Sample, describe, freeze
    from kqr.research.experiment import Experiment
    from kqr.research.registry import Registry

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ["btc15m", "weather_high", "nba_game"]


class Labels:
    def __init__(self, found):
        self._found = found

    def known_at(self, ids, *, exploratory=False):
        return {i: max(x.available_at_ns for x in self._found[i]) for i in ids}

    def scorer(self, known_by_ns, *, exploratory=False):
        return lambda ids: {i: self._found[i] for i in ids if max(x.available_at_ns for x in self._found[i]) <= known_by_ns}


@pytest.fixture(scope="module", params=DOMAINS)
def case(request, tmp_path_factory):
    w = demo.build(request.param, seed=0)
    row = json.loads((ROOT / "research/examples/experiments.synthetic.json").read_text(encoding="utf-8"))["experiments"][1]
    series = sorted({u.series_ticker for u in w.universe.values()})
    row |= {"baselines": ["no_trade", "table"], "split": asdict(w.plan), "scope": row["scope"] | {"series": series}}
    e, root = Experiment.from_dict(row), tmp_path_factory.mktemp("registry")
    slices = list(w.access.slices())
    samples = [Sample.from_universe(w.universe[s.sample.sample_id], demo.request(w, s)) for s in slices]
    with Registry(root / "r.sqlite", sealed=root / "sealed") as registry:
        registry.register(e)
        yield w, registry, freeze(registry, e.experiment_id, samples, Labels({s.sample.sample_id: demo.example(w, s).labels for s in slices}))


def deep(w, r):
    a = demo.train(w, r, "deep", seed=r.seed, epochs=1)
    return a, partial(demo.predict, a)


def launcher(w, **fits):
    return Launcher(w.access, w.universe, w.states, w.outcomes, fits or {"model": table})


def test_every_fold_is_trained_answered_and_scored(case):
    w, registry, dev = case
    run = launcher(w, model=partial(deep, w) if HAVE["torch"] else table, table=table)
    report = describe(registry, dev, run, params={}, seed=1, code_commit="test")
    assert report["universe"]["common_coverage"] == 1 and {len(x) for x in run.artifacts.values()} == {len(dev.allocations)}
    assert {a.fold for a in run.artifacts["table"].values()} == {a.fold.index for a in dev.allocations}


def test_fitting_reads_only_this_folds_training_and_questions(case):
    w, _, dev = case
    asked = []

    class Watched:
        use = "training"
        features, snapshot_id = w.access.features, w.access.snapshot_id

        def slices(self, *, sample_ids):
            asked.append(set(sample_ids))
            return w.access.slices(sample_ids=sample_ids)

    job = dev.job(0, "test", params={}, seed=1)
    Launcher(Watched(), w.universe, w.states, w.outcomes, {"model": table})(job)
    assert asked == [set(job.training), set(job.questions)]


def test_rows_of_all_folds_stack_without_further_registration(case):
    w, _, dev = case
    run = launcher(w)
    jobs = [dev.job(a.fold.index, "test", params={}, seed=1) for a in dev.allocations]
    for job in jobs:
        run(job)
    ids = [i for job in jobs for i in job.questions]
    base = Base(run.rows["model"], [q for job in jobs for q in job.questions.values()], "settlement", w.states, w.outcomes, run.artifacts["model"])
    x = stack([base], [w.access.get(i) for i in ids], universe=[w.universe[i] for i in ids], features=w.access.features, splits=run.splits())
    assert x.shape == (len(ids), len(w.states))


def test_a_request_from_another_snapshot_is_refused(case):
    w, _, dev = case
    job = dev.job(0, "test", params={}, seed=1)
    i, k = next((i, k) for i, q in job.questions.items() for k, f in enumerate(q.features) if f.value is not None)
    features = list(job.questions[i].features)
    features[k] = replace(features[k], value=12_345.0)
    with pytest.raises(ValueError, match="请求"):
        launcher(w)(replace(job, questions=job.questions | {i: replace(job.questions[i], features=tuple(features))}))


def test_declared_features_lead_to_abstention_with_the_reason(case):
    w, _, dev = case
    job = dev.job(0, "test", params={}, seed=1)
    rows = {s.sample.sample_id: s for s in w.access.slices(sample_ids={*job.training, *job.questions})}
    missing = lambda ids: {name: {i for i in ids for v in rows[i].values if v.name == name and v.value is None} for name in (v.name for v in rows[min(ids)].values)}  # noqa: E731
    name, expected = max(missing(job.questions).items(), key=lambda x: len(x[1]))
    assert expected
    run = Launcher(w.access, w.universe, w.states, w.outcomes, {"model": table}, required=(name,))
    answers = run(job)["model"]
    refused = {i: a.reason for i, a in answers.items() if isinstance(a, Abstention)}
    assert refused.keys() == expected and all(x.startswith(f"missing:{name}:") and not x.endswith(":") for x in refused.values()) and answers.keys() == job.questions.keys()
    assert run.artifacts["model"][0].training_samples == len(job.training.keys() - missing(job.training)[name])
    assert not any(isinstance(a, Abstention) for a in launcher(w)(job)["model"].values())
    with pytest.raises(ValueError, match="不在清单"):
        Launcher(w.access, w.universe, w.states, w.outcomes, {"model": table}, required=("typo",))


def test_access_opened_for_another_use_is_refused(case):
    w, _, dev = case

    class Local(demo.Memory):
        use = "local_use"

    with pytest.raises(PermissionError, match="训练用途"):
        Launcher(Local(w.access.features, w.access.rows), w.universe, w.states, w.outcomes, {"model": table})(dev.job(0, "test", params={}, seed=1))


def test_missing_slices_and_mismatched_artifacts_are_refused(case):
    w, _, dev = case
    job, later = (dev.job(k, "test", params={}, seed=1) for k in (0, len(dev.allocations) - 1))
    gone = min(job.training)
    partial_access = demo.Memory(w.access.features, tuple(s for s in w.access.slices() if s.sample.sample_id != gone))
    with pytest.raises(ValueError, match="读不到"):
        Launcher(partial_access, w.universe, w.states, w.outcomes, {"model": table})(job)
    if later.fold.index != job.fold.index:
        kept = {}
        launcher(w, model=lambda r: kept.setdefault("x", table(r)))(later)
        with pytest.raises(ValueError, match="不是由这一轮"):
            launcher(w, model=lambda r: kept["x"])(job)


def test_state_follows_labels_and_abnormal_results_are_not_targets():
    label = lambda t, r: Label(t, r, "e", "V1", 1)  # noqa: E731
    named = ("a", ("A",)), ("b", ("B",)), ("neither", ())
    assert [state_of(named, [label("A", x), label("B", y)]) for x, y in (("yes", "no"), ("no", "yes"), ("no", "no"))] == [0, 1, 2]
    assert state_of(named, [label("A", "scalar"), label("B", "no")]) is None
    assert state_of(named, [label("A", "yes"), label("B", "yes")]) is None  # 不在状态表内的结算组合
    with pytest.raises(ValueError, match="无法区分"):
        state_of((("a", ("A",)), ("b", ("A",))), [label("A", "yes")])
