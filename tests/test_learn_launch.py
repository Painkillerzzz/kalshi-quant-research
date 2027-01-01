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
    from kqr.learn.sequences import SeriesPrep
    from kqr.learn.tabular import TabularPrep
    from kqr.learn.training import Tally, Targets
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
    a = demo.train(w, r, "deep", seed=r.seed, epochs=2, tally=r.tally)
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


# ---- 实际用了哪些样本、各用几次、标签是哪一版 ----


class Reader:
    """改动读取结果的读取器：change 收本次要读的切片，返回实际交出的。"""

    use = "training"

    def __init__(self, w, change):
        self.features, self.snapshot_id, self._slices, self._change = w.access.features, w.access.snapshot_id, w.access.slices, change

    def slices(self, *, sample_ids):
        return self._change(list(self._slices(sample_ids=sample_ids)))


def first(case):
    w, _, dev = case
    return w, dev.job(0, "test", params={}, seed=1)


def test_reading_a_sample_twice_or_one_not_asked_for_is_refused(case):
    w, job = first(case)
    other = w.access.get(min(job.questions))
    for change, message in ((lambda x: [x[0], *x], "重复"), (lambda x: [*x, other], "没有要求")):
        with pytest.raises(ValueError, match=message):
            Launcher(Reader(w, change), w.universe, w.states, w.outcomes, {"model": table})(job)


def test_preprocessors_and_targets_refuse_a_repeated_sample(case):
    w, _ = first(case)
    fold = demo.splits(w)[0]
    rows = list(w.access.slices(sample_ids=fold.train))
    for fit in (TabularPrep.fit, SeriesPrep.fit):
        with pytest.raises(ValueError, match="重复"):
            fit(w.access.features, [rows[0], *rows], fold.scope)
    with pytest.raises(ValueError, match="重复"):
        Targets.of(fold.scope, {}, [rows[0], *rows])


def test_training_that_is_not_fully_counted_is_refused(case):
    w, job = first(case)

    def silent(r):  # 不经登记就训练
        return table(replace(r, tally=Tally(r.targets.ids)))

    def miscounted(r):
        a, run = table(r)
        return replace(a, training_samples=a.training_samples - 1), run

    def partial_pass(r):
        next(iter(r.tally.passing([r.targets.ids[:1], r.targets.ids[1:]], ids=tuple)))
        return table(replace(r, tally=Tally(r.targets.ids)))

    for fit, message in ((silent, "没有完整"), (miscounted, "样本数"), (partial_pass, "没有完整")):
        with pytest.raises(ValueError, match=message):
            launcher(w, model=fit)(job)


def test_preprocessor_roster_is_compared_with_the_samples_read(case):
    w, job = first(case)

    def fewer(r):
        a, run = table(r)
        short = TabularPrep.fit(r.features, r.samples[1:], r.scope)
        return replace(a, preps={"static": short.to_json()}), run

    with pytest.raises(ValueError, match="预处理器 static"):
        launcher(w, model=fewer)(job)


def test_each_pass_gives_every_sample_exactly_once():
    ids = ("a", "b", "c")
    go = lambda t, *batches: list(t.passing(batches, ids=tuple))  # noqa: E731
    t = Tally(ids)
    go(t, ("c", "a"), ("b",))
    go(t, ("b",), ("a", "c"))
    assert t.settle() | {"used_sha256": ""} == {"passes": 2, "used": 3, "used_sha256": "", "skipped": {}}
    for batches, message in (((("a", "a"), ("b",)), "重复"), ((("a", "b"), ("b", "c")), "重复"), ((("a", "b"),), "缺少"), ((("a", "b", "c", "d"),), "名单外")):
        with pytest.raises(ValueError, match=message):
            go(Tally(ids), *batches)
    with pytest.raises(ValueError, match="没有完整"):
        Tally(ids).settle()
    t = Tally(ids)
    t.skip(["b"], "no_trades")
    go(t, ("c", "a"))
    assert t.settle()["used"] == 2 and t.settle()["skipped"]["no_trades"]["count"] == 1
    with pytest.raises(ValueError, match="名单外"):
        go(t, ids)
    with pytest.raises(ValueError, match="开始之后"):
        t.skip(["a"], "late")
    with pytest.raises(ValueError, match="名单外"):
        Tally(ids).skip(["x"], "typo")


@needs("torch")
def test_overlapping_loader_shards_are_caught(case):
    from torch.utils.data import DataLoader

    from kqr.learn import demo_net
    from kqr.learn.sequences import Collator

    w, _ = first(case)
    fold = demo.splits(w)[0]
    rows = list(w.access.slices(sample_ids=fold.train))
    targets = Targets.of(fold.scope, {i: w.labels[i] for i in fold.train}, rows)
    join = Collator(TabularPrep.fit(w.access.features, rows, fold.scope), SeriesPrep.fit(w.access.features, rows, fold.scope))
    loader = lambda shard: DataLoader(demo_net.SliceDataset(w.access, join, batch_size=32, targets=targets, shard=shard), batch_size=None)  # noqa: E731
    read = lambda *shards: (b for shard in shards for b in loader(shard))  # noqa: E731
    list((t := Tally(targets.ids)).passing(read((1, 2), (0, 2))))
    assert t.settle()["used"] == len(targets.ids)
    for shards, message in ((((0, 2), (1, 2), (0, 2)), "重复"), (((0, 2),), "缺少")):
        with pytest.raises(ValueError, match=message):
            list(Tally(targets.ids).passing(read(*shards)))


def test_intake_is_recorded_and_ignores_reading_order(case):
    w, job = first(case)
    a, b = (Launcher(Reader(w, change), w.universe, w.states, w.outcomes, {"model": table}) for change in (lambda x: x, lambda x: x[::-1]))
    a(job), b(replace(job, training=dict(reversed(job.training.items()))))
    a, b = a.artifacts["model"][0], b.artifacts["model"][0]
    assert a.intake == b.intake and a.version == b.version
    assert a.intake["read"] == len(job.training) and a.intake["used"] == a.training_samples and a.intake["passes"] == 1
    assert a.intake["labels_latest_ns"] == max(x.available_at_ns for e in job.training.values() for x in e.labels) <= a.cutoff_ns


def test_revised_label_of_the_same_sample_changes_the_model_version(case):
    w, job = first(case)
    i = min(job.training)

    def version(**change):
        e = job.training[i]
        run = launcher(w)
        run(replace(job, training=job.training | {i: replace(e, labels=(replace(e.labels[0], **change), *e.labels[1:]))}))
        return run.artifacts["model"][0]

    old, reissued, scalar = version(), version(evidence_id="result:revised"), version(result="scalar")
    assert old.training_digest == reissued.training_digest and len({old.version, reissued.version, scalar.version}) == 3
    assert scalar.intake["excluded"]["settlement"]["count"] == 1 + old.intake["excluded"].get("settlement", {"count": 0})["count"]
    with pytest.raises(ValueError, match="标签"):
        version(available_at_ns=job.fold.fit_time_ns + 1)


def test_training_slice_that_differs_from_the_frozen_request_is_refused(case):
    w, job = first(case)
    i = min(job.training)
    e = job.training[i]
    k = next(k for k, f in enumerate(e.request.features) if f.value is not None)
    features = list(e.request.features)
    features[k] = replace(features[k], value=12_345.0)
    with pytest.raises(ValueError, match="训练样本.*请求"):
        launcher(w)(replace(job, training=job.training | {i: replace(e, request=replace(e.request, features=tuple(features)))}))
