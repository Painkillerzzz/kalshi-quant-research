"""开发集每轮的任务直接训练模型并交回评分。三域、表格与深度两条路径，全部为合成数据。"""

import copy
import json
import pickle
import warnings
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import pytest
from learn_samples import HAVE, needs

pytestmark = needs("numpy")
if HAVE["numpy"]:
    import numpy as np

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
LABELS = "labels-v1"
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


def deep(r):
    a = demo.fit_round(r, "deep", epochs=2)  # 只用 Round 给的内容，不碰 World
    return a, partial(demo.predict, a)


def launcher(w, **fits):
    return Launcher(w.access, w.universe, w.states, w.outcomes, fits or {"model": table}, LABELS)


def test_every_fold_is_trained_answered_and_scored(case):
    w, registry, dev = case
    run = launcher(w, model=deep if HAVE["torch"] else table, table=table)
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
    Launcher(Watched(), w.universe, w.states, w.outcomes, {"model": table}, LABELS)(job)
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
    run = Launcher(w.access, w.universe, w.states, w.outcomes, {"model": table}, LABELS, required=(name,))
    answers = run(job)["model"]
    refused = {i: a.reason for i, a in answers.items() if isinstance(a, Abstention)}
    assert refused.keys() == expected and all(x.startswith(f"missing:{name}:") and not x.endswith(":") for x in refused.values()) and answers.keys() == job.questions.keys()
    assert run.artifacts["model"][0].training_samples == len(job.training.keys() - missing(job.training)[name])
    assert not any(isinstance(a, Abstention) for a in launcher(w)(job)["model"].values())
    with pytest.raises(ValueError, match="不在清单"):
        Launcher(w.access, w.universe, w.states, w.outcomes, {"model": table}, LABELS, required=("typo",))


def test_access_opened_for_another_use_is_refused(case):
    w, _, dev = case

    class Local(demo.Memory):
        use = "local_use"

    with pytest.raises(PermissionError, match="训练用途"):
        Launcher(Local(w.access.features, w.access.rows), w.universe, w.states, w.outcomes, {"model": table}, LABELS)(dev.job(0, "test", params={}, seed=1))


def test_missing_slices_and_mismatched_artifacts_are_refused(case):
    w, _, dev = case
    job, later = (dev.job(k, "test", params={}, seed=1) for k in (0, len(dev.allocations) - 1))
    gone = min(job.training)
    partial_access = demo.Memory(w.access.features, tuple(s for s in w.access.slices() if s.sample.sample_id != gone))
    with pytest.raises(ValueError, match="读不到"):
        Launcher(partial_access, w.universe, w.states, w.outcomes, {"model": table}, LABELS)(job)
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
            Launcher(Reader(w, change), w.universe, w.states, w.outcomes, {"model": table}, LABELS)(job)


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
        return table(replace(r, tally=Tally(r.targets.lookup())))

    def miscounted(r):
        a, run = table(r)
        return replace(a, training_samples=a.training_samples - 1), run

    def partial_pass(r):
        rows = [(i, *v) for i, v in r.targets.lookup().items()]
        next(iter(r.tally.passing([rows[:1], rows[1:]], read=columns)))
        return table(replace(r, tally=Tally(r.targets.lookup())))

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


def columns(rows):
    return zip(*rows, strict=True)


def test_each_pass_gives_every_sample_exactly_once():
    want = {"a": (0, 0.5), "b": (1, 0.5), "c": (1, 1.0)}
    go = lambda t, *batches: list(t.passing([[(i, *want.get(i, (0, 1.0))) for i in b] for b in batches], read=columns))  # noqa: E731
    t = Tally(want)
    go(t, "ca", "b")
    go(t, "b", "ac")
    got = t.settle()
    assert (got["passes"], got["used"], got["skipped"]) == (2, 3, {})
    for batches, message in ((("aa", "b"), "重复"), (("ab", "bc"), "重复"), (("ab",), "缺少"), (("abcd",), "名单外")):
        with pytest.raises(ValueError, match=message):
            go(Tally(want), *batches)
    with pytest.raises(ValueError, match="没有完整"):
        Tally(want).settle()
    t = Tally(want)
    t.skip(["b"], "no_trades")
    go(t, "ca")
    assert t.settle()["used"] == 2 and t.settle()["skipped"]["no_trades"]["count"] == 1
    with pytest.raises(ValueError, match="名单外"):
        go(t, "abc")
    with pytest.raises(ValueError, match="开始之后"):
        t.skip(["a"], "late")
    with pytest.raises(ValueError, match="名单外"):
        Tally(want).skip(["x"], "typo")


def test_a_pass_with_other_targets_or_weights_is_refused():
    want = {"a": (0, 0.5), "b": (1, 1 / 3)}
    for changed, message in (({"a": (1, 0.5)}, "目标"), ({"b": (1, 1.0)}, "权重")):
        with pytest.raises(ValueError, match=message):
            Tally(want).whole(*columns((i, *v) for i, v in (want | changed).items()))
    Tally(want).whole(("a", "b"), (0, 1), (0.5, float.fromhex("0x1.555556p-2")))  # 单精度的三分之一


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
    list((t := Tally(targets.lookup())).passing(read((1, 2), (0, 2))))
    assert t.settle()["used"] == len(targets.ids)
    for shards, message in ((((0, 2), (1, 2), (0, 2)), "重复"), (((0, 2),), "缺少")):
        with pytest.raises(ValueError, match=message):
            list(Tally(targets.lookup()).passing(read(*shards)))


def test_intake_is_recorded_and_ignores_reading_order(case):
    w, job = first(case)
    a, b = (Launcher(Reader(w, change), w.universe, w.states, w.outcomes, {"model": table}, LABELS) for change in (lambda x: x, lambda x: x[::-1]))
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
    with pytest.raises(ValueError, match="样本.*请求"):
        launcher(w)(replace(job, training=job.training | {i: replace(e, request=replace(e.request, features=tuple(features)))}))


# ---- 冻结的分组、互不影响的训练、整批发布 ----


def regrouped(w, rename):
    """切片与全集同步改分组，样本键、请求与标签不变。"""
    rows = tuple(replace(s, group_id=rename(s)) for s in w.access.slices())
    universe = {s.sample.sample_id: replace(w.universe[s.sample.sample_id], group_id=s.group_id) for s in rows}
    return Launcher(demo.Memory(w.access.features, rows), universe, w.states, w.outcomes, {"model": table}, LABELS)


def test_groups_split_or_merged_after_freezing_are_refused(case):
    w, job = first(case)
    training, held = min(job.training), min(job.questions)
    others = {job.groups[i] for i in job.training} - {job.groups[training]}
    for i, name in ((training, "split"), (training, min(others)), (held, "split")):
        with pytest.raises(ValueError, match="分组"):
            regrouped(w, lambda s: name if s.sample.sample_id == i else s.group_id)(job)
    regrouped(w, lambda s: s.group_id)(job)
    renamed = {i: replace(e, group_id="other") if i == training else e for i, e in job.training.items()}
    with pytest.raises(ValueError, match="分组"):
        launcher(w)(replace(job, training=renamed))


def test_groups_and_weights_are_bound_to_the_model(case):
    w, job = first(case)
    i = min(job.training)
    one, two = launcher(w), regrouped(w, lambda s: "split" if s.sample.sample_id == i else s.group_id)
    one(job)
    two(replace(job, groups=job.groups | {i: "split"}, training=job.training | {i: replace(job.training[i], group_id="split")}))
    a, b = one.artifacts["model"][0], two.artifacts["model"][0]
    alone = sum(g == job.groups[i] for k, g in job.groups.items() if k in job.training) == 1
    assert a.intake["groups_sha256"] != b.intake["groups_sha256"] and (a.intake["weights_sha256"] == b.intake["weights_sha256"]) == alone and a.version != b.version


@pytest.mark.parametrize("field", ["y", "weight"])
def test_one_fit_cannot_change_what_the_next_one_trains_on(case, field):
    w, job = first(case)

    def rude(r):
        x = getattr(r.targets, field)
        with pytest.raises(ValueError):
            x[:] = 1 - x
        with pytest.raises(ValueError):
            x.setflags(write=True)
        with pytest.raises(TypeError):
            r.params["seed"] = "changed"
        object.__setattr__(r.targets, field, 1 - x)  # 绕过冻结也只影响自己
        return table(r)

    with pytest.raises(ValueError, match="目标|权重"):
        launcher(w, rude=rude)(job)

    def polite(r):
        object.__setattr__(r.targets, field, 1 - (kept := getattr(r.targets, field)))
        object.__setattr__(r.targets, field, kept)
        return table(r)

    versions = set()
    for fits in ({"a": polite, "table": table}, {"table": table, "a": polite}, {"table": table}):
        run = launcher(w, **fits)
        run(job)
        versions.add(run.artifacts["table"][0].version)
    assert len(versions) == 1


def test_a_failed_attempt_leaves_nothing_mixed(case):
    w, job = first(case)
    broken = []

    def fragile(r):
        a, run = table(r)
        return a, lambda s: 1 / 0 if broken else run(s)

    run = launcher(w, model=table, fragile=fragile)
    run(job)
    old = run.results(job)
    assert run.results(job).rows == old.rows == run.rows and run.splits() == old.splits()
    broken.append(1)
    other = replace(job, seed=2)
    with pytest.raises(ZeroDivisionError):
        run(other)
    assert run.results(job).rows == old.rows and {a.seed for x in run.artifacts.values() for a in x.values()} == {job.seed}
    with pytest.raises(KeyError):
        run.results(other)
    with pytest.raises(ZeroDivisionError):  # 同一试验重跑失败：这一折整批清掉
        run(job)
    with pytest.raises(KeyError):
        run.results(job)
    broken.clear()
    run(job), run(other)
    assert {a.seed for x in run.results(other).artifacts.values() for a in x.values()} == {2} and run.results(job).rows.keys() == {"model", "fragile"}
    with pytest.raises(ValueError, match="不止一次试验"):
        run.artifacts  # noqa: B018


def test_a_model_trained_with_another_seed_is_refused_as_a_whole(case):
    w, job = first(case)
    stale = []

    def stuck(r):
        return table(replace(r, seed=1) if stale else r)

    run = launcher(w, model=table, stuck=stuck)
    run(job)
    kept, other = run.results(job), replace(job, seed=2)
    stale.append(1)
    for asked in (other, replace(other, questions={})):  # 没有待答样本时也核对
        with pytest.raises(ValueError, match="种子"):
            run(asked)
        with pytest.raises(KeyError):
            run.results(asked)
    assert run.results(job).rows == kept.rows
    versions = lambda: {n: x[0].version for n, x in run.results(job).artifacts.items()}  # noqa: E731
    before = versions()
    run(job)  # 种子相同的正常重试
    assert versions() == before
    stale.clear()
    run(replace(other, questions={}))
    assert run.results(other).rows == {"model": [], "stuck": []}


def test_kept_results_are_read_only_from_every_entry(case):
    w, _, dev = case
    jobs = [dev.job(a.fold.index, "test", params={}, seed=1) for a in dev.allocations]
    run = launcher(w)
    for job in jobs:
        run(job)
    ids = [i for job in jobs for i in job.questions]

    def stacked():
        r = run.results(jobs[0])
        base = Base(r.rows["model"], [q for job in jobs for q in job.questions.values()], "settlement", w.states, w.outcomes, r.artifacts["model"])
        x = stack([base], [w.access.get(i) for i in ids], universe=[w.universe[i] for i in ids], features=w.access.features, splits=r.splits())
        return [a.version for a in r.artifacts["model"].values()], [s.groups for s in r.splits()], r.rows, x.tolist()

    before, got = stacked(), run.results(jobs[0])
    batch, split, a = got.folds[0], got.splits()[0], got.artifacts["model"][0]
    weights = max(a.arrays.values(), key=lambda x: x.size)
    tries = (
        lambda: got.folds.clear(), lambda: batch.rows.clear(), lambda: batch.rows.update(model=()), lambda: batch.artifacts.pop("model"), lambda: batch.split.groups.update(x="y"),
        lambda: split.groups.__setitem__(min(split.groups), "moved"), lambda: a.intake.__setitem__("used", 0), lambda: a.intake.__ior__({"used": 0}), lambda: a.intake["excluded"].setdefault("x", 1),
        lambda: a.preps["static"].__delitem__("style"), lambda: a.preps["static"]["columns"][0].popitem(), lambda: a.config.update(path="x"), lambda: a.arrays.clear(),
    )  # fmt: skip
    for change in tries:
        with pytest.raises(TypeError, match="只读"):
            change()
    for change in (lambda: weights.__imul__(2), lambda: weights.fill(0), lambda: weights.setflags(write=True)):
        with pytest.raises(ValueError):
            change()
    assert stacked() == before


def test_fit_cannot_change_its_model_after_handing_it_over(case):
    w, job = first(case)
    held = {}

    def keeps(r):
        a, run = table(r)
        held.update(arrays={k: v.copy() for k, v in a.arrays.items()}, config={"path": "table", "deep": {"x": [1]}})
        return replace(a, **held), run

    run = launcher(w, model=keeps)
    run(job)
    a = run.artifacts["model"][0]
    version = a.version
    held["config"]["deep"]["x"].append(2)
    for x in held["arrays"].values():
        x *= 2
    assert a.version == version == run.artifacts["model"][0].version == run.rows["model"][0].model_version


def reshaped(x):
    """普通读者能对一个数组头做的全部就地改动，不碰任何一个元素。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        for change in (lambda: setattr(x, "dtype", "i8"), lambda: setattr(x, "shape", (1, x.size)), lambda: setattr(x, "strides", (0,) * x.ndim), lambda: setattr(x.base, "shape", (x.size, 1))):
            try:
                change()
            except (AttributeError, TypeError, ValueError):
                pass
    return x


def test_reshaping_targets_does_not_reach_the_next_model(case):
    w, job = first(case)
    seen = []

    def rude(r):
        seen.append([(x.shape, x.dtype.str, x.strides) for x in (r.targets.y, r.targets.weight)])
        out = table(r)
        reshaped(r.targets.y), reshaped(r.targets.weight)
        return out

    alone, run = launcher(w), launcher(w, one=rude, two=rude, model=table)
    alone(job), run(job)
    assert seen[0] == seen[1] and run.artifacts["model"][0].version == alone.artifacts["model"][0].version


def test_reshaping_weights_someone_was_given_changes_nothing_kept(case, tmp_path):
    w, job = first(case)
    held = []

    def keeps(r):
        a, run = table(r)
        held.append(a)
        return a, run

    run = launcher(w, model=keeps)
    run(job)

    def state():
        a = run.results(job).artifacts["model"][0]
        return a.version, [(k, v.shape, v.dtype.str, v.strides, v.tolist()) for k, v in a.arrays.items()], run.results(job).rows

    before, got = state(), run.results(job)
    for a in (held[0], got.folds[0].artifacts["model"], got.artifacts["model"][0]):
        for x in (*a.arrays.values(), *dict(a.arrays).values(), *(v for _, v in a.arrays.items()), *(a.arrays[k] for k in a.arrays)):
            reshaped(x)
        assert state() == before
    a = run.artifacts["model"][0]
    a.save(tmp_path / "m")
    assert type(a).load(tmp_path / "m").version == a.version == run.rows["model"][0].model_version


def test_reading_weights_does_not_copy_them(case):
    from kqr.learn.fixed import Arrays, fixed

    w, job = first(case)
    run = launcher(w)
    run(job)
    a, b = run.artifacts["model"][0], run.results(job).folds[0].artifacts["model"]
    big = np.arange(12.0).reshape(3, 4)
    kept = Arrays({"x": big, "part": big[1:, ::2], "none": np.empty((0, 3)), "one": np.array(2.0)})
    assert all(np.shares_memory(a.arrays[k], b.arrays[k]) and np.shares_memory(a.arrays[k], replace(a, seed=9).arrays[k]) for k in a.arrays if a.arrays[k].size)
    assert np.shares_memory(fixed(kept["x"]), kept["x"]) and fixed(kept["x"][1:]).tolist() == big[1:].tolist() and fixed(kept["x"].T).tolist() == big.T.tolist()
    assert kept["part"].tolist() == big[1:, ::2].tolist() and kept["none"].shape == (0, 3) and kept["one"] == 2


def test_artifacts_still_copy_and_pickle(case, tmp_path):
    w, job = first(case)
    run = launcher(w)
    run(job)
    a = run.artifacts["model"][0]
    a.save(tmp_path / "m")
    for b in (copy.deepcopy(a), pickle.loads(pickle.dumps(a)), type(a).load(tmp_path / "m")):
        assert b.version == a.version
        with pytest.raises(TypeError, match="只读"):
            b.intake["used"] = 0


def test_changing_returned_results_does_not_change_the_kept_ones(case):
    w, job = first(case)
    run = launcher(w)
    run(job)
    run.rows["model"].clear(), run.artifacts["model"].clear()
    assert run.rows["model"] and run.artifacts["model"]


@needs("torch")
def test_deep_path_handles_abnormal_settlement_and_missing_features(case):
    w, _, dev = case
    job = dev.job(0, "test", params={}, seed=1)
    i = min(job.training)
    e = job.training[i]
    job = replace(job, training=job.training | {i: replace(e, labels=(replace(e.labels[0], result="scalar"), *e.labels[1:]))})
    rows = list(w.access.slices(sample_ids=job.training.keys() | job.questions.keys()))
    name = max((v.name for v in rows[0].values), key=lambda n: sum(v.value is None for s in rows for v in s.values if v.name == n))
    run = Launcher(w.access, w.universe, w.states, w.outcomes, {"model": deep}, LABELS, required=(name,))
    answers = run(job)["model"]
    a = run.artifacts["model"][0]
    dropped = sum(x["count"] for x in a.intake["excluded"].values())
    assert dropped >= 1 and a.training_samples == a.intake["used"] == len(job.training) - dropped and a.intake["passes"] == 2
    assert {k for k, x in answers.items() if isinstance(x, Abstention)} == {s.sample.sample_id for s in rows if s.sample.sample_id in job.questions for v in s.values if v.name == name and v.value is None}


def test_label_store_version_is_recorded(case):
    w, job = first(case)
    with pytest.raises(ValueError, match="标签库"):
        Launcher(w.access, w.universe, w.states, w.outcomes, {"model": table}, " ")
    versions = set()
    for name in ("labels-v1", "labels-v2"):
        run = Launcher(w.access, w.universe, w.states, w.outcomes, {"model": table}, name)
        run(job)
        assert run.artifacts["model"][0].intake["labels_version"] == name
        versions.add(run.artifacts["model"][0].version)
    assert len(versions) == 2


# ---- 推理之前核对整批待答输入，模型登记不因没有待答样本而放松 ----


def counting(calls):
    def fit(r):
        a, run = table(r)
        return a, lambda s: calls.append(len(s)) or run(s)

    return fit


@pytest.mark.parametrize("kind", ["scalar", "sequence", "required"])
def test_a_question_asking_for_fewer_inputs_is_refused_before_any_prediction(case, kind):
    w, job = first(case)
    i, features, calls = max(job.questions), w.access.features, []
    s = w.access.get(i)
    scalars, series = [f.name for f in features.features], [q.name for q in features.sequences]
    gone = series[0] if kind == "sequence" else scalars[-1]
    run = Launcher(w.access, w.universe, w.states, w.outcomes, {"one": counting(calls), "two": counting(calls)}, LABELS, required=(gone,) if kind == "required" else ())
    run(job)
    other = replace(job, seed=2)
    run(other)
    kept, done = run.results(other).rows, len(calls)
    fewer = s.request(w.universe[i], features, [n for n in (*scalars, *series) if n != gone])
    with pytest.raises(ValueError, match="请求"):
        run(replace(job, questions=job.questions | {i: fewer}))
    assert len(calls) == done and run.results(other).rows == kept
    with pytest.raises(KeyError):
        run.results(job)


@pytest.mark.parametrize("field", ["snapshot_id", "feature_version"])
@pytest.mark.parametrize("part", ["training", "questions"])
def test_one_slice_from_another_snapshot_or_version_is_refused_before_any_prediction(case, field, part):
    w, job = first(case)
    i, calls = max(getattr(job, part)), []
    revised = lambda rows: [replace(s, **{field: "revised"}) if s.sample.sample_id == i else s for s in rows]  # noqa: E731
    run = Launcher(Reader(w, revised), w.universe, w.states, w.outcomes, {"model": counting(calls)}, LABELS)
    with pytest.raises(ValueError, match="快照或特征版本"):
        run(job)
    assert not calls


@pytest.mark.parametrize("empty", [False, True])
def test_wrongly_registered_models_are_refused_with_or_without_questions(case, empty):
    w, job = first(case)
    change = {}

    def fit(r):
        a, run = table(r)
        if "feature_version" in change:  # 预处理器也写成同一个错误版本
            return replace(a, **change, preps={k: {**p, **change} for k, p in a.preps.items()}), run
        return replace(a, **change), run

    run = launcher(w, good=table, model=fit)
    run(job)
    kept, asked = run.results(job).rows, replace(job, seed=2, questions={} if empty else job.questions)
    for wrong, message in (({"feature_version": "old"}, "特征版本"), ({"output": "daily_high"}, "预测对象"), ({"ready_at_ns": 2**62}, "就绪时刻")):
        change.clear()
        change.update(wrong)
        with pytest.raises(ValueError, match=message):
            run(asked)
        with pytest.raises(KeyError):
            run.results(asked)
    assert run.results(job).rows == kept


# ---- 切片须含清单的全部列；许可在训练途中撤回即停 ----


@pytest.mark.parametrize("part", ["training", "questions"])
@pytest.mark.parametrize("kind", ["scalar", "sequence"])
def test_a_column_missing_from_both_slices_and_requests_is_refused(case, part, kind):
    w, job = first(case)
    calls, fitted = [], []

    def trim(s):
        return replace(s, values=s.values[:-1]) if kind == "scalar" else replace(s, sequences=s.sequences[1:])

    def fit(r):
        fitted.append(1)
        return counting(calls)(r)

    wanted = getattr(job, part)
    run = Launcher(Reader(w, lambda rows: [trim(s) if s.sample.sample_id in wanted else s for s in rows]), w.universe, w.states, w.outcomes, {"model": fit}, LABELS)
    short = {i: trim(w.access.get(i)).request(w.universe[i], w.access.features) for i in wanted}
    asked = {i: replace(x, request=short[i]) for i, x in wanted.items()} if part == "training" else short
    with pytest.raises(ValueError, match="特征或序列与清单不一致"):
        run(replace(job, **{part: asked}))
    assert not calls and len(fitted) == (part == "questions")
    with pytest.raises(KeyError):
        run.results(job)


class Licensed(Reader):
    """带现行许可的读取器；revoked 置真后，清单里有一个来源不再准许；gone 为 terms 时是合约条款不准许，一列也不可读。"""

    def __init__(self, w, gone="one"):
        super().__init__(w, lambda rows: rows)
        self.revoked, self.gone = False, gone

    def allowed(self):
        names = {x.name for x in (*self.features.features, *self.features.sequences)}
        return names - ({min(names)} if self.gone == "one" else names) if self.revoked else names


@pytest.mark.parametrize("when", ["before_second", "between_batches", "before_answering", "between_answers"])
def test_withdrawn_permission_stops_the_round(case, when):
    w, job = first(case)
    access, seen = Licensed(w), []

    def one(r):
        seen.append("fit one")
        a, run = table(r)
        access.revoked = when == "before_second"

        def answer(s):
            seen.append("answer one")
            access.revoked = when == "between_answers"
            return run(s)

        return a, answer

    def two(r):
        seen.append("fit two")
        rows = [(i, *v) for i, v in r.targets.lookup().items()]
        for k, _ in enumerate(r.tally.passing([rows[:1], rows[1:]], read=columns)):
            seen.append(f"batch {k}")
            access.revoked = when == "between_batches"
        a, run = table(r)
        access.revoked = when == "before_answering"
        return a, lambda s: seen.append("answer two") or run(s)

    run = Launcher(access, w.universe, w.states, w.outcomes, {"one": one, "two": two}, LABELS)
    with pytest.raises(PermissionError, match="不准许"):
        run(job)
    full = ["fit one", "fit two", "batch 0", "batch 1", "answer one", "answer two"]
    assert seen == full[: {"before_second": 1, "between_batches": 3, "before_answering": 4, "between_answers": 5}[when]]
    with pytest.raises(KeyError):
        run.results(job)
    access.revoked = False
    when = "never"
    run(job)
    assert run.results(job).rows.keys() == {"one", "two"}


@pytest.mark.parametrize("forwards", [False, True])
@pytest.mark.parametrize("part", ["training", "questions"])
def test_real_samples_from_anything_but_the_dataset_itself_are_refused(case, part, forwards):
    """包装器可以丢掉 allowed，也可以声称训练用途却转发按别的用途打开的数据，所以真实样本只收数据集本身。"""
    w, job = first(case)
    calls, fitted = [], []

    def fit(r):
        fitted.append(1)
        return counting(calls)(r)

    def real(rows):
        return [replace(s, sample=replace(s.sample, environment="prod")) if s.sample.sample_id in getattr(job, part) else s for s in rows]

    access = Licensed(w) if forwards else Reader(w, real)
    access._change = real
    run = Launcher(access, w.universe, w.states, w.outcomes, {"model": fit}, LABELS)
    with pytest.raises(PermissionError, match="只收 Dataset 本身"):
        run(job)
    assert not calls and len(fitted) == (part == "questions")
    with pytest.raises(KeyError):
        run.results(job)


@pytest.mark.parametrize("gone", ["one", "terms"])
def test_permission_withdrawn_while_the_last_model_answers_keeps_only_other_folds(case, gone):
    w, _, dev = case
    access, stop = Licensed(w, gone), []

    def fit(r):
        a, run = table(r)

        def answer(s):
            access.revoked = bool(stop)
            return run(s)

        return a, answer

    jobs = [dev.job(k, "test", params={}, seed=1) for k in range(len(dev.allocations))]
    run = Launcher(access, w.universe, w.states, w.outcomes, {"table": table, "model": fit}, LABELS)
    for job in jobs:
        run(job)
    kept = dict(run.results(jobs[0]).folds)
    stop.append(1)
    with pytest.raises(PermissionError, match="不准许"):
        run(jobs[0])
    left = {k: v for k, v in kept.items() if k != jobs[0].fold.index}
    if left:
        assert run.results(jobs[0]).folds == left
    else:
        with pytest.raises(KeyError):
            run.results(jobs[0])
