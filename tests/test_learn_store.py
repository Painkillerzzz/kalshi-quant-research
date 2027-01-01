"""数据入口的落盘数据集直接喂给表格与深度模型：换分区、换并行度、逐个读取，得到的张量逐位相同。合成数据。"""

from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pytest
from learn_samples import HAVE, needs

pytestmark = needs("numpy", "pyarrow", "torch")
DOMAINS = ("btc15m", "weather_high", "nba_game")
if all(HAVE.values()):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from kqr.data.store import Dataset, write
    from kqr.data.synthetic import manifest, opener, world
    from kqr.data.view import build
    from kqr.learn import columns, demo, sequences
    from kqr.learn.launch import Launcher, table
    from kqr.learn.sequences import Collator, SeriesPrep
    from kqr.learn.tabular import TabularPrep
    from kqr.learn.torchdata import SliceDataset
    from kqr.learn.training import Scope
    from kqr.research.devset import Job

H = 3600 * 10**9


@pytest.fixture(scope="module", params=DOMAINS)
def built(request, tmp_path_factory):
    domain, root = request.param, tmp_path_factory.mktemp(request.param)
    w = world(domain)
    m = manifest(w, domain)
    for name, jobs, span in (("day", 1, 24 * H), ("hour", 2, H)):
        write(root / name, m, w.extractor.features, w.universe, build(w.universe, partial(opener, domain, 6, 1), m.snapshot_id, jobs=jobs), partition_ns=span)
    day, hour = (Dataset(root / name, use="training") for name in ("day", "hour"))
    rows = list(day.slices())
    half = rows[: len(rows) // 2]
    scope = Scope(0, rows[len(rows) // 2].sample.decision_time_ns + 1, frozenset(s.sample.sample_id for s in half))
    return day, hour, rows, half, scope


def collator(features, half, scope):
    return Collator(TabularPrep.fit(features, half, scope), SeriesPrep.fit(features, half, scope))


def loaded(access, join, workers):
    context = "spawn" if workers else None
    out = {}
    for b in DataLoader(SliceDataset(access, join, batch_size=5), batch_size=None, num_workers=workers, multiprocessing_context=context):
        for k, i in enumerate(b["sample_id"]):
            assert i not in out
            out[i] = [b["static"][k], *(v[k] for s in b["series"].values() for v in s.values())]
    return out


def test_partitioning_and_workers_do_not_change_any_tensor(built):
    day, hour, rows, half, scope = built
    join = collator(day.features, half, scope)
    other = collator(hour.features, [s for s in hour.slices() if s.sample.sample_id in scope.ids], scope)
    assert join == other
    a = loaded(day, join, 0)
    assert len(a) == len(rows)
    for b in (loaded(hour, join, 0), loaded(hour, join, 2)):
        assert a.keys() == b.keys() and all(all(torch.equal(x, y) for x, y in zip(a[i], b[i], strict=True)) for i in a)


def test_single_lookup_equals_bulk(built):
    day, hour, rows, half, scope = built
    join = collator(day.features, half, scope)
    bulk = join(rows)
    for k in range(0, len(rows), 3):
        one = join([hour.get(bulk.ids[k])])
        assert np.array_equal(one.static.x[0], bulk.static.x[k]) and all(np.array_equal(one.series[n].x[0], s.x[k]) and np.array_equal(one.series[n].code[0], s.code[k]) for n, s in bulk.series.items())


@pytest.mark.parametrize("columnar", [False, True])
@pytest.mark.parametrize("shuffled", [False, True])
def test_withdrawn_contract_terms_stop_the_next_batch(tmp_path, columnar, shuffled):
    """各列的来源都还准许，只有合约条款被撤回，也不再交出下一批。"""
    w = world("btc15m")
    m = manifest(w, "btc15m")
    write(tmp_path / "d", m, w.extractor.features, w.universe, build(w.universe, partial(opener, "btc15m", 6, 1), m.snapshot_id), partition_ns=24 * H)
    now = {s.name: s.license for s in m.sources}
    access = Dataset(tmp_path / "d", use="training", licenses=lambda: now)
    rows = list(access.slices())
    scope = Scope(0, rows[-1].sample.decision_time_ns + 1, frozenset(s.sample.sample_id for s in rows))
    join = collator(access.features, rows, scope)
    read = partial(columns.stream, access, join) if columnar else partial(sequences.stream, access)
    batches = read(sample_ids=scope.ids, batch_size=2, shuffle=(1, scope) if shuffled else None)
    next(batches)
    del now["contract"]
    with pytest.raises(PermissionError):
        next(batches)


READS = {"sequences": lambda access, join, **kw: sequences.stream(access, **kw), "columns": lambda access, join, **kw: columns.stream(access, join, **kw)}


class Forwarding:
    """转发读取方法与 allowed 的包装器，自称以训练用途打开。"""

    use = "training"

    def __init__(self, access):
        self._access = access

    def __getattr__(self, name):
        return getattr(self._access, name)


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    """内容仍是合成的，只把环境名改成 prod。样本全集另有一个来源 roster，没有任何一列用到它。"""
    w, root = world("btc15m"), tmp_path_factory.mktemp("real") / "d"
    m = manifest(w, "btc15m")
    m = replace(m, environment="prod", universe_sources=("roster",), sources=(*m.sources, replace(m.sources[0], name="roster")))
    licenses = {s.name: s.license for s in m.sources}
    prod = lambda x: replace(x, sample=replace(x.sample, environment="prod"))  # noqa: E731
    rows = sorted(map(prod, w.universe), key=lambda r: (r.sample.decision_time_ns, r.sample.sample_id))
    made = {s.sample.sample_id: s for s in map(prod, build(w.universe, partial(opener, "btc15m", 6, 1), m.snapshot_id))}
    write(root, m, w.extractor.features, rows, (made[r.sample.sample_id] for r in rows if r.selected), licenses=lambda: licenses)
    return root, licenses


def opened(root, licenses, **kw):
    """以训练用途打开，并备好预处理器与读取参数。"""
    good = Dataset(root, use="training", licenses=licenses)
    rows = list(good.slices())
    scope = Scope(0, rows[-1].sample.decision_time_ns + 1, frozenset(s.sample.sample_id for s in rows))
    return good, collator(good.features, rows, scope), {"sample_ids": scope.ids, "batch_size": 2} | ({"shuffle": (1, scope)} if kw.get("shuffled") else {})


@pytest.mark.parametrize("how", ["sequences", "columns"])
@pytest.mark.parametrize("shuffled", [False, True])
@pytest.mark.parametrize("use", ["training", "local_use"])
def test_a_wrapper_cannot_stand_in_for_the_dataset(real, how, shuffled, use):
    """外层自称训练用途，里面却按本地使用打开：只准本地使用的列会被当成可训练。包着正确打开的数据集也不收，因为无从分辨。"""
    root, licenses = real
    good, join, kw = opened(root, lambda: licenses, shuffled=shuffled)
    local = {k: replace(v, training="denied") for k, v in licenses.items()}
    inner = good if use == "training" else Dataset(root, use=use, licenses=lambda: local)
    assert next(READS[how](good, join, **kw))
    with pytest.raises(PermissionError, match="只收 Dataset 本身"):
        next(READS[how](Forwarding(inner), join, **kw))


@pytest.mark.parametrize("how", ["sequences", "columns"])
@pytest.mark.parametrize("shuffled", [False, True])
@pytest.mark.parametrize("gone", ["contract", "everything"])
def test_real_samples_stop_when_their_registry_changes(real, how, shuffled, gone):
    """只有合约条款撤回、登记整份失效，都不再交出下一批。"""
    root, licenses = real
    now = dict(licenses)
    good, join, kw = opened(root, lambda: now, shuffled=shuffled)
    batches = READS[how](good, join, **kw)
    next(batches)
    for name in list(now) if gone == "everything" else [gone]:
        now[name] = replace(now[name], training="unknown")
    with pytest.raises(PermissionError, match="不准许"):
        next(batches)


class Counting(Forwarding):
    """另记下按列读取被调用了几次。"""

    def __init__(self, access):
        super().__init__(access)
        self.reads = 0

    def batches(self, *args, **kw):
        self.reads += 1
        return self._access.batches(*args, **kw)


@pytest.mark.parametrize("shuffled", [False, True])
@pytest.mark.parametrize("use", ["training", "local_use"])
@pytest.mark.parametrize("empty", [False, True])
def test_columnar_reading_refuses_a_wrapper_before_it_reads(real, shuffled, use, empty):
    """取得第一段并编码、缩放之后才拒绝就晚了。一个样本都没选时也拒绝。"""
    root, licenses = real
    _, join, kw = opened(root, lambda: licenses, shuffled=shuffled)
    access = Counting(Dataset(root, use=use, licenses=lambda: licenses))
    with pytest.raises(PermissionError, match="只收 Dataset 本身"):
        list(columns.stream(access, join, **kw | ({"sample_ids": frozenset()} if empty else {})))
    assert access.reads == 0


@pytest.mark.parametrize("how", ["sequences", "columns"])
@pytest.mark.parametrize("shuffled", [False, True])
def test_changing_the_use_between_batches_stops_reading(real, how, shuffled):
    """途中改成本地使用，训练许可撤回后仍会按本地许可放行，所以用途一变就停。一直按本地使用打开的推理不受影响。"""
    root, licenses = real
    now = dict(licenses)
    good, join, kw = opened(root, lambda: now, shuffled=shuffled)
    batches = READS[how](good, join, **kw)
    next(batches)
    good.use = "local_use"
    now |= {k: replace(v, training="denied") for k, v in now.items()}
    with pytest.raises(PermissionError, match="用途在途中"):
        next(batches)
    if not shuffled:
        assert list(READS[how](Dataset(root, licenses=lambda: now), join, **kw))


def prepared(root, env):
    """从生成样本起就用同一个环境名，写成数据集，并按它给出首折的任务。返回样本世界、任务与各来源的许可。"""
    w = demo.build("btc15m", seed=0)
    f, slices = demo.splits(w)[0], list(w.access.slices())
    examples = {s.sample.sample_id: demo.example(w, s) for s in slices}
    made = {s.sample.sample_id: replace(s, sample=replace(s.sample, environment=env)) for s in slices}
    m = manifest(world("btc15m"), "btc15m")
    m = replace(m, environment=env, sources=tuple(replace(m.sources[0], name=n) for n in ("contract", "roster", "synthetic")), universe_sources=("roster",), feature_version=w.access.features.feature_version,
                start_ns=slices[0].sample.decision_time_ns, end_ns=slices[-1].sample.decision_time_ns + 1)  # fmt: skip
    made = {i: replace(s, snapshot_id=m.snapshot_id) for i, s in made.items()}
    universe = {s.sample.sample_id: replace(w.universe[i], sample=s.sample) for i, s in made.items()}
    order = sorted(made.values(), key=lambda s: (s.sample.decision_time_ns, s.sample.sample_id))
    licenses = {s.name: s.license for s in m.sources}
    write(root, m, w.access.features, [universe[s.sample.sample_id] for s in order], order, partition_ns=10**18, licenses=lambda: licenses)
    new = {i: s.sample.sample_id for i, s in made.items()}
    asked = {i: s.request(universe[new[i]], w.access.features) for i, s in made.items()}
    job = Job(SimpleNamespace(index=f.scope.fold, fit_time_ns=f.scope.cutoff_ns), {new[i]: replace(examples[i], request=asked[i]) for i in f.train}, {}, {new[i]: asked[i] for i in f.test}, {}, 1, "test",
              {new[i]: made[i].group_id for i in (*f.train, *f.test)})  # fmt: skip
    return replace(w, universe=universe), job, licenses


@pytest.mark.parametrize("env", ["synthetic", "prod"])
@pytest.mark.parametrize("change", ["terms", "use"])
def test_launcher_trains_on_a_dataset_and_stops_when_permission_changes(tmp_path, env, change):
    """第一个模型训练后，或撤回合约条款，或把同一对象改成本地使用并撤回训练许可：第二个模型都没有开始，这一折不留结果。"""
    w, job, now = prepared(tmp_path / "d", env)
    data, seen, stop = Dataset(tmp_path / "d", use="training", licenses=lambda: now), [], []

    def one(r):
        made = table(r)
        seen.append("one")
        if stop:
            now.update({k: replace(v, training="denied") for k, v in now.items() if change == "use" or k == "contract"})
            data.use = "local_use" if change == "use" else data.use
        return made

    run = Launcher(data, w.universe, w.states, w.outcomes, {"one": one, "two": lambda r: seen.append("two") or table(r)}, "labels-v1")
    assert run(job)["two"].keys() == job.questions.keys() and seen == ["one", "two"]
    stop.append(1)
    with pytest.raises(PermissionError, match="用途在途中" if change == "use" else "不准许"):
        run(job)
    assert seen == ["one", "two", "one"]
    with pytest.raises(KeyError):
        run.results(job)


def test_swapping_the_reader_during_a_round_stops_it(tmp_path):
    w, job, now = prepared(tmp_path / "d", "prod")
    opened_again, seen = partial(Dataset, tmp_path / "d", use="training", licenses=lambda: now), []

    def one(r):
        run.access = opened_again()
        return table(r)

    run = Launcher(opened_again(), w.universe, w.states, w.outcomes, {"one": one, "two": lambda r: seen.append("two") or table(r)}, "labels-v1")
    with pytest.raises(PermissionError, match="读取对象在途中"):
        run(job)
    assert not seen
    with pytest.raises(KeyError):
        run.results(job)


def test_launcher_refuses_a_wrapper_that_only_claims_the_training_use(tmp_path):
    """样本、任务、分组与请求从一开始就是同一环境，除用途绑定外没有别的拒绝理由。数据只准本地使用，外层自称训练用途。"""
    w, job, licenses = prepared(tmp_path / "d", "prod")
    local, seen = {k: replace(v, training="denied") for k, v in licenses.items()}, []

    def launcher(access):
        return Launcher(access, w.universe, w.states, w.outcomes, {"model": lambda r: seen.append("fit") or table(r)}, "labels-v1")

    assert launcher(Dataset(tmp_path / "d", use="training", licenses=lambda: licenses))(job)["model"].keys() == job.questions.keys() and seen == ["fit"]
    run = launcher(Forwarding(Dataset(tmp_path / "d", licenses=lambda: local)))
    with pytest.raises(PermissionError, match="只收 Dataset 本身"):
        run(job)
    assert seen == ["fit"]
    with pytest.raises(KeyError):
        run.results(job)


@pytest.mark.parametrize("batch_size,buffer,taken", [(2, 4, 1), (2, 2, 1), (2, 2, -1), (2, None, 1)], ids=["same_segment", "next_segment", "last_segment", "unshuffled"])
def test_a_new_segment_is_not_read_or_processed_after_the_use_changes(real, monkeypatch, batch_size, buffer, taken):
    """第一段早已读入，不计。用途改变后，不再向数据集要新的一段，也不编码、缩放。taken 为改变前取走几批，-1 为只剩最后一段。"""
    root, licenses = real
    now, log = dict(licenses), []
    good, join, kw = opened(root, lambda: now, shuffled=buffer is not None)
    batches, process = Dataset.batches, columns.collate

    def read(self, *args, **kw):
        for b in batches(self, *args, **kw):
            log.append("read")
            yield b

    monkeypatch.setattr(Dataset, "batches", read)
    monkeypatch.setattr(columns, "collate", lambda *args: log.append("process") or process(*args))
    kw |= {"batch_size": batch_size} | ({"buffer": buffer} if buffer else {})
    total = -(-len(kw["sample_ids"]) // batch_size)
    made = columns.stream(good, join, **kw)
    for _ in range(taken if taken > 0 else total + taken):
        next(made)
    before = list(log)
    good.use = "local_use"
    now |= {k: replace(v, training="denied") for k, v in now.items()}
    with pytest.raises(PermissionError, match="用途在途中"):
        next(made)
    assert log == before and before.count("read") == before.count("process")


def test_slices_are_not_read_on_after_the_use_changes(real, monkeypatch):
    """逐个读取时也在取下一个样本之前核对用途，不等凑满一批。"""
    root, licenses = real
    good, _, kw = opened(root, lambda: licenses)
    slices, log = Dataset.slices, []

    def read(self, *args, **kw):
        for s in slices(self, *args, **kw):
            log.append(s)
            yield s

    monkeypatch.setattr(Dataset, "slices", read)
    made = sequences.stream(good, **kw)
    next(made)
    good.use = "local_use"
    with pytest.raises(PermissionError, match="用途在途中"):
        next(made)
    assert len(log) == kw["batch_size"]


@pytest.mark.parametrize("models", [1, 2])
@pytest.mark.parametrize("change", ["reader", "use"])
def test_questions_are_not_read_after_the_last_model_changes_the_reader(tmp_path, monkeypatch, models, change):
    """最后一个模型训练完才更换读取对象或用途：待答样本一次也不读，没有预测，这一折不留结果。"""
    w, job, now = prepared(tmp_path / "d", "prod")
    slices, log, answered = Dataset.slices, [], []
    opened_again = partial(Dataset, tmp_path / "d", use="training", licenses=lambda: now)
    monkeypatch.setattr(Dataset, "slices", lambda self, **kw: log.append(self) or slices(self, **kw))
    first = opened_again()

    def last(r):
        a, _ = table(r)
        if change == "reader":
            run.access = opened_again()
        else:
            first.use = "local_use"
        return a, lambda s: answered.append(s)

    run = Launcher(first, w.universe, w.states, w.outcomes, ({"first": table} if models == 2 else {}) | {"last": last}, "labels-v1")
    with pytest.raises(PermissionError, match="读取对象在途中" if change == "reader" else "用途在途中"):
        run(job)
    assert log == [first] and not answered
    with pytest.raises(KeyError):
        run.results(job)
