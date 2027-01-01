from dataclasses import replace

import pytest
from learn_samples import BOTH, H, HAVE, T0, Memory, ids, needs, piece, step

pytestmark = needs("numpy", "torch")
if HAVE["numpy"] and HAVE["torch"]:
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from kqr.learn.sequences import Collator, SeriesPrep
    from kqr.learn.tabular import TabularPrep
    from kqr.learn.torchdata import SliceDataset, arrays_of, load_arrays
    from kqr.learn.training import Scope, Targets

    ROWS = [piece(i, gap=i, venue="ab"[i % 2], steps=[step(T0 + i * H - k * H, (i, 5, None, None, i + k, 5, None, None)) for k in range(i % 5, 0, -1)]) for i in range(60)]
    SCOPE = Scope(0, T0 + 40 * H, frozenset(ids(ROWS[:40])))
    LATER = [*ROWS[:40], *(piece(i, gap=10**12, venue="zz", steps=[step(T0 + i * H, (10**9, 5, None, None, 10**9, 5, None, None))]) for i in range(40, 60))]
    NEXT = Scope(1, T0 + 60 * H, frozenset(ids(LATER)))
    REVISED = [replace(s, snapshot_id="revised") for s in (piece(i, gap=5 * i, venue="ab"[i % 2], steps=[step(T0 + i * H, (7, 5, None, None, 9, 5, None, None))]) for i in range(60))]
    ACCESS = Memory(BOTH, tuple(ROWS))
    JOIN = Collator(TabularPrep.fit(BOTH, ROWS[:40], SCOPE), SeriesPrep.fit(BOTH, ROWS[:40], SCOPE))
    TARGETS = Targets.of(SCOPE, {i: k % 2 for k, i in enumerate(ids(ROWS[:39]))}, ROWS)


def read(workers=0, **kw):
    data = SliceDataset(ACCESS, JOIN, batch_size=8, **kw)
    return list(DataLoader(data, batch_size=None, num_workers=workers, multiprocessing_context="spawn" if workers else None))


def by_id(batches):
    return {i: (b["static"][k], b["series"]["book"]["x"][k], b["series"]["book"]["length"][k]) for b in batches for k, i in enumerate(b["sample_id"])}


def test_inference_batches_hold_no_target():
    b = read()[0]
    assert set(b) == {"sample_id", "group_id", "static", "series"} and set(b["series"]["book"]) == {"x", "observed", "code", "length", "offset_ns", "age_ns"}
    assert b["static"].dtype == torch.float32 and b["series"]["book"]["x"].shape == (8, 4, 2, 2, 2) and b["series"]["book"]["observed"].dtype == torch.bool


@pytest.mark.parametrize("workers", [1, 3])
def test_workers_deliver_the_same_samples_exactly_once(workers):
    a, b = by_id(read()), read(workers)
    assert sum(len(x["sample_id"]) for x in b) == 60
    b = by_id(b)
    assert a.keys() == b.keys() and all(all(torch.equal(x, y) for x, y in zip(a[i], b[i])) for i in a)


def test_distributed_shards_compose_with_workers():
    parts = [set(by_id(read(2, shard=(k, 2)))) for k in range(2)]
    assert not parts[0] & parts[1] and parts[0] | parts[1] == set(ids(ROWS))


def test_training_batches_carry_target_and_weight_and_skip_samples_without_target():
    got = read(targets=TARGETS, shuffle=(1, SCOPE))
    found = {i: y for b in got for i, y in zip(b["sample_id"], b["y"].tolist())}
    assert found == {i: y for i, (y, _) in TARGETS.lookup().items()} and got[0]["y"].dtype == torch.int64
    assert got[0]["weight"].tolist() == [1.0] * 8
    assert [b["sample_id"] for b in got] != [b["sample_id"] for b in read(targets=TARGETS, shuffle=(2, SCOPE))]


def test_epochs_reshuffle_repeatably():
    d = SliceDataset(ACCESS, JOIN, batch_size=8, targets=TARGETS, shuffle=(1, SCOPE))
    order = lambda e: (d.set_epoch(e), [i for b in d for i in b["sample_id"]])[1]  # noqa: E731
    assert order(0) == order(0) != order(1)


def test_shuffle_outside_training_is_refused():
    with pytest.raises(ValueError, match="训练段"):
        read(shuffle=(1, SCOPE))


@pytest.mark.parametrize("which", ["static", "series", "both"])
def test_training_refuses_preprocessors_fitted_on_a_later_fold(which):
    """样本与目标都取自本轮，均值、填充值与词表却来自含极值的后一轮。"""
    static, series = TabularPrep.fit(BOTH, LATER, NEXT), SeriesPrep.fit(BOTH, LATER, NEXT)
    join = Collator(JOIN.static if which == "series" else static, JOIN.series if which == "static" else series)
    for how in ({"targets": TARGETS}, {"targets": TARGETS, "shuffle": (1, SCOPE)}, {"sample_ids": SCOPE.ids, "shuffle": (1, SCOPE)}):
        with pytest.raises(ValueError, match="训练范围"):
            next(iter(SliceDataset(ACCESS, join, batch_size=8, **how)))
    with pytest.raises(ValueError, match="训练范围"):  # 目标与打乱各取一轮
        next(iter(SliceDataset(ACCESS, JOIN, batch_size=8, targets=TARGETS, shuffle=(1, NEXT))))
    assert len(list(SliceDataset(ACCESS, JOIN, batch_size=8))) == 8  # 推理仍可用本轮预处理器处理留出样本


@pytest.mark.parametrize("which", ["static", "series", "both", "targets"])
def test_training_refuses_statistics_from_a_revised_snapshot(which):
    """折号、截止、样本键与特征版本都相同，只是同一批样本修订过。"""
    b = REVISED[:40]
    assert ids(b) == ids(ROWS[:40])
    static, series = TabularPrep.fit(BOTH, b, SCOPE), SeriesPrep.fit(BOTH, b, SCOPE)
    assert static.columns != JOIN.static.columns and static.scope_sha256 == JOIN.static.scope_sha256
    join = Collator(static if which in ("static", "both") else JOIN.static, series if which in ("series", "both") else JOIN.series)
    targets = Targets.of(SCOPE, dict.fromkeys(ids(b), 1), b) if which == "targets" else TARGETS
    hows = [{"targets": targets}, {"targets": targets, "shuffle": (1, SCOPE)}] + [{"sample_ids": SCOPE.ids, "shuffle": (1, SCOPE)}] * (which != "targets")
    for how in hows:
        with pytest.raises(ValueError, match="快照"):
            next(iter(SliceDataset(ACCESS, join, batch_size=8, **how)))


def test_training_refuses_slices_that_differ_from_the_declared_snapshot():
    mixed = Memory(BOTH, (*ROWS[:20], *REVISED[20:40]))
    with pytest.raises(ValueError, match="快照"):
        list(SliceDataset(mixed, JOIN, batch_size=8, targets=TARGETS))
    for fit in (lambda: TabularPrep.fit(BOTH, mixed.rows, SCOPE), lambda: SeriesPrep.fit(BOTH, mixed.rows, SCOPE), lambda: Targets.of(SCOPE, dict.fromkeys(SCOPE.ids, 1), mixed.rows)):
        with pytest.raises(ValueError, match="快照"):
            fit()


def test_weights_survive_as_plain_arrays():
    a, b = torch.nn.GRU(3, 2), torch.nn.GRU(3, 2)
    load_arrays(b, arrays_of(a))
    x = torch.ones(4, 1, 3)
    assert torch.equal(a(x)[0], b(x)[0]) and all(isinstance(v, np.ndarray) for v in arrays_of(a).values())
    with pytest.raises(RuntimeError):
        load_arrays(torch.nn.Linear(1, 1), arrays_of(a))
