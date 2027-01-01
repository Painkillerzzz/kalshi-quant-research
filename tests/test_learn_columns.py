"""按列成批读取与逐个切片得到逐位相同的批次。合成数据。"""

from dataclasses import replace
from functools import partial

import pytest
from learn_samples import HAVE, needs

pytestmark = needs("numpy", "pyarrow", "torch")
DOMAINS = ("btc15m", "weather_high", "nba_game")
if all(HAVE.values()):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from kqr.data.store import Dataset, write
    from kqr.data.manifest import License
    from kqr.data.synthetic import manifest, opener, world
    from kqr.data.types import Value
    from kqr.data.view import build
    from kqr.learn.columns import collate, stream
    from kqr.learn.sequences import Collator, SeriesPrep, Take
    from kqr.learn.tabular import TabularPrep
    from kqr.learn.torchdata import SliceDataset
    from kqr.learn.training import Scope, Targets

H = 3600 * 10**9


@pytest.fixture(scope="module", params=DOMAINS)
def built(request, tmp_path_factory):
    domain, root = request.param, tmp_path_factory.mktemp(request.param)
    w = world(domain)
    m = manifest(w, domain)
    write(root / "d", m, w.extractor.features, w.universe, build(w.universe, partial(opener, domain, 6, 1), m.snapshot_id), partition_ns=H)
    d = Dataset(root / "d", use="training")
    rows = list(d.slices())
    half = rows[: len(rows) // 2]
    return d, rows, half, Scope(0, rows[len(rows) // 2].sample.decision_time_ns + 1, frozenset(s.sample.sample_id for s in half))


def joins(d, half, scope):
    """两种表格写法，以及全窗口、截短并隔步、按批裁尾三种序列写法。"""
    take = {q.name: Take(2, 2) for q in d.features.sequences}
    for style, kw in (("linear", {}), ("tree", {"take": take}), ("linear", {"trim": True})):
        yield Collator(TabularPrep.fit(d.features, half, scope, style=style), SeriesPrep.fit(d.features, half, scope, **kw))


def same(a, b):
    assert (a.ids, a.groups, a.static.names) == (b.ids, b.groups, b.static.names) and a.series.keys() == b.series.keys()
    pairs = [(getattr(a.static, k), getattr(b.static, k)) for k in ("x", "reasons", "decision_time_ns")]
    pairs += [(getattr(a.series[n], k), getattr(b.series[n], k)) for n in a.series for k in ("x", "observed", "code", "length", "offset_ns", "age_ns")]
    for x, y in pairs:
        assert x.dtype == y.dtype and x.shape == y.shape and (x.tobytes() == y.tobytes() if x.dtype != object else x.tolist() == y.tolist())


@pytest.mark.parametrize("size", [1, 7, 1000])
def test_columns_give_the_same_batch_bit_for_bit(built, size):
    d, rows, half, scope = built
    for join in joins(d, half, scope):
        got = [collate(join, b, d.features.feature_version) for b in d.batches(size)]
        for k, b in enumerate(got):
            same(b, join(rows[k * size : (k + 1) * size]))
        assert sum(len(b.ids) for b in got) == len(rows)


def test_unregistered_versions_and_missing_columns_are_refused(built):
    d, _, half, scope = built
    join = next(joins(d, half, scope))
    with pytest.raises(ValueError, match="特征版本"):
        collate(join, next(d.batches(2)), "other")
    with pytest.raises(ValueError, match="缺少"):
        collate(join, next(d.batches(2, columns=[d.features.features[0].name])), d.features.feature_version)


def loaded(ds, workers):
    return list(DataLoader(ds, batch_size=None, num_workers=workers, multiprocessing_context="spawn" if workers else None))


def test_loader_reads_by_column(built):
    d, rows, half, scope = built
    join = next(joins(d, half, scope))
    plain, fast = (loaded(SliceDataset(d, join, batch_size=5, columnar=c), 0) for c in (False, True))
    assert [b["sample_id"] for b in plain] == [b["sample_id"] for b in fast] and all(torch.equal(a["static"], b["static"]) for a, b in zip(plain, fast, strict=True))
    split = [i for b in loaded(SliceDataset(d, join, batch_size=5, columnar=True), 2) for i in b["sample_id"]]
    assert len(split) == len(rows) and set(split) == {s.sample.sample_id for s in rows}


def test_shuffling_by_column_keeps_every_row_intact(built):
    d, _, half, scope = built
    join = list(joins(d, half, scope))[2]
    ds = SliceDataset(d, join, batch_size=3, sample_ids=scope.ids, shuffle=(1, scope), buffer=7, columnar=True)
    first, again = loaded(ds, 0), loaded(ds, 0)
    order = [i for b in first for i in b["sample_id"]]
    assert order == [i for b in again for i in b["sample_id"]] and sorted(order) == sorted(scope.ids) and order != [s.sample.sample_id for s in half]
    by_id = {s.sample.sample_id: s for s in half}
    for b in first:
        want = join([by_id[i] for i in b["sample_id"]])
        assert np.array_equal(b["static"].numpy(), want.static.x.astype(np.float32)) and all(np.array_equal(b["series"][n]["x"].numpy(), s.x) for n, s in want.series.items())
    ds.set_epoch(1)
    assert [i for b in loaded(ds, 0) for i in b["sample_id"]] != order
    with pytest.raises(ValueError, match="训练段"):
        loaded(SliceDataset(d, join, batch_size=3, shuffle=(1, scope), columnar=True), 0)


def test_buffer_is_a_real_upper_bound(built):
    """每段至多 buffer 个：7 与 3 取 6，不向上取成 9。"""
    d, _, half, scope = built
    join, order = next(joins(d, half, scope)), [s.sample.sample_id for s in half]
    got = [i for b in stream(d, join, batch_size=3, sample_ids=scope.ids, shuffle=(1, scope), buffer=7) for i in b.ids]
    assert all(set(got[k : k + 6]) == set(order[k : k + 6]) for k in range(0, len(order), 6))
    ds = SliceDataset(d, join, batch_size=3, sample_ids=scope.ids, shuffle=(1, scope), buffer=7, columnar=True)
    assert ds.config() == {"batch_size": 3, "columnar": True, "shuffle_seed": 1, "buffer": 7, "segment": 6, "shard": [0, 1]}
    with pytest.raises(ValueError, match="buffer"):
        next(stream(d, join, batch_size=8, sample_ids=scope.ids, shuffle=(1, scope), buffer=7))


@pytest.mark.parametrize("which", ["static", "series", "both"])
def test_column_training_refuses_preprocessors_of_another_fold(built, which):
    d, rows, half, scope = built
    join, later = next(joins(d, half, scope)), Scope(1, rows[-1].sample.decision_time_ns + 1, frozenset(s.sample.sample_id for s in rows))
    other = next(joins(d, rows, later))
    mixed = Collator(join.static if which == "series" else other.static, join.series if which == "static" else other.series)
    targets = Targets.of(scope, dict.fromkeys(scope.ids, 1), half)
    for how in ({"targets": targets}, {"targets": targets, "shuffle": (1, scope)}, {"sample_ids": scope.ids, "shuffle": (1, scope)}):
        with pytest.raises(ValueError, match="训练范围"):
            next(iter(SliceDataset(d, mixed, batch_size=3, columnar=True, **how)))
    with pytest.raises(ValueError, match="训练范围"):
        next(stream(d, mixed, batch_size=3, sample_ids=scope.ids, shuffle=(1, scope)))
    assert next(iter(SliceDataset(d, join, batch_size=3, columnar=True, targets=targets)))["y"].tolist() == [1, 1, 1]


@pytest.mark.parametrize("which", ["static", "series", "both", "targets"])
def test_column_training_refuses_statistics_from_a_revised_snapshot(built, which):
    d, _, half, scope = built
    join, revised = next(joins(d, half, scope)), [replace(s, snapshot_id="revised") for s in half]
    other = next(joins(d, revised, scope))
    mixed = Collator(other.static if which in ("static", "both") else join.static, other.series if which in ("series", "both") else join.series)
    targets = Targets.of(scope, dict.fromkeys(scope.ids, 1), revised if which == "targets" else half)
    for how in ({"targets": targets}, {"targets": targets, "shuffle": (1, scope)}):
        with pytest.raises(ValueError, match="快照"):
            next(iter(SliceDataset(d, mixed, batch_size=3, columnar=True, **how)))
    if which != "targets":
        with pytest.raises(ValueError, match="快照"):
            next(stream(d, mixed, batch_size=3, sample_ids=scope.ids, shuffle=(1, scope)))


def test_shuffled_shards_cover_every_sample_once(built):
    d, _, half, scope = built
    join = next(joins(d, half, scope))
    got = [[i for b in stream(d, join, batch_size=2, sample_ids=scope.ids, shard=(k, 3), shuffle=(1, scope), buffer=5) for i in b.ids] for k in range(3)]
    assert sorted(i for part in got for i in part) == sorted(scope.ids)


def opened(d, use, licenses):
    return Dataset(d.root, use=use, licenses=licenses)


@pytest.mark.parametrize("columnar", [False, True])
def test_training_needs_a_training_licence_and_notices_withdrawal(built, columnar):
    d, _, half, scope = built
    join, names = next(joins(d, half, scope)), {s["name"] for s in d.manifest["manifest"]["sources"]}
    full, local = License(*["allowed"] * 6, basis="测试"), License(local_use="allowed", basis="测试")
    how = dict(batch_size=2, sample_ids=scope.ids, shuffle=(1, scope), columnar=columnar)
    with pytest.raises(PermissionError, match="训练用途"):  # 仅准许本地研究，且如实以该用途打开
        next(iter(SliceDataset(opened(d, "local_use", lambda: dict.fromkeys(names, local)), join, **how)))
    for licence in (local, License()):
        with pytest.raises(PermissionError, match="training"):
            next(iter(SliceDataset(opened(d, "training", lambda x=licence: dict.fromkeys(names, x)), join, **how)))
    now = dict.fromkeys(names, full)
    batches = iter(SliceDataset(opened(d, "training", lambda: now), join, **how))
    assert next(batches)["sample_id"]
    now.update(dict.fromkeys(names, local))  # 撤回训练许可，同一段里还没交出的小批也不再给
    with pytest.raises(PermissionError, match="training"):
        next(batches)


def test_large_integers_with_gaps_are_divided_once(tmp_path):
    """超过 2^53 的定点数先转浮点会多舍入一次，含空值的列尤其容易被转成浮点。"""
    big = next(n for n in range(2**53 + 1, 2**53 + 999, 2) if n / 100 != float(n) / 100)
    w = world("btc15m")
    m, name = manifest(w, "btc15m"), next(f.name for f in w.extractor.features.features if f.dtype == "fixed" and f.places == 2)

    def changed():
        for k, s in enumerate(build(w.universe, partial(opener, "btc15m", 6, 1), m.snapshot_id)):
            stamp = next(v.stamp for v in s.values if v.stamp)
            yield replace(s, values=tuple(v if v.name != name else Value(name, None, "not_yet_available") if k % 2 else Value(name, big, stamp=stamp) for v in s.values))

    write(tmp_path / "d", m, w.extractor.features, w.universe, changed(), partition_ns=H)
    d = Dataset(tmp_path / "d", use="training")
    rows = list(d.slices())
    scope = Scope(0, rows[-1].sample.decision_time_ns + 1, frozenset(s.sample.sample_id for s in rows))
    join = Collator(TabularPrep.fit(d.features, rows, scope, style="tree"), SeriesPrep.fit(d.features, rows, scope))
    (b,) = (collate(join, b, d.features.feature_version) for b in d.batches(1000))
    same(b, join(rows))
    got = b.static.x[:, b.static.names.index(name)]
    assert set(got[~np.isnan(got)]) == {big / 100} and np.isnan(got).any()
