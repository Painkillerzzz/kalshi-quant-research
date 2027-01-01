"""按列成批读取：与逐个切片逐格相同，批的边界与分区无关，许可照常核对。只用合成数据。"""

from itertools import islice

import pyarrow as pa
import pytest
from test_data_store import WORLDS, save

from kqr.data.columnar import rebatched
from kqr.data.manifest import License
from kqr.data.store import Dataset
from kqr.data.synthetic import DOMAINS, H, manifest, world


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    root = tmp_path_factory.mktemp("sets")
    for d in DOMAINS:
        save(root / d / "day", d)
        save(root / d / "hour", d, partition_ns=H)
    return {d: (Dataset(root / d / "day"), Dataset(root / d / "hour")) for d in DOMAINS}


def plain(b):
    """一批的全部内容，换成普通的列表。"""
    series = {n: {k: {c: x.to_pylist() for c, x in v.items()} if isinstance(v, dict) else v.to_pylist() for k, v in vars(s).items()} for n, s in b.series.items()}
    head = {k: getattr(b, k).to_pylist() for k in ("sample_ids", "group_ids", "decision_time_ns", "exploratory")}
    return head | {"values": {n: x.to_pylist() for n, x in b.values.items()}, "reasons": {n: x.to_pylist() for n, x in b.reasons.items()}, "series": series}


def expected(features, slices):
    """由切片拼出同样的内容。"""
    at = lambda s: s and s.visible_at_ns  # noqa: E731
    series = {}
    for i, spec in enumerate(q for q in features.sequences if q.name in {x.name for x in slices[0].sequences}):
        qs, n = [s.sequences[i] for s in slices], len(spec.channels)
        steps = [x for q in qs for x in q.steps]
        series[spec.name] = {
            "length": [len(q.steps) for q in qs], "at_ns": [x.at_ns for x in steps], "visible_at_ns": [at(x.stamp) for x in steps],
            "values": {c.name: [v for x in steps for v in x.values[k::n]] for k, c in enumerate(spec.channels)},
            "reasons": {c.name: [v for x in steps for v in x.reasons[k::n]] for k, c in enumerate(spec.channels)},
            "reason": [q.reason for q in qs], "truncated": [q.truncated for q in qs],
        }  # fmt: skip
    names = [v.name for v in slices[0].values]
    return {
        "sample_ids": [s.sample.sample_id for s in slices], "group_ids": [s.group_id for s in slices], "decision_time_ns": [s.sample.decision_time_ns for s in slices], "exploratory": [s.exploratory for s in slices],
        "values": {n: [s.values[i].value for s in slices] for i, n in enumerate(names)}, "reasons": {n: [s.values[i].reason for s in slices] for i, n in enumerate(names)}, "series": series,
    }  # fmt: skip


@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("size", [1, 7, 1000])
def test_batches_equal_slices_cell_by_cell_whatever_the_partitions(stored, domain, size):
    for d in stored[domain]:
        rows, got = d.slices(), list(d.batches(size))
        for b in got:
            assert plain(b) == expected(d.features, list(islice(rows, size)))
        assert next(rows, None) is None and [len(b.sample_ids) for b in got[:-1]] == [size] * (len(got) - 1)


@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("size", [7, 1000])
def test_partitions_change_neither_the_order_nor_the_batches(stored, domain, size):
    day, hour = (list(map(plain, d.batches(size))) for d in stored[domain])
    assert day == hour


@pytest.fixture(scope="module")
def large(tmp_path_factory):
    """单个分区的样本多于两次内部读取的行数。"""
    root = tmp_path_factory.mktemp("large") / "d"
    save(root, "btc15m", world("btc15m", size=100), partition_ns=10_000 * H)
    return Dataset(root)


@pytest.mark.parametrize("size", [255, 256, 257, 300])
def test_batches_cross_the_internal_read_size(large, size):
    d = large
    want, got = list(d.slices()), list(d.batches(size))
    assert len(want) > 512 and len(want) % size
    assert [i for b in got for i in b.sample_ids.to_pylist()] == [s.sample.sample_id for s in want]
    assert [len(b.sample_ids) for b in got] == [size] * (len(want) // size) + [len(want) % size]
    assert plain(got[1]) == expected(d.features, want[size : 2 * size])


def test_many_small_pieces_are_joined_once_per_batch(monkeypatch):
    joins, real = [], pa.concat_tables
    monkeypatch.setattr(pa, "concat_tables", lambda tables, **kw: joins.append(len(tables := list(tables))) or real(tables, **kw))
    pieces = [pa.table({"x": [i]}) for i in range(1000)] + [pa.table({"x": list(range(1000, 2100))})]
    got = [t["x"].to_pylist() for t in rebatched(pieces, 500)]
    assert got == [list(range(i, min(i + 500, 2100))) for i in range(0, 2100, 500)]
    assert sum(joins) <= len(pieces) + len(got)


@pytest.mark.parametrize("domain", DOMAINS)
def test_batches_take_the_same_selection_as_slices(stored, domain):
    d = stored[domain][1]
    names = {d.features.features[0].name, d.features.sequences[-1].name}
    ids = [s.sample.sample_id for s in d.slices()]
    for pick in ({"shard": (1, 3)}, {"columns": names}, {"sample_ids": ids[::3]}, {"start_ns": d.get(ids[5]).sample.decision_time_ns}, {"end_ns": d.get(ids[-1]).sample.decision_time_ns}, {"entities": {d.get(ids[3]).sample.entity}}, {"columns": (), "sample_ids": ids[:2]}):
        (b,) = d.batches(1000, **pick)
        assert plain(b) == expected(d.features, list(d.slices(**pick)))
    assert list(d.batches(5, sample_ids=[])) == []
    with pytest.raises(ValueError, match="每批"):
        next(d.batches(0))


def test_batches_are_refused_as_slices_are(tmp_path):
    save(tmp_path / "d", "nba_game")
    now = {s.name: s.license for s in manifest(WORLDS["nba_game"], "nba_game").sources}
    d = Dataset(tmp_path / "d", licenses=lambda: now)
    reading = d.batches(4)
    next(reading)
    now["quote"] = License(local_use="denied")
    with pytest.raises(PermissionError, match="quote"):
        next(reading)
    assert next(d.batches(4, columns=["starts_in"])).values.keys() == {"starts_in"}
    del now["contract"]
    with pytest.raises(PermissionError, match="contract"):
        next(d.batches(4, columns=()))
