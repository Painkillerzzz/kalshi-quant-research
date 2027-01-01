"""数据入口的落盘数据集直接喂给表格与深度模型：换分区、换并行度、逐个读取，得到的张量逐位相同。合成数据。"""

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
    from kqr.data.synthetic import manifest, opener, world
    from kqr.data.view import build
    from kqr.learn import columns, sequences
    from kqr.learn.sequences import Collator, SeriesPrep
    from kqr.learn.tabular import TabularPrep
    from kqr.learn.torchdata import SliceDataset
    from kqr.learn.training import Scope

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


class Forwarding:
    """只转发读取方法的包装器，没有转发 allowed。"""

    use = "training"

    def __init__(self, access):
        self.features, self.snapshot_id, self.batches = access.features, access.snapshot_id, access.batches


@pytest.mark.parametrize("shuffled", [False, True])
def test_columnar_batches_need_a_live_permission_check(built, shuffled):
    """按列成批的读取看不到样本的环境，所以一律须能现场核对许可。"""
    day, _, _, half, scope = built
    with pytest.raises(PermissionError, match="不能现场核对许可"):
        next(columns.stream(Forwarding(day), collator(day.features, half, scope), sample_ids=scope.ids, shuffle=(1, scope) if shuffled else None))
