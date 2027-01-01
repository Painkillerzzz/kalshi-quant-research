import json
from dataclasses import replace

import pytest
from learn_samples import BOTH, H, HAVE, T0, Memory, ids, needs, piece, stamp, step

from kqr.data.types import FeatureSet, FeatureSpec, Sequence, SequenceSpec, Slice, Step

pytestmark = needs("numpy")
if HAVE["numpy"]:
    import numpy as np

    from kqr.learn.sequences import CODES, Collator, SeriesPrep, Take, stream
    from kqr.learn.tabular import TabularPrep
    from kqr.learn.training import Scope


def history(i, n, gone=()):
    """第 i 小时之前每小时一步，价格随时刻变化。"""
    t = T0 + i * H
    out = []
    for k in range(n, 0, -1):
        at = t - k * H
        p = (at // H) % 97
        out.append(step(at, (p, 5, None, None, p + 1, 6, None, None)) if k not in gone else step(at, (None,) * 8, "halted"))
    return out


ROWS = [piece(i, gap=i, venue="ab"[i % 2], steps=history(i, i % 5)) for i in range(50)]
if HAVE["numpy"]:
    SCOPE = Scope(0, T0 + 40 * H, frozenset(ids(ROWS[:40])))
    PREP = SeriesPrep.fit(BOTH, ROWS[:40], SCOPE)
    STATIC = TabularPrep.fit(BOTH, ROWS[:40], SCOPE)


def code(name):
    return CODES.index(name)


def test_shape_keeps_side_level_and_channel():
    s = PREP.transform([piece(3, steps=history(3, 2)), piece(4, steps=[])])["book"]
    assert s.x.shape == (2, 4, 2, 2, 2) and s.x.dtype == np.float32 and s.length.tolist() == [2, 0]
    assert s.observed[0, 0, :, :, 0].tolist() == [[True, False], [True, False]] and not s.observed[0, 2:].any()


def test_padding_halt_empty_level_and_zero_are_distinct():
    rows = [*history(5, 2, gone=(2,)), step(T0 + 5 * H, (0, 0, None, None, 0, 0, None, None))]
    s = PREP.transform([piece(5, steps=rows)])["book"]
    assert s.code[0, :, 0, 0, 0].tolist() == [code("halted"), code("observed"), code("observed"), code("padding")]
    assert s.code[0, 2, 0, 1, 0] == code("no_level") and s.observed[0, 2, 0, 0, 0] and (s.x[~s.observed] == 0).all()


def test_times_are_relative_to_the_decision():
    t = T0 + 5 * H
    s = PREP.transform([piece(5, steps=[step(t - 2 * H, seen=t - H), step(t + 3 * H, seen=t - 2 * H)])])["book"]
    assert s.offset_ns[0, :2].tolist() == [-2 * H, 3 * H] and s.age_ns[0, :2].tolist() == [H, 2 * H] and s.age_ns[0, 2] == -1


def test_scaling_is_fitted_on_observed_training_cells_only():
    p = [v for r in ROWS[:40] for s in r.sequences[0].steps for v in (s.values[0], s.values[4])]
    mean, std = PREP.channels["book"][0].mean, PREP.channels["book"][0].std
    assert (mean, std) == (pytest.approx(np.mean(p) / 100), pytest.approx(np.std(p) / 100))
    wild = [*ROWS[:40], *(replace(r, sequences=(Sequence("book", (step(T0, (10**15,) * 8),)),)) for r in ROWS[40:])]
    assert SeriesPrep.fit(BOTH, (r for r in wild if r.sample.sample_id in SCOPE.ids), SCOPE) == PREP == SeriesPrep.fit(BOTH, ROWS[:40][::-1], SCOPE)
    with pytest.raises(ValueError, match="训练段"):
        SeriesPrep.fit(BOTH, ROWS, SCOPE)


def test_fit_is_exact_for_large_integers():
    big = 3 * 10**15
    row = piece(1, steps=[step(T0, (big, 1, big, 1, big, 1, big + 300, 1))])
    c = SeriesPrep.fit(BOTH, [row], SCOPE).channels["book"][0]
    assert c.mean == (4 * big + 300) / 400 and c.std == pytest.approx(1.299038, rel=1e-6)


def test_prep_round_trips_and_rejects_other_versions():
    assert SeriesPrep.from_json(json.loads(json.dumps(PREP.to_json()))) == PREP
    with pytest.raises(ValueError, match="特征版本"):
        PREP.transform([piece(1)])


def test_changed_reason_codes_invalidate_a_saved_prep():
    row = PREP.to_json() | {"codes": list(CODES[::-1])}
    with pytest.raises(ValueError, match="原因编号"):
        SeriesPrep.from_json(row)


def test_take_keeps_the_latest_steps_then_strides_backwards():
    row = [piece(6, steps=history(6, 4))]
    full = PREP.transform(row)["book"]
    a = replace(PREP, take={"book": Take(2)}).transform(row)["book"]
    b = replace(PREP, take={"book": Take(2, stride=2)}).transform(row)["book"]
    assert a.x.shape[1] == 2 and (a.x[0] == full.x[0, 2:4]).all() and (b.x[0] == full.x[0, [1, 3]]).all()
    with pytest.raises(ValueError):
        SeriesPrep.fit(BOTH, ROWS[:40], SCOPE, take={"nope": Take(2)})
    with pytest.raises(ValueError):
        Take(0)


def test_categories_become_codes_and_need_a_frozen_vocabulary():
    def world(categories):
        spec = SequenceSpec("trades", "source", 9 * H, 3, (FeatureSpec("side", "category", "", "方向", ("t",), categories=categories), FeatureSpec("block", "bool", "", "大宗", ("t",))))
        f = FeatureSet("t", "1", (), (spec,))
        steps = tuple(Step(T0 - k * H, v, (None, None), stamp(T0 - k * H)) for k, v in ((3, ("yes", True)), (2, ("no", False)), (1, ("odd", True))))
        return f, Slice(piece(0).sample, "snap", f.feature_version, "g0", (), (), (Sequence("trades", steps),))

    f, row = world(("yes", "no"))
    x = SeriesPrep.fit(f, [row], SCOPE).transform([row])["trades"].x
    assert x[0].tolist() == [[1, 1], [2, 0], [0, 1]]
    with pytest.raises(ValueError, match="词表"):
        SeriesPrep.fit(*(lambda f, r: (f, [r], SCOPE))(*world(())))


def test_one_at_a_time_equals_bulk():
    join = Collator(STATIC, PREP)
    bulk = join(ROWS)
    for i, r in enumerate(ROWS):
        one = join([r])
        assert one.ids[0] == bulk.ids[i] and (one.static.x[0] == bulk.static.x[i]).all()
        for name in ("x", "observed", "code", "length", "offset_ns", "age_ns"):
            assert (getattr(one.series["book"], name)[0] == getattr(bulk.series["book"], name)[i]).all()


def test_trimmed_padding_changes_nothing_but_the_tail():
    full = PREP.transform(ROWS[:3])["book"]
    trim = replace(PREP, trim=True).transform(ROWS[:3])["book"]
    assert trim.x.shape[1] == 2 and (trim.x == full.x[:, :2]).all() and replace(PREP, trim=True).transform([ROWS[0]])["book"].x.shape[1] == 1


ACCESS = Memory(BOTH, tuple(ROWS))


def seen(**kw):
    return [i for b in stream(ACCESS, **kw) for i in ids(b)]


def test_stream_batches_in_order_and_shards_exactly_once():
    assert seen(batch_size=7) == list(ids(ROWS)) and [len(b) for b in stream(ACCESS, batch_size=20)] == [20, 20, 10]
    parts = [seen(shard=(k, 3)) for k in range(3)]
    assert sorted(x for p in parts for x in p) == sorted(ids(ROWS)) and all(parts)


def test_shuffle_is_repeatable_and_only_for_training():
    a, b = (seen(sample_ids=SCOPE.ids, shuffle=(seed, SCOPE), buffer=16) for seed in (1, 2))
    assert a == seen(sample_ids=SCOPE.ids, shuffle=(1, SCOPE), buffer=16) != b and sorted(a) == sorted(b) == sorted(SCOPE.ids)
    with pytest.raises(ValueError, match="训练段"):
        seen(shuffle=(1, SCOPE))


@pytest.mark.parametrize("batch_size", [2, 100])
def test_real_samples_from_anything_but_the_dataset_itself_are_not_streamed(batch_size):
    """数据集以外的读取对象只许交出合成样本；凑不满一批的末批也要核对。"""
    mixed = Memory(BOTH, tuple(piece(i, steps=[step(T0 + i * H - 1)], env="prod" if i == 4 else "synthetic") for i in range(5)))
    got = []
    with pytest.raises(PermissionError, match="只收 Dataset 本身"):
        for b in stream(mixed, batch_size=batch_size):
            got += b
    assert all(s.sample.environment == "synthetic" for s in got)
