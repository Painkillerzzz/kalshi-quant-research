import json
from dataclasses import replace

import pytest
from learn_samples import BOTH, GAP, H, HAVE, S, T0, TABLE, VENUE, ids, needs, piece, stamp

from kqr.data.types import FeatureSet, Value

pytestmark = needs("numpy")
if HAVE["numpy"]:
    import numpy as np

    from kqr.learn.linear import RidgeValue, SoftmaxLinear
    from kqr.learn.tabular import TabularPrep, group_weights
    from kqr.learn.training import Scope, Targets

    CUT = T0 + 40 * H
    ROWS = [piece(i, gap=i, venue="ab"[i % 2], opened=i % 3 == 0) for i in range(60)]
    SCOPE = Scope(0, CUT, frozenset(ids(ROWS[:40])))


def test_scope_comes_from_the_shared_allocation():
    from types import SimpleNamespace as N

    a = N(fold=N(index=2, fit_time_ns=CUT), ids=lambda name: {"train": ("x", "y")}[name])
    assert Scope.of(a) == Scope(2, CUT, frozenset("xy"))


def test_targets_only_cover_training_samples():
    train = ids(ROWS[:3])
    t = Targets.of(SCOPE, {train[1]: 1, train[0]: 0}, [*ROWS[:3]])
    assert t.ids == tuple(sorted(train[:2])) and t.without_target == (train[2],)
    with pytest.raises(ValueError, match="训练段"):
        Targets.of(SCOPE, {ids(ROWS)[50]: 1}, ROWS)
    assert t.digest != Targets.of(SCOPE, {train[1]: 1, train[0]: 1}, [*ROWS[:3]]).digest


def test_fit_refuses_samples_outside_training_or_decided_after_cutoff():
    with pytest.raises(ValueError, match="训练段"):
        TabularPrep.fit(TABLE, ROWS[:41], SCOPE)
    with pytest.raises(ValueError, match="训练段"):
        TabularPrep.fit(TABLE, ROWS[:41], Scope(0, CUT, frozenset(ids(ROWS))))
    with pytest.raises(ValueError, match="为空"):
        TabularPrep.fit(TABLE, [], SCOPE)


def test_validation_and_test_extremes_do_not_move_the_fit():
    wild = [*ROWS[:40], *(piece(i, gap=10**12, venue="zz") for i in range(40, 60))]
    a, b = (TabularPrep.fit(TABLE, (r for r in rows if r.sample.sample_id in SCOPE.ids), SCOPE) for rows in (ROWS, wild))
    assert a == b and a.digest() == b.digest()


def test_fit_ignores_row_order_and_round_trips():
    a = TabularPrep.fit(TABLE, ROWS[:40], SCOPE)
    assert a == TabularPrep.fit(TABLE, ROWS[:40][::-1], SCOPE) == TabularPrep.from_json(json.loads(json.dumps(a.to_json())))


def test_missing_unknown_and_true_zero_stay_apart():
    p = TabularPrep.fit(TABLE, ROWS[:40], SCOPE)
    b = p.transform([piece(100, gap=0), piece(101, gap=None), piece(102, venue="zz"), piece(103, venue=None, opened=None)])
    at = {n: i for i, n in enumerate(b.names)}
    assert b.names == ("gap", "gap?missing", "venue=a", "venue=b", "venue?unknown", "venue?missing", "open", "open?missing")
    assert b.x[:, at["gap?missing"]].tolist() == [0, 1, 0, 0] and b.x[0, at["gap"]] != b.x[1, at["gap"]]
    assert b.x[:, at["venue?unknown"]].tolist() == [0, 0, 1, 0] and b.x[:, at["venue?missing"]].tolist() == [0, 0, 0, 1]
    assert b.x[:, at["open?missing"]].tolist() == [0, 0, 0, 1] and np.isfinite(b.x).all()
    assert b.reasons[1].tolist() == ["not_yet_available", None, None]


def test_scaling_uses_registered_places():
    p = TabularPrep.fit(TABLE, ROWS[:40], SCOPE)
    gap = np.arange(40) / 100
    assert p.transform([piece(7, gap=7)]).x[0, 0] == pytest.approx((0.07 - gap.mean()) / gap.std())


def test_tree_style_keeps_nan_and_codes():
    p = TabularPrep.fit(TABLE, ROWS[:40], SCOPE, style="tree")
    b = p.transform([piece(100, gap=150), piece(101, gap=None, venue="zz"), piece(102, venue=None)])
    assert b.names == ("gap", "venue", "open") and b.x[0].tolist() == [1.5, 1, 1] and np.isnan(b.x[1, 0]) and b.x[1:, 1].tolist() == [0, -1]


def test_frozen_vocabulary_wins_over_what_training_saw():
    f = FeatureSet("unit", "2", (GAP, replace(VENUE, categories=("b", "a", "never")), TABLE.features[2]))
    rows = [replace(r, feature_version=f.feature_version) for r in ROWS[:40]]
    assert TabularPrep.fit(f, rows, SCOPE, style="tree").columns[1].vocabulary == ("b", "a", "never")


def test_columns_follow_names_and_versions_must_match():
    p = TabularPrep.fit(TABLE, ROWS[:40], SCOPE)
    with pytest.raises(ValueError, match="特征版本"):
        p.transform([piece(1, steps=[])])
    with pytest.raises(ValueError, match="特征版本"):
        TabularPrep.fit(BOTH, ROWS[:2], SCOPE)
    with pytest.raises(ValueError, match="缺少特征"):
        p.transform([replace(ROWS[0], values=ROWS[0].values[:2])])
    shuffled = replace(ROWS[0], values=ROWS[0].values[::-1])
    assert (p.transform([shuffled]).x == p.transform([ROWS[0]]).x).all()


def test_column_never_observed_in_training_is_harmless():
    rows = [piece(i, gap=None, venue=None) for i in range(5)]
    b = TabularPrep.fit(TABLE, rows, SCOPE).transform([piece(9, gap=5)])
    assert np.isfinite(b.x).all()


def test_float_features_and_integers_beyond_float_range_of_exactness():
    f = FeatureSet("unit", "3", (replace(GAP, dtype="float", places=0),))
    v = lambda x: replace(ROWS[0], feature_version=f.feature_version, values=(Value("gap", x, stamp=stamp(T0 - S)),))  # noqa: E731
    p = TabularPrep.fit(f, [v(0.25)], SCOPE, style="tree")
    assert p.transform([v(0.1)]).x[0, 0] == 0.1


def test_batch_reorders_by_sample_and_exports_to_arrow():
    b = TabularPrep.fit(TABLE, ROWS[:40], SCOPE).transform(ROWS[:5])
    back = b.take(b.ids[::-1])
    assert back.ids == b.ids[::-1] and (back.x == b.x[::-1]).all() and back.groups == b.groups[::-1]
    if HAVE["pyarrow"]:
        t = b.to_arrow()
        assert t.column_names == ["sample_id", *b.names] and t.column("gap").to_pylist() == b.x[:, 0].tolist()


def test_repeated_decisions_of_one_group_share_one_unit_of_weight():
    assert group_weights(("a", "a", "b")).tolist() == [0.5, 0.5, 1.0]


def test_softmax_recovers_direction_and_is_repeatable():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 2))
    y = (x[:, 0] + 0.3 * rng.normal(size=400) < 0).astype(int)
    p = SoftmaxLinear(classes=2).fit(x, y, np.ones(400)).predict(x)
    assert np.allclose(p.sum(1), 1) and (p >= 0).all() and ((p[:, 1] > 0.5) == y).mean() > 0.9
    again = SoftmaxLinear.from_state(SoftmaxLinear(classes=2).fit(x, y, np.ones(400)).state())
    assert (again.predict(x) == p).all()


def test_softmax_without_signal_returns_weighted_frequencies():
    p = SoftmaxLinear(classes=3).fit(np.zeros((4, 1)), np.array([0, 0, 0, 1]), np.array([1.0, 1, 1, 3])).predict(np.zeros((1, 1)))[0]
    assert p[0] == pytest.approx(0.5, abs=0.02) and p[2] < 0.02


def test_ridge_recovers_a_line_and_refuses_missing():
    x = np.arange(10.0)[:, None]
    m = RidgeValue(l2=1e-9).fit(x, 3 * x[:, 0] + 2, np.ones(10))
    assert RidgeValue.from_state(m.state()).predict(np.array([[20.0]]))[0] == pytest.approx(62)
    with pytest.raises(ValueError, match="缺失"):
        m.predict(np.array([[np.nan]]))
