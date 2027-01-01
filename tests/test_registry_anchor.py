"""登记库的外部锚点：复制、回退或另建的登记库不能继续登记，尝试不漏计。"""

import shutil

import pytest
from test_registry import experiment, started

import kqr.research.registry as registry
from kqr.research.registry import Registry, StaleRegistry


def opened(tmp_path, name="r", anchor="anchor.sqlite"):
    return Registry(tmp_path / f"{name}.sqlite", sealed=tmp_path / f"{name}-sealed", anchor=tmp_path / anchor if anchor else None)


def copied(tmp_path, name):
    shutil.copy(tmp_path / "r.sqlite", tmp_path / f"{name}.sqlite")


@pytest.fixture
def e(tmp_path):
    e = experiment()
    with opened(tmp_path) as r:
        r.register(e)
        r.begin(started(e, seed=1))
    return e


def test_reopening_the_same_registry_keeps_counting(tmp_path, e):
    with opened(tmp_path) as r:
        r.begin(started(e, seed=2))
        assert r.attempts(e.family_id) == 2


def test_whichever_copy_goes_on_the_other_is_refused_and_no_attempt_is_lost(tmp_path, e):
    """复制件先登记了一次：它的次数含全部尝试，原件不能再用，也不能给出少一次的校正次数。"""
    copied(tmp_path, "copy")
    with opened(tmp_path, "r") as old, opened(tmp_path, "copy") as new:
        new.begin(started(e, seed=2))
        assert new.attempts(e.family_id) == 2
        for use in (lambda: old.begin(started(e, seed=3)), lambda: old.attempts(e.family_id), lambda: old.multiplicity(e.family_id)):
            with pytest.raises(StaleRegistry):
                use()
    with pytest.raises(StaleRegistry):
        opened(tmp_path, "r")


def test_an_earlier_backup_cannot_replace_the_registry(tmp_path, e):
    copied(tmp_path, "backup")
    with opened(tmp_path) as r:
        r.begin(started(e, seed=2))
    with pytest.raises(StaleRegistry):
        opened(tmp_path, "backup")


def test_an_empty_registry_cannot_start_over_under_the_same_anchor(tmp_path, e):
    with pytest.raises(StaleRegistry):
        opened(tmp_path, "fresh")


def test_an_anchor_must_be_given_from_the_first_record(tmp_path):
    """已有记录而锚点是空的：无从知道此前有没有别的复制件。"""
    with opened(tmp_path, anchor=None) as r:
        r.register(experiment())
    with pytest.raises(StaleRegistry):
        opened(tmp_path)


def test_a_registry_that_had_an_anchor_is_refused_without_it(tmp_path, e):
    with pytest.raises(StaleRegistry):
        opened(tmp_path, anchor=None)


@pytest.mark.parametrize("step", ["before_commit", "before_confirm"])
def test_a_crash_between_the_two_files_loses_nothing(tmp_path, e, monkeypatch, step):
    """锚点已记下、登记库未提交，或登记库已提交、锚点未确认：重开后这次尝试都在，恰好一次。"""

    class Killed(BaseException):
        pass

    def stop(at):
        if at == step:
            raise Killed

    monkeypatch.setattr(registry, "_step", stop)
    r = opened(tmp_path)
    with pytest.raises(Killed):
        r.begin(started(e, seed=2))
    r._db.close()
    monkeypatch.undo()
    with opened(tmp_path) as r:
        assert r.attempts(e.family_id) == 2
        r.verify()
        r.begin(started(e, seed=3))
        assert r.attempts(e.family_id) == 3


def test_a_refused_record_moves_neither_file(tmp_path, e):
    with opened(tmp_path) as r:
        head = r.head()
        with pytest.raises(ValueError):
            r.begin(started(e, fold=99))
        assert r.head() == head
        r.begin(started(e, seed=2))


def test_real_experiments_need_an_anchor(tmp_path):
    real = experiment(scope=experiment().as_dict()["scope"] | {"environment": "production"})
    with opened(tmp_path, anchor=None) as r, pytest.raises(ValueError, match="锚点"):
        r.register(real)
    with opened(tmp_path, "s") as r:
        r.register(real)


def test_a_copy_interrupting_a_half_written_record_keeps_it(tmp_path, e, monkeypatch):
    """原件写到一半时复制件打开并继续：复制件补上那次尝试，原件随后不能再用。"""
    copied(tmp_path, "copy")
    old = opened(tmp_path)

    def rival(at):
        if at == "before_commit":
            monkeypatch.undo()
            with opened(tmp_path, "copy") as new:
                new.begin(started(e, seed=3))
                assert new.attempts(e.family_id) == 3

    monkeypatch.setattr(registry, "_step", rival)
    old.begin(started(e, seed=2))
    with pytest.raises(StaleRegistry):
        old.attempts(e.family_id)
    old.__exit__()
    with opened(tmp_path, "copy") as new:
        new.verify()
        assert new.attempts(e.family_id) == 3
