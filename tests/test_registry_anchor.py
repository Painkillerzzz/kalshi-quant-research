"""登记库的外部锚点：复制、回退或另建的登记库不能继续登记，尝试不漏计。"""

import shutil
import threading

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


class Killed(BaseException):
    pass


@pytest.mark.parametrize("theirs", ["confirmed", "pending"])
@pytest.mark.parametrize("ours", ["read", "append", "recover"])
def test_a_rival_copy_between_check_and_write_cannot_be_overwritten(tmp_path, e, monkeypatch, ours, theirs):
    """G5-EVAL-163-01：原件核对锚点之后、写入之前，复制件同时登记。

    谁先谁后都可以，但报告成功的尝试必须留在唯一有效的那条链里，恰好一次；过时的一份不能推进或退回锚点。
    """
    def killed_at(step):
        def stop(at):
            if at == step:
                raise Killed
        return stop

    done, threads = [], []  # done 为报告成功，或锚点已记下的种子
    if ours == "recover":  # 原件上次停在两个文件之间，复制件是此前复制的
        copied(tmp_path, "copy")
        monkeypatch.setattr(registry, "_step", killed_at("before_commit"))
        r = opened(tmp_path)
        with pytest.raises(Killed):
            r.begin(started(e, seed=2))
        r._db.close()
        r._anchor.close()
        done.append(2)
    else:
        copied(tmp_path, "copy")
    main = threading.current_thread()

    def rival():
        try:
            with opened(tmp_path, "copy") as new:
                new.begin(started(e, seed=3))
                done.append(3)
        except Killed:
            done.append(3)
        except StaleRegistry:
            pass

    def step(at):
        if threading.current_thread() is not main:
            if theirs == "pending" and at == "before_commit" and rival_started.is_set():
                raise Killed
        elif at == "checked" and not threads:
            threads.append(threading.Thread(target=rival))
            rival_started.set()
            threads[0].start()
            threads[0].join(0.5)  # 旧实现里复制件在此完成；串行化之后它要等原件结束

    rival_started = threading.Event()
    monkeypatch.setattr(registry, "_step", lambda at: None)
    old = None if ours == "recover" else opened(tmp_path)
    monkeypatch.setattr(registry, "_step", step)
    try:
        if ours == "recover":
            old = opened(tmp_path)
        elif ours == "read":
            old.attempts(e.family_id)
        else:
            old.begin(started(e, seed=4))
            done.append(4)
    except StaleRegistry:
        pass
    threads[0].join()
    if old:
        old._close()
    monkeypatch.undo()
    left = []
    for name in ("r", "copy"):
        try:
            with opened(tmp_path, name) as r:
                r.verify()
                left.append(sorted(b["seed"] for b in r._bodies("begin")))
        except StaleRegistry:
            continue
    assert left and all(x == sorted([1, *done]) for x in left)


def test_a_head_missing_from_the_registry_is_refused(tmp_path, e):
    """非空的锚点末行在登记库里查不到：不得把整份旧日志当作新增。"""
    with opened(tmp_path) as r:
        r._current = lambda: None
        r._anchor.execute("UPDATE anchor SET head=?", ("f" * 64,))
        with pytest.raises(StaleRegistry):
            r.begin(started(e, seed=2))
        assert r._anchor.execute("SELECT head, pending FROM anchor").fetchone() == ("f" * 64, None)
