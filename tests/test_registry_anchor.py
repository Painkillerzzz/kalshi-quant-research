"""登记库的外部锚点：复制、回退或另建的登记库不能继续登记，尝试不漏计。"""

import os
import shutil
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path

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
@pytest.mark.parametrize("between", [False, True])  # 原件提交锚点之后、提交登记库之前，是否让复制件先走完
def test_a_rival_copy_between_check_and_write_cannot_be_overwritten(tmp_path, e, monkeypatch, ours, theirs, between):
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
        begun = False
        try:
            with opened(tmp_path, "copy") as new:
                begun = True
                new.begin(started(e, seed=3))
                done.append(3)
        except Killed:
            if begun:  # 打开时先替原件补完那一行，停在那里的还没有登记自己的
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
        elif between and at == "before_commit" and threads:
            threads[0].join(5)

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


def recorded(path, sql="SELECT coalesce((SELECT chain FROM log ORDER BY seq DESC LIMIT 1), '')"):
    with sqlite3.connect(path) as db:
        return db.execute(sql).fetchone()


def heads(tmp_path):
    return recorded(tmp_path / "r.sqlite"), recorded(tmp_path / "anchor.sqlite", "SELECT head, pending FROM anchor")


USES = {
    "attempts": lambda r, e: r.attempts(e.family_id), "multiplicity": lambda r, e: r.multiplicity(e.family_id), "begin": lambda r, e: r.begin(started(e, seed=9)),
    "register": lambda r, e: r.register(experiment(title="另一个")), "open_dev": lambda r, e: r.open_dev(e.experiment_id), "dev_runs": lambda r, e: r.dev_runs(e.experiment_id),
    "interrupted_blinds": lambda r, e: r.interrupted_blinds(), "blind": lambda r, e: r.blind(started(e, phase="blind", fold=None), lambda terms: pytest.fail("不得交出盲测")),
}  # fmt: skip


@pytest.mark.parametrize("use", USES)
def test_a_connection_opened_before_the_anchor_cannot_go_on(tmp_path, use):
    """G5-EVAL-163-03：A 不带锚点打开空库并保持连接，B 随后接上锚点并登记。A 的任何操作都须拒绝，两份末行不变，B 照常继续。"""
    e = experiment()
    with opened(tmp_path, anchor=None) as old, opened(tmp_path) as new:
        new.register(e)
        new._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        copied(tmp_path, "copy")
        assert recorded(tmp_path / "copy.sqlite") == recorded(tmp_path / "r.sqlite") != ("",)
        before = heads(tmp_path)
        with pytest.raises(StaleRegistry):
            USES[use](old, e)
        assert heads(tmp_path) == before
        new.begin(started(e, seed=1))
        assert new.attempts(e.family_id) == 1
    with opened(tmp_path) as r:
        r.verify()
        assert [b["seed"] for b in r._bodies("begin")] == [1]
    with pytest.raises(StaleRegistry):  # 已同步过的旧副本没有这次尝试，不能继续
        opened(tmp_path, "copy")


ATTACH = """
import sys
from pathlib import Path
from kqr.research.registry import Registry, StaleRegistry
d = Path(sys.argv[1])
try:
    with Registry(d / "r.sqlite", sealed=d / "s", anchor=d / "anchor.sqlite"):
        print("attached")
except StaleRegistry:
    print("refused")
"""


@pytest.mark.parametrize("ours", ["read", "append"])
def test_attaching_the_anchor_waits_for_an_operation_under_way(tmp_path, monkeypatch, ours):
    """另一个进程在 A 核对之后、写入之前接锚点：要么等 A 写完后因已有记录而拒绝，要么接上而 A 此后不能再用。"""
    e, others = experiment(), []

    def step(at):
        if at == "checked" and not others:
            others.append(subprocess.Popen([sys.executable, "-c", ATTACH, str(tmp_path)], stdout=subprocess.PIPE, text=True, env=os.environ | {"PYTHONPATH": str(Path(registry.__file__).parents[2])}))
            with pytest.raises(subprocess.TimeoutExpired):
                others[0].wait(1)

    with opened(tmp_path, anchor=None) as old:
        monkeypatch.setattr(registry, "_step", step)
        if ours == "read":
            assert old.attempts(e.family_id) == 0
        else:
            old.register(e)
        told = others[0].communicate(timeout=60)[0].strip()
        monkeypatch.undo()
        if ours == "append":
            assert told == "refused"
            old.begin(started(e, seed=1))
            assert old.attempts(e.family_id) == 1
        else:
            assert told == "attached"
            with pytest.raises(StaleRegistry):
                old.register(e)


@pytest.mark.parametrize("use", [k for k in USES if k != "blind"])
def test_real_experiments_left_in_an_unanchored_registry_cannot_be_used(tmp_path, use):
    """旧版本留下的、没有锚点却含非合成实验的登记库：使用时拒绝，不只在登记时拦。"""
    real = experiment(scope=experiment().as_dict()["scope"] | {"environment": "production"})
    with opened(tmp_path, anchor=None) as r:
        with r._write():
            r._append("experiment", real.experiment_id, real.as_dict())
        head = r.head()
        with pytest.raises(ValueError, match="非合成"):
            USES[use](r, real)
        assert r.head() == head


def test_a_stale_copy_may_be_inspected_but_cannot_sign_a_report(tmp_path, e):
    """G5-EVAL-163-04：两份已打开的同步副本，一份继续追加。另一份的链条仍完整，可作本地诊断，但不得给出供报告引用的末行。"""
    copied(tmp_path, "copy")
    with opened(tmp_path) as old, opened(tmp_path, "copy") as new:
        assert old.current_head() == new.current_head() == old.head()
        new.begin(started(e, seed=2))
        old.verify()
        assert old.head() and old.experiment(e.experiment_id) == e
        before = old.head(), new.head()
        with pytest.raises(StaleRegistry):
            old.current_head()
        assert (old.head(), new.head()) == before and new.current_head() == new.head()


def test_a_broken_chain_cannot_sign_a_report(tmp_path, e):
    with opened(tmp_path) as r:
        r._db.execute("DROP TRIGGER log_no_update")
        r._db.execute("UPDATE log SET body='{}' WHERE kind='begin'")
        with pytest.raises(ValueError, match="摘要链"):
            r.current_head()
