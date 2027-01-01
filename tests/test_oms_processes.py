"""真实多进程：同时争锁只有一个得手；被暂停的旧实例恢复后不能再写，预留不会二次释放（G6-OMS-21）。"""

import multiprocessing as mp
import os
import signal

import oms_fakes
import pytest
import test_oms_ledger as base
from oms_fakes import intent

from kqr.oms.store import AlreadyRunning, Fenced, Store

SPAWN = mp.get_context("spawn")
WAIT = 60


def contend(path, barrier, tried, out):
    """同时抢锁；得手的一直持有到全部都试过。"""
    for n in range(5):
        barrier.wait(WAIT)
        try:
            store = Store(path, {"environment": "synthetic"}, lambda: 7)
        except AlreadyRunning:
            out.put((n, None))
            tried.wait(WAIT)
        else:
            out.put((n, store.epoch))
            tried.wait(WAIT)
            store.close()


def test_simultaneous_start_has_exactly_one_winner(tmp_path):
    size, out = 6, SPAWN.Queue()
    args = tmp_path / "oms.db", SPAWN.Barrier(size), SPAWN.Barrier(size), out
    children = [SPAWN.Process(target=contend, args=args) for _ in range(size)]
    try:
        for c in children:
            c.start()
        results = [out.get(timeout=WAIT) for _ in range(5 * size)]
        for c in children:
            c.join(WAIT)
        assert [c.exitcode for c in children] == [0] * size
    finally:
        for c in children:
            c.kill()
    wins = sorted((n, epoch) for n, epoch in results if epoch is not None)
    assert wins == [(n, n + 1) for n in range(5)]  # 每轮恰有一个，纪元逐次加一，失败的一次也没有写入


def old_instance(path, ready, resume, out):
    oms_fakes.FEE_E4 = 0  # 子进程不受父进程的替换影响
    w = base.LedgerWorld(path)
    w.start()
    w.venue.depth["SYN-A"] = 0
    w.oms.submit(intent(tif="gtc"))
    held = w.venue.trade("X1", 400)
    ready.set()
    resume.wait(WAIT)
    final = w.venue.find_orders("i1", "SYN-A", 0)[0]  # 对方此时已终态
    for name, act in {
        "fill": lambda: w.oms.on_fills([held]), "close": lambda: w.oms.on_order(final), "cancel": lambda: w.oms.request_cancel("i1", "old"),
        "submit": lambda: w.oms.submit(intent("i2")), "tick": w.oms.tick, "sync": w.oms.sync,
    }.items():  # fmt: skip
        try:
            act()
            out.put((name, "done"))
        except Exception as e:  # noqa: BLE001
            out.put((name, type(e).__name__))
    out.put(("sent", w.venue.submits))


def test_paused_instance_cannot_release_again_after_takeover(tmp_path, monkeypatch):
    monkeypatch.setattr("oms_fakes.FEE_E4", 0)
    ready, resume, out = SPAWN.Event(), SPAWN.Event(), SPAWN.Queue()
    child = SPAWN.Process(target=old_instance, args=(tmp_path, ready, resume, out))
    child.start()
    w = base.LedgerWorld(tmp_path)
    try:
        assert ready.wait(WAIT)
        os.kill(child.pid, signal.SIGSTOP)
        with pytest.raises(AlreadyRunning):  # 暂停的进程仍持有锁
            w.start()
        (tmp_path / "oms.db.lock").unlink()  # 人工判定旧实例已死，强行接管
        w.start(sync=False)
        w.oms.sync()
        w.oms.request_cancel("i1", "new")
        w.oms.sync()
        assert w.oms.sync() == [] and w.oms.order("i1").state == "CANCELED" and w.reserved() == 0
        assert len(base.facts(w.oms, "OrderClosed")) == 1
        before = dump(w)
        os.kill(child.pid, signal.SIGCONT)
        resume.set()
        outcome = dict(out.get(timeout=WAIT) for _ in range(7))
        child.join(WAIT)
        assert child.exitcode == 0 and outcome.pop("sent") == ["i1"]
        assert set(outcome.values()) == {Fenced.__name__}, outcome
        assert dump(w) == before and w.accounts[-1].cash_e6() == {0: base.CASH - 400 * 5000} and w.external() == 1
        w.accounts[-1].state.audit()
    finally:
        child.kill()
        if w.oms:
            w.oms.close()


def dump(w):
    tables = [t for (t,) in w.oms.store.db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    return {t: w.oms.store.db.execute(f"SELECT * FROM {t}").fetchall() for t in tables}
