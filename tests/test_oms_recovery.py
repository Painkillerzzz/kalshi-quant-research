"""G6-OMS-17：账本作废与提交失败、撤单超时、尾笔成交、双实例接管叠加。全部为合成的确定性故障注入。"""

import contextlib
import sqlite3

import pytest
from oms_fakes import intent
from test_oms_ledger import CASH, consistent, facts, w  # noqa: F401 夹具

from kqr.ledger.book import Book, BookFailed
from kqr.oms.ports import AccountFailed
from kqr.oms.store import Fenced


class FailingCommit:
    """下一次 COMMIT 报错，其余照转。"""

    def __init__(self, db):
        self._db, self.failed = db, 0

    def execute(self, sql, *args):
        if sql == "COMMIT" and not self.failed:
            self.failed += 1
            raise sqlite3.OperationalError("disk I/O error")
        return self._db.execute(sql, *args)

    def __getattr__(self, name):
        return getattr(self._db, name)


def breach(monkeypatch, times=None):
    """有成交入账即违反恒等式；`times` 为空时每次都违反，重启重放也会重现。"""
    check, hits = Book._check, []

    def broken(self, shard):
        if any(m.fills for m in self._markets.values()) and (times is None or len(hits) < times):
            hits.append(1)
            raise BookFailed("synthetic breach")
        check(self, shard)

    monkeypatch.setattr(Book, "_check", broken)
    return hits


def two_resting(w):  # noqa: F811
    w.venue.depth["SYN-A"] = 0
    for name in ("i1", "i2"):
        assert w.oms.submit(intent(name, tif="gtc")).state == "OPEN"


def refused(w, name):  # noqa: F811
    return w.oms.submit(intent(name)).state == "REFUSED" and w.venue.submits == ["i1", "i2"]


def log(w):  # noqa: F811
    return w.oms.store.db.execute("SELECT * FROM ledger_facts").fetchall()


def test_failed_commit_of_the_breach_leaves_nothing_behind(w, monkeypatch):  # noqa: F811
    """作废的事实没能提交：内存中的作废账本不得沿用，账本回到提交前；成交原样留存待补记，对账前不下新单，随后只入账一次。"""
    two_resting(w)
    fill, before = w.venue.trade("X1", 400), log(w)
    hits = breach(monkeypatch, times=1)
    w.oms.store.db = db = FailingCommit(w.oms.store.db)
    w.oms.on_fills([fill])
    assert hits == [1] and db.failed == 1 and log(w) == before and not w.accounts[-1].state.failed
    assert w.oms.order("i1").booked_e2 == 0 and w.alerts() == ["fill_not_booked"] and refused(w, "i3")
    for name in ("i1", "i2"):
        w.oms.request_cancel(name, "op")
    w.oms.tick()
    assert w.venue.open_orders() == [] and w.oms.order("i2").state == "CANCELED"
    w.oms.on_fills([fill])
    w.oms.sync()
    assert w.oms.sync() == [] and len(facts(w.oms, "FillBooking")) == 1
    consistent(w, {"SYN-A": 400}, CASH - 400 * 5000)


def test_cancel_times_out_while_a_tail_fill_is_unseen(w):  # noqa: F811
    """撤单其实成功，但之前已有成交而双方都没告诉我们：不按撤单推断零成交，预留留到成交到齐。"""
    two_resting(w)
    fill = w.venue.trade("X1", 400)
    w.venue.lose_cancel_response = True
    for name in ("i1", "i2"):
        w.oms.request_cancel(name, "op")
    held = w.reserved("i1"), w.reserved("i2")
    assert min(held) > 0 and {w.oms.order(i).state for i in ("i1", "i2")} == {"CANCEL_PENDING"} and refused(w, "i3")
    w.oms.tick()
    assert (w.oms.order("i1").state, w.oms.order("i2").state) == ("CLOSING", "CANCELED") and w.reserved("i1") > 0 == w.reserved("i2")
    assert refused(w, "i4")
    for _ in range(2):
        w.oms.on_fills([fill])
    assert w.oms.order("i1").state == "CANCELED" and w.oms.sync() == [] and len(facts(w.oms, "FillBooking")) == 1
    consistent(w, {"SYN-A": 400}, CASH - 400 * 5000)


def test_broken_books_with_cancel_timeouts_and_tail_fills(w, monkeypatch):  # noqa: F811
    """账本已作废，撤单又全部超时：下次查证逐张确认已撤，尾笔成交不再入账，新单始终被拒。"""
    two_resting(w)
    breach(monkeypatch, times=1)
    w.oms.on_fills([w.venue.trade("X1", 400)])
    assert w.accounts[-1].state.failed
    w.venue.lose_cancel_response = True
    tail = w.venue.trade("X2", 100)
    for n in range(3):
        with contextlib.suppress(AccountFailed):  # 撤单先发出；查到终态而账本不能了结时才抛出
            w.oms.tick()
        assert w.venue.open_orders() == [] and refused(w, f"n{n}")
    with pytest.raises(AccountFailed):
        w.oms.tick()
    booked = log(w)
    for _ in range(2):
        w.oms.on_fills([tail])
    assert log(w) == booked and refused(w, "last") and "ledger_failed" in w.oms.sync()


def test_takeover_of_broken_books(w, monkeypatch):  # noqa: F811
    """作废后另一实例接管：旧实例不能再写、撤或记成交；新实例重现作废，逐张撤完，仍不下新单。"""
    two_resting(w)
    breach(monkeypatch)
    fill = w.venue.trade("X1", 400)
    w.oms.on_fills([fill])
    old, before = w.oms, log(w)
    (w.path / "oms.db.lock").unlink()
    w.oms = None  # 不关闭旧实例
    with pytest.raises(AccountFailed):  # 已接管；夹具随后查余额才报错
        w.start(sync=False)
    assert w.oms is not None
    for act in (lambda: old.on_fills([fill]), lambda: old.request_cancel("i2", "op"), lambda: old.submit(intent("i3")), old.tick):
        with pytest.raises(Fenced):
            act()
    assert len(w.venue.open_orders()) == 2 and log(w) == before
    old.close()
    with pytest.raises(AccountFailed):
        w.oms.tick()
    assert w.accounts[-1].state.failed and w.venue.open_orders() == [] and refused(w, "i4") and log(w) == before
