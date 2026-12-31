"""意图日志：只追加、单写、防双实例，状态表可由日志重建。"""

import os
import sqlite3
import subprocess
import sys

import pytest

from kqr.oms.store import AlreadyRunning, Corrupt, Fenced, Store

IDENTITY = {"environment": "synthetic", "account": "SYN-ACCOUNT"}


def open_store(path, **identity):
    return Store(path / "oms.db", {**IDENTITY, **identity}, lambda: 7)


def test_second_instance_is_refused_until_first_closes(tmp_path):
    first = open_store(tmp_path)
    with pytest.raises(AlreadyRunning):
        open_store(tmp_path)
    first.close()
    second = open_store(tmp_path)
    assert second.epoch == first.epoch + 1
    second.close()


def test_second_instance_through_symlink_is_refused(tmp_path):
    first = open_store(tmp_path)
    (tmp_path / "alias").symlink_to(tmp_path)
    with pytest.raises(AlreadyRunning):
        open_store(tmp_path / "alias")
    first.close()


def test_other_process_is_refused(tmp_path):
    first = open_store(tmp_path)
    code = (
        "import sys; from pathlib import Path; from kqr.oms.store import Store, AlreadyRunning\n"
        f"try: Store(Path({str(tmp_path / 'oms.db')!r}), {IDENTITY!r}, lambda: 7)\n"
        "except AlreadyRunning: sys.exit(42)"
    )
    env = {**os.environ, "PYTHONPATH": "src"}
    assert subprocess.run([sys.executable, "-c", code], env=env).returncode == 42
    first.close()


def test_superseded_epoch_cannot_write(tmp_path):
    """锁失效（例如锁文件被删）时，旧实例的下一次写入仍被纪元号挡住。"""
    old = open_store(tmp_path)
    (tmp_path / "oms.db.lock").unlink()
    new = open_store(tmp_path)
    with pytest.raises(Fenced):
        with old.tx():
            old.event("x", None, {})
    with new.tx():
        new.event("y", None, {})
    assert [e["kind"] for e in new.events()] == ["opened", "opened", "y"]
    new.close()


def test_database_is_bound_to_identity(tmp_path):
    open_store(tmp_path).close()
    with pytest.raises(ValueError):
        open_store(tmp_path, environment="paper")
    open_store(tmp_path).close()  # 拒绝之后锁已释放


def test_log_is_append_only(tmp_path):
    s = open_store(tmp_path)
    for sql in ("UPDATE oms_events SET kind='z'", "DELETE FROM oms_events"):
        with pytest.raises(sqlite3.IntegrityError):
            s.db.execute(sql)
    s.close()


def test_order_row_and_event_commit_together(tmp_path):
    s = open_store(tmp_path)
    with pytest.raises(RuntimeError):
        with s.tx():
            s.put_order("i1", {"state": "RESERVED"}, "reserved")
            raise RuntimeError
    assert s.orders() == {} and len(s.events()) == 1
    with s.tx():
        s.put_order("i1", {"state": "RESERVED"}, "reserved")
        s.put_order("i1", {"state": "SENDING"}, "sending")
    s.close()
    s = open_store(tmp_path)
    assert s.orders() == {"i1": {"state": "SENDING"}}
    s.close()


def test_state_that_disagrees_with_log_is_corrupt(tmp_path):
    s = open_store(tmp_path)
    with s.tx():
        s.put_order("i1", {"state": "SENDING"}, "sending")
    s.db.execute("UPDATE oms_orders SET body='{\"state\":\"FILLED\"}'")
    s.close()
    with pytest.raises(Corrupt):
        open_store(tmp_path)


def test_write_outside_transaction_is_refused(tmp_path):
    s = open_store(tmp_path)
    with pytest.raises(RuntimeError):
        s.event("x", None, {})
    s.close()
