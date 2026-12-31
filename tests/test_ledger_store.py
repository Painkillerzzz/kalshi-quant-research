"""账本落盘：与调用方同一事务，重启逐字节重建，单写。"""

import json
import sqlite3
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from kqr.ledger.book import BookFailed
from kqr.ledger.store import LedgerStore, connect, transaction
from kqr.ledger.types import CashMove, encode
from test_ledger_book import (
    BAD_ACCOUNTS, EARLY, ENV, LATE, USD, closed, deposit, fill, held_long, market, recount, reserve, settle,
)

FACTS = [deposit(), reserve("O1"), fill("F2", "O1", 5500, 100, at=101), fill("F1", "O1", 5400, 200, at=100), closed("O1", 300)]


def rows(conn):
    return [r[0] for r in conn.execute("SELECT body FROM ledger_entries ORDER BY seq")]


@pytest.fixture
def path(tmp_path):
    return tmp_path / "ledger.sqlite"


def fill_up(conn, facts=FACTS):
    s = LedgerStore(conn, ENV, 100, True)
    for i, f in enumerate(facts):
        with transaction(conn):
            s.apply(f, s.book.last_at_ns + 1)
    return s


def test_reopen_rebuilds_identical_state(path):
    conn = connect(path)
    s = fill_up(conn)
    want, journal = s.book.snapshot(), rows(conn)
    conn.close()
    conn = connect(path)
    again = LedgerStore(conn, ENV, 100, True)
    assert again.book.snapshot() == want and rows(conn) == journal
    assert [json.loads(r) for r in journal] == [e.to_row() for e in again.book.entries]
    with transaction(conn):
        assert again.apply(FACTS[2], 99).status == "duplicate"
    assert rows(conn) == journal


def test_reservation_commits_or_rolls_back_with_the_callers_own_rows(path):
    conn = connect(path)
    conn.execute("CREATE TABLE oms(intent_id TEXT)")
    s = LedgerStore(conn, ENV, 100, True)
    with transaction(conn):
        s.apply(deposit(), 1)
    with pytest.raises(RuntimeError, match="落盘前"), transaction(conn):
        conn.execute("INSERT INTO oms VALUES('O1')")
        s.apply(reserve("O1"), 2)
        raise RuntimeError("落盘前崩溃")
    # 内存已经超前，必须拒绝继续使用
    with pytest.raises(RuntimeError, match="回滚"):
        s.apply(reserve("O2"), 3)
    s = LedgerStore(conn, ENV, 100, True)
    assert s.book.order("O1") is None and s.book.shard(2).reserved_e6 == 0
    assert conn.execute("SELECT count(*) FROM oms").fetchone() == (0,)


def test_apply_outside_a_transaction_is_refused(path):
    conn = connect(path)
    s = LedgerStore(conn, ENV, 100, True)
    with transaction(conn):
        s.apply(deposit(), 1)
    with pytest.raises(RuntimeError, match="事务"):
        s.apply(reserve("O1"), 2)
    assert s.book.order("O1") is None


@pytest.mark.parametrize("config", [("paper", 100, True), (ENV, 10_000, True), (ENV, 100, False)])
def test_configuration_cannot_change_under_an_existing_ledger(path, config):
    conn = connect(path)
    fill_up(conn)
    with pytest.raises(ValueError, match="配置"):
        LedgerStore(conn, *config)


@pytest.mark.parametrize("sql", [
    "UPDATE ledger_entries SET body = replace(body, '1080000', '1080001')",
    "DELETE FROM ledger_entries WHERE seq = (SELECT max(seq) FROM ledger_entries)",
    "DELETE FROM ledger_facts WHERE seq = 2",
    "UPDATE ledger_config SET body = replace(body, 'true', 'false')",
    "INSERT OR REPLACE INTO ledger_facts SELECT seq, at_ns + 1, body, status, chain FROM ledger_facts WHERE seq = 5",
    "INSERT INTO ledger_entries SELECT max(seq) + 1, max(fact_seq), body FROM ledger_entries",
])
def test_history_is_append_only_and_tampering_is_detected(path, sql):
    conn = connect(path)
    fill_up(conn)
    if "max(seq) + 1" not in sql:
        with pytest.raises(sqlite3.IntegrityError, match="只追加"):
            conn.execute(sql)
        conn.rollback()
    for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'").fetchall():
        conn.execute(f"DROP TRIGGER {name}")
    conn.execute(sql)
    conn.commit()
    with pytest.raises((BookFailed, ValueError), match="不一致|配置"):
        LedgerStore(conn, ENV, 100, True)


def test_failed_run_stays_failed_after_reopen(path):
    conn = connect(path)
    s = fill_up(conn, [deposit(2_309_400), reserve("O1"), fill("F1", "O1", 5500, 400), closed("O1", 400), *settle(10_000),
                       reserve("O2", m=market("SYN-B"), limit=9000, count=430), settle(0, rev=1)[0]])
    with pytest.raises(BookFailed), transaction(conn):
        s.apply(settle(0, rev=1)[1], s.book.last_at_ns + 1)
    again = LedgerStore(conn, ENV, 100, True)
    assert again.book.failed and again.book.certification_issues()
    with pytest.raises(BookFailed), transaction(conn):
        again.apply(deposit(mid="D9"), 10**6)


def test_second_writer_process_is_refused(path):
    conn = connect(path)
    fill_up(conn)
    code = f"import sys; sys.path.insert(0, {str(Path(__file__).parents[1] / 'src')!r}); from kqr.ledger.store import connect; connect({str(path)!r})"
    got = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert got.returncode and "locked" in got.stderr


def test_kill_mid_transaction_keeps_only_committed_facts(path):
    code = f"""
import os, sys
sys.path[:0] = [{str(Path(__file__).parents[1] / 'src')!r}, {str(Path(__file__).parent)!r}]
from test_ledger_store import *
conn = connect({str(path)!r})
s = fill_up(conn, FACTS[:2])
conn.execute("BEGIN IMMEDIATE")
s.apply(FACTS[2], 50)
os._exit(9)
"""
    assert subprocess.run([sys.executable, "-c", code], timeout=30).returncode == 9
    s = LedgerStore(connect(path), ENV, 100, True)
    assert s.book.order("O1").booked_e2 == 0 and s.book.order("O1").reserved_e6 == 2_309_400


def test_large_deposit_stays_exact(path):
    conn = connect(path)
    s = fill_up(conn, [CashMove(ENV, "D", "external_flow", 0, 10**12 * USD, "ev")])
    assert s.book.shard(0).available_e6 == 10**18


def test_stale_object_is_refused_even_when_fact_counts_match(path):
    conn = connect(path)
    old = fill_up(conn, FACTS[:1])
    conn.execute("BEGIN")
    old.apply(deposit(mid="GHOST"), 2)
    conn.rollback()
    new = LedgerStore(conn, ENV, 100, True)
    with transaction(conn):
        new.apply(deposit(5 * USD, mid="REAL"), 2)
    with pytest.raises(RuntimeError, match="回滚"), transaction(conn):
        old.apply(reserve("O1"), 3)


def test_quarantined_facts_survive_reopen(path):
    conn = connect(path)
    s = fill_up(conn, [*FACTS, fill("F9", "NOPE")])
    again = LedgerStore(conn, ENV, 100, True)
    assert again.book.certification_issues() == s.book.certification_issues() != []
    assert again.book.last_at_ns == s.book.last_at_ns


def test_editing_a_fact_that_produced_no_entry_is_detected(path):
    conn = connect(path)
    fill_up(conn, [*FACTS, fill("F9", "NOPE")])
    conn.execute("DROP TRIGGER ledger_facts_update")
    conn.execute("UPDATE ledger_facts SET body = replace(body, 'NOPE', 'NOPF')")
    conn.commit()
    with pytest.raises(BookFailed, match="不一致"):
        LedgerStore(conn, ENV, 100, True)


def test_opening_runs_the_full_audit(path, monkeypatch):
    conn = connect(path)
    fill_up(conn)
    monkeypatch.setattr("kqr.ledger.book.Book.audit", lambda self: self._fail("核对不符"))
    with pytest.raises(BookFailed, match="核对不符"):
        LedgerStore(conn, ENV, 100, True)


@pytest.mark.parametrize("config", BAD_ACCOUNTS, ids=str)
def test_bad_account_settings_are_refused_when_creating_and_reopening(path, config):
    conn = connect(path)
    with pytest.raises(ValueError):
        LedgerStore(conn, *config)
    assert conn.execute("SELECT count(*) FROM sqlite_master").fetchone() == (0,)
    LedgerStore(conn, ENV, 100, False)
    with pytest.raises(ValueError):
        LedgerStore(conn, *config)


def test_unverified_precision_is_still_reported_after_reopen(path):
    conn = connect(path)
    s = LedgerStore(conn, ENV, 100, False)
    for f in FACTS:
        with transaction(conn):
            s.apply(f, s.book.last_at_ns + 1)
    again = LedgerStore(conn, ENV, 100, False)
    assert again.book.certification_issues() == s.book.certification_issues() == ["account_precision_unverified"]


@pytest.mark.parametrize("flip", [False, True])
def test_conflicting_rates_in_one_request_stay_isolated_after_reopen(path, flip):
    conn = connect(path)
    s = fill_up(conn, [deposit(), reserve("O1", fees=(LATE, EARLY) if flip else (EARLY, LATE))])
    again = LedgerStore(conn, ENV, 100, True)
    assert again.book.snapshot() == s.book.snapshot() and again.book.shard(2).reserved_e6 == 0
    assert again.book.certification_issues() == s.book.certification_issues() != [] and again.book.blocked


def test_close_corrections_survive_a_restart_after_every_fact(path):
    """重复、异文、迟到旧修订与重启交错，结果须与连续执行一致（G3-CLOSE-01）。"""
    r2 = recount(300, 2, "A")
    steps = [
        (reserve("A", "no", 6000, 300), "applied", None),
        (closed("A", 0), "applied", None),
        (reserve("B", "no", 6000, 300), "applied", None),
        (r2, "applied", None),
        (replace(r2, evidence_id="ev-again"), "duplicate", None),  # 同一更正换证据重送
        (recount(200, 2, "A"), "quarantined", "conflicting_repeat"),
        (recount(200, 2, "A"), "duplicate", "conflicting_repeat"),
        (recount(100, 1, "A"), "applied", "superseded"),
        (recount(100, 1, "A"), "duplicate", "superseded"),
    ]
    head = list(held_long())
    conn, plain = connect(path), connect(":memory:")
    fill_up(conn, head)
    straight = fill_up(plain, head)
    for fact, status, reason in steps:
        s = LedgerStore(conn, ENV, 100, True)
        with transaction(conn):
            got = s.apply(fact, s.book.last_at_ns + 1)
        with transaction(plain):
            assert straight.apply(fact, straight.book.last_at_ns + 1) == got
        assert (got.status, got.reason) == (status, reason), fact
        again = LedgerStore(conn, ENV, 100, True).book
        assert again.snapshot() == s.book.snapshot() == straight.book.snapshot()
        assert again.certification_issues() == straight.book.certification_issues()
    # A 提交在先，平仓额度仍归 A；更正只占用一次
    assert (again.order("A").final_e2, again.order("A").reserved_e6, again.order("B").reserved_e6) == (300, 30_100, 1_280_500)
    assert "close_corrected: A" in again.certification_issues() and again.blocked
    assert rows(conn) == rows(plain)


def test_correction_after_released_cash_was_spent_stops_the_run_for_good(path):
    """释放的钱已被另一订单占用，再上调终态：缺口留痕，停机在重启后仍有效，不能靠重送或入金绕过。"""
    conn = connect(path)
    s = fill_up(conn, [deposit(2_309_400), reserve("O1"), closed("O1", 0), reserve("O2", m=market("SYN-B"))])
    left, fix, now = s.book.shard(2).available_e6, recount(200), s.book.last_at_ns + 1
    need = fill_up(connect(":memory:"), [deposit(), reserve("O1"), closed("O1", 0), fix]).book.order("O1").reserved_e6
    assert 0 <= left < need
    with pytest.raises(BookFailed), transaction(conn):
        s.apply(fix, now)
    stored = conn.execute("SELECT * FROM ledger_facts ORDER BY seq").fetchall(), rows(conn)
    assert json.loads(stored[0][-1][2]) == encode(fix) and stored[0][-1][3] == "failed"  # 修订本身已留存
    for _ in range(2):
        conn.close()
        conn = connect(path)  # 关闭再打开，不沿用原连接（G3-RESTART-01）
        s = LedgerStore(conn, ENV, 100, True)
        assert s.book.certification_issues() == [f"failed: 分户 2 可用现金为负: {left - need}"]
        for fact in (fix, reserve("O3", m=market("SYN-C"), count=1), deposit(mid="D9"), fill("F1", "O1")):
            with pytest.raises(BookFailed), transaction(conn):
                s.apply(fact, now + 1)
        with pytest.raises(BookFailed):
            s.book.quote(reserve("O3").intent, reserve("O3").fees)
    assert (conn.execute("SELECT * FROM ledger_facts ORDER BY seq").fetchall(), rows(conn)) == stored
    assert [row[3] for row in stored[0]].count("failed") == 1


@pytest.mark.parametrize("committed", [False, True], ids=["提交前中断", "提交后中断"])
def test_process_killed_around_the_failing_correction(path, committed):
    """独立进程在作废事实提交前后被杀，重开后结论须与不中断的运行一致。"""
    code = f"""
import os, sys
sys.path[:0] = [{str(Path(__file__).parents[1] / 'src')!r}, {str(Path(__file__).parent)!r}]
from test_ledger_store import *
conn = connect({str(path)!r})
s = fill_up(conn, [deposit(2_309_400), reserve("O1"), closed("O1", 0), reserve("O2", m=market("SYN-B"))])
conn.execute("BEGIN IMMEDIATE")
try:
    s.apply(recount(200), 50)
except BookFailed:
    conn.execute("COMMIT") if {committed} else None
    os._exit(9)
"""
    assert subprocess.run([sys.executable, "-c", code], timeout=30).returncode == 9
    conn = connect(path)
    s = LedgerStore(conn, ENV, 100, True)
    assert bool(s.book.failed) == committed
    if not committed:  # 未提交即未发生，占用照旧；重送后同样作废
        assert (s.book.shard(2).available_e6, s.book.order("O1").final_e2) == (0, 0)
        with pytest.raises(BookFailed), transaction(conn):
            s.apply(recount(200), 50)
        conn.close()
        conn = connect(path)
        s = LedgerStore(conn, ENV, 100, True)
    want = fill_up(connect(":memory:"), [deposit(), reserve("O1"), closed("O1", 0), recount(200)]).book.order("O1").reserved_e6
    assert s.book.certification_issues() == [f"failed: 分户 2 可用现金为负: {-want}"]
    assert [r[0] for r in conn.execute("SELECT status FROM ledger_facts ORDER BY seq")] == ["applied"] * 4 + ["failed"]
    with pytest.raises(BookFailed), transaction(conn):
        s.apply(deposit(mid="D9"), 60)
