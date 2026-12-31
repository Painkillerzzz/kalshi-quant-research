"""账本落盘。存事实与分录；打开时由事实重算，与已存分录逐字节比较。

写入使用调用方的连接与事务，自己不开始也不提交，因此预留可与调用方的意图日志一起提交或一起回滚。
"""

import json
import sqlite3
from contextlib import contextmanager

from .book import Book, BookFailed, Result
from .types import decode, encode

_TABLES = ("ledger_facts", "ledger_entries")
_SCHEMA = [
    "CREATE TABLE IF NOT EXISTS ledger_config(id INTEGER PRIMARY KEY CHECK (id = 1), body TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS ledger_facts(seq INTEGER PRIMARY KEY, at_ns INTEGER NOT NULL, body TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS ledger_entries(seq INTEGER PRIMARY KEY, fact_seq INTEGER NOT NULL, body TEXT NOT NULL)",
    *(
        f"CREATE TRIGGER IF NOT EXISTS {t}_{op} BEFORE {op.upper()} ON {t} BEGIN SELECT RAISE(ABORT, '只追加'); END"
        for t in _TABLES for op in ("update", "delete")
    ),
]


def _dump(row: dict) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def connect(path) -> sqlite3.Connection:
    """独占打开。已有别的进程持有时立即报 locked。"""
    conn = sqlite3.connect(path, timeout=0)
    try:
        conn.execute("PRAGMA locking_mode=EXCLUSIVE")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("BEGIN EXCLUSIVE")
        conn.commit()
    except BaseException:
        conn.close()
        raise
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection):
    """一个写事务。出错即回滚；唯独账本作废要提交，不能随回滚消失。"""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BookFailed:
        conn.commit()
        raise
    except BaseException:
        conn.rollback()
        raise
    conn.commit()


class LedgerStore:
    """调用方回滚事务后，本对象不可再用，须重新构造。"""

    def __init__(self, conn: sqlite3.Connection, environment: str, precision_e6: int, precision_verified: bool):
        if conn.in_transaction:
            raise RuntimeError("打开账本时不得处于事务中")
        self._conn, self.book = conn, Book(environment, precision_e6, precision_verified)
        config = _dump({"environment": environment, "precision_e6": precision_e6, "precision_verified": precision_verified})
        with transaction(conn):
            for sql in _SCHEMA:
                conn.execute(sql)
            conn.execute("INSERT OR IGNORE INTO ledger_config VALUES(1, ?)", (config,))
        if (kept := conn.execute("SELECT body FROM ledger_config").fetchone()[0]) != config:
            raise ValueError(f"账本配置不同: 已有 {kept}，传入 {config}")
        self._facts = 0
        self._load()

    def _load(self) -> None:
        stored = self._conn.execute("SELECT seq, fact_seq, body FROM ledger_entries ORDER BY seq")
        for seq, at_ns, body in self._conn.execute("SELECT seq, at_ns, body FROM ledger_facts ORDER BY seq"):
            self._facts += 1
            start = len(self.book.entries)
            try:
                if seq != self._facts:
                    raise ValueError("事实序号不连续")
                self.book.apply(decode(json.loads(body)), at_ns)
            except BookFailed:
                pass  # 原运行也在此作废，状态照旧
            except (ValueError, KeyError, TypeError) as e:
                raise BookFailed(f"已存事实 {seq} 不一致: {e}") from e
            if self.book.failed:
                start = len(self.book.entries)
            for n, entry in enumerate(self.book.entries[start:], start + 1):
                if stored.fetchone() != (n, seq, _dump(entry.to_row())):
                    raise BookFailed(f"分录 {n} 与由事实重算的结果不一致")
        if stored.fetchone():
            raise BookFailed("分录多于由事实重算的结果，不一致")

    def apply(self, fact, at_ns: int) -> Result:
        """记入一条事实。须已处于事务中，由调用方提交，可用 `transaction`。

        作废（BookFailed）时事实仍写入，须提交，否则重启后看不出该次运行已作废。
        """
        stored = self._conn.execute("SELECT max(seq) FROM ledger_facts").fetchone()[0] or 0
        if stored != self._facts:
            raise RuntimeError("事务已回滚，内存账本超前，须重新打开")
        if not self._conn.in_transaction:
            raise RuntimeError("须在调用方的事务中写入")
        failed_before = self.book.failed
        try:
            result = self.book.apply(fact, at_ns)
        except BookFailed:
            if not failed_before:
                self._write(fact, at_ns, ())
            raise
        if result.status != "duplicate":
            self._write(fact, at_ns, result.entries)
        return result

    def _write(self, fact, at_ns: int, entries) -> None:
        self._facts += 1
        self._conn.execute("INSERT INTO ledger_facts VALUES(?,?,?)", (self._facts, at_ns, _dump(encode(fact))))
        self._conn.executemany(
            "INSERT INTO ledger_entries VALUES(?,?,?)",
            [(int(e.entry_id[1:]), self._facts, _dump(e.to_row())) for e in entries],
        )
