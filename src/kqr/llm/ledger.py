"""可恢复的账本：每次发送之前先落盘，重启后不重发、不退回未对账的额度。在线方式必须有它。

一次实验一个文件，同一时间只许一个进程打开。文件丢了就等于忘了花过多少、问过什么，所以新建与续用要分别写明，
路径写错时不会悄悄从零开始。
"""

import json
import os
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from kqr.core.canonical import digest
from kqr.core.durable import sync
from kqr.llm.types import GenerationRequest, GenerationResult, LastTurn
from kqr.llm.wire import dumps

VERSION = 1
SCHEMA = f"""
BEGIN;
CREATE TABLE predictions (request_id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, done INTEGER NOT NULL DEFAULT 0, result TEXT, link TEXT, seal TEXT, tally TEXT) STRICT;
CREATE TABLE attempts (
    id INTEGER PRIMARY KEY, request_id TEXT NOT NULL REFERENCES predictions, sample_id TEXT NOT NULL, issued_at_ns INTEGER NOT NULL,
    tokens INTEGER NOT NULL, cost_microusd INTEGER NOT NULL, state TEXT NOT NULL CHECK (state IN ('open', 'unknown', 'known', 'reconciled')), note TEXT
) STRICT;
CREATE INDEX by_request ON attempts (request_id);
CREATE TABLE book (predictions INTEGER NOT NULL, attempts INTEGER NOT NULL) STRICT;
INSERT INTO book VALUES (0, 0);
PRAGMA user_version = {VERSION};
COMMIT;
"""


def seal(fingerprint: str, result: str | None, link: str | None) -> str:
    """把结果、它的最后一轮与原请求绑在一起，任何一项换了位置都对不上。防错放，不防蓄意改写。"""
    return digest({"llm-ledger/1": [fingerprint, result, link]})


@dataclass(frozen=True)
class Attempt:
    """一次发送。open 为已准备发出而没有收回结果，unknown 为收回了但用量或费用未知，两者都按预留全额计，等人工对账。"""

    id: int
    request_id: str
    sample_id: str
    issued_at_ns: int
    tokens: int
    cost_microusd: int
    state: str
    note: str | None


@dataclass(frozen=True)
class Known:
    """账本里已有的一次预测。done 而没有 result 的，是内容不许留存。"""

    fingerprint: str
    done: bool
    result: GenerationResult | None
    attempts: int


class Ledger:
    """每个方法是一个事务，返回时已推到持久介质。线程安全。"""

    def __init__(self, path: str | Path, may_store: Callable[[tuple[str, ...]], bool], *, create: bool = False):
        path = Path(path).resolve()  # 绝对路径，否则 SQLite 会把 :memory: 之类当成内存库
        if create:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        elif not path.is_file():
            raise ValueError("账本不存在。首次使用须写明新建；若本应存在，先找回原文件，不要另建")
        self.path, self.may_store, self.lock, self.attached = path, may_store, threading.Lock(), False
        self.db = sqlite3.connect(path, isolation_level=None, timeout=0, check_same_thread=False)
        try:
            for pragma in ("locking_mode = EXCLUSIVE", "synchronous = EXTRA", "fullfsync = ON", "foreign_keys = ON"):
                self.db.execute(f"PRAGMA {pragma}")
            self.db.executescript("BEGIN EXCLUSIVE; COMMIT;")  # 取得后一直持有，直到关闭或进程结束
            if create:
                self.db.executescript(SCHEMA)
                folder = os.open(path.parent, os.O_RDONLY)
                try:
                    sync(folder)
                finally:
                    os.close(folder)
            if self.db.execute("PRAGMA user_version").fetchone() != (VERSION,) or self.db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise ValueError("文件不是本版账本，或已损坏")
            if not os.path.samefile(self.db.execute("PRAGMA database_list").fetchone()[2] or os.devnull, path):
                raise ValueError("账本没有落在指定的文件里")
            self._audit()
        except sqlite3.Error as e:
            self.db.close()
            busy = (getattr(e, "sqlite_errorcode", None) or 0) & 0xFF == sqlite3.SQLITE_BUSY
            raise ValueError("账本正被另一个进程使用" if busy else "文件不是账本，或已损坏") from e
        except BaseException:
            self.db.close()
            raise

    def _audit(self) -> None:
        """打开时逐条核对：少一行、挪一行、改一个数，都不能带着少计的额度往下走。整份换回旧备份看不出来。"""
        whole = self.db.execute("SELECT (SELECT count(*) FROM predictions), (SELECT count(*) FROM attempts)").fetchone()
        sound = self.db.execute("SELECT predictions, attempts FROM book").fetchall() == [whole] and not self.db.execute("PRAGMA foreign_key_check").fetchall()
        if not sound or any(kept != self._tally(request_id) for request_id, kept in self.db.execute("SELECT request_id, tally FROM predictions")):
            raise ValueError("账目对不上，有记录丢失或被改动。停下核查，不要另建")

    def _tally(self, request_id: str) -> str:
        """一次预测名下全部发送的摘要。"""
        rows = self.db.execute("SELECT * FROM attempts WHERE request_id = ? ORDER BY id", (request_id,)).fetchall()
        (fingerprint,) = self.db.execute("SELECT fingerprint FROM predictions WHERE request_id = ?", (request_id,)).fetchone()
        return digest({"llm-ledger-tally/1": [fingerprint, list(map(list, rows))]})

    def _retally(self, request_id: str | None, predictions: int = 0, attempts: int = 0) -> None:
        """与改动在同一事务里。"""
        if request_id is not None:
            self.db.execute("UPDATE predictions SET tally = ? WHERE request_id = ?", (self._tally(request_id), request_id))
        self.db.execute("UPDATE book SET predictions = predictions + ?, attempts = attempts + ?", (predictions, attempts))

    def close(self) -> None:
        self.db.close()

    def attach(self) -> list[tuple[str, int, int, int]]:
        """交给一个 Gate，并给出各样本已用的（次数, 词元, 费用）。只能交一次，否则两边各算各的上限。"""
        with self.lock:
            if self.attached:
                raise ValueError("账本已经交给另一个 Gate")
            self.attached = True
            return self.db.execute("SELECT sample_id, count(*), sum(tokens), sum(cost_microusd) FROM attempts GROUP BY sample_id").fetchall()

    def recall(self, request: GenerationRequest) -> Known | None:
        """读回时重做一遍首次完成时的核对：归属、时刻、来源、证据与截止。不符即报错。指纹不同的只给指纹，由调用方拒绝。"""
        with self.lock:
            row = self.db.execute("SELECT fingerprint, done, result, link, seal, (SELECT count(*) FROM attempts a WHERE a.request_id = p.request_id) FROM predictions p WHERE request_id = ?", (request.request_id,)).fetchone()
        if row is None:
            return None
        fingerprint, done, kept, link, sealed, attempts = row
        result = None
        if fingerprint == request.fingerprint() and done:
            if sealed != seal(fingerprint, kept, link):
                raise ValueError("结果与原请求对不上")
            if kept is not None:
                result = GenerationResult.from_record(json.loads(kept))
                result.check_restored(request, LastTurn.from_record(json.loads(link)))
        return Known(fingerprint, bool(done), result, attempts)

    def send(self, request: GenerationRequest, issued_at_ns: int, tokens: int, cost_microusd: int) -> int:
        """发送之前写下。request 为整次预测的原请求，重试与工具循环的每一次都归到它名下。"""
        with self.lock, self.db as db:  # 出错即回滚
            db.execute("BEGIN")
            new = db.execute("INSERT OR IGNORE INTO predictions (request_id, fingerprint) VALUES (?, ?)", (request.request_id, request.fingerprint())).rowcount
            if db.execute("SELECT fingerprint, done FROM predictions WHERE request_id = ?", (request.request_id,)).fetchone() != (request.fingerprint(), 0):
                raise ValueError("这次预测已经了结，或标识属于另一个请求")
            row = db.execute("INSERT INTO attempts (request_id, sample_id, issued_at_ns, tokens, cost_microusd, state) VALUES (?, ?, ?, ?, ?, 'open')",
                              (request.request_id, request.sample_id, issued_at_ns, tokens, cost_microusd)).lastrowid  # fmt: skip
            self._retally(request.request_id, new, 1)
            return row

    def void(self, attempt: int) -> None:
        """写下之后没有放行，确知没有发出。"""
        with self.lock, self.db as db:
            db.execute("BEGIN")
            request_id = _only(db.execute("DELETE FROM attempts WHERE id = ? AND state = 'open' RETURNING request_id", (attempt,)).fetchall())
            empty = db.execute("DELETE FROM predictions WHERE request_id = ? AND NOT EXISTS (SELECT 1 FROM attempts a WHERE a.request_id = predictions.request_id)", (request_id,)).rowcount
            self._retally(None if empty else request_id, -empty, -1)

    def settle(self, attempt: int, tokens: int, cost_microusd: int, *, known: bool) -> None:
        """未知的须仍按预留给出数目。"""
        self._change("UPDATE attempts SET tokens = ?, cost_microusd = ?, state = ? WHERE id = ? AND state = 'open'", tokens, cost_microusd, "known" if known else "unknown", attempt)

    def finish(self, request: GenerationRequest, last: GenerationRequest, result: GenerationResult) -> None:
        """整次预测的结果，last 为最后发送的一轮。一次也没有放行过的不记：那只是当时的许可或余额不许，改了配置可以再问。"""
        kept = link = None
        if self.may_store(result.sources):
            kept, link = dumps(result.record()), dumps(LastTurn.of(last).record())
        mine = request.fingerprint()
        with self.lock:
            if self.db.execute("SELECT 1 FROM predictions WHERE request_id = ?", (request.request_id,)).fetchone() is None:
                return
            changed = self.db.execute("UPDATE predictions SET done = 1, result = ?, link = ?, seal = ? WHERE request_id = ? AND fingerprint = ? AND done = 0", (kept, link, seal(mine, kept, link), request.request_id, mine)).rowcount
            if changed != 1:
                raise ValueError("这次预测已经了结，或标识属于另一个请求")

    def unreconciled(self) -> list[Attempt]:
        """须与供应商账单核对的各次发送。"""
        with self.lock:
            return [Attempt(*row) for row in self.db.execute("SELECT * FROM attempts WHERE state IN ('open', 'unknown') ORDER BY id")]

    def reconcile(self, attempt: int, tokens: int, cost_microusd: int, note: str) -> None:
        """人工按账单写入实际数目并写明依据，这是退回未知额度的唯一途径。须在交给 Gate 之前做，次数不退，也不因此重发。"""
        if min(tokens, cost_microusd) < 0 or not note.strip():
            raise ValueError("对账须给出非负的数目与依据")
        self._change("UPDATE attempts SET tokens = ?, cost_microusd = ?, state = 'reconciled', note = ? WHERE id = ? AND state IN ('open', 'unknown')", tokens, cost_microusd, note, attempt, stopped=True)

    def _change(self, sql: str, *args, stopped: bool = False) -> None:
        with self.lock, self.db as db:
            if stopped and self.attached:  # 与接管同一把锁：要么接管看到新数目，要么不许改
                raise ValueError("账本已交给 Gate，须停下后再对账")
            db.execute("BEGIN")
            self._retally(_only(db.execute(sql + " RETURNING request_id", args).fetchall()))


def _only(rows: list[tuple[str]]) -> str:
    if len(rows) != 1:
        raise ValueError("账本里没有这次发送，或它已经结清")
    return rows[0][0]
