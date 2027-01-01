"""OMS 的事务库：只追加的意图日志，加由它推导的当前状态表。"""

import fcntl
import json
import os
import sqlite3
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS oms_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) STRICT;
CREATE TABLE IF NOT EXISTS oms_events (
  seq INTEGER PRIMARY KEY, at_ns INTEGER NOT NULL, epoch INTEGER NOT NULL,
  kind TEXT NOT NULL, intent_id TEXT, body TEXT NOT NULL) STRICT;
CREATE TRIGGER IF NOT EXISTS oms_events_no_update BEFORE UPDATE ON oms_events BEGIN SELECT RAISE(ABORT, 'append only'); END;
CREATE TRIGGER IF NOT EXISTS oms_events_no_delete BEFORE DELETE ON oms_events BEGIN SELECT RAISE(ABORT, 'append only'); END;
CREATE TABLE IF NOT EXISTS oms_orders (intent_id TEXT PRIMARY KEY, body TEXT NOT NULL) STRICT;
CREATE TABLE IF NOT EXISTS oms_fills (
  exchange_index INTEGER NOT NULL, fill_id TEXT NOT NULL, status TEXT NOT NULL, body TEXT NOT NULL,
  PRIMARY KEY (exchange_index, fill_id)) STRICT;
CREATE TABLE IF NOT EXISTS oms_alerts (alert_id INTEGER PRIMARY KEY, open INTEGER NOT NULL, body TEXT NOT NULL) STRICT;
"""


FORMAT = "3"  # 日志与订单状态的格式。字段有变即提高，旧库不再接受


class AlreadyRunning(RuntimeError):
    """同一事务库已有实例在运行。"""


class Fenced(RuntimeError):
    """已有更新的实例接管，本实例不得再写。"""


class UnsupportedFormat(RuntimeError):
    """库由其他版本写入，缺少本版所需的事实。不猜测补齐，也不改动原库。"""


class Corrupt(RuntimeError):
    """状态表与日志不一致，不得据此恢复。"""


def dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class Store:
    def __init__(self, path: Path, identity: dict[str, str], clock: Callable[[], int]):
        self.clock, self._pid = clock, os.getpid()
        self._lock = os.open(f"{path.resolve()}.lock", os.O_RDWR | os.O_CREAT, 0o600)
        self.db = None
        try:
            try:
                fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise AlreadyRunning(str(path)) from None
            self.db = sqlite3.connect(path, isolation_level=None)
            if path.stat().st_nlink != 1:
                raise ValueError("事务库不得有硬链接，否则另一路径可绕过锁")
            self.db.executescript("PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;" + SCHEMA)
            self._take_over(identity)
        except BaseException:
            self.close()
            raise

    def _take_over(self, identity: dict[str, str]) -> None:
        self.db.execute("BEGIN IMMEDIATE")
        try:
            if self.meta("epoch") is not None and (found := self.meta("format")) != FORMAT:
                raise UnsupportedFormat(f"事务库格式为 {found or '1'}，本版只支持 {FORMAT}。请保留原库，另建新库")
            for key, value in {"format": FORMAT, **identity}.items():
                if (known := self.meta(key)) not in (None, value):
                    raise ValueError(f"事务库属于 {key}={known}，不是 {value}")
                self.set_meta(key, value)
            self._verify()
            self.epoch = int(self.meta("epoch") or 0) + 1
            self.set_meta("epoch", str(self.epoch))
            self.event("opened", None, {})
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def _verify(self) -> None:
        """由日志重算订单、成交与告警三张状态表并比较。"""
        orders, fills, alerts = {}, {}, {}
        for kind, intent_id, text in self.db.execute("SELECT kind, intent_id, body FROM oms_events ORDER BY seq"):
            table, _, status = kind.partition(":")
            if table == "order":
                orders[intent_id] = text
            elif table == "fill" and status != "conflict":
                body = json.loads(text)
                fills[body["exchange_index"], body["fill_id"]] = status, text
            elif table == "alert":
                body = json.loads(text)
                alert_id = body.pop("alert_id")
                alerts[alert_id] = int(status == "open"), dumps(body)
        if (
            orders != dict(self.db.execute("SELECT intent_id, body FROM oms_orders"))
            or fills != {(a, b): (c, d) for a, b, c, d in self.db.execute("SELECT * FROM oms_fills")}
            or alerts != {a: (b, c) for a, b, c in self.db.execute("SELECT * FROM oms_alerts")}
        ):
            raise Corrupt("状态表与意图日志不一致")

    def close(self) -> None:
        if self.db is not None:
            self.db.close()
        if self._lock is not None:
            os.close(self._lock)
        self.db = self._lock = None

    @contextmanager
    def tx(self):
        """一次写事务。先核对进程与纪元号，因此失去所有权的实例写不进任何东西。"""
        if os.getpid() != self._pid:
            raise Fenced("事务库不得跨进程继承")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            if self.meta("epoch") != str(self.epoch):
                raise Fenced(f"纪元 {self.epoch} 已被 {self.meta('epoch')} 取代")
            yield
            self.db.execute("COMMIT")
        except BaseException:
            if self.db.in_transaction:
                self.db.execute("ROLLBACK")
            raise

    def _write(self, sql: str, args: tuple) -> sqlite3.Cursor:
        if not self.db.in_transaction:
            raise RuntimeError("只能在事务内写入")
        return self.db.execute(sql, args)

    def meta(self, key: str) -> str | None:
        row = self.db.execute("SELECT value FROM oms_meta WHERE key=?", (key,)).fetchone()
        return row and row[0]

    def set_meta(self, key: str, value: str) -> None:
        if self.meta(key) != value:
            self._write("INSERT INTO oms_meta VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))

    def event(self, kind: str, intent_id: str | None, body: dict) -> int:
        return self._write(
            "INSERT INTO oms_events (at_ns, epoch, kind, intent_id, body) VALUES (?,?,?,?,?)",
            (self.clock(), self.epoch, kind, intent_id, dumps(body)),
        ).lastrowid

    def events(self) -> list[dict]:
        rows = self.db.execute("SELECT seq, at_ns, epoch, kind, intent_id, body FROM oms_events ORDER BY seq")
        return [dict(zip(("seq", "at_ns", "epoch", "kind", "intent_id", "body"), (*r[:5], json.loads(r[5])))) for r in rows]

    def put_order(self, intent_id: str, body: dict, cause: str) -> None:
        self.event(f"order:{cause}", intent_id, body)
        self._write("INSERT INTO oms_orders VALUES (?,?) ON CONFLICT(intent_id) DO UPDATE SET body=excluded.body", (intent_id, dumps(body)))

    def orders(self) -> dict[str, dict]:
        return {i: json.loads(b) for i, b in self.db.execute("SELECT intent_id, body FROM oms_orders ORDER BY rowid")}

    def put_fill(self, exchange_index: int, fill_id: str, status: str, body: dict) -> None:
        self.event(f"fill:{status}", None, body)
        self._write(
            "INSERT INTO oms_fills VALUES (?,?,?,?) ON CONFLICT DO UPDATE SET status=excluded.status, body=excluded.body",
            (exchange_index, fill_id, status, dumps(body)),
        )

    def fill(self, exchange_index: int, fill_id: str) -> tuple[str, dict] | None:
        row = self.db.execute("SELECT status, body FROM oms_fills WHERE exchange_index=? AND fill_id=?", (exchange_index, fill_id)).fetchone()
        return row and (row[0], json.loads(row[1]))

    def fills(self, status: str) -> list[dict]:
        return [json.loads(b) for (b,) in self.db.execute("SELECT body FROM oms_fills WHERE status=? ORDER BY rowid", (status,))]

    def open_alert(self, body: dict) -> int:
        alert_id = self._write("INSERT INTO oms_alerts (open, body) VALUES (1,?)", (dumps(body),)).lastrowid
        self.event("alert:open", body["intent_id"], {"alert_id": alert_id, **body})
        return alert_id

    def close_alert(self, alert_id: int, body: dict) -> None:
        self.event("alert:close", body["intent_id"], {"alert_id": alert_id, **body})
        self._write("UPDATE oms_alerts SET open=0, body=? WHERE alert_id=?", (dumps(body), alert_id))

    def alerts(self, only_open: bool = True) -> dict[int, dict]:
        return {i: json.loads(b) for i, b in self.db.execute("SELECT alert_id, body FROM oms_alerts WHERE open>=? ORDER BY alert_id", (int(only_open),))}
