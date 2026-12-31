"""OMS 测试用的本地模拟交易所与账户替身。

交易所有自己的库文件，因此 OMS 进程被杀后它仍保有外部订单。故障按官方文档的语义模拟：
回报可能丢失、读取可能落后于写入、已了结订单的 client_order_id 不再查重。
"""

import dataclasses
import json
import sqlite3

from kqr.ledger.types import Intent, own_price_e4
from kqr.oms.ports import CancelAck, Scopes, VenueFill, VenueOrder, VenueRejected

FEE_E4 = 100  # 每张 1 美分，仅为可手算
NS = 10**9


class LocalVenue:
    environment = "synthetic"

    def __init__(self, path, cash_e6=100_000_000):
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.executescript(
            "CREATE TABLE IF NOT EXISTS orders (n INTEGER PRIMARY KEY, body TEXT);"
            "CREATE TABLE IF NOT EXISTS fills (n INTEGER PRIMARY KEY, body TEXT);"
        )
        self.initial_cash = cash_e6
        self.depth = {}  # ticker → 到达时可成交数量，默认无限
        self.lose_request = self.lose_response = self.lose_cancel_response = self.down = False
        self.reject = self.reject_cancel = None
        self.frozen = None  # 读接口停在旧状态
        self.submits = []
        self.clock = lambda: 1  # 成交时刻，供 since 过滤

    def _rows(self, table):
        return [(n, json.loads(b)) for n, b in self.db.execute(f"SELECT n, body FROM {table} ORDER BY n")]

    def _order(self, n, o):
        return VenueOrder(f"X{n}", o["cid"], o["ticker"], 0, o["status"], o["filled"], o["remaining"], f"venue:X{n}:{o['filled']}:{o['status']}")

    def _save(self, n, o):
        self.db.execute("UPDATE orders SET body=? WHERE n=?", (json.dumps(o), n))

    def trade(self, order_id, count_e2, price=None):
        """挂单被动成交，返回回报。"""
        n = int(order_id[1:])
        o = dict(self._rows("orders"))[n]
        assert o["status"] == "resting" and count_e2 <= o["remaining"]
        o["filled"] += count_e2
        o["remaining"] -= count_e2
        o["status"] = "resting" if o["remaining"] else "executed"
        self._save(n, o)
        body = {"order": n, "ticker": o["ticker"], "side": o["side"], "price": price or o["price"], "count": count_e2, "at": self.clock()}
        k = self.db.execute("INSERT INTO fills (body) VALUES (?)", (json.dumps(body),)).lastrowid
        return self._fill(k, body)

    def _fill(self, k, b):
        return VenueFill(f"F{k}", f"X{b['order']}", 0, b["ticker"], b["side"], b["price"], b["count"], "taker", b["at"], k, f"venue:F{k}")

    # ---- 执行适配器接口 ----

    def submit(self, client_order_id, intent, count_e2):
        self.submits.append(client_order_id)
        if self.reject:
            raise VenueRejected(self.reject, "venue:reject")
        if self.lose_request:
            raise TimeoutError
        if any(o["cid"] == client_order_id and o["status"] == "resting" for _, o in self._rows("orders")):
            raise VenueRejected("order_already_exists")
        o = {"cid": client_order_id, "ticker": intent.market.ticker, "side": intent.outcome_side, "price": intent.limit_yes_e4,
             "status": "resting", "filled": 0, "remaining": count_e2}
        n = self.db.execute("INSERT INTO orders (body) VALUES (?)", (json.dumps(o),)).lastrowid
        if take := min(count_e2, self.depth.get(o["ticker"], count_e2)):
            self.trade(f"X{n}", take)
        o = dict(self._rows("orders"))[n]
        if intent.tif == "ioc" and o["remaining"]:
            o |= {"status": "canceled", "remaining": 0}
            self._save(n, o)
        if self.lose_response:
            raise TimeoutError
        return self._order(n, o)

    def cancel(self, order_id, ticker, exchange_index):
        if self.reject_cancel:
            raise VenueRejected(self.reject_cancel)
        n = int(order_id[1:])
        o = dict(self._rows("orders"))[n]
        if o["status"] != "resting":
            raise VenueRejected("not_found")
        reduced = o["remaining"]
        self._save(n, o | {"status": "canceled", "remaining": 0})
        if self.lose_cancel_response:
            raise TimeoutError
        return CancelAck(order_id, reduced, f"venue:cancel:{order_id}")

    def freeze_reads(self):
        self.frozen = [self._order(n, o) for n, o in self._rows("orders")]

    def _read(self):
        if self.down:
            raise ConnectionError
        return self.frozen if self.frozen is not None else [self._order(n, o) for n, o in self._rows("orders")]

    def find_orders(self, client_order_id, ticker, exchange_index):
        return [o for o in self._read() if (o.client_order_id, o.ticker) == (client_order_id, ticker)]

    def open_orders(self):
        return [o for o in self._read() if o.status == "resting"]

    def fills(self, since_ns=0):
        if self.down:
            raise ConnectionError
        return [f for f in (self._fill(k, b) for k, b in self._rows("fills")) if f.exec_at_ns >= since_ns]

    def _book(self):
        cash, net = self.initial_cash, {}
        for f in self.fills():
            cash, net[f.ticker] = settle(cash, net.get(f.ticker, 0), f)
        return cash, net

    def positions(self):
        return {t: n for t, n in self._book()[1].items() if n}

    def cash_e6(self):
        return {0: self._book()[0]}


def settle(cash, net, fill):
    signed = fill.count_e2 if fill.outcome_side == "yes" else -fill.count_e2
    closed = min(abs(net), abs(signed)) if net * signed < 0 else 0
    cash -= fill.count_e2 * (own_price_e4(fill.outcome_side, fill.yes_price_e4) + FEE_E4)
    return cash + closed * 10_000, net + signed


class FakeAccount:
    """与 OMS 共用连接的最小账户。真实记账由账户内核负责，这里只守住接口约定。"""

    fail_booking = None

    def __init__(self, db):
        self.db = db
        db.execute("CREATE TABLE IF NOT EXISTS fa_orders (id TEXT PRIMARY KEY, count INT, unit INT, booked INT, declared INT)")
        db.execute("CREATE TABLE IF NOT EXISTS fa_fills (id TEXT PRIMARY KEY, ticker TEXT, body TEXT)")

    def _unit(self, intent):
        return own_price_e4(intent.outcome_side, intent.limit_yes_e4) + FEE_E4

    def quote_e6(self, intent):
        return intent.count_e2 * self._unit(intent)

    def reserve(self, intent, allow_reduce, evidence_id, at_ns):
        assert self.db.in_transaction
        reserved = sum(self.reserved_e6(i) for (i,) in self.db.execute("SELECT id FROM fa_orders"))
        if self.quote_e6(intent) > self.cash_e6()[0] - reserved:
            return 0, "insufficient_cash"
        self.db.execute("INSERT INTO fa_orders VALUES (?,?,?,0,NULL)", (intent.intent_id, intent.count_e2, self._unit(intent)))
        return intent.count_e2, "ok"

    def cancel_requested(self, intent_id, evidence_id, at_ns):
        assert self.db.in_transaction

    def book(self, fill, market, at_ns):
        assert self.db.in_transaction
        if self.fail_booking:
            return self.fail_booking
        booked, declared = self.db.execute("SELECT booked, declared FROM fa_orders WHERE id=?", (fill.intent_id,)).fetchone()
        if declared is not None and booked + fill.count_e2 > declared:  # 与正式账本一致
            return "overfill"
        if self.db.execute("INSERT OR IGNORE INTO fa_fills VALUES (?,?,?)", (fill.fill_id, fill.ticker, json.dumps(dataclasses.asdict(fill)))).rowcount == 0:
            return "duplicate_fill_id"
        self.db.execute("UPDATE fa_orders SET booked=booked+? WHERE id=?", (fill.count_e2, fill.intent_id))

    def close(self, intent_id, filled_count_e2, reason, evidence_id, at_ns):
        assert self.db.in_transaction
        self.db.execute("UPDATE fa_orders SET declared=? WHERE id=?", (filled_count_e2, intent_id))

    def correct_close(self, intent_id, revision, filled_count_e2, note, evidence_id, at_ns):
        assert self.db.in_transaction and revision > 0 and note
        self.db.execute("UPDATE fa_orders SET declared=? WHERE id=?", (filled_count_e2, intent_id))

    def reserved_e6(self, intent_id):
        row = self.db.execute("SELECT count, unit, booked, declared FROM fa_orders WHERE id=?", (intent_id,)).fetchone()
        return 0 if row is None else ((row[0] if row[3] is None else row[3]) - row[2]) * row[1]

    def _replay(self):
        cash, net, cost = 100_000_000, {}, {}
        for t, body in self.db.execute("SELECT ticker, body FROM fa_fills ORDER BY rowid"):
            f = dataclasses.make_dataclass("F", json.loads(body))(**json.loads(body))
            before = net.get(t, 0)
            cash, net[t] = settle(cash, before, f)
            spent = f.count_e2 * own_price_e4(f.outcome_side, f.yes_price_e4)
            cost[t] = cost.get(t, 0) + spent if abs(net[t]) > abs(before) else cost[t] * abs(net[t]) // abs(before)
        return cash, net, cost

    def positions(self):
        return {t: n for t, n in self._replay()[1].items() if n}

    def position_costs_e6(self):
        return {t: c for t, c in self._replay()[2].items() if c}

    def cash_e6(self):
        return {0: self._replay()[0]}


def scopes(ticker):
    """SYN-A、SYN-B 同站日，SYN-C 为另一标的；其余未知。"""
    return {
        "SYN-A": Scopes("SYN-E", "SYN-S:D1", None), "SYN-B": Scopes("SYN-E", "SYN-S:D1", None), "SYN-C": Scopes("SYN-F", None, "SYN-U"),
    }.get(ticker)


def intent(intent_id="i1", ticker="SYN-A", **patch):
    from kqr.ledger.types import MarketRef
    event = scopes(ticker).event if scopes(ticker) else "SYN-X"
    base = dict(
        environment="synthetic", intent_id=intent_id, strategy_id="s", market=MarketRef(ticker, event, "SYN", 0, 100, "binary_1usd"),
        outcome_side="yes", limit_yes_e4=5000, count_e2=1000, tif="ioc", decided_at_ns=0, valid_until_ns=4 * 10**9 * NS,
        signal_evidence=("e",), expected_edge_e6=None,
    )
    return Intent(**base | patch)
