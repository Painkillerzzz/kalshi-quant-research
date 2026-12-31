"""最小校验簿与连续性状态机。

输入是原始记录，在线与离线用同一份代码；离线对已落盘记录的重算才是权威结果。
只用于质量区间，不对策略开放。
"""

from collections import OrderedDict
from dataclasses import dataclass, field

from kqr.core.canonical import fixed, loads

ENDS_SUBSCRIPTION = {10, 25}  # 频道错误、缓冲溢出
SEEN_LIMIT = 200_000


@dataclass
class _Market:
    spans: list = field(default_factory=list)  # (start_ns, state, cause, evidence_ref)
    book: dict | None = None  # {(side, price_e4): count_e2}；None 表示不可用
    determined_by: set = field(default_factory=set)  # 可采信的判定帧
    uncertain: bool = False  # 有相互冲突的判定消息，空簿可能是收盘，也可能只是无挂单
    empty_since: int | None = None  # 空快照时刻，其后尚无增量
    closed: bool = False

    def enter(self, at: int, state: str, cause: str | None, ref: str) -> None:
        """从 at 起进入新状态；at 之后的旧结论作废。"""
        while self.spans and self.spans[-1][0] >= at:
            self.spans.pop()
        if not self.spans or self.spans[-1][1] != state:
            self.spans.append((at, state, cause, ref))


class Continuity:
    """一个逻辑订阅。current 是当前连接，其他连接的帧一律隔离。"""

    def __init__(self, markets: list[str], start_ns: int, conflicted: set | None = None):
        """conflicted 为全量帧判定得出的冲突名单，此时输入须已去重。在线录制时为 None，改用有界缓存。"""
        self.conflicted = conflicted
        self.acknowledged = False
        self.book_command: int | None = None
        self.seen: OrderedDict = OrderedDict()  # 本连接的 (sid, seq) → (摘要, 被其判定的市场, 时刻)
        self.markets = {m: _Market() for m in markets}
        self.start_ns = start_ns
        self.current: str | None = None
        self.sid: int | None = None
        self.last_seq: int | None = None
        self.good_ns = start_ns  # 最后可证明连续的时刻
        self.good_ref = "start"
        self.quarantine: list[dict] = []
        self.need_snapshot = False
        self.need_reconnect = False
        for m in self.markets.values():
            m.enter(start_ns, "gap", "not_connected", "start")

    def feed(self, rec: dict) -> None:
        kind = rec["kind"]
        if kind == "ws_open":
            self._opened(rec)
        elif rec.get("connection_instance_id") != self.current or self.current is None:
            if kind == "ws_frame":
                self._isolate(rec, "late_from_closed_connection")
        elif kind == "ws_close":
            self._break("connection_closed")
            self.current = None
        elif kind == "ws_frame":
            self._frame(rec)

    def finish(self, end_ns: int) -> list[dict]:
        """产出互斥且完备的区间。最后一个连续帧之后没有证据，记为缺口。"""
        out = []
        for name, m in self.markets.items():
            if m.spans[-1][1] == "valid":
                m.enter(max(self.good_ns, self.start_ns), "gap", "unproven_tail", self.good_ref)
            edges = [s for s in m.spans if s[0] < end_ns]
            for (start, state, cause, ref), stop in zip(edges, [s[0] for s in edges[1:]] + [end_ns]):
                out.append({"market": name, "start_ns": start, "end_ns": stop, "state": state, "cause": cause, "evidence_ref": ref})
        return out

    # ---- 内部 ----

    def _live(self):
        return [m for m in self.markets.values() if not m.closed]

    def _opened(self, rec: dict) -> None:
        if self.current is not None:  # 上一连接没有关闭记录，说明录制进程被杀
            self._break("recorder_killed")
        self.current = rec["connection_instance_id"]
        self.sid = self.last_seq = None
        self.acknowledged = False
        self.book_command = rec.get("book_command_id")
        self.seen.clear()
        self.need_snapshot = self.need_reconnect = False
        self._resync(rec)

    def _break(self, cause: str) -> None:
        """从最后可证明连续点起全部失效。"""
        for m in self._live():
            m.book = m.empty_since = None
            m.enter(self.good_ns, "gap", cause, self.good_ref)

    def _resync(self, rec: dict) -> None:
        at = max(rec["received_at_ns"], self.good_ns)
        for m in self._live():
            m.enter(at, "resync", "awaiting_snapshot", rec["raw_ref"])
        self.good_ns, self.good_ref = at, rec["raw_ref"]

    def _isolate(self, rec: dict, reason: str) -> None:
        self.quarantine.append({"reason": reason, "connection_instance_id": rec.get("connection_instance_id"), "raw_ref": rec["raw_ref"]})

    def _lost(self, rec: dict, cause: str) -> None:
        self._break(cause)
        self._resync(rec)
        self.need_snapshot = True

    def _frame(self, rec: dict) -> None:
        try:
            msg = loads(rec["raw"])
            kind = msg["type"]
        except (ValueError, KeyError, TypeError):
            self._isolate(rec, "unreadable_frame")
            return self._lost(rec, "unreadable_frame")
        body = msg.get("msg") or {}
        if not self._admissible(rec, msg, kind, body):
            return
        if kind == "subscribed" and body.get("channel") == "orderbook_delta":
            return self._acknowledged(rec, msg.get("id"), body.get("sid"))
        if kind == "error" and body.get("code") in ENDS_SUBSCRIPTION:
            if msg.get("id") is not None and self.book_command is not None and msg["id"] != self.book_command:
                return  # 其他频道的命令出错，与盘口无关
            self._break(f"server_error_{body['code']}")
            self._resync(rec)
            self.need_reconnect = True
            return
        if kind == "market_lifecycle_v2":
            return self._lifecycle(rec, msg, body)
        if self.sid is None or msg.get("sid") != self.sid:
            if kind in ("orderbook_snapshot", "orderbook_delta"):
                self._isolate(rec, "unknown_subscription")
            return
        if not self._sequence(rec, msg):
            return
        if kind == "unsubscribed":
            self._break("unsubscribed")
            self.need_reconnect = True
        elif kind in ("orderbook_snapshot", "orderbook_delta"):
            self._book(rec, kind, body)

    def _acknowledged(self, rec: dict, command: int | None, sid: int | None) -> None:
        """确认只完成一次订阅建立，在线与重算共用此规则。

        带命令 ID 时必须等于盘口订阅命令；不带 ID 时仅在本连接尚无确认时接受。
        原样再次确认不改变任何状态，尤其不重置序号。同一命令给出不同 sid 时，本连接不再可信。
        """
        if command is not None and self.book_command is not None and command != self.book_command:
            return self._isolate(rec, "ack_mismatch")
        if not self.acknowledged:
            self.acknowledged, self.sid = True, sid
        elif sid != self.sid:
            self._isolate(rec, "ack_conflict")
            self._break("ack_conflict")
            self.sid = None
            self.need_reconnect = True

    def _sequence(self, rec: dict, msg: dict) -> bool:
        seq = msg.get("seq")
        if not isinstance(seq, int):
            self._lost(rec, "missing_seq")
            return False
        if self.last_seq is not None and seq <= self.last_seq:
            self._isolate(rec, "sequence_conflict")
            self._lost(rec, "sequence_conflict")
            return False
        if self.last_seq is not None and seq != self.last_seq + 1:
            self._lost(rec, "sequence_gap")
        self.last_seq = seq
        self._previous_good = (self.good_ns, self.good_ref)
        self.good_ns, self.good_ref = max(rec["received_at_ns"], self.good_ns), rec["raw_ref"]
        return True

    def _book(self, rec: dict, kind: str, body: dict) -> None:
        m = self.markets.get(body.get("market_ticker"))
        if m is None:
            return self._isolate(rec, "unplanned_market")
        if m.closed:
            return
        try:
            if kind == "orderbook_snapshot":
                book = {}
                for side in ("yes", "no"):
                    for price, count in body.get(f"{side}_dollars_fp") or []:
                        book[side, fixed(price, 4)] = fixed(count, 2)
                if any(c <= 0 for c in book.values()):
                    raise ValueError("快照含非正深度")
                m.book, m.empty_since = book, None if book else self.good_ns
                if m.determined_by and not book:
                    return self._close(m, rec)
                if m.uncertain and not book:
                    return m.enter(self.good_ns, "gap", "close_unproven", rec["raw_ref"])
                m.uncertain = False  # 仍有深度，说明市场未关闭
                m.enter(self.good_ns, "valid", None, rec["raw_ref"])
            elif m.book is not None:
                if m.empty_since is not None:  # 判定后不再有增量，因此增量证明市场仍开放
                    m.empty_since, m.uncertain = None, False
                    m.enter(self.good_ns, "valid", None, rec["raw_ref"])
                level = body["side"], fixed(body["price_dollars"], 4)
                left = m.book.get(level, 0) + fixed(body["delta_fp"], 2)
                if left < 0:
                    raise ValueError("负深度")
                if left:
                    m.book[level] = left
                else:
                    m.book.pop(level, None)
        except (ValueError, KeyError, TypeError, ArithmeticError):
            # 只影响该市场：订阅序号仍连续
            at, ref = self._previous_good
            m.book = m.empty_since = None
            m.enter(at, "gap", "inconsistent_book", ref)
            m.enter(self.good_ns, "resync", "awaiting_snapshot", rec["raw_ref"])
            self.need_snapshot = True

    def _admissible(self, rec: dict, msg: dict, kind: str, body: dict) -> bool:
        """帧判定，先于一切改变状态的分支。

        原样重复送达的帧直接忽略；同键不同内容的帧全部留痕，且不得影响状态。
        重算时冲突名单已知，首条即被排除；在线时只能在第二条到达后撤回首条的作用。
        """
        sid, seq = msg.get("sid"), msg.get("seq")
        if sid is None or not isinstance(seq, int):
            return True
        named = body.get("market_ticker") if kind == "market_lifecycle_v2" and body.get("event_type") in ("determined", "settled") else None
        first = self.seen.get((sid, seq))
        if self.conflicted is not None:
            if rec["raw_ref"] not in self.conflicted:
                return True
        else:
            if first is None:
                self.seen[sid, seq] = (rec["raw_sha256"], named, rec["received_at_ns"])
                if len(self.seen) > SEEN_LIMIT:
                    self.seen.popitem(last=False)  # 更早的重复会按冲突处理，结果偏保守
                return True
            if first[0] == rec["raw_sha256"]:
                return False
        self._isolate(rec, "sequence_conflict")
        for market in {named, first[1] if first else None} - {None}:
            self._doubt(market, (self.current, sid, seq), rec)
        if sid == self.sid:
            self._lost(rec, "sequence_conflict")
            self.last_seq = max(seq, self.last_seq or seq)
        return False

    def _doubt(self, market: str, key: tuple, rec: dict) -> None:
        """撤回一条相互冲突的判定消息。没有其他证据时，空簿的含义不再可知。"""
        m = self.markets.get(market)
        if m is None:
            return
        m.determined_by.discard(key)
        if m.determined_by:
            return
        m.uncertain = True
        if m.closed:
            m.closed = False
            m.enter(m.spans[-1][0], "gap", "close_unproven", rec["raw_ref"])
            self.need_snapshot = True
        elif m.empty_since is not None:
            m.enter(m.empty_since, "gap", "close_unproven", rec["raw_ref"])

    def _lifecycle(self, rec: dict, msg: dict, body: dict) -> None:
        m = self.markets.get(body.get("market_ticker"))
        if m and body.get("event_type") in ("determined", "settled"):
            m.determined_by.add((self.current, msg.get("sid"), msg.get("seq")))
            m.uncertain = False
            if m.empty_since is not None and m.book == {} and not m.closed:  # 空快照先到
                self._close(m, rec)

    def _close(self, m: _Market, rec: dict) -> None:
        m.closed, m.book = True, None
        m.enter(max(rec["received_at_ns"], self.good_ns), "not_open", "book_closed", rec["raw_ref"])


@dataclass(frozen=True)
class FrameAudit:
    kept: list  # 可作证据的帧；完全相同的重复送达只留最早一次
    conflicts: list  # 同键不同内容的全部帧，任何一条都不能单独作证
    affected: set  # 受影响的订阅 (connection_instance_id, sid)


def audit_frames(records) -> FrameAudit:
    """原始帧判定，结果与读入顺序无关。键含连接标识，因此不同连接的同 sid 同 seq 互不影响。"""
    groups, kept = {}, []
    for rec in records:
        if rec["kind"] != "ws_frame":
            continue
        try:
            msg = loads(rec["raw"])
            key = (rec["source"], rec["environment"], rec["connection_instance_id"], msg["sid"], msg["seq"])
        except (ValueError, KeyError, TypeError):
            kept.append(rec)  # 无序号的帧不参与去重
            continue
        groups.setdefault(key, []).append(rec)
    conflicts, affected = [], set()
    for key, rows in groups.items():
        if len({r["raw_sha256"] for r in rows}) == 1:
            kept.append(min(rows, key=lambda r: r["ingest_seq"]))
        else:
            conflicts += rows
            affected.add((key[2], key[3]))
    order = lambda r: r["ingest_seq"]  # noqa: E731
    return FrameAudit(sorted(kept, key=order), sorted(conflicts, key=order), affected)


def rebuild(records, markets: list[str], start_ns: int, end_ns: int) -> tuple[list[dict], Continuity]:
    """由已封记录重算质量区间，这是权威结果。先判定帧冲突，再推进状态。"""
    records = sorted(records, key=lambda r: r["ingest_seq"])
    audit = audit_frames(records)
    c = Continuity(markets, start_ns, {r["raw_ref"] for r in audit.conflicts})
    admitted = {r["raw_ref"] for r in audit.kept} | c.conflicted  # 原样重复的帧按全量结果剔除，与缓存大小无关
    for rec in records:
        if rec["kind"] == "ws_frame" and rec["raw_ref"] not in admitted:
            continue
        c.feed(rec)
    return c.finish(end_ns), c
