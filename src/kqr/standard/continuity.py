"""最小校验簿与连续性状态机。

输入是原始记录，在线与离线用同一份代码；离线对已落盘记录的重算才是权威结果。
只用于质量区间，不对策略开放。
"""

from bisect import bisect_left, bisect_right
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import NamedTuple

from kqr.core.canonical import fixed, loads
from kqr.standard.relay import DETERMINATIONS, LIFECYCLE, RELAYED, Audit, frame_key, pointed

ENDS_SUBSCRIPTION = {10, 25}  # 频道错误、缓冲溢出
BOOK_FRAMES = ("orderbook_snapshot", "orderbook_delta")
CONTROL_FRAMES = ("ok", "error", "unsubscribed")  # 协议允许在盘口订阅上占用序号的控制消息：命令成功、命令出错、退订
SEEN_LIMIT = 20_000  # 在线录制每条连接记住的键数。每条约 440 字节，长开的连接都会写满；更早的键只记最大序号，见 _admissible
HOUR_NS = 3600 * 10**9
LATE_MS = 5_000  # 一次变化发生后超过此值才收到，其间的本地簿不能当作当时可见。晚到毫秒数向上取整，判据与统计用同一个数
FOREVER = 2**63 - 1  # 没有终点的时段，由使用方裁到区间末尾
DIFFERENCE_LIMIT = 1_000  # 在线录制只留最近的差异、隔离记录与收盘说明，完整清单由离线重算给出；原帧都已落盘
SPAN_LIMIT = 1_000  # 在线录制每个市场只留最近的区间，更早的并为一段缺口，不当作有效
EVIDENCE_LIMIT = 64  # 每个市场至多记多少条判定。一条即足以说明收盘，超出的不再计入
SID_LIMIT = 64  # 一条连接实际只有三四个订阅。需要记忘的标识多于此数即不正常，换连接


class _Emptied(NamedTuple):
    """有深度的簿突然收到空快照，等判定消息或本市场的后续深度说明原因。"""

    since: int  # 核对起点：此前最近一份快照
    at: int  # 最初清空的时刻与快照
    ref: str
    base: int  # 当前连续序列的基准快照。断号或断线后重新建簿即更换，解除疑点最早只追溯到此
    base_ref: str


def whole(x) -> bool:
    """协议中的整数标识。布尔值在 Python 中也是整数，且 True == 1，不排除就会与 1 号订阅混同。"""
    return type(x) is int


@dataclass
class _Market:
    spans: list = field(default_factory=list)  # (start_ns, state, cause, evidence_ref)
    late: list = field(default_factory=list)  # 互不相交的 [起, 止, 首个证据]：变化已经发生而还没收到
    unproven: list = field(default_factory=list)  # 同上：收到了变化，但说不清它何时发生
    timed_ns: int = 0  # 已收到的变化中最近一次可信的交易所时刻，不晚于收到时刻。变化按次序送达，其后的变化不会更早
    delays: dict = field(default_factory=dict)  # 小时 → {晚到的毫秒数，没有交易所时刻的为空: 增量数}；另以 rejected、unverified 计数
    book: dict | None = None  # {(side, price_e4): count_e2}；None 表示不可用
    determined_by: set = field(default_factory=set)  # 可采信的判定帧
    uncertain: bool = False  # 有相互冲突的判定消息，空簿可能是收盘，也可能只是无挂单
    empty_since: int | None = None  # 空快照时刻，其后尚无增量
    closed: bool = False
    verified: tuple | None = None  # 最近一次快照 (ns, ref)，此前的簿以它为起点
    emptied: _Emptied | None = None
    had_depth: bool = False  # 最近一次可用的簿是否有深度

    def enter(self, at: int, state: str, cause: str | None, ref: str) -> None:
        """从 at 起进入新状态；at 之后的旧结论作废。"""
        while self.spans and self.spans[-1][0] >= at:
            self.spans.pop()
        if not self.spans or self.spans[-1][1] != state or cause == "empty_unexplained" != self.spans[-1][2]:  # 相连的缺口沿用最初原因，未说明的清空单列
            self.spans.append((at, state, cause, ref))

    def trim(self) -> None:
        if len(self.spans) > SPAN_LIMIT:
            start, _, _, ref = self.spans[0]
            self.spans[: -SPAN_LIMIT // 2] = [(start, "gap", "history_not_kept", ref)]

    def revoke(self, start: int, stop: int, cause: str, ref: str) -> None:
        """把 [start, stop) 改为缺口，stop 起恢复原有状态。"""
        if start >= stop:
            return
        # 只动末尾：核对起点总在上一份快照处，整段重建会让大量不一致时的耗时按平方增长
        later = []
        while self.spans and self.spans[-1][0] > stop:
            later.append(self.spans.pop())
        after = self.spans[-1]
        while self.spans and self.spans[-1][0] >= start:
            self.spans.pop()
        self.spans += [(start, "gap", cause, ref), (stop, *after[1:]), *reversed(later)]


def arrival(rec: dict) -> int | None:
    """本机时钟在收到时的读数。重建盘口时 received_at_ns 换成了严格递增的可见时刻，原读数另存；没有读数的插入标记为空。"""
    return rec["arrived_at_ns"] if "arrived_at_ns" in rec else rec.get("received_at_ns")


def touching(spans: list, start: int, end: int) -> tuple[int, int]:
    """互不相交、按时间排列的 [起, 止, …] 中，与 [start, end] 相交或相接的是哪几段：下标 [i, j)。"""
    return bisect_left(spans, start, key=lambda s: s[1]), bisect_right(spans, end, key=lambda s: s[0])


def join_span(spans: list, start: int, end: int, ref: str) -> None:
    """并入互不相交、按时间排列的 [起, 止, 首个证据]。时钟回拨时新的一段可能更早，只与确实相交或相接的合并。"""
    if start >= end:
        return
    i, j = touching(spans, start, end)
    if i < j:
        start, end, ref = min(start, spans[i][0]), max(end, spans[j - 1][1]), spans[i][2]
    spans[i:j] = [[start, end, ref]]


def level(side, price, count) -> tuple[tuple[str, int], int]:
    """一档挂单的唯一合法性规则，快照、增量与 REST 盘口共用：((方向, 价格 e4), 数量 e2)。

    方向只有 yes 与 no，价量须为文本，二元合约的价格严格介于 0 与 1 之间。各市场的最小变动价位不在此核对。
    """
    if side not in ("yes", "no") or not all(isinstance(x, str) for x in (price, count)):
        raise ValueError("方向或价量类型不合法")
    at = fixed(price, 4)
    if not 0 < at < 10_000:
        raise ValueError("价格超出二元合约范围")
    return (side, at), fixed(count, 2)


def full_book(sides: dict) -> dict:
    """{方向: [[价格, 数量], …]} 转为簿。快照不含零档，也不会重复同一档。

    先核对形状：每侧必须是数组，每档必须是恰有两项的数组。空数组是合法的空侧；false、0、空文本、空对象都不是。
    """
    book = {}
    for side, rows in sides.items():
        if not isinstance(rows, list) or not all(isinstance(r, list) and len(r) == 2 for r in rows):
            raise ValueError("快照的一侧不是由二元数组组成的数组")
        for price, count in rows:
            key, n = level(side, price, count)
            if n <= 0 or key in book:
                raise ValueError("快照含非正深度或重复档位")
            book[key] = n
    return book


def book_difference(local: dict, other: dict) -> list:
    """逐档差异 [方向, 价格, 本地数量, 对方数量]。"""
    return [[*k, local.get(k, 0), other.get(k, 0)] for k in sorted(local.keys() | other.keys()) if local.get(k, 0) != other.get(k, 0)]


class Continuity:
    """一个逻辑订阅。current 是当前连接，其他连接的帧一律隔离。"""

    def __init__(self, markets: list[str], start_ns: int, conflicted: set | None = None, end_ns: int | None = None):
        """conflicted 为全量帧判定得出的冲突名单，此时输入须已去重。在线录制时为 None，改用有界缓存。"""
        self.conflicted = conflicted
        self.acknowledged = False
        self.book_command: int | None = None
        self.seen: OrderedDict = OrderedDict()  # 本连接的 (sid, seq) → (摘要, 被其判定的市场, 时刻)，只留最近的
        self.kept: dict = {}  # 同上，已移出 seen 的本路市场判定：日后仍可能被矛盾的帧撤回
        self.forgotten: dict[int, int] = {}  # sid → 已移出的最大序号
        self.markets = {m: _Market() for m in markets}
        self.start_ns = start_ns
        self.current: str | None = None
        self.opened_ns = self.opened_reading = start_ns  # 连接打开的可见时刻，与本机时钟的原读数，见 arrival
        self.pausing: tuple | None = None  # 录制端停读的起点与证据，尚无终点
        self.paused: list = []  # [起, 止, 证据]，互不相交
        self.sid: int | None = None
        self.last_seq: int | None = None
        # 报告时段之前的记录同样按原始时刻推进，只在 finish 裁到时段内；否则跨窗口时证据时刻会被抬到窗口起点，与其引用不符
        self.good_ns = min(0, start_ns)  # 最后可证明连续的时刻
        self.good_ref = "start"
        recent = (lambda: deque(maxlen=DIFFERENCE_LIMIT)) if conflicted is None else list
        self.quarantine: deque | list = recent()
        # 流内快照与本地簿的核对。只计收到时刻在 [start_ns, end_ns) 内的事件，更早的只用来建立状态
        self.end_ns = end_ns
        self.checks = {m: {"requested": 0, "agreed": 0, "differed": 0} for m in markets}
        self.differences: deque | list = recent()
        self.closes: deque | list = recent()  # 先清空、后判定的收盘：清空时刻与获知时刻
        self.resumptions: deque | list = recent()  # 清空之后由本市场增量证实仍在交易：基准快照与证实它的增量
        self.message = None  # 最近一帧的解析结果，不可读时为空；录制端据此处理命令回复，不再解析一遍
        self.conflated = False
        self.need_snapshot = False
        self.need_reconnect = False
        for m in self.markets.values():
            m.enter(self.good_ns, "gap", "not_connected", "start")

    def feed(self, rec: dict) -> None:
        kind, self.message = rec["kind"], None
        if kind == "ws_open":
            self._opened(rec)
        elif kind == "ws_superseded":  # 重算时由后继连接的打开推出，不是段内记录
            if rec["connection_instance_id"] == self.current:
                self._resumed(rec["received_at_ns"])
                self._break("recorder_killed")
                self.current = None
        elif rec.get("connection_instance_id") != self.current or self.current is None:
            if kind == "ws_frame":
                self._isolate(rec, "late_from_closed_connection")
        elif kind == "ws_close":
            self._resumed(rec["received_at_ns"])
            self._break("connection_closed")
            self.current = None
        elif kind == "ws_event":
            if rec.get("event") == "receive_paused" and self.end_ns is not None:
                self._resumed(rec["received_at_ns"])
                if rec["state"] == "started":
                    self.pausing = rec["received_at_ns"], rec["raw_ref"]
            elif rec.get("event") == "snapshot_check" and self._counted(rec):
                for name in rec["markets"]:
                    if name in self.checks:
                        self.checks[name]["requested"] += 1
            elif rec.get("event") == RELAYED:
                self._relayed(rec)
        elif kind == "ws_frame":
            self._frame(rec)

    def finish(self, end_ns: int) -> list[dict]:
        """产出互斥且完备的区间。最后一个连续帧之后没有证据，记为缺口。"""
        out = []
        self._resumed(FOREVER)
        for name, m in self.markets.items():
            if m.emptied:  # 始终没有说明：上一份快照至清空之间同样无法证实
                m.revoke(m.emptied.since, m.emptied.at, "empty_unexplained", m.emptied.ref)
                m.emptied = None
            if m.spans[-1][1] == "valid":
                m.enter(self.good_ns, "gap", "unproven_tail", self.good_ref)
            edges = [s for s in m.spans if s[0] < end_ns]
            for (start, state, cause, ref), stop in zip(edges, [s[0] for s in edges[1:]] + [end_ns]):
                if stop <= self.start_ns:
                    continue  # 报告时段之前的记录只用来建立状态
                out.append({"market": name, "start_ns": max(start, self.start_ns), "end_ns": stop, "state": state, "cause": cause, "evidence_ref": ref})
        return out

    # ---- 内部 ----

    def _counted(self, rec: dict) -> bool:
        return self.start_ns <= rec["received_at_ns"] and (self.end_ns is None or rec["received_at_ns"] < self.end_ns)

    def _live(self):
        return [m for m in self.markets.values() if not m.closed]

    def _opened(self, rec: dict) -> None:
        self._resumed(rec["received_at_ns"])
        if self.current is not None:  # 上一连接没有关闭记录，说明录制进程被杀
            self._break("recorder_killed")
        self.current, self.opened_ns = rec["connection_instance_id"], rec["received_at_ns"]
        self.opened_reading = arrival(rec)
        self.sid = self.last_seq = None
        self.acknowledged = False
        self.book_command = rec.get("book_command_id")
        self.conflated = bool((rec.get("subscription") or {}).get("update_interval_ms"))
        for known in (self.seen, self.kept, self.forgotten):
            known.clear()
        self.need_snapshot = self.need_reconnect = False
        self._resync(rec)

    def _break(self, cause: str) -> None:
        """从最后可证明连续点起全部失效。"""
        for m in self._live():
            m.book = m.empty_since = None
            m.enter(self.good_ns, "gap", cause, self.good_ref)
            if self.conflicted is None:
                m.trim()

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
            self.message = msg = loads(rec["raw"])
            kind = msg["type"]
        except (ValueError, KeyError, TypeError):
            self._isolate(rec, "unreadable_frame")
            return self._lost(rec, "unreadable_frame")
        body = msg.get("msg") or {}
        if not isinstance(body, dict):
            body = {}
        if not self._admissible(rec, msg, kind, body):
            return
        if kind == "subscribed" and body.get("channel") == "orderbook_delta":
            return self._acknowledged(rec, msg, body.get("sid"))
        if kind == "error" and whole(body.get("code")) and body["code"] in ENDS_SUBSCRIPTION:
            if whole(msg.get("id")) and self.book_command is not None and msg["id"] != self.book_command:
                return  # 其他频道的命令出错，与盘口无关
            self._break(f"server_error_{body['code']}")
            self._resync(rec)
            self.need_reconnect = True
            return
        sid = msg.get("sid")
        if self.sid is None or not whole(sid) or sid != self.sid:
            return self._elsewhere(rec, msg, kind, body)
        if not self._sequence(rec, msg):
            return
        if kind not in BOOK_FRAMES + CONTROL_FRAMES:  # 占用了盘口的序号却读不懂，不知道哪个市场漏了一次变化
            return self._unexplained(rec)
        if kind == "unsubscribed":
            self._break("unsubscribed")
            self.need_reconnect = True
        elif kind in BOOK_FRAMES:
            self._book(rec, kind, body)

    def _elsewhere(self, rec: dict, msg: dict, kind: object, body: dict) -> None:
        """不属于盘口订阅，或订阅标识本身不可读的帧。一律不推进盘口序号，因此它若真的占用了序号，下一帧必然断号。"""
        if kind == LIFECYCLE:
            return self._lifecycle(rec, msg, body)
        sid = msg.get("sid")
        if kind in BOOK_FRAMES:
            if whole(sid) or self.sid is None:
                return self._isolate(rec, "unknown_subscription")
            self._isolate(rec, "unreadable_frame")  # 盘口消息而不知属于哪个订阅，不等断号
            return self._lost(rec, "unreadable_frame")
        if not isinstance(kind, str) or sid is not None and not whole(sid):
            self._isolate(rec, "unreadable_frame")

    def _unexplained(self, rec: dict) -> None:
        """序号已计入，但内容不可采信：整个订阅从上一可信点起失效并重取快照。"""
        self._isolate(rec, "unreadable_frame")
        self.good_ns, self.good_ref = self._previous_good
        self._lost(rec, "unreadable_frame")

    def _acknowledged(self, rec: dict, msg: dict, sid: object) -> None:
        """确认只完成一次订阅建立，在线与重算共用此规则。

        带命令 ID 时（包括空值）必须是整数，且等于盘口订阅命令；完全没有该字段时仅在本连接尚无确认时接受。
        原样再次确认不改变任何状态，尤其不重置序号。同一命令给出不同 sid 时，本连接不再可信。
        标识不是整数的确认不算确认，录制端按未确认超时处理。
        """
        if "id" in msg and (not whole(msg["id"]) or self.book_command is not None and msg["id"] != self.book_command):
            return self._isolate(rec, "ack_mismatch")
        if not self.acknowledged:
            if not whole(sid):
                return self._isolate(rec, "unreadable_frame")
            self.acknowledged, self.sid = True, sid
        elif not whole(sid) or sid != self.sid:
            self._isolate(rec, "ack_conflict")
            self._break("ack_conflict")
            self.sid = None
            self.need_reconnect = True

    def _sequence(self, rec: dict, msg: dict) -> bool:
        seq = msg.get("seq")
        if not whole(seq):
            self._isolate(rec, "missing_seq")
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
        name = body.get("market_ticker")
        if not isinstance(name, str) or not name.strip():  # 不知道哪个市场漏了一次变化，整个订阅都不再可信
            return self._unexplained(rec)
        m = self.markets.get(name)
        if m is None:
            return self._isolate(rec, "unplanned_market")
        ms = self._delayed(m, rec, body.get("ts_ms")) if kind == "orderbook_delta" else None
        if kind == "orderbook_delta" and (m.closed or m.book is None):
            self._tally(m, rec, ms, "unverified")
        if m.closed:
            return
        try:
            if kind == "orderbook_snapshot":
                book = full_book({side: body.get(f"{side}_dollars_fp", []) for side in ("yes", "no")})  # 缺省等于空侧，其余形状一律核对
                self._check(m, name, book, rec)
                m.book, m.empty_since = book, None if book else self.good_ns
                m.verified = self.good_ns, rec["raw_ref"]
                m.had_depth = bool(book)
                if m.determined_by and not book:
                    return self._close(m, rec)
                if m.uncertain and not book:
                    return m.enter(self.good_ns, "gap", "close_unproven", rec["raw_ref"])
                if m.emptied:
                    return m.enter(self.good_ns, "gap", "empty_unexplained", rec["raw_ref"])
                m.uncertain = False  # 仍有深度，说明市场未关闭
                m.enter(self.good_ns, "valid", None, rec["raw_ref"])
            elif m.book is not None:
                key, change = level(body["side"], body["price_dollars"], body["delta_fp"])
                left = m.book.get(key, 0) + change
                if left < 0:
                    raise ValueError("负深度")
                if m.empty_since is not None:  # 判定后不再有增量，因此合法增量证明市场仍开放
                    self._reopened(m, name, rec)
                    m.empty_since, m.uncertain = None, False
                    m.enter(self.good_ns, "valid", None, rec["raw_ref"])
                if left:
                    m.book[key] = left
                else:
                    m.book.pop(key, None)
                m.had_depth = bool(m.book)
                self._tally(m, rec, ms)
        except (ValueError, KeyError, TypeError, ArithmeticError):
            # 只影响该市场：订阅序号仍连续
            self._isolate(rec, "inconsistent_book")
            if kind == "orderbook_delta":
                self._tally(m, rec, ms, "rejected")
            at, ref = self._previous_good
            m.book = m.empty_since = None
            m.enter(at, "gap", "inconsistent_book", ref)
            m.enter(self.good_ns, "resync", "awaiting_snapshot", rec["raw_ref"])
            self.need_snapshot = True

    def _delayed(self, m: _Market, rec: dict, ts_ms: object) -> int | None:
        """增量晚到的毫秒数，含网络与两端时钟差；没有交易所时刻的为空。超过门槛的记下时段，与该增量之后是否可用无关。在线录制不判定。

        是否超过门槛只看本机时钟的原读数，不受为排序而推迟的可见时刻影响；时段的起止则用可见时刻。是否远在未来按纳秒判断，不用取整后的毫秒数。
        起点不早于本连接打开：更早的变化已含在快照里。时钟回拨期间的读数不可靠，由 quality.Setbacks 整段处理。
        """
        if self.end_ns is None:
            return None
        ms = -(-arrival(rec) // 10**6) - ts_ms if whole(ts_ms) else None
        read = arrival(rec)
        if ms is None or self.conflated or ts_ms * 10**6 - read > LATE_MS * 10**6:
            # 说不清何时发生：没有时刻，聚合模式只给最后一次变化的时刻，或时刻远在收到之后。最早可能紧接在上一次变化之后，这样算仍不超过门槛的才算及时
            if read - max(m.timed_ns, self.opened_reading) > LATE_MS * 10**6:
                join_span(m.unproven, max(m.timed_ns, self.opened_ns), rec["received_at_ns"], rec["raw_ref"])
            return ms
        m.timed_ns = min(ts_ms * 10**6, read)
        if ms > LATE_MS and (start := max(ts_ms * 10**6, self.opened_ns)) < rec["received_at_ns"]:
            join_span(m.late, start, rec["received_at_ns"], rec["raw_ref"])
        return ms

    def _tally(self, m: _Market, rec: dict, ms: int | None, mark: str | None = None) -> None:
        """每条属于本市场的增量恰好计一次。rejected 已隔离，只计条数，不进延迟统计；unverified 没有簿可供核对，照常统计并另计条数。"""
        if self.end_ns is None or not self._counted(rec):
            return
        seen = m.delays.setdefault(rec["received_at_ns"] // HOUR_NS * HOUR_NS, {})
        for key in ([mark] if mark else []) + ([ms] if mark != "rejected" else []):
            seen[key] = seen.get(key, 0) + 1

    def _resumed(self, at: int) -> None:
        """停读到此为止：已读完积下的内容，或连接已经结束。"""
        if self.pausing:
            join_span(self.paused, *sorted((self.pausing[0], at)), self.pausing[1])
        self.pausing = None

    def _check(self, m: _Market, name: str, book: dict, rec: dict) -> None:
        """把按序处理到该快照之前的本地簿，与快照给出的新基准比较。

        不一致说明上次快照以来某处已经出错，但不能定位是哪一秒，因此整段改记缺口，其后以新快照为准；原始增量不改动。
        只适用于实时模式：聚合模式的快照可能含有尚未下发的变化。
        """
        if book:
            self._reopened(m, name)
        if m.emptied:
            if m.book is None:
                m.emptied = m.emptied._replace(base=self.good_ns, base_ref=rec["raw_ref"])
            return
        if not book and (m.determined_by or m.uncertain):
            return
        if m.book is None:
            # 断开之前有深度，重新建簿后为空：同样可能是断开期间已收盘。连续序列由此重新开始，不得追溯到断开之前
            if m.had_depth and not book:
                m.emptied = _Emptied(self.good_ns, self.good_ns, rec["raw_ref"], self.good_ns, rec["raw_ref"])
            return
        levels = book_difference(m.book, book)
        if levels and not book:
            m.emptied = _Emptied(m.verified[0], self.good_ns, rec["raw_ref"], self.good_ns, rec["raw_ref"])
        if self.conflated:
            return
        if levels and book:
            m.revoke(m.verified[0], self.good_ns, "snapshot_mismatch", rec["raw_ref"])
        if self._counted(rec):
            self.checks[name]["differed" if levels else "agreed"] += 1
            if levels:
                self.differences.append({"market": name, "source": "stream", "evidence_ref": rec["raw_ref"], "since_ref": m.verified[1], "at_ns": rec["received_at_ns"], "levels": levels})

    def _reopened(self, m: _Market, name: str, confirmed: dict | None = None) -> None:
        """清空之后本市场又有深度或增量，说明那不是收盘。清空之前的一段按不一致处理。

        confirmed：连续序号上收到的本市场增量，证明这一段连续序列内一直在订阅中，自该段的空快照起恢复有效；
        其间断过号或断过线的，断开前后仍是缺口。只有其他市场的帧不算。
        恢复的区间引用基准快照；这一结论要到收到该增量时才成立，因此两者及各自时刻另行列出。
        """
        if not m.emptied:
            return
        e, m.emptied = m.emptied, None
        m.revoke(e.since, e.at, "snapshot_mismatch", e.ref)
        if confirmed:
            m.enter(e.base, "valid", None, e.base_ref)
            self.resumptions.append({"market": name, "emptied_at_ns": e.at, "emptied_ref": e.ref, "valid_from_ns": e.base, "baseline_ref": e.base_ref, "known_at_ns": confirmed["received_at_ns"], "evidence_ref": confirmed["raw_ref"]})

    def _admissible(self, rec: dict, msg: dict, kind: str, body: dict) -> bool:
        """帧判定，先于一切改变状态的分支。

        原样重复送达的帧直接忽略；同键不同内容的帧全部留痕，且不得影响状态。
        重算时冲突名单已知，首条即被排除；在线时只能在第二条到达后撤回首条的作用。
        在线只记最近的键。同一订阅的序号递增，不大于已忘记的最大序号而又查不到的，无从核对，按冲突处理。
        """
        sid, seq = msg.get("sid"), msg.get("seq")
        if not whole(sid) or not whole(seq):
            return True
        named = body.get("market_ticker") if isinstance(body.get("market_ticker"), str) and kind == LIFECYCLE and body.get("event_type") in DETERMINATIONS else None
        first = self.seen.get((sid, seq)) or self.kept.get((sid, seq))
        if self.conflicted is not None:
            if rec["raw_ref"] not in self.conflicted:
                return True
        else:
            if first is None and seq > self.forgotten.get(sid, seq - 1):
                self.seen[sid, seq] = (rec["raw_sha256"], named, rec["received_at_ns"])
                if len(self.seen) > SEEN_LIMIT:
                    old, was = self.seen.popitem(last=False)
                    self.forgotten[old[0]] = max(old[1], self.forgotten.get(old[0], old[1]))
                    self.need_reconnect |= len(self.forgotten) > SID_LIMIT
                    if was[1] in self.markets and (self.current, *old) in self.markets[was[1]].determined_by:
                        self.kept[old] = was
                return True
            if first and first[0] == rec["raw_sha256"]:
                return False
        self._isolate(rec, "sequence_conflict")
        self.kept.pop((sid, seq), None)  # 判定已撤回，再来的同键帧照样按冲突处理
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
        m.uncertain, m.emptied = True, None
        if m.closed:
            m.closed = False
            m.enter(m.spans[-1][0], "gap", "close_unproven", rec["raw_ref"])
            self.need_snapshot = True
        elif m.empty_since is not None:
            m.enter(m.empty_since, "gap", "close_unproven", rec["raw_ref"])

    def _lifecycle(self, rec: dict, msg: dict, body: dict) -> None:
        name = body.get("market_ticker")
        m = self.markets.get(name) if isinstance(name, str) else None
        key, readable = frame_key(msg), all(x is None or whole(x) for x in (msg.get("sid"), msg.get("seq")))
        if not readable:
            self._isolate(rec, "unreadable_frame")
        if body.get("event_type") not in DETERMINATIONS:
            return
        if key[0] is not None:
            if m:
                self._determined(m, (self.current, *key), rec)
            return
        if readable:
            self._isolate(rec, "unnumbered_determination")
        if m:  # 无法判重，不能证明收盘；别的有效判定不受影响
            self._doubt(name, (self.current, *key), rec)

    def _determined(self, m: _Market, key: tuple, rec: dict) -> None:
        if self.conflicted is not None or len(m.determined_by) < EVIDENCE_LIMIT:
            m.determined_by.add(key)
        m.uncertain = False
        if m.empty_since is not None and m.book == {} and not m.closed:  # 空快照先到
            self._close(m, rec)

    def _relayed(self, rec: dict) -> None:
        """另一条连接上收到的判定，由录制端转记到本连接。获知时刻是转记的时刻，不早于原帧。

        重建不以转记为证：原帧找不到、不相符或有矛盾的，由核验者列入 conflicted 或把 state 改为 unproven，与矛盾的判定同样处理。
        """
        name = rec["market_ticker"]
        key = pointed(rec["origin"], name)[:3]
        unproven = rec["state"] == "unproven" or rec["state"] == "said" and (frame_key(rec["origin"])[0] is None or self.conflicted is not None and rec["raw_ref"] in self.conflicted)
        if unproven:
            self._isolate(rec, "relay_unproven")
        if unproven or rec["state"] == "withdrawn":
            self._doubt(name, key, rec)
        elif m := self.markets.get(name):
            self._determined(m, key, rec)

    def _close(self, m: _Market, rec: dict) -> None:
        if m.emptied:  # 清空之前有效；清空至获知之间仍留作缺口，不把事后判定提前
            self.closes.append({"emptied_at_ns": m.emptied.at, "known_at_ns": rec["received_at_ns"], "evidence_ref": rec["raw_ref"], "market": next(k for k, v in self.markets.items() if v is m)})
        m.closed, m.book, m.emptied = True, None, None
        m.enter(max(rec["received_at_ns"], self.good_ns), "not_open", "book_closed", rec["raw_ref"])


@dataclass(frozen=True)
class FrameVerdicts:
    duplicates: set  # 原样重复送达的帧（最早一次除外）
    conflicts: set  # 同键不同内容的全部帧，任何一条都不能单独作证
    affected: set  # 受影响的订阅 (connection_instance_id, sid)
    unproven: dict  # 不能作证的判定转记 → 原因，见 relay.Audit
    anomalies: list  # 逐帧 (市场或 None, 收到时刻, duplicates 或 conflicts)，按采集顺序

    @property
    def rejected(self) -> set:
        """重算各路时不得采信的记录。"""
        return self.conflicts | self.unproven.keys()


def ordered(records):
    """统一成可多次读取、按采集顺序的来源。

    records 可以是任意顺序的集合，也可以是每次调用都重新产出记录的函数；后者用于大数据量，须自带顺序。
    """
    if callable(records):
        return lambda: _increasing(records())
    rows = sorted(records, key=lambda r: r["ingest_seq"])
    return lambda: iter(rows)


def _increasing(rows):
    last = None
    for r in rows:
        if last is not None and r["ingest_seq"] <= last:
            raise ValueError("流式来源未按采集顺序给出")
        last = r["ingest_seq"]
        yield r


def _frame_key(rec: dict) -> tuple | None:
    """键含连接标识，因此不同连接的同 sid 同 seq 互不影响。无序号的帧返回空，不参与去重。"""
    if rec["kind"] != "ws_frame":
        return None
    try:
        msg = loads(rec["raw"])
        sid, seq = msg["sid"], msg["seq"]
    except (ValueError, KeyError, TypeError):
        return None
    if not whole(sid) or not whole(seq):
        return None
    return rec["source"], rec["environment"], rec["connection_instance_id"], sid, seq


def _frame_market(rec: dict) -> str | None:
    body = loads(rec["raw"]).get("msg")
    name = body.get("market_ticker") if isinstance(body, dict) else None
    return name if isinstance(name, str) else None


def judge_frames(source) -> FrameVerdicts:
    """对全部帧判定重复与冲突，内存只随异常数量增长。

    按采集顺序，序号超过该订阅已见最大值的帧不可能与更早的帧同键。所以第一遍只记下序号未增长的键，
    第二遍才收集这些键的全部帧。
    """
    highest, suspects, audit = {}, set(), Audit()
    for rec in source():
        audit.saw(rec)
        if (key := _frame_key(rec)) is None:
            continue
        stream, seq = key[:4], key[4]
        if stream in highest and seq <= highest[stream]:
            suspects.add(key)
        else:
            highest[stream] = seq
    groups = {}
    if suspects:
        for rec in source():
            if (key := _frame_key(rec)) in suspects:
                groups.setdefault(key, []).append((rec["raw_sha256"], rec["raw_ref"], _frame_market(rec), rec["received_at_ns"], rec["ingest_seq"]))
    return group_verdicts(groups, audit)


def group_verdicts(groups: dict, audit: Audit) -> FrameVerdicts:
    """groups：帧键 → 该键的全部帧 (内容摘要, 引用, 市场, 收到时刻, 采集序号)，按采集顺序。只有一份的键不产生任何结论。"""
    duplicates, conflicts, affected, anomalies = set(), set(), set(), []
    for key, rows in groups.items():
        if same := len({r[0] for r in rows}) == 1:
            rows = rows[1:]
            duplicates |= {r[1] for r in rows}
        else:
            conflicts |= {r[1] for r in rows}
            affected.add((key[2], key[3]))
        anomalies += [(r[4], r[2], r[3], "duplicates" if same else "conflicts") for r in rows]
    return FrameVerdicts(duplicates, conflicts, affected, audit.unproven(conflicts), [x[1:] for x in sorted(anomalies, key=lambda x: x[0])])


def rebuild(records, markets: list[str], start_ns: int, end_ns: int, probe=None) -> tuple[list[dict], Continuity]:
    """由已封记录重算质量区间，这是权威结果。先判定帧冲突，再推进状态。"""
    source = ordered(records)
    verdicts = judge_frames(source)
    c = Continuity(markets, start_ns, verdicts.rejected, end_ns)
    for rec in source():
        if rec["raw_ref"] not in verdicts.duplicates:
            if probe:
                probe.before(rec, c)
            c.feed(rec)
            if probe:
                probe.after(c)
    return c.finish(end_ns), c
