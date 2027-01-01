"""由已封记录重建盘口与逐笔证据，逐条产出标准层的行。

连续性规则只有一份，即 standard/continuity.py。这里用它推进两次：
- 当时：逐条推进，不预先知道哪些帧后来会冲突、哪份快照后来被证明有错。产出快照、增量、状态与连续证明，供策略查询。
- 事后：与质量报告同一套重算，产出每一路自己的有效区间，供撮合与认证。
"""

import re
from collections.abc import Callable, Iterator
from dataclasses import replace

from kqr.core.canonical import digest, fixed, loads
from kqr.standard.continuity import LATE_MS, Continuity, _frame_key, judge_frames, ordered, whole
from kqr.standard.quality import _overlay, _replay, _same_subscription, _survey, interruptions, timely
from kqr.standard.relay import RELAYED, Determinations, frame_key
from kqr.standard.trades import _from_record, merge_trades

Row = tuple[str, dict]  # (表名, 行)
BAD_TRADE = (ValueError, KeyError, TypeError, AttributeError, ArithmeticError)  # 读不懂或存不下的逐笔
DISORDER_MS = 1000  # 同一订阅内成交时刻先后颠倒的余量。没有依据证明不会更大，因此见过更大的就改用见过的
DAMAGE = "damage"  # timeline 插入的标记，不是段内记录


def storable(x) -> bool:
    return whole(x) and -(2**63) <= x < 2**63


def lane_name(subscription_id: str | None, markets) -> str:
    """一路订阅的名称。只取决于声明的标识与市场集合，因此不随之后出现的订阅改变。"""
    return f"{subscription_id or ''}|{digest(sorted(markets))[:12]}"


def _text(x) -> bool:
    if not isinstance(x, str) or not x.strip():
        return False
    try:
        x.encode()
    except UnicodeEncodeError:  # 孤立的代理字符
        return False
    return True


def _check_own(rec: dict) -> None:
    """录制器自己写下的字段。不合法说明录制器或存储有错，猜测其含义会误建盘口，因此中止并指明是哪一条。交易所发来的内容不在此列。"""
    kind, at, ok = rec["kind"], rec.get("received_at_ns"), True
    if at is not None or kind.startswith("ws_") or kind == "rest_page":
        ok = storable(at) and at >= 0
    if kind == "ws_open":
        sub, sid = rec.get("subscription"), rec.get("subscription_id")
        names = sub.get("market_tickers") if isinstance(sub, dict) else None
        ok = ok and _text(rec.get("connection_instance_id")) and isinstance(names, list) and bool(names) and all(map(_text, names))
        # 取补与否只看这一项，不得缺省：官方将来会改变其默认值
        ok = ok and (sid is None or _text(sid)) and type(sub.get("use_yes_price")) is bool
    elif kind == "ws_event" and rec.get("event") == "snapshot_check":
        ok = ok and isinstance(rec.get("markets"), list) and all(map(_text, rec["markets"]))
    elif kind == "ws_event" and rec.get("event") == RELAYED:
        origin = rec.get("origin")
        ok = ok and _text(rec.get("market_ticker")) and rec.get("state") in ("said", "withdrawn") and isinstance(origin, dict) and _text(origin.get("connection_instance_id"))
        ok = ok and all(k in origin and (origin[k] is None or whole(origin[k])) for k in ("sid", "seq")) and storable(origin.get("ingest_seq"))
    elif kind == "feed_open":
        ok = ok and _text(rec.get("connection_instance_id"))
    if not ok:
        raise ValueError(f"录制记录 {rec.get('raw_ref')}（{kind}）的字段不合法")


def timeline(records, damages: list[dict]) -> Callable[[], Iterator[dict]]:
    """全部重建步骤共用的来源：received_at_ns 换成可见时刻，原值留在 arrived_at_ns。

    可见时刻按采集次序严格递增：时钟回拨或同一纳秒收到的记录依次推迟，最少 1 纳秒，绝不提前。
    于是“早于某一时刻”与“采集次序在前”是同一件事，各步骤按时刻对接时不会错位。
    损坏段按其首个采集序号插入：此前的连接不可能延续到段后，逐条补记断开。
    """
    if any(d["start_ns"] is None for d in damages):
        raise ValueError("损坏段的时段未知，不能判断哪些盘口可用")
    placed = sorted((int(m[1]), d["start_ns"], d["name"]) for d in damages if (m := re.search(r"-([0-9]+)\.jsonl$", d["name"])))
    if len(placed) != len(damages):
        raise ValueError("损坏段的文件名不含采集序号")
    source = ordered(records)

    def run() -> Iterator[dict]:
        now, live, waiting, seq = -1, {}, placed[::-1], -1

        def broken(start: int, name: str, seq: int) -> Iterator[dict]:
            about = {"ingest_seq": seq, "raw_ref": f"damaged:{name}", "environment": None, "arrived_at_ns": None}
            yield {**about, "kind": DAMAGE, "received_at_ns": max(now + 1, start)}
            for i, c in enumerate(live, 1):
                yield {**about, "kind": "ws_close", "connection_instance_id": c, "received_at_ns": max(now + 1, start) + i}

        for rec in source():
            _check_own(rec)
            seq = rec["ingest_seq"]
            while waiting and waiting[-1][0] <= seq:
                for r in broken(*waiting.pop()[1:], seq):
                    now = r["received_at_ns"]
                    yield r
                live.clear()
            now = max(now + 1, -1 if rec.get("received_at_ns") is None else rec["received_at_ns"])
            if rec["kind"] == "ws_open":
                live[rec["connection_instance_id"]] = None
            elif rec["kind"] == "ws_close":
                live.pop(rec.get("connection_instance_id"), None)
            yield {**rec, "arrived_at_ns": rec.get("received_at_ns"), "received_at_ns": now}
        while waiting:
            for r in broken(*waiting.pop()[1:], seq + 1):
                now = r["received_at_ns"]
                yield r
            live.clear()

    return run


class _Lane(Continuity):
    """当时的判定，并记下本条记录实际作用于簿的快照或增量。"""

    def __init__(self, name: str, markets):
        super().__init__(sorted(markets), 0)
        self.name, self.unified, self.applied = name, False, None
        self.shown = dict.fromkeys(self.markets, ("gap", "not_connected"))

    def feed(self, rec: dict) -> None:
        self.applied = None
        super().feed(rec)
        if rec["kind"] in ("ws_close", "ws_superseded"):
            self.seen.clear()  # 旧连接之后的帧一律隔离，去重缓存不再有用

    def _book(self, rec: dict, kind: str, body: dict) -> None:
        name = body.get("market_ticker")
        try:
            rows = self._levels(kind, body)
        except (ValueError, KeyError, TypeError, AttributeError):
            rows = []  # 不合法的内容由下面的规则判定
        if not storable(self.last_seq) or not storable(self.sid) or not all(storable(r["count_e2"]) for r in rows):
            body = {"market_ticker": name, "yes_dollars_fp": None}  # 存不下的数值按该市场的坏帧处理，不中断重建
        super()._book(rec, kind, body)
        m = self.markets.get(name) if isinstance(name, str) else None
        if m and m.book is not None:
            clock, ts = body.get("clock"), body.get("ts_ms")
            self.applied = kind, rows, {
                "market": name, "sid": self.sid, "source_seq": self.last_seq, "clock": clock if storable(clock) else None,
                "event_time_ns": ts * 10**6 if storable(ts) and storable(ts * 10**6) else None,
            }  # fmt: skip

    def _levels(self, kind: str, body: dict) -> list[dict]:
        """全系统唯一一次取补：非统一轴订阅的 NO 侧以 NO 价报出，换成 YES 卖价；统一轴订阅报出的已是 YES 价。"""
        if kind == "orderbook_snapshot":
            raw = [(side, p, n) for side in ("yes", "no") for p, n in body.get(f"{side}_dollars_fp", [])]
        else:
            raw = [(body["side"], body["price_dollars"], body["delta_fp"])]
        out = []
        for side, price, count in raw:
            flip = side == "no" and not self.unified
            at = fixed(price, 4)
            out.append({"book_side": "bid" if side == "yes" else "ask", "yes_price_e4": 10_000 - at if flip else at, "count_e2": fixed(count, 2),
                        "source_price_scale": "no_leg" if flip else "yes_leg", "price_raw": price, "count_raw": count})  # fmt: skip
        return out

    def withdraw(self, market: str, key: tuple, rec: dict) -> None:
        """别的连接上的判定已有矛盾，不论本路此刻有没有连接。"""
        self._doubt(market, key, rec)

    def changes(self) -> Iterator[tuple[str, str, str | None]]:
        for name, m in self.markets.items():
            now = m.spans[-1][1], m.spans[-1][2]
            if now != self.shown[name]:
                self.shown[name] = now
                yield name, *now


def states(lane: _Lane, rec: dict, why: str | None) -> Iterator[Row]:
    for market, now, cause in lane.changes():
        yield "book_states", {"lane": lane.name, "market": market, "available_at_ns": rec["received_at_ns"], "ingest_seq": rec["ingest_seq"],
                              "state": now, "cause": why or cause, "evidence_ref": rec["raw_ref"]}  # fmt: skip


class _Tape:
    """一路逐笔订阅自己的连续证明，只由当时已收到的记录推进。

    逐笔订阅有自己的序号，只有它的下一帧能证明此前没有漏；盘口帧与心跳都不能代替，静默不算已证明。
    证明的是：成交时刻落在 [since, proved) 的非大宗逐笔都已收到。两端都取自成交时刻，不用本机时钟，因此不受两端时钟偏差影响。
    与逐笔证据用同一套冲突判定：同一连接上序号没有超过此前最大值的帧，不是原样重发就是与已收到的矛盾或来历不明，不能建立或延伸证明。
    同一订阅内的成交时刻可能先后颠倒，两端各让出 DISORDER_MS 与本段实际见过的最大颠倒中较大的一个。
    """

    def __init__(self):
        self.shown, self.down = None, False  # down：频道已降级，恢复之前收到的逐笔不作依据
        self.high = {}  # 当前连接上各订阅标识见过的最大序号，证明作废也不清
        self._reset("not_connected")

    def _reset(self, cause: str) -> None:
        self.cause, self.sid, self.seq = cause, None, None
        self.first = self.last = None  # 本段首个与最大的成交时刻，毫秒
        self.margin = DISORDER_MS

    def feed(self, rec: dict, lane: _Lane) -> None:
        kind = rec["kind"]
        if kind == "ws_open":
            self.down, self.high = False, {}
            self._reset("awaiting_trade")
        elif lane.current is None:
            if self.cause != "connection_closed":
                self._reset("connection_closed")
        elif rec.get("connection_instance_id") != lane.current:
            return
        elif kind == "ws_event":
            if rec.get("channel") == "trade" and rec.get("event") in ("channel_degraded", "channel_recovered"):
                self.down = rec["event"] == "channel_degraded"
                self._reset("channel_degraded" if self.down else "awaiting_trade")
        elif kind == "ws_frame":
            again = self._again(rec, lane)  # 降级期间用过的序号也要记下
            if not self.down and again != "same":
                self._frame(rec, lane.message, again is not None)

    def _again(self, rec: dict, lane: _Lane) -> str | None:
        """序号用过与否：same 为原样重发；conflict 为内容不同，或补来的旧序号、久远到已不能比对的。"""
        msg = lane.message
        if not isinstance(msg, dict) or not whole(sid := msg.get("sid")) or not whole(seq := msg.get("seq")):
            return None
        if sid not in self.high or seq > self.high[sid]:
            self.high[sid] = seq
            return None
        first = lane.seen.get((sid, seq))
        return "same" if first and first[0] == rec["raw_sha256"] and first[2] != rec["received_at_ns"] else "conflict"

    def _frame(self, rec: dict, msg: object, conflict: bool) -> None:
        if not isinstance(msg, dict):
            return self._reset("unreadable_frame")  # 可能正是一条逐笔
        kind, sid, seq = msg.get("type"), msg.get("sid"), msg.get("seq")
        if kind != "trade" and (self.sid is None or sid != self.sid or "seq" not in msg and kind != "unsubscribed"):
            return
        if kind == "unsubscribed":
            return self._reset("unsubscribed")
        if not whole(sid) or not whole(seq):
            return self._reset("missing_seq")
        if conflict:
            return self._reset("sequence_conflict")
        if self.sid not in (None, sid):
            self._reset("subscription_changed")
        if self.seq is not None and seq != self.seq + 1:
            self._reset("sequence_gap")
        if kind not in ("trade", "ok"):
            return self._reset("unreadable_frame")
        try:
            rows = [_trade(trade_id, fact) for trade_id, fact in _from_record(rec)]
        except BAD_TRADE:
            return self._reset("invalid_trade")
        self.sid, self.seq = sid, seq
        for t in rows:
            at = t["trade_time_ms"]
            if t["is_block_trade"] or at * 10**6 - rec["arrived_at_ns"] > LATE_MS * 10**6:
                continue  # 大宗可以很晚才补报；远在未来的时刻不可信。两者都不用来推进
            if self.first is None:
                self.first = self.last = at
            self.margin = max(self.margin, self.last - at + 1)
            self.last = max(self.last, at)

    def change(self) -> dict | None:
        """证明或原因有变时给出。"""
        since, proved = (None, None) if self.first is None else (self.first + self.margin, self.last - self.margin)
        ok = since is not None and since < proved
        emptied = not ok and since is not None and self.last - self.first > 2 * DISORDER_MS  # 本段仍在继续，只是让出见过的颠倒之后一点不剩，此前的证明随之撤回
        now = {"since_ms": since if ok else None, "proved_ms": proved if ok else None, "cause": None if ok else "excess_disorder" if emptied else self.cause}
        if now == self.shown:
            return None
        self.shown = now
        return now


def book_rows(source) -> Iterator[Row]:
    """当时的盘口。任一行只取决于它自己与更早的记录。"""
    lanes, owner, live, tapes = {}, {}, {}, {}
    feeds, facts = set(), Determinations()  # 只收全市场消息的连接，不属于任何一路盘口；其上此刻仍可作证的判定
    for rec in source():
        if rec["kind"] == "feed_open":
            feeds.add(rec["connection_instance_id"])
        if not rec["kind"].startswith("ws_"):
            continue
        at, seq, c, fed = rec["received_at_ns"], rec["ingest_seq"], rec.get("connection_instance_id"), []
        if rec["kind"] == "ws_open":
            markets = frozenset(rec["subscription"]["market_tickers"])
            new = {"id": rec.get("subscription_id"), "markets": markets}
            name = lane_name(new["id"], markets)
            if name not in lanes:
                lanes[name] = _Lane(name, markets)
            lane = owner[c] = lanes[name]
            lane.unified = rec["subscription"]["use_yes_price"]
            for old in [k for k, v in live.items() if _same_subscription(v, new)]:
                del live[old]
                if owner[old] is not lane:
                    owner[old].feed({**rec, "kind": "ws_superseded", "connection_instance_id": old})
                    fed.append(owner[old])
            live[c] = new
            tapes.setdefault(name, _Tape())
        lane = owner.get(c)
        if lane is None:
            if rec["kind"] != "ws_frame":
                continue
            if c not in feeds:
                yield "quarantine", {"raw_ref": rec["raw_ref"], "reason": "unknown_connection", "origin": "book"}
                continue
            try:
                msg = loads(rec["raw"])
            except ValueError:
                continue
            if gone := [m for state, m in facts.read(rec, msg) if state == "withdrawn"]:  # 不等录制端的撤回：它可能没来得及写下
                key = frame_key(msg)
                yield "quarantine", {"raw_ref": rec["raw_ref"], "reason": "unnumbered_determination" if key[0] is None else "sequence_conflict", "origin": "book"}
                for x in lanes.values():
                    for m in gone:
                        x.withdraw(m, (c, *key), rec)
                    yield from states(x, rec, None)
            continue
        if rec["kind"] == "ws_event" and rec.get("event") == RELAYED and rec["state"] == "said" and not facts.proves(rec):
            rec = {**rec, "state": "unproven"}
        lane.feed(rec)
        for q in lane.quarantine:
            yield "quarantine", {"raw_ref": q["raw_ref"], "reason": q["reason"], "origin": "book"}
        lane.quarantine.clear()
        if lane.applied:
            kind, levels, about = lane.applied
            row = {"lane": lane.name, "available_at_ns": at, "ingest_seq": seq, "connection_instance_id": c, "raw_ref": rec["raw_ref"], **about}
            if kind == "orderbook_snapshot":
                yield "book_snapshots", {**row, "levels": levels}
            else:
                yield "book_deltas", {**row, **levels[0]}
        if rec["kind"] == "ws_frame" and lane.last_seq is not None and lane.good_ref == rec["raw_ref"]:
            yield "book_proofs", {"lane": lane.name, "available_at_ns": at, "ingest_seq": seq}
        for x in (*fed, lane):
            (tape := tapes[x.name]).feed(rec, x)
            if now := tape.change():
                yield "trade_proofs", {"lane": x.name, "available_at_ns": at, "ingest_seq": seq, **now, "evidence_ref": rec["raw_ref"]}
            yield from states(x, rec, "damaged_segment" if rec["raw_ref"].startswith("damaged:") else None)


def certified_rows(source, verdicts) -> Iterator[Row]:
    """每一路自己的事后区间，不合并：一路有效不能为另一路的簿担保。

    depth_intervals：序号连续、没有被推翻，因此交易所当时的深度可知，供交易所线。
    certified_intervals：再扣除本机没有及时收到的时段，规则与质量报告相同，供认证。
    """
    windows, last, open_window = [], -1, None

    def watched():
        nonlocal last, open_window
        for rec in source():
            last = rec["received_at_ns"]
            if rec["raw_ref"].startswith("damaged:"):
                open_window = open_window or (rec["raw_ref"], last)
            elif open_window:
                windows.append((*open_window, last))
                open_window = None
            yield rec

    halts = interruptions(watched())
    end = last + 1
    if open_window:
        windows.append((*open_window, end))
    connections, _, clock = _survey(source, [], 0, end)
    halts += clock.halts()
    keys = dict.fromkeys((c["id"], c["markets"]) for c in connections)
    planned = {m for _, markets in keys for m in markets}
    for key, lane in zip(keys, _replay(source, connections, planned, {}, verdicts, 0, end), strict=True):
        by_market = {}
        for s in lane.state.finish(end):
            if s["start_ns"] < s["end_ns"]:
                by_market.setdefault(s["market"], []).append(s)
        for market, depth in sorted(by_market.items()):
            for table, spans in (("depth_intervals", depth), ("certified_intervals", timely(depth, market, lane.state, halts))):
                for ref, a, b in windows:
                    spans = _overlay(spans, a, b, lambda s, r=ref: {} if s["state"] == "not_open" else {"state": "gap", "cause": "damaged_segment", "evidence_ref": r})
                for s in spans:
                    yield table, {**s, "lane": lane_name(*key)}


def _withdrawals(source, conflicts: set) -> dict[str, int]:
    """相互冲突的帧各自从何时起不再可信：同键而内容不同的另一帧也已收到之时。此前并不知道有冲突。"""
    if not conflicts:
        return {}
    groups, out = {}, {}
    for rec in source():
        if rec["raw_ref"] in conflicts:
            groups.setdefault(_frame_key(rec), []).append((rec["raw_ref"], rec["raw_sha256"], rec["received_at_ns"]))
    for rows in groups.values():
        for ref, sha, at in rows:
            out[ref] = min(max(at, other) for _, s, other in rows if s != sha)
    return out


def trade_rows(source, verdicts) -> Iterator[Row]:
    """逐笔证据，一条证据一行，不在此归并：某一时刻有几笔、是否有争议，取决于当时收到了哪些证据。

    同一编号不论何时、在哪个市场出现过不同内容，其全部证据另存一份，供只读一个市场时也能看到争议。
    找出它们只用现有的归并。帧冲突在此不排除：冲突尚未得知之前，那一帧也是有效证据。
    """
    withdrawn, invalid = _withdrawals(source, verdicts.conflicts), set()
    for table, row in _evidence(source, verdicts, withdrawn):
        if table == "quarantine":
            invalid.add(row["raw_ref"])
        yield table, row
    usable = lambda: (r for r in source() if r["kind"] in ("ws_frame", "rest_page") and r["raw_ref"] not in invalid)  # noqa: E731
    with merge_trades(usable, replace(verdicts, conflicts=set())) as merged:
        disputed = {c["key"][2] for c in merged.conflicts}
    if disputed:
        for table, row in _evidence(source, verdicts, withdrawn):
            if table == "trade_evidence" and row["trade_id"] in disputed:
                yield "trade_disputes", row


def _evidence(source, verdicts, withdrawn: dict[str, int]) -> Iterator[Row]:
    for rec in source():
        if rec["kind"] not in ("ws_frame", "rest_page") or rec["raw_ref"] in verdicts.duplicates:
            continue
        try:
            rows = [_trade(trade_id, fact) for trade_id, fact in _from_record(rec)]
        except BAD_TRADE:
            yield "quarantine", {"raw_ref": rec["raw_ref"], "reason": "invalid_trade", "origin": "trade"}
            continue
        backfill = rec["kind"] == "rest_page" and rec["path"].startswith("/historical/")
        for row in rows:
            yield "trade_evidence", {
                **row, "transport": "ws" if rec["kind"] == "ws_frame" else "rest", "received_at_ns": rec["arrived_at_ns"],
                "available_at_ns": None if backfill else rec["received_at_ns"], "visibility_tier": "V3" if backfill else "V1",
                "withdrawn_at_ns": withdrawn.get(rec["raw_ref"]), "ingest_seq": rec["ingest_seq"], "raw_ref": rec["raw_ref"],
            }  # fmt: skip


def _trade(trade_id: str, fact: dict) -> dict:
    if not all(storable(fact[k]) for k in ("yes_price_e4", "count_e2", "trade_time_ms")):
        raise ValueError("成交的价量或时间不是可存放的整数")
    if not 0 < fact["yes_price_e4"] < 10_000 or fact["count_e2"] <= 0:
        raise ValueError("成交的价量超出范围")
    for text in (trade_id, fact["ticker"]):
        text.encode()  # 孤立的代理字符无法存放
    return {"trade_id": trade_id, "market": fact["ticker"], **{k: v for k, v in fact.items() if k != "ticker"}}


def rebuild_rows(records: Callable | list, damages: list[dict]) -> Iterator[Row]:
    source = timeline(records, damages)
    verdicts = judge_frames(source)
    yield from book_rows(source)
    yield from trade_rows(source, verdicts)
    yield from certified_rows(source, verdicts)
