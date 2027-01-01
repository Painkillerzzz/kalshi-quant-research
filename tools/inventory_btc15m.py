"""BTC 15 分钟数据盘点：逐个刻钟、逐个决策点说明盘口、指数、合约规则、结算标签是否可用，缺什么，为什么缺。

只读，不联网，不需要密钥。输出只有计数、时刻、原因与合约代码，不含价格、指数数值、目标价或结果；不求指数均值，也不与结算值比较。
分母是日历上的每个刻钟乘以七个决策点，没有观测到挂牌的也留着。齐全只说明数据在，不说明许可准许把它用于研究或训练。

用法（范围按收盘时刻，不含起点、含终点）：
  python tools/inventory_btc15m.py --records <目录> [--records <目录> …] [--books <盘口标准层>] [--index-live <目录>] [--index-history <目录>]
      [--notes notes.json] --from 2030-01-01T00:00:00Z --to 2030-01-02T00:00:00Z --out <新文件>
--records 为含目录页、系列页、事件页、条款或生命周期帧的原始目录，可给多个。--books 须先用 python -m kqr.book.build 建好。没有给的来源写 not_checked，不算缺数。
--notes 登记收到时刻不可信的时段：[{"source": "book" 或 "index", "from": …, "to": …, "effect": "unusable" 或 "upper_bound", "why": …}]。unusable 使回看窗口碰到它的决策点不可用，upper_bound 只作标记。
逐份明细写入 --out，须在仓库与各输入目录之外；标准输出只有汇总。

comparable 指三个模型可以同样本比较，须同时满足（原因前缀即所属来源，各来源给出最先遇到的一条）：
- contract：决策时已能看到完整的合约定义与目标价，且规则映射已获批准。登记仍为 proposed，或规则、条款变了而登记里没有的，都是 needs_mapping。
- book：回看 60 秒的每一秒，都在 30 秒内证明过连续、事后认证通过、买卖两侧都有报价。决策那一秒不合格就写它的原因，否则写最早不合格的一秒的；各原因的秒数在 causes。
- index：最新可见的整秒不早于 5 秒前；从那一秒往前数 600 秒，没有同一秒两个数值；60 秒与 600 秒波动窗口各有九成收益可算；已进入结算窗口的秒，在最新可见的一秒之前一个不缺。
- label：收盘后可查到官方终态与结算时刻。未结算写 not_settled，不当作 NO。判断与写标签库（kqr.data.settled）相同：前向记录与历史回补相左、各页对所属事件说法不一的，写明原因，不算可用。tier 为 V3 的，结算时刻只在历史接口见到，没有当时的收到时刻；comparable_with_forward_label 是除去它们之后的可比数。盲测时段的市场在建结算表之前剔除，结果不被解析。收盘在各页与各帧里说法不一、或有一处读不出的，不能断定属于哪个刻钟，记为 ambiguous_listing，也不解析。
登记中有 proposed 时，另给 exploratory_if_mapped：假设它们都获批准，还缺什么。只供提前发现问题，不进 comparable，也不能用来挑选正式样本。
逐笔成交不是必需，其覆盖证明目前没有，一律写 not_checked。
settlement_window 为收盘前 60 个整秒 [收盘−60 秒, 收盘)：live 是实时录制缺的、收盘后才到的与互相矛盾的秒数，history_missing 是回补缺的秒数，该小时没有回补过则为空。回补没有当时的收到时刻，不算决策时可见。

已登记盲测的时段见 SEALED：只报告指数与盘口在不在，不查询结算，标签一律写 sealed。

退出码：0 已出报告，与数据是否齐全无关；1 输入不可用或输出位置不合规。
"""

import argparse
import hashlib
import json
import sys
from array import array
from collections import Counter, defaultdict
from dataclasses import replace
from decimal import Decimal
from itertools import groupby
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kqr.book.store import BookStore, StoreInvalid  # noqa: E402
from kqr.build import _publish, _safe_output  # noqa: E402
from kqr.catalog.contracts import ContractTable  # noqa: E402
from kqr.catalog.mappings import APPROVALS  # noqa: E402
from kqr.catalog.markets import PageError, market_rows  # noqa: E402
from kqr.catalog.settlements import SettlementTable  # noqa: E402
from kqr.core.canonical import loads, utc_ns  # noqa: E402
from kqr.data.settled import label_rows, standing  # noqa: E402
from kqr.external.cfbench import CHANNEL, reading  # noqa: E402
from kqr.external.cfbench_history import HOUR, iso  # noqa: E402
from kqr.external.cfbench_history import read as read_history  # noqa: E402
from kqr.ingest.absence import paused  # noqa: E402
from kqr.ingest.auth import inside_repository  # noqa: E402
from kqr.ingest.catalog import SIDES  # noqa: E402
from kqr.ingest.segments import SegmentReader, StoreFailed  # noqa: E402
from kqr.models.btc15m.forward import MIN_COVERAGE  # noqa: E402

SERIES, QUARTER, NS, DAY = "KXBTC15M", 900, 10**9, 86_400
LEFT = (840, 600, 300, 120, 60, 30, 10)
INDEX_BACK, INDEX_AGE, VOLATILITY = 600, 5, (60, 600)
BOOK_BACK, BOOK_AGE, SETTLE = 60, 30, 60
SEALED = (utc_ns("2027-01-02T00:00:00Z") // NS, utc_ns("2027-01-09T00:00:00Z") // NS)  # 收盘在 (起, 止] 内的已登记盲测
KINDS = ("contract", "book", "index", "label")
LIFECYCLE, WIDTH = ("market_lifecycle_v2", "event_lifecycle"), 5


def second(text) -> int | None:
    """整秒的时刻，否则为空。"""
    try:
        ns = utc_ns(text)
    except (TypeError, ValueError, OverflowError, AttributeError):
        return None
    return None if ns % NS else ns // NS


# ---- 读取 ----


def quarter_of(text) -> int | None:
    """收盘所在的刻钟，按完整精度取：恰在刻钟上的属该刻钟，晚一纳秒即属下一刻钟。读不出的为空。"""
    try:
        return -(-utc_ns(text) // (QUARTER * NS)) * QUARTER
    except (TypeError, ValueError, OverflowError, AttributeError):
        return None


def mentions(raw: str, word: str) -> bool:
    """原文解码后可能含有 word。字母与下划线只有 \\u 一种等价写法，含它的一律当作可能，交给后面的解析判断。"""
    return word in raw or "\\u" in raw


def relevant(rec: dict) -> bool:
    """与本系列的定义和结算有关的页面与条款。"""
    if rec["kind"] != "rest_page":
        return rec["kind"] == "contract_terms"
    if rec["path"] not in (*SIDES, "/events", f"/series/{SERIES}") or not mentions(rec["raw"], SERIES):
        return False
    try:
        return SERIES in rec["raw"] or SERIES in json.dumps(loads(rec["raw"]), default=str)
    except (ValueError, RecursionError):
        return True  # 读不出的整页留给后面计数


def bare(message: dict) -> str:
    """只留身份与发出时刻的空帧，不带合约与结果。"""
    return json.dumps({**{k: message[k] for k in ("type", "sid", "seq", "sending_ts_ms") if k in message}, "msg": {"market_ticker": ""}}, default=str)


class Frames:
    """生命周期帧。推送跨全部市场，只有本系列的整条留下。

    同一连接、同一订阅、同一序号给出过两份内容的，合约规则表与结算表都不采信，另一份可能属于别的系列。
    因此其余各帧只记身份、时刻与原文摘要，数组里每帧 40 字节；读完后仅把与本系列撞号的还原成没有合约与结果的空帧。
    订阅号或序号不是整数的不合协议，装不进数组，直接存成空帧：合约规则表按文本比较帧号，它们也可能撞号。
    """

    def __init__(self):
        self.own, self._keys, self._others, self._odd = [], set(), defaultdict(lambda: array("q")), []

    def add(self, rec: dict) -> None:
        if not mentions(rec["raw"], "_lifecycle"):
            return
        try:
            message = loads(rec["raw"])
            kind, sid, seq, sent = (message.get(k) for k in ("type", "sid", "seq", "sending_ts_ms"))
        except (ValueError, AttributeError, RecursionError):
            return
        if kind not in LIFECYCLE:
            return
        body = message.get("msg")
        name = body.get("market_ticker") or body.get("event_ticker") if isinstance(body, dict) else None
        if isinstance(name, str) and name.partition("-")[0] == SERIES:
            self.own.append(rec)
            self._keys.add((rec["connection_instance_id"], str(sid), str(seq)))
        elif type(sid) is type(seq) is int and abs(seq) < 2**63 and (sent is None or type(sent) is int and 0 <= sent < 2**63):
            self._others[rec["connection_instance_id"], sid, kind].extend((seq, -1 if sent is None else sent, rec["received_at_ns"], rec["ingest_seq"], int(rec["raw_sha256"][:15], 16)))
        else:
            self._odd.append(((rec["connection_instance_id"], str(sid), str(seq)), {**rec, "raw": bare(message)}))

    def kept(self, environment: str) -> list[dict]:
        out = [*self.own, *(rec for key, rec in self._odd if key in self._keys)]
        for (conn, sid, kind), rows in self._others.items():
            for i in range(0, len(rows), WIDTH):
                seq, sent, got, order, sha = rows[i : i + WIDTH]
                if (conn, str(sid), str(seq)) in self._keys:
                    raw = bare({"type": kind, "sid": sid, "seq": seq, "sending_ts_ms": None if sent < 0 else sent})
                    out.append({"environment": environment, "kind": "ws_frame", "source": "kalshi_ws", "connection_instance_id": conn, "received_at_ns": got, "ingest_seq": order, "raw_ref": f"elsewhere:{conn}:{order}", "raw_sha256": f"elsewhere:{sha:015x}", "raw": raw})
        return out


def watched(reader: SegmentReader, seen: set[str]):
    """逐条给出记录，顺带核对各输入来自同一环境，免得为此另读一遍。"""
    for rec in reader.records():
        seen.add(rec["environment"])
        if len(seen) > 1:
            raise ValueError(f"输入须来自同一环境，现有 {sorted(seen)}")
        yield rec


def version(reader: SegmentReader) -> dict:
    """段以内容摘要命名且不可变，全部段名的摘要即可确定这次读了什么。未封段的内容不参与。"""
    return {"segments": len(reader.segments), "sha256": hashlib.sha256("\n".join(sorted(reader.segments)).encode()).hexdigest(), "damaged_segments": len(reader.damaged_spans()), "unsealed": reader.unsealed}


def nested(raw: str) -> list[dict]:
    """事件页里嵌着的、写了收盘时刻的市场。"""
    try:
        events = loads(raw).get("events")
    except (ValueError, AttributeError, RecursionError):
        return []
    lists = [e.get("markets") for e in events if isinstance(e, dict)] if isinstance(events, list) else []
    return [m for ms in lists if isinstance(ms, list) for m in ms if isinstance(m, dict) and isinstance(m.get("ticker"), str) and "close_time" in m]


def listings(records) -> tuple[dict[int, set[str]], dict[str, set[int | None]], Counter]:
    """({刻钟: 合约}, {合约: 各处所称的刻钟}, 读不出的行数)。归属按收盘所在的刻钟，提早收盘的仍属原刻钟。

    所称的刻钟取自记录里写明收盘时刻的每一处：目录页、事件页里嵌着的市场、任何带 close_ts 的生命周期帧。写了而读不出的记为空，
    目录页与改期帧必须写，没写也记为空；其余没写的不算说法。不止一种说法，或有一处为空，都不能断定它属于哪个刻钟。
    """
    out, claims, skipped = defaultdict(set), defaultdict(set), Counter()
    for rec in records:
        if rec["kind"] == "ws_frame":
            body = loads(rec["raw"])["msg"]
            if body.get("market_ticker") and ("close_ts" in body or body.get("event_type") == "close_date_updated"):
                at = body.get("close_ts")
                claims[body["market_ticker"]].add(-(-at // QUARTER) * QUARTER if type(at) is int else None)
            continue
        if rec["kind"] == "rest_page" and rec["path"] == "/events":
            for row in nested(rec["raw"]):
                claims[row["ticker"]].add(quarter_of(row["close_time"]))
        if rec["kind"] != "rest_page" or rec["path"] not in SIDES:
            continue
        try:
            rows = market_rows(rec["raw"])[0]
        except PageError:
            skipped["unreadable_page"] += 1
            continue
        for row in rows:
            ours = str(row.get("event_ticker")).partition("-")[0] == SERIES
            if not ours and row["ticker"].partition("-")[0] != SERIES:
                continue
            closes = quarter_of(row.get("close_time"))
            claims[row["ticker"]].add(closes)
            skipped["unreadable_close"] += closes is None
            if ours and closes is not None:
                out[closes].add(row["ticker"])
    return out, claims, +skipped


class Index:
    """各整秒的首次收到时刻。数值只用来判断同一秒是否自相矛盾，不留存。"""

    def __init__(self, records, first: int, last: int):
        self.first: dict[int, int] = {}
        self.clash: dict[int, int] = {}  # 有矛盾的秒 → 得知时刻
        self.unreadable, said = 0, {}
        for rec in records:
            if rec["kind"] != "ws_frame" or not mentions(rec["raw"], CHANNEL):
                continue
            try:
                message = loads(rec["raw"])
                if message.get("type") != CHANNEL:
                    continue
                at, value, _ = reading(message)
            except (ValueError, AttributeError, RecursionError):
                self.unreadable += 1
                continue
            s, got = at // 1000, rec["received_at_ns"]
            if at % 1000 or not first <= s <= last or abs(got // NS - s) > DAY:
                continue
            self.first[s] = min(got, self.first.get(s, got))
            known = said.setdefault(s, {})
            value = Decimal(value)
            known[value] = min(got, known.get(value, got))
        for s, known in said.items():
            if len(known) > 1:
                self.clash[s] = sorted(known.values())[1]

    def at(self, t: int, close: int) -> tuple[dict, str | None, int]:
        """(回看窗口的计数, 不可用的原因, 实际用到的各秒中最早的源时刻或收到时刻)。t 与 close 为 Unix 秒。

        波动窗口从最新可见的一秒往前数，所以用到的秒可以早于 t−600。一秒也看不到时按最早可能的算。
        """
        seen = lambda s: s in self.first and self.first[s] <= t * NS  # noqa: E731
        span = range(t - INDEX_BACK + 1, t + 1)
        visible = {s for s in range(t - INDEX_BACK - INDEX_AGE, t + 1) if seen(s)}
        last = max(visible, default=None)
        inside = [s for s in span if s in visible]
        late = sum(s in self.first for s in span) - len(inside)
        used = [s for s in visible if s >= last - INDEX_BACK] if visible else []
        since = min((min(s, self.first[s] // NS) for s in used), default=t - INDEX_AGE - INDEX_BACK)
        clash = {s for s in used if self.clash.get(s, t * NS + 1) <= t * NS}
        n = {"due": INDEX_BACK, "visible": len(inside), "late": late, "never": INDEX_BACK - len(inside) - late, "conflict": len(clash), "age_s": None if last is None else t - last}
        if last is None:
            return n, "not_yet_available", since
        pairs = lambda w: sum(s in visible and s - 1 in visible for s in range(last - w + 1, last + 1))  # noqa: E731
        why = (
            "stale" if t - last > INDEX_AGE else "conflict" if clash else "insufficient_history" if any(pairs(w) < MIN_COVERAGE * w for w in VOLATILITY)
            else "settlement_gap" if any(s not in visible for s in range(close - SETTLE, min(close, last))) else None
        )  # fmt: skip
        return n, why, min(since, last - INDEX_BACK)

    def window(self, close: int) -> dict:
        due = range(close - SETTLE, close)
        delays = [self.first[s] - s * NS for s in due if s in self.first]
        return {"missing": SETTLE - len(delays), "after_close": sum(self.first[s] > close * NS for s in due if s in self.first), "conflict": sum(s in self.clash for s in due), "max_delay_ms": max(delays) // 10**6 if delays else None}


def backfilled(root: Path) -> dict[int, set[int]]:
    """{小时: 有可读数值的整秒}。"""
    return {p.start_s: {ms // 1000 for ms, _ in p.points or () if ms % 1000 == 0} for p in read_history(root)}


def read_notes(path: Path | None) -> list[tuple[str, int, int, str]]:
    out = []
    for x in json.loads(path.read_text()) if path else ():
        a, b = second(x["from"]), second(x["to"])
        if x["source"] not in ("book", "index") or x["effect"] not in ("unusable", "upper_bound") or a is None or b is None or a >= b or not x["why"]:
            raise ValueError("登记的时段不合格")
        out.append((x["source"], a, b, x["effect"]))
    return out


# ---- 判断 ----


def unsealed(records: list[dict], tickers: set[str]) -> list[dict]:
    """结算表可以处理的记录：只含 tickers 的目录行与生命周期帧。其余市场的结果不交给它，也就不会被解析。

    同一帧号给出过两份内容的，两边都不可信。另一份属于其余市场时，只留帧号与原文摘要，不带合约与结果。
    """
    out, others, keys = [], [], set()
    for rec in records:
        if rec["kind"] == "rest_page" and rec["path"] in SIDES:
            try:
                rows = market_rows(rec["raw"])[0]
            except PageError:
                continue
            if kept := [r for r in rows if r["ticker"] in tickers]:
                out.append(rec if len(kept) == len(rows) else {**rec, "raw": json.dumps({"markets": kept, "cursor": ""}, default=str)})
        elif rec["kind"] == "ws_frame":
            try:
                message = loads(rec["raw"])
                body = message["msg"] if message["type"] == "market_lifecycle_v2" else {}
                ticker = body.get("market_ticker")
            except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
                continue
            key = rec["connection_instance_id"], str(message.get("sid")), str(message.get("seq"))
            if isinstance(ticker, str) and ticker in tickers:
                out.append(rec)
                keys.add(key)
            elif isinstance(ticker, str):
                others.append((key, {**rec, "raw": bare(message)}))
    return [*out, *(rec for key, rec in others if key in keys)]


def contract_at(table: ContractTable, environment: str, ticker: str, t: int, close: int) -> str | None:
    a = table.contract_as_of(environment, ticker, t * NS, max_age_ns=None)
    if not a.ok:
        return a.reason
    d = a.value.definition
    if not (close - QUARTER) * NS < d.close_time_ns <= close * NS:
        return "other_quarter"
    return "closed_early" if d.close_time_ns <= t * NS else "strike_pending" if d.strike_status != "known" or d.floor_strike is None else None


def book_at(store: BookStore, environment: str, ticker: str, t: int) -> tuple[dict, str | None]:
    def doubt(at: int) -> str | None:
        """这一秒不可用的原因。认证看在龄期上限下实际读到的那一路。"""
        a = store.as_of((environment, "book", ticker), at * NS, max_age_ns=BOOK_AGE * NS)
        if not a.ok:
            return a.detail or a.reason
        if why := store.lane_doubt(ticker, a.value.lane, at * NS):
            return f"uncertified_{why.removeprefix('invalid_book:')}"
        return None if a.value.bids and a.value.asks else "one_sided"

    steps = [doubt(at) for at in range(t - BOOK_BACK + 1, t + 1)]
    causes = Counter(filter(None, steps))
    return {"steps": BOOK_BACK, "certified": BOOK_BACK - causes.total() + causes["one_sided"], "causes": dict(causes)}, steps[-1] or next(filter(None, steps), None)


def touched(notes, source: str, since: int, until: int) -> set[str]:
    return {effect for what, a, b, effect in notes if what == source and a <= until and since < b}


def inventory(records: list[Path], books: Path | None, live: Path | None, history: Path | None, notes: list, first: int, last: int) -> tuple[dict, dict]:
    readers = [SegmentReader(d) for d in records]
    feed, past = (SegmentReader(d) if d else None for d in (live, history))
    store = BookStore(books) if books else None
    seen = {store.environment} if store else set()
    versions = {"records": [version(r) for r in readers], "index_live": feed and version(feed), "index_history": past and version(past), "books": store and {"sha256": store.manifest["books_sha256"], "records_through_ns": store.manifest["records_through_ns"]}}
    kept, frames = [], Frames()
    for rec in (rec for r in readers for rec in watched(r, seen)):
        if rec["kind"] == "ws_frame":
            frames.add(rec)
        elif relevant(rec):
            kept.append(rec)
    index = Index(watched(feed, seen), first - QUARTER - INDEX_BACK - INDEX_AGE, last) if feed else None
    if past:
        next(watched(past, seen), None)
    if not seen:
        raise ValueError("输入里没有记录")
    (environment,) = seen
    kept += frames.kept(environment)
    mapping = [a for a in APPROVALS if (a.environment, a.series_ticker) == (environment, SERIES)]
    contracts = ContractTable(kept, mapping)
    supposed = ContractTable(kept, [replace(a, status="mapped") if a.status == "proposed" else a for a in mapping]) if any(a.status == "proposed" for a in mapping) else None
    listed, claims, skipped = listings(kept)
    hours = backfilled(history) if past else None
    if past and version(SegmentReader(history)) != versions["index_history"]:
        raise ValueError("读取期间回补目录有变化")
    quiet, slots, closes = paused(first, last), [], range(first + QUARTER, last + 1, QUARTER)
    only = {q: names[0] for q in closes if len(names := sorted(listed.get(q, ()))) == 1 and claims[names[0]] == {q}}
    # 与写标签库用同一套判断。制度标识与假定延迟不影响现状，这里不写库，也不带出结果。盲区与归属不明的市场先剔除，再建结算表。
    labels, unfit = {}, {}
    if asked := [t for q, t in only.items() if not SEALED[0] < q <= SEALED[1]]:
        settling = unsealed(kept, set(asked))
        rows, unfit = label_rows(SettlementTable(settling), settling, environment, asked, regime="inventory", assumed_delay_ns=0)
        labels = {t: tuple(group) for t, group in groupby(rows, key=lambda r: r.ticker)}
    for close in closes:
        names, ticker = sorted(listed.get(close, ())), only.get(close)
        state = "listed" if ticker else "ambiguous" if names else "unobserved"
        sealed = SEALED[0] < close <= SEALED[1]
        said, tier = (None, None) if not ticker else ("sealed", None) if sealed else standing(labels.get(ticker, ()), unfit.get(ticker))
        due = range(close - SETTLE, close)
        whole = hours is not None and {s // HOUR * HOUR for s in due} <= hours.keys()
        points = []
        for left in LEFT:
            t, why, flags, p = close - left, {}, [], {"left_s": left, "book": None, "index": None, "trades": "not_checked"}
            # 登记的时段按收到时刻给出。盘口回看的第一秒可以依据 BOOK_AGE 秒前的证明，一律按最早可能的算。
            since = {"book": t - BOOK_BACK + 1 - BOOK_AGE, "index": t}
            if index:
                p["index"], why["index"], since["index"] = index.at(t, close)
            else:
                why["index"] = "not_checked"
            if ticker:
                why["contract"] = contract_at(contracts, environment, ticker, t, close)
                why["label"] = None if said == "usable" else said
                if store:
                    p["book"], why["book"] = book_at(store, environment, ticker, t)
                else:
                    why["book"] = "not_checked"
                for source, start in since.items():
                    effects = touched(notes, source, start, t)
                    if "unusable" in effects and why[source] != "not_checked":
                        why[source] = "receive_time_unusable"
                    flags += [f"{source}:receive_time_upper_bound"] * ("upper_bound" in effects)
            else:
                why = {"contract": "ambiguous_listing" if names else "unobserved_listing"}
            listing = lambda reasons: [f"{k}:{reasons[k]}" for k in KINDS if reasons.get(k)]  # noqa: E731
            points.append({**p, "missing": listing(why), "flags": flags})
            if supposed:
                points[-1]["exploratory_if_mapped"] = {"missing": listing({**why, "contract": contract_at(supposed, environment, ticker, t, close)} if ticker else why)}
        slots.append({
            "close": iso(close), "state": state, "tickers": names, "in_maintenance": close in quiet, "label": {"state": said, "tier": tier},
            "settlement_window": {"live": index and index.window(close), "history_missing": sum(s not in hours[s // HOUR * HOUR] for s in due) if whole else None}, "points": points,
        })  # fmt: skip
    head = {
        "series": SERIES, "environment": environment, "from": iso(first), "to": iso(last), "inputs": versions, "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "rule_mapping": dict(Counter(a.status for a in mapping)), "skipped_rows": dict(skipped), "index_unreadable": index and index.unreadable,
    }  # fmt: skip
    return {**head, **summarised(slots)}, {**head, "slots": slots}


def summarised(slots: list[dict]) -> dict:
    points = [(s, p) for s in slots for p in s["points"]]

    def group(of) -> dict:
        out = {}
        for s, p in points:
            g = out.setdefault(of(s, p), {"planned": 0, "comparable": 0, "missing": Counter()})
            g["planned"] += 1
            g["comparable"] += not p["missing"]
            g["missing"].update(p["missing"])
        return out

    first = lambda lists: dict(Counter(x[0] for x in lists if x))  # noqa: E731
    supposed = [p["exploratory_if_mapped"]["missing"] for _, p in points if "exploratory_if_mapped" in p]
    states = Counter(s["state"] for s in slots)
    return {
        "slots": {"planned": len(slots), **{k: states[k] for k in ("listed", "unobserved", "ambiguous")}, "in_maintenance": sum(s["in_maintenance"] for s in slots)},
        "labels": dict(Counter(s["label"]["state"] for s in slots if s["label"]["state"])),
        "samples": {"planned": len(points), "comparable": sum(not p["missing"] for _, p in points), "comparable_with_forward_label": sum(not p["missing"] and s["label"]["tier"] != "V3" for s, p in points)},
        "first_missing": first(p["missing"] for _, p in points),  # 每个样本只计一次，与 comparable 合计等于分母
        "exploratory_if_mapped": {"comparable": sum(not x for x in supposed), "first_missing": first(supposed)} if supposed else None,
        "flags": dict(Counter(f for _, p in points for f in p["flags"])),
        "by_left": group(lambda s, p: str(p["left_s"])),
        "by_close_hour": group(lambda s, p: s["close"][:13]),
    }  # fmt: skip


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="盘点 KXBTC15M 的盘口、指数、合约规则与结算标签")
    p.add_argument("--records", required=True, action="append", type=Path)
    for name in ("books", "index-live", "index-history", "notes"):
        p.add_argument(f"--{name}", type=Path)
    p.add_argument("--from", dest="first", required=True)
    p.add_argument("--to", dest="last", required=True)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)
    first, last = second(a.first), second(a.last)
    if first is None or last is None or first % QUARTER or last % QUARTER or first >= last:
        p.error("--from 与 --to 须为整刻钟且先后有序")
    try:
        if inside_repository(a.out.absolute().parent):
            raise ValueError("明细不能写进仓库")
        for d in (*a.records, a.books, a.index_live, a.index_history):
            if d:
                _safe_output(a.out, d)
        summary, detail = inventory(a.records, a.books, a.index_live, a.index_history, read_notes(a.notes), first, last)
        _publish(a.out, json.dumps(detail, ensure_ascii=False, indent=1) + "\n")
    except (OSError, ValueError, KeyError, TypeError, StoreFailed, StoreInvalid) as e:
        print(f"盘点中止：{type(e).__name__}" + (f"：{e}" if type(e) is ValueError else ""), file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
