"""把回放、模拟撮合、账本、订单管理与研究评估的正式输出转成 report-input/3。

只读取传入对象的公开字段与查询方法，不改动它们，也不导入产生它们的模块，因此看板没有写账本的途径。
"""

import json
import math
from collections import Counter
from dataclasses import asdict, replace

from kqr.core.canonical import digest, sha256
from kqr.report.inputs import ALERT_KINDS, VERSION, check_section

OMS_STATES = {
    "RESERVED": "pending", "SENDING": "pending", "OPEN": "open", "PARTIAL": "partially_filled", "UNKNOWN": "unknown", "CANCEL_PENDING": "cancel_pending", "CLOSING": "closing",
    "FILLED": "filled", "CANCELED": "canceled", "REFUSED": "rejected", "REJECTED": "rejected", "NOT_SENT": "rejected", "NOT_PLACED": "rejected",
}  # fmt: skip
OMS_SEVERITY = {"manual_halt": "warning", "fills_missing": "serious"}  # 其余一律 critical


class _Evidence:
    def __init__(self):
        self.rows: dict[str, dict] = {}

    def __call__(self, ref: str, kind: str, detail: str | None = None, sha256: str | None = None) -> str:
        """登记一份证据。同一编号的种类、位置或摘要不同即报错，不留其中一份。"""
        row = {"evidence_id": ref, "kind": kind, "ref": detail or ref, "sha256": sha256}
        if self.rows.setdefault(ref, row) != row:
            raise ValueError(f"证据 {ref} 有两份不同的内容: {self.rows[ref]} / {row}")
        return ref

    def cite(self, ref: str, kind: str) -> str:
        """引用别处可能已登记的证据，只在尚无登记时补上。"""
        return ref if ref in self.rows else self(ref, kind)

    def section(self, name: str, environment: str, run_id: str, alerts=(), **body) -> dict:
        head = {"schema_version": VERSION, "section": name, "environment": environment, "run_id": run_id, "converted_from": None, "alerts": list(alerts)}
        return check_section(name, head | body | {"evidence": list(self.rows.values())})


# ---- 账户 ----


def account_section(ledger, records, trace, *, run_id: str, end_ns: int, scenario: str = "base", scenario_results=(), quotes=None, oms=None, market_environment=None) -> dict:
    """ledger 为账本，records 为撮合的委托记录，trace 为回放记录。

    结算只取账本 `outcomes()` 中已接受的，不接收调用者另传的结果；被隔离的事实列为告警。quotes 的格式同 `ledger.equity()`；
    end_ns 是估值时刻，不得早于账本、回放记录与告警中的最后一项，因为这里只有末态。scenario_results 为 (情景, 等级, 净损益 _e6, 运行清单摘要)；market_environment 取运行清单的 environment，不给则只核对全程一致；oms 提供 `orders()` 与 `alerts()` 时，订单状态与批准数量以它为准。
    """
    seen, quotes = _Evidence(), quotes or {}
    ends = {"账本": ledger.last_at_ns, "回放记录": max((t["at_ns"] for t in trace), default=0)}
    if oms:
        ends["订单管理告警"] = max((x for a in oms.alerts(only_open=False).values() for x in (a["opened_at_ns"], a["closed_at_ns"]) if x is not None), default=0)
    if late := {k: v for k, v in ends.items() if v > end_ns}:
        raise ValueError(f"估值时刻 {end_ns} 早于已发生的内容 {late}；只能给出末态，不能当作较早时刻的快照")
    records, reserved = _records(records, trace, market_environment, ledger.environment), ledger.intents()
    for name, r in records.items():
        if name not in reserved or replace(reserved[name], count_e2=ledger.order(name).approved_e2) != r.intent:
            raise ValueError(f"{name} 的撮合记录与账本预留的不是同一份委托")
    managed = {o.intent.intent_id: o for o in oms.orders()} if oms else {}
    if wrong := {x.intent.environment for x in (*records.values(), *managed.values())} - {ledger.environment}:
        raise ValueError(f"委托的环境 {sorted(wrong)} 与账本 {ledger.environment} 不符")
    for name in records.keys() & managed.keys():
        if replace(managed[name].intent, count_e2=managed[name].count_e2) != records[name].intent:
            raise ValueError(f"{name} 在订单管理与撮合中的内容不同")
    fills = _fills(ledger, records, trace, seen)
    request_of = {}
    for t in trace:
        if t["type"] == "gate":
            for s in t["submissions"]:
                if "outcome_side" in s["body"]:  # 撤单请求有自己的编号，不是委托的到达
                    request_of.setdefault(s["body"]["intent_id"], s["request_id"])
    arrivals = {t["request_id"]: t for t in trace if t["type"] == "arrival"}
    booked, books = Counter(), {}
    for f in fills:
        booked[f["order_id"]] += f["qty_e2"]

    orders = []
    for name in dict.fromkeys((*records, *managed)):
        r, o = records.get(name), managed.get(name)
        i, a = (r or o).intent, arrivals.get(request_of.get(name), {})
        qty = o.count_e2 or i.count_e2 if o else i.count_e2  # 被拒的订单批准数量为零，仍列出原委托量
        reason, source = _ended(o, r) if o and o.ledger_reason else next(((v, s) for v, s in (
            (o and o.reason, "order_management"), (r and r.cause, "venue_record"), (r and r.closed_reason != "filled" and r.closed_reason, "venue_report"),
        ) if v), (None, None))  # fmt: skip
        orders.append({
            "order_id": name, "market": i.market.ticker, "side": i.outcome_side, "qty_e2": qty, "limit_yes_price_e4": i.limit_yes_e4,
            "state": ("disputed" if o.state == "CLOSING" and o.unsettled else OMS_STATES[o.state]) if o else _state(r, ledger.order(name), booked[name]), "unfilled_reason": reason, "unfilled_reason_source": source, "closure": _closure(o, seen),
            "unfilled_model_e2": min(r.unfilled_model_e2, qty - booked[name]) if r else 0, "grade": _grade(r.grade) if r else None, "maker_unmodeled": r.maker_unmodeled if r else False,
            "decided_at_ns": i.decided_at_ns, "arrived_at_ns": r and r.arrived_at_ns,
            "decision_quote": _quote(a.get("decision_quote"), seen, books), "arrival_quote": _quote(a.get("arrival_quote"), seen, books), "evidence_id": seen(f"intent:{name}", "intent", None, digest(_order_body(i))),
        })  # fmt: skip

    settlements, latest = [], {}
    for ticker, (known, received) in ledger.outcomes().items():
        paid, last = {p.revision: p.paid_at_ns for p in received}, None
        for d in known:
            key = f"{ticker}#{d.revision}"
            settlements.append({"settlement_id": key, "market": ticker, "yes_value_e4": d.yes_value_e4, "announced_at_ns": d.determined_at_ns, "paid_at_ns": paid.get(d.revision), "supersedes": last, "evidence_id": seen(d.evidence_id, "settlement")})
            last, latest[ticker] = key, d.yes_value_e4

    entries = [e.to_row() for e in ledger.entries]
    for e in entries:
        seen.cite(e["evidence_id"], "ledger_cause")
    mark = seen(f"{run_id}:valuation", "valuation", "账本 equity() 按传入深度给出的上下界")
    issues = list(ledger.certification_issues())
    if ledger.environment != "synthetic" and "synthetic" in {market_environment, *(s["entity"][0] for t in trace if t["type"] in ("gate", "guard") for s in t["submissions"])}:
        issues.append("合成行情：只用于验证，不代表任何真实行情、成交或收益")  # 页面横幅按账户环境给出，看不出行情是合成的
    total, held = sum(ledger.cash_totals().values()), ledger.balance("cash_reserved")
    low, high = ledger.equity(quotes)
    return seen.section(
        "account", ledger.environment, run_id, [*_incidents(ledger, seen), *(_oms_alerts(oms.alerts(only_open=False), seen) if oms else ())],
        lot_method="fifo", scenario=scenario, certification_issues=issues, entries=entries, orders=orders, fills=fills, settlements=settlements,
        scenario_results=[{"scenario": s, "grade": _grade(g), "net_e6": net, "evidence_id": seen(f"manifest:{ref}", "run_manifest", f"情景 {s} 的运行清单", ref)} for s, g, net, ref in scenario_results],
        positions=_positions(ledger, quotes, latest, end_ns, mark),
        equity=[{"at_ns": end_ns, "cash_available_e6": total - held, "cash_reserved_e6": held, "equity_low_e6": low, "equity_high_e6": high, "evidence_id": mark}],
    )  # fmt: skip


def _ended(o, r) -> tuple[str | None, str | None]:
    """账本已记终态的订单，原因以账本当前采用的为准，不用曾经的疑问或对方尚未采纳的说法。从未发出或认定未下成的，账本只记 rejected，另给本方原因。"""
    if o.state in ("NOT_SENT", "NOT_PLACED"):
        return o.reason, "order_management"
    if o.ledger_reason == "filled":
        return None, None
    return o.ledger_reason, "venue_report" if r and r.closed_reason == o.ledger_reason else "order_management"


def _closure(o, seen) -> dict | None:
    """账本采用的终态与依据，以及对方给过的各种说法。没有订单管理或账本尚未记终态时为空。"""
    if not o or not o.ledger_reason:
        return None
    said = [{"filled_e2": n, "reason": why, "evidence_id": seen.cite(ref, "venue_report")} for n, why, ref in o.claims]
    return {"reason": o.ledger_reason, "filled_e2": o.ledger_closed_e2, "evidence_id": seen.cite(o.ledger_evidence_id, "ledger_cause"), "claims": said}


def _grade(grade) -> str:
    return "unusable" if grade.name == "UNUSABLE" else grade.name


def _quote(q, seen, books) -> dict | None:
    """缺一侧、交叉或锁定都没有可用的中价，不作归因基准。同一份盘口证据只能有一种报价。"""
    if not q or q["yes_bid_e4"] is None or q["yes_ask_e4"] is None or q["yes_bid_e4"] >= q["yes_ask_e4"]:
        return None
    prices = q["yes_bid_e4"], q["yes_ask_e4"]
    if books.setdefault(q["evidence_id"], prices) != prices:
        raise ValueError(f"盘口证据 {q['evidence_id']} 有两种报价: {books[q['evidence_id']]} / {prices}")
    return {k: q[k] for k in ("yes_bid_e4", "yes_ask_e4", "at_ns")} | {"evidence_id": seen(q["evidence_id"], "book")}


def _fills(ledger, records, trace, seen) -> list[dict]:
    """以账本已入账的成交为准，回放中同编号的回报须逐字段相同；公开价位取自撮合记录的对应一档。"""
    booked, out = ledger.accepted_fills(), []
    for name, rows in _fill_reports(trace).items():
        for f, take in zip(rows, records[name].result.takes, strict=True):
            if f["fill_id"] not in booked:
                continue  # 账本没有接受的成交不冒充已入账，由账本的认证条件说明
            own, p = booked[f["fill_id"]]
            if asdict(own) != f or (p.fill_id, p.intent_id, p.ticker, p.closed_e2 + p.opened_e2) != (own.fill_id, own.intent_id, own.ticker, own.count_e2):
                raise ValueError(f"成交 {own.fill_id} 在账本与回放中的内容不同")
            out.append({
                "fill_id": f["fill_id"], "order_id": name, "market": f["ticker"], "side": f["outcome_side"], "qty_e2": f["count_e2"], "yes_price_e4": f["yes_price_e4"], "level_yes_price_e4": take.level_price_e4,
                "trade_fee_e6": p.trade_fee_e6, "rounding_e6": p.rounding_e6, "rebate_e6": p.rebate_e6, "at_ns": f["exec_at_ns"], "evidence_id": seen(f["evidence_id"], "book"),
            })  # fmt: skip
    if missing := booked.keys() - {f["fill_id"] for f in out}:
        raise ValueError(f"账本中的成交不在回放记录里: {sorted(missing)}")
    return out


def _fill_reports(trace) -> dict[str, list[dict]]:
    """委托 → 成交回报，按交易所序号排列。回报可能乱序或重复送达，不能按送达次序对应各档。"""
    found: dict[str, dict] = {}
    for t in trace:
        if t["type"] == "report" and t["report"]["kind"] == "fill":
            f = t["report"]["body"]
            if found.setdefault(f["intent_id"], {}).setdefault(f["fill_id"], f) != f:
                raise ValueError(f"成交 {f['fill_id']} 有两份不同的内容")
    return {k: sorted(v.values(), key=lambda f: (f["exec_at_ns"], f["exec_seq"])) for k, v in found.items()}


def _order_body(i) -> dict:
    return {"environment": i.environment, "intent_id": i.intent_id, "ticker": i.market.ticker, "side": i.outcome_side, "limit_yes_e4": i.limit_yes_e4, "count_e2": i.count_e2, "tif": i.tif, "decided_at_ns": i.decided_at_ns}


class _Requests:
    """逐条登记送出、到达与回报。

    行情环境是实体的首项，账户环境写在请求内容里，两者可以不同，各自在全程只有一种，分别核对。
    """

    def __init__(self, market_environment: str | None, account_environment: str | None):
        self.market, self.account = market_environment, account_environment
        self.sent: dict[str, tuple] = {}  # 请求编号 → (实体, 内容)
        self.orders: dict[str, str] = {}  # 委托 → 请求编号
        self.arrived: dict[str, tuple] = {}  # 委托 → (内容, 首次到达时刻)
        self.cancels: list[tuple] = []  # 撤单每次到达: (请求编号, 时刻, 委托此前是否已到达)
        self.in_flight = Counter()  # 请求编号 → 已送出、尚未到达的份数
        self.unanswered: list[tuple] = []  # 还没有答复的到达，同上；委托只列首次之后的，它们只会得到“重复”
        self.last_arrival_ns = None
        self.reports: dict[str, dict] = {}
        self.closed: dict[str, tuple] = {}  # 委托 → (终态, 时刻)

    def send(self, submission, source: str) -> None:
        """编号绑定实体与完整内容：相同的是重发，不同的拒绝，不让后一份覆盖前一份。撤单的目标须是此前已送出的委托，是否已到达不论。"""
        name, entity, body = submission["request_id"], submission["entity"], submission["body"]
        keys = set(body) if isinstance(body, dict) else set()
        order = {"environment", "intent_id", "market", "outcome_side"} <= keys
        if not order and keys != {"environment", "intent_id", "evidence_id"}:
            raise ValueError(f"请求 {name} 既不是委托也不是撤单")
        if order and source == "guard":
            raise ValueError("账户自行核对只能撤单，记录里却有新单")
        if self.sent.setdefault(name, (entity, body)) != (entity, body):
            raise ValueError(f"请求 {name} 有两份不同的内容")
        target, (market, ticker) = body["intent_id"], entity
        if order and self.orders.setdefault(target, name) != name:
            raise ValueError(f"委托 {target} 用了两个请求编号")
        if target not in self.orders:
            raise ValueError(f"撤单 {name} 的委托 {target} 从未送出")
        self.market, self.account = self.market or market, self.account or body["environment"]
        if market != self.market:
            raise ValueError(f"请求 {name} 的市场或环境不符：行情环境 {market}，本次运行为 {self.market}")
        if body["environment"] != self.account:
            raise ValueError(f"请求 {name} 的市场或环境不符：账户环境 {body['environment']}，本账户为 {self.account}")
        if ticker != self.sent[self.orders[target]][1]["market"]["ticker"]:
            raise ValueError(f"请求 {name} 的市场或环境不符：{ticker} 不是委托 {target} 的市场")
        self.in_flight[name] += 1

    def arrive(self, t) -> None:
        name = t["request_id"]
        if name not in self.sent:
            raise ValueError(f"到达的请求 {name} 没有送出记录")
        entity, body = self.sent[name]
        if t["entity"] != entity:
            raise ValueError(f"请求 {name} 到达与送出的市场或环境不同")
        if not self.in_flight[name]:
            raise ValueError(f"请求 {name} 的到达次数多于送出次数")
        if self.last_arrival_ns is not None and t["at_ns"] < self.last_arrival_ns:
            raise ValueError(f"到达记录的时刻倒退，分不清哪次在先: {t['at_ns']} < {self.last_arrival_ns}")
        self.in_flight[name] -= 1
        self.last_arrival_ns = t["at_ns"]
        arrival, order = (name, t["at_ns"], body["intent_id"] in self.arrived), "outcome_side" in body
        if order and not arrival[2]:
            self.arrived[body["intent_id"]] = body, t["at_ns"]  # 交易所只受理首次到达的
            return
        self.unanswered.append(arrival)
        if not order:
            self.cancels.append(arrival)

    def report(self, r) -> None:
        """拒撤回报用撤单的编号，其余都用原委托的编号，撤成的终态也是。"""
        ref, name, kind, body, at = (r[k] for k in ("report_id", "request_id", "kind", "body", "occurred_at_ns"))
        if (known := self.reports.setdefault(ref, r)) is not r:
            if known != r:
                raise ValueError(f"回报 {ref} 有两份不同的内容")
            return
        entity, asked = self.sent.get(name, (None, {}))
        if not asked or asked["intent_id"] != body["intent_id"] or ("outcome_side" in asked) == (kind == "cancel_rejected"):
            raise ValueError(f"回报 {ref} 的委托与它答复的请求不同")
        if r["entity"] != entity or body.get("environment", self.account) != self.account or body.get("ticker", entity[1]) != entity[1]:
            raise ValueError(f"回报 {ref} 与请求 {name} 的市场或环境不同")
        if kind in ("cancel_rejected", "duplicate"):
            arrival = name, at, body["cause"] != "unknown_order"  # 委托此前没到才会答不认识，到过则是已了结或重复
            if arrival not in self.unanswered or kind == "duplicate" and body["cause"]:  # 内容不同的重复在送出时已拒绝
                raise ValueError(f"回报 {ref} 没有对应的到达")
            self.unanswered.remove(arrival)
        elif kind in ("accepted", "rested", "rejected", "fill") and at != self.arrived.get(body["intent_id"], (None, at))[1]:
            raise ValueError(f"回报 {ref} 没有对应的到达：{kind} 只在委托首次到达时产生")
        if kind in ("closed", "rejected") and self.closed.setdefault(body["intent_id"], (body, at)) != (body, at):
            raise ValueError(f"{body['intent_id']} 有两份不同的终态")


def _records(records, trace, market_environment=None, account_environment=None) -> dict:
    """撮合记录与回放记录双向核对：到达的委托、成交与终态须一一对应，多一项、少一项或内容不同都拒绝。

    请求按 request_id 区分委托与撤单。没有到达记录的委托才是真正未到达。撮合记录的 `cause` 不在回报里，输出时注明来源；
    写明由撤单终结的，须有那一刻到达的撤单。没有拒撤回报的撤单可能仍在途，不拒绝。没有给出环境的，只核对全程一致。
    """
    out = {}
    for r in records:
        if out.setdefault(r.intent.intent_id, r) != r:
            raise ValueError(f"{r.intent.intent_id} 有两份不同的撮合记录")
    seen = _Requests(market_environment, account_environment or next((r.intent.environment for r in out.values()), None))
    for t in trace:
        if t["type"] in ("gate", "guard"):  # guard 是账户自行撤单，只含撤单请求；有它不等于停机
            for s in t["submissions"]:
                seen.send(s, t["type"])
        elif t["type"] == "arrival":
            seen.arrive(t)
        elif t["type"] == "report":
            seen.report(t["report"])
    arrived, closed = seen.arrived, seen.closed
    if out.keys() != arrived.keys():
        raise ValueError(f"撮合记录与到达记录不对应: 只有到达 {sorted(arrived.keys() - out.keys())}，只有撮合记录 {sorted(out.keys() - arrived.keys())}")
    fills = _fill_reports(trace)
    if stray := (fills.keys() | closed.keys()) - out.keys():
        raise ValueError(f"未到达的委托却有回报: {sorted(stray)}")
    for name, r in out.items():
        b, at = arrived[name]
        body = {k: b[k] for k in ("environment", "intent_id", "limit_yes_e4", "count_e2", "tif", "decided_at_ns")} | {"ticker": b["market"]["ticker"], "side": b["outcome_side"]}
        if (body, at) != (_order_body(r.intent), r.arrived_at_ns):
            raise ValueError(f"{name} 的撮合记录与回放记录不是同一份委托")
        if [(f["yes_price_e4"], f["count_e2"]) for f in fills.get(name, [])] != [(x.yes_price_e4, x.count_e2) for x in r.result.takes]:
            raise ValueError(f"{name} 的成交回报与撮合记录不符")
        if any((f["exec_at_ns"], f["evidence_id"]) != (r.arrived_at_ns, r.book_evidence_id) for f in fills.get(name, [])):  # 只有到达即成交
            raise ValueError(f"{name} 的成交时刻或盘口证据与撮合记录不同")
        end, at = closed.get(name, (None, None))
        if (end and (end["reason"], end["filled_count_e2"], at)) != (r.closed_reason and (r.closed_reason, r.filled_e2, r.closed_at_ns)):
            raise ValueError(f"{name} 的终态回报与撮合记录不符")
        if r.closed_reason == "cancelled" and r.cause == "user" and not any(at == r.closed_at_ns and seen.sent[c][1]["intent_id"] == name for c, at, _ in seen.cancels):
            raise ValueError(f"{name} 由撤单终结，却没有在终结时到达的撤单")
    return out


def _state(record, view, booked: int) -> str:
    """没有订单管理时，以账本已确认的为准，不拿交易所一侧的记录冒充本方已知。"""
    if view is None:
        return "rejected"
    if view.final_e2 is None:
        if record.closed_reason:
            return "unknown"  # 交易所已终结，终态回报没有入账
        return "cancel_pending" if view.cancel_requested else "partially_filled" if booked else "open"
    if view.final_e2 > booked:
        return "closing"
    return "rejected" if record.closed_reason == "rejected" else "filled" if booked >= view.approved_e2 else "canceled"


def _positions(ledger, quotes, latest, end_ns, mark) -> list[dict]:
    costs, base, out = ledger.max_loss(), ledger.equity({}), []
    for ticker, qty in ledger.positions().items():
        if ticker in latest:  # 已公布未到账，与账本权益的算法相同
            value = abs(qty) * (latest[ticker] if qty > 0 else 10_000 - latest[ticker])
            low = high = value // ledger.precision * ledger.precision
        else:  # 只给这一个市场报价，权益的变化就是它的可清算价值；费用由账本算，不在此另算
            own = ledger.equity({ticker: quotes[ticker]} if ticker in quotes else {})
            low, high = own[0] - base[0], own[1] - base[1] + abs(qty) * 10_000
        out.append({"market": ticker, "side": "yes" if qty > 0 else "no", "qty_e2": abs(qty), "cost_e6": costs[ticker], "value_low_e6": max(0, low), "value_high_e6": max(0, high), "at_ns": end_ns, "evidence_id": mark})
    return out


def _incidents(ledger, seen) -> list[dict]:
    """账本隔离的事实没有入账，本页数字不含它。复核不改变这一点，所以不写恢复。"""
    return [{
        "kind": "ledger_incident", "order_id": None, "severity": "serious", "markets": [], "start_ns": x.at_ns, "end_ns": None, "effect": f"{x.code}：{x.detail or x.incident_id}；未采信、未入账，损益不可认证",
        "recovery_evidence_id": None, "evidence_id": seen(f"incident:{x.incident_id}", "ledger_incident"),
    } for x in ledger.incidents()]  # fmt: skip


def _oms_alerts(alerts, seen) -> list[dict]:
    out = []
    for key, a in alerts.items():
        known = a["kind"] in ALERT_KINDS  # 未登记的种类照样列出，名称写进说明，不拒收也不漏显
        effect = "禁止新单" if a["effect"] == "no_new_orders" else a["effect"]
        about = [None if known else f"种类 {a['kind']}", f"订单 {a['intent_id']}" if a["intent_id"] else None, a["detail"], a["reviewer"] and f"复核 {a['reviewer']}：{a['note']}"]
        recovery = a["recovery_evidence_id"]
        out.append({
            "kind": a["kind"] if known else "oms_other", "order_id": a["intent_id"], "severity": OMS_SEVERITY.get(a["kind"], "critical"), "markets": [a["market"]] if a["market"] else [], "start_ns": a["opened_at_ns"], "end_ns": a["closed_at_ns"],
            "effect": "；".join([effect, *filter(None, about)]), "recovery_evidence_id": recovery and seen.cite(recovery, "oms_event"), "evidence_id": seen(f"oms:alert:{key}", "oms_alert", a["evidence_id"]),
        })  # fmt: skip
    return out


# ---- 回放 ----


def replay_section(result, records, intervals, *, run_id: str, ties=None, rerun=None, excluded=(), alerts=()) -> dict:
    """result 为回放结果，intervals 为 `kqr.sim.evidence.Interval`，ties 为两种同刻规则的比较，rerun 为同一清单的第二次运行。

    没有传入的检查写“未运行”。区间截到决策时段内。excluded 为 (市场, 原因)。
    """
    seen, m = _Evidence(), result.manifest
    if (_lines_sha256([m]), _lines_sha256(result.trace)) != (result.manifest_sha256, result.trace_sha256):
        raise ValueError("运行清单或回放记录与其摘要不符")
    records = _records(records, result.trace, m["environment"])
    if ties is not None and result.manifest_sha256 not in {r.manifest_sha256 for r in ties.results.values()}:
        raise ValueError("同刻次序比较不是针对这次运行的")
    trace = seen("trace", "replay_trace", "trace.jsonl", result.trace_sha256)
    manifest = seen("manifest", "run_manifest", "manifest.json", result.manifest_sha256)
    start, end = m["start_ns"], m["end_ns"]
    fill_model = {k: v for k, v in m["venue"]["config"].items() if k in ("depth_ppm", "participation_ppm", "adverse_ticks", "delay_multiplier")}
    spans = []
    for x in sorted(intervals, key=lambda x: (x.market, x.start_ns)):
        a, b = max(start, x.start_ns), min(end, x.end_ns)
        if a < b:
            broken = x.book != "none" and not x.book_valid
            ref = seen(f"interval:{x.market}:{x.start_ns}", "evidence_interval", "达不到 C 级的原因：" + ("、".join(x.reasons) or "无"))
            spans.append({"market": x.market, "start_ns": a, "end_ns": b, "grade": _grade(x.grade), "state": "gap" if broken else "valid", "evidence_id": ref})

    def check(name, ok, detail, ref=trace):
        return {"name": name, "status": "not_run" if ok is None else "pass" if ok else "fail", "detail": detail, "evidence_id": ref}

    errors = result.stats.get("strategy_errors", 0)
    same = None if rerun is None else (rerun.manifest_sha256, rerun.trace_sha256) == (result.manifest_sha256, result.trace_sha256)
    tied = None if ties is None else ties.identical
    checks = [
        check("相同清单逐字节可复现", same, "没有第二次运行" if same is None else "清单与记录的摘要相同" if same else "第二次运行的清单或记录摘要不同", manifest),
        check("同刻次序不影响结论", tied, "没有另跑反向次序" if tied is None else "两种次序的意图与回报相同" if tied else "两种次序结论不同，只能报告区间"),
        check("策略无异常", not errors, f"{errors} 次决策因策略异常按放弃处理"),
    ]
    return seen.section(
        "replay", m["environment"], run_id, alerts, spans=spans, funnel=_funnel(result.trace, records, trace), checks=checks,
        excluded=[{"market": t, "reason": why, "evidence_id": manifest} for t, why in excluded],
        manifest={
            "manifest_sha256": result.manifest_sha256, "code_version": m["code_version"], "seed": m["seed"], "same_time_order": m["tie_policy"], "latency": json.dumps(m["latency"], sort_keys=True),
            "depth_haircut": json.dumps(fill_model, sort_keys=True), "start_ns": start, "end_ns": end, "evidence_id": manifest,
        },
    )  # fmt: skip


def _lines_sha256(rows) -> str:
    """与回放写文件的格式相同，因此摘要也能对上落盘的 manifest.json 与 trace.jsonl。"""
    return sha256("".join(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n" for r in rows))


def _funnel(trace, records, ref) -> list[dict]:
    """从决策到成交的计数。撤单请求不算意图。"""
    n, counted = Counter(), set()
    for t in trace:
        if t["type"] == "decision":
            asked = {i["intent_id"]: i["count_e2"] for i in t["intents"] if "outcome_side" in i}
            n["decision", None, None] += 1
            n["abstained", t["reason"], None] += not t["intents"]
            n["intent", None, None] += len(asked)
        elif t["type"] == "gate":
            for s in t["submissions"]:
                if (name := s["body"]["intent_id"]) in asked and "outcome_side" in s["body"] and s["request_id"] not in counted:
                    counted.add(s["request_id"])  # 重发只算一次
                    n["approved", None, None] += 1
                    n["reduced", None, None] += s["body"]["count_e2"] < asked[name]
                    n[_outcome(records.get(name))] += 1
            for name, why in t["rejections"]:
                n["rejected", why, None] += name in asked
    order = ("decision", "abstained", "intent", "approved", "reduced", "rejected", "filled", "partially_filled", "unfilled")
    rows = sorted((k for k, v in n.items() if v), key=lambda k: (order.index(k[0]), k[1] or "", k[2] or ""))
    return [{"stage": stage, "reason": why, "reason_source": source, "count": n[stage, why, source], "evidence_id": ref} for stage, why, source in rows]


def _outcome(record) -> tuple[str, str | None, str | None]:
    if record is None:
        return "unfilled", "not_arrived", None
    if record.filled_e2 == record.intent.count_e2:
        return "filled", None, None
    stage = "partially_filled" if record.filled_e2 else "unfilled"
    return (stage, record.cause, "venue_record") if record.cause else (stage, record.closed_reason, "venue_report") if record.closed_reason else (stage, "still_open", None)


# ---- 模型 ----


def model_section(evaluations, *, environment: str, run_id: str, alerts=()) -> dict:
    """evaluations 为 `evaluation()` 与 `blind()` 的结果。"""
    seen, rows = _Evidence(), []
    for i, x in enumerate(evaluations, 1):
        ref = seen(f"evaluation:{i}", "evaluation", f"{x['model']} {x['version']} {x['series']} {x['split']}", x["sha256"])
        rows.append({k: _cite(v, ref) for k, v in x.items() if k != "sha256"} | {"evidence_id": ref})
    return seen.section("model", environment, run_id, alerts, evaluations=rows)


def _cite(v, ref):
    """子表沿用所属评估的证据。"""
    if isinstance(v, list):
        return [x if "reason" in x else x | {"evidence_id": ref} for x in v]
    return v | {"evidence_id": ref} if isinstance(v, dict) else v


def _number(v: float) -> str | None:
    return f"{v:.12f}" if math.isfinite(v) else None


def _unit(v: float) -> str:
    """Brier 必在 0 与 1 之间，t 法界限可能越出，截回不改变含义。"""
    return _number(min(1.0, max(0.0, v)))


def evaluation(report, *, model: str, version: str, series: str, role: str, split: str, start_ns: int, end_ns: int, attempts: int, alpha: str, sha256: str | None = None, baseline: str | None = None, comparison=None) -> dict:
    """report 为 `ForecastReport`；attempts 取登记库的 attempts()，区间实际校正的次数由 report 自带；sha256 为来源文件的摘要。"""
    if split == "blind":
        raise ValueError("盲测数字封存，只能用 blind() 给出结论")
    if (baseline is None) != (comparison is None):
        raise ValueError("与基准比较须同时给出基准名与结果")
    b = report.brier
    diff = comparison and comparison.brier_diff
    if diff and diff.attempts != b.attempts:
        raise ValueError("分数与比较的校正次数不同")
    return {
        "model": model, "version": version, "series": series, "role": role, "split": split, "start_ns": start_ns, "end_ns": end_ns, "sha256": sha256,
        "n": report.n, "groups": report.groups, "brier": _unit(b.mean), "log_loss": _number(report.log_loss.mean), "brier_low": _unit(b.lower), "brier_high": _unit(b.upper), "alpha": alpha,
        "effective": _number(b.effective), "attempts": attempts, "corrected_for": b.attempts, "coverage": _unit(report.coverage), "skipped": [{"reason": k, "count": v} for k, v in sorted(report.skipped.items())],
        "exploratory": report.exploratory or bool(comparison and comparison.exploratory), "clipped": report.clipped, "verdict": None,
        "comparison": comparison and {"baseline": baseline, "n": comparison.n, "only_model": comparison.only_model, "only_baseline": comparison.only_baseline, "brier_diff": _number(diff.mean), "low": _number(diff.lower), "high": _number(diff.upper)},
        "strata": [{"name": k, "n": s.n, "groups": s.groups, "brier": _unit(s.brier), "log_loss": _number(s.log_loss)} for k, s in report.strata.items()],
        "reliability": [{"low": _unit(x.low), "high": _unit(x.high), "n": x.n, "mean_predicted": None if x.mean_predicted is None else _unit(x.mean_predicted), "observed": None if x.observed is None else _unit(x.observed)} for x in report.reliability],
    }  # fmt: skip


def blind(verdict, *, model: str, version: str, series: str, start_ns: int, end_ns: int, n: int, groups: int, exploratory: bool = False, sha256: str | None = None) -> dict:
    """verdict 为登记库 `blind()` 的返回值。只取结论与校正次数，不接收任何分数。"""
    nothing = dict.fromkeys(("brier", "log_loss", "brier_low", "brier_high", "alpha", "effective", "coverage", "clipped", "comparison"))
    return nothing | {
        "model": model, "version": version, "series": series, "role": "candidate", "split": "blind", "start_ns": start_ns, "end_ns": end_ns, "sha256": sha256, "n": n, "groups": groups,
        "attempts": verdict.attempts, "corrected_for": verdict.attempts, "skipped": [], "exploratory": exploratory, "verdict": verdict.outcome, "strata": [], "reliability": [],
    }  # fmt: skip
