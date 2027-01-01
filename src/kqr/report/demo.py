"""四页的合成输入。数值为凑齐各种情形而造，不是任何市场的记录，也不代表策略表现。"""

import json

from kqr.core.canonical import digest, sha256
from kqr.report.inputs import VERSION
from kqr.standard.quality import quality_report

S, T0 = 10**9, 1_893_456_000 * 10**9  # 2030-01-01T00:00:00Z
BTC, RAIN = [f"SYN-BTC15M-{i}" for i in range(1, 5)], ["SYN-HIGH-B70", "SYN-HIGH-B72"]


def _evidence(*rows) -> list[dict]:
    return [{"evidence_id": i, "kind": kind, "ref": f"synthetic:{i}", "sha256": sha256(i)} for i, kind in rows]


def _common(section: str) -> dict:
    return {"schema_version": VERSION, "converted_from": None, "source": None, "section": section, "environment": "synthetic", "run_id": f"synthetic-{section}-1"}


def quality() -> dict:
    """真正经过 quality_report 的合成录制：一次断线、一次断号、一次快照不一致，另有一个从未订阅的市场。"""
    rows, seq = [], {}
    markets = [*BTC[:2], *RAIN]

    def add(t, kind, conn, **kw):
        rows.append({"kind": kind, "source": "kalshi_ws", "environment": "synthetic", "connection_instance_id": conn, "received_at_ns": T0 + t * S, "ingest_seq": len(rows), "raw_ref": f"synthetic:{len(rows)}", **kw})

    def frame(t, conn, msg):
        raw = json.dumps(msg)
        add(t, "ws_frame", conn, raw=raw, raw_sha256=sha256(raw))

    def push(t, conn, kind, msg, skip=0):
        seq[conn] = seq.get(conn, 0) + 1 + skip
        frame(t, conn, {"type": kind, "sid": 1, "seq": seq[conn], "msg": msg})

    def snapshot(t, conn, m, size="10.00"):
        push(t, conn, "orderbook_snapshot", {"market_ticker": m, "market_id": m, "yes_dollars_fp": [["0.4000", size]], "no_dollars_fp": [["0.5500", "5.00"]]})

    def connect(t, conn):
        add(t, "ws_open", conn, subscription={"market_tickers": markets}, subscription_id="synthetic")
        frame(t, conn, {"type": "subscribed", "msg": {"channel": "orderbook_delta", "sid": 1}})
        for i, m in enumerate(markets):
            snapshot(t + 1 + i, conn, m)

    def beat(start, stop, conn):
        for t in range(start, stop, 60):
            m = markets[t // 60 % len(markets)]
            push(t, conn, "orderbook_delta", {"market_ticker": m, "market_id": m, "price_dollars": "0.3900", "delta_fp": "1.00", "side": "yes", "ts_ms": (T0 // S + t) * 1000})

    connect(0, "synthetic-1")
    beat(60, 1500, "synthetic-1")
    add(1500, "ws_closed", "synthetic-1", reason="synthetic")
    connect(1530, "synthetic-2")
    beat(1560, 2700, "synthetic-2")
    push(2701, "synthetic-2", "orderbook_delta", {"market_ticker": RAIN[0], "market_id": RAIN[0], "price_dollars": "0.3900", "delta_fp": "1.00", "side": "yes", "ts_ms": (T0 // S + 2701) * 1000}, skip=1)
    connect(2715, "synthetic-3")
    beat(2760, 3600, "synthetic-3")
    push(3599, "synthetic-3", "orderbook_delta", {"market_ticker": RAIN[1], "market_id": RAIN[1], "price_dollars": "0.3900", "delta_fp": "1.00", "side": "yes", "ts_ms": (T0 // S + 3599) * 1000})
    at = lambda a, b: [[T0 + a * S, T0 + b * S]]  # noqa: E731
    plan = {"start_ns": T0, "end_ns": T0 + 3600 * S, "markets": {BTC[0]: at(0, 900), BTC[1]: at(900, 1800), BTC[2]: at(1800, 2700), RAIN[0]: at(0, 3600), RAIN[1]: at(0, 3600)}, "maintenance": []}
    out = {
        "segments": [{"name": "synthetic", "sha256": sha256("synthetic"), "rows": len(rows)}], "evidence_sha256": sha256("synthetic"), "damaged": [], "tables_sha256": {},
        "counts": {"definitions": 5, "trades": 0, "trade_evidence": 0, "trade_conflicts": 0, "batches": 0}, "rejected_records": [], "external": {"configured": False}, "catalog_runs": {},
        "quality": quality_report(rows, plan),
    }  # fmt: skip
    return {**out, "build_sha256": digest(out)}


def replay() -> dict:
    end = T0 + 3600 * S
    ev = _evidence(("RUN", "run_manifest"), ("BOOK-1", "quality_interval"), ("BOOK-2", "quality_interval"), ("CANDLE", "candle"), ("LOG", "event_log"), ("RERUN", "run_manifest"), ("RULE-OLD", "rule_template"), ("RULE-NEW", "rule_template"))
    span = lambda m, a, b, g, s, x: {"market": m, "start_ns": T0 + a * S, "end_ns": T0 + b * S, "grade": g, "state": s, "evidence_id": x}  # noqa: E731
    step = lambda stage, n, reason=None: {"stage": stage, "reason": reason, "reason_source": "venue_report" if reason and stage in ("partially_filled", "unfilled") else None, "count": n, "evidence_id": "LOG"}  # noqa: E731
    return {
        **_common("replay"), "evidence": ev,
        "alerts": [{"kind": "rule_change", "order_id": None, "severity": "serious", "markets": [RAIN[1]], "start_ns": T0 + 1200 * S, "end_ns": T0 + 2400 * S, "effect": "规则指纹变化，映射审批前停止供策略使用", "recovery_evidence_id": "RULE-NEW", "evidence_id": "RULE-OLD"}],
        "manifest": {"manifest_sha256": sha256("run"), "code_version": "synthetic", "seed": 7, "same_time_order": "adverse_first", "latency": "计算 50 ms，发单 100 ms，回报 100 ms", "depth_haircut": "0.5", "start_ns": T0, "end_ns": end, "evidence_id": "RUN"},
        "spans": [
            span(BTC[0], 0, 900, "C", "valid", "BOOK-1"), span(BTC[1], 900, 1500, "C", "valid", "BOOK-1"), span(BTC[1], 1500, 1530, "C", "gap", "BOOK-1"), span(BTC[1], 1530, 1532, "C", "resync", "BOOK-1"),
            span(BTC[1], 1532, 1800, "C", "valid", "BOOK-2"), span(RAIN[0], 0, 2700, "B", "valid", "BOOK-2"), span(RAIN[0], 2700, 3600, "A", "valid", "CANDLE"),
        ],
        "funnel": [step("decision", 60), step("abstained", 48, "净优势不足"), step("abstained", 4, "stale"), step("intent", 8), step("approved", 6), step("rejected", 1, "超出单市场限额"), step("reduced", 1, "现金不足"), step("filled", 4), step("partially_filled", 1, "ioc_remainder"), step("unfilled", 1, "fok_unfilled"), step("unfilled", 1, "book_invalid")],
        "checks": [
            {"name": "相同清单重跑，账本逐字节相同", "status": "pass", "detail": "两次摘要相同", "evidence_id": "RERUN"},
            {"name": "改动未来数据，历史意图不变", "status": "pass", "detail": "意图摘要相同", "evidence_id": "RERUN"},
            {"name": "同刻反向排序", "status": "not_run", "detail": "本次没有跨源同刻事件", "evidence_id": "RUN"},
        ],
        "excluded": [{"market": BTC[3], "reason": "运行前冻结的排除规则：未取得合约定义", "evidence_id": "RUN"}],
    }  # fmt: skip


def model() -> dict:
    ev = _evidence(("EVAL-MID", "evaluation"), ("EVAL-RW", "evaluation"), ("EVAL-TEMP", "evaluation"))

    def row(name, series, role, x, brier, low, high, loss, attempts, strata, bins):
        return {
            "model": name, "version": "0.1-synthetic", "series": series, "role": role, "split": "test", "start_ns": T0, "end_ns": T0 + 86400 * S, "n": 400, "groups": 40, "brier": brier, "log_loss": loss,
            "brier_low": low, "brier_high": high, "alpha": "0.05", "effective": "33.5", "attempts": attempts, "corrected_for": attempts, "coverage": "0.8", "skipped": [{"reason": "abstained:stale", "count": 90}, {"reason": "abnormal_settlement", "count": 10}], "exploratory": series == "SYN-HIGH", "clipped": 0, "verdict": None,
            "comparison": None if role == "baseline" else {"baseline": "market_mid", "n": 380, "only_model": 20, "only_baseline": 5, "brier_diff": "0.004", "low": "-0.006", "high": "0.013", "evidence_id": x}, "evidence_id": x,
            "strata": [{"name": k, "n": n, "groups": g, "brier": b, "log_loss": ll, "evidence_id": x} for k, n, g, b, ll in strata],
            "reliability": [{"low": f"{i / 5:.1f}", "high": f"{(i + 1) / 5:.1f}", "n": n, "mean_predicted": p, "observed": o, "evidence_id": x} for i, (n, p, o) in enumerate(bins)],
        }  # fmt: skip

    def blind(name, series, x):
        empty = dict.fromkeys(("brier", "log_loss", "brier_low", "brier_high", "alpha", "effective", "coverage", "clipped", "comparison"))
        return row(name, series, "candidate", x, None, None, None, None, 3, [], []) | empty | {"split": "blind", "skipped": [], "verdict": "insufficient_evidence", "n": 0, "groups": 0}

    near = [("剩余 0–5 分钟", 200, 40, "0.102", "0.341"), ("剩余 5–15 分钟", 200, 40, "0.226", "0.643")]
    return {**_common("model"), "evidence": ev, "alerts": [], "evaluations": [
        row("market_mid", "SYN-BTC15M", "baseline", "EVAL-MID", "0.160", "0.141", "0.181", "0.483", 1, near, [(100, "0.09", "0.08"), (70, "0.31", "0.33"), (60, "0.50", "0.52"), (70, "0.69", "0.66"), (100, "0.91", "0.93")]),
        row("random_walk", "SYN-BTC15M", "candidate", "EVAL-RW", "0.164", "0.143", "0.186", "0.492", 3, near, [(120, "0.07", "0.12"), (60, "0.30", "0.36"), (40, "0.50", "0.50"), (60, "0.71", "0.63"), (120, "0.93", "0.88")]),
        row("residual_normal", "SYN-HIGH", "candidate", "EVAL-TEMP", "0.118", "0.091", "0.149", "0.377", 2, [("提前 12–24 小时", 400, 40, "0.118", "0.377")], [(240, "0.06", "0.05"), (80, "0.29", "0.26"), (50, "0.48", "0.56"), (30, "0.67", "0.70"), (0, None, None)]),
        blind("random_walk", "SYN-BTC15M", "EVAL-RW"),
    ]}  # fmt: skip


class Desk:
    """按 docs/replay-and-ledger.md 的记账规则造分录。只服务合成样例，不是账本实现。"""

    def __init__(self):
        self.entries, self.orders, self.fills, self.settlements, self.positions, self.equity, self.evidence = [], [], [], [], [], [], {}
        self.lots, self.results, self.rounded = {}, [], {}

    def seen(self, i, kind):
        self.evidence.setdefault(i, (i, kind))
        return i

    def entry(self, t, kind, cause, evidence, legs, reverses=None):
        rows = [{"account": a, "debit_e6": max(v, 0), "credit_e6": max(-v, 0)} for a, v in legs if v]
        self.entries.append({"entry_id": f"E{len(self.entries) + 1}", "cause_type": kind, "cause_id": cause, "evidence_id": evidence, "exchange_index": 2, "at_ns": T0 + t * S, "legs": rows, "reverses": reverses})
        return self.entries[-1]

    def deposit(self, t, amount):
        self.entry(t, "external_flow", "DEPOSIT", self.seen("FUND", "synthetic"), [("cash_available", amount), ("external_flow", -amount)])

    def order(self, i, market, side, qty, limit, t, decision, arrival, state="filled", reason=None, model=0, grade="C"):
        quote = lambda q, at, k: q and {"yes_bid_e4": q[0], "yes_ask_e4": q[1], "at_ns": at, "evidence_id": self.seen(f"{i}-{k}", "book_snapshot")}  # noqa: E731
        at = T0 + t * S
        self.orders.append({"order_id": i, "market": market, "side": side, "qty_e2": qty, "limit_yes_price_e4": limit, "state": state, "unfilled_reason": reason, "unfilled_reason_source": "venue_report" if reason else None, "closure": None, "unfilled_model_e2": model, "grade": grade, "maker_unmodeled": False, "decided_at_ns": at, "arrived_at_ns": at + S // 4, "decision_quote": quote(decision, at, "DECISION"), "arrival_quote": quote(arrival, at + S // 4, "ARRIVAL"), "evidence_id": self.seen(f"{i}-LOG", "order_event")})

    def fill(self, i, order, qty, price, level=None):
        o = next(o for o in self.orders if o["order_id"] == order)
        m, side, at = o["market"], o["side"], o["arrived_at_ns"]
        own = price if side == "yes" else 10_000 - price
        raw = -(-7 * qty * price * (10_000 - price) // 1_000_000)  # 0.07·C·P·(1−P) 向上取整到 _e6
        lots, left, basis, gain = self.lots.setdefault(m, []), qty, 0, 0
        while left and lots and lots[0][0] != side:
            q = min(left, lots[0][1])
            gain += (10_000 - own - lots[0][2]) * q
            basis += lots[0][2] * q
            lots[0][1] -= q
            left -= q
            if not lots[0][1]:
                lots.pop(0)
        change = (10_000 - own) * (qty - left) - own * left - raw
        rounding = change % 100  # 直接会员：现金变动向下对齐到 0.0001 美元
        self.rounded[order] = self.rounded.get(order, 0) + rounding
        rebate = min(self.rounded[order], raw + rounding) // 100 * 100  # 按订单累积，满一格返还，净费不为负
        self.rounded[order] -= rebate
        fee = raw + rounding - rebate
        if left:
            lots.append([side, left, own])
        self.fills.append({"fill_id": i, "order_id": order, "market": m, "side": side, "qty_e2": qty, "yes_price_e4": price, "level_yes_price_e4": level or price, "trade_fee_e6": raw, "rounding_e6": rounding, "rebate_e6": rebate, "at_ns": at, "evidence_id": self.seen(f"{order}-ARRIVAL", "book_snapshot")})
        self.entry((at - T0) // S, "fill", i, f"{order}-ARRIVAL", [("position_cost", own * left - basis), ("fees", fee), ("cash_available", change - rounding + rebate), ("realized_pnl", -gain)])

    def settle(self, market, t, value, revision=1):
        key, old = f"{market}#{revision}", f"{market}#{revision - 1}"
        self.settlements.append({"settlement_id": key, "market": market, "yes_value_e4": value, "announced_at_ns": T0 + t * S, "paid_at_ns": T0 + (t + 60) * S, "supersedes": old if revision > 1 else None, "evidence_id": self.seen(f"LABEL-{key}", "settlement")})
        if revision > 1:
            wrong = next(e for e in self.entries if e["cause_id"] == old)
            self.entry(t + 60, "correction", old, f"LABEL-{key}", [(x["account"], x["credit_e6"] - x["debit_e6"]) for x in wrong["legs"]], wrong["entry_id"])
            lots = self.paid
        else:
            lots = self.paid = self.lots.pop(market)
        basis = sum(q * own for _, q, own in lots)
        income = sum(q * (value if side == "yes" else 10_000 - value) for side, q, _ in lots)
        self.entry(t + 60, "settlement", key, f"LABEL-{key}", [("cash_available", income), ("position_cost", -basis), ("realized_pnl", basis - income)])

    def mark(self, t, low=0, high=0):
        """low、high 为持仓可清算价值的上下界。"""
        at = T0 + t * S
        cash = {a: sum(x["debit_e6"] - x["credit_e6"] for e in self.entries if e["at_ns"] <= at for x in e["legs"] if x["account"] == a) for a in ("cash_available", "cash_reserved")}
        total = sum(cash.values())
        self.equity.append({"at_ns": at, "cash_available_e6": cash["cash_available"], "cash_reserved_e6": cash["cash_reserved"], "equity_low_e6": total + low, "equity_high_e6": total + high, "evidence_id": self.seen(f"MARK-{t}", "valuation")})

    def section(self) -> dict:
        return {**_common("account"), "market_environment": "synthetic", "evidence": _evidence(*self.evidence.values()), "alerts": [], "lot_method": "fifo", "scenario": "base", "certification_issues": ["account_precision_unverified"], "scenario_results": self.results, "entries": self.entries, "orders": self.orders, "fills": self.fills, "settlements": self.settlements, "positions": self.positions, "equity": self.equity}


def account() -> dict:
    d = Desk()
    d.deposit(0, 100_000_000)
    d.mark(1)
    # 两档成交，部分未成交，持有到期
    d.order("O1", BTC[0], "yes", 400, 5500, 60, (5200, 5300), (5300, 5400), "canceled", "ioc_remainder", model=100)
    d.fill("F1", "O1", 200, 5400)
    d.fill("F2", "O1", 100, 5500)
    d.mark(120, 1_500_000, 1_620_000)
    d.settle(BTC[0], 900, 10_000)
    d.mark(1000)
    # 买 NO 后提前退出
    d.order("O2", BTC[1], "no", 500, 6000, 1010, (6100, 6300), (6050, 6250))
    d.fill("F3", "O2", 500, 6050)
    d.order("O3", BTC[1], "yes", 500, 5800, 1400, (5500, 5600), (5500, 5650))
    d.fill("F4", "O3", 500, 5650)
    d.mark(1450)
    # 到达时盘口缺一侧，没有基准；其后结算又被更正
    d.order("O4", RAIN[0], "yes", 200, 3000, 1500, (2700, 2900), None, grade="B")
    d.fill("F5", "O4", 200, 3000)
    d.settle(RAIN[0], 2400, 10_000)
    d.mark(2500)
    d.settle(RAIN[0], 2600, 0, revision=2)
    # 全拒、状态不明、未平仓
    d.order("O5", BTC[0], "yes", 1000, 5400, 70, (5200, 5300), (5300, 5400), "canceled", "fok_unfilled")
    d.order("O6", RAIN[1], "yes", 100, 4100, 2700, (3900, 4000), (3900, 4000), "unknown")
    d.order("O7", RAIN[1], "yes", 300, 4100, 2800, (3900, 4000), (3900, 4000))
    d.fill("F6", "O7", 300, 4000)
    d.positions.append({"market": RAIN[1], "side": "yes", "qty_e2": 300, "cost_e6": 1_200_000, "value_low_e6": 0, "value_high_e6": 3_000_000, "at_ns": T0 + 3600 * S, "evidence_id": d.seen("MARK-3600", "valuation")})
    d.mark(2801, 1_100_000, 1_170_000)
    d.mark(3600, 0, 3_000_000)
    for name, net in (("base", -629_400), ("latency_x2", -641_000), ("visible_size_half", -315_000), ("worse_one_tick", -649_600), ("joint", -662_000)):
        d.results.append({"scenario": name, "grade": "B", "net_e6": net, "evidence_id": d.seen(f"RUN-{name}", "run_manifest")})
    return d.section()
