"""损益归因。净损益只取自账本分录；归因从订单、成交与结算独立计算，差额列为残差，不摊进其他项。

到期与退出从决策时中价起算，点差、延迟、滑点因此各出现一次，合计恰为中价到成交价的距离，不会重复扣。
中价可能带半个最小单位，所以内部以半个 _e6（half）为单位，全程整数。
"""

from collections import deque

from kqr.report.inputs import GRADES, LIVE_STATES

PRICE_ITEMS = ("settlement", "early_exit", "spread", "latency", "slippage", "stress", "no_benchmark")
ITEMS = (*PRICE_ITEMS, "fees", "adjustment")
PNL_ACCOUNTS = ("realized_pnl", "adjustment", "fees")


def net_fee(fill: dict) -> int:
    return fill["trade_fee_e6"] + fill["rounding_e6"] - fill["rebate_e6"]


def _direction(side: str) -> int:
    return 1 if side == "yes" else -1


def _benchmark(order: dict) -> tuple[int, int, int] | None:
    """(两倍决策中价, 决策时对侧价, 到达时对侧价)。任一报价缺失即无基准，不用别的价格顶替。"""
    a, b = order["decision_quote"], order["arrival_quote"]
    if a is None or b is None:
        return None
    touch = "yes_ask_e4" if order["side"] == "yes" else "yes_bid_e4"
    return a["yes_bid_e4"] + a["yes_ask_e4"], a[touch], b[touch]


def _costs(d: int, qty: int, price: int, level: int, bench: tuple[int, int, int]) -> dict:
    """滑点量到公开价位为止；成交价比公开价位更差的部分来自压力情景，单列，不算真实滑点。"""
    mid2, t0, t1 = bench
    return {"spread": -d * (2 * t0 - mid2) * qty, "latency": -2 * d * (t1 - t0) * qty, "slippage": -2 * d * (level - t1) * qty, "stress": -2 * d * (price - level) * qty}


def _balance(entries, account: str) -> int:
    """借方为正。"""
    return sum(leg["debit_e6"] - leg["credit_e6"] for e in entries for leg in e["legs"] if leg["account"] == account)


class _Lots:
    def __init__(self, orders: dict):
        self.orders, self.open, self.settled, self.pieces, self.problems = orders, {}, set(), [], []

    def _piece(self, kind, market, qty, amounts, fills, settlement_id=None):
        self.pieces.append({"kind": kind, "market": market, "qty_e2": qty, "fill_ids": fills, "settlement_id": settlement_id, "half": {k: v for k, v in amounts.items() if v}})

    def fill(self, f: dict) -> None:
        if f["market"] in self.settled:
            self.problems.append(("late_fill", f["fill_id"], "结算入账之后才出现成交"))
        d, left, bench, lots = _direction(f["side"]), f["qty_e2"], _benchmark(self.orders[f["order_id"]]), self.open.setdefault(f["market"], deque())
        while left and lots and lots[0]["d"] != d:
            lot = lots[0]
            q = min(left, lot["qty"])
            if lot["bench"] and bench:
                amounts = {"early_exit": lot["d"] * (bench[0] - lot["bench"][0]) * q}
                for leg in (_costs(lot["d"], q, lot["price"], lot["level"], lot["bench"]), _costs(d, q, f["yes_price_e4"], f["level_yes_price_e4"], bench)):
                    for k, v in leg.items():
                        amounts[k] = amounts.get(k, 0) + v
            else:
                amounts = {"no_benchmark": 2 * lot["d"] * (f["yes_price_e4"] - lot["price"]) * q}
            self._piece("early_exit", f["market"], q, amounts, [lot["fill_id"], f["fill_id"]])
            left, lot["qty"] = left - q, lot["qty"] - q
            if not lot["qty"]:
                lots.popleft()
        if left:
            lots.append({"d": d, "qty": left, "price": f["yes_price_e4"], "level": f["level_yes_price_e4"], "bench": bench, "fill_id": f["fill_id"]})

    def settle(self, s: dict) -> None:
        m, value = s["market"], s["yes_value_e4"]
        self.settled.add(m)
        for lot in self.open.pop(m, ()):
            if lot["bench"]:
                amounts = {"settlement": lot["d"] * (2 * value - lot["bench"][0]) * lot["qty"], **_costs(lot["d"], lot["qty"], lot["price"], lot["level"], lot["bench"])}
            else:
                amounts = {"no_benchmark": 2 * lot["d"] * (value - lot["price"]) * lot["qty"]}
            self._piece("settlement", m, lot["qty"], amounts, [lot["fill_id"]], s["settlement_id"])


def effective(entries: list[dict]) -> list[dict]:
    """去掉已被冲销的分录与冲销分录本身。更正按原类型补记在后，所以余下的顺序就是当前有效的先后。"""
    gone = {e["reverses"] for e in entries if e["reverses"]}
    return [e for e in entries if e["entry_id"] not in gone and not e["reverses"]]


def _replay(account: dict, orders: dict, fills: dict, settlements: dict) -> tuple[_Lots, set]:
    """按有效分录的先后推进。只归因账本已经记下的成交与结算。"""
    lots, seen = _Lots(orders), set()
    for e in effective(account["entries"]):
        cause = e["cause_id"]
        if cause in seen or e["cause_type"] not in ("fill", "settlement"):
            continue
        if cause in fills:
            seen.add(cause)
            lots.fill(fills[cause])
        elif cause in settlements:
            seen.add(cause)
            lots.settle(settlements[cause])
        else:
            lots.problems.append(("unknown_cause", e["entry_id"], f"分录的原因 {cause} 不在成交或结算中"))
    return lots, seen


def _opportunities(orders, filled: dict, final: dict) -> list[dict]:
    """没有成交的那部分若按决策时对侧价成交会怎样。未扣费用，不计入净损益。"""
    out = []
    for o in orders:
        left = o["qty_e2"] - filled.get(o["order_id"], 0)
        if not left or o["state"] in LIVE_STATES:
            continue
        s, q, half, why = final.get(o["market"]), o["decision_quote"], None, None
        if s is None:
            why = "尚无结算"
        elif q is None:
            why = "决策时没有双边报价"
        else:
            d = _direction(o["side"])
            half = 2 * d * (s["yes_value_e4"] - (q["yes_ask_e4"] if d > 0 else q["yes_bid_e4"])) * left
        out.append({"order_id": o["order_id"], "market": o["market"], "unfilled_e2": left, "model_e2": o["unfilled_model_e2"], "reason": o["unfilled_reason"], "reason_source": o["unfilled_reason_source"], "half": half, "unknown": why, "settlement_id": s and s["settlement_id"]})
    return out


def _capital(entries, end_ns: int) -> tuple[int, int]:
    """(占用资金对时间的积分，单位 _e6 × 纳秒；峰值 _e6)。占用为预留与持仓成本之和，持仓成本到资金到账才转出。"""
    total = peak = held = 0
    ordered = sorted(entries, key=lambda e: e["at_ns"])
    for e, until in zip(ordered, [*(x["at_ns"] for x in ordered[1:]), end_ns]):
        held += sum(_balance([e], a) for a in ("cash_reserved", "position_cost"))
        total += held * max(0, until - e["at_ns"])
        if until > e["at_ns"]:  # 同一时刻内的中间状态不算峰值
            peak = max(peak, held)
    return total, peak


def _fee_gaps(entries, fills: dict, seen: set) -> dict:
    """逐笔比较，不比总数：一笔多记、一笔少记会在总数里抵消。"""
    gaps = {k: -net_fee(fills[k]) for k in seen & fills.keys()}
    for e in effective(entries):
        if e["cause_type"] in ("fill", "fee"):
            gaps[e["cause_id"]] = gaps.get(e["cause_id"], 0) + _balance([e], "fees")
    return {k: v for k, v in gaps.items() if v}


def _checks(account, fills: dict, lots: _Lots, seen: set, market_of: dict) -> list[dict]:
    entries, out = account["entries"], []
    superseded = {s["supersedes"] for s in account["settlements"]}

    def check(name, failed: bool, refs, detail):
        """结论由差值直接给出，不由能否定位推断；不符却无从定位属于程序错误。"""
        if failed and not refs:
            raise AssertionError(f"{name}不符，但没有可回指的记录")
        out.append({"name": name, "status": "fail" if failed else "pass", "detail": detail if failed else "相符", "refs": list(dict.fromkeys(refs)) if failed else []})

    def each(name, refs, detail):
        """逐条核对，refs 就是不符的记录。"""
        check(name, bool(refs), refs, detail)

    each("每条分录借贷相等", [("entry", e["entry_id"]) for e in entries if sum(x["debit_e6"] - x["credit_e6"] for x in e["legs"])], "借贷不等")
    cash, negative, counted = {}, [], {}
    for e in entries:
        k = e["exchange_index"]
        cash[k] = cash.get(k, 0) + _balance([e], "cash_available")
        if cash[k] < 0:
            negative.append(("entry", e["entry_id"]))
    for e in effective(entries):
        if e["cause_type"] == "fill":
            counted.setdefault(e["cause_id"], []).append(("entry", e["entry_id"]))
    each("可用现金不为负", negative, "可用现金曾为负")
    each("同一成交至多一条有效分录", [r for v in counted.values() if len(v) > 1 for r in v], "成交重复入账")
    each("成交与结算均已入账", [("fill", f) for f in fills if f not in seen] + [("settlement", s["settlement_id"]) for s in account["settlements"] if s["paid_at_ns"] is not None and lots.open.get(s["market"]) and s["settlement_id"] not in seen | superseded], "记录存在但账本没有分录")
    each("分录原因可查", [("entry" if k == "unknown_cause" else "fill", r) for k, r, _ in lots.problems], "；".join(sorted({w for *_, w in lots.problems})))
    fee_refs = []
    gaps = _fee_gaps(entries, fills, seen)
    for cause in gaps:  # 分录里可能根本没有费用行，所以同时指向成交与它的全部分录
        fee_refs += [("fill", cause)] if cause in fills else []
        fee_refs += [("entry", e["entry_id"]) for e in entries if e["cause_id"] == cause]
    check("账本费用与每笔成交费用一致", bool(gaps), fee_refs, "；".join(f"{c} 相差 {g} e-6 美元" for c, g in sorted(gaps.items())))
    held = {m: (rows[0]["d"], sum(x["qty"] for x in rows)) for m, rows in lots.open.items() if rows}
    listed = {p["market"]: (_direction(p["side"]), p["qty_e2"]) for p in account["positions"]}
    each("持仓数量与成交推算一致", [("fill", x["fill_id"]) for m in held if held[m] != listed.get(m) for x in lots.open[m]] + [("position", m) for m in listed if m not in held], "持仓不符")
    cost = {p["market"]: -p["cost_e6"] for p in account["positions"]}
    for e in effective(entries):
        if amount := _balance([e], "position_cost"):
            m = market_of.get(e["cause_id"])
            cost[m] = cost.get(m, 0) + amount
    off = {m: g for m, g in cost.items() if g}
    cost_refs = [("position", m) for m in off if m in listed] + [("entry", e["entry_id"]) for e in entries if market_of.get(e["cause_id"]) in off]
    check("持仓成本与账本一致", bool(off), cost_refs, "；".join(f"{m or '未归属市场'} 相差 {g} e-6 美元" for m, g in off.items()))
    wrong = []
    for r in account["equity"]:
        before = [e for e in entries if e["at_ns"] <= r["at_ns"]]
        if (_balance(before, "cash_available"), _balance(before, "cash_reserved")) != (r["cash_available_e6"], r["cash_reserved_e6"]):
            wrong.append(("equity", str(r["at_ns"])))
    each("权益记录的现金与账本一致", wrong, "现金不符")
    return out


def attribute(account: dict) -> dict:
    orders, fills = {o["order_id"]: o for o in account["orders"]}, {f["fill_id"]: f for f in account["fills"]}
    settlements = {s["settlement_id"]: s for s in account["settlements"]}
    entries = account["entries"]
    lots, seen = _replay(account, orders, fills, settlements)

    market_of = {**{k: f["market"] for k, f in fills.items()}, **{k: s["market"] for k, s in settlements.items()}}
    blank = lambda: {"net_half": 0, "items_half": dict.fromkeys(ITEMS, 0)}  # noqa: E731
    total, markets = blank(), {}
    for e in entries:
        m = markets.setdefault(market_of.get(e["cause_id"]), blank())
        for row in (total, m):
            row["net_half"] -= 2 * sum(_balance([e], a) for a in PNL_ACCOUNTS)
            row["items_half"]["adjustment"] -= 2 * _balance([e], "adjustment")
    for p in lots.pieces:
        for row in (total, markets[p["market"]]):
            for k, v in p["half"].items():
                row["items_half"][k] += v
    for k in seen & fills.keys():
        for row in (total, markets[fills[k]["market"]]):
            row["items_half"]["fees"] -= 2 * net_fee(fills[k])
    for e in effective(entries):  # 标量结算的精度舍入由账本记作费用
        if e["cause_type"] == "settlement":
            for row in (total, markets[market_of.get(e["cause_id"])]):
                row["items_half"]["fees"] -= 2 * _balance([e], "fees")
    for row in (total, *markets.values()):
        row["residual_half"] = row["net_half"] - sum(row["items_half"].values())
    markets = {m: r for m, r in markets.items() if m is not None or r["net_half"] or r["residual_half"]}

    worst = {}  # 市场取其成交所属订单的最低等级；没有成交的市场不归入任何等级
    for f in fills.values():
        g = orders[f["order_id"]]["grade"]
        worst[f["market"]] = min(worst.get(f["market"], g), g, key=GRADES.index)
    grades = {}
    for m, r in markets.items():
        if m in worst:
            grades[worst[m]] = grades.get(worst[m], 0) + r["net_half"]

    final, filled = {}, {}
    replaced = {s["supersedes"] for s in settlements.values()}
    final |= {s["market"]: s for k, s in settlements.items() if k not in replaced}
    for f in fills.values():
        filled[f["order_id"]] = filled.get(f["order_id"], 0) + f["qty_e2"]
    end = max([0, *(e["at_ns"] for e in entries), *(r["at_ns"] for r in account["equity"])])
    usage, peak = _capital(entries, end)
    checks = _checks(account, fills, lots, seen, market_of)
    off = [m for m, r in markets.items() if r["residual_half"]]
    checks.append({"name": "归因残差为零", "status": "fail" if off else "pass", "detail": "归因与账本净损益不符" if off else "相符",
                   "refs": [("entry", e["entry_id"]) for e in entries if market_of.get(e["cause_id"]) in off]})  # fmt: skip
    return {
        "total": total, "markets": markets, "grades": grades, "grade_of": worst, "maker_unmodeled": [o["order_id"] for o in orders.values() if o["maker_unmodeled"]], "pieces": lots.pieces, "opportunities": _opportunities(account["orders"], filled, final),
        "capital_e6_ns": usage, "capital_peak_e6": peak, "checks": checks,
        "ledger_cash_e6": _balance(entries, "cash_available") + _balance(entries, "cash_reserved"),
    }  # fmt: skip
