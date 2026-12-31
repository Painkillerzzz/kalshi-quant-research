"""同一事件内多腿组合的结构扫描。

候选只由结算状态矩阵决定：在通常刻度的每个状态下都有兑付、且去掉任何一腿都会降低最低兑付的买入组合。
结论分三档：
  arbitrage       每个未被已核验证据排除的结算情形与执行路径，在费用上界下净额都为正
  relative_value  通常刻度下净额为正，但至少有一种情形或路径不为正，逐项列在 blocking
  no_edge         通常刻度下净额就不为正
扫描没有任何下单入口，结论也不是收益。各组合共享同一份深度，不可相加。
"""

from collections import Counter
from dataclasses import asdict
from fractions import Fraction
from itertools import product
from math import lcm

from kqr.core.canonical import fixed, utc_ns
from kqr.structure.costs import buy_cost, sale_proceeds, take
from kqr.structure.states import EXECUTION_KIND, ONE_E4, SETTLEMENT_KINDS, blank, leg_payouts, state_matrix, strikes, worst_payout

MAX_LEGS = 8  # 组合数为 3^n
SHARED = ("environment", "event_ticker", "series_ticker", "terms_sha256", "strike_unit", "exchange_index")
SHARED_TEMPLATE = ("settlement_sources", "station_or_index", "observation_window")
NEEDS = {"less": (False, True), "less_or_equal": (False, True), "greater": (True, False), "greater_or_equal": (True, False), "between": (True, True)}


def _definition_problem(c: dict, template: dict | None) -> str | None:
    if c["market_type"] != "binary":
        return "not_binary"
    if c["strike_status"] != "known":
        return "strike_pending"
    if template is None or template["mapping_status"] != "mapped":
        return "needs_mapping"
    if template["payout_model"] != "binary_1usd":
        return "unsupported_payout"
    if template["comparison"] != c["strike_type"]:
        return "comparison_mismatch"
    low, high = strikes(c)
    if (low is not None, high is not None) != NEEDS[c["strike_type"]] or c["strike_type"] == "between" and low > high:
        return "bad_strikes"
    return None


def _segments(ranges: list[dict], price: int):
    """价格所在的网格段；两段的共用端点同时属于两段。"""
    for r in ranges:
        start, end, step = (fixed(r[k], 4) for k in ("start", "end", "step"))
        if start <= price <= end and (price - start) % step == 0:
            yield start, end, step


def next_price(ranges: list[dict], price: int, *, up: bool) -> int | None:
    """YES 轴上相邻的下一个合法价位。端点处按移动方向选段；到达 0 或 1 美元时返回 None。"""
    for start, end, step in _segments(ranges, price):
        if price < end if up else price > start:
            moved = price + step if up else price - step
            return moved if 0 < moved < ONE_E4 else None
    return None


def _book_problem(c: dict, answer, now: int) -> str | None:
    if answer is None:
        return "no_book"
    if answer.reason is not None:
        return answer.reason
    if answer.available_at_ns is None or answer.available_at_ns > now:
        return "not_yet_available"
    if blank(answer.evidence_id):
        return "no_evidence"
    bids, asks = answer.value.bids, answer.value.asks
    for levels, sign in ((bids, -1), (asks, 1)):
        prices = [sign * p for p, _ in levels]
        if any(a >= b for a, b in zip(prices, prices[1:])) or any(not 0 < p < ONE_E4 or n <= 0 for p, n in levels):
            return "malformed_book"
        if any(not any(_segments(c["price_ranges"], p)) for p, _ in levels):
            return "off_price_grid"
    return "crossed_book" if bids and asks and bids[0][0] >= asks[0][0] else None


class _Leg:
    """一条买入腿：自己这一边的买入阶梯，与撤出时可卖给的阶梯。NO 的价格在此处换算一次，只用于记成本。"""

    def __init__(self, contract, side, book, rate, precisions):
        self.ticker, self.side, self.step = contract["ticker"], side, contract["count_step_e2"]
        self._rate, self._precisions, self._costs, self._exits = rate, precisions, {}, {}
        ranges = contract["price_ranges"]
        entry, leave = (book.asks, book.bids) if side == "yes" else (book.bids, book.asks)

        def own(p):
            return p if side == "yes" else ONE_E4 - p

        def whole(n):
            """每档各自取整步；不同档的零头不能凑成一步。"""
            return n // self.step * self.step

        # 撤出恶化一档：卖 YES 时 YES 价下移，卖 NO 即买回 YES 时 YES 价上移
        worse = [(next_price(ranges, p, up=side == "no"), whole(n // 2)) for p, n in leave]
        self.levels = [(own(p), whole(n)) for p, n in entry if whole(n)]
        self.exits = {
            "none": [],
            "stressed": [(own(p), n) for p, n in worse if p is not None and n],
            "visible": [(own(p), whole(n)) for p, n in leave if whole(n)],
        }
        self.depth = sum(n for _, n in self.levels)

    def cost(self, count):
        if count not in self._costs:
            self._costs[count] = buy_cost(take(self.levels, count), self._rate, self._precisions, self.step)
        return self._costs[count]

    def sell(self, count, scenario) -> tuple[int, int]:
        """卖出至多 count，返回 (实收, 未能卖出的数量)。"""
        key = (count, scenario)
        if key not in self._exits:
            levels = self.exits[scenario]
            sold = min(count, sum(n for _, n in levels))
            self._exits[key] = (sale_proceeds(take(levels, sold), self._rate, self._precisions), count - sold)
        return self._exits[key]


class _Basket:
    def __init__(self, legs, payouts, excluded):
        self.legs, self.payouts, self.excluded = legs, payouts, excluded
        self.value_kinds = ("grid",) if "off_grid" in excluded or not payouts["off_grid"] else ("grid", "off_grid")
        self.kinds = [k for k in ("grid", *SETTLEMENT_KINDS) if k != "off_grid" or payouts["off_grid"]]
        self.step = lcm(*(leg.step for leg in legs))

    def nets(self, counts, basis) -> dict[str, int]:
        costs = [leg.cost(n) for leg, n in zip(self.legs, counts, strict=True)]
        spent = sum(getattr(c, basis) for c in costs)
        gross = [c.gross for c in costs]
        return {k: worst_payout(k, self.payouts, counts, gross, self.value_kinds) - spent for k in self.kinds}

    def floor(self, counts, basis) -> int:
        return min(v for k, v in self.nets(counts, basis).items() if k not in self.excluded)

    def path_floor(self, size, basis, slack) -> int:
        """任一部分成交后不能撤出、只能持有到结算的最低净额。

        兑付下限是各腿数量的线性函数的最小值，成本除舍入外为凸函数，故净额为凹，最小值在“各腿全成或不成”的顶点；
        slack 覆盖顶点之间的舍入差。
        """
        vertices = (v for v in product((0, size), repeat=len(self.legs)) if any(v))
        return min(self.floor(v, basis) for v in vertices) - slack * len(self.legs)

    def sizes(self):
        ends = set()
        depth = min(leg.depth for leg in self.legs)
        for leg in self.legs:
            total = 0
            for _, n in leg.levels:
                total += n
                ends.add(min(total, depth) // self.step * self.step)
        return sorted(ends - {0})

    def strict(self, size, slack, *, only_sign=False) -> int:
        """全部未排除情形与路径下的最低净额。only_sign 时，一旦已知不为正就不再枚举路径。"""
        settled = self.floor([size] * len(self.legs), "upper")
        if EXECUTION_KIND in self.excluded or only_sign and settled <= 0:
            return settled
        return min(settled, self.path_floor(size, "upper", slack))

    def paths(self, size) -> dict:
        """情景网格，不是上下界：每腿成交 0、一半或全部，只计通常刻度的结算；每条路径事后取三种处置中较好者。"""
        half = size // 2 // self.step * self.step
        amounts = sorted({0, half, size})
        n = len(self.legs)

        def settle(held):
            return worst_payout("grid", self.payouts, held, [0] * n, ())

        def outcome(fills, kept, scenario):
            cash, held = 0, []
            for leg, filled, keep in zip(self.legs, fills, kept, strict=True):
                got, left = leg.sell(filled - keep, scenario)
                cash += got - leg.cost(filled).level
                held.append(keep + left)
            return cash + settle(held)

        scenarios = {}
        for scenario in ("visible", "stressed", "none"):
            worst, at, losing, count = None, None, 0, 0
            for fills in product(amounts, repeat=n):
                if not any(fills):
                    continue
                kept = {fills, (0,) * n, (min(fills),) * n}
                net = max(outcome(fills, k, scenario) for k in kept)
                count, losing = count + 1, losing + (net < 0)
                if worst is None or net < worst:
                    worst, at = net, fills
            scenarios[scenario] = {"enumerated": count, "losing": losing, "worst_net_e6": worst, "worst_fills_e2": list(at)}
        single = []
        for i, leg in enumerate(self.legs):
            fills = tuple(size if j == i else 0 for j in range(n))
            exits = {s: outcome(fills, (0,) * n, s) if leg.exits[s] else None for s in ("visible", "stressed", "none")}
            single.append({"ticker": leg.ticker, "side": leg.side, "hold_worst_e6": outcome(fills, fills, "none"), "exit_e6": exits})
        return {"scenarios": scenarios, "single_leg": single}


def _apply_exclusions(exclusions, contract, value_step, now) -> tuple[dict, set, set]:
    """返回 (逐项留痕, 已核验而生效的情形, 仅作假设的情形)。依据与所证事项不符时报错，时效不符时不生效。"""
    trace, verified, assumed, clauses = {}, set(), set(), set()
    for kind, e in sorted(exclusions.items()):
        if kind not in (*SETTLEMENT_KINDS, EXECUTION_KIND):
            raise ValueError(f"未知情形: {kind}")
        problem = e.problem(kind, contract["environment"], contract["terms_sha256"], value_step)
        if problem:
            raise ValueError(f"{kind} 的排除依据无效: {problem}")
        if (e.ref, e.locator) in clauses:
            raise ValueError(f"{kind} 的排除依据与另一项引用同一条款")
        clauses.add((e.ref, e.locator))
        late = e.timing(now)
        if not late:
            (verified if e.status == "verified" else assumed).add(kind)
        trace[kind] = asdict(e) | {"applied": late or e.status}
    return trace, verified, assumed


def scan(contracts, books, *, templates, fees, decision_ns, precisions_e6=(100, 10_000), exclusions=None, value_step=Fraction(1)) -> dict:
    """books 为 {ticker: 时点查询的答案}，时效由查询方按 max_age 判定。precisions_e6 在账户类别确认前保留两种。"""
    if not contracts or not precisions_e6:
        raise ValueError("缺少合约或账户精度")
    for field in SHARED:
        if len({c[field] for c in contracts}) > 1:
            raise ValueError(f"合约的 {field} 不一致，不能放在同一状态矩阵")
    if len({c["ticker"] for c in contracts}) != len(contracts):
        raise ValueError("合约重复")
    trace, proven, assumed = _apply_exclusions(exclusions or {}, contracts[0], value_step, decision_ns)
    hypothetical = contracts[0]["environment"] == "synthetic"

    by_key = {(t["environment"], t["series_ticker"], t["template_fingerprint"]): t for t in templates}
    unusable, defined, used = {}, [], []
    for c in contracts:
        template = by_key.get((c["environment"], c["series_ticker"], c["template_fingerprint"]))
        problem = _definition_problem(c, template)
        if problem:
            unusable[c["ticker"]] = problem
        else:
            defined.append(c)
            used.append(template)
    for field in SHARED_TEMPLATE:
        if any(t[field] != used[0][field] for t in used):
            raise ValueError(f"规则模板的 {field} 不一致，各腿不是对同一数值判定")
    if len(defined) > MAX_LEGS:
        raise ValueError(f"合约超过 {MAX_LEGS} 个")

    report = {"decision_ns": decision_ns, "environment": contracts[0]["environment"], "event_ticker": contracts[0]["event_ticker"],
              "terms_sha256": contracts[0]["terms_sha256"], "precisions_e6": list(precisions_e6), "value_step": str(value_step),
              "exclusions": trace, "hypothetical": hypothetical, "unusable": unusable,
              "event": None, "timing": None, "counts": {}, "baskets": [], "skipped": []}  # fmt: skip
    if not defined:
        return report

    # 按兑付区间在数轴上的先后排列，结果与输入顺序无关
    first = {c["ticker"]: next((i for i, s in enumerate(state_matrix(defined, value_step)) if s.yes[j]), -1) for j, c in enumerate(defined)}
    defined.sort(key=lambda c: (first[c["ticker"]], c["ticker"]))
    states = state_matrix(defined, value_step)
    grid = {s.yes for s in states if s.kind == "grid"}
    report["event"] = {
        "tickers": [c["ticker"] for c in defined],
        "exclusive": all(sum(s.yes) <= 1 for s in states),
        "complete_on_grid": all(sum(y) >= 1 for y in grid),
        "uncovered": [s.label for s in states if not any(s.yes)],
        "states": [{"label": s.label, "kind": s.kind, "yes": list(s.yes)} for s in states],
    }
    closes = [utc_ns(c["close_time"]) for c in defined]
    lock = max(utc_ns(c["latest_expiration_time"]) + c["settlement_timer_seconds"] * 10**9 for c in defined) - decision_ns
    report["timing"] = {
        "close_skew_seconds": (max(closes) - min(closes)) // 10**9,
        "can_close_early": any(c["can_close_early"] for c in defined),
        "max_lock_seconds": lock // 10**9,
    }

    inputs = {}
    for c in defined:
        fee = fees.get(c["fee_version_id"])
        if not utc_ns(c["open_time"]) <= decision_ns < utc_ns(c["close_time"]):
            problem = "not_open"
        elif fee is None:
            problem = "no_fee"
        elif fee.fee_version_id != c["fee_version_id"]:
            problem = "fee_version_mismatch"
        elif not fee.covers(decision_ns):
            problem = "no_fee"
        else:
            problem = _book_problem(c, books.get(c["ticker"]), decision_ns)
        if problem:
            unusable[c["ticker"]] = problem
        else:
            if not 0 <= Fraction(fee.taker_rate) < 1:
                raise ValueError("费率须在 [0, 1)，否则单位成本不随价格单调")
            answer = books[c["ticker"]]
            inputs[c["ticker"]] = {
                "definition_sha256": c["definition_sha256"], "book_evidence_id": answer.evidence_id, "book_available_at_ns": answer.available_at_ns,
                "fee_version_id": fee.fee_version_id, "taker_rate": fee.taker_rate, "fee_status": fee.status, "fee_evidence": fee.evidence_url,
            }  # fmt: skip

    legs = {}
    for choice in product((None, "yes", "no"), repeat=len(defined)):
        picked = [(i, side) for i, side in enumerate(choice) if side]
        payouts = leg_payouts(states, picked)
        low = min(sum(row) for row in payouts["grid"])
        if low <= 0 or any(min(sum(row) - row[j] for row in payouts["grid"]) >= low for j in range(len(picked))):
            continue
        sides = {side for _, side in picked}
        whole = len(picked) == len(defined)
        shape = "mixed" if len(sides) > 1 else "yes_set" if whole and sides == {"yes"} else "no_set" if whole else f"{sides.pop()}_subset"
        head = {"legs": [{"ticker": defined[i]["ticker"], "side": side} for i, side in picked], "shape": shape}
        bad = [x["ticker"] for x in head["legs"] if x["ticker"] in unusable]
        if bad:
            report["skipped"].append(head | {"unusable": bad})
            continue
        for i, side in picked:
            if (i, side) not in legs:
                c = defined[i]
                legs[i, side] = _Leg(c, side, books[c["ticker"]].value, fees[c["fee_version_id"]].taker_rate, precisions_e6)
        picked_legs = [legs[p] for p in picked]
        basket, scenario = (_Basket(picked_legs, payouts, kinds) for kinds in (proven, proven | assumed))
        sizes = basket.sizes()
        if not sizes:
            report["skipped"].append(head | {"no_depth": [leg.ticker for leg in basket.legs if leg.depth < basket.step]})
            continue
        head["legs"] = [x | inputs[x["ticker"]] for x in head["legs"]]
        fee_verified = all(x["fee_status"] == "verified" and not blank(x["fee_evidence"]) for x in head["legs"])
        report["baskets"].append(head | {"hypothetical": hypothetical} | _judge(basket, scenario, sizes, max(precisions_e6), fee_verified))
    report["counts"] = dict(sorted(Counter(b["verdict"] for b in report["baskets"]).items()))
    return report


def _judge(basket: _Basket, scenario: _Basket, sizes: list[int], slack: int, fee_verified: bool) -> dict:
    n = len(basket.legs)
    # 净额除舍入外是数量的凹函数，最大值在某一档用尽处
    strict, size = max((basket.strict(s, slack, only_sign=True), -s) for s in sizes)
    if strict <= 0:
        _, size = max((basket.nets([s] * n, "level")["grid"], -s) for s in sizes)
    size = -size
    counts = [size] * n
    nets, costs = basket.nets(counts, "level"), [leg.cost(size) for leg in basket.legs]
    held = basket.path_floor(size, "level", slack)
    failing = [k for k, v in nets.items() if v <= 0 and k != "grid"] + ([EXECUTION_KIND] if held <= 0 else [])
    blocking = [k for k in failing if k not in basket.excluded]
    floor = basket.strict(size, slack)
    out = {
        "count_e2": size,
        "gross_e6": sum(c.gross for c in costs),
        "fee_e6": sum(c.fee for c in costs),
        "fee_upper_e6": sum(c.fee_upper for c in costs),
        "net_by_state_e6": nets,
        "hold_partial_worst_e6": held,
        "floor_net_e6": floor,  # 只采信已核验的依据
        "conditional_floor_net_e6": scenario.strict(size, slack),  # 另外采信仅作假设的依据
    }
    if nets["grid"] <= 0:
        return {"verdict": "no_edge"} | out
    if not blocking and floor <= 0:
        blocking.append("fee_rounding")
    if not fee_verified:
        blocking.append("fee_unverified")
    verdict = "relative_value" if blocking else "arbitrage"
    relies_on = [k for k in failing if k in basket.excluded]
    assumes = [k for k in blocking if k in scenario.excluded]
    return {"verdict": verdict, "blocking": blocking, "relies_on": relies_on, "assumes": assumes} | out | {"paths": basket.paths(size)}
