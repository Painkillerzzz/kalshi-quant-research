"""同一事件内多腿组合的结构扫描。

候选只由结算状态矩阵决定：在通常刻度的每个状态下都有兑付、且去掉任何一腿都会降低最低兑付的买入组合。
结论分三档：
  arbitrage       每个未被已核验证据排除的结算情形与执行路径，按限价与费用上界计价的净额都为正
  relative_value  通常刻度下净额为正，但至少有一种情形或路径不为正，逐项列在 blocking
  no_edge         通常刻度下净额就不为正
扫描没有任何下单入口，结论也不是收益。各组合共享同一份深度，不可相加。
"""

from collections import Counter
from dataclasses import asdict, dataclass, fields, is_dataclass
from fractions import Fraction
from itertools import product
from math import gcd, lcm
from typing import Literal, get_args, get_origin, get_type_hints

from kqr.book.types import Book
from kqr.catalog.contracts import as_row
from kqr.catalog.types import Contract, ContractDefinition, FeeVersion, PriceRange
from kqr.core.canonical import digest
from kqr.core.strict import _fits
from kqr.core.visibility import Answer, _instant
from kqr.ledger.fees import terms_from_version
from kqr.ledger.types import FeeTerms
from kqr.structure.costs import buy_cost, sale_proceeds, take
from kqr.structure.states import EXECUTION_KIND, ONE_E4, SETTLEMENT_KINDS, blank, leg_payouts, state_matrix, strikes, worst_payout

MAX_LEGS = 8  # 组合数为 3^n
SHARED = ("environment", "event_ticker", "series_ticker", "terms_sha256", "strike_unit", "exchange_index")
NEEDS = {"less": (False, True), "less_or_equal": (False, True), "greater": (True, False), "greater_or_equal": (True, False), "between": (True, True)}
NOT_FEE_CONTENT = {"fee_version_id", "effective_from_ns", "effective_to_ns", "account_precision_e6", "status", "status_reason"}


@dataclass(frozen=True)
class Query:
    """认证路径的查询口径，写入报告。只由 query.scan_visible 建立。"""

    book_mode: Literal["visible"]  # 只有一种：决策时刻可见。事后认证不是可选的口径
    environment: str
    max_contract_age_ns: int
    max_book_age_ns: int
    max_fee_poll_age_ns: int  # 由费率表核对，超过即为 scenario，不得认证

    def __post_init__(self):
        if self.book_mode != "visible":
            raise ValueError("认证路径只接受决策时刻可见的盘口")
        for name in ("max_contract_age_ns", "max_book_age_ns", "max_fee_poll_age_ns"):
            _instant(getattr(self, name), name)
            if getattr(self, name) < 0:
                raise ValueError(f"{name} 不能为负")


def fee_content_id(version: FeeVersion) -> str:
    """费率版本号即其内容摘要，由此识别版本号不变而内容被换的情况。"""
    return digest({f.name: getattr(version, f.name) for f in fields(version) if f.name not in NOT_FEE_CONTENT})


def _typed(value, kind) -> bool:
    """逐层核对声明的类型。上游类型构造时不核对，而 NaN 与任何数比较都为假，会绕过后面的每一次比较。"""
    if get_origin(kind) is Literal:
        return type(value) is str and value in get_args(kind)
    if is_dataclass(value):
        return _fits(value, kind) and all(_typed(getattr(value, name), hint) for name, hint in get_type_hints(type(value)).items())
    if type(value) is tuple and any(map(is_dataclass, value)):
        return _fits(value, kind) and all(_typed(v, type(v)) for v in value)
    return _fits(value, kind)


def _answer_problem(answer: Answer | None, kind: type, missing: str, now: int) -> str | None:
    """三类时点查询共用：当时不可见、没有可见时间证据、说不清出处或内容类型不符的答案一律不用。"""
    if answer is None:
        return missing
    if not isinstance(answer, Answer):
        return "malformed"
    if answer.reason is not None:
        return answer.reason
    if answer.available_at_ns is None:
        return "not_yet_available"
    if type(answer.available_at_ns) is not int:
        return "invalid_time"
    if answer.available_at_ns > now:
        return "not_yet_available"
    if answer.tier not in ("V1", "V2"):
        return "unproven_tier"
    if blank(answer.evidence_id):
        return "no_evidence"
    return None if _typed(answer.value, kind) else "malformed"


def _age_problem(since: int | None, now: int, limit: int) -> str | None:
    if type(since) is not int or since > now:
        return "no_age_evidence"
    return "stale" if now - since > limit else None


def _contract_problem(ticker: str, c: Contract) -> str | None:
    d = c.definition
    if d.ticker != ticker:
        raise ValueError(f"{ticker} 的答案是 {d.ticker} 的定义")
    if digest({k: v for k, v in as_row(d).items() if k != "definition_sha256"}) != d.definition_sha256:
        return "definition_content_mismatch"
    if d.market_type != "binary":
        return "not_binary"
    if d.strike_status != "known":
        return "strike_pending"
    if d.count_step_e2 <= 0 or not d.price_ranges or any(r.step_e4 <= 0 for r in d.price_ranges):
        return "bad_grid"
    if c.comparison != d.strike_type:
        return "comparison_mismatch"
    low, high = strikes(c)
    if (low is not None, high is not None) != NEEDS[c.comparison] or c.comparison == "between" and low > high:
        return "bad_strikes"
    return None


def _terms(fee: FeeVersion, precisions: tuple[int, ...]) -> FeeTerms:
    """转为账户内核的费率。精度不属于费率内容，账户类别未确认时逐个候选另行代入。"""
    return terms_from_version(fee, precisions[0] if fee.account_precision_e6 is None else fee.account_precision_e6)


def _fee_problem(d: ContractDefinition, answer: Answer | None, now: int, precisions: tuple[int, ...]) -> str | None:
    if problem := _answer_problem(answer, FeeVersion, "no_fee", now):
        return f"fee_{problem}" if problem != "no_fee" else problem
    fee = answer.value
    if fee_content_id(fee) != fee.fee_version_id:
        return "fee_content_mismatch"
    if (fee.scope, fee.scope_ticker) not in (("series", d.series_ticker), ("event", d.event_ticker)):
        return "fee_scope_mismatch"
    if fee.effective_from_ns > now or fee.effective_to_ns is not None and now >= fee.effective_to_ns:
        return "fee_not_in_effect"
    try:
        _terms(fee, precisions)
    except (ValueError, ArithmeticError):  # 类型、舍入规则或数值不受支持，由账户内核判定；费率须在 [0, 1)
        return "fee_unsupported"
    if fee.account_precision_e6 is not None and fee.account_precision_e6 not in precisions:
        return "fee_precision_mismatch"
    return None


def _segments(ranges: tuple[PriceRange, ...], price: int):
    """价格所在的网格段；两段的共用端点同时属于两段。"""
    for r in ranges:
        if r.start_e4 <= price <= r.end_e4 and (price - r.start_e4) % r.step_e4 == 0:
            yield r.start_e4, r.end_e4, r.step_e4


def next_price(ranges: tuple[PriceRange, ...], price: int, *, up: bool) -> int | None:
    """YES 轴上相邻的下一个合法价位。端点处按移动方向选段；到达 0 或 1 美元时返回 None。"""
    for start, end, step in _segments(ranges, price):
        if price < end if up else price > start:
            moved = price + step if up else price - step
            return moved if 0 < moved < ONE_E4 else None
    return None


def _book_problem(d: ContractDefinition, answer: Answer | None, now: int) -> str | None:
    if problem := _answer_problem(answer, Book, "no_book", now):
        return problem
    book = answer.value
    if max(book.changed_at_ns, book.proved_at_ns) > now:
        return "future_book"
    if book.changed_at_ns > min(answer.available_at_ns, book.proved_at_ns):
        return "inconsistent_book_times"
    bids, asks = answer.value.bids, answer.value.asks
    for levels, sign in ((bids, -1), (asks, 1)):
        prices = [sign * p for p, _ in levels]
        if any(a >= b for a, b in zip(prices, prices[1:])) or any(not 0 < p < ONE_E4 or n <= 0 for p, n in levels):
            return "malformed_book"
        if any(not any(_segments(d.price_ranges, p)) for p, _ in levels):
            return "off_price_grid"
    return "crossed_book" if bids and asks and bids[0][0] >= asks[0][0] else None


class _Leg:
    """一条买入腿：自己这一边的买入阶梯，与撤出时可卖给的阶梯。NO 的价格在此处换算一次，只用于记成本。"""

    def __init__(self, definition, side, book, terms, precisions):
        self.ticker, self.side, self.step = definition.ticker, side, definition.count_step_e2
        self._terms, self._precisions, self._costs, self._exits = terms, precisions, {}, {}
        ranges = definition.price_ranges
        self.tick = gcd(ONE_E4, *(x for r in ranges for x in (r.start_e4, r.step_e4)))  # 两边价格都是它的倍数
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
            self._costs[count] = buy_cost(take(self.levels, count), self._terms, self._precisions, self.step, self.tick)
        return self._costs[count]

    def sell(self, count, scenario) -> tuple[int, int]:
        """卖出至多 count，返回 (实收, 未能卖出的数量)。"""
        key = (count, scenario)
        if key not in self._exits:
            levels = self.exits[scenario]
            sold = min(count, sum(n for _, n in levels))
            self._exits[key] = (sale_proceeds(take(levels, sold), self._terms, self._precisions), count - sold)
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

        兑付下限是各腿数量的线性函数的最小值，成本除舍入外为凸函数（按限价计时为线性），故净额为凹，最小值在“各腿全成或不成”的顶点；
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

    def strict(self, size, slack, *, only_sign=False, basis="upper") -> int:
        """全部未排除情形与路径下的最低净额。only_sign 时，一旦已知不为正就不再枚举路径。"""
        settled = self.floor([size] * len(self.legs), basis)
        if EXECUTION_KIND in self.excluded or only_sign and settled <= 0:
            return settled
        return min(settled, self.path_floor(size, basis, slack))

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


def _apply_exclusions(exclusions, environment, terms_sha256, value_step, now) -> tuple[dict, set, set]:
    """返回 (逐项留痕, 已核验而生效的情形, 仅作假设的情形)。依据与所证事项不符时报错，时效不符时不生效。"""
    trace, verified, assumed, clauses = {}, set(), set(), set()
    for kind, e in sorted(exclusions.items()):
        if kind not in (*SETTLEMENT_KINDS, EXECUTION_KIND):
            raise ValueError(f"未知情形: {kind}")
        problem = e.problem(kind, environment, terms_sha256, value_step)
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


def scan(contracts, books, fees, *, decision_ns, precisions_e6=(100, 10_000), exclusions=None, value_step=Fraction(1)) -> dict:
    """诊断入口：三个参数均为 {ticker: 时点查询的答案}，由调用者直接给出。

    答案的来历无从核实，可能超龄或经过事后筛选，所以结果恒带 query_unspecified，不会认证。要认证须走 query.scan_visible。
    precisions_e6 在账户类别确认前保留两种。
    """
    return _scan(contracts, books, fees, decision_ns=decision_ns, query=None, precisions_e6=precisions_e6, exclusions=exclusions, value_step=value_step)


def _scan(contracts, books, fees, *, decision_ns, query: Query | None, precisions_e6=(100, 10_000), exclusions=None, value_step=Fraction(1)) -> dict:
    """不论谁来查询，这里都再次核对可见时刻、出处与内容摘要；有口径时另核对环境与龄期。"""
    _instant(decision_ns, "decision_ns")
    if not contracts or not precisions_e6 or any(type(q) is not int or q <= 0 for q in precisions_e6):
        raise ValueError("缺少合约，或账户精度不是正整数")
    if type(value_step) is not Fraction or value_step <= 0:
        raise ValueError("value_step 须为正分数")
    unusable, defined = {}, []
    for ticker, answer in sorted(contracts.items()):
        problem = _answer_problem(answer, Contract, "no_contract", decision_ns) or _contract_problem(ticker, answer.value)
        if query and not problem:
            problem = _age_problem(answer.age_from_ns, decision_ns, query.max_contract_age_ns)
        if problem:
            unusable[ticker] = problem
        else:
            defined.append(answer.value)
    shared = {f: {getattr(c.definition, f) for c in defined} for f in SHARED}
    for name, values in [*shared.items(), ("rule", {c.rule for c in defined}), ("market_day", {c.market_day for c in defined})]:
        if len(values) > 1:
            raise ValueError(f"合约的 {name} 不一致，不能放在同一状态矩阵")
    if query and shared["environment"] - {query.environment}:
        raise ValueError(f"合约的环境与查询的环境 {query.environment} 不符")
    if len(defined) > MAX_LEGS:
        raise ValueError(f"合约超过 {MAX_LEGS} 个")

    about = {f: next(iter(shared[f]), None) for f in ("environment", "event_ticker", "terms_sha256")}
    report = {"decision_ns": decision_ns, **about, "query": query and asdict(query), "precisions_e6": list(precisions_e6), "value_step": str(value_step),
              "exclusions": {}, "hypothetical": None, "unusable": unusable,
              "event": None, "timing": None, "counts": {}, "baskets": [], "skipped": []}  # fmt: skip
    if not defined:
        return report
    trace, proven, assumed = _apply_exclusions(exclusions or {}, about["environment"], about["terms_sha256"], value_step, decision_ns)
    hypothetical = about["environment"] == "synthetic"
    report |= {"exclusions": trace, "hypothetical": hypothetical}

    # 按兑付区间在数轴上的先后排列，结果与输入顺序无关
    unsorted = state_matrix(defined, value_step)
    first = {c.definition.ticker: next((i for i, s in enumerate(unsorted) if s.yes[j]), -1) for j, c in enumerate(defined)}
    defined.sort(key=lambda c: (first[c.definition.ticker], c.definition.ticker))
    states = state_matrix(defined, value_step)
    grid = {s.yes for s in states if s.kind == "grid"}
    definitions = [c.definition for c in defined]
    report["event"] = {
        "tickers": [d.ticker for d in definitions],
        "rule": asdict(defined[0].rule),
        "market_day": defined[0].market_day,
        "exclusive": all(sum(s.yes) <= 1 for s in states),
        "complete_on_grid": all(sum(y) >= 1 for y in grid),
        "uncovered": [s.label for s in states if not any(s.yes)],
        "states": [{"label": s.label, "kind": s.kind, "yes": list(s.yes)} for s in states],
    }
    closes = [d.close_time_ns for d in definitions]
    lock = max(d.latest_expiration_time_ns + d.settlement_timer_seconds * 10**9 for d in definitions) - decision_ns
    report["timing"] = {
        "close_skew_seconds": (max(closes) - min(closes)) // 10**9,
        "can_close_early": any(d.can_close_early for d in definitions),
        "max_lock_seconds": lock // 10**9,
    }

    inputs = {}
    for d in definitions:
        t = d.ticker
        problem = "not_open" if not d.open_time_ns <= decision_ns < d.close_time_ns else None
        problem = problem or _fee_problem(d, fees.get(t), decision_ns, precisions_e6) or _book_problem(d, books.get(t), decision_ns)
        if query and not problem:
            problem = _age_problem(books[t].value.proved_at_ns, decision_ns, query.max_book_age_ns)
        if problem:
            unusable[t] = problem
            continue
        contract, book, fee, version = contracts[t], books[t], fees[t], fees[t].value
        inputs[t] = {
            "definition_sha256": d.definition_sha256, "definition_evidence_id": contract.evidence_id, "definition_available_at_ns": contract.available_at_ns,
            "book_evidence_id": book.evidence_id, "book_available_at_ns": book.available_at_ns,
            "fee_version_id": version.fee_version_id, "definition_fee_version_id": d.fee_version_id, "taker_rate": _terms(version, precisions_e6).taker_rate,
            "fee_status": version.status, "fee_status_reason": version.status_reason, "fee_source": version.evidence_url,
            "fee_evidence_id": fee.evidence_id, "fee_available_at_ns": fee.available_at_ns,
            "fee_effective_to_ns": version.effective_to_ns,
        }  # fmt: skip

    legs = {}
    for choice in product((None, "yes", "no"), repeat=len(defined)):
        picked = [(i, side) for i, side in enumerate(choice) if side]
        payouts = leg_payouts(states, picked)
        low = min(sum(row) for row in payouts["grid"])
        if low <= 0 or any(min(sum(row) - row[j] for row in payouts["grid"]) >= low for j in range(len(picked))):
            continue
        sides = {side for _, side in picked}
        whole = len(picked) == len(contracts)  # 有合约不可用时，其余各腿不称为全套
        shape = "mixed" if len(sides) > 1 else "yes_set" if whole and sides == {"yes"} else "no_set" if whole else f"{sides.pop()}_subset"
        head = {"legs": [{"ticker": definitions[i].ticker, "side": side} for i, side in picked], "shape": shape}
        bad = [x["ticker"] for x in head["legs"] if x["ticker"] in unusable]
        if bad:
            report["skipped"].append(head | {"unusable": bad})
            continue
        for i, side in picked:
            if (i, side) not in legs:
                d = definitions[i]
                legs[i, side] = _Leg(d, side, books[d.ticker].value, _terms(fees[d.ticker].value, precisions_e6), precisions_e6)
        picked_legs = [legs[p] for p in picked]
        basket, scenario = (_Basket(picked_legs, payouts, kinds) for kinds in (proven, proven | assumed))
        sizes = basket.sizes()
        if not sizes:
            report["skipped"].append(head | {"no_depth": [leg.ticker for leg in basket.legs if leg.depth < basket.step]})
            continue
        head["legs"] = [x | inputs[x["ticker"]] for x in head["legs"]]
        doubts = [] if query else ["query_unspecified"]
        if any(x["fee_status"] != "verified" or blank(x["fee_source"]) for x in head["legs"]):
            doubts.append("fee_unverified")
        if any(x["fee_version_id"] != x["definition_fee_version_id"] for x in head["legs"]):
            doubts.append("fee_version_changed")  # 合约留档之后费率变过，或当时没有查到：可以计算，不得认证
        if any(x["fee_effective_to_ns"] is not None for x in head["legs"]):
            doubts.append("fee_change_scheduled")  # 成交可能拖过生效时刻而按新费率收，费用上界只对现行费率成立
        report["baskets"].append(head | {"hypothetical": hypothetical} | _judge(basket, scenario, sizes, max(precisions_e6), doubts))
    report["counts"] = dict(sorted(Counter(b["verdict"] for b in report["baskets"]).items()))
    return report


def _judge(basket: _Basket, scenario: _Basket, sizes: list[int], slack: int, doubts: list[str]) -> dict:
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
    repriced = sum(c.repriced for c in costs)
    margin = {"price_move": repriced - sum(c.level for c in costs), "fee_rounding": sum(c.upper for c in costs) - repriced}
    out = {
        "count_e2": size,
        "gross_e6": sum(c.gross for c in costs),
        "fee_e6": sum(c.fee for c in costs),
        "fee_upper_e6": sum(c.fee_upper for c in costs),
        "full_fill_margin_e6": margin,  # 各腿全部成交时，总支出上界比决策时阶梯多出的部分，按原因分列；与部分成交的路径下界无关
        "net_by_state_e6": nets,
        "hold_partial_worst_e6": held,
        "floor_net_e6": floor,  # 只采信已核验的依据
        "conditional_floor_net_e6": scenario.strict(size, slack),  # 另外采信仅作假设的依据
    }
    if nets["grid"] <= 0:
        return {"verdict": "no_edge"} | out
    if not blocking and floor <= 0:
        # 单独一项就足以翻负的列出；要合在一起才翻负的，凡有贡献者都列出
        alone = [k for k, basis in (("price_move", "repriced"), ("fee_rounding", "rounded")) if basket.strict(size, 0, basis=basis) <= 0]
        blocking += alone or [k for k in ("price_move", "fee_rounding") if k == "fee_rounding" or margin[k] > 0]
    blocking += doubts
    verdict = "relative_value" if blocking else "arbitrage"
    relies_on = [k for k in failing if k in basket.excluded]
    assumes = [k for k in blocking if k in scenario.excluded]
    return {"verdict": verdict, "blocking": blocking, "relies_on": relies_on, "assumes": assumes} | out | {"paths": basket.paths(size)}
