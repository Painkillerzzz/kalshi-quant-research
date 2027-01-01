"""概率到意图的三个最小模块：按领先幅度过滤、按盘口定目标仓位、按目标与持仓之差给出意图。

它们是接线示例，不是研究结论：成本取自参数，没有按费率表计算，也没有仓位优化。
意图只是提案，限额、资金与重复意图由账户与风控核对。
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from kqr.ledger.types import ONE_E4, Intent, MarketRef
from kqr.modules.graph import Registry
from kqr.modules.types import Context, Intents, ModuleSpec, Port, Received, Result, Target, _need

VERSION = "1"


class MarginFilter:
    """最可能的状态须领先第二位至少 min_margin，否则弃权；通过时原样传出。"""

    def __init__(self, params: Mapping[str, str]):
        _need(set(params) == {"min_margin"} and 0 <= float(params["min_margin"]) <= 1, "margin_filter 须恰有参数 min_margin，在 0 与 1 之间")
        self.spec = ModuleSpec("margin_filter", VERSION, params, (Port("p", "distribution"),), "distribution")

    def run(self, inputs: Mapping[str, tuple[Received, ...]], ctx: Context) -> Result:
        e = inputs["p"][0].envelope
        first, second = sorted(e.payload.probabilities.values(), reverse=True)[:2]
        if first - second < float(self.spec.params["min_margin"]):
            return Result.abstain("below_margin", evidence_ids=e.evidence_ids)
        return Result.ok(e.payload, evidence_ids=e.evidence_ids)


class EdgeTarget:
    """预期价值超过可成交价格与成本之和达到 min_edge_e4 时，以 size_e2 为目标仓位；两边都不够则弃权，不等于要求平仓。

    异常结算的概率既不算 YES 也不算 NO，所以两边的价值之和可以小于一。
    """

    def __init__(self, params: Mapping[str, str]):
        self._n = _integers("edge_target", params, ("size_e2", "min_edge_e4", "cost_e4", "max_age_ns"))
        self.spec = ModuleSpec("edge_target", VERSION, params, (Port("p", "distribution"),), "target", capabilities=("visible_state",))

    def run(self, inputs: Mapping[str, tuple[Received, ...]], ctx: Context) -> Result:
        e, s, out, missing = inputs["p"][0].envelope, ctx.subject, [], None
        for ticker in s.tickers:
            a = ctx.visible.as_of((s.environment, "book", ticker), max_age_ns=self._n["max_age_ns"])
            if a.reason is not None:
                missing = a.reason
                continue
            worth = {side: ONE_E4 * math.fsum(e.payload.probabilities[x.name] for x in s.states if not x.abnormal and (ticker in x.yes_markets) == (side == "yes")) for side in ("yes", "no")}
            need = self._n["min_edge_e4"] + self._n["cost_e4"]
            if a.value.asks and worth["yes"] - a.value.asks[0][0] >= need:
                out.append((ticker, self._n["size_e2"]))
            elif a.value.bids and worth["no"] - (ONE_E4 - a.value.bids[0][0]) >= need:
                out.append((ticker, -self._n["size_e2"]))
        return Result.ok(Target(tuple(out))) if out else Result.abstain(f"book:{missing}" if missing else "no_edge")


class TargetIntents:
    """目标减去当前持仓，按可见最优价给出 IOC 意图。还有未终结的委托时弃权，以免重复下单。"""

    def __init__(self, params: Mapping[str, str]):
        self._n = _integers("target_intents", {k: v for k, v in params.items() if k != "strategy_id"}, ("valid_ns", "max_age_ns"))
        _need(bool(params.get("strategy_id")), "target_intents 须有参数 strategy_id")
        self.spec = ModuleSpec("target_intents", VERSION, params, (Port("target", "target"),), "intents", capabilities=("visible_state", "account_view"))

    def run(self, inputs: Mapping[str, tuple[Received, ...]], ctx: Context) -> Result:
        e, s, out, skipped = inputs["target"][0].envelope, ctx.subject, [], "at_target"
        if ctx.account.live_orders:
            return Result.abstain("orders_live")
        for ticker, want in e.payload.positions:
            change = want - ctx.account.positions.get(ticker, 0)
            if not change:
                continue
            contract = ctx.visible.as_of((s.environment, "contract", ticker), max_age_ns=None)
            book = ctx.visible.as_of((s.environment, "book", ticker), max_age_ns=self._n["max_age_ns"])
            if contract.reason or book.reason:
                skipped = f"contract:{contract.reason}" if contract.reason else f"book:{book.reason}"
                continue
            d, levels = contract.value.definition, book.value.asks if change > 0 else book.value.bids
            count = abs(change) // d.count_step_e2 * d.count_step_e2
            opened = d.open_time_ns <= s.decision_time_ns < d.close_time_ns
            if not (opened and levels and count):
                skipped = "closed" if not opened else "below_step" if levels else "no_level"
                continue
            market = MarketRef(d.ticker, d.event_ticker, d.series_ticker, d.exchange_index, d.count_step_e2, contract.value.payout_model)
            t = s.decision_time_ns
            out.append(Intent(
                ctx.order_environment, f"{ctx.run_id}:{ctx.clock.decision_index}:{ctx.node}:{ticker}", self.spec.params["strategy_id"], market, "yes" if change > 0 else "no",
                levels[0][0], count, "ioc", t, t + self._n["valid_ns"], tuple(sorted({*e.evidence_ids, contract.evidence_id, book.evidence_id})), None,
            ))  # fmt: skip
        return Result.ok(Intents(tuple(out))) if out else Result.abstain(skipped)


def _integers(name: str, params: Mapping[str, str], keys: tuple[str, ...]) -> dict[str, int]:
    _need(set(params) == set(keys), f"{name} 的参数须恰为 {keys}")
    out = {k: int(params[k]) for k in keys}
    _need(min(out.values()) >= 0, f"{name} 的参数不能为负")
    return out


def register(registry: Registry) -> None:
    for name, factory in (("margin_filter", MarginFilter), ("edge_target", EdgeTarget), ("target_intents", TargetIntents)):
        registry.add(name, VERSION, factory)
