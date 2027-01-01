"""组合报告：机会集合、目标、成交、资金与风险情景。

金额 e6，数量 e2。回放结果只来自合成输入，结算一节用于核对资金闭合，不是收益结论。没有独立性假设。
"""

from collections import Counter, defaultdict
from fractions import Fraction
from math import floor

from kqr.core.canonical import digest
from kqr.ledger.types import Fill
from kqr.nba.combine import KINDS, PPM, UNIT_E6, Candidate, Config, Plan, Stake, original_day, stress
from kqr.nba.strategy import risk_config
from kqr.replay.record import plain

LIMITS = (
    "相关性没有证据：不假设各场独立，最坏情形按全部输光，另给共同不利冲击",
    "主客两个市场的占用照实相加，不假设交易所抵扣抵押",
    "公允价由交易所事后裁定，事先未知；异常结算按零与按一半两种情景给出",
)


def share(part: int, whole: int) -> int | None:
    return part * PPM // whole if whole else None


def group_cost(costs: dict[str, int], teams: dict[str, tuple[str, str]], days: dict[str, str]) -> dict:
    """各层占用与集中度。team 一项同一场计入两队。"""
    out = {"game": dict(sorted(costs.items())), "team": defaultdict(int), "day": defaultdict(int), "original_day": defaultdict(int), "total": sum(costs.values())}
    for e, cost in costs.items():
        for t in teams[e]:
            out["team"][t] += cost
        out["day"][days[e]] += cost
        out["original_day"][original_day(e, days[e])] += cost
    largest = {d: max(c for e, c in costs.items() if days[e] == d) for d in out["day"]}
    return {**out, "team": dict(sorted(out["team"].items())), "day": dict(sorted(out["day"].items())), "original_day": dict(sorted(out["original_day"].items())),
            "largest_game_share_of_day_ppm": {d: share(largest[d], out["day"][d]) for d in sorted(largest)}}  # fmt: skip


def opportunities(p: Plan) -> list[dict]:
    base = UNIT_E6 if p.budget_e6 is None else p.budget_e6
    return [{**vars(r), "bound_by": list(r.bound_by), "unusable_legs": [list(x) for x in r.unusable_legs], "target_ppm": share(r.target_e6, base)} for r in p.rows]


def constraints(config: Config) -> list[str]:
    """该分配实际受哪些约束。等额不受集中度限额，所以与风险受限的差别不全来自算法，也来自约束。"""
    return {"flat": [], "equal": ["total"], "risk_limited": list(KINDS)}[config.allocator] + (["shard_cash"] if config.budget_e6 is not None and config.allocator != "flat" else [])


def chances(plans: list[Plan], config: Config) -> dict:
    """机会如何逐步减少，以及被哪一层限额压低。计数为场次乘决策次数。"""
    rows = [r for p in plans for r in p.rows]
    return {
        "constraints": constraints(config), "decisions": len(plans), "games_seen": len(rows), "with_edge": sum(r.team_id is not None for r in rows), "funded": sum(r.target_e6 > 0 for r in rows),
        "ordered": sum(r.planned_e6 > 0 for r in rows), "not_taken": dict(sorted(Counter(r.reason for r in rows if r.reason).items())), "bound_by": dict(sorted(Counter(b for r in rows for b in r.bound_by).items())),
        "desired_e6": sum(r.desired_e6 for r in rows), "target_e6": sum(r.target_e6 for r in rows),
    }  # fmt: skip


def construction(candidates: list[Candidate], p: Plan, *, depth: str) -> dict:
    """没有真实深度时只到这里：目标与风险情景，不推断成交与净收益。

    归一化研究没有委托，按最优一档含费成本折算张数，不受档位数量限制。
    """
    by_event, rows, stakes = {c.game.event_ticker: c for c in candidates}, {r.event_ticker: r for r in p.rows}, []
    planned: dict[str, list[int]] = {}
    for o in p.orders:
        x = planned.setdefault(o.event_ticker, [0, 0])
        x[0], x[1] = x[0] + o.count_e2, x[1] + o.hold_e6
    if p.budget_e6 is None:
        planned = {e: [floor(Fraction(r.target_e6 * 100, r.best_cost_e4 * 100)), r.target_e6] for e, r in rows.items() if r.target_e6}
    for e, (count, cost) in sorted(planned.items()):
        c = by_event[e]
        stakes.append(Stake(e, rows[e].team_id, c.game.game_day, count, cost, c.forecast.teams[rows[e].team_id].mid, c.forecast.p_void))
    costs = {e: cost for e, (_, cost) in planned.items()}
    games = {e: by_event[e].game for e in costs}
    return {
        "mode": "normalized" if p.budget_e6 is None else "budget", "unit_e6": UNIT_E6 if p.budget_e6 is None else None, "depth": depth,
        "opportunities": opportunities(p), "orders": [vars(o) for o in p.orders],
        "planned": group_cost(costs, {e: g.teams for e, g in games.items()}, {e: g.game_day for e, g in games.items()}),
        "stress": stress(stakes), "limits": list(LIMITS),
    }  # fmt: skip


def conditions(run) -> dict:
    """各分配须相同的全部条件：输入内容、事件流、现金、起止与步长、延迟、执行与成交假设、代码。只去掉分配方式，以及由它按同一规则推出的账户限额。"""
    out = plain(run.replay.manifest)
    del out["strategy"]["config"]["combine"]["allocator"]
    risk, derived = out["account"]["config"]["risk"], risk_config(run.config, "-", out["environment"])
    del risk["digest"]  # 含限额，下面另记
    if risk["limits"] == dict(derived.limits):
        risk["limits"] = "risk_config"
    return out


def settlement(ledger, held: dict[str, dict[str, list[Fill]]], precision_e6: int) -> list[dict]:
    """逐场结算，只取账本已入账的事实。held 为 比赛 → 市场 → 已入账成交，只买入、没有中途了结。

    pending 尚无结果；determined 结果已知但款未到，或更正后的差额未到，应收另列，不算实收；paid 已按最新一版结果到账。
    """
    outcomes, out = ledger.outcomes(), []
    for event, markets in sorted(held.items()):
        rows = []
        for ticker, fills in sorted(markets.items()):
            known, _ = outcomes.get(ticker, ((), ()))
            received = sum(v for e in ledger.entries if e.cause_id.startswith(f"{ticker}#") for a, v in e.legs if a == "cash_available")  # 含更正时的冲回
            settled = ticker not in ledger.positions()
            value = known[-1].yes_value_e4 if known else None
            gross = None if value is None else sum(f.count_e2 * (value if f.outcome_side == "yes" else 10_000 - value) for f in fills)
            due = None if gross is None else gross // precision_e6 * precision_e6 - received  # 到账按账户精度取整，与账本同式
            status = "pending" if value is None else "paid" if settled and not due else "determined"
            rows.append({"ticker": ticker, "status": status, "yes_value_e4": value, "received_e6": received, "due_e6": due})
        states = {r["status"] for r in rows}
        out.append({"event_ticker": event, "status": next(s for s in ("pending", "determined", "paid") if s in states), "received_e6": sum(r["received_e6"] for r in rows),
                    "due_e6": sum(r["due_e6"] or 0 for r in rows), "markets": rows})  # fmt: skip
    return out


def replayed(run) -> dict:
    """一次回放的完整结果。run 为 kqr.nba.scenario.Run。"""
    budget, ledger, decided = run.config.budget_e6, run.account.ledger, run.strategy.decided
    orders, cost, lots, held = [], defaultdict(int), defaultdict(lambda: [0, 0]), defaultdict(lambda: defaultdict(list))
    for r in run.venue.records():
        i = r.intent
        orders.append({
            "intent_id": i.intent_id, "event_ticker": i.market.event_ticker, "ticker": i.market.ticker, "outcome_side": i.outcome_side, "limit_yes_e4": i.limit_yes_e4, "count_e2": i.count_e2,
            "filled_e2": r.filled_e2, "cancelled_e2": i.count_e2 - r.filled_e2, "unfilled_depth_e2": r.unfilled_depth_e2, "unfilled_model_e2": r.unfilled_model_e2, "cause": r.cause,
            "book_evidence_id": r.book_evidence_id,
        })  # fmt: skip
    for fill, posting in ledger.accepted_fills().values():  # 只有入账成交才算买过；每笔按其委托当时的方向与预测归因
        event = decided[fill.intent_id][0].game.event_ticker
        cost[event] -= posting.cash_e6
        lots[fill.intent_id][0] += fill.count_e2
        lots[fill.intent_id][1] -= posting.cash_e6
        held[event][fill.ticker].append(fill)
    bought = [(x, *decided[x], *lots[x]) for x in decided if x in lots]  # 按决策先后
    games = {c.game.event_ticker: c.game for _, c, *_ in bought}  # 比赛日取最后一笔成交所依据的那次决策
    days = {e: g.game_day for e, g in games.items()}
    stakes = [Stake(c.game.event_ticker, team, days[c.game.event_ticker], n, paid, c.forecast.teams[team].mid, c.forecast.p_void) for _, c, team, n, paid in bought]
    asked, filled = sum(o["count_e2"] for o in orders), sum(o["filled_e2"] for o in orders)
    spent, cash, start, settled, by_day = sum(cost.values()), ledger.cash_totals(), run.account.external_flow_e6, settlement(ledger, held, run.account.config["precision_e6"]), defaultdict(int)
    for row in settled:
        row |= {"game_day": days[row["event_ticker"]], "cost_e6": cost[row["event_ticker"]], "net_e6": row["received_e6"] - cost[row["event_ticker"]] if row["status"] == "paid" else None}
        if row["net_e6"] is not None:
            by_day[row["game_day"]] += row["net_e6"]
    received, shared = sum(r["received_e6"] for r in settled), conditions(run)
    if start - spent + received != sum(cash.values()):
        raise ValueError("逐场支出与实收同账本现金对不上")
    return {
        "allocator": run.config.allocator, "synthetic": True, "inputs_sha256": digest(dict(run.replay.manifest["inputs"])), "trace_sha256": run.replay.trace_sha256,
        "conditions": shared, "conditions_sha256": digest(shared),
        "decisions": [{"at_ns": at, "opportunities": opportunities(p), "exposure": {k: dict(v) for k, v in p.exposure.items()}} for at, p in run.strategy.plans],
        "chances": chances([p for _, p in run.strategy.plans], run.config), "orders": orders,
        "summary": {
            "budget_e6": budget, "spent_e6": spent, "budget_used_ppm": share(spent, budget), "turnover_ppm": share(spent, budget), "orders": len(orders), "asked_e2": asked, "filled_e2": filled,
            "fill_rate_ppm": share(filled, asked), "cancelled_e2": asked - filled, "frozen_peak_e6": run.account.frozen_peak_e6, "locked_peak_e6": run.account.locked_peak_e6,
            "cash_start_e6": start, "received_e6": received, "due_e6": sum(r["due_e6"] for r in settled), "cash_end_e6": sum(cash.values()), "open_positions": ledger.positions(),
        },
        "exposure": group_cost(dict(cost), {e: g.teams for e, g in games.items()}, days),
        "attribution": [{"intent_id": x, "event_ticker": c.game.event_ticker, "team_id": team, "count_e2": n, "cost_e6": paid, "p_win": str(c.forecast.teams[team].mid), "p_void": str(c.forecast.p_void),
                         "forecast_generated_at_ns": c.forecast.generated_at_ns, "forecast_evidence_ids": list(c.forecast.evidence_ids), "forecast_available_refs": list(c.forecast.available_refs)} for x, c, team, n, paid in bought],
        "stress": {"valued": "at_decision", **stress(stakes)},  # 各笔成交按其委托决策时的预测，不随后来的预测重估
        "settlement": {"games": settled, "by_game_day_e6": dict(sorted(by_day.items()))},
        "certification_issues": ledger.certification_issues(), "limits": list(LIMITS),
    }  # fmt: skip


def _differing(a, b, at: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        return [x for k in sorted(a.keys() | b.keys()) for x in _differing(a.get(k), b.get(k), f"{at}.{k}" if at else k)]
    return [] if a == b else [at]


def comparison(reports: list[dict]) -> dict:
    """同样条件下三种分配并列。除分配方式外有任何不同即拒绝，并指出哪里不同。"""
    names = [r["allocator"] for r in reports]
    if len(set(names)) != len(names):
        raise ValueError(f"分配方式重复，不能并列: {names}")
    if differ := sorted({x for r in reports for x in _differing(reports[0]["conditions"], r["conditions"])}):
        raise ValueError(f"条件不同，不能并列比较: {', '.join(differ)}")
    keys = ("spent_e6", "turnover_ppm", "fill_rate_ppm", "frozen_peak_e6", "locked_peak_e6")
    return {r["allocator"]: {"chances": r["chances"], **{k: r["summary"][k] for k in keys}, "largest_game_share_of_day_ppm": r["exposure"]["largest_game_share_of_day_ppm"], "all_lose_e6": r["stress"]["all_lose_e6"],
                             "expected_after_shock_e6": r["stress"]["expected_after_shock_e6"]} for r in reports}  # fmt: skip
