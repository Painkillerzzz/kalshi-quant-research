"""组合报告：机会集合、目标、成交、资金与风险情景。

金额 e6，数量 e2。回放结果只来自合成输入，结算一节用于核对资金闭合，不是收益结论。没有独立性假设。
"""

from collections import Counter, defaultdict
from fractions import Fraction
from math import floor

from kqr.core.canonical import digest
from kqr.nba.combine import KINDS, PPM, UNIT_E6, Candidate, Config, Plan, Stake, original_day, stress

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


def replayed(run) -> dict:
    """一次回放的完整结果。run 为 kqr.nba.scenario.Run。"""
    budget, ledger, strategy = run.config.budget_e6, run.account.ledger, run.strategy
    orders, cost, count = [], defaultdict(int), defaultdict(int)
    posted = ledger.accepted_fills()
    for r in run.venue.records():
        i = r.intent
        orders.append({
            "intent_id": i.intent_id, "event_ticker": i.market.event_ticker, "ticker": i.market.ticker, "outcome_side": i.outcome_side, "limit_yes_e4": i.limit_yes_e4, "count_e2": i.count_e2,
            "filled_e2": r.filled_e2, "cancelled_e2": i.count_e2 - r.filled_e2, "unfilled_depth_e2": r.unfilled_depth_e2, "unfilled_model_e2": r.unfilled_model_e2, "cause": r.cause,
            "book_evidence_id": r.book_evidence_id,
        })  # fmt: skip
    event_of = {o["intent_id"]: o["event_ticker"] for o in orders}
    for fill, posting in posted.values():
        cost[event_of[fill.intent_id]] -= posting.cash_e6
        count[event_of[fill.intent_id]] += fill.count_e2
    games, backed = {e: c.game for e, c in strategy.candidates.items()}, {}
    for _, p in strategy.plans:
        for o in p.orders:
            if backed.setdefault(o.event_ticker, o.team_id) != o.team_id:
                raise ValueError(f"{o.event_ticker} 买过两个方向")
    stakes, settled = [], []
    for e in sorted(cost):
        g, f = games[e], strategy.candidates[e].forecast
        stakes.append(Stake(e, backed[e], g.game_day, count[e], cost[e], f.teams[backed[e]].mid, f.p_void))
        got = sum(x.count_e2 * (v if x.outcome_side == "yes" else 10_000 - v) for x, _ in posted.values() if event_of[x.intent_id] == e for v in [run.results[x.ticker]])
        settled.append({"event_ticker": e, "game_day": g.game_day, "cost_e6": cost[e], "payout_e6": got, "net_e6": got - cost[e]})
    asked, filled = sum(o["count_e2"] for o in orders), sum(o["filled_e2"] for o in orders)
    spent, cash = sum(cost.values()), ledger.cash_totals()
    by_day = defaultdict(int)
    for row in settled:
        by_day[row["game_day"]] += row["net_e6"]
    return {
        "allocator": run.config.allocator, "synthetic": True, "inputs_sha256": digest(dict(run.replay.manifest["inputs"])), "trace_sha256": run.replay.trace_sha256,
        "decisions": [{"at_ns": at, "opportunities": opportunities(p), "exposure": {k: dict(v) for k, v in p.exposure.items()}} for at, p in strategy.plans],
        "chances": chances([p for _, p in strategy.plans], run.config), "orders": orders,
        "summary": {
            "budget_e6": budget, "spent_e6": spent, "budget_used_ppm": share(spent, budget), "turnover_ppm": share(spent, budget), "orders": len(orders), "asked_e2": asked, "filled_e2": filled,
            "fill_rate_ppm": share(filled, asked), "cancelled_e2": asked - filled, "frozen_peak_e6": run.account.frozen_peak_e6, "locked_peak_e6": run.account.locked_peak_e6,
            "cash_end_e6": sum(cash.values()), "open_positions": ledger.positions(),
        },
        "exposure": group_cost(dict(cost), {e: g.teams for e, g in games.items()}, {e: games[e].game_day for e in cost}),
        "stress": stress(stakes), "settlement": {"games": settled, "by_game_day_e6": dict(sorted(by_day.items()))},
        "certification_issues": ledger.certification_issues(), "limits": list(LIMITS),
    }  # fmt: skip


def comparison(reports: list[dict]) -> dict:
    """同一输入下三种分配并列。输入不同即拒绝，不能比较。"""
    if len({r["inputs_sha256"] for r in reports}) != 1 or len({r["summary"]["budget_e6"] for r in reports}) != 1:
        raise ValueError("输入或预算不同，不能并列比较")
    keys = ("spent_e6", "turnover_ppm", "fill_rate_ppm", "frozen_peak_e6", "locked_peak_e6")
    return {r["allocator"]: {"chances": r["chances"], **{k: r["summary"][k] for k in keys}, "largest_game_share_of_day_ppm": r["exposure"]["largest_game_share_of_day_ppm"], "all_lose_e6": r["stress"]["all_lose_e6"],
                             "expected_after_shock_e6": r["stress"]["expected_after_shock_e6"]} for r in reports}  # fmt: skip
