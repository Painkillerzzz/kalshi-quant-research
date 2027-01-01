"""跨场组合：同一时刻的全部场次，在同一预算与同一组限额下分配。纯函数，不读时钟，不下单。

一场比赛是一个支付状态。看好甲队可以买甲队市场的 YES，也可以买乙队市场的 NO，两者输赢完全相同：
合并为同一方向计算敞口，不算两份分散。两个市场的占用照实相加，不假设交易所会抵扣抵押。

相关性没有证据，不假设各场独立：限额一律按同组全部输光计，另以共同不利冲击给出情景。
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from fractions import Fraction
from math import ceil

from kqr.ledger.book import PRECISIONS_E6
from kqr.ledger.fees import model_fee
from kqr.ledger.types import own_price_e4
from kqr.nba.fixtures import Game, event_day
from kqr.nba.forecasts import GameForecast

PPM = 1_000_000
UNIT_E6 = 10**12  # 没有预算时，以一个固定单位作归一化，只有占比有意义
ALLOCATORS = ("flat", "equal", "risk_limited")
KINDS = ("game", "team", "day", "original_day", "total")  # 改期的场次同时占用当时所知赛日与原定赛日两组的限额，账户一侧同此
Level = tuple[int, int]


@dataclass(frozen=True)
class Config:
    """全部取自私有配置，没有默认值。budget_e6 为空即只做无资金的归一化研究，不产生委托。"""

    allocator: str
    budget_e6: int | None
    min_edge_e4: int  # 概率下限减去含费成本，至少这么多
    kelly_ppm: int
    game_cap_ppm: int  # 以下四项为占预算的比例
    team_cap_ppm: int
    day_cap_ppm: int
    total_cap_ppm: int

    def __post_init__(self):
        if self.allocator not in ALLOCATORS:
            raise ValueError(f"分配方式须为 {ALLOCATORS}")
        for f in fields(self)[1:]:
            v = getattr(self, f.name)
            if f.name == "budget_e6" and v is None:
                continue
            if type(v) is not int or not 0 <= v or f.name.endswith("ppm") and v > PPM or f.name == "min_edge_e4" and v > 10_000:
                raise ValueError(f"{f.name} 不合法: {v!r}")

    @classmethod
    def load(cls, raw: dict) -> "Config":
        names = {f.name for f in fields(cls)}
        if not isinstance(raw, dict) or set(raw) != names:
            raise ValueError(f"须恰好给出 {', '.join(sorted(names))}")
        return cls(**raw)


def check_units(step_e2: int, precision_e6: int) -> None:
    """数量步长与账户现金精度是两回事，各自核对。精度只收账本支持的取值。布尔值与小数都不算整数。"""
    if type(step_e2) is not int or step_e2 <= 0:
        raise ValueError(f"数量步长须为正整数: {step_e2!r}")
    if type(precision_e6) is not int or precision_e6 not in PRECISIONS_E6:
        raise ValueError(f"账户精度须为 {PRECISIONS_E6} 之一: {precision_e6!r}")


def check_cash(cash_e6: Mapping[int, int]) -> None:
    if not isinstance(cash_e6, Mapping) or any(type(x) is not int or x < 0 for row in cash_e6.items() for x in row):
        raise ValueError("各分片现金须为 {非负整数分片: 非负整数金额}")


@dataclass(frozen=True)
class Leg:
    """一个市场的可买一侧，由优到劣。reason 不为空即不可用，例如盘口过期；不以另一侧的深度代替。"""

    ticker: str
    outcome_side: str
    levels: tuple[Level, ...] = ()
    reason: str | None = None

    def __post_init__(self):
        if self.outcome_side not in ("yes", "no"):
            raise ValueError(f"买入方向不合法: {self.outcome_side!r}")
        if any(type(x) is not int or x <= 0 for level in self.levels for x in level) or any(price >= 10_000 for price, _ in self.levels):
            raise ValueError(f"{self.ticker} 的档位不合法")
        costs = [own_price_e4(self.outcome_side, price) for price, _ in self.levels]
        if any(a >= b for a, b in zip(costs, costs[1:])):
            raise ValueError(f"{self.ticker} 的档位须由优到劣且价格不重复")


@dataclass(frozen=True)
class Candidate:
    game: Game
    forecast: GameForecast
    legs: Mapping[str, tuple[Leg, ...]]  # 看好的球队 → 各种买法
    taker_rate: Fraction

    def __post_init__(self):
        if not isinstance(self.taker_rate, Fraction) or self.taker_rate < 0:
            raise ValueError(f"费率不合法: {self.taker_rate!r}")


@dataclass(frozen=True)
class Holding:
    """已有持仓，含已不能再入样的场次：仍占预算与限额。"""

    event_ticker: str
    team_id: str  # 看好的球队
    teams: tuple[str, str]
    game_day: str
    exchange_index: int
    cost_e6: int

    def __post_init__(self):
        if type(self.cost_e6) is not int or self.cost_e6 < 0:
            raise ValueError(f"持仓成本须为非负整数: {self.cost_e6!r}")


@dataclass(frozen=True)
class Order:
    event_ticker: str
    team_id: str
    ticker: str
    outcome_side: str
    limit_yes_e4: int
    count_e2: int
    hold_e6: int  # 限价全部成交时的最大占用，与账本的预留同式


@dataclass(frozen=True)
class Row:
    """机会集合的一行，每场恰有一行。reason 为空才有目标。"""

    event_ticker: str
    reason: str | None
    team_id: str | None = None
    edge_e4: int | None = None  # 向下取整，仅供展示；比较用精确值
    best_cost_e4: int | None = None  # 含费
    desired_e6: int = 0  # 限额之前
    target_e6: int = 0  # 限额之后、深度之前，不含已有持仓
    planned_e6: int = 0  # 委托的最大占用
    held_e6: int = 0
    bound_by: tuple[str, ...] = ()
    unusable_legs: tuple[tuple[str, str, str], ...] = ()


@dataclass(frozen=True)
class Plan:
    rows: tuple[Row, ...]
    orders: tuple[Order, ...]
    budget_e6: int | None
    exposure: Mapping[str, Mapping[str, int]]  # 含已有持仓与委托的最大占用，按 KINDS
    exploratory: bool  # 有候选的概率没有首次可用证据。此时必无预算，也没有委托


def hold_e6(rate: Fraction, outcome_side: str, limit_yes_e4: int, count_e2: int, step_e2: int, precision_e6: int) -> int:
    """与账本预留一致：本金、费用，以及逐笔成交可能的舍入。"""
    check_units(step_e2, precision_e6)
    return ceil(count_e2 * own_price_e4(outcome_side, limit_yes_e4) + model_fee(rate, limit_yes_e4, count_e2) + (count_e2 // step_e2 + 1) * precision_e6)


def unit_cost(rate: Fraction, outcome_side: str, yes_price_e4: int) -> Fraction:
    """每张含费成本，美元。"""
    return Fraction(own_price_e4(outcome_side, yes_price_e4) * 100 + model_fee(rate, yes_price_e4, 100), PPM)


def _check_times(found: list[Candidate], at_ns: int) -> None:
    """决策时刻须能解释每一份输入：概率已生成且已可用，比赛尚未开始。数据截止不晚于生成、生成不晚于可用由 GameForecast 保证。"""
    if type(at_ns) is not int or at_ns <= 0:
        raise ValueError(f"决策时刻须为正整数纳秒: {at_ns!r}")
    for c in found:
        f, e = c.forecast, c.game.event_ticker
        if max(f.generated_at_ns, f.available_at_ns or 0) > at_ns:
            raise ValueError(f"{e} 的概率在决策时刻还不可用")
        if c.game.start_ns <= at_ns:
            raise ValueError(f"{e} 在决策时刻已经开赛")


def _check_sides(found: list[Candidate], holdings: list[Holding]) -> None:
    """概率、球队、市场与方向须指同一场的同一侧：看好一队只能买它自己市场的 YES 或对手市场的 NO，各至多一次。可以缺买法，不可错买法。"""
    used: list[str] = []
    for c in found:
        g, e = c.game, c.game.event_ticker
        if len(set(g.teams)) != 2 or g.away_ticker == g.home_ticker:
            raise ValueError(f"{e} 须为两支不同的球队、两个不同的市场")
        if c.forecast.fixture_id != g.fixture_id or set(c.forecast.teams) != set(g.teams):
            raise ValueError(f"{e} 的概率不属于这一场")
        if set(c.legs) != set(g.teams):
            raise ValueError(f"{e} 的买法须恰按两队列出")
        for team, legs in c.legs.items():
            other = next(t for t in g.teams if t != team)
            sides = [(x.ticker, x.outcome_side) for x in legs]
            if len(set(sides)) != len(sides) or not set(sides) <= {(g.ticker_of(team), "yes"), (g.ticker_of(other), "no")}:
                raise ValueError(f"{e} 看好 {team} 的买法与支付不符或重复: {sides}")
        used += [g.fixture_id, g.away_ticker, g.home_ticker]
    if len(set(used)) != len(used):
        raise ValueError("不同场次用了同一赛程或同一市场")
    owners = {c.game.event_ticker: (set(c.game.teams), c.game.game_day, c.game.exchange_index) for c in found}
    for h in holdings:  # 同一场的多笔持仓须彼此一致，已不在候选里的场次也一样，否则同一份敞口会分散到不同的组
        mine = set(h.teams), h.game_day, h.exchange_index
        if h.team_id not in h.teams or len(h.teams) != 2 or len(mine[0]) != 2 or owners.setdefault(h.event_ticker, mine) != mine:
            raise ValueError(f"{h.event_ticker} 的持仓球队、赛日或分片与场次不符，或彼此矛盾")


def _usable(c: Candidate, team: str, min_edge_e4: int) -> list[tuple[Fraction, Leg]]:
    """(该买法的最优含费成本, 只留仍有优势的各档)，由便宜到贵。异常结算的所得未知，按零计，所以直接用已扣除它的胜率下限。"""
    out, low = [], c.forecast.teams[team].low
    for leg in c.legs[team]:
        kept = tuple(x for x in leg.levels if low - unit_cost(c.taker_rate, leg.outcome_side, x[0]) >= Fraction(min_edge_e4, 10_000))
        if not leg.reason and kept:
            out.append((unit_cost(c.taker_rate, leg.outcome_side, kept[0][0]), Leg(leg.ticker, leg.outcome_side, kept)))
    return sorted(out, key=lambda x: (x[0], x[1].ticker))


def _sized(leg: Leg, rate: Fraction, room_e6: int, step_e2: int, precision_e6: int) -> tuple[int, int, int] | None:
    """一张委托的 (限价, 数量, 最大占用)。占用按限价算，越往深处吃每张占用越多，取能买到最多张的那一档；相同取较优价。"""
    best, depth = None, 0
    for price, public in leg.levels:
        depth += public
        low, high = 0, depth // step_e2 + 1
        while high - low > 1:
            mid = (low + high) // 2
            low, high = (mid, high) if hold_e6(rate, leg.outcome_side, price, mid * step_e2, step_e2, precision_e6) <= room_e6 else (low, mid)
        if low and (best is None or low * step_e2 > best[1]):
            best = price, low * step_e2, hold_e6(rate, leg.outcome_side, price, low * step_e2, step_e2, precision_e6)
    return best


def original_day(event: str, day: str) -> str:
    """原定赛日，取自事件代码，不随改期而变。代码里读不出日期的按所知赛日。"""
    return str(event_day(event) or day)


def _groups(event: str, teams: Iterable[str], day: str) -> list[tuple[str, str]]:
    return [("game", event), *(("team", t) for t in sorted(teams)), ("day", day), ("original_day", original_day(event, day)), ("total", "all")]


def plan(candidates: Iterable[Candidate], excluded: Mapping[str, str], holdings: Iterable[Holding], config: Config, *, at_ns: int, cash_e6: Mapping[int, int], step_e2: int, precision_e6: int) -> Plan:
    """at_ns 为决策时刻，当时还不可用的输入一律拒绝。excluded 为已判定不可入样的比赛与原因，照样列入机会集合。结果与各输入的次序无关。"""
    check_units(step_e2, precision_e6)
    check_cash(cash_e6)
    found = sorted(candidates, key=lambda c: c.game.event_ticker)
    # 先于排名与分配，也不看分配方式：入样资格不因对照组而异。零预算同样算带预算
    if (exploratory := any(c.forecast.exploratory for c in found)) and config.budget_e6 is not None:
        raise ValueError("概率的首次可用时刻没有证据，只能做不带预算的归一化研究")
    holdings = sorted(holdings, key=lambda h: (h.event_ticker, h.team_id, h.cost_e6))
    names = [c.game.event_ticker for c in found]
    if len(set(names)) != len(names) or set(names) & set(excluded):
        raise ValueError("同一场比赛出现多次")
    _check_times(found, at_ns)
    _check_sides(found, holdings)
    base = UNIT_E6 if config.budget_e6 is None else config.budget_e6
    held: dict[tuple[str, str], int] = {}
    sides: dict[str, set[str]] = {}
    for h in holdings:
        sides.setdefault(h.event_ticker, set()).add(h.team_id)
        for g in _groups(h.event_ticker, h.teams, h.game_day):
            held[g] = held.get(g, 0) + h.cost_e6
    rows = {e: Row(e, reason, held_e6=held.get(("game", e), 0)) for e, reason in excluded.items()}
    chosen: dict[str, tuple[Candidate, str, list[tuple[Fraction, Leg]], Fraction]] = {}
    for c in found:
        e = c.game.event_ticker
        broken = tuple(sorted({(x.ticker, x.outcome_side, x.reason) for legs in c.legs.values() for x in legs if x.reason}))
        options = [(c.forecast.teams[t].low - legs[0][0], t, legs) for t in sorted(c.game.teams) if (legs := _usable(c, t, config.min_edge_e4))]
        mine = held.get(("game", e), 0)
        if config.allocator == "flat":
            rows[e] = Row(e, "flat", held_e6=mine, unusable_legs=broken)
        elif not options:
            dead = all(x.reason or not x.levels for legs in c.legs.values() for x in legs)
            rows[e] = Row(e, "no_usable_book" if dead else "no_edge", held_e6=mine, unusable_legs=broken)
        else:
            edge, team, legs = max(options, key=lambda o: o[0])  # 相同时取标识较小者
            if sides.get(e, {team}) != {team}:
                rows[e] = Row(e, "opposite_held", held_e6=mine, unusable_legs=broken)  # 反向买入只会锁定费用，不当作分散
                continue
            rows[e] = Row(e, None, team, edge.numerator * 10_000 // edge.denominator, ceil(legs[0][0] * 10_000), held_e6=mine, unusable_legs=broken)
            chosen[e] = c, team, legs, edge
    wanted = _desired(chosen, config, base)
    amounts = {e: max(Fraction(0), want - held.get(("game", e), 0)) for e, want in wanted.items()}
    bound: dict[str, list[str]] = {e: [] for e in chosen}
    for (kind, name), room in _rooms(chosen, held, config, base, cash_e6):
        inside = [e for e, (c, *_) in chosen.items() if kind == "shard" and str(c.game.exchange_index) == name or (kind, name) in _groups(e, c.game.teams, c.game.game_day)]
        asked = sum(amounts[e] for e in inside)
        if asked > max(room, 0):  # 同组按比例缩减。后面的缩减只会更小，不破坏前面已满足的限额
            for e in inside:
                amounts[e] = amounts[e] * max(room, 0) / asked
                bound[e].append(kind)
    orders = []
    for e, (c, team, legs, _) in chosen.items():
        left = int(amounts[e])
        rows[e] = Row(**{**vars(rows[e]), "desired_e6": int(wanted[e]), "target_e6": left, "bound_by": tuple(dict.fromkeys(bound[e]))})
        if config.budget_e6 is None:
            continue
        for _, leg in legs:
            if sized := _sized(leg, c.taker_rate, left, step_e2, precision_e6):
                orders.append(Order(e, team, leg.ticker, leg.outcome_side, *sized))
                left -= sized[2]
        planned = int(amounts[e]) - left
        rows[e] = Row(**{**vars(rows[e]), "planned_e6": planned, "reason": None if planned else "below_one_step" if int(wanted[e]) > rows[e].held_e6 and rows[e].target_e6 else "at_limit"})
    exposure = {kind: {} for kind in KINDS}
    extra = {(g, e): rows[e].planned_e6 for e, (c, *_) in chosen.items() for g in _groups(e, c.game.teams, c.game.game_day)}
    for (kind, name), v in [*held.items(), *((g, v) for (g, _), v in extra.items())]:
        exposure[kind][name] = exposure[kind].get(name, 0) + v
    return Plan(tuple(rows[e] for e in sorted(rows)), tuple(orders), config.budget_e6, {k: dict(sorted(v.items())) for k, v in exposure.items()}, exploratory)


def _desired(chosen, config: Config, base: int) -> dict[str, Fraction]:
    """每场的目标占用，含已有持仓。等额只看预算与场数；风险受限按保守胜率的部分凯利。"""
    if config.allocator == "equal":
        return {e: Fraction(base * config.total_cap_ppm, PPM * len(chosen)) for e in chosen}
    return {e: base * Fraction(config.kelly_ppm, PPM) * edge / (1 - legs[0][0]) for e, (_, _, legs, edge) in chosen.items()}


def _rooms(chosen, held, config: Config, base: int, cash_e6: Mapping[int, int]) -> list[tuple[tuple[str, str], Fraction]]:
    """各组还能新增多少。等额对照只受总额与现金约束，用来显示集中度限额的作用。"""
    caps = {"total": config.total_cap_ppm}
    if config.allocator == "risk_limited":
        caps |= {"game": config.game_cap_ppm, "team": config.team_cap_ppm, "day": config.day_cap_ppm, "original_day": config.day_cap_ppm}
    groups = {g for e, (c, *_) in chosen.items() for g in _groups(e, c.game.teams, c.game.game_day) if g[0] in caps}
    out = [(g, Fraction(base * caps[g[0]], PPM) - held.get(g, 0)) for g in sorted(groups, key=lambda g: (KINDS.index(g[0]), g[1]))]
    if config.budget_e6 is not None:
        out += [(("shard", str(s)), Fraction(cash_e6.get(s, 0))) for s in sorted({c.game.exchange_index for c, *_ in chosen.values()})]
    return out


# ---- 风险情景 ----


@dataclass(frozen=True)
class Stake:
    """一场的持仓，看好 team_id。同一场依据不同预测分次买入的，各为一项。"""

    event_ticker: str
    team_id: str
    game_day: str
    count_e2: int
    cost_e6: int
    p_win: Fraction
    p_void: Fraction


def stress(stakes: Iterable[Stake], shocks_ppm: tuple[int, ...] = (50_000, 100_000, 200_000)) -> dict:
    """盈亏情景，e6，负数为亏损，成本已含费用。不含任何独立性假设。

    最坏为全部输光：各场方向不同也可能同时看错。冲击为各场胜率同时降低同样的幅度；期望对各场可加，不需要相关性。
    公允价事先未知，给出按零与按一半两种，期望一项按零计。
    """
    rows = sorted(stakes, key=lambda s: (s.event_ticker, s.team_id))
    if len({s.event_ticker for s in rows}) != len({(s.event_ticker, s.team_id) for s in rows}):
        raise ValueError("同一场不得有两个方向")
    cost, by_day = sum(s.cost_e6 for s in rows), {}
    for s in rows:
        for day in (("day", s.game_day), ("original_day", original_day(s.event_ticker, s.game_day))):  # 两种归法取较坏的一天
            by_day[day] = by_day.get(day, 0) - s.cost_e6
    expected = lambda cut: int(sum(max(Fraction(0), s.p_win - cut) * s.count_e2 * 10_000 - s.cost_e6 for s in rows) // 1)  # noqa: E731
    return {
        "all_lose_e6": -cost, "worst_day_e6": min(by_day.values(), default=0), "all_win_e6": sum(s.count_e2 * 10_000 for s in rows) - cost,
        "all_void_at_zero_e6": -cost, "all_void_at_half_e6": sum(s.count_e2 * 5_000 for s in rows) - cost,
        "expected_e6": expected(Fraction(0)), "expected_after_shock_e6": {str(x): expected(Fraction(x, PPM)) for x in shocks_ppm},
    }  # fmt: skip
