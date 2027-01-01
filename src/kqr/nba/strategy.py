"""把跨场组合接到回放、风控与账本。只用于模拟。

策略只经可见状态取数：每个决策时刻取同一时刻的全部场次，合成一份计划，再转为立即成交否则撤销的委托。
委托在途时不再决策，所以同一笔现金不会分配两次；真正的冻结与限额仍由账户一侧独立执行。
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from fractions import Fraction

from kqr.core.visibility import Answer
from kqr.ledger.fees import terms_as_of
from kqr.ledger.types import Intent, MarketRef
from kqr.nba.combine import Candidate, Config, Holding, Leg, Plan, check_units, plan
from kqr.nba.fixtures import EASTERN, SERIES, EntryPolicy, Game, NbaCatalog, event_day
from kqr.nba.forecasts import ForecastTable
from kqr.oms.ports import Scopes
from kqr.oms.replay_account import ReplayAccount, View
from kqr.oms.risk import RiskConfig
from kqr.replay.api import Clock, Decision, VisibleState

NS = 10**9
PAYOUT = "binary_1usd"


@dataclass(frozen=True)
class Execution:
    """账户与执行的设定，同样取自配置。"""

    step_e2: int
    precision_e6: int
    validity_ns: int = 5 * NS
    max_book_age_ns: int = 60 * NS
    max_forecast_age_ns: int | None = None

    def __post_init__(self):
        check_units(self.step_e2, self.precision_e6)
        if any(type(v) is not int or v <= 0 for v in (self.validity_ns, self.max_book_age_ns)) or self.max_forecast_age_ns is not None and (type(self.max_forecast_age_ns) is not int or self.max_forecast_age_ns <= 0):
            raise ValueError("时限须为正整数纳秒")


class NbaSource:
    """(环境, "nba", "events") 与 (环境, "nba", "entry"|"day", 比赛)，以及 (环境, "nba", "owner", 市场)。"""

    def __init__(self, catalog: NbaCatalog, policy: EntryPolicy):
        self.catalog, self.policy = catalog, policy

    def as_of(self, entity, decision_time_ns, *, max_age_ns, min_tier="V2") -> Answer:
        what, *rest = entity[2:]
        if what == "events":
            return Answer(self.catalog.events(decision_time_ns))
        if what == "entry":
            return Answer(self.catalog.entry(rest[0], decision_time_ns, self.policy))
        if what == "owner":
            return self.catalog.owner_at(rest[0], decision_time_ns)
        return Answer(str(self.catalog.known_day(rest[0], decision_time_ns)))


class ForecastSource:
    """(环境, "forecast", 比赛)。不可入样的比赛没有概率。"""

    def __init__(self, table: ForecastTable, catalog: NbaCatalog, policy: EntryPolicy):
        self.table, self.catalog, self.policy = table, catalog, policy

    def as_of(self, entity, decision_time_ns, *, max_age_ns, min_tier="V2") -> Answer:
        game = self.catalog.entry(entity[2], decision_time_ns, self.policy).game
        return self.table.forecast(game, decision_time_ns, max_age_ns=max_age_ns) if game else Answer(reason="not_yet_available")


class FeeSource:
    """(环境, "fee", 比赛)：委托有效期内最高的吃单费率。"""

    def __init__(self, fees, environment: str, execution: Execution):
        self.fees, self.environment, self.x = fees, environment, execution

    def as_of(self, entity, decision_time_ns, *, max_age_ns, min_tier="V2") -> Answer:
        t = decision_time_ns
        terms = terms_as_of(self.fees, self.environment, SERIES, entity[2], t, t + self.x.validity_ns, t, self.x.precision_e6)
        return Answer(max(Fraction(x.taker_rate) for x in terms)) if terms else Answer(reason="not_yet_available")


@dataclass(frozen=True)
class Snapshot(View):
    cost_e6: Mapping[str, int]
    """各市场未了结持仓已付出的现金，含费用，即全部输光时的损失。"""


class PortfolioAccount(ReplayAccount):
    """另给出持仓成本，并记录冻结与占用的峰值。分组随账户时钟取当时所知，与同一时刻的计划用同一份赛程。"""

    frozen_peak_e6 = locked_peak_e6 = 0

    def __init__(self, path, *, catalog: NbaCatalog, **kw):
        super().__init__(path, scopes=lambda ticker: scopes(catalog, ticker, self._now), **kw)
        self.oms.account.position_costs_e6 = self.paid_e6  # 风控默认的持仓成本不含已付费用，比计划松；改用同一口径

    def paid_e6(self) -> dict[str, int]:
        """各市场现有持仓已付出的现金，含费用。本策略只买入并持有到结算，没有中途了结。"""
        paid = dict.fromkeys(self.ledger.positions(), 0)
        for x in self.ledger.postings().values():
            if x.ticker in paid:
                paid[x.ticker] -= x.cash_e6
        return paid

    def _peak(self) -> None:
        frozen = sum(self.ledger.shard(s).reserved_e6 for s in self.ledger.cash_totals())
        self.frozen_peak_e6 = max(self.frozen_peak_e6, frozen)
        self.locked_peak_e6 = max(self.locked_peak_e6, frozen + sum(self.ledger.max_loss().values()))

    def view(self, now_ns: int) -> Snapshot:
        base = super().view(now_ns)
        return Snapshot(base.available_e6, base.positions, base.live_orders, self.paid_e6())

    def on_intents(self, intents, now_ns):
        out = super().on_intents(intents, now_ns)
        self._peak()
        return out

    def on_report(self, report, now_ns):
        out = super().on_report(report, now_ns)
        self._peak()
        return out


def scopes(catalog: NbaCatalog, ticker: str, now_ns: int) -> Scopes | None:
    """风控的两个分组都用于赛日：station_day 为当时所知赛日，underlying 为原定赛日，两者同时受限。当时认不出或归属有矛盾的市场没有分组，即拒绝。"""
    event, _ = catalog.owner_at(ticker, now_ns).value or (None, None)
    return Scopes(event, f"NBA:{catalog.known_day(event, now_ns)}", f"NBA:{event_day(event)}") if event and event_day(event) else None


def risk_config(config: Config, account: str, environment: str) -> RiskConfig:
    """账户一侧的独立上限，由同一份配置换算。持仓按零估值，亏损停机设在预算之外，否则正常建仓即触发停机。"""
    b = config.budget_e6 or 0
    cap = lambda ppm: b * ppm // 1_000_000  # noqa: E731
    limited = config.allocator == "risk_limited"
    game, day = (cap(config.game_cap_ppm), cap(config.day_cap_ppm)) if limited else (b, b)
    return RiskConfig([account], [environment], False, EASTERN, {
        "order_e6": game, "market_e6": game, "event_e6": game, "station_day_e6": day, "underlying_e6": day, "account_e6": cap(config.total_cap_ppm),
        "inflight_e6": cap(config.total_cap_ppm), "inflight_orders": 1000, "daily_loss_e6": b + 1, "drawdown_e6": b + 1,
    })  # fmt: skip


class PortfolioStrategy:
    """plans 为 (决策时刻, 计划)，供报告使用，不影响决策。"""

    strategy_id, version = "nba_cross_game", "1"

    def __init__(self, environment: str, config: Config, execution: Execution, policy: EntryPolicy):
        self.environment, self.c, self.x, self.policy = environment, config, execution, policy
        self.config = {"combine": asdict(config), "execution": asdict(execution), "entry": asdict(policy)}
        self.plans: list[tuple[int, Plan]] = []
        self.decided: dict[str, tuple[Candidate, str]] = {}  # 委托标识 → (所依据的候选, 看好的球队)，此后的决策不改写
        self._of: dict[str, tuple[Game, str]] = {}  # 市场 → (比赛, 该市场的球队)，只记下过单的

    def decide(self, clock: Clock, state: VisibleState, account: Snapshot, params: Mapping) -> Decision:
        if account.live_orders:
            return Decision.abstain("orders_in_flight")
        holdings = self._holdings(state, account)
        if holdings is None:
            return Decision.abstain("holding_unmapped")
        found, excluded = self._slate(state)
        p = plan(found, excluded, holdings, self.c, at_ns=clock.now_ns, cash_e6=account.available_e6, step_e2=self.x.step_e2, precision_e6=self.x.precision_e6)
        self.plans.append((clock.now_ns, p))
        if not p.orders:
            return Decision.abstain("no_target")
        by_event, intents = {c.game.event_ticker: c for c in found}, []
        for o in p.orders:
            c = by_event[o.event_ticker]
            self._of[o.ticker] = c.game, next(t for t in c.game.teams if c.game.ticker_of(t) == o.ticker)
            until = min(clock.now_ns + self.x.validity_ns, c.game.start_ns - 1)
            ref = MarketRef(o.ticker, o.event_ticker, SERIES, c.game.exchange_index, self.x.step_e2, PAYOUT)
            intent_id = f"{self.strategy_id}:{clock.decision_index}:{o.ticker}"
            self.decided[intent_id] = c, o.team_id
            intents.append(Intent(self.environment, intent_id, self.strategy_id, ref, o.outcome_side, o.limit_yes_e4, o.count_e2, "ioc",
                                  clock.now_ns, until, tuple(dict.fromkeys((*c.forecast.evidence_ids, *c.forecast.available_refs, *c.game.evidence_ids))), None))  # fmt: skip
        return Decision.submit(*intents)

    def _holdings(self, state, account: Snapshot) -> list[Holding] | None:
        out = []
        for ticker, count in account.positions.items():
            game, team = self._of.get(ticker, (None, None))
            if game is None or state.as_of((self.environment, "nba", "owner", ticker), max_age_ns=None).value != (game.event_ticker, team):
                return None  # 来历不明，或比赛与球队的归属已有矛盾的持仓，敞口算不出就不加仓
            backed = team if count > 0 else next(t for t in game.teams if t != team)
            day = state.as_of((self.environment, "nba", "day", game.event_ticker), max_age_ns=None)
            out.append(Holding(game.event_ticker, backed, game.teams, day.value, game.exchange_index, account.cost_e6[ticker]))
        return out

    def _slate(self, state) -> tuple[list[Candidate], dict[str, str]]:
        found, excluded, env = [], {}, self.environment
        for event in state.as_of((env, "nba", "events"), max_age_ns=None).value:
            entry = state.as_of((env, "nba", "entry", event), max_age_ns=None).value
            if entry.reason:
                excluded[event] = entry.reason
                continue
            forecast = state.as_of((env, "forecast", event), max_age_ns=self.x.max_forecast_age_ns)
            rate = state.as_of((env, "fee", event), max_age_ns=None)
            if not forecast.ok or not rate.ok:
                excluded[event] = f"forecast_{forecast.reason}" if not forecast.ok else "fee_unknown"
                continue
            if forecast.value.exploratory:
                excluded[event] = "forecast_exploratory"  # 首次可用只是假定的概率不进入回放
                continue
            books = {t: state.as_of((env, "book", entry.game.ticker_of(t)), max_age_ns=self.x.max_book_age_ns) for t in entry.game.teams}
            found.append(Candidate(entry.game, forecast.value, legs(entry.game, books), rate.value))
        return found, excluded


def legs(game: Game, books: Mapping[str, Answer]) -> dict[str, tuple[Leg, ...]]:
    """看好一队有两种买法：买它自己市场的 YES，或买对手市场的 NO。两者各用各的盘口。"""
    out = {}
    for team in game.teams:
        other = next(t for t in game.teams if t != team)
        own, against = books[team], books[other]
        out[team] = (
            Leg(game.ticker_of(team), "yes", own.value.asks if own.ok else (), own.reason),
            Leg(game.ticker_of(other), "no", against.value.bids if against.ok else (), against.reason),
        )
    return out
