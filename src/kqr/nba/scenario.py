"""三场同日的合成验收场景：两场时间重叠，一场买入后延期；一侧盘口过期，另一侧部分成交。

球队、价格、概率与赛果全部虚构。结果只检验链路与约束，不代表收益。
"""

from dataclasses import asdict, dataclass
from pathlib import Path

from kqr.book.types import Book
from kqr.catalog.fees import FeeSchedule, FeeTable
from kqr.core.canonical import digest
from kqr.core.visibility import Fact, FactTable
from kqr.ledger.types import Determination, SettlementPaid
from kqr.nba.combine import Config
from kqr.nba.fixtures import SERIES, EntryPolicy, NbaCatalog
from kqr.nba.forecasts import COLUMNS, ForecastTable
from kqr.nba.strategy import Execution, FeeSource, ForecastSource, NbaSource, PortfolioAccount, PortfolioStrategy, risk_config
from kqr.nba.synthetic import APPROVED, ENV, HOUR, MIN, STARTS, T0, event, iso, pair_markets, standard
from kqr.replay.api import Event, Kind, LatencyModel, Tier, TiePolicy
from kqr.replay.engine import ReplayConfig, ReplayResult, replay
from kqr.replay.record import plain
from kqr.sim.evidence import Grade
from kqr.sim.taker import PriceGrid
from kqr.sim.venue import MarketRules, SimVenue

MS = 10**6
START = T0 + 10 * HOUR  # 22:00Z，首场开赛前两小时；此后每小时一次
POSTPONED_AT = START + 40 * MIN
NEW_START = "2030-01-08T03:30:00Z"  # 比原定晚四天，超过 48 小时
FAIR_AT = T0 + 63 * HOUR + 30 * MIN  # 原定开赛后 48 小时
SCHEDULE = FeeSchedule(0, "https://example.invalid/fees", "0.07", "0.0175", frozenset({SERIES}))
RULES = MarketRules(PriceGrid(((0, 10_000, 100),)), 100, 0, T0 + 30 * 24 * HOUR)
EXECUTION = Execution(step_e2=100, precision_e6=100)
CONFIG = Config("risk_limited", 1_000_000_000, 100, 250_000, 50_000, 60_000, 120_000, 200_000)  # 虚构，不是建议
CASH = 1_000_000_000
LATENCY = LatencyModel(10 * MS, 40 * MS, 30 * MS)
DEPTH = ((4800, 20_000), (4700, 20_000)), ((5000, 20_000), (5100, 20_000))
SHRUNK = ((4800, 20_000),), ((5000, 3_000), (5600, 20_000))  # 委托在途时卖盘撤走大半
PROBS = {"AAABBB": ("0.60", "0.58", "0.62"), "CCCDDD": ("0.60", "0.58", "0.62"), "EEEFFF": ("0.59", "0.57", "0.61")}
FINAL = {"AAA": 10_000, "BBB": 0, "CCC": 0, "DDD": 10_000, "EEE": 4_600, "FFF": 5_400}  # 末两项为交易所裁定的公允价


@dataclass
class Inputs:
    catalog: NbaCatalog
    table: ForecastTable
    fees: FeeTable
    events: list[Event]

    @property
    def digests(self) -> dict[str, str]:
        """由实际输入的内容算出，不由调用方声明。行情含每档价格与数量、各时刻与次序。"""
        rows = sorted((e for e in self.events if e.kind is Kind.BOOK), key=lambda e: (e.stream, e.source_seq))
        return {"nba": self.catalog.sha256, "forecast": digest([self.table.sha256, self.table.exploratory]), "fee": self.fees.sha256, "book": digest([plain(e) for e in rows])}


@dataclass
class Run:
    config: Config
    replay: ReplayResult
    venue: SimVenue
    account: PortfolioAccount
    strategy: PortfolioStrategy


def ticker(team: str) -> str:
    return next(f"{event(p)}-{team}" for p in STARTS if team in (p[:3], p[3:]))


def forecasts(probs=PROBS, order=1) -> ForecastTable:
    """合成零延迟：首次可用写作与生成同时，证据栏写明是合成假定，不代表真实的取得延迟。"""
    rows = [(f"game-{p}", f"team-{p[:3]}", *v, "0", iso(START - 2 * HOUR), iso(START - 3 * HOUR), iso(START - 2 * HOUR), f"synthetic-zero-latency:{p}", "synthetic_table", "1", f"table:{p}") for p, v in probs.items()]
    return ForecastTable("\n".join(",".join(r) for r in (COLUMNS, *rows[::order])))


def pages(postpone_at: int | None = POSTPONED_AT, order: int = 1):
    """每小时决策之前刷新一次。postpone_at 为本系统得知改期的时刻，空则未改期。"""
    p, pairs = standard(pairs=tuple(STARTS)[::order]), tuple(STARTS)[::order]
    for hour in range(6):
        at = START + hour * HOUR - MIN
        p.series(at).markets(at, [m for pair in pairs for m in pair_markets(pair)][::order])
        for pair in pairs:
            late = pair == "EEEFFF" and postpone_at is not None and at >= postpone_at
            p.fixture(at, pair, NEW_START if late else None, iso(POSTPONED_AT) if late else "2030-01-04T06:00:00Z")
    if postpone_at is not None:
        p.fixture(postpone_at, "EEEFFF", NEW_START, iso(POSTPONED_AT))
    return p


def settled_pages():
    """同一场景赛后的目录页：两场正常结算，延期的一场按公允价。"""
    p, at = pages(), FAIR_AT + HOUR
    return p.markets(at, [
        {**m, "status": "finalized", "result": "scalar" if 0 < (v := FINAL[m["ticker"][-3:]]) < 10_000 else "yes" if v else "no", "settlement_value_dollars": f"{v / 10_000:.4f}", "expiration_value": "", "settlement_ts": iso(FAIR_AT), "updated_time": iso(FAIR_AT)}
        for pair in STARTS for m in pair_markets(pair)
    ])  # fmt: skip


def market_events(stale=("AAA",), depth=DEPTH) -> list[Event]:
    """每个市场一路行情，来源时刻后 50 毫秒可见。stale 各市场只有开盘时的一份，此后再无更新。"""
    out, seq = [], {}

    def book(team, at, sides):
        n = seq[team] = seq.get(team, 0) + 1
        seen = at + 50 * MS
        out.append(Event(f"book-{team}", n, Kind.BOOK, (ENV, ticker(team)), at, MS, seen, Tier.V1, f"book:{team}:{n}", Book(*sides, seen, seen, at, f"snap:{team}", "lane")))

    for team in FINAL:
        book(team, T0, depth)
        for hour in range(6) if team not in stale else ():
            book(team, START + hour * HOUR - 5 * 10**9, SHRUNK if team == "CCC" and hour else depth)
            if team == "CCC" and not hour:
                book(team, START + 5 * MS, SHRUNK)
    return out


def life() -> list[Event]:
    out = []
    for n, (team, value) in enumerate(FINAL.items()):
        at, t = FAIR_AT if team in ("EEE", "FFF") else T0 + 15 * HOUR, ticker(team)
        out.append(Event("life", 2 * n + 1, Kind.RESULT, (ENV, t), at, MS, at + 1000 * MS, Tier.V1, f"result:{team}", Determination(ENV, t, 0, value, at, f"result:{team}")))
        out.append(Event("life", 2 * n + 2, Kind.FUNDS_AVAILABLE, (ENV, t), at + HOUR, MS, at + HOUR + 1000 * MS, Tier.V1, f"paid:{team}", SettlementPaid(ENV, t, 0, at + HOUR, f"paid:{team}")))
    return sorted(out, key=lambda e: (e.exchange_at_ns, e.source_seq))


def inputs(*, postpone_at: int | None = POSTPONED_AT, order: int = 1, probs=PROBS, stale=("AAA",), depth=DEPTH) -> Inputs:
    """order=-1 调换各输入的次序。"""
    rows, table, events = pages(postpone_at, order).rows, forecasts(probs, order), [*market_events(stale, depth), *life()][::order]
    fees = FeeTable(rows, SCHEDULE, max_poll_age_ns=24 * HOUR)
    return Inputs(NbaCatalog(rows, ENV, APPROVED), table, fees, events)


def books(events) -> FactTable:
    rows = [e for e in events if e.kind is Kind.BOOK]
    return FactTable(Fact((ENV, "book", e.entity[1]), (e.source_seq,), e.payload, e.evidence_id, e.available_at_ns, "V1", e.payload.proved_at_ns) for e in rows)


def run(data: Inputs, config: Config, path: Path, *, cash_e6: int = CASH, hours: int = 14, execution: Execution = EXECUTION, latency: LatencyModel = LATENCY) -> Run:
    """path 为本次运行的账本库，须尚不存在。"""
    policy = EntryPolicy()
    sources = {"nba": NbaSource(data.catalog, policy), "forecast": ForecastSource(data.table, data.catalog, policy), "fee": FeeSource(data.fees, ENV, execution), "book": books(data.events)}
    cfg = ReplayConfig(ENV, START, START + hours * HOUR, HOUR, latency, TiePolicy.ADVERSE_FIRST, 1, {"market_rules": digest(asdict(RULES))}, data.digests, "synthetic")
    venue = SimVenue(data_environment=ENV, rules=lambda *_: RULES, grade=lambda *_: Grade.C)
    account = PortfolioAccount(path, environment=ENV, account="SYN", cash_e6={3: cash_e6}, fees=data.fees, fee_environment=ENV, precision_e6=execution.precision_e6, precision_verified=False,
                               sources={"fees": "synthetic", "scopes": "nba-day/2"}, catalog=data.catalog, risk=risk_config(config, "SYN", ENV), start_ns=T0)  # fmt: skip
    strategy = PortfolioStrategy(ENV, config, execution, policy)
    result = replay(cfg, data.events, sources, strategy, venue, account)
    account.ledger.audit()
    return Run(config, result, venue, account, strategy)
