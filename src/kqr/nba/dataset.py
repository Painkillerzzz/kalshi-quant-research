"""接入共享数据入口：NBA 样本全集的列法与特征构建。口径见 docs/nba.md 第 6 节。

单场与赛日各成一份数据集。决策时刻按东部钟点固定排定，与收到的内容无关；某一时刻的全集只由当时已见的目录与赛程列出，
不能入样的比赛连同原因留在全集里。取值只经决策视图，问不到更晚的内容。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, time, timedelta
from functools import partial

from kqr.core.canonical import digest
from kqr.core.visibility import Answer
from kqr.data.manifest import Coverage, License, Manifest, Source
from kqr.data.types import DecisionView, FeatureSet, FeatureSpec, Sample, Sequence, SequenceSpec, Step, UniverseRow, Value
from kqr.data.view import merged, stamp_of
from kqr.models.interface import MarketTerms
from kqr.nba.fixtures import EASTERN, NS, SERIES, EntryPolicy, NbaCatalog, eastern_day, event_day
from kqr.nba.forecasts import home_top

KINDS = ("fixture", "listing", "past", "quote")  # 事实类别，也是许可登记里的来源名称
TASKS = {"game": "nba_game", "slate": "nba_slate"}
DAY_NS = 86_400 * NS
LOOKBACK = 45 * DAY_NS
PAST, GAMES = 5, 32
PARTITION_NS = 30 * DAY_NS  # 每天样本少，按日分区会碎

_f = FeatureSpec
_QUOTE_AGE = EntryPolicy().max_listing_age_ns
PER_GAME = (
    _f("home_mid", "fixed", "USD", "主队获胜的最优买卖价中点，两个市场合并取优", ("fixture", "listing", "quote"), places=5, max_age_ns=_QUOTE_AGE),
    _f("home_spread", "fixed", "USD", "同上，最优卖价减最优买价，锁定时为零", ("fixture", "listing", "quote"), places=4, max_age_ns=_QUOTE_AGE),
    _f("home_rest", "fixed", "ns", "主队已知最近一场到本场开赛的时间", ("fixture", "past")),
    _f("away_rest", "fixed", "ns", "客队已知最近一场到本场开赛的时间", ("fixture", "past")),
    _f("starts_in", "fixed", "ns", "按当时赛程距开赛的时间", ("fixture",)),
    _f("moved", "fixed", "ns", "当时所知开赛时刻减最早一版，提前为负", ("fixture",)),
    _f("reschedules", "fixed", "", "当时已知的开赛时刻变更次数", ("fixture",)),
)  # fmt: skip
GAME = FeatureSet("nba-game", "1", PER_GAME, tuple(
    SequenceSpec(f"{side}_past", "source", LOOKBACK, PAST, (_f("margin", "fixed", "point", "净胜分", ("past",)), _f("points", "fixed", "point", "得分", ("past",)))) for side in ("home", "away")
))  # fmt: skip
SLATE = FeatureSet(
    "nba-slate", "1",
    (_f("games", "fixed", "", "可入样的场数", ("fixture", "listing")), _f("first_start_in", "fixed", "ns", "距其中最早一场开赛的时间", ("fixture",))),
    (SequenceSpec("slate", "source", DAY_NS, GAMES, (_f("event", "category", "", "比赛的事件代码，用来与样本全集对应，不作数值输入", ("listing",)), *PER_GAME)),),
)  # fmt: skip


@dataclass(frozen=True)
class Schedule:
    """每个比赛日在东部的哪些钟点决策。"""

    clock: tuple[time, ...] = (time(12), time(17), time(18, 30))

    def __post_init__(self):
        if not self.clock or sorted(set(self.clock)) != list(self.clock) or any(c.tzinfo for c in self.clock):
            raise ValueError("钟点须递增、不重复且不带时区")

    def at(self, first: date, last: date) -> Iterable[tuple[date, int]]:
        for n in range((last - first).days + 1):
            day = first + timedelta(days=n)
            yield from ((day, int(datetime.combine(day, c, EASTERN).timestamp()) * NS) for c in self.clock)

    def definition(self, policy: EntryPolicy) -> str:
        """界限或钟点改变即是另一套样本。"""
        return f"nba-pregame/1:{digest([[c.isoformat() for c in self.clock], asdict(policy)])[:12]}"


def day_of(catalog: NbaCatalog, event: str, at_ns: int) -> date | None:
    """当时所知的比赛日。赛程没有给出时取事件代码里的日期。"""
    known = catalog.start_history(event, at_ns)
    return eastern_day(known[-1][1]) if known else event_day(event)


def universe(catalog: NbaCatalog, task: str, first: date, last: date, schedule: Schedule = Schedule(), policy: EntryPolicy = EntryPolicy()) -> tuple[UniverseRow, ...]:
    """市场一律先主队后客队。比赛日无从判断的列在当时那一天，不丢弃。"""
    env, definition, rows = catalog.environment, schedule.definition(policy), []
    for day, t in schedule.at(first, last):
        entries = [catalog.entry(e, t, policy) for e in catalog.events(t) if day_of(catalog, e, t) in (day, None)]
        games = [e.game for e in entries if e.game]
        pairs = [((g.home_ticker, g.away_ticker), g.event_ticker) for g in games]
        sample = partial(Sample, env, TASKS[task], decision_time_ns=t, definition=definition)
        if task == "slate":
            no = {} if games else {"excluded": "no_eligible_game" if entries else "no_game_seen", "excluded_known_at_ns": t}
            rows.append(UniverseRow(
                sample(entity=("slate", day.isoformat())), SERIES, tuple(e for _, e in pairs), tuple(k for two, _ in pairs for k in two), day.isoformat(), KINDS, **no, ticker_events=tuple(e for two, e in pairs for _ in two),
            ))  # fmt: skip
            continue
        two = {e: tickers for tickers, e in pairs}
        for e in entries:
            no = {} if e.game else {"excluded": e.reason, "excluded_known_at_ns": t}
            rows.append(UniverseRow(sample(entity=("game", e.event_ticker)), SERIES, (e.event_ticker,), two.get(e.event_ticker) or _listed(catalog, e.event_ticker, t), e.event_ticker, KINDS, **no))
    return tuple(rows)


def _listed(catalog: NbaCatalog, event: str, at_ns: int) -> tuple[str, ...]:
    a = catalog.facts.as_of((catalog.environment, "listing", event), at_ns, max_age_ns=None)
    return tuple(s.ticker for s in a.value.sides) if a.ok else ()


class _Read:
    """一场比赛在决策时刻的全部取值。"""

    def __init__(self, event: str, tickers: tuple[str, str], view: DecisionView, env: str):
        self.event, self.view, self.env = event, view, env
        self.plan, self.listing = (view.as_of((env, kind, event), max_age_ns=None) for kind in ("fixture", "listing"))
        fixture, sides = self.plan.value, {s.ticker: s for s in self.listing.value.sides}
        self.start, self.teams = fixture.start_ns, {"home": fixture.home_team_id, "away": fixture.away_team_id}
        if [sides[t].team_id for t in tickers] != list(self.teams.values()):
            raise ValueError(f"{event} 的市场次序与主客队不符")
        self.sides = tuple(sides[t] for t in tickers)
        self.quotes = [view.as_of((env, "quote", t), max_age_ns=_QUOTE_AGE) for t in tickers]
        self.past = {side: [(at, a) for at, a in view.each_as_of((env, "past", team), since=view.now_ns - LOOKBACK, until=view.now_ns) if a.ok] for side, team in self.teams.items()}  # 同页矛盾的一场不列

    def terms(self) -> tuple[MarketTerms, ...]:
        a = self.listing
        return tuple(MarketTerms(s.ticker, digest({"team": s.team_id, "rule": s.fingerprint}), "structured", None, None, "winner", s.close_ns, a.evidence_id, a.tier, a.available_at_ns) for s in self.sides)

    def values(self) -> tuple[Value, ...]:
        plan = stamp_of(self.plan)
        starts = self._starts()
        moves = merged([stamp_of(a) for _, a in starts] + [plan])
        changes = sum(a != b for (a, _), (b, _) in zip(starts, starts[1:], strict=False))
        rest = tuple(
            Value(f"{side}_rest", self.start - rows[-1][0], None, merged((stamp_of(rows[-1][1], source_time_ns=rows[-1][0]), plan))) if rows else Value(f"{side}_rest", None, "insufficient_history")
            for side, rows in self.past.items()
        )  # fmt: skip
        return *self._market(), *rest, Value("starts_in", self.start - self.view.now_ns, None, plan), Value("moved", self.start - starts[0][0], None, moves), Value("reschedules", changes, None, moves)

    def _starts(self) -> list[tuple[int, Answer]]:
        rows = self.view.each_as_of((self.env, "fixture", self.event))
        return [(a.value.start_ns, a) for _, a in rows if a.ok and not a.value.problem]

    def _market(self) -> tuple[Value, Value]:
        names = "home_mid", "home_spread"
        for a in self.quotes:
            if not a.ok:
                return tuple(Value(n, None, a.reason, stamp_of(a)) for n in names)
        stamp = merged([stamp_of(a) for a in (*self.quotes, self.listing, self.plan)], age_from_ns=min(a.age_from_ns for a in self.quotes))
        home, away = (a.value for a in self.quotes)
        bid, ask = home_top(away, home)
        if bid is None or ask is None or bid > ask:
            return tuple(Value(n, None, "no_level" if None in (bid, ask) else "invalid_book", stamp) for n in names)
        return Value(names[0], 5 * (bid + ask), None, stamp), Value(names[1], ask - bid, None, stamp)

    def history(self, side: str) -> Sequence:
        rows = self.past[side]
        steps = tuple(Step(at, (a.value.points - a.value.opponent_points, a.value.points), (None, None), stamp_of(a, source_time_ns=at)) for at, a in rows[-PAST:])
        return Sequence(f"{side}_past", steps, truncated=len(rows) > PAST) if steps else Sequence(f"{side}_past", (), "insufficient_history")


class GameExtractor:
    features = GAME

    def extract(self, row: UniverseRow, view: DecisionView):
        g = _Read(row.event_tickers[0], row.tickers, view, row.sample.environment)
        return g.terms(), g.values(), (g.history("home"), g.history("away"))


class SlateExtractor:
    """每场一步，按开赛时刻、再按事件代码排列。"""

    features = SLATE

    def extract(self, row: UniverseRow, view: DecisionView):
        games = sorted((_Read(e, row.markets(e), view, row.sample.environment) for e in row.event_tickers), key=lambda g: (g.start, g.event))
        steps = []
        for n, g in enumerate(games):
            values = g.values()
            stamp = merged([stamp_of(g.listing), *(v.stamp for v in values if v.stamp)], age_from_ns=values[0].stamp.age_from_ns if values[0].stamp else None)
            steps.append(Step(g.start, (g.event, *(v.value for v in values)), (None, *(v.reason for v in values)), replace(stamp, source_time_ns=None, seq=n)))
        plans = [stamp_of(g.plan) for g in games]
        values = Value("games", len(games), None, merged(plans + [stamp_of(g.listing) for g in games])), Value("first_start_in", games[0].start - view.now_ns, None, merged(plans))
        return tuple(t for g in games for t in g.terms()), values, (Sequence("slate", tuple(steps)),)


EXTRACTORS: dict[str, type] = {"game": GameExtractor, "slate": SlateExtractor}


def sources(catalog: NbaCatalog) -> dict:
    return dict.fromkeys(KINDS, catalog.facts)


def relevant(rows: Iterable[dict]) -> list[dict]:
    """目录只读这两类记录，清单也只对它们取摘要。"""
    return [r for r in rows if r["kind"] in ("rest_page", "contract_terms")]


def manifest(rows: list[dict], catalog: NbaCatalog, listed: tuple[UniverseRow, ...], task: str, *, commit: str, licenses: Mapping[str, License]) -> Manifest:
    """输入含每条记录的全部字段、规则审批与样本全集，与次序无关。没有登记许可的来源按未知写入。"""
    if not rows or not listed:
        raise ValueError("没有记录或没有样本")
    seen, times = [r["received_at_ns"] for r in rows], [r.sample.decision_time_ns for r in listed]
    have = Coverage(collected=True, predictable=True, executable=False, earliest_ns=min(seen), latest_ns=max(seen), note="只有最优一档")
    inputs = {"records": sorted(digest(r) for r in rows), "approvals": sorted(digest(asdict(a)) for a in catalog.approvals), "universe": sorted(digest(asdict(r)) for r in listed)}
    return Manifest(
        catalog.environment, commit, min(times), max(times) + 1, tuple(Source(k, licenses.get(k, License()), have, (SERIES,)) for k in KINDS), tuple((k, digest(v)) for k, v in inputs.items()), max(seen),
        {"samples": listed[0].sample.definition}, EXTRACTORS[task].features.feature_version, 0, {"task": task, "rejected_pages": str(len(catalog.rejected))}, terms_sources=("listing",),
    )  # fmt: skip
