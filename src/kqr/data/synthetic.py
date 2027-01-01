"""三个数据域的小型合成样本，供离线联调与回归。全部由种子生成，只演示各域的形状与常见缺失，不代表真实市场。

正式的特征构建由各研究线提供；这里的特征刻意取得很少。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta

from kqr.book.types import Book, PublicTrade
from kqr.core.visibility import Answer, Fact, FactTable
from kqr.data.hindsight import LabelRow, TargetRow
from kqr.data.manifest import Coverage, License, Manifest, Source
from kqr.data.types import Axis, Extractor, FeatureSet, FeatureSpec, Sample, Sequence, SequenceSpec, Stamp, Step, UniverseRow, Value, text_sha256
from kqr.data.view import Facts, merged, stamp_of
from kqr.models.interface import MarketTerms

ENV, S, H = "synthetic", 10**9, 3600 * 10**9
DOMAINS = ("btc15m", "weather_high", "nba_game")
START = int(datetime(2030, 1, 7, tzinfo=UTC).timestamp()) * S


@dataclass(frozen=True)
class World:
    """一个域的原始事实、应有样本与标签。facts、trades 可以替换后重建，用来检验未来内容不影响先前的切片。"""

    extractor: Extractor
    universe: tuple[UniverseRow, ...]
    facts: tuple[Fact, ...]
    labels: tuple[LabelRow, ...]
    targets: tuple[TargetRow, ...] = ()
    trades: tuple[PublicTrade, ...] = field(default=())

    def sources(self) -> dict[str, Facts]:
        kinds = sorted({f.entity[1] for f in self.facts})
        tables = {k: FactTable(f for f in self.facts if f.entity[1] == k) for k in kinds}
        return tables | ({"book": Books(tables["book"], self.trades)} if "book" in tables else {})

    def open(self) -> tuple[Extractor, dict[str, Facts]]:
        return self.extractor, self.sources()


class Books:
    """盘口取值为空表示自此失效。"""

    def __init__(self, table: FactTable, trades: tuple[PublicTrade, ...]):
        if len({t.trade_id for t in trades}) != len(trades):
            raise ValueError("成交重复")
        self._table, self._trades = table, sorted(trades, key=lambda t: (t.available_at_ns, t.trade_id))

    def as_of(self, entity, decision_time_ns, *, max_age_ns, min_tier="V2") -> Answer:
        a = self._table.as_of(entity, decision_time_ns, max_age_ns=max_age_ns, min_tier=min_tier)
        return replace(a, reason="invalid_book", detail="connection_closed") if a.ok and a.value is None else a

    def trades_as_of(self, market, decision_time_ns, *, since_ns=None) -> tuple[PublicTrade, ...]:
        return tuple(t for t in self._trades if t.market == market and (since_ns is None or t.available_at_ns >= since_ns) and t.available_at_ns <= decision_time_ns)


def world(domain: str, *, size: int = 6, seed: int = 1) -> World:
    """size 为合约份数、站日数或比赛场数。"""
    return {"btc15m": _btc, "weather_high": _weather, "nba_game": _nba}[domain](size, random.Random(f"{domain}/{seed}"))


def manifest(w: World, domain: str, *, seed: int = 1, commit: str = "synthetic") -> Manifest:
    times = [r.sample.decision_time_ns for r in w.universe]
    allowed = License(**dict.fromkeys(("collect", "store", "local_use", "training", "external_transfer", "redistribution"), "allowed"), basis="合成数据")
    sources = tuple(Source(s, allowed, Coverage(deployed=False, collected=False)) for s in sorted({*w.extractor.features.sources, "contract"}))
    inputs = tuple((name, text_sha256(sorted(text_sha256(repr(r)) for r in rows))) for name, rows in (("facts", w.facts), ("trades", w.trades), ("universe", w.universe)))  # 每条记录的全部字段，与次序无关
    return Manifest(ENV, commit, min(times), max(times) + 1, sources, inputs, max(x.available_at_ns or 0 for x in (*w.facts, *w.trades)), {"samples": w.universe[0].sample.definition},
                    w.extractor.features.feature_version, seed, {"domain": domain})  # fmt: skip


def fact(kind: str, key: str, order: tuple, value, at_ns: int, since_ns: int | None = None) -> Fact:
    return Fact((ENV, kind, key), order, value, f"{kind}:{key}:{'-'.join(map(str, order))}", at_ns, "V1", at_ns if since_ns is None else since_ns)


def _label(event: str, ticker: str, yes: bool, final: str, at: int) -> LabelRow:
    return LabelRow(ENV, event, ticker, 0, "synthetic", "yes" if yes else "no", 10_000 if yes else 0, final, at, (f"result:{ticker}",), "V1", at + 60 * S)


def _terms(a: Answer, ticker: str) -> tuple[MarketTerms, ...]:
    kind, floor, cap, unit, close = a.value
    return (MarketTerms(ticker, f"definition:{ticker}", kind, floor, cap, unit, close, a.evidence_id, a.tier, a.available_at_ns),)


def _missing(name: str, a: Answer) -> Value:
    return Value(name, None, a.reason, stamp_of(a))


# ---- BTC 15 分钟 ----

REMAINING_S = (840, 600, 300, 120, 60, 30, 10)
BOOK_AGE = 30 * S
SIDES, LEVELS = Axis("side", ("bid", "ask")), Axis("level", ("0", "1", "2"))
_f = FeatureSpec
BTC = FeatureSet(
    "synthetic-btc15m", "1",
    (
        _f("distance", "fixed", "USD", "最新指数减目标价", ("index", "contract"), places=2, max_age_ns=5 * S),
        _f("spread", "fixed", "USD", "最优卖价减最优买价", ("book",), places=4, max_age_ns=BOOK_AGE),
        _f("bid_depth", "fixed", "contract", "买方前三档数量", ("book",), places=2, max_age_ns=BOOK_AGE),
        _f("taker_net", "fixed", "contract", "近 60 秒主动买 YES 减买 NO 的数量", ("book",), places=2, window_ns=60 * S),
    ),
    (
        SequenceSpec("book_levels", "grid", 20 * S, 20, (_f("price", "fixed", "USD", "价格", ("book",), places=4), _f("size", "fixed", "contract", "数量", ("book",), places=2)), step_ns=S, axes=(SIDES, LEVELS)),
        SequenceSpec("index_path", "source", 60 * S, 60, (_f("index", "fixed", "USD", "指数秒值", ("index",), places=2),)),
        SequenceSpec("trades", "visible", 60 * S, 32, (_f("trade_price", "fixed", "USD", "成交价", ("book",), places=4), _f("trade_size", "fixed", "contract", "数量", ("book",), places=2), _f("taker_yes", "bool", "", "主动方买 YES", ("book",)))),
    ),
)  # fmt: skip


class _BtcExtractor:
    features = BTC

    def extract(self, row, view):
        ticker, t = row.tickers[0], view.now_ns
        contract = view.as_of((ENV, "contract", ticker), max_age_ns=None)
        path = view.each_as_of((ENV, "index", "BRTI"), since=(t - 60 * S) // S + 1, until=t // S + 1)
        book = view.as_of((ENV, "book", ticker), max_age_ns=BOOK_AGE)
        values = (self._distance(contract, path, t), *self._book(book), self._flow(view, ticker, book))
        grid = tuple(self._levels(at, view.book_at(ticker, at, max_age_ns=BOOK_AGE)) for at in range(t - 19 * S, t + 1, S))
        index = tuple(Step(s * S, (a.value,), (a.reason,), stamp_of(a, source_time_ns=s * S)) for s, a in path)
        trades = view.trades(ticker, since_ns=t - 60 * S)
        tape = tuple(Step(x.available_at_ns, (x.yes_price_e4, x.count_e2, x.taker_outcome_side == "yes"), (None,) * 3, Stamp((x.evidence_id,), "V1", x.available_at_ns, source_time_ns=x.trade_time_ms * 10**6, seq=i, basis="query")) for i, x in enumerate(trades))
        last = lambda steps, n: dict(steps=steps[-n:], truncated=len(steps) > n) if steps else dict(steps=(), reason="not_yet_available")  # noqa: E731
        return _terms(contract, ticker), values, (Sequence("book_levels", grid), Sequence("index_path", **last(index, 60)), Sequence("trades", **last(tape, 32)))

    def _distance(self, contract: Answer, path, t: int) -> Value:
        if contract.value[1] is None:
            return Value("distance", None, "strike_pending", stamp_of(contract))
        if not path:
            return Value("distance", None, "not_yet_available")
        second, a = path[-1]
        if not a.ok or t - second * S > 5 * S:
            return Value("distance", None, a.reason or "stale", stamp_of(a))
        strike = int(contract.value[1].replace(".", ""))
        return Value("distance", a.value - strike, None, merged((stamp_of(a, source_time_ns=second * S), stamp_of(contract)), age_from_ns=second * S))

    def _book(self, a: Answer) -> tuple[Value, Value]:
        if not a.ok:
            return _missing("spread", a), _missing("bid_depth", a)
        bids, asks = a.value.bids, a.value.asks
        spread = asks[0][0] - bids[0][0] if bids and asks else None
        return Value("spread", spread, None if bids and asks else "no_level", stamp_of(a)), Value("bid_depth", sum(c for _, c in bids[:3]), None, stamp_of(a))

    def _flow(self, view, ticker: str, book: Answer) -> Value:
        """没有逐笔不能证明没有成交：窗口内盘口断过就不给零。"""
        window = [view.book_at(ticker, at, max_age_ns=None) for at in range(view.now_ns - 59 * S, view.now_ns + 1, S)]
        if broken := [a for a in window if not a.ok]:
            seen = [s for a in broken if (s := stamp_of(a))]
            return Value("taker_net", None, "window_unproven", merged(seen)) if seen else Value("taker_net", None, "not_yet_available")
        trades = view.trades(ticker, since_ns=view.now_ns - 60 * S + 1)
        stamps = [stamp_of(window[-1]), *(Stamp((x.evidence_id,), "V1", x.available_at_ns, basis="query") for x in trades)]
        return Value("taker_net", sum(x.count_e2 if x.taker_outcome_side == "yes" else -x.count_e2 for x in trades), None, merged(stamps))

    def _levels(self, at: int, a: Answer) -> Step:
        if not a.ok:
            return Step(at, (None,) * 12, (a.reason,) * 12, stamp_of(a))
        cells = [x for side in (a.value.bids, a.value.asks) for i in range(3) for x in (side[i] if i < len(side) else (None, None))]
        return Step(at, tuple(cells), tuple("no_level" if x is None else None for x in cells), stamp_of(a))


def _btc(size: int, rng: random.Random) -> World:
    """依次带有：正常、目标价迟到、指数缺秒与晚到修订、断簿、单边盘口、未观测到挂牌。"""
    facts, trades, universe, labels, series = [], [], [], [], "SYN15M"
    value, path = 6_000_000, {}
    for s in range(START // S - 120, START // S + 900 * size + 1):
        value += rng.randint(-150, 150)
        path[s] = value
    for s, v in path.items():
        kind, before = ((s * S - START) // (900 * S)) % 6, 900 - (s - START // S) % 900
        if kind == 2 and before == 40:
            continue
        facts.append(fact("index", "BRTI", (s, 0), v, s * S + S // 5, s * S))
        if kind == 2 and before == 50:
            facts.append(fact("index", "BRTI", (s, 1), v + 100, s * S + 25 * S, s * S))
    for i in range(size):
        opened, kind = START + 900 * S * i, i % 6
        close, ticker = opened + 900 * S, f"{series}-{i}"
        listed = kind != 5
        for left in REMAINING_S:
            t = close - left * S
            sample = Sample(ENV, "btc15m", ("slot", series, str(close // S)), t, "synthetic-btc15m-7/1")
            gone = {} if listed else {"excluded": "not_listed", "excluded_known_at_ns": t}
            universe.append(UniverseRow(sample, series, (ticker,) if listed else (), (ticker,) if listed else (), f"{series}@{close // S}", ("book", "contract", "index"), **gone))
        if not listed:
            continue
        strike = path[opened // S]
        text = f"{strike // 100}.{strike % 100:02d}"
        facts.append(fact("contract", ticker, (0,), ("greater_or_equal", None, None, "USD", close), opened + S))
        facts.append(fact("contract", ticker, (1,), ("greater_or_equal", text, None, "USD", close), opened + (100 if kind == 1 else 2) * S))
        for n, at in enumerate(range(opened + S, close, 2 * S)):
            mid = 50 + max(-40, min(40, (path[at // S] - strike) // 200))
            bids = tuple((100 * (mid - 1 - k), 100 * rng.randint(1, 50)) for k in range(3))
            asks = () if kind == 4 else tuple((100 * (mid + 1 + k), 100 * rng.randint(1, 50)) for k in range(2))
            book = None if kind == 3 and 300 * S <= close - at < 330 * S else Book(bids, asks, at, at, at, f"snapshot:{i}", "a")
            facts.append(fact("book", ticker, (n,), book, at))
            if rng.random() < 0.2:
                trades.append(PublicTrade(f"{i}-{n}", ticker, 100 * mid, 100 * rng.randint(1, 9), rng.choice(("yes", "no")), False, at // 10**6, at + S // 20, f"trade:{i}-{n}"))
        final = path[close // S]
        labels.append(_label(ticker, ticker, final >= strike, f"{final / 100:.2f}", close))
    return World(_BtcExtractor(), tuple(universe), tuple(facts), tuple(labels), (), tuple(trades))


# ---- 日最高温 ----

LEADS = tuple(range(0, 37, 3))
STATIONS = {"KSYA": 30, "KSYB": 25}
WEATHER = FeatureSet(
    "synthetic-weather", "1",
    (
        _f("forecast_high", "fixed", "degF", "最新批次在当日的最高值", ("forecast",), places=1, max_age_ns=18 * H),
        _f("observed_high", "fixed", "degF", "当日截至决策时已见的最高值", ("observation",), places=1),
        _f("lead", "fixed", "ns", "气候日结束减决策时刻", ("calendar",)),
        _f("station", "category", "", "站点", ("calendar",), categories=tuple(STATIONS)),
    ),
    (
        SequenceSpec("forecast_runs", "source", 24 * H, 4, (_f("temperature", "fixed", "degF", "2 米气温", ("forecast",), places=1),), axes=(Axis("lead_h", tuple(map(str, LEADS))),)),
        SequenceSpec("observations", "source", 24 * H, 24, (_f("observed", "fixed", "degF", "站点气温", ("observation",), places=1),)),
    ),
)  # fmt: skip


class _WeatherExtractor:
    features = WEATHER

    def extract(self, row, view):
        _, station, day = row.sample.entity
        calendar = view.as_of((ENV, "calendar", day), max_age_ns=None)
        t, begin = view.now_ns, calendar.value
        runs = view.each_as_of((ENV, "forecast", station), since=t - 24 * H)
        seen = view.each_as_of((ENV, "observation", station), since=t - 24 * H)
        today = [(at, a) for at, a in seen if at >= begin and a.ok and a.value is not None]
        known = stamp_of(calendar)
        observed = Value("observed_high", max(a.value for _, a in today), None, merged(stamp_of(a, source_time_ns=at) for at, a in today)) if today else Value("observed_high", None, "not_yet_available")
        values = (self._forecast(view, station, begin), observed, Value("lead", begin + 24 * H - t, None, known), Value("station", station, None, known))
        steps = tuple(Step(at, tuple(a.value) if a.ok else (None,) * len(LEADS), tuple(None if a.ok else a.reason for _ in LEADS), stamp_of(a, source_time_ns=at)) for at, a in runs)
        hours = tuple(Step(at, (a.value,), (a.reason or ("not_yet_available" if a.value is None else None),), stamp_of(a, source_time_ns=at)) for at, a in seen)
        pack = lambda name, rows, n: Sequence(name, rows[-n:], truncated=len(rows) > n) if rows else Sequence(name, (), "not_yet_available")  # noqa: E731
        terms = tuple(m for k in row.tickers for m in _terms(view.as_of((ENV, "contract", k), max_age_ns=None), k))
        return terms, values, (pack("forecast_runs", steps, 4), pack("observations", hours, 24))

    def _forecast(self, view, station: str, begin: int) -> Value:
        a = view.as_of((ENV, "forecast", station), max_age_ns=18 * H)
        if not a.ok:
            return _missing("forecast_high", a)
        init = a.age_from_ns
        inside = [v for lead, v in zip(LEADS, a.value, strict=True) if begin <= init + lead * H < begin + 24 * H]
        return Value("forecast_high", max(inside), None, stamp_of(a, source_time_ns=init)) if inside else Value("forecast_high", None, "not_applicable", stamp_of(a))


def _weather(size: int, rng: random.Random) -> World:
    """预报在初始化后约四小时才可读，第二天缺一批；观测有晚到修订，末日没有数值真值。"""
    facts, universe, labels, targets = [], [], [], []
    for d in range(size):
        begin = START + (24 * d + 5) * H
        facts.append(fact("calendar", (date(2030, 1, 7) + timedelta(days=d)).isoformat(), (0,), begin, begin - 48 * H))
    for station, base in STATIONS.items():
        curve = {}
        for h in range(-48, 24 * size + 72):
            curve[h] = int(10 * (base + 8 * (1 - abs((h - 5) % 24 - 15) / 12)) + rng.randint(-15, 15))
        for h in range(-36, 24 * size + 24, 6):
            if h == 18:
                continue
            init = START + h * H
            facts.append(fact("forecast", station, (init, 0), tuple(curve[h + k] + rng.randint(-20, 20) for k in LEADS), init + 4 * H, init))
        for h in range(-24, 24 * size + 30):
            at = START + h * H
            facts.append(fact("observation", station, (at, 0), curve[h], at + 20 * 60 * S, at))
            if h % 17 == 0:
                facts.append(fact("observation", station, (at, 1), curve[h] + 30, at + 9 * H, at))
        for d in range(size):
            day, begin = (date(2030, 1, 7) + timedelta(days=d)).isoformat(), START + (24 * d + 5) * H
            event, cut = f"SYNHIGH{station}-{day}", 10 * (base + 8)
            buckets = ((f"{event}-B", "less", None, str(cut // 10)), (f"{event}-T", "greater_or_equal", str(cut // 10), None))
            for ticker, kind, floor, cap in buckets:
                facts.append(fact("contract", ticker, (0,), (kind, floor, cap, "degF", begin + 24 * H), begin - 20 * H))
            for h in (-6, 6, 14):
                sample = Sample(ENV, "weather_high", ("station_day", station, day), begin + h * H, "synthetic-weather-3/1")
                universe.append(UniverseRow(sample, f"SYNHIGH{station}", (event,), tuple(b[0] for b in buckets), f"{station}@{day}", ("calendar", "contract", "forecast", "observation")))
            high, known = max(curve[24 * d + 5 + k] for k in range(24)), begin + 30 * H
            labels += [_label(event, buckets[0][0], high < cut, f"{high / 10:.1f}", known), _label(event, buckets[1][0], high >= cut, f"{high / 10:.1f}", known)]
            if d < size - 1:
                targets.append(TargetRow(ENV, ("station_day", station, day), "daily_high", 0, f"{high / 10:.1f}", "degF", (f"report:{event}",), "V1", known))
    return World(_WeatherExtractor(), tuple(universe), tuple(facts), tuple(labels), tuple(targets))


# ---- NBA 单场 ----

PAST = 5
NBA = FeatureSet(
    "synthetic-nba", "1",
    (
        _f("home_mid", "fixed", "USD", "主队胜合约的买卖均价，半分以内取下", ("quote",), places=4, max_age_ns=6 * H),
        _f("home_rest", "fixed", "ns", "主队距上一场的时间", ("result", "fixture")),
        _f("away_rest", "fixed", "ns", "客队距上一场的时间", ("result", "fixture")),
        _f("starts_in", "fixed", "ns", "按当时赛程距开赛的时间", ("fixture",)),
    ),
    tuple(SequenceSpec(f"{side}_past", "source", 30 * 24 * H, PAST, (_f("margin", "fixed", "point", "净胜分", ("result",)), _f("at_home", "bool", "", "是否主场", ("result",)))) for side in ("home", "away")),
)  # fmt: skip


class _NbaExtractor:
    features = NBA

    def extract(self, row, view):
        game, t = row.sample.entity[1], view.now_ns
        plan = view.as_of((ENV, "fixture", game), max_age_ns=None)
        home, away, tip = plan.value
        past = {side: view.each_as_of((ENV, "result", team), since=t - 30 * 24 * H) for side, team in (("home", home), ("away", away))}
        quote = view.as_of((ENV, "quote", row.tickers[0]), max_age_ns=6 * H)
        mid = Value("home_mid", sum(quote.value) // 2, None, stamp_of(quote)) if quote.ok else _missing("home_mid", quote)
        rest = tuple(Value(f"{s}_rest", tip - rows[-1][0], None, merged((stamp_of(rows[-1][1]), stamp_of(plan)))) if rows else Value(f"{s}_rest", None, "insufficient_history") for s, rows in past.items())
        sequences = tuple(
            Sequence(f"{s}_past", tuple(Step(at, a.value, (None, None), stamp_of(a, source_time_ns=at)) for at, a in rows[-PAST:]), truncated=len(rows) > PAST)
            if rows else Sequence(f"{s}_past", (), "insufficient_history") for s, rows in past.items()
        )  # fmt: skip
        terms = tuple(m for k in row.tickers for m in _terms(view.as_of((ENV, "contract", k), max_age_ns=None), k))
        return terms, (mid, *rest, Value("starts_in", tip - t, None, stamp_of(plan))), sequences


def _nba(size: int, rng: random.Random) -> World:
    """每天三场，前两场时间重叠。第二场报价过期，第三场赛前改期且改期通知晚于首个决策时刻。"""
    teams, facts, universe, labels = [f"T{i}" for i in range(6)], [], [], []
    for g in range(-6, size):
        day, slot = divmod(g, 3)
        tip = START + (24 * day + (19, 20, 22)[slot]) * H
        home, away = (teams[slot], teams[5 - slot]) if day % 2 else (teams[5 - slot], teams[slot])
        final = tip + (24 * H if slot == 2 and g >= 0 else 0)
        margin = rng.choice([-1, 1]) * rng.randint(1, 25)
        for team, m, h in ((home, margin, True), (away, -margin, False)):
            facts.append(fact("result", team, (final, 0), (m, h), final + 3 * H, final))
        if g < 0:
            continue
        game = f"SYNG{g}"
        facts.append(fact("fixture", game, (0,), (home, away, tip), tip - 72 * H))
        if final != tip:
            facts.append(fact("fixture", game, (1,), (home, away, final), tip - 90 * 60 * S))
        tickers = f"{game}-{home}", f"{game}-{away}"
        price = rng.randint(30, 70)
        for k, ticker in enumerate(tickers):
            facts.append(fact("contract", ticker, (0,), ("structured", None, None, "winner", final + 72 * H), tip - 72 * H))
            p = price if k == 0 else 100 - price
            for n, before in enumerate((30, 24, 10) if slot == 1 else (30, 24, 4, 1)):
                facts.append(fact("quote", ticker, (n,), (100 * (p - 1), 100 * (p + 1 + n)), tip - before * H))
            labels.append(_label(game, ticker, (margin > 0) == (k == 0), str(margin if k == 0 else -margin), final + 3 * H))
        for before in (24, 2, 1):
            t = tip - before * H
            sample = Sample(ENV, "nba_game", ("game", game), t, "synthetic-nba-3/1")
            universe.append(UniverseRow(sample, "SYNGAME", (game,), tickers, game, ("contract", "fixture", "quote", "result")))
    return World(_NbaExtractor(), tuple(universe), tuple(facts), tuple(labels))


def opener(domain: str, size: int = 6, seed: int = 1) -> tuple[Extractor, dict[str, Facts]]:
    """可导入的打开函数，供多进程构建：functools.partial(opener, "btc15m")。"""
    return world(domain, size=size, seed=seed).open()
