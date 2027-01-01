"""KXBTC15M 的合成环境，供离线构建与测试。价格、盘口、逐笔与结果全部由种子生成，不含任何真实记录，也不代表真实市场。

刻钟依次带有一种异常，覆盖缺数、迟到、冲突、平局与未挂牌；名称见 SCENARIOS。
"""

import random
from dataclasses import dataclass, fields, replace
from decimal import Decimal

from kqr.book.types import Book, PublicTrade
from kqr.catalog.mappings import BRTI_15M
from kqr.catalog.types import Contract, ContractDefinition, ExploratoryContract, PriceRange
from kqr.core.canonical import digest
from kqr.core.visibility import Answer, Fact, FactTable
from kqr.data.manifest import Coverage, License, Manifest
from kqr.data.manifest import Source as Origin
from kqr.data.types import text_sha256
from kqr.models.btc15m.inputs import SECOND, IndexTick
from kqr.models.btc15m.settlement import DEFAULT, Convention, settle
from kqr.samples.btc15m.labels import Rules, rule_history
from kqr.samples.btc15m.slices import DEFINITION, LENGTH_S, SERIES, SOURCES, Btc15m, Planned, Spec, TradeFeed, feature_set, planned, sources, universe

ENVIRONMENT, START_S = "synthetic", 1_768_464_000  # 2026-01-15 08:00 UTC。须早于运行时刻：模型的完成时刻不得早于它的信息截止
SCENARIOS = (
    "normal", "strike_late", "index_gap_in_window", "index_late_in_window", "index_conflict", "tie", "book_break", "one_sided_book",
    "closed_early", "unobserved", "unsettled", "listed_in_maintenance",
)  # fmt: skip
EARLY_S = 45  # 提早收盘提前的秒数，收盘前 90 秒才公布


@dataclass(frozen=True)
class OfficialResult:
    """交易所公布的终态。只写入标签目录，切片构造函数不接收它。"""

    close_ns: int  # 计划收盘，即所属的刻钟
    event_ticker: str
    ticker: str
    result: str | None  # 为空即尚未结算
    value_e2: int | None
    settled_ns: int | None
    known_at_ns: int | None
    evidence_id: str | None
    closed_ns: int  # 实际收盘，提早收盘时早于计划
    tier: str = "V1"


@dataclass(frozen=True)
class World:
    plan: tuple[Planned, ...]
    definitions: tuple[Fact, ...]
    books: tuple[Fact, ...]
    trades: tuple[PublicTrade, ...]
    feeds: tuple[Fact, ...]  # 逐笔订阅的覆盖证明
    ticks: tuple[IndexTick, ...]
    results: tuple[OfficialResult, ...]
    scenarios: dict[int, str]  # 收盘时刻 → 异常种类
    mapping: str = "mapped"  # 规则映射的登记状态；proposed 时只能走探索
    explore: bool = False  # 映射已核准时也按探索查询
    withdrawn_s: int | None = None  # 距计划收盘还有这么多秒起，条款修订，映射退回待核准

    @property
    def exploratory(self) -> bool:
        return self.explore or self.mapping != "mapped"

    def contracts(self) -> "Contracts":
        return Contracts(self.definitions, self.mapping, self.withdrawn_s)

    def rules(self) -> Rules:
        """各合约条款与映射状态的历史，与查询方式无关。决定样本身份，也供评分端核对标签的依据。"""
        changes: dict[str, list[int]] = {}
        for f in self.definitions:
            changes.setdefault(f.entity[2], []).append(f.available_at_ns)
        if self.withdrawn_s is not None:
            for ticker, seen in changes.items():
                seen.append(max(min(seen), _close_s(ticker) * SECOND - self.withdrawn_s * SECOND))
        return rule_history(self.contracts(), ENVIRONMENT, changes)

    def open(self, spec: Spec = Spec()):
        """供 kqr.data.view.build 使用。"""
        return Btc15m(spec, self.exploratory), sources(self.contracts(), Books(self.books, self.trades), FactTable(self.feeds), self.ticks, ENVIRONMENT, exploratory=self.exploratory)


def _close_s(ticker: str) -> int:
    return int(ticker.removeprefix(f"{SERIES}-SYN"))


class Contracts:
    """两种查询的约定与 kqr.catalog.contracts.ContractTable 相同。"""

    def __init__(self, facts, mapping: str = "mapped", withdrawn_s: int | None = None):
        if mapping not in ("mapped", "proposed"):
            raise ValueError(f"不认识的映射状态: {mapping}")
        self._table, self._mapping, self._withdrawn_s = FactTable(facts), mapping, withdrawn_s

    def _status(self, ticker: str, at_ns: int) -> str:
        gone = self._withdrawn_s is not None and at_ns >= (_close_s(ticker) - self._withdrawn_s) * SECOND
        return "proposed" if gone else self._mapping

    def contract_as_of(self, environment: str, ticker: str, decision_time_ns: int, *, max_age_ns: int | None, min_tier: str = "V2") -> Answer:
        a = self._table.as_of((environment, "contract", ticker), decision_time_ns, max_age_ns=max_age_ns, min_tier=min_tier)
        return replace(a, value=None, reason="needs_mapping") if a.ok and self._status(ticker, decision_time_ns) != "mapped" else a

    def explore_as_of(self, environment: str, ticker: str, decision_time_ns: int, *, max_age_ns: int | None, min_tier: str = "V2") -> Answer:
        a = self._table.as_of((environment, "contract", ticker), decision_time_ns, max_age_ns=max_age_ns, min_tier=min_tier)
        return replace(a, value=ExploratoryContract(**{f.name: getattr(a.value, f.name) for f in fields(a.value)}, mapping_status=self._status(ticker, decision_time_ns))) if a.ok else a


class Books:
    """只实现策略线两个入口。value 为 None 的事实表示自此失效。"""

    def __init__(self, facts, trades):
        self._table, self._trades = FactTable(facts), tuple(sorted(trades, key=lambda x: (x.available_at_ns, x.trade_id)))

    def as_of(self, entity: tuple[str, ...], decision_time_ns: int, *, max_age_ns: int | None, min_tier: str = "V2") -> Answer:
        a = self._table.as_of(entity, decision_time_ns, max_age_ns=max_age_ns, min_tier=min_tier)
        return replace(a, reason="invalid_book", detail="connection_closed") if a.ok and a.value is None else a

    def trades_as_of(self, market: str, decision_time_ns: int, *, since_ns: int | None = None) -> tuple[PublicTrade, ...]:
        return tuple(x for x in self._trades if x.market == market and (since_ns or 0) <= x.available_at_ns <= decision_time_ns)


def world(quarters: int = len(SCENARIOS), seed: int = 1, convention: Convention = DEFAULT, *, days: int = 1, sigma: float = 2e-5, scenarios: tuple[str, ...] = SCENARIOS, start_s: int = START_S, mapping: str = "mapped", explore: bool = False, withdrawn_s: int | None = None) -> World:
    """scenarios 依次循环取用；只取 normal 时没有任何异常，可核对校准。

    每天自 start_s 起连续 quarters 个刻钟，共 days 天，各天互相独立。一天至多 90 个，相邻两天的历史窗口才不会重叠。"""
    if not 1 <= quarters <= 90 or days < 1:
        raise ValueError("每天的刻钟数须在 1 与 90 之间，天数须为正")
    parts = [_day(random.Random(f"{seed}/{d}") if d else random.Random(seed), start_s // LENGTH_S * LENGTH_S + d * 86_400, quarters, convention, sigma * (1 + d % 3), scenarios) for d in range(days)]
    join = lambda name: tuple(x for p in parts for x in getattr(p, name))  # noqa: E731
    return World(*(join(n) for n in ("plan", "definitions", "books", "trades", "feeds", "ticks", "results")), {k: v for p in parts for k, v in p.scenarios.items()}, mapping, explore, withdrawn_s)


def opened(params: dict):
    """重建环境并打开，供并行构建的子进程调用，所以不能放在 __main__。"""
    return world(**params).open()


def _day(rng: random.Random, first: int, quarters: int, convention: Convention, sigma: float, scenarios: tuple[str, ...]) -> World:
    closes = [first + LENGTH_S * (i + 1) for i in range(quarters)]
    kinds = {c: scenarios[i % len(scenarios)] for i, c in enumerate(closes)}
    ticks = _index(rng, first - LENGTH_S, closes, kinds, sigma)
    true = _true(ticks)
    definitions, books, trades, feeds, results = [], [], [], [], []
    for close in closes:
        kind, opened = kinds[close], close - LENGTH_S
        ended = close - EARLY_S if kind == "closed_early" else close
        if kind == "unobserved":
            continue
        ticker = f"{SERIES}-SYN{close}"
        strike = settle(true, opened, 0, convention).value_e2
        seen = opened + (100 if kind == "strike_late" else 1)
        definitions += _definitions(ticker, strike, opened, close, seen, kind)
        books += _books(rng, ticker, opened, ended, kind)
        trades += _trades(rng, ticker, opened, ended)
        feeds += _feeds(ticker, opened, ended)
        outcome = settle(true, ended, strike, convention)
        done = None if kind == "unsettled" else (ended + 60) * SECOND
        results.append(OfficialResult(close * SECOND, ticker, ticker, outcome.outcome if done else None, outcome.value_e2 if done else None, done, done and done + SECOND, f"result-{close}" if done else None, ended * SECOND))
    listed = {c * SECOND: f"{SERIES}-SYN{c}" for c in closes if kinds[c] != "unobserved"}
    spans = [((c - LENGTH_S) * SECOND, c * SECOND) for c in closes if kinds[c] in ("listed_in_maintenance", "unobserved")]
    plan = planned(first * SECOND, closes[-1] * SECOND, listed, maintenance=spans)
    # 迟到、缺失与冲突只发生在本地收到的记录里，不改变真值
    return World(plan, tuple(definitions), tuple(books), tuple(trades), tuple(feeds), _received(ticks, kinds), tuple(results), {c * SECOND: k for c, k in kinds.items()})


def _index(rng: random.Random, start: int, closes: list[int], kinds: dict[int, str], sigma: float) -> dict[int, Decimal]:
    value, out = 60_000.0, {}
    flat = {s for c in closes if kinds[c] == "tie" for end in (c - LENGTH_S, c) for s in range(end - 61, end + 1)}
    for s in range(start, closes[-1] + 1):
        out[s] = Decimal("60000.00") if s in flat else Decimal(f"{value:.2f}")
        value = 60_000.0 if s in flat else value * (1 + rng.gauss(0, sigma))
    return out


def _tick(s: int, value: Decimal, delay_ns: int = SECOND // 5, tag: str = "") -> IndexTick:
    return IndexTick("BRTI", s, value, s * SECOND + delay_ns, f"index-{s}{tag}")


def _true(values: dict[int, Decimal]) -> list[IndexTick]:
    return [_tick(s, v) for s, v in values.items()]


def _received(values: dict[int, Decimal], kinds: dict[int, str]) -> tuple[IndexTick, ...]:
    odd = {c - 40: k for c, k in kinds.items()}
    out = []
    for s, v in values.items():
        kind = odd.get(s)
        if kind != "index_gap_in_window":
            out.append(_tick(s, v, 15 * SECOND if kind == "index_late_in_window" else SECOND // 5))
        if kind == "index_conflict":
            out.append(_tick(s, v + 1, SECOND // 4, "b"))
    return tuple(out)


def _definitions(ticker: str, strike_e2: int, opened: int, close: int, seen: int, kind: str) -> list[Fact]:
    def fact(order: int, at_s: int, strike: str | None, close_s: int) -> Fact:
        row = {"ticker": ticker, "strike": strike, "close": close_s}
        d = ContractDefinition(
            digest(row), ENVIRONMENT, ticker, ticker, SERIES, 0, "binary", "greater_or_equal" if strike else None, "known" if strike else "pending", strike, None, "USD",
            opened * SECOND, close_s * SECOND, True, (close_s + 86_400) * SECOND, 60, (PriceRange(0, 10_000, 100),), 1, "synthetic-fee", "synthetic-template", "synthetic", "0" * 64,
        )  # fmt: skip
        return Fact((ENVIRONMENT, "contract", ticker), (order,), Contract(d, "greater_or_equal", "binary_1usd", BRTI_15M, None), f"definition-{close}-{order}", at_s * SECOND, "V1", at_s * SECOND)

    text = f"{strike_e2 // 100}.{strike_e2 % 100:02d}"
    out = [fact(0, opened - 300, None, close), fact(1, seen, text, close)]
    return out + [fact(2, close - 90, text, close - EARLY_S)] if kind == "closed_early" else out


def _books(rng: random.Random, ticker: str, opened: int, close: int, kind: str) -> list[Fact]:
    """盘口与指数无关，只提供形状正确的档位；任何比较都不得解读为优势。"""
    out, mid = [], 50
    for s in range(opened, close, 2):
        mid = min(90, max(10, mid + rng.choice((-1, 0, 1))))
        at = s * SECOND + 300_000_000
        side = lambda sign: tuple(((mid + sign * (k + 1)) * 100, rng.randrange(100, 5_000)) for k in range(7))  # noqa: E731
        bids, asks = side(-1), side(1)
        if kind == "one_sided_book" and s >= close - 200:
            asks = ()
        broken = kind == "book_break" and close - 130 <= s < close - 40
        value = None if broken else Book(bids, asks, at, at, at - 50_000_000, f"snapshot-{close}", "a")
        out.append(Fact((ENVIRONMENT, "book", ticker), (s,), value, f"book-{close}-{s}", at, "V1", at))
    return out


def _feeds(ticker: str, opened: int, close: int) -> list[Fact]:
    """开盘前两分钟订阅，每 5 秒收到一次心跳。"""
    since, entity = (opened - 120) * SECOND, (ENVIRONMENT, "trade_feed", ticker)
    return [Fact(entity, (s,), TradeFeed(since, s * SECOND), f"heartbeat-{ticker}-{s}", s * SECOND + SECOND // 10, "V1", s * SECOND) for s in range(opened - 115, close, 5)]


def _trades(rng: random.Random, ticker: str, opened: int, close: int) -> list[PublicTrade]:
    out = []
    for i in range(rng.randrange(40, 120)):
        at = rng.randrange(opened * SECOND, close * SECOND)
        out.append(PublicTrade(f"{ticker}-{i}", ticker, rng.randrange(10, 90) * 100, rng.randrange(1, 50) * 100, rng.choice(("yes", "no")), i % 20 == 0, at // 10**6, at + 80_000_000, f"trade-{close}-{i}"))
    return out


def manifest(w: World, *, seed: int, commit: str, spec: Spec = Spec()) -> Manifest:
    allowed = License(**dict.fromkeys(("collect", "store", "local_use", "training", "external_transfer", "redistribution"), "allowed"), basis="合成数据")
    facts = {"definitions": w.definitions, "books": w.books, "trades": w.trades, "trade_feeds": w.feeds, "index": w.ticks}
    inputs = facts | {"universe": universe(ENVIRONMENT, w.plan, w.contracts(), exploratory=w.exploratory)}
    asked = {"contracts": "explore_as_of"} if w.exploratory else {}
    closes = [p.close_ns for p in w.plan]
    return Manifest(ENVIRONMENT, commit, closes[0] - LENGTH_S * SECOND, closes[-1], tuple(Origin(s, allowed, Coverage(deployed=False, collected=False), (SERIES,)) for s in SOURCES),
                    (*((k, text_sha256(sorted(map(repr, v)))) for k, v in inputs.items()), ("rules", text_sha256(w.rules()))), max(x.available_at_ns for v in facts.values() for x in v), {"samples": DEFINITION},
                    feature_set(spec, exploratory=w.exploratory).feature_version, seed, asked | {"endpoint": spec.convention.endpoint, "rounding": spec.convention.rounding})  # fmt: skip
