"""合约目录接到回放的两侧。策略一侧按本方收到时刻查询；交易所一侧按来源时刻确定规则何时改变，含事后信息，不得交给策略。

目录只能把一次变更夹在一个区间里：来源最近一次仍给出旧值，到来源最早给出新值。所以两端各跑一遍，结论不同则报告区间。
"""

from bisect import bisect_right
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum

from kqr.catalog.contracts import COUNT_STEP_E2, ContractTable
from kqr.catalog.types import ContractQuery, RuleChange
from kqr.replay.api import Entity, Event, Kind, Tier
from kqr.replay.record import lines_sha256, plain
from kqr.sim.evidence import Grade
from kqr.sim.taker import PriceGrid
from kqr.sim.venue import MarketRules

FIELDS = ("close_time_ns", "open_time_ns", "price_ranges")


class VisibleContracts:
    """策略可见的合约定义，查询实体为（环境, "contract", ticker）。"""

    def __init__(self, contracts: ContractQuery):
        self.contracts = contracts

    def as_of(self, entity: Entity, decision_time_ns: int, *, max_age_ns: int | None, min_tier: str = "V2"):
        environment, _, ticker = entity
        return self.contracts.contract_as_of(environment, ticker, decision_time_ns, max_age_ns=max_age_ns, min_tier=min_tier)


class Edge(StrEnum):
    """变更时刻取区间的哪一端。"""

    LATE = "late"  # 上界
    EARLY = "early"  # 下界


@dataclass(frozen=True)
class _Span:
    start_ns: int  # 自此生效，到下一段为止
    change: RuleChange

    @property
    def value(self) -> object | None:
        return None if self.change.reason else self.change.value


class ExchangeRules:
    """各市场的规则随时间的变化。用 `SimVenue.from_contracts` 交给撮合，再由 `replay_from_books` 取出 `events()` 并入回放，三者因此出自同一个对象。

    | 情形 | 规则 | 证据等级 |
    |---|---|---|
    | 变更区间之内 | 按所取的一端 | 至多 B：两端结论可能不同，只支持成交与损益区间 |
    | 首个取值之前、来源矛盾、读不出 | 无，按不可交易处理，不沿用旧值 | UNUSABLE |
    | 各字段单独可读，但收盘不晚于开盘 | 无，不沿用旧值，到组合恢复合法为止 | UNUSABLE |
    | 任一字段出现过没有来源时刻的取值 | 该市场自始至终无规则 | UNUSABLE |
    """

    def __init__(self, contracts: ContractTable, environment: str, tickers: Iterable[str], edge: Edge):
        self.contracts, self.environment, self.edge, self.tickers = contracts, environment, Edge(edge), tuple(sorted(set(tickers)))
        self._spans: dict[str, dict[str, list[_Span]]] = {}
        self._between: dict[str, list[tuple[int, int]]] = {}  # 各次变更的半开区间
        used = []
        for ticker in self.tickers:
            history = [c for c in contracts.history(environment, ticker) if c.field in FIELDS]
            used += [[ticker, plain(c)] for c in history]
            self._between[ticker] = []
            self._spans[ticker] = {f: self._read([c for c in history if c.field == f], self._between[ticker]) for f in FIELDS}
        self.changes_sha256 = lines_sha256(used)
        """所用目录内容的摘要，与取哪一端无关：两端各跑一遍时据此认出是同一版目录。"""

    def _read(self, line: list[RuleChange], between: list[tuple[int, int]]) -> list[_Span]:
        if undated := [c for c in line if c.reason == "undated"]:
            return [_Span(0, undated[0])]
        spans: list[_Span] = []
        for c in line:
            old = spans[-1] if spans else None
            if c.by_ns is None:  # 来源矛盾：从仍能证明旧值的最后时刻起就未知
                start = c.after_ns + 1 if c.after_ns is not None else 0 if old is None else old.change.by_ns or old.start_ns
                while spans and spans[-1].start_ns >= start:
                    spans.pop()
            else:
                start = c.by_ns + c.precision_ns
                if old is not None and old.value is not None:
                    low = old.start_ns if c.after_ns is None else c.after_ns + 1
                    between.append((low, start))
                    if self.edge is Edge.EARLY:
                        start = max(low, old.start_ns)
            spans.append(_Span(start, c))
        return spans

    def rules(self, ticker: str, at_ns: int) -> MarketRules | None:
        if self.unusable(ticker, at_ns):
            return None
        close_ns, open_ns, ranges = (s.value for s in self._at(ticker, at_ns))
        return MarketRules(PriceGrid(tuple((r.start_e4, r.end_e4, r.step_e4) for r in ranges)), COUNT_STEP_E2, open_ns, close_ns)

    def unusable(self, ticker: str, at_ns: int) -> str | None:
        """此刻没有规则的原因，可用时为空。各字段分别读出，所以合起来是否成立要在这里查，不能等撮合报错而连累其他市场。"""
        spans = self._at(ticker, at_ns)
        if None in spans:
            return "unknown"
        if reason := next((s.change.reason for s in spans if s.change.reason), None):
            return reason
        close_ns, open_ns, _ = (s.value for s in spans)
        return None if open_ns < close_ns else "close_not_after_open"

    def _at(self, ticker: str, at_ns: int) -> list[_Span | None]:
        """各字段此刻所在的段，次序同 FIELDS，首个取值之前为空。"""
        lines = self._spans.get(ticker, {})
        found = [(line, bisect_right(line, at_ns, key=lambda s: s.start_ns)) for line in (lines.get(f, []) for f in FIELDS)]
        return [line[n - 1] if n else None for line, n in found]

    def graded(self, grade: Callable[[str, int], Grade]) -> Callable[[str, int], Grade]:
        """在原有等级上，按规则的证据降级，不抬高。"""

        def lowered(ticker: str, at_ns: int) -> Grade:
            if self.unusable(ticker, at_ns):
                return Grade.UNUSABLE
            between = any(low <= at_ns < high for low, high in self._between[ticker])
            return min(grade(ticker, at_ns), Grade.B) if between else grade(ticker, at_ns)

        return lowered

    def events(self) -> list[Event]:
        """每个字段的每一段一条 MARKET_RULES，含首段，使清单的事件摘要也约束撮合所用的规则。

        事件时刻是所取的生效时刻，来源原有的两端写在内容里；`unusable` 为该时刻三个字段合起来不可用的原因。它不能早于规则实际改变：先叫醒撮合，撮合查到的仍是旧规则，之后就不再核对。
        """
        out = []
        for ticker, fields in self._spans.items():
            spans = sorted((s for line in fields.values() for s in line), key=lambda s: s.start_ns)
            for n, s in enumerate(spans):
                c = s.change
                value = [[r.start_e4, r.end_e4, r.step_e4] for r in s.value] if c.field == "price_ranges" and s.value else s.value
                body = {"field": c.field, "value": value, "reason": c.reason, "after_ns": c.after_ns, "by_ns": c.by_ns, "precision_ns": c.precision_ns, "edge": str(self.edge), "related_evidence": list(c.related_evidence), "unusable": self.unusable(ticker, s.start_ns)}
                out.append(Event(f"rules:{ticker}", n, Kind.MARKET_RULES, (self.environment, ticker), s.start_ns, 1, c.known_at_ns, Tier.V1, c.evidence_id, body))
        return out
