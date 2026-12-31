"""合约目录接到回放的两侧。策略一侧按本方收到时刻查询；交易所一侧按来源时刻确定规则何时改变，含事后信息，不得交给策略。

目录只能把一次变更夹在一个区间里：下界为来源最近一次仍给出旧内容的时刻，上界为来源时刻。所以两端各跑一遍，结论不同则报告区间。
"""

from bisect import bisect_right
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum

from kqr.catalog.types import Contract, ContractChange, ContractQuery
from kqr.replay.api import Entity, Event, Kind, Tier
from kqr.sim.evidence import Grade
from kqr.sim.taker import PriceGrid
from kqr.sim.venue import MarketRules


class VisibleContracts:
    """策略可见的合约定义，查询实体为（环境, "contract", ticker）。"""

    def __init__(self, contracts: ContractQuery):
        self._contracts = contracts

    def as_of(self, entity: Entity, decision_time_ns: int, *, max_age_ns: int | None, min_tier: str = "V2"):
        environment, _, ticker = entity
        return self._contracts.contract_as_of(environment, ticker, decision_time_ns, max_age_ns=max_age_ns, min_tier=min_tier)


class Edge(StrEnum):
    """变更时刻取区间的哪一端。"""

    LATE = "late"  # 上界
    EARLY = "early"  # 下界


@dataclass(frozen=True)
class _Version:
    at_ns: int  # 自此生效
    rules: MarketRules | None  # 市场字段不合约定时为空，按不可交易处理
    change: ContractChange


def market_rules(contract: Contract) -> MarketRules:
    d = contract.definition
    return MarketRules(PriceGrid(tuple((r.start_e4, r.end_e4, r.step_e4) for r in d.price_ranges)), d.count_step_e2, d.open_time_ns, d.close_time_ns)


class ExchangeRules:
    """各市场的规则随时间的变化。`rules` 与 `graded(...)` 交给 SimVenue，`events()` 并入回放事件，三者须出自同一个对象。

    首版自始有效：在此之前没有任何记录。变更区间内两端结论可能不同，单跑一端不能当作确定，所以区间内证据等级至多为 B，只支持成交与损益区间。
    只有上界的，区间自上一版起算；没有来源时刻的，自收到时起用，存疑到下一版有据为止。
    """

    def __init__(self, contracts: ContractQuery, environment: str, tickers: Iterable[str], edge: Edge):
        self.environment, self.edge = environment, Edge(edge)
        self._versions: dict[str, list[_Version]] = {}
        self._doubts: dict[str, list[tuple[int, int | None]]] = {}  # 半开区间，终点为空表示直到最后
        for ticker in sorted(set(tickers)):
            self._read(ticker, contracts.history(environment, ticker))

    def _read(self, ticker: str, history: Iterable[ContractChange]) -> None:
        versions: list[_Version] = []
        doubts: list[tuple[int, int | None]] = []
        since = None  # 存疑时段的起点
        for c in history:
            if c.contract is None and (c.cause, c.reason) != ("market", "unsupported"):
                if c.reason == "conflict" and versions and since is None:
                    since = versions[-1].at_ns
                continue  # 市场字段没有变，或本方尚不能判定：沿用已知规则
            rules = market_rules(c.contract) if c.contract else None
            if not versions:
                since = c.known_at_ns if c.source_time_ns is None else None
                versions.append(_Version(c.known_at_ns if since is not None else c.source_time_ns, rules, c))
                continue
            changed = rules != versions[-1].rules
            if c.source_time_ns is None:
                if changed:
                    since = versions[-1].at_ns if since is None else since
                    versions.append(_Version(max(c.known_at_ns, versions[-1].at_ns + 1), rules, c))
                continue
            high = c.source_time_ns + c.source_precision_ns
            if since is not None:
                doubts.append((since, high))
                since = None
            if not changed:
                continue
            if after := [v for v in versions[1:] if v.at_ns >= high]:
                # 迟到的消息描述更早的变更，内容已含后来的各项；其间究竟哪些已生效不可知
                doubts.append((high, after[-1].at_ns + 1))
                versions = versions[: -len(after)]
            low = versions[-1].at_ns if c.after_ns is None else c.after_ns + 1
            doubts.append((low, high))
            at = low if self.edge is Edge.EARLY and c.after_ns is not None else high
            versions.append(_Version(max(at, versions[-1].at_ns + 1), rules, c))
        if since is not None:
            doubts.append((since, None))
        if versions:
            self._versions[ticker], self._doubts[ticker] = versions, doubts

    def rules(self, ticker: str, at_ns: int) -> MarketRules | None:
        versions = self._versions.get(ticker)
        return versions[max(bisect_right(versions, at_ns, key=lambda v: v.at_ns), 1) - 1].rules if versions else None

    def doubtful(self, ticker: str, at_ns: int) -> bool:
        """这一刻适用哪一版规则不能确定。与取哪一端无关。"""
        return any(start <= at_ns and (end is None or at_ns < end) for start, end in self._doubts.get(ticker, ()))

    def graded(self, grade: Callable[[str, int], Grade]) -> Callable[[str, int], Grade]:
        """在原有等级上，把规则存疑的时段降为至多 B。"""
        return lambda ticker, at_ns: min(grade(ticker, at_ns), Grade.B) if self.doubtful(ticker, at_ns) else grade(ticker, at_ns)

    def events(self) -> list[Event]:
        """每一版规则一条 MARKET_RULES，含首版，使清单的事件摘要也约束撮合所用的规则。

        事件时刻是所取的生效时刻，来源原有的两端写在内容里。它不能早于规则实际改变：先叫醒撮合，撮合查到的仍是旧规则，之后就不再核对。
        """
        out = []
        for ticker, versions in self._versions.items():
            for n, v in enumerate(versions):
                c, r = v.change, v.rules
                body = {"edge": str(self.edge), "source_time_ns": c.source_time_ns, "after_ns": c.after_ns, "reason": c.reason, "rules": None if r is None else {
                    "price_ranges": r.grid.ranges, "count_step_e2": r.count_step_e2, "open_ns": r.open_ns, "close_ns": r.close_ns}}  # fmt: skip
                out.append(Event(f"rules:{ticker}", n, Kind.MARKET_RULES, (self.environment, ticker), v.at_ns, 1, c.known_at_ns, Tier.V1, c.evidence_id, body))
        return out

