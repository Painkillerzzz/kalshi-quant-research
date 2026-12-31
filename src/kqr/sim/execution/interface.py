"""模拟执行适配器的接口。

只有类型，没有撮合逻辑。价格一律为 YES 轴（`_e4`），数量 `_e2`，时间为 UTC 纳秒整数。
`Side.BID` 等于做多 YES，`Side.ASK` 等于做多 NO；取补只在标准层做，这里没有取补函数。

合约规则与委托类型归合约规则和账户内核所有，各自合入前 `MarketRules`、`OrderRequest` 是本地替身。
撮合代码对盘口只依赖 `MatchBook` 协议；盘口重建的 `matchable` 答案经转换后传入，`DepthBook` 供合成数据使用。
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import Protocol

from kqr.core.canonical import fixed, utc_ns

PRICE_ONE_E4 = 10_000


def _whole(value) -> bool:
    return type(value) is int


class Side(StrEnum):
    BID = "bid"
    ASK = "ask"

    @property
    def opposite(self) -> "Side":
        return Side.ASK if self is Side.BID else Side.BID


class TimeInForce(StrEnum):
    IOC = "ioc"
    FOK = "fok"
    GTC = "gtc"


class MarketStatus(StrEnum):
    ACTIVE = "active"
    PAUSED = "paused"
    CLOSED = "closed"


class BookMode(StrEnum):
    CONTINUOUS = "continuous"
    """快照加连续增量。"""
    SNAPSHOT = "snapshot"
    """离散快照，两次之间的路径未知。"""


class Grade(IntEnum):
    """证据等级，可比较；一个区间取全部输入的最低档。"""

    UNUSABLE = 0
    A = 1
    B = 2
    C = 3


class ReportKind(StrEnum):
    ACCEPTED = "accepted"
    FILL = "fill"
    RESTED = "rested"
    CANCELED = "canceled"
    REJECTED = "rejected"
    CANCEL_REJECTED = "cancel_rejected"


@dataclass(frozen=True)
class PriceGrid:
    """合法价位，每段为 (起, 止, 步长)，单位 e4。"""

    ranges: tuple[tuple[int, int, int], ...]

    def __post_init__(self):
        if not self.ranges:
            raise ValueError("价格网格为空")
        last = 0
        for start, end, step in self.ranges:
            if not (last <= start < end <= PRICE_ONE_E4 and step > 0 and (end - start) % step == 0):
                raise ValueError(f"价格网格不合法: {(start, end, step)}")
            last = end

    def contains(self, price_e4: int) -> bool:
        return 0 < price_e4 < PRICE_ONE_E4 and any(
            start <= price_e4 <= end and (price_e4 - start) % step == 0 for start, end, step in self.ranges)

    def shift(self, price_e4: int, ticks: int) -> int | None:
        """移动若干档；移出 (0, 1) 或进入无网格的区间时返回空值。"""
        if not self.contains(price_e4):
            raise ValueError(f"{price_e4} 不是合法档位")
        for _ in range(abs(ticks)):
            if ticks > 0:
                step = next((s for a, b, s in self.ranges if a <= price_e4 < b), None)
            else:
                step = next((-s for a, b, s in self.ranges if a < price_e4 <= b), None)
            if step is None or not self.contains(price_e4 + step):
                return None
            price_e4 += step
        return price_e4


@dataclass(frozen=True)
class MarketRules:
    """撮合需要的合约字段。"""

    market: str
    exchange_index: int
    open_ns: int
    close_ns: int
    grid: PriceGrid
    count_step_e2: int
    definition_sha256: str

    def __post_init__(self):
        if self.close_ns <= self.open_ns or self.count_step_e2 <= 0:
            raise ValueError("合约时间或数量步长不合法")

    @classmethod
    def from_contract_version(cls, row: Mapping) -> "MarketRules":
        """读取 `contract_version` 合同的字段。"""
        ranges = tuple((fixed(r["start"], 4), fixed(r["end"], 4), fixed(r["step"], 4)) for r in row["price_ranges"])
        return cls(row["ticker"], row["exchange_index"], utc_ns(row["open_time"]), utc_ns(row["close_time"]),
                   PriceGrid(ranges), row["count_step_e2"], row["definition_sha256"])


class MatchBook(Protocol):
    """撮合对盘口的全部要求。实现可以是可变的实时簿，只要每次变化后都通知适配器。"""

    market: str
    as_of_ns: int
    """盘口最后一次确认的交易所时刻，不得晚于撮合时刻。"""
    evidence_id: str
    mode: BookMode
    valid: bool
    invalid_reason: str | None

    def levels(self, side: Side) -> Iterable[tuple[int, int]]:
        """按价优给出 (YES 轴价格, 公开数量)。"""

    def quantity(self, side: Side, price_e4: int) -> int:
        """某一价位的公开数量，没有则为零。"""


@dataclass(frozen=True)
class DepthBook:
    """合成盘口，`MatchBook` 的本地替身。"""

    market: str
    as_of_ns: int
    evidence_id: str
    bids: Mapping[int, int] = field(default_factory=dict)
    asks: Mapping[int, int] = field(default_factory=dict)
    mode: BookMode = BookMode.CONTINUOUS
    valid: bool = True
    invalid_reason: str | None = None

    def __post_init__(self):
        for price, count in (*self.bids.items(), *self.asks.items()):
            if not (_whole(price) and _whole(count) and 0 < price < PRICE_ONE_E4 and count > 0):
                raise ValueError(f"盘口档位不合法: {(price, count)}")
        if self.valid == bool(self.invalid_reason):
            raise ValueError("无效盘口须写明原因，有效盘口不得带原因")

    def _side(self, side: Side) -> Mapping[int, int]:
        return self.bids if side is Side.BID else self.asks

    def levels(self, side: Side) -> Iterable[tuple[int, int]]:
        return sorted(self._side(side).items(), reverse=side is Side.BID)

    def quantity(self, side: Side, price_e4: int) -> int:
        return self._side(side).get(price_e4, 0)


@dataclass(frozen=True)
class ArrivalQuote:
    """委托到达时的公开最优买卖价，YES 轴，未扣模拟消耗。供归因计算延迟与深度滑点，事后无法补出。"""

    best_bid: tuple[int, int] | None
    best_ask: tuple[int, int] | None
    book_as_of_ns: int | None
    book_evidence_id: str | None
    unavailable_reason: str | None

    @classmethod
    def of(cls, book: MatchBook | None) -> "ArrivalQuote":
        if book is None:
            return cls(None, None, None, None, "no_book")
        if not book.valid:
            return cls(None, None, book.as_of_ns, book.evidence_id, book.invalid_reason)
        return cls(next(iter(book.levels(Side.BID)), None), next(iter(book.levels(Side.ASK)), None),
                   book.as_of_ns, book.evidence_id, None)


@dataclass(frozen=True)
class OrderRequest:
    client_order_id: str
    market: str
    side: Side
    limit_yes_price_e4: int
    count_e2: int
    tif: TimeInForce
    expires_ns: int | None = None

    def __post_init__(self):
        if not self.client_order_id or not self.market:
            raise ValueError("缺少委托标识或市场")
        object.__setattr__(self, "side", Side(self.side))
        object.__setattr__(self, "tif", TimeInForce(self.tif))
        if not (_whole(self.limit_yes_price_e4) and 0 < self.limit_yes_price_e4 < PRICE_ONE_E4):
            raise ValueError("限价须为 (0, 1) 内的整数 e4")
        if not (_whole(self.count_e2) and self.count_e2 > 0):
            raise ValueError("数量须为正整数 e2")
        if self.expires_ns is not None and self.tif is not TimeInForce.GTC:
            raise ValueError("只有 GTC 可以带到期时刻")


@dataclass(frozen=True)
class SimulatedFill:
    """一笔模拟成交，每吃一档一笔，全部为 taker。费用由账户内核计算，这里不含费用。"""

    fill_id: str
    side: Side
    yes_price_e4: int
    """计入账本的价格，压力情景下可能差于公开价位。"""
    count_e2: int
    level_price_e4: int
    """消耗的公开价位。"""
    level_public_e2: int
    level_consumed_before_e2: int
    book_as_of_ns: int
    book_evidence_id: str
    grade: Grade


@dataclass(frozen=True)
class ExecutionReport:
    """交易所时刻的回报。回报延迟由回放调度，`at_ns` 不是策略得知的时刻。

    `canceled` 与 `rejected` 之前不得释放预留；`remaining_e2` 是该回报之后仍有效或被撤的数量。
    """

    report_id: str
    kind: ReportKind
    at_ns: int
    market: str
    client_order_id: str
    order_id: str | None
    remaining_e2: int
    reason: str | None = None
    fill: SimulatedFill | None = None
    arrival: ArrivalQuote | None = None
    """只在 `accepted` 与委托的 `rejected` 上给出。"""


class ExecutionAdapter(Protocol):
    """回放、纸面共用的模拟执行语义。所有 `at_ns` 为交易所时刻，调用须按时间不倒退。

    每个方法都先处理到期与收盘，因此返回值可能包含其他委托的回报。
    """

    def define_market(self, rules: MarketRules, at_ns: int) -> tuple[ExecutionReport, ...]: ...

    def on_book(self, book: MatchBook, at_ns: int) -> tuple[ExecutionReport, ...]: ...

    def on_status(self, market: str, status: MarketStatus, at_ns: int) -> tuple[ExecutionReport, ...]: ...

    def on_grade(self, market: str, grade: Grade, at_ns: int) -> tuple[ExecutionReport, ...]: ...

    def submit(self, request: OrderRequest, at_ns: int) -> tuple[ExecutionReport, ...]:
        """委托到达交易所。"""

    def cancel(self, market: str, client_order_id: str, at_ns: int) -> tuple[ExecutionReport, ...]:
        """撤单请求到达交易所。请求本身不改变预留。"""

    def advance(self, at_ns: int) -> tuple[ExecutionReport, ...]: ...

    def next_timer_ns(self) -> int | None:
        """下一个需要唤醒的到期或收盘时刻。"""

    def find(self, market: str, client_order_id: str) -> tuple[ExecutionReport, ...]:
        """查单：该委托至今的全部回报，未到达则为空。用于丢失回报后的核对。"""
