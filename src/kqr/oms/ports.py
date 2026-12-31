"""本包对外的两个接口：账户与执行适配器。意图、成交类型归账本所有。"""

from dataclasses import dataclass
from typing import Protocol

from kqr.ledger.types import Fill, Intent, MarketRef

# 仓库里没有真实网关，所以真实环境在这一层就拒绝
LOCAL_ENVIRONMENTS = frozenset({"synthetic", "paper", "replay"})


@dataclass(frozen=True, slots=True)
class Scopes:
    """市场所属的风险分组，来自合约定义。不适用的分组须显式写 None，两组都为空则拒绝。"""

    event: str
    station_day: str | None
    underlying: str | None


class FeeInvalid(Exception):
    """费率来源给出不合约定的答案，或查询本身出错。不得据此报价或入账。"""


class AccountFailed(Exception):
    """账本恒等式不成立，该次运行作废。已写入的事实须提交而不是回滚，否则重启后看不出作废。"""


class Account(Protocol):
    """账本的窄视图。写入发生在 OMS 的事务里：不得自行 BEGIN 或提交。回滚后实例作废，由 OMS 重新打开。

    账本作废时，任何写入与读取都抛 AccountFailed。
    """

    def quote_e6(self, intent: Intent) -> int | None:
        """最坏新增占用，随数量单调不减。费率未知时为 None。"""

    def reserve(self, intent: Intent, allow_reduce: bool, evidence_id: str, at_ns: int) -> tuple[int, str]:
        """返回批准数量与原因；数量为 0 即拒绝。"""

    def cancel_requested(self, intent_id: str, evidence_id: str, at_ns: int) -> None: ...

    def book(self, fill: Fill, market: MarketRef, at_ns: int) -> str | None:
        """入账。返回 None 表示已入账，否则为未入账原因。OMS 不会重复送入，账本若认为重复，说明标识撞了，也须给出原因。"""

    def close(self, intent_id: str, filled_count_e2: int, reason: str, evidence_id: str, at_ns: int) -> str | None:
        """声明终态与累计成交。成交未到齐的差额由账本继续占用。返回未受理原因；为空时账本终态须已是该数量，重复声明同样如此。"""

    def correct_close(self, intent_id: str, revision: int, filled_count_e2: int, note: str, evidence_id: str, at_ns: int) -> str | None:
        """人工更正已声明的终态。返回未受理原因。"""

    def record(self, fact, at_ns: int) -> str | None:
        """记入资金进出、结果公布或到账。返回未入账原因。"""

    def reserved_e6(self, intent_id: str) -> int: ...

    def positions(self) -> dict[str, int]:
        """带符号净持仓，YES 为正，不含零仓。"""

    def position_costs_e6(self) -> dict[str, int]:
        """每个市场现有持仓的最大可损失额。"""

    def cash_e6(self) -> dict[int, int]:
        """各分片总现金，含冻结。"""


@dataclass(frozen=True, slots=True)
class VenueOrder:
    order_id: str
    client_order_id: str
    ticker: str
    exchange_index: int
    status: str  # resting / canceled / executed / rejected
    filled_e2: int
    remaining_e2: int
    evidence_id: str
    reason: str | None = None  # 对方给出的终态原因，用账本 OrderClosed 的取值；没有给出就留空


@dataclass(frozen=True, slots=True)
class VenueFill:
    """对方的成交回报只带外部订单号，与意图的对应关系由 OMS 查出。"""

    fill_id: str
    order_id: str
    exchange_index: int
    ticker: str
    outcome_side: str
    yes_price_e4: int
    count_e2: int
    role: str
    exec_at_ns: int
    exec_seq: int
    evidence_id: str


@dataclass(frozen=True, slots=True)
class CancelAck:
    order_id: str
    reduced_by_e2: int
    evidence_id: str


class VenueRejected(Exception):
    """对方明确拒绝，请求没有生效。其他任何异常都按结果未知处理。"""

    def __init__(self, code: str, evidence_id: str = "none"):
        super().__init__(code)
        self.code, self.evidence_id = code, evidence_id


class Venue(Protocol):
    environment: str

    def submit(self, client_order_id: str, intent: Intent, count_e2: int) -> VenueOrder: ...

    def cancel(self, order_id: str, ticker: str, exchange_index: int) -> CancelAck: ...

    def find_orders(self, client_order_id: str, ticker: str, exchange_index: int) -> list[VenueOrder]:
        """须查完全部分页与历史分层；读取可能落后于写入。"""

    def open_orders(self) -> list[VenueOrder]: ...

    def fills(self, since_ns: int) -> list[VenueFill]: ...

    def positions(self) -> dict[str, int]: ...

    def cash_e6(self) -> dict[int, int]: ...
