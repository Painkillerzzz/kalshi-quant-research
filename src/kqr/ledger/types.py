"""意图、订单、成交与分录类型。

价格一律为 YES 轴 e4，数量 e2，金额 e6，时间为 UTC 纳秒。`outcome_side` 表示做多哪一边：
`yes` 等于买 YES 或卖 NO，`no` 等于买 NO 或卖 YES。是开仓还是平仓由账本按现有持仓净额决定。
"""

from dataclasses import asdict, dataclass, fields, is_dataclass
from fractions import Fraction
from functools import cache
from types import NoneType, UnionType
from typing import get_args, get_origin, get_type_hints

ONE_E4 = 10_000
ENVIRONMENTS = {"prod", "demo", "paper", "replay", "synthetic"}
ALLOWED = {
    "environment": ENVIRONMENTS,
    "outcome_side": {"yes", "no"},
    "tif": {"ioc", "fok", "gtc"},
    "role": {"taker", "maker"},
    "status": {"verified", "scenario"},
    "move_type": {"external_flow", "adjustment"},
    "reason": {"filled", "ioc_remainder", "fok_unfilled", "cancelled", "expired", "rejected"},
    "cause_type": {"fill", "fee", "reserve", "release", "settlement", "correction", "external_flow", "adjustment"},
}
ACCOUNTS = (
    "cash_available", "cash_reserved", "position_cost", "fees", "settlement", "realized_pnl", "external_flow", "adjustment",
)
POSITIVE = {"count_e2", "count_step_e2"}
NON_NEGATIVE = {"exchange_index", "subaccount", "filled_count_e2", "exec_seq", "revision", "trade_fee_e6", "rounding_e6", "rebate_e6"}
MAY_BE_EMPTY = {"note"}


def own_price_e4(outcome_side: str, yes_price_e4: int) -> int:
    """自己这一边每张付出的价格。全系统只有账本为记成本而取补，结果不再作为市场价格传出。"""
    return yes_price_e4 if outcome_side == "yes" else ONE_E4 - yes_price_e4


def _matches(value, hint) -> bool:
    if isinstance(hint, UnionType):
        return any(_matches(value, h) for h in get_args(hint))
    if get_origin(hint) is tuple:
        args = get_args(hint)
        if type(value) is not tuple:
            return False
        if args[-1] is Ellipsis:
            return all(_matches(v, args[0]) for v in value)
        return len(value) == len(args) and all(map(_matches, value, args))
    return value is None if hint is NoneType else type(value) is hint


def _has_blank(value) -> bool:
    return value == "" or type(value) is tuple and any(map(_has_blank, value))


_hints = cache(get_type_hints)


class _Checked:
    """构造即校验。整数不接受浮点与布尔，标识不接受空串。"""

    def __post_init__(self):
        for name, hint in _hints(type(self)).items():
            value = getattr(self, name)
            bad = not _matches(value, hint)
            bad = bad or name in ALLOWED and value not in ALLOWED[name]
            bad = bad or _has_blank(value) and name not in MAY_BE_EMPTY
            bad = bad or name in POSITIVE and value <= 0 or name in NON_NEGATIVE and value < 0
            if bad:
                raise ValueError(f"{type(self).__name__}.{name} 不合法: {value!r}")


@dataclass(frozen=True)
class MarketRef(_Checked):
    """合约定义版本中账本要用的部分。分片号读自定义版本，不按类别推断。"""

    ticker: str
    event_ticker: str
    series_ticker: str
    exchange_index: int
    count_step_e2: int
    payout_model: str


@dataclass(frozen=True)
class FeeTerms(_Checked):
    """某一生效区间的费率。`*_rate` 为系数乘以乘数后的十进制文本；`maker_rate=None` 表示不知道，不表示免费。"""

    fee_version_id: str
    taker_rate: str
    maker_rate: str | None
    effective_from_ns: int
    effective_to_ns: int | None
    status: str

    def __post_init__(self):
        super().__post_init__()
        for rate in (self.taker_rate, self.maker_rate):
            # 不小于 1 时，单位成本不再随价格单调，限价处不是最坏价格，预留上界不成立
            if rate is not None and not 0 <= Fraction(rate) < 1:
                raise ValueError(f"费率须在 [0, 1): {rate}")
        if self.effective_to_ns is not None and self.effective_to_ns <= self.effective_from_ns:
            raise ValueError("费率生效区间为空")

    def covers(self, at_ns: int) -> bool:
        return self.effective_from_ns <= at_ns and (self.effective_to_ns is None or at_ns < self.effective_to_ns)


@dataclass(frozen=True)
class Intent(_Checked):
    """策略给出的意图，也是订单的身份：一条意图至多对应一张订单，`intent_id` 即 `client_order_id`。"""

    environment: str
    intent_id: str
    strategy_id: str
    market: MarketRef
    outcome_side: str
    limit_yes_e4: int
    count_e2: int
    tif: str
    decided_at_ns: int
    valid_until_ns: int
    signal_evidence: tuple[str, ...]
    expected_edge_e6: int | None  # 每张预计净优势
    subaccount: int = 0

    def __post_init__(self):
        super().__post_init__()
        if not 0 < self.limit_yes_e4 < ONE_E4:
            raise ValueError(f"限价须在 0 与 1 美元之间: {self.limit_yes_e4}")
        if self.count_e2 % self.market.count_step_e2:
            raise ValueError(f"数量 {self.count_e2} 不是步长 {self.market.count_step_e2} 的倍数")
        if self.valid_until_ns < self.decided_at_ns:
            raise ValueError("意图在决策前已失效")


@dataclass(frozen=True)
class Fill(_Checked):
    """本人的一笔成交。与公开逐笔不是同一类型，不可互换。

    `(exec_at_ns, exec_seq)` 是交易所一侧的先后；`exec_seq` 由撮合端或适配器给出，不得取自成交 ID 的字典序。
    """

    environment: str
    fill_id: str
    intent_id: str
    ticker: str
    outcome_side: str
    yes_price_e4: int
    count_e2: int
    role: str
    exec_at_ns: int
    exec_seq: int
    evidence_id: str
    subaccount: int = 0

    def __post_init__(self):
        super().__post_init__()
        if not 0 < self.yes_price_e4 < ONE_E4:
            raise ValueError(f"成交价须在 0 与 1 美元之间: {self.yes_price_e4}")


# 以下为送入账本的事实


@dataclass(frozen=True)
class CashMove(_Checked):
    """外部资金进出或调整。正数为入账。"""

    environment: str
    move_id: str
    move_type: str
    exchange_index: int
    amount_e6: int
    evidence_id: str

    def __post_init__(self):
        super().__post_init__()
        if not self.amount_e6:
            raise ValueError("资金变动为零")


@dataclass(frozen=True)
class Reserve(_Checked):
    """为意图申请预留。`fees` 须连续覆盖决策到失效的全部时段；空表示费率未知。"""

    intent: Intent
    fees: tuple[FeeTerms, ...]
    allow_reduce: bool
    evidence_id: str


@dataclass(frozen=True)
class CancelRequested(_Checked):
    """已请求撤单。只留痕，不释放预留。"""

    environment: str
    intent_id: str
    evidence_id: str


@dataclass(frozen=True)
class FillBooking(_Checked):
    """成交入账。`fee` 为成交时刻适用的费率，未知时为空，该笔被隔离。"""

    fill: Fill
    fee: FeeTerms | None


@dataclass(frozen=True)
class OrderClosed(_Checked):
    """订单已确认终态。`filled_count_e2` 是对方声明的累计成交，成交尚未到齐时差额继续占用预留。"""

    environment: str
    intent_id: str
    filled_count_e2: int
    reason: str
    evidence_id: str


@dataclass(frozen=True)
class CloseCorrected(_Checked):
    """人工查单后更正终态的累计成交，例如误判未下成、其后又出现成交。以最大的 `revision` 为准。"""

    environment: str
    intent_id: str
    revision: int
    filled_count_e2: int
    note: str
    evidence_id: str

    def __post_init__(self):
        super().__post_init__()
        if not self.revision or not self.note:
            raise ValueError("更正须有大于零的修订号与复核说明")


@dataclass(frozen=True)
class Determination(_Checked):
    """结果公布。更正使用更大的 `revision`。不产生资金。"""

    environment: str
    ticker: str
    revision: int
    yes_value_e4: int
    determined_at_ns: int
    evidence_id: str

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.yes_value_e4 <= ONE_E4:
            raise ValueError(f"结算值须在 0 与 1 美元之间: {self.yes_value_e4}")


@dataclass(frozen=True)
class SettlementPaid(_Checked):
    """某一版结果的资金到账。"""

    environment: str
    ticker: str
    revision: int
    paid_at_ns: int
    evidence_id: str


@dataclass(frozen=True)
class Statement(_Checked):
    """对账单：某分户的总现金与带符号净持仓（YES 为正）。"""

    environment: str
    statement_id: str
    exchange_index: int
    cash_total_e6: int
    positions: tuple[tuple[str, int], ...]
    evidence_id: str

    def __post_init__(self):
        super().__post_init__()
        if len({t for t, _ in self.positions}) != len(self.positions):
            raise ValueError("对账单内同一市场出现多次")


@dataclass(frozen=True)
class Reviewed(_Checked):
    """人工复核某一异常后恢复加仓。异常本身仍留在记录中。"""

    environment: str
    review_id: str
    incident_id: str
    note: str
    evidence_id: str


FACTS = {c.__name__: c for c in (
    CashMove, Reserve, CancelRequested, FillBooking, OrderClosed, CloseCorrected, Determination, SettlementPaid, Statement,
    Reviewed,
)}


def encode(fact) -> dict:
    """转为可写成 JSON 的字典，带类型名。"""
    if type(fact).__name__ not in FACTS:
        raise ValueError(f"不是账本事实: {type(fact).__name__}")
    return {"fact": type(fact).__name__, **asdict(fact)}


def _build(hint, value):
    """按类型还原。形状不符即拒绝，不把字符串或映射当作数组遍历；标量由构造时校验。"""
    if isinstance(hint, UnionType):
        return None if value is None else _build(next(h for h in get_args(hint) if h is not NoneType), value)
    if get_origin(hint) is tuple:
        args = get_args(hint)
        if type(value) not in (list, tuple) or args[-1] is not Ellipsis and len(value) != len(args):
            raise ValueError(f"应为数组 {hint}: {value!r}")
        return tuple(_build(args[0] if args[-1] is Ellipsis else args[i], v) for i, v in enumerate(value))
    if is_dataclass(hint):
        _require_keys(value, {f.name for f in fields(hint)}, hint.__name__)
        hints = _hints(hint)
        return hint(**{k: _build(hints[k], v) for k, v in value.items()})
    return value


def _require_keys(row, keys: set[str], what: str) -> None:
    if type(row) is not dict or set(row) != keys:
        raise ValueError(f"{what} 字段不符: {row!r}")


def decode(row: dict):
    if type(row) is not dict or type(row.get("fact")) is not str or row["fact"] not in FACTS:
        raise ValueError(f"不是账本事实: {row!r}")
    return _build(FACTS[row["fact"]], {k: v for k, v in row.items() if k != "fact"})


def _read_leg(row) -> tuple[str, int]:
    """逐腿核对原始两列再合为带符号金额。负数、布尔、双边非零都会在相减后伪装成另一笔，须先拒绝。"""
    _require_keys(row, {"account", "debit_e6", "credit_e6"}, "分录腿")
    debit, credit = row["debit_e6"], row["credit_e6"]
    if type(debit) is not int or type(credit) is not int or min(debit, credit) != 0 or debit == credit:
        raise ValueError(f"借贷两列须为非负整数且恰有一列非零: {row!r}")
    return row["account"], debit - credit


@dataclass(frozen=True)
class LedgerEntry(_Checked):
    """一条分录。`legs` 为 (科目, 金额)，借方为正。写出时符合 contracts/ledger_entry.schema.json。"""

    entry_id: str
    cause_type: str
    cause_id: str
    evidence_id: str
    exchange_index: int
    at_ns: int
    legs: tuple[tuple[str, int], ...]
    reverses: str | None

    def __post_init__(self):
        super().__post_init__()
        if len(self.legs) < 2 or any(a not in ACCOUNTS or not v for a, v in self.legs):
            raise ValueError(f"分录科目或金额不合法: {self.legs}")
        if sum(v for _, v in self.legs):
            raise ValueError(f"{self.entry_id} 借贷不平")

    def to_row(self) -> dict:
        legs = [{"account": a, "debit_e6": max(v, 0), "credit_e6": max(-v, 0)} for a, v in self.legs]
        return {f.name: legs if f.name == "legs" else getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_row(cls, row: dict) -> "LedgerEntry":
        _require_keys(row, {f.name for f in fields(cls)}, cls.__name__)
        if type(row["legs"]) is not list:
            raise ValueError(f"legs 应为数组: {row['legs']!r}")
        return cls(**row | {"legs": tuple(map(_read_leg, row["legs"]))})


@dataclass(frozen=True)
class FillPosting(_Checked):
    """一笔成交当前有效的入账明细，供归因与反查。更正后以最新一条为准。"""

    fill_id: str
    intent_id: str
    ticker: str
    entry_id: str
    closed_e2: int
    opened_e2: int
    trade_fee_e6: int
    rounding_e6: int
    rebate_e6: int
    cash_e6: int
    realized_pnl_e6: int
    fee_version_id: str

    @property
    def net_fee_e6(self) -> int:
        return self.trade_fee_e6 + self.rounding_e6 - self.rebate_e6
