"""回放的公共类型：事件、时钟、延迟、策略接口，以及撮合与账户接入点。只有类型，没有调度逻辑。

两条时间线分开：交易所线按 exchange_at_ns 推进真实可观测路径，策略线只看得到 available_at_ns 已过的内容。
订单与成交的字段由账户内核定义，这里只看外壳（请求、回报的标识与所属市场），正文原样传递。
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from decimal import Decimal
from enum import StrEnum
from types import MappingProxyType
from typing import Protocol

ENVIRONMENTS = ("prod", "demo", "paper", "synthetic")
Entity = tuple[str, ...]  # 首项为环境，与可见性查询一致；市场为（环境, ticker）


def frozen(value):
    """深层冻结并与原输入脱钩。拒绝浮点与集合：前者不得进入价格与数量，后者没有稳定顺序。

    数据类不改写其字段，所以要求它本身及全部字段已经不可变，否则拒绝。
    """
    if isinstance(value, Mapping):
        if not all(isinstance(k, str) for k in value):
            raise TypeError("键必须是文本")
        return MappingProxyType({k: frozen(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(frozen(v) for v in value)
    _require_immutable(value)
    return value


def _require_immutable(value) -> None:
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(f"{value} 不是有限数")
    if value is None or isinstance(value, (str, int, Decimal)):
        return
    if type(value) is tuple:
        for v in value:
            _require_immutable(v)
    elif is_dataclass(value) and not isinstance(value, type) and value.__dataclass_params__.frozen:
        for f in fields(value):
            _require_immutable(getattr(value, f.name))
    else:
        raise TypeError(f"{type(value).__name__} 不能进入回放")


def _entity(value) -> None:
    if not isinstance(value, tuple) or len(value) < 2 or value[0] not in ENVIRONMENTS or not all(isinstance(x, str) and x for x in value):
        raise ValueError("实体须为元组，首项为环境")


def _int(name: str, value, minimum: int | None = None) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} 须为整数")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} 不能小于 {minimum}")


class Tier(StrEnum):
    V1 = "V1"
    V2 = "V2"
    V3 = "V3"


class Kind(StrEnum):
    """只含推动交易所线或账户的事件。K 线、预报、指数等只影响策略的内容不生成事件，一律经可见性查询取得。"""

    # 交易所线：改变撮合所见的市场
    BOOK = "book"  # 快照与增量不分：payload 是这次变化之后的完整盘口，建簿只在盘口模块做一次
    BOOK_INVALID = "book_invalid"  # exchange_at_ns 为缺口起点，available_at_ns 为发现时刻；直到下一条 BOOK 都不成交
    TRADE = "trade"
    MARKET_OPEN = "market_open"
    MARKET_HALT = "market_halt"
    MARKET_CLOSE = "market_close"
    MARKET_RULES = "market_rules"  # 该市场的规则（如收盘时刻）自此改变；内容由撮合按时刻查询，事件只负责叫醒它，所以事件的最早时刻不得早于规则改变
    # 三个结算时刻分开；这四类只交给账户，不进入策略的可见状态
    RESULT = "result"
    FUNDS_AVAILABLE = "funds_available"
    RESULT_CORRECTION = "result_correction"
    FEE_CORRECTION = "fee_correction"


ACCOUNT_ONLY = frozenset({Kind.RESULT, Kind.FUNDS_AVAILABLE, Kind.RESULT_CORRECTION, Kind.FEE_CORRECTION})


@dataclass(frozen=True)
class Event:
    """一条已标准化的输入。stream 与 source_seq 给出同源先后；不同 stream 之间同刻的先后未知。"""

    stream: str
    source_seq: int
    kind: Kind
    entity: Entity
    exchange_at_ns: int | None  # 来源时间；缺失时为空，不以接收时间冒充，调度器只把 available_at_ns 当作上界
    exchange_precision_ns: int  # 来源时间的精度，毫秒时间戳为 1_000_000：真实时刻在 [t, t+精度) 内
    available_at_ns: int | None  # V1 已含真实接收延迟，V2 已含保守延迟，调度器都不再叠加
    tier: Tier
    evidence_id: str
    payload: object = None
    # 来源按全序列推出的真实时刻范围 [earliest, settled)，见 kqr.core.bounds。截取一段输入时，段外的先后只剩这一处记录
    earliest_ns: int | None = None
    settled_ns: int | None = None

    def __post_init__(self):
        _entity(self.entity)
        object.__setattr__(self, "kind", Kind(self.kind))
        object.__setattr__(self, "tier", Tier(self.tier))
        _int("source_seq", self.source_seq)
        _int("exchange_precision_ns", self.exchange_precision_ns, 1)
        for name in ("exchange_at_ns", "available_at_ns", "earliest_ns", "settled_ns"):
            if getattr(self, name) is not None:
                _int(name, getattr(self, name))
        if not isinstance(self.stream, str) or not isinstance(self.evidence_id, str):
            raise TypeError("来源与证据标识须为文本")
        if not self.stream or not self.evidence_id:
            raise ValueError("缺少来源或证据标识")
        if (self.available_at_ns is None) != (self.tier is Tier.V3):
            raise ValueError("可见档位与可用时刻不符")
        if self.exchange_at_ns is None and self.available_at_ns is None:
            raise ValueError("缺少可用于排序的时刻")
        if (self.earliest_ns is None) != (self.settled_ns is None) or self.earliest_ns is not None and self.settled_ns <= self.earliest_ns:
            raise ValueError("时刻范围须成对给出且不为空")
        object.__setattr__(self, "payload", frozen(self.payload))


@dataclass(frozen=True)
class Clock:
    """策略唯一的时间来源。seed 由运行种子与决策序号导出，需要随机数的策略以它初始化自己的生成器。"""

    now_ns: int
    decision_index: int
    seed: int


@dataclass(frozen=True)
class LatencyModel:
    """决策 → 计算 → 发单 → 到达；成交 → 回报 → 送达。行情延迟已在 available_at_ns 中，这里没有对应项。

    jitter_ns 是发单与回报各自的附加延迟上限，按种子逐笔确定。feed_stress_ns 只供压力情景，基准运行须为 0。
    """

    compute_ns: int
    send_ns: int
    report_ns: int
    jitter_ns: int = 0
    feed_stress_ns: int = 0

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            _int(name, getattr(self, name), 0)

    def scaled(self, multiplier: int) -> "LatencyModel":
        """压力情景的延迟倍数。只放大本方的计算、发单、回报与抖动，行情延迟已是实测，不放大。"""
        _int("multiplier", multiplier, 1)
        own = {name: getattr(self, name) * multiplier for name in ("compute_ns", "send_ns", "report_ns", "jitter_ns")}
        return replace(self, **own)


class TiePolicy(StrEnum):
    """先后未知时本方请求的位置。两种都要跑，结论不同则报告区间。"""

    ADVERSE_FIRST = "adverse_first"  # 默认：取对本方最差的位置
    ADVERSE_LAST = "adverse_last"  # 反向敏感性：取最好的位置


@dataclass(frozen=True)
class Decision:
    """意图或放弃原因，二者恰有其一。意图的字段由账户内核定义。"""

    intents: tuple = ()
    reason: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "intents", tuple(frozen(i) for i in self.intents))
        if bool(self.intents) == bool(self.reason):
            raise ValueError("须给出意图或放弃原因，且只给其一")

    @classmethod
    def abstain(cls, reason: str) -> "Decision":
        return cls((), reason)

    @classmethod
    def submit(cls, *intents) -> "Decision":
        return cls(intents)


class Answer(Protocol):
    """kqr.core.visibility.Answer 的只读形状。"""

    @property
    def value(self) -> object: ...
    @property
    def reason(self) -> str | None: ...
    @property
    def evidence_id(self) -> str | None: ...
    @property
    def related_evidence(self) -> tuple[str, ...]: ...


class AsOf(Protocol):
    """可见性查询的数据源。盘口、合约、外部数据各实现一个，只由回放持有。"""

    def as_of(self, entity: Entity, decision_time_ns: int, *, max_age_ns: int | None, min_tier: str = "V2") -> Answer: ...


class VisibleState(Protocol):
    """交给策略的可见状态，已绑定当前时刻：策略不能指定时刻，因此问不到未来。

    查询实体为（环境, 类别, …），例如 ("synthetic", "book", ticker)，按类别分派到对应数据源。
    """

    def as_of(self, entity: Entity, *, max_age_ns: int | None, min_tier: str = "V2") -> Answer: ...

    def trades(self, market: str, *, since_ns: int | None = None) -> Sequence[object]:
        """截至当前时刻可见的公开逐笔。"""
        ...

    def trade_coverage(self, market: str) -> Answer:
        """截至当前时刻能证明逐笔已收全的时段（`kqr.book.types.TradeCoverage`）。没有逐笔不等于没有成交，要先看它。"""
        ...


class Strategy(Protocol):
    """只接收这四个参数。抛出异常按放弃处理并留痕。"""

    strategy_id: str
    version: str
    config: Mapping  # 影响结果的全部设定，原样写入运行清单

    def decide(self, clock: Clock, state: VisibleState, account: object, params: Mapping) -> Decision: ...


@dataclass(frozen=True)
class Submission:
    """已获批准、发往交易所的请求（下单或撤单）。body 为账户内核的订单类型。"""

    request_id: str  # 全程唯一；重发沿用同一标识
    entity: Entity
    body: object = None

    def __post_init__(self):
        _entity(self.entity)
        object.__setattr__(self, "body", frozen(self.body))


@dataclass(frozen=True)
class Report:
    """交易所侧产生的回报，经回报延迟后才送达账户。occurred_at_ns 须等于产生它的那次调用的时刻。"""

    report_id: str  # 成交回报即唯一成交标识
    request_id: str
    entity: Entity
    occurred_at_ns: int
    kind: str  # accepted / rejected / fill / canceled 等，由撮合定义
    body: object = None

    def __post_init__(self):
        _entity(self.entity)
        _int("occurred_at_ns", self.occurred_at_ns)
        object.__setattr__(self, "body", frozen(self.body))


@dataclass(frozen=True)
class GateResult:
    """rejections 为（意图标识, 原因）。缩量在 submissions 的正文中体现，并在 rejections 中说明。"""

    submissions: tuple[Submission, ...] = ()
    rejections: tuple[tuple[str, str], ...] = field(default=())
    evidence: tuple[Mapping, ...] = ()  # 本次批准所依据的外部事实（如费率公告），写入运行记录


class Venue(Protocol):
    """模拟交易所，由撮合实现。只在交易所线上被调用，不接触策略。传入的 at_ns 不倒退。

    来源时间只到毫秒，所以事件在其精度区间结束时才无条件生效；区间内有请求到达时，由调度器决定先后。
    """

    config: Mapping  # 影响结果的全部参数，例如参与率上限与深度折扣，原样写入运行清单

    def on_event(self, event: Event, at_ns: int) -> Sequence[Report]: ...

    def on_submission(self, submission: Submission, at_ns: int) -> Sequence[Report]: ...

    def next_deadline_ns(self) -> int | None:
        """最早一张挂单因到期或收盘而终结的时刻，没有则为空。调度器在每次 on_* 调用之后询问，到时调用 on_time。

        可以只在该市场被调用时更新：规则改变须由 MARKET_RULES 事件告知。"""
        ...

    def on_time(self, at_ns: int) -> Sequence[Report]:
        """终结到时的挂单。此后 next_deadline_ns 须晚于 at_ns。没有到时的则返回空。"""
        ...

    def preview(self, submission: Submission, events: Sequence[Event], at_ns: int) -> Sequence[tuple[int, ...]]:
        """请求排在 events 每个前缀之后各会得到什么，返回 len(events)+1 个分数，越大对本方越有利。

        分数为（成交数量, −总成本）这样的整数元组，零成交为最低。只在副本上试算，不得改变任何状态。
        """
        ...


class Account(Protocol):
    """风控、预留与账本，由账户内核与 OMS 实现。只在内容送达本方时被调用，now_ns 不倒退。

    on_report 与 on_account_event 可以返回本次入账所依据的外部事实，写入运行记录；没有则返回空。
    """

    config: Mapping  # 影响结果的全部参数，例如初始资金与限额，原样写入运行清单

    def view(self, now_ns: int) -> object:
        """交给策略的只读快照。"""
        ...

    def on_intents(self, intents: Sequence[object], now_ns: int) -> GateResult:
        """先原子预留再返回请求。"""
        ...

    def on_report(self, report: Report, now_ns: int) -> Sequence[Mapping] | None: ...

    def on_account_event(self, event: Event, now_ns: int) -> Sequence[Mapping] | None:
        """RESULT、FUNDS_AVAILABLE 与更正。"""
        ...


class RecordedAccount(Account, Protocol):
    """能交出账本所收全部事实的账户。同源入口据此记下摘要；没有的，运行不能用来逐单核对预留。"""

    ledger: object  # kqr.ledger.book.Book

    def facts(self) -> Sequence[tuple[object, int]]:
        """按入账次序的 (事实, 时刻)。"""
        ...


class GuardedAccount(Account, Protocol):
    """会自行撤单的账户。只实现 Account 的视为从不自行撤单。"""

    def on_clock(self, now_ns: int) -> GateResult:
        """核对停机条件（如亏损限额），需要时撤单。每次送达入账之后，以及每个决策时刻取 view 之前调用。

        只能对已送出的委托返回 CancelRequested，不得有新单或拒绝。撤单先于委托到达会被拒，可以补撤；
        同一委托的次数超过运行配置的 max_guard_cancels 即终止运行，所以须等回报再决定是否补撤，不能每次核对都撤。
        """
        ...
