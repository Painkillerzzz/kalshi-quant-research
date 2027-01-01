"""策略模块的契约：模块声明、端口与各类输出、执行上下文、结果信封。只有类型与核验，没有调度。

由类型保证的不变量：
- 每种输出有自己的类型。类别票没有概率字段，目标仓位不是订单意图，彼此没有隐式转换；
- 概率与类别绑定样本的状态表，按状态名对应，不按位置；
- 缺失、弃权、错误、过期、预算不足、未获许可各为一种状态，都不带数值；
- 模块只返回内容，时刻、对象、来源与过期等状态由宿主写入信封，模块不能自报。

概率用二进制浮点，价格、数量、金额一律为整数定点。
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from decimal import Decimal, InvalidOperation
from functools import cached_property
from types import MappingProxyType
from typing import Protocol

from kqr.core.canonical import sha256
from kqr.core.strict import strict
from kqr.data.types import FeatureSet, Slice, UniverseRow
from kqr.ledger.types import CancelRequested, Intent
from kqr.models.interface import TOLERANCE, PredictionRequest
from kqr.replay.api import ENVIRONMENTS, Clock, VisibleState

OK, ABSTAINED, ERROR = "ok", "abstained", "error"
MISSING, EXPIRED, OVER_BUDGET, DENIED = "missing", "expired", "over_budget", "denied"
STATUSES = (
    OK,
    ABSTAINED,  # 模块判断后不作答
    MISSING,  # 必需的上游没有有效结果，本模块没有运行
    ERROR,  # 模块抛出异常，或输出不符合声明
    EXPIRED,  # 截止之前没有算完
    OVER_BUDGET,  # 预留不到预算而没有运行，或实际用量超出预留
    DENIED,  # 能力、外发许可或模型就绪时刻不允许，没有运行
)
CAPABILITIES = (
    "visible_state",  # 读取绑定在决策时刻的可见状态
    "account_view",  # 读取账户快照；没有任何写账户或下单的能力
    "external",  # 把输入发给外部供应商，须写明 provider
)
MODES = ("offline", "forward")  # 事后计算；决策当时实际运行


def _need(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _plain(value):
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, Decimal):
        return format(value, "f")
    return value


def digest(value) -> str:
    """区分类型的摘要：1、1.0、"1"、空值与缺键各不相同。字典次序不影响结果。"""
    return sha256(json.dumps(_plain(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False))


def freeze(obj, *names: str) -> None:
    """把映射字段换成只读副本，与调用方手里的原字典脱钩。"""
    for n in names:
        object.__setattr__(obj, n, MappingProxyType(dict(getattr(obj, n))))


def _level(text: str) -> Decimal | None:
    """0 与 1 之间的十进制文本。不合法时为空。"""
    try:
        x = Decimal(text)
    except InvalidOperation:
        return None
    return x if x.is_finite() and 0 < x < 1 else None


def _real(value: float) -> float:
    """1、1.0 与负零、零各写成同一个值，摘要才不会把同一结果当成两份。"""
    return float(value) + 0.0


def _unique(items) -> bool:
    items = list(items)
    return len(set(items)) == len(items)


# ---- 样本 ----


@dataclass(frozen=True)
@strict
class StateDef:
    """一种结算情形。支付相同的情形（例如按规则支付 NO 的指数缺失）合为一项。"""

    name: str
    yes_markets: tuple[str, ...] = ()
    abnormal: bool = False


@dataclass(frozen=True)
@strict
class Subject:
    """一个输出说的是什么：环境、样本、事件、规则版本、决策时刻与状态表。任一不同即不是同一对象，不能直接相连。

    states 为空表示该任务没有结算状态分布，此时不接受概率与类别输出。
    跨事件的组合自成一个对象，用 slate 构造：members 为各成员事件，市场与规则版本由成员得出。
    """

    environment: str
    sample_id: str
    event_ticker: str
    tickers: tuple[str, ...]
    rules_sha256: str
    decision_time_ns: int
    states: tuple[StateDef, ...] = ()
    members: tuple[Subject, ...] = ()

    def __post_init__(self):
        _need(self.environment in ENVIRONMENTS and all((self.sample_id, self.event_ticker, self.rules_sha256, self.tickers)), "对象不完整或环境未知")
        _need(_unique(self.tickers), "市场重复")
        if self.members:
            _need(_unique(x.event_ticker for x in self.members) and not any(x.members for x in self.members), "成员事件重复，或成员本身又是组合")
            _need({(x.environment, x.decision_time_ns) for x in self.members} == {(self.environment, self.decision_time_ns)}, "成员须属于同一环境与同一决策时刻")
            _need((self.tickers, self.rules_sha256) == _joined(self.members), "组合的市场或规则版本与成员不符")
        if not self.states:
            return
        normal = [frozenset(s.yes_markets) for s in self.states if not s.abnormal]
        _need(_unique(s.name for s in self.states) and all(s.name for s in self.states), "状态须有不重复的名称")
        _need(len(normal) == len(self.states) - 1 and not any(s.yes_markets for s in self.states if s.abnormal), "须恰有一个异常结算状态，且不指定支付")
        _need(_unique(normal), "普通状态的支付须互不相同")
        _need(set().union(*normal) == set(self.tickers), "状态表须恰好覆盖全部市场")

    @classmethod
    def of(cls, request: PredictionRequest, sample_id: str, states: tuple[StateDef, ...] = ()) -> Subject:
        return cls(request.environment, sample_id, request.event_ticker, tuple(m.ticker for m in request.markets), rules_of(request), request.decision_time_ns, states)

    @classmethod
    def slate(cls, sample_id: str, name: str, members: tuple[Subject, ...], states: tuple[StateDef, ...] = ()) -> Subject:
        """跨事件的组合。name 写在 event_ticker 处，不是真实事件。"""
        _need(bool(members), "组合没有成员")
        return cls(members[0].environment, sample_id, name, *_joined(members), members[0].decision_time_ns, states, members)

    @property
    def events(self) -> Mapping[str, Subject]:
        """事件 → 说明它的对象。单个事件即它自己。"""
        return {x.event_ticker: x for x in self.members or (self,)}

    def event_of(self, ticker: str) -> str | None:
        return next((e for e, x in self.events.items() if ticker in x.tickers), None)

    @cached_property
    def sha256(self) -> str:
        return digest(self)

    @cached_property
    def table_sha256(self) -> str:
        return digest([self.event_ticker, self.rules_sha256, self.states])


def _joined(members: tuple[Subject, ...]) -> tuple[tuple[str, ...], str]:
    return tuple(t for x in members for t in x.tickers), digest([[x.event_ticker, x.rules_sha256] for x in members])


def rules_of(request: PredictionRequest) -> str:
    return digest(sorted((m.ticker, m.definition_sha256) for m in request.markets))


# ---- 各类输出 ----


@dataclass(frozen=True)
@strict
class Distribution:
    """各状态的概率。可以评分。"""

    table_sha256: str  # 所依据的状态表，见 Subject.table_sha256
    probabilities: Mapping[str, float]
    intervals: Mapping[str, tuple[float, float]] = field(default_factory=dict)  # 各市场 P(YES) 的上下界，没有则为空
    interval_level: str | None = None  # 名义覆盖率；上下界不是置信区间时为空

    def __post_init__(self):
        object.__setattr__(self, "probabilities", {k: _real(x) for k, x in self.probabilities.items()})
        object.__setattr__(self, "intervals", {k: (_real(low), _real(high)) for k, (low, high) in self.intervals.items()})
        freeze(self, "probabilities", "intervals")
        p = self.probabilities
        _need(bool(self.table_sha256 and p) and all(0 <= x <= 1 for x in p.values()) and abs(math.fsum(p.values()) - 1) <= TOLERANCE, "概率须在 0 与 1 之间且总和为一")
        _need(all(0 <= low <= high <= 1 for low, high in self.intervals.values()), "概率区间不合法")
        _need(self.interval_level is None or bool(self.intervals) and _level(self.interval_level) is not None, "名义覆盖率须严格在 0 与 1 之间，且须有区间")


@dataclass(frozen=True)
@strict
class Choice:
    """一个类别与得票。票数不是概率，不可评分。单个成员的一票写作 votes={类别: 1}、planned=1。"""

    table_sha256: str
    state: str
    votes: Mapping[str, int]
    planned: int  # 计划人数，含没有投出有效票的

    def __post_init__(self):
        freeze(self, "votes")
        _need(bool(self.table_sha256) and all(n > 0 for n in self.votes.values()) and self.state in self.votes, "胜出的类别须有票，票数须为正")
        _need(all(n < self.votes[self.state] for k, n in self.votes.items() if k != self.state), "胜出的类别须是唯一的最高票，并列时应弃权")
        _need(sum(self.votes.values()) <= self.planned, "票数多于计划人数")


@dataclass(frozen=True)
@strict
class Quantity:
    """一个有单位的数值预测，例如最高温或风险估计。"""

    name: str
    value: float
    unit: str
    quantiles: tuple[tuple[str, float], ...] = ()  # (分位水平的十进制文本, 取值)，升序

    def __post_init__(self):
        levels, points = [_level(q) for q, _ in self.quantiles], [x for _, x in self.quantiles]
        _need(bool(self.name and self.unit), "数值须有名称与单位")
        _need(None not in levels and sorted(set(levels)) == levels and sorted(points) == points, "分位水平须严格递增，取值不减")


@dataclass(frozen=True)
@strict
class Scenario:
    probability: float
    outcomes: tuple[tuple[str, str], ...]  # (事件, 状态名)


@dataclass(frozen=True)
@strict
class Scenarios:
    """多个事件的联合情景。各情景覆盖同一组事件，概率之和为一。"""

    items: tuple[Scenario, ...]
    tables: Mapping[str, str]  # 事件 → 所依据的状态表，见 Subject.table_sha256

    def __post_init__(self):
        freeze(self, "tables")
        events = {tuple(sorted(e for e, _ in s.outcomes)) for s in self.items}
        _need(len(events) == 1 and _unique(next(iter(events))) and bool(next(iter(events))), "各情景须覆盖同一组事件，每个事件一次")
        _need(events == {tuple(sorted(self.tables))}, "状态表须与情景覆盖同一组事件")
        _need(all(0 <= s.probability <= 1 for s in self.items) and abs(math.fsum(s.probability for s in self.items) - 1) <= TOLERANCE, "情景概率之和不为一")


@dataclass(frozen=True)
@strict
class Target:
    """希望持有的净仓位，YES 为正，单位 0.01 张，与账本持仓相同。它不是订单：没有限价与期限，须由另一模块结合账户转成意图。"""

    positions: tuple[tuple[str, int], ...]

    def __post_init__(self):
        _need(_unique(t for t, _ in self.positions) and all(t for t, _ in self.positions), "目标仓位的市场重复或为空")


@dataclass(frozen=True)
@strict
class Intents:
    """下单与撤单意图。仍须经账户、风控与撮合，才可能成交。"""

    items: tuple[Intent | CancelRequested, ...]

    def __post_init__(self):
        _need(bool(self.items), "没有意图时应弃权并写明原因")
        _need(_unique((type(i).__name__, i.intent_id) for i in self.items), "意图重复")


@dataclass(frozen=True)
@strict
class SliceInput:
    """一份决策切片，供直接读序列的模型使用。请求由它得出，不由调用方另给，所以请求摘要绑定全部取值与序列内容。

    row 取自样本全集，与切片、清单一起随载荷保存，任何一处都可以重新得出请求。切片须含清单的全部列。
    """

    piece: Slice
    row: UniverseRow
    features: FeatureSet
    event_ticker: str | None = None  # 样本含多个事件时点名其一

    def __post_init__(self):
        self.features.check(self.piece)
        _ = self.request

    @cached_property
    def request(self) -> PredictionRequest:
        return self.piece.request(self.row, self.features, event_ticker=self.event_ticker)

    @property
    def exploratory(self) -> bool:
        return self.piece.exploratory


KINDS = {
    "features": PredictionRequest,  # 决策时可见的特征与合约条款
    "slice": SliceInput,  # 同上，另含序列本身
    "distribution": Distribution,
    "choice": Choice,
    "quantity": Quantity,
    "scenarios": Scenarios,
    "target": Target,
    "intents": Intents,
}
Payload = PredictionRequest | SliceInput | Distribution | Choice | Quantity | Scenarios | Target | Intents


def request_of(payload: Payload | None) -> PredictionRequest | None:
    """载荷所含的请求。切片的请求由它自己得出。"""
    return payload.request if isinstance(payload, SliceInput) else payload if isinstance(payload, PredictionRequest) else None


def check_snapshot(payload: Payload | None, snapshot_id: str) -> None:
    """切片须出自本次运行登记的快照。请求不含快照，只换快照而内容相同的切片得出同一个请求，所以须单独核对。"""
    _need(not isinstance(payload, SliceInput) or payload.piece.snapshot_id == snapshot_id, f"切片的快照不是本次运行的快照 {snapshot_id}")


LOCAL = ("replay", "paper")  # 意图可以进入的委托环境，没有任何真实环境
ORDERS = {"synthetic": ("synthetic", "replay"), "paper": LOCAL, "demo": LOCAL, "prod": LOCAL}  # 行情环境 → 允许的委托环境


def check_payload(kind: str, payload: Payload, subject: Subject, *, orders: str | None = None) -> None:
    """载荷须是声明的类型，且说的正是这个对象。

    orders 是宿主为本次运行指定的委托环境，可以与行情环境不同；没有指定即不接受任何意图。
    撤单只写委托标识，它是哪个市场的委托由账户核对。
    """
    _need(type(payload) is KINDS[kind], f"应为 {kind}，实为 {type(payload).__name__}")
    if (request := request_of(payload)) is not None:
        _need(not isinstance(payload, SliceInput) or payload.piece.sample.sample_id == subject.sample_id, "切片不属于这个样本")
        mine = (request.environment, request.event_ticker, request.decision_time_ns, rules_of(request))
        _need(mine == (subject.environment, subject.event_ticker, subject.decision_time_ns, subject.rules_sha256), "请求与样本的环境、事件、时刻或规则版本不符")
    elif isinstance(payload, (Distribution, Choice)):
        _need(bool(subject.states) and payload.table_sha256 == subject.table_sha256, "状态表与样本不符")
        names = {s.name for s in subject.states}
        if isinstance(payload, Distribution):
            _need(set(payload.probabilities) == names, "概率须恰好覆盖全部状态")
            _need(set(payload.intervals) <= set(subject.tickers), "区间含其他市场")
            for t, (low, high) in payload.intervals.items():
                p = math.fsum(payload.probabilities[s.name] for s in subject.states if t in s.yes_markets)
                _need(low - TOLERANCE <= p <= high + TOLERANCE, f"{t} 的概率不在自己的区间内")
        else:
            _need(set(payload.votes) <= names, "类别不在状态表内")
    elif isinstance(payload, Target):
        _need({t for t, _ in payload.positions} <= set(subject.tickers), "目标仓位含其他市场")
    elif isinstance(payload, Intents):
        _need(orders in ORDERS[subject.environment], f"行情环境 {subject.environment} 的意图不能进入委托环境 {orders}")
        _need(all(i.environment == orders for i in payload.items), f"意图或撤单不属于宿主指定的委托环境 {orders}")
        for i in payload.items:
            if isinstance(i, Intent):
                event = subject.event_of(i.market.ticker)
                _need(event is not None and i.market.event_ticker == event and i.decided_at_ns == subject.decision_time_ns, "意图的市场、事件或决策时刻与样本不符")
    elif isinstance(payload, Scenarios):
        _need(set(payload.tables) == set(subject.events), "情景的事件与样本不符")
        for event, member in subject.events.items():
            _need(bool(member.states) and payload.tables[event] == member.table_sha256, f"情景中 {event} 的状态表与样本不符")
            _need({name for s in payload.items for e, name in s.outcomes if e == event} <= {x.name for x in member.states}, f"情景中 {event} 的状态不在状态表内")


# ---- 模块声明 ----


@dataclass(frozen=True)
@strict
class Port:
    """一个输入端口。

    many 的端口按配置次序收到多个上游。tolerant 表示模块自己处理无效的上游：它收到全部信封，含弃权与失败，
    而最低有效数须由节点配置写明；其余端口只要有一个上游无效，模块就不运行。
    cross 表示可以接收其他对象（同一环境、同一决策时刻）的结果，只用于组合。
    """

    name: str
    kind: str
    unit: str = ""
    many: bool = False
    tolerant: bool = False
    cross: bool = False

    def __post_init__(self):
        _need(bool(self.name) and self.kind in KINDS, f"端口 {self.name!r} 没有名称或类型未知")
        _need((self.kind == "quantity") == bool(self.unit), f"端口 {self.name} 恰在类型为 quantity 时须写明单位")


@dataclass(frozen=True)
@strict
class Frozen:
    """参数、权重、提示与配置全部定下来的时刻，由宿主给出。它不是训练所用信息的截止时刻，后者可以早得多。"""

    at_ns: int
    evidence_id: str  # 依据，例如提交、登记或产物清单的编号

    def __post_init__(self):
        _need(self.at_ns >= 0 and bool(self.evidence_id), "冻结时刻须有依据")


@dataclass(frozen=True)
@strict
class ModuleSpec:
    """一个模块实例的声明。影响输出的全部设定都须在 params 里。"""

    module_id: str
    version: str
    params: Mapping[str, str]
    inputs: tuple[Port, ...]
    output: str
    unit: str = ""
    capabilities: tuple[str, ...] = ()
    provider: str | None = None  # 仅 external：接收输入的供应商
    state_version: str | None = None  # 有跨时刻状态时必填，状态格式或更新方法改变即换版本
    fit_time_ns: int | None = None  # 拟合所用信息的截止时刻，没有拟合则为空。晚于决策即拒绝，探索也不例外
    frozen: Frozen | None = None  # 为空即未知。未知或晚于决策的只能用于探索
    exploratory: bool = False  # 拟合用过没有可见时间证据的数据，只能用于探索
    artifact_sha256: str | None = None  # 权重等大件的摘要
    card_sha256: str | None = None  # 既有模型的模型卡摘要

    def __post_init__(self):
        freeze(self, "params")
        _need(bool(self.module_id and self.version) and self.output in KINDS, "模块标识不完整或输出类型未知")
        _need((self.output == "quantity") == bool(self.unit), "恰在输出为 quantity 时须写明单位")
        _need(_unique(p.name for p in self.inputs), "端口重名")
        _need(set(self.capabilities) <= set(CAPABILITIES) and _unique(self.capabilities), f"未知的能力 {self.capabilities}")
        _need(("external" in self.capabilities) == bool(self.provider), "外发须同时声明 external 与 provider")
        _need("external" not in self.capabilities or self.capabilities == ("external",), "外发模块只能使用接入的输入，宿主才能在发送前核对来源")
        _need(self.state_version != "", "状态版本不能为空文本")
        _need(self.fit_time_ns is None or self.frozen is None or self.fit_time_ns <= self.frozen.at_ns, "冻结早于拟合所用信息的截止")

    def frozen_by(self, at_ns: int) -> bool:
        """能否证明这一刻已经有这个模块。没有拟合、大件或供应商的模块，设定全在声明里，不需要另外证明。"""
        if self.frozen is not None:
            return self.frozen.at_ns <= at_ns
        return self.fit_time_ns is None and not (self.artifact_sha256 or self.card_sha256 or self.provider)

    @cached_property
    def sha256(self) -> str:
        return digest(self)

    def port(self, name: str) -> Port:
        return next(p for p in self.inputs if p.name == name)


@dataclass(frozen=True)
@strict
class Amount:
    """外部调用次数、令牌数与费用。作上限时默认为零，即不允许任何外部消耗。"""

    calls: int = 0
    tokens: int = 0
    cost_micro_usd: int = 0

    def __post_init__(self):
        _need(min(self.calls, self.tokens, self.cost_micro_usd) >= 0, "用量与上限不能为负")

    def __add__(self, other: Amount) -> Amount:
        return Amount(self.calls + other.calls, self.tokens + other.tokens, self.cost_micro_usd + other.cost_micro_usd)

    def fits(self, limit: Amount) -> bool:
        return self.calls <= limit.calls and self.tokens <= limit.tokens and self.cost_micro_usd <= limit.cost_micro_usd


# ---- 结果 ----


@dataclass(frozen=True)
@strict
class Result:
    """模块返回的内容。只能是有结果、弃权或出错；过期、缺失、超预算与未获许可由宿主判定。"""

    payload: Payload | None
    status: str = OK
    reason: str | None = None
    evidence_ids: tuple[str, ...] = ()
    used: Amount | None = Amount()  # 空表示实际用量未知，宿主按预留的全额计
    elapsed_ns: int = 0  # 封存记录中的实测耗时；宿主取它与自己计时中较长者
    not_before_ns: int | None = None  # 结果自称最早可用的时刻，只会收紧。晚于算完的时刻即记为错误，宿主不代为等待
    state: str | None = None  # 有状态模块更新后的状态，由模块自行编码成文本
    strata: Mapping[str, str] = field(default_factory=dict)  # 决策时已知的分层标签。只写自己得出的，上游的由宿主继承
    quality_flags: tuple[str, ...] = ()  # 同上

    def __post_init__(self):
        freeze(self, "strata")
        _need(self.status in (OK, ABSTAINED, ERROR), f"模块不能宣布 {self.status}")
        _need((self.payload is not None) == (self.status == OK) == (self.reason is None) and self.reason != "", "须恰有载荷与原因之一")
        _need(self.elapsed_ns >= 0, "耗时不能为负")

    @classmethod
    def ok(cls, payload: Payload, **kw) -> Result:
        return cls(payload, **kw)

    @classmethod
    def abstain(cls, reason: str, **kw) -> Result:
        return cls(None, ABSTAINED, reason, **kw)

    @classmethod
    def failed(cls, reason: str, **kw) -> Result:
        return cls(None, ERROR, reason, **kw)


@dataclass(frozen=True)
@strict
class Envelope:
    """宿主写出的结果信封，是模块之间唯一传递的东西。"""

    module_id: str
    module_version: str
    config_sha256: str
    input_sha256: str
    subject_sha256: str
    status: str
    started_at_ns: int
    finished_at_ns: int
    available_at_ns: int  # 下游最早可以使用的时刻；缓存命中时仍为原值
    payload: Payload | None = None
    reason: str | None = None
    evidence_ids: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()  # 直接与间接依据过的全部数据来源，逐层继承，外发许可据此判定
    used: Amount | None = Amount()
    exploratory: bool = False
    requests: tuple[str, ...] = ()  # 直接与间接依据过的全部请求的摘要。还原为既有评估的答案时，须恰为被评估的那一个请求
    strata: Mapping[str, str] = field(default_factory=dict)
    quality_flags: tuple[str, ...] = ()
    card_sha256: str | None = None  # 对这份输出负责的模型卡。单个模型取自它的声明，组合由宿主按整图的组合卡写入

    def __post_init__(self):
        freeze(self, "strata")
        if isinstance(self.payload, SliceInput):  # 登记的来源一律计入，不会因宿主少写而漏过外发许可
            object.__setattr__(self, "sources", (*self.sources, *self.payload.features.sources))
        for name in ("evidence_ids", "sources", "requests"):  # 都是集合，不计次序与重复
            object.__setattr__(self, name, tuple(sorted(set(getattr(self, name)))))
        if (request := request_of(self.payload)) is not None:
            _need(request.digest() in self.requests, "信封没有绑定它所含的请求")
            _need(self.exploratory or not request.exploratory, "请求只能用于探索，信封却没有标明")
        _need(self.status in STATUSES, f"未知的状态 {self.status}")
        _need((self.payload is not None) == (self.status == OK) == (self.reason is None) and self.reason != "", "须恰有载荷与原因之一")
        _need(self.started_at_ns <= self.finished_at_ns <= self.available_at_ns, "开始、完成、可用时刻须依次不减")

    @property
    def ok(self) -> bool:
        return self.status == OK

    @cached_property
    def sha256(self) -> str:
        return digest(self)

    @classmethod
    def given(cls, payload: Payload | None, subject: Subject, *, evidence_ids: tuple[str, ...], sources: tuple[str, ...], available_at_ns: int,
              reason: str | None = None, exploratory: bool = False, producer: str = "input", requests: tuple[str, ...] = ()) -> Envelope:  # fmt: skip
        """图的外部输入。没有取到时 payload 为空并写明原因，状态为缺失。

        producer 说明由谁得出：两份依据相同的结果出自不同来源时须写不同名称，否则视为同一份。
        requests 只在载荷是由某个请求算出的结果时填写；载荷本身是请求时自动绑定。
        """
        _need(available_at_ns <= subject.decision_time_ns, "外部输入在决策之后才可用")
        if (request := request_of(payload)) is not None:
            _need(not requests, "请求自动绑定，不得另写")
            exploratory, requests = exploratory or request.exploratory, (request.digest(),)
        t = available_at_ns
        return cls(producer, "1", "input", digest(payload), subject.sha256, MISSING if payload is None else OK, t, t, t, payload, reason, evidence_ids, sources,
                   exploratory=exploratory, requests=requests)  # fmt: skip


@dataclass(frozen=True)
@strict
class Received:
    """交给模块的一个上游。source 是所在图的配置里写的名称，次序取自配置，与完成先后无关。"""

    source: str
    subject: Subject
    envelope: Envelope


MIXED = "mixed"
ACCOUNT, UNTRACED = "account", "untraced"  # 读过账户；来源没有写明。这两种都不能获得外发许可


def inherited(subject: Subject, upstream: Iterable[Received], spec: ModuleSpec, result: Result | None = None) -> dict:
    """宿主写信封时由上游与声明得出的字段，模块不能自报也不能去掉。

    - 来源、请求与探索标记取并集。上游没有写明来源的记为 untraced，与写明的混在一起也不会被掩盖。无效上游也算：失败的原因里可能带着它看过的内容。模块本身只能探索，或不能证明决策时已经冻结，也标为探索。
    - 质量标记取全部有效上游与本模块的并集，按先后次序。
    - 分层只取同一对象的有效上游。取值不一致时记为 mixed，不挑其中一个；本模块自己给出的优先。
    """
    upstream = tuple(upstream)
    every, good = [r.envelope for r in upstream], [r for r in upstream if r.envelope.ok]
    strata: dict[str, str] = {}
    for r in good:
        if r.subject.sha256 == subject.sha256:
            for k, v in r.envelope.strata.items():
                strata[k] = v if strata.get(k, v) == v else MIXED
    union = lambda groups: tuple(sorted({x for g in groups for x in g}))  # noqa: E731
    return {
        "sources": union(e.sources or (UNTRACED,) for e in every),
        "requests": union(e.requests for e in every),
        "exploratory": any(e.exploratory for e in every) or spec.exploratory or not spec.frozen_by(subject.decision_time_ns),
        "strata": strata | dict(result.strata if result else {}),
        "quality_flags": tuple(dict.fromkeys([*(x for r in good for x in r.envelope.quality_flags), *(result.quality_flags if result else ())])),
        "card_sha256": spec.card_sha256,
    }


# ---- 执行 ----


@dataclass(frozen=True)
class Context:
    """宿主交给模块的执行上下文。没有声明的能力，对应字段为空。"""

    run_id: str
    node: str  # 节点路径，同一次运行内唯一且稳定，可作外部请求的标识
    subject: Subject
    started_at_ns: int
    deadline_ns: int  # 已取全部上级截止中最早者
    snapshot_id: str
    seed: int  # 由运行种子、样本、模块配置与重复序号导出
    clock: Clock  # 宿主的原始时钟，含决策序号与运行种子，只为既有策略保持行为不变
    mode: str
    limits: Amount  # 已为本次执行预留的上限
    visible: VisibleState | None = None
    account: object | None = None
    state: str | None = None  # 有状态模块上次提交的状态，首次为空
    order_environment: str | None = None  # 意图与撤单须写的委托环境，可以与行情环境不同；为空时不接受意图


class Halt(BaseException):
    """须让整次运行停下的错误，不当作一个节点的失败，也不当作策略放弃。例如封存记录里没有这次调用。

    不继承 Exception：回放入口把策略的普通异常记为放弃并继续，这一种不能被它接住。
    """


class Module(Protocol):
    """可组合的计算单元。相同输入与上下文须得到相同结果。

    不得读系统时钟、联网或写账户；随机数只由 ctx.seed 产生。抛出异常记为 error，Halt 除外。
    """

    @property
    def spec(self) -> ModuleSpec: ...

    def run(self, inputs: Mapping[str, tuple[Received, ...]], ctx: Context) -> Result: ...
