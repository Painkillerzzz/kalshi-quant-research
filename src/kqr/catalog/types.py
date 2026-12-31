"""合约定义、规则映射与费率版本的类型。查询的实现另行提交，返回 kqr.core.visibility.Answer。"""

from dataclasses import dataclass
from typing import Literal, Protocol

from kqr.core.visibility import Answer

ROUNDING_RULE = "order_accumulator_v1"  # 现行官方规则：费用向上到 1e-6，余额向下对齐账户精度，按订单累积返还


@dataclass(frozen=True)
class PriceRange:
    """左闭右闭的价格段，YES 轴，单位 0.0001 美元。相邻两段共用端点。"""

    start_e4: int
    end_e4: int
    step_e4: int


@dataclass(frozen=True)
class ContractDefinition:
    """某一时刻的完整定义，字段见 docs/data-contracts.md 第 6 节。不含状态、报价与结算结果。"""

    definition_sha256: str
    environment: str
    ticker: str
    event_ticker: str
    series_ticker: str
    exchange_index: int  # 资金分片，记账按此分户，不按类别推断
    market_type: str
    strike_type: str | None  # 行权价待定时，来源可能还没有给出
    strike_status: Literal["pending", "known"]
    floor_strike: str | None  # 规范化十进制文本
    cap_strike: str | None
    strike_unit: str
    open_time_ns: int
    close_time_ns: int
    can_close_early: bool
    latest_expiration_time_ns: int
    settlement_timer_seconds: int
    price_ranges: tuple[PriceRange, ...]
    count_step_e2: int
    fee_version_id: str  # 观测时的费率版本，仅供追溯；计费须按成交时刻查询 fee_as_of
    template_fingerprint: str
    terms_url: str
    terms_sha256: str


@dataclass(frozen=True)
class AverageRule:
    """收盘前窗口均值与行权价比较。开放问题以文字标出，不替使用方作假设。"""

    mapping_id: str
    regime: str  # 结算制度的稳定标识
    index: str
    window_s: int
    round_places: int
    rounding: str  # 舍入方式，"unverified" 表示规则未写明
    window_edge: str  # 端点口径，"unverified" 表示 60 个样本取哪一侧端点待验
    missing_data: str  # 数据不可得时的判定
    settlement_source: str


@dataclass(frozen=True)
class DailyHighRule:
    mapping_id: str
    regime: str  # 例如 W3。由规则模板映射得出，不按日期推断
    climate_code: str
    station: str
    standard_utc_offset_s: int  # 当地标准时间，全年不变
    unit: str
    day_boundary: str  # "assumed_local_standard" 表示日界是沿用 NWS 口径的假设
    station_basis: str  # "inferred" 表示结算源所用站点与 station 相同属推断
    settlement_source: str


@dataclass(frozen=True)
class Contract:
    """contract_as_of 的返回值。规则模板未经批准时不返回，原因为 needs_mapping。"""

    definition: ContractDefinition
    comparison: Literal["greater", "greater_or_equal", "less", "less_or_equal", "between"]  # 由规则文本与 strike_type 共同确认
    payout_model: Literal["binary_1usd"]
    rule: AverageRule | DailyHighRule
    market_day: str | None  # 天气合约的观测日，ISO 日期


@dataclass(frozen=True)
class ContractChange:
    """现行来源逐版给出的合约，或停用原因。供模拟交易所一侧使用；策略只能用 contract_as_of。

    来源时刻是上界：市场字段的这次变更不晚于它，真实时刻可能更早。帧取发出时刻；目录页取 updated_time，
    官方定义为最近一次非交易类元数据更新的时刻，之后若又有别的更新，它就晚于本次变更。
    """

    contract: Contract | None
    reason: str | None  # contract 为空时的停用原因，取值与 contract_as_of 相同
    detail: str | None
    cause: Literal["market", "evidence"]  # market 为市场字段有变；evidence 为只有本方所据的系列、条款、事件归属、费率或争议有变
    source_time_ns: int | None  # 现有市场字段的来源时刻。证明不了则为空，不以收到时刻代替。cause 为 evidence 时不说明判定何时改变
    source_precision_ns: int | None  # 来源时刻原文的精度，真实时刻可能再晚不到一个单位
    after_ns: int | None  # 下界：来源在此刻给出的仍是旧内容。证明不了则为空
    known_at_ns: int  # 本方首次收到
    evidence_id: str


@dataclass(frozen=True)
class FeeVersion:
    """一段生效区间内的费率。系数与乘数为十进制文本。"""

    fee_version_id: str  # 费率内容的摘要，不含生效区间与 status
    scope: Literal["series", "event"]
    scope_ticker: str
    fee_type: str
    multiplier: str
    taker_coefficient: str
    maker_coefficient: str
    maker_multiplier: str | None  # 为空表示未知，不是免费
    effective_from_ns: int
    effective_to_ns: int | None  # 半开区间。已公布而未生效的变更体现在此；为空表示当时不知道终点
    rounding_rule: str
    account_precision_e6: int | None  # 账户类别未确认，恒为空，由账户配置给出
    evidence_url: str
    status: Literal["verified", "scenario"]  # scenario 可以计算，不得认证
    status_reason: str | None  # scenario 的原因


class ContractQuery(Protocol):
    def contract_as_of(self, environment: str, ticker: str, decision_time_ns: int, *, max_age_ns: int | None, min_tier: str = "V2") -> Answer: ...

    def history(self, environment: str, ticker: str) -> tuple[ContractChange, ...]:
        """按收到次序列出现行来源的各版，内容未变的合并。含事后信息，不得用于决策。"""
        ...


class FeeQuery(Protocol):
    def fee_as_of(self, environment: str, series_ticker: str, event_ticker: str, trade_time_ns: int, decision_time_ns: int) -> Answer:
        """trade_time 决定落在哪段生效区间，decision_time 决定当时知道哪些公告。事件覆盖优先于系列。"""
        ...
