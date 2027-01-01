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
class ExploratoryContract:
    """explore_as_of 的返回值。映射可能尚未核定，只供探索、模拟与诊断；有意不是 Contract，要求 Contract 的入口不会误收。"""

    definition: ContractDefinition
    comparison: Literal["greater", "greater_or_equal", "less", "less_or_equal", "between"]
    payout_model: Literal["binary_1usd"]
    rule: AverageRule | DailyHighRule
    market_day: str | None
    mapping_status: Literal["mapped", "proposed"]  # 须随样本与报告一并带出


@dataclass(frozen=True)
class RuleChange:
    """交易所一侧某个市场字段的一段取值，按来源时刻排列，与本方何时收到、合约是否可用都无关。

    变更发生在 (after_ns, by_ns + precision_ns) 内；by_ns 为原文时刻，不含精度。首段也列出，after_ns 为空。reason 不为空时不得沿用前一段的值：
    conflict 为来源矛盾或先后不可证，直到下一段的 by_ns 都未知；unsupported 为值读不出；
    undated 为出现过没有来源时刻的不同取值，放不进时间线，该字段不可认证。
    """

    field: str  # 与 ContractDefinition 同名、同类型。数量步长是协议常量，不在此列
    value: object  # 时间为纳秒整数，价格网格为 PriceRange 序列，行权价为规范化十进制文本，其余为核验过类型的来源原值。reason 为空而 value 为空，是来源给出的合法空值
    reason: Literal["conflict", "unsupported", "undated"] | None
    after_ns: int | None  # 来源在此刻给出的仍是前一段的值。证明不了则为空
    by_ns: int | None  # 来源最早在此刻给出本段的值。为空即无从定位，不以收到时刻代替
    precision_ns: int | None  # by_ns 原文的精度
    known_at_ns: int  # 收到该证据的时刻，仅供审计
    evidence_id: str
    related_evidence: tuple[str, ...] = ()  # conflict 与 undated 所涉的其余证据


@dataclass(frozen=True)
class CatalogMember:
    """某时刻已知的一个市场。reason 为空才有可用的定义。与 contract_as_of 当时的原因相同，只多一种：合约可用而所属事件有争议时为 conflict，detail 为 event_ticker。"""

    ticker: str
    event_ticker: str | None  # 来源未给出，或各来源不一致又分不清先后时为空
    close_time_ns: int | None  # 当时所知的收盘时刻，不论映射是否获批。没有来源写明、读不出、或各来源不一致又分不清先后时为空
    first_seen_ns: int  # 首次收到提及该市场的证据。证据可以是目录页、帧或事件内嵌的市场
    evidence_id: str  # 首次见到的证据
    reason: str | None
    detail: str | None
    related_evidence: tuple[str, ...] = ()
    close_evidence_ids: tuple[str, ...] = ()  # 收盘时刻所据的证据；收盘为空时是相争或读不出的各份。仅凭所列的证据即可重得收盘时刻
    event_evidence_ids: tuple[str, ...] = ()  # 所属事件所据的证据；事件为空时是相争的各份


@dataclass(frozen=True)
class CatalogEvent:
    event_ticker: str
    first_seen_ns: int
    evidence_id: str


@dataclass(frozen=True)
class ListingFailure:
    """一次没能走完的目录查询，在 at_ns 收到的这一页上中断。"""

    at_ns: int
    reason: str
    evidence_id: str


@dataclass(frozen=True)
class ListingGap:
    """录制器因积压跳过目录查询、至今没有证据闭合的时段。其间上市又下市的市场可能从未见到。"""

    since_ns: int | None  # 首次跳过的查询的请求时刻，读不出则为空
    at_ns: int  # 记下跳过的时刻
    evidence_id: str


@dataclass(frozen=True)
class CatalogRoster:
    """某系列在决策时刻已知的全部市场。complete 为假时名单可能有缺，不得当作全集。"""

    environment: str
    series_ticker: str
    decision_time_ns: int
    members: tuple[CatalogMember, ...]
    events_without_markets: tuple[CatalogEvent, ...]  # 事件目录或事件帧提到，但还没有见到其市场
    complete: bool  # 最近一次走完的目录在龄期内，且此前已知的市场要么在列，要么可证已收盘
    reason: Literal["not_yet_available", "stale", "conflict", "unsupported"] | None
    detail: str | None
    listed_at_ns: int | None  # 最近一次走完的目录，其首页的请求时刻；没有记录则为收到时刻。此后新增的市场不在保证之内
    close_from_ns: int | None  # 该次目录只列收盘不早于此刻的市场。为空即不限
    pages: int  # 多于一页时，翻页途中改了收盘时间的市场可能被跳过
    missing: tuple[str, ...]  # 已知未收盘，该次目录却没有列出
    unresolved: tuple[str, ...]  # 该次目录没有列出，又不能证明已收盘：只有帧提到、收盘读不出、有争议或归属不可证
    last_failure: ListingFailure | None  # 该次目录起点之后最近一次失败。不影响该次目录，也不刷新其龄期
    evidence_ids: tuple[str, ...]  # 该次目录的各页。没有变化而未另存时，为所沿用的各页与该次留痕，份数与 pages 无关
    open_gaps: tuple[ListingGap, ...] = ()  # 到此刻没有闭合的跳过时段。其后重新走完目录，名单可以恢复完整，但这段时间仍不得当作有覆盖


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

    def explore_as_of(self, environment: str, ticker: str, decision_time_ns: int, *, max_age_ns: int | None, min_tier: str = "V2") -> Answer:
        """另认 proposed 的映射，内容为 ExploratoryContract。结果不得用于认证、正式样本、账户联调或交易。"""
        ...

    def roster_as_of(self, environment: str, series: str, decision_time_ns: int, *, max_listing_age_ns: int | None) -> CatalogRoster:
        """该系列当时已知的全部市场，以及这份名单是否完整。"""
        ...

    def history(self, environment: str, ticker: str) -> tuple[RuleChange, ...]:
        """现行来源给出的各字段变更，供模拟交易所一侧使用。含事后信息，不得用于决策。"""
        ...


class FeeQuery(Protocol):
    def fee_as_of(self, environment: str, series_ticker: str, event_ticker: str, trade_time_ns: int, decision_time_ns: int) -> Answer:
        """trade_time 决定落在哪段生效区间，decision_time 决定当时知道哪些公告。事件覆盖优先于系列。"""
        ...
