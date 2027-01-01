"""盘口与公开逐笔的查询接口。只含类型，回放、撮合、特征与扫描都依赖它，不依赖实现。

三个入口的答案可以不同，不得混用：
- as_of              策略线。只由当时已收到的内容决定，事后才发现的错误不改写它。
- exchange_changes   交易所线，供撮合。按来源时间给出每次变化；断档、不一致与未经证明的尾段记为失效，一律不成交。
                     本机收到得晚而序号连续的变化仍在其中：它描述交易所当时的深度，不说明我方何时看到。
- certified_as_of    按可见时刻查询，另要求所用的那份簿事后仍判定有效且收到及时，供离线认证，不供决策与撮合：
                     它看到的是我方已收到的簿，交易所此时可能已经变化。收到偏晚只能事后得知，因此不改写 as_of。
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:  # 只用于标注，因此与可见性模块的合入次序无关
    from kqr.core.visibility import Answer

Level = tuple[int, int]  # (yes_price_e4, count_e2)


@dataclass(frozen=True, slots=True)
class Book:
    """YES 轴上的一份双侧盘口。NO 侧买盘已换算为 YES 卖价，下游不得再次取补。空的一侧是合法状态，表示没有挂单。"""

    bids: tuple[Level, ...]  # 价格从高到低
    asks: tuple[Level, ...]  # 价格从低到高
    changed_at_ns: int  # 最后一次影响本市场的快照或增量的可见时刻
    proved_at_ns: int  # 所在订阅最后被证明连续的时刻，龄期由此起算；安静的盘口仍然有效
    event_time_ns: int | None  # 来源声明的最后变动时间，精度为毫秒；来源未给出时为空
    snapshot_ref: str  # 本簿由哪份快照起算
    lane: str  # 取自哪一路订阅。各路不拼接


@dataclass(frozen=True, slots=True)
class PublicTrade:
    """公开逐笔，不是本人成交。没有收到逐笔不能证明没有成交。"""

    trade_id: str
    market: str
    yes_price_e4: int
    count_e2: int
    taker_outcome_side: str  # yes 或 no：主动方得到的方向
    is_block_trade: bool  # 场外大宗，不消耗公开盘口
    trade_time_ms: int  # 来源声明的成交时间。同一毫秒内与盘口变化的先后不可知
    available_at_ns: int
    evidence_id: str


@dataclass(frozen=True, slots=True)
class TradeCoverage:
    """一路逐笔订阅的连续证明：成交时刻落在 [since_ns, proved_ns) 的非大宗逐笔都已收到，且没有争议。其后的静默不算已证明。"""

    since_ns: int
    proved_ns: int
    lane: str  # 哪一路订阅。各路不拼接


@dataclass(frozen=True, slots=True)
class BookChange:
    """交易所线上的一次变化。book 为变化之后的完整盘口；为空表示自此失效，直到下一条有簿的变化。"""

    seq: int  # 同一市场内严格递增，与查询窗口无关
    book: Book | None
    cause: str | None  # 失效原因
    exchange_at_ns: int | None  # 来源时间。快照没有来源时间，为空，不以接收时间冒充
    exchange_precision_ns: int  # 真实时刻在 [t, t+精度) 内
    available_at_ns: int  # 我方得知的时刻。失效的得知时刻晚于其起点
    evidence_id: str
    # 按全序列推出的真实时刻范围 [earliest, settled)，见 kqr.core.bounds，按 seq 不减。裁窗以 earliest 为准。exchange_changes 必定给出
    earliest_ns: int | None = None
    settled_ns: int | None = None


WINDOW_SCHEMA = "book-window/2"  # 此前的清单没有版本字段，changes_sha256 的算法也不同，不转换，须由标准层重取


@dataclass(frozen=True, slots=True)
class BookWindow:
    """一段交易所线的裁窗清单。内容可由标准层重算，用于核验，本身不是凭据。"""

    schema: str
    books_sha256: str  # 标准层摘要，已含输入段、代码与各文件
    market: str
    start_ns: int  # 自此刻起，结果与全段回放相同
    end_ns: int
    first_seq: int  # 窗口第一条。start_ns 之前已确定生效的最后一条，提供起点的盘口或失效状态
    count: int
    line_count: int  # 全序列的条数
    line_sha256: str  # 全序列各条的证据、时间与时刻范围
    changes_sha256: str  # 窗口内各条的完整内容，连同 schema 一起摘要
    usable: tuple[tuple[int, int], ...]  # 窗口内确有可用盘口的各段 [起, 止)，先后未定的时刻不计入；没有记录或始终失效时为空


class BookView(Protocol):
    """答案的 value 为 Book。reason 为 invalid_book 时，detail 给出原因，例如 awaiting_snapshot、connection_closed、
    damaged_segment、book_closed、empty_unexplained、crossed_book；certified_as_of 与 exchange_changes 另有 snapshot_mismatch、unproven_tail 等事后原因。"""

    def as_of(self, entity: tuple[str, ...], decision_time_ns: int, *, max_age_ns: int | None, min_tier: str = "V2") -> "Answer":
        """entity 为 (环境, "book", 市场)。"""
        ...

    def certified_as_of(self, market: str, at_ns: int) -> "Answer": ...

    def exchange_changes(self, market: str, start_ns: int, end_ns: int) -> Iterator[BookChange]:
        """窗口按最早可能发生的时刻取：来源时间早于前一条的，与前一条同窗，不会提前；没有来源时间的快照与前后变化一致。
        因此相邻窗口首尾相接、不重不漏，各条的来源时间与可见时刻保持原样；
        earliest_ns 与 settled_ns 带着窗外的先后，单独回放一个窗口，其中每条的时刻都与全段回放相同。窗口开始时已有的簿不在其中，须由预热提供。每个市场只取事后有效时间最长的一路。仅供回放驱动，不得交给策略。

        失效起点是最后可证明连续的时刻：该帧若为本市场的增量，取其来源时间；否则取收到时刻，与来源时间相差一次网络延迟。
        """
        ...

    def update_times(self, market: str, start_ns: int, end_ns: int) -> tuple[int, ...]:
        """[start_ns, end_ns) 内盘口或其有效性可能改变的可见时刻，升序不重复。龄期随时间自行增长，不在此列。仅供调度推进，不得交给策略。"""
        ...

    def trades_as_of(self, market: str, decision_time_ns: int, *, since_ns: int | None = None) -> tuple[PublicTrade, ...]:
        """可见时刻在 [since_ns, decision_time_ns] 内、截至决策时刻没有争议的逐笔，按可见先后排列。"""
        ...

    def trade_coverage_as_of(self, market: str, decision_time_ns: int) -> "Answer":
        """当时已知的逐笔连续证明，value 为 TradeCoverage，取 proved_ns 最晚的一路。没有证明时 reason 为 not_yet_available，detail 给出原因。

        成交时刻在 [since_ns, proved_ns) 内的非大宗逐笔，trades_as_of 在同一决策时刻已全部给出；其外一律不能当作没有成交。
        """
        ...

    def trade_coverages_as_of(self, market: str, decision_time_ns: int) -> "dict[str, Answer]":
        """同上，逐路给出，键为各路名称。"""
        ...


def taker_volume_e2(trades: Iterable[PublicTrade]) -> dict[str, int]:
    """主动成交量，按主动方得到的方向分列。大宗不计。

    trades_as_of 已保证编号唯一且无争议。这里仍按编号核对，以免调用方拼接多次查询时重复计量：
    同编号同内容只计一次，同编号不同内容不计。
    """
    contents = {}
    for t in trades:
        contents.setdefault(t.trade_id, set()).add((t.market, t.yes_price_e4, t.count_e2, t.taker_outcome_side, t.is_block_trade, t.trade_time_ms))
    out = {"yes": 0, "no": 0}
    for seen in contents.values():
        if len(seen) == 1:
            _, _, count, side, block, _ = next(iter(seen))
            out[side] += 0 if block else count
    return out
