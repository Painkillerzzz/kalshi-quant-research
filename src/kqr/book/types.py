"""盘口与公开逐笔的查询接口。只含类型，回放、撮合、特征与扫描都依赖它，不依赖实现。

两个入口的答案可以不同，不得混用：
- as_of       策略线。只由当时已收到的内容决定，事后才发现的错误不改写它。
- matchable   撮合与认证。另要求所用的那份簿事后仍判定有效；断档、不一致与未经证明的尾段一律不成交。
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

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


class BookView(Protocol):
    """答案的 value 为 Book。reason 为 invalid_book 时，detail 给出原因，例如 awaiting_snapshot、connection_closed、
    damaged_segment、book_closed、empty_unexplained、crossed_book；matchable 另有 snapshot_mismatch、unproven_tail 等事后原因。"""

    def as_of(self, entity: tuple[str, ...], decision_time_ns: int, *, max_age_ns: int | None, min_tier: str = "V2") -> Answer:
        """entity 为 (环境, "book", 市场)。"""
        ...

    def matchable(self, market: str, at_ns: int) -> Answer: ...

    def update_times(self, market: str, start_ns: int, end_ns: int) -> tuple[int, ...]:
        """[start_ns, end_ns) 内盘口或其有效性可能改变的可见时刻，升序不重复。仅供调度推进，不得交给策略。"""
        ...

    def trades_as_of(self, market: str, decision_time_ns: int, *, since_ns: int | None = None) -> tuple[PublicTrade, ...]:
        """可见时刻在 [since_ns, decision_time_ns] 内、截至决策时刻没有争议的逐笔，按可见先后排列。"""
        ...


def taker_volume_e2(trades: Iterable[PublicTrade]) -> dict[str, int]:
    """主动成交量，按主动方得到的方向分列。大宗不计。"""
    out = {"yes": 0, "no": 0}
    for t in trades:
        if not t.is_block_trade:
            out[t.taker_outcome_side] += t.count_e2
    return out
