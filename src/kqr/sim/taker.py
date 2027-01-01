"""吃单撮合核心：逐档吃单、共享深度、折扣与压力情景。

纯计算，不涉及时间、市场状态与费用。价格为 YES 轴 e4，数量 e2；做多 YES 吃卖盘，做多 NO 吃买盘。
盘口两侧为 (yes_price_e4, count_e2) 元组，买盘从高到低，卖盘从低到高，与 `kqr.book.types.Book` 相同。
"""

from collections.abc import Hashable, Iterable, Mapping
from dataclasses import asdict, dataclass, replace

from kqr.core.canonical import digest, fixed

ONE_E4 = 10_000
PPM = 1_000_000
Level = tuple[int, int]


def _whole(value, low: int, high: int | None = None) -> bool:
    return type(value) is int and low <= value and (high is None or value <= high)


class InvalidOrder(ValueError):
    """委托不符合该市场的价格网格或数量步长。"""


class InvalidBook(ValueError):
    """盘口不可用于撮合。`cause` 为 malformed_book、crossed_book 或 off_grid_book。"""

    def __init__(self, cause: str, detail: object):
        super().__init__(f"{cause}: {detail}")
        self.cause = cause


def check_book(bids: tuple[Level, ...], asks: tuple[Level, ...]) -> None:
    """两侧各自严格价优且价格唯一，价量为正整数，买卖价不相等也不交叉。"""
    for levels, direction in ((bids, -1), (asks, 1)):
        last = None
        for level in levels:
            if not (type(level) is tuple and len(level) == 2 and _whole(level[0], 1, ONE_E4 - 1) and _whole(level[1], 1)):
                raise InvalidBook("malformed_book", level)
            if last is not None and (level[0] - last) * direction <= 0:
                raise InvalidBook("malformed_book", f"{last} 之后为 {level[0]}")
            last = level[0]
    if bids and asks and bids[0][0] >= asks[0][0]:
        raise InvalidBook("crossed_book", (bids[0][0], asks[0][0]))


@dataclass(frozen=True)
class PriceGrid:
    """合法价位，每段为 (起, 止, 步长)。"""

    ranges: tuple[tuple[int, int, int], ...]

    def __post_init__(self):
        if type(self.ranges) is not tuple or not self.ranges:
            raise ValueError("价格网格须为非空元组")
        last = 0
        for row in self.ranges:
            if not (type(row) is tuple and len(row) == 3 and all(_whole(v, 0) for v in row)):
                raise ValueError(f"价格网格须为整数元组: {row}")
            start, end, step = row
            if not (last <= start < end <= ONE_E4 and step > 0 and (end - start) % step == 0):
                raise ValueError(f"价格网格不合法: {(start, end, step)}")
            last = end

    @classmethod
    def parse(cls, rows: Iterable[Mapping[str, str]]) -> "PriceGrid":
        """读取合约定义版本的 `price_ranges`。"""
        return cls(tuple((fixed(r["start"], 4), fixed(r["end"], 4), fixed(r["step"], 4)) for r in rows))

    def contains(self, price: int) -> bool:
        return _whole(price, 1, ONE_E4 - 1) and any(a <= price <= b and (price - a) % step == 0 for a, b, step in self.ranges)

    def shift(self, price: int, ticks: int) -> int | None:
        """移动若干档，移出合法范围时为空。原价不合法时报错，零档也不例外。"""
        if not self.contains(price) or type(ticks) is not int:
            raise ValueError(f"不能从 {price} 移动 {ticks} 档")
        for _ in range(abs(ticks)):
            if ticks > 0:
                move = next((s for a, b, s in self.ranges if a <= price < b), None)
            else:
                move = next((-s for a, b, s in self.ranges if a < price <= b), None)
            if move is None or not self.contains(price + move):
                return None
            price += move
        return price


@dataclass(frozen=True)
class FillModel:
    """成交假设，写入运行清单。

    某价位可用量 = 公开量 × depth_ppm × participation_ppm，再减去此前的模拟消耗。
    `adverse_ticks` 使每档按更差的价成交；`delay_multiplier` 由回放用于发单与回报延迟，撮合不使用。
    """

    depth_ppm: int = PPM
    participation_ppm: int = PPM
    adverse_ticks: int = 0
    delay_multiplier: int = 1

    def __post_init__(self):
        if not (_whole(self.depth_ppm, 1, PPM) and _whole(self.participation_ppm, 1, PPM)
                and _whole(self.adverse_ticks, 0) and _whole(self.delay_multiplier, 1)):
            raise ValueError(f"成交假设越界: {self}")

    def allowance(self, public_e2: int, step_e2: int) -> int:
        usable = public_e2 * self.depth_ppm * self.participation_ppm // (PPM * PPM)
        return usable - usable % step_e2

    def digest(self) -> str:
        return digest(asdict(self))


def standard_scenarios(base: FillModel) -> dict[str, FillModel]:
    """任务书第 06 节的压力情景：延迟加倍、可见量减半、单边恶化一档，以及三者联合。名称与实验登记一致。"""
    delay = {"delay_multiplier": base.delay_multiplier * 2}
    depth = {"depth_ppm": max(1, base.depth_ppm // 2)}
    adverse = {"adverse_ticks": base.adverse_ticks + 1}
    return {
        "base": base,
        "latency_x2": replace(base, **delay),
        "visible_size_half": replace(base, **depth),
        "worse_one_tick": replace(base, **adverse),
        "joint": replace(base, **delay, **depth, **adverse),
    }


@dataclass(frozen=True)
class Order:
    side: str
    limit_yes_e4: int
    count_e2: int
    tif: str

    def __post_init__(self):
        if self.side not in ("yes", "no") or self.tif not in ("ioc", "fok", "gtc"):
            raise ValueError(f"方向或有效方式不合法: {self}")
        if not (_whole(self.limit_yes_e4, 1, ONE_E4 - 1) and _whole(self.count_e2, 1)):
            raise ValueError(f"限价或数量不合法: {self}")


@dataclass(frozen=True)
class Take:
    """从一个价位吃到的量。`yes_price_e4` 为成交价，恶化情景下差于公开价位 `level_price_e4`。"""

    yes_price_e4: int
    count_e2: int
    level_price_e4: int
    level_public_e2: int
    level_consumed_before_e2: int


@dataclass(frozen=True)
class Match:
    """未成交量分两份：限价内公开量本就不够的，与被折扣、参与率、恶化或此前消耗挡住的。"""

    takes: tuple[Take, ...]
    unfilled_depth_e2: int
    unfilled_model_e2: int

    @property
    def filled_e2(self) -> int:
        return sum(t.count_e2 for t in self.takes)

    @property
    def unfilled_e2(self) -> int:
        return self.unfilled_depth_e2 + self.unfilled_model_e2


class Consumed:
    """一个市场内已被模拟单吃掉的公开量，按 (做多方向, 价位) 记录。"""

    def __init__(self):
        self._taken: dict[tuple[str, int], int] = {}
        self._recorded: set = set()

    def copy(self) -> "Consumed":
        other = Consumed()
        other._taken, other._recorded = dict(self._taken), set(self._recorded)
        return other

    def get(self, side: str, price: int) -> int:
        return self._taken.get((side, price), 0)

    def record(self, side: str, result: Match, request_id: Hashable) -> None:
        """确认采用一次撮合结果。同一请求只记一次，重复调用无效果。"""
        if request_id in self._recorded:
            return
        self._recorded.add(request_id)
        for t in result.takes:
            self._taken[side, t.level_price_e4] = self.get(side, t.level_price_e4) + t.count_e2

    def observe(self, bids: tuple[Level, ...], asks: tuple[Level, ...]) -> None:
        """有效盘口每次变化后调用。公开量降到消耗量以下时消耗随之收缩，此后只有新增部分可用。

        盘口无效期间不调用：路径未知，保留原消耗更保守。盘口非法时报错，消耗不变。
        """
        if not self._taken:
            return
        check_book(bids, asks)
        public = {"yes": dict(asks), "no": dict(bids)}
        kept = {key: min(count, public[key[0]].get(key[1], 0)) for key, count in self._taken.items()}
        self._taken = {key: count for key, count in kept.items() if count}


def check_grid(bids: tuple[Level, ...], asks: tuple[Level, ...], grid: PriceGrid) -> None:
    """两侧每一档都须在网格上，任一档不在即整份盘口不可用。"""
    for price, _ in (*bids, *asks):
        if not grid.contains(price):
            raise InvalidBook("off_grid_book", price)


def match(order: Order, bids: tuple[Level, ...], asks: tuple[Level, ...], consumed: Consumed, grid: PriceGrid,
          step_e2: int, model: FillModel, barrier_yes_e4: int | None = None) -> Match:
    """按价优逐档吃至限价，不改变 `consumed`；确认采用后由调用方 `record`。

    FOK 可得量不足时整单为零。`barrier_yes_e4` 为自己在对侧的最优挂单价，成交价（含恶化）须严格更优，避免自成交。
    GTC 与 IOC 在这里相同，余量如何处置由调用方决定。委托或盘口不合法时报错，不给出部分结果。
    """
    if not _whole(step_e2, 1):
        raise ValueError(f"数量步长须为正整数: {step_e2}")
    if not grid.contains(order.limit_yes_e4):
        raise InvalidOrder(f"限价 {order.limit_yes_e4} 不在价格网格上")
    if order.count_e2 % step_e2:
        raise InvalidOrder(f"数量 {order.count_e2} 不是步长 {step_e2} 的倍数")
    check_book(bids, asks)
    check_grid(bids, asks, grid)
    direction = 1 if order.side == "yes" else -1
    left, public, takes = order.count_e2, 0, []
    for price, count in (asks if order.side == "yes" else bids):
        if (price - order.limit_yes_e4) * direction > 0:
            break
        public += count
        if not left:
            continue
        paid = grid.shift(price, direction * model.adverse_ticks)
        if paid is None or (paid - order.limit_yes_e4) * direction > 0:
            continue
        if barrier_yes_e4 is not None and (paid - barrier_yes_e4) * direction >= 0:
            continue  # 成交价不优于公开价位，核对成交价即同时核对了两者
        before = consumed.get(order.side, price)
        spare = max(0, model.allowance(count, step_e2) - before)
        size = min(left, spare - spare % step_e2)  # 消耗随公开量收缩后可能不是步长的倍数
        if size > 0:
            takes.append(Take(paid, size, price, count, before))
            left -= size
    if order.tif == "fok" and left:
        left, takes = order.count_e2, []
        by_depth = 0 if public >= order.count_e2 else left
    else:
        by_depth = min(left, max(0, order.count_e2 - public))
    return Match(tuple(takes), by_depth, left - by_depth)
