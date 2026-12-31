"""各级限额。纯函数，不读时钟、不读库。"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from zoneinfo import ZoneInfo

from kqr.core.canonical import digest
from kqr.ledger.types import Intent
from kqr.oms.ports import LOCAL_ENVIRONMENTS, Scopes

EXPOSURE_LIMITS = ("market_e6", "event_e6", "station_day_e6", "underlying_e6", "account_e6", "inflight_e6")
LIMITS = ("order_e6", *EXPOSURE_LIMITS, "inflight_orders", "daily_loss_e6", "drawdown_e6")


@dataclass(frozen=True, slots=True)
class RiskConfig:
    """校验后的只读快照。摘要由实际生效的值算出，不能另行指定；换配置只能新建一份。"""

    accounts: frozenset[str] = frozenset()
    environments: frozenset[str] = frozenset()
    allow_resting: bool = False
    timezone: ZoneInfo | None = None
    limits: Mapping[str, int] = field(default_factory=dict)
    digest: str = field(init=False)

    def __post_init__(self):
        limits = dict(self.limits)
        if unknown := set(limits) - set(LIMITS):
            raise ValueError(f"未知限额 {sorted(unknown)}")
        for name, value in limits.items():
            if type(value) is not int or value < 0:
                raise ValueError(f"限额 {name} 须为非负整数")
        for name in ("accounts", "environments"):
            values = getattr(self, name)
            if not isinstance(values, (list, tuple, frozenset)) or not all(isinstance(x, str) and x for x in values):
                raise ValueError(f"{name} 须为文本列表")
            object.__setattr__(self, name, frozenset(values))
        if live := self.environments - LOCAL_ENVIRONMENTS:
            raise ValueError(f"不支持的环境 {sorted(live)}")
        if type(self.allow_resting) is not bool:
            raise ValueError("allow_resting 须为布尔值")
        object.__setattr__(self, "limits", MappingProxyType(limits))
        object.__setattr__(self, "digest", digest({
            "accounts": sorted(self.accounts), "environments": sorted(self.environments), "allow_resting": self.allow_resting,
            "risk_day_timezone": self.timezone.key if self.timezone else None, "limits": limits,
        }))

    @classmethod
    def load(cls, raw: dict) -> "RiskConfig":
        """缺项保留为缺项，由 evaluate 判为零额度；写错的项直接报错，不猜测。"""
        if unknown := set(raw) - {"accounts", "environments", "allow_resting", "risk_day_timezone", "limits"}:
            raise ValueError(f"未知配置项 {sorted(unknown)}")
        zone = raw.get("risk_day_timezone")
        return cls(raw.get("accounts", ()), raw.get("environments", ()), raw.get("allow_resting", False),
                   ZoneInfo(zone) if zone else None, raw.get("limits", {}))


@dataclass(frozen=True, slots=True)
class Exposure:
    """已占用额度，单位同限额。各分组按最坏损失相加，不做跨市场抵扣。"""

    market_e6: int
    event_e6: int
    station_day_e6: int
    underlying_e6: int
    account_e6: int
    inflight_e6: int
    inflight_orders: int
    day_loss_e6: int | None  # None 为无法估值
    drawdown_e6: int | None


@dataclass(frozen=True, slots=True)
class Decision:
    outcome: str  # approve / reduce / reject
    count_e2: int
    amount_e6: int
    reasons: tuple[str, ...]


def _problems(cfg: RiskConfig, account: str, intent: Intent, scopes: Scopes | None, now_ns: int):
    if account not in cfg.accounts:
        yield "account_not_allowed"
    if intent.environment not in cfg.environments:
        yield "environment_not_authorized"
    if cfg.timezone is None:
        yield "risk_day_missing"
    yield from (f"limit_missing:{name}" for name in LIMITS if name not in cfg.limits)
    if intent.subaccount != 0:
        yield "subaccount_unsupported"
    if intent.tif == "gtc" and not cfg.allow_resting:
        yield "resting_not_allowed"
    if intent.valid_until_ns <= now_ns:
        yield "intent_expired"
    if scopes is None:
        yield "scope_unknown"
    elif scopes.event != intent.market.event_ticker:
        yield "scope_mismatch"
    elif scopes.station_day is None and scopes.underlying is None:
        yield "scope_ungrouped"


def evaluate(cfg: RiskConfig, account: str, intent: Intent, allow_reduce: bool, used: Exposure, scopes: Scopes | None,
             quote: Callable[[int], int | None], now_ns: int) -> Decision:
    """quote 给出某数量下的最坏新增占用，须随数量单调不减；费率未知时返回 None。"""
    def reject(*reasons: str) -> Decision:
        return Decision("reject", 0, 0, reasons)

    if problems := tuple(_problems(cfg, account, intent, scopes, now_ns)):
        return reject(*problems)
    if used.day_loss_e6 is None or used.drawdown_e6 is None:
        return reject("loss_unknown")

    limits = cfg.limits
    stops = [name for name, loss in (("daily_loss_e6", used.day_loss_e6), ("drawdown_e6", used.drawdown_e6)) if loss >= limits[name]]
    if used.inflight_orders >= limits["inflight_orders"]:
        stops.append("inflight_orders")
    if stops:
        return reject(*(f"limit:{name}" for name in stops))

    room = {"order_e6": limits["order_e6"], **{n: limits[n] - getattr(used, n) for n in EXPOSURE_LIMITS}}
    if scopes.station_day is None:
        del room["station_day_e6"]
    if scopes.underlying is None:
        del room["underlying_e6"]
    full = quote(intent.count_e2)
    if full is None:
        return reject("fee_unknown")
    binding = tuple(f"limit:{name}" for name, left in room.items() if full > left)
    if not binding:
        return Decision("approve", intent.count_e2, full, ())
    if not allow_reduce or intent.tif == "fok":
        return reject(*binding)

    left, step = min(room.values()), intent.market.count_step_e2
    lo, hi = 0, intent.count_e2 // step  # 不变式：lo 放得下，hi 放不下
    while hi - lo > 1:
        mid = (lo + hi) // 2
        amount = quote(mid * step)
        if amount is not None and amount <= left:
            lo = mid
        else:
            hi = mid
    return Decision("reduce", lo * step, quote(lo * step), binding) if lo else reject(*binding)
