"""按决策时刻查询当时可见的事实。

不变量：答案连同缺失原因，只由 available_at_ns 不晚于决策时刻的事实决定。因此“以后才会有”与“从来没有”
给出同一个原因；没有可见时间证据的事实（V3）不影响任何答案，只能经 unproven 审计。
"""

from bisect import bisect_left, bisect_right
from collections.abc import Iterable
from copy import copy
from dataclasses import dataclass, field, fields, is_dataclass
from decimal import Decimal
from enum import Enum
from math import isfinite
from types import MappingProxyType

REASONS = ("not_yet_available", "stale", "conflict", "invalid_book", "needs_mapping", "unsupported")
TIERS = ("V1", "V2", "V3")
SCALARS = (bool, int, str, bytes)
ENUM_OWN = {"_value_", "_name_", "__objclass__", "_sort_order_"}


def _instant(value, name: str) -> None:
    """时刻与时长只接受整数纳秒。NaN 与任何数比较都为假，会使查询落到最后一个未来版本。"""
    if type(value) is not int:
        raise ValueError(f"{name} 须为整数纳秒")


def _shape(value):
    """键的类型结构。同一实体须一致，否则无法比较先后。"""
    return tuple(map(_shape, value)) if type(value) is tuple else type(value)


def _sortable(value) -> bool:
    return type(value) in (int, str) or (type(value) is tuple and all(map(_sortable, value)))


def freeze(value):
    """深层不可变快照。写入方之后修改原对象、读者误写返回值，都不能改变历史答案。认不出的类型一律拒绝。"""
    kind = type(value)
    if value is None or kind in SCALARS:
        return value
    if isinstance(value, Enum):
        if type(value.value) in SCALARS and not set(vars(value)) - ENUM_OWN:
            return value
        raise ValueError(f"枚举 {kind.__name__} 的成员带有可变内容或附加属性")
    if kind in (float, Decimal):
        if not isfinite(value):
            raise ValueError("非有限数不能作为事实")
        return value
    if kind in (dict, MappingProxyType):
        return MappingProxyType({freeze(k): freeze(v) for k, v in value.items()})
    if kind in (list, tuple):
        return tuple(freeze(v) for v in value)
    if kind in (set, frozenset):
        return frozenset(freeze(v) for v in value)
    if is_dataclass(value) and not isinstance(value, type) and value.__dataclass_params__.frozen:
        out = copy(value)
        for f in fields(value):
            object.__setattr__(out, f.name, freeze(getattr(value, f.name)))
        return out
    raise ValueError(f"{kind.__name__} 可变或不受支持，不能作为事实")


@dataclass(frozen=True)
class Answer:
    """reason 为空时 value 可用。缺失时 evidence_id 等字段指向造成该结论的可见证据，没有则为空。"""

    value: object = None
    reason: str | None = None
    evidence_id: str | None = None
    available_at_ns: int | None = None
    tier: str | None = None
    detail: str | None = None  # 原因的补充说明，同样只能来自当时可见的信息
    related_evidence: tuple[str, ...] = ()  # 冲突时，evidence_id 是首个触发冲突的证据，此处是与之矛盾的先到证据
    age_from_ns: int | None = field(default=None, compare=False)  # 龄期从这一刻起算，供使用方自行复核；来源未给出则为空

    def __post_init__(self):
        if self.reason is not None and (self.reason not in REASONS or self.value is not None):
            raise ValueError("缺失原因未知，或缺失时仍给出了值")

    @property
    def ok(self) -> bool:
        return self.reason is None


@dataclass(frozen=True)
class Fact:
    entity: tuple[str, ...]  # 首项为环境
    order: tuple  # 同一实体内的业务先后，例如（批次初始化时刻, 修订号）。大者为新，与到达先后无关
    value: object
    evidence_id: str
    available_at_ns: int | None
    tier: str
    age_from_ns: int  # 龄期从这一刻起算

    def __post_init__(self):
        if self.tier not in TIERS or (self.available_at_ns is None) != (self.tier == "V3"):
            raise ValueError("可见档位与可见时间不符")
        _instant(self.age_from_ns, "age_from_ns")
        if self.available_at_ns is not None:
            _instant(self.available_at_ns, "available_at_ns")
        if type(self.order) is not tuple or not self.order or not _sortable(self.order):
            raise ValueError("业务先后只能由整数、文本及其元组构成")
        for name in ("entity", "order", "value"):
            object.__setattr__(self, name, freeze(getattr(self, name)))


@dataclass(frozen=True)
class _Step:
    fact: Fact
    against: Fact | None = None  # 非空即为冲突，fact 是首个触发者


class FactTable:
    def __init__(self, facts: Iterable[Fact]):
        proven, self._unproven, first = {}, {}, {}
        for f in facts:
            known = first.setdefault(f.entity, f)
            if _shape(known.order) != _shape(f.order):
                raise ValueError(f"{f.entity} 的业务先后键模式不一致：{known.evidence_id} 与 {f.evidence_id}")
            (self._unproven if f.tier == "V3" else proven).setdefault(f.entity, []).append(f)
        self._latest, self._slots = {}, {}
        for entity, rows in proven.items():
            rows.sort(key=lambda f: (f.available_at_ns, f.order, f.evidence_id))
            for floor in ("V1", "V2"):
                eligible, slots = [f for f in rows if f.tier <= floor], {}
                if floor == "V2" and len(eligible) == len(proved_early):  # 没有 V2 的事实，两档的时间线相同；时间线建成后只读
                    self._latest[entity, floor], self._slots[entity, floor] = self._latest[entity, "V1"], self._slots[entity, "V1"]
                    continue
                proved_early = eligible
                for f in eligible:
                    slots.setdefault(f.order[0], []).append(f)
                self._latest[entity, floor] = _timeline(eligible)
                self._slots[entity, floor] = [(s, _timeline(slots[s])) for s in sorted(slots)]

    def as_of(self, entity: tuple[str, ...], decision_time_ns: int, *, max_age_ns: int | None, min_tier: str = "V2") -> Answer:
        """当时可见的最新一版。"""
        _require_proven(min_tier)
        _instant(decision_time_ns, "decision_time_ns")
        if max_age_ns is not None:
            _instant(max_age_ns, "max_age_ns")
            if max_age_ns < 0:
                raise ValueError("龄期上限不能为负")
        return _answer(self._latest.get((entity, min_tier)), decision_time_ns, max_age_ns)

    def each_as_of(self, entity: tuple[str, ...], decision_time_ns: int, *, since=None, until=None, min_tier: str = "V2") -> tuple[tuple[object, Answer], ...]:
        """按 order 首项（观测时刻、批次初始化时刻等）分组，各取当时可见的最新修订。范围为 [since, until)，不可见的组不列出。"""
        _require_proven(min_tier)
        _instant(decision_time_ns, "decision_time_ns")
        if not all(x is None or _sortable(x) for x in (since, until)):
            raise ValueError("范围端点只能是整数、文本及其元组")
        rows = self._slots.get((entity, min_tier), [])
        lo = 0 if since is None else bisect_left(rows, since, key=lambda r: r[0])
        hi = len(rows) if until is None else bisect_left(rows, until, key=lambda r: r[0])
        found = ((slot, _answer(line, decision_time_ns, None)) for slot, line in rows[lo:hi])
        return tuple((slot, a) for slot, a in found if a.reason != "not_yet_available")

    def unproven(self, entity: tuple[str, ...]) -> tuple[Fact, ...]:
        """仅供审计与探索，不得接入策略。"""
        return tuple(sorted(self._unproven.get(entity, ()), key=lambda f: (f.order, f.evidence_id)))


def _require_proven(min_tier: str) -> None:
    if min_tier not in ("V1", "V2"):
        raise ValueError("没有可见时间证据的事实不能按时点查询")


def _answer(line: tuple[list[int], list[_Step]] | None, t: int, max_age_ns: int | None) -> Answer:
    at = bisect_right(line[0], t) if line else 0
    if at == 0:
        return Answer(reason="not_yet_available")
    step = line[1][at - 1]
    f = step.fact
    if step.against:
        return Answer(None, "conflict", f.evidence_id, f.available_at_ns, f.tier, related_evidence=(step.against.evidence_id,))
    stale = max_age_ns is not None and t - f.age_from_ns > max_age_ns
    return Answer(None if stale else f.value, "stale" if stale else None, f.evidence_id, f.available_at_ns, f.tier, age_from_ns=f.age_from_ns)


def _timeline(rows: list[Fact]) -> tuple[list[int], list[_Step]]:
    """逐个可见时刻的结论。同一业务版本出现不同内容即为冲突，只记首次，直到出现更新的版本。"""
    times, steps, best, conflict = [], [], None, False
    for f in rows:
        if best is None or f.order > best.order:
            best, conflict = f, False
            steps.append(_Step(f))
        elif f.order == best.order and f.value != best.value and not conflict:
            conflict = True
            steps.append(_Step(f, best))
        else:
            continue
        times.append(f.available_at_ns)
    return times, steps
