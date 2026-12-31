"""按决策时刻查询当时可见的事实。

不变量：答案连同缺失原因，只由 available_at_ns 不晚于决策时刻的事实决定。因此“以后才会有”与“从来没有”
给出同一个原因；没有可见时间证据的事实（V3）不影响任何答案，只能经 unproven 审计。
"""

from bisect import bisect_right
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

REASONS = ("not_yet_available", "stale", "conflict", "invalid_book", "needs_mapping", "unsupported")
TIERS = ("V1", "V2", "V3")


def freeze(value):
    """交给策略的值不可修改，否则一次误写会改变之后所有查询的结果。"""
    if isinstance(value, Mapping):
        return MappingProxyType({k: freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(v) for v in value)
    return value


@dataclass(frozen=True)
class Answer:
    """reason 为空时 value 可用。缺失时 evidence_id 等字段指向造成该结论的可见证据，没有则为空。"""

    value: object = None
    reason: str | None = None
    evidence_id: str | None = None
    available_at_ns: int | None = None
    tier: str | None = None
    detail: str | None = None  # 原因的补充说明，同样只能来自当时可见的信息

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


@dataclass(frozen=True)
class _Step:
    fact: Fact
    conflict: bool


class FactTable:
    def __init__(self, facts: Iterable[Fact]):
        proven, self._unproven = {}, {}
        for f in facts:
            (self._unproven if f.tier == "V3" else proven).setdefault(f.entity, []).append(f)
        self._steps = {}
        for entity, rows in proven.items():
            rows.sort(key=lambda f: (f.available_at_ns, f.order, f.evidence_id))
            for floor in ("V1", "V2"):
                self._steps[entity, floor] = _timeline([f for f in rows if f.tier <= floor])

    def as_of(self, entity: tuple[str, ...], decision_time_ns: int, *, max_age_ns: int | None, min_tier: str = "V2") -> Answer:
        if min_tier not in ("V1", "V2"):
            raise ValueError("没有可见时间证据的事实不能按时点查询")
        if max_age_ns is not None and max_age_ns < 0:
            raise ValueError("龄期上限不能为负")
        times, steps = self._steps.get((entity, min_tier), ((), ()))
        at = bisect_right(times, decision_time_ns)
        if at == 0:
            return Answer(reason="not_yet_available")
        step = steps[at - 1]
        f = step.fact
        stale = max_age_ns is not None and decision_time_ns - f.age_from_ns > max_age_ns
        reason = "conflict" if step.conflict else "stale" if stale else None
        return Answer(None if reason else f.value, reason, f.evidence_id, f.available_at_ns, f.tier)

    def unproven(self, entity: tuple[str, ...]) -> tuple[Fact, ...]:
        """仅供审计与探索，不得接入策略。"""
        return tuple(sorted(self._unproven.get(entity, ()), key=lambda f: (f.order, f.evidence_id)))


def _timeline(rows: list[Fact]) -> tuple[list[int], list[_Step]]:
    """逐个可见时刻的结论。同一业务版本出现不同内容即为冲突，直到出现更新的版本。"""
    times, steps, best, conflict = [], [], None, False
    for f in rows:
        if best is None or f.order > best.order:
            best, conflict = f, False
        elif f.order == best.order and f.value != best.value:
            conflict = True
        else:
            continue
        times.append(f.available_at_ns)
        steps.append(_Step(best, conflict))
    return times, steps
