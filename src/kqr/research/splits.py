"""按时间滚动切分。以组为单位分配，整组只进一个集合，每个被排除的样本都有原因。

模型在训练段结束时拟合，所以训练样本的全部标签须在那一刻之前已知；这同时清除了与后续时段重叠的标签。
组的位置由组内最早的决策时刻决定。
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from kqr.models.interface import TrainingExample
from kqr.research.experiment import SplitPlan


@dataclass(frozen=True)
class Window:
    start_ns: int
    end_ns: int

    def __contains__(self, t: int) -> bool:
        return self.start_ns <= t < self.end_ns


@dataclass(frozen=True)
class Fold:
    index: int
    train: Window
    validation: Window
    test: Window

    @property
    def fit_time_ns(self) -> int:
        return self.train.end_ns


@dataclass(frozen=True)
class Assignment:
    fold: Fold
    train: tuple[TrainingExample, ...]
    validation: tuple[TrainingExample, ...]
    test: tuple[TrainingExample, ...]
    excluded: Mapping[str, int]  # 原因 → 样本数，与三个集合合计等于输入样本数


@dataclass(frozen=True)
class _Group:
    first_ns: int
    known_ns: int | None


def folds(plan: SplitPlan) -> tuple[Fold, ...]:
    out = []
    while True:
        i = len(out)
        train_end = plan.start_ns + plan.train_ns + i * plan.step_ns
        validation = Window(train_end + plan.embargo_ns, train_end + plan.embargo_ns + plan.validation_ns)
        test = Window(validation.end_ns + plan.embargo_ns, validation.end_ns + plan.embargo_ns + plan.test_ns)
        if test.end_ns > plan.end_ns:
            return tuple(out)
        start = plan.start_ns if plan.expanding else train_end - plan.train_ns
        out.append(Fold(i, Window(start, train_end), validation, test))


def _groups(plan: SplitPlan, examples: Sequence[TrainingExample], exploratory: bool) -> dict[str, _Group]:
    members: dict[str, list[TrainingExample]] = {}
    owner: dict[tuple[str, str], str] = {}
    for e in examples:
        event = (e.request.environment, e.request.event_ticker)
        if owner.setdefault(event, e.group_id) != e.group_id:
            raise ValueError(f"{event[1]} 出现在两个分组中")
        members.setdefault(e.group_id, []).append(e)
    if plan.group_rule == "event" and len(owner) != len(members):
        raise ValueError("按事件分组时，一个分组只能含一个事件")
    out = {}
    for g, rows in members.items():
        known = [e.known_at_ns(exploratory=exploratory) for e in rows]
        out[g] = _Group(min(e.request.decision_time_ns for e in rows), None if None in known else max(known))
    return out


def _place(plan: SplitPlan, fold: Fold, g: _Group) -> str:
    if g.known_ns is None:
        return "unproven_label"
    if g.first_ns in Window(plan.blind_start_ns, plan.blind_end_ns):
        return "blind"
    if g.first_ns < plan.blind_start_ns < g.known_ns:
        return "reaches_blind"
    for name in ("train", "validation"):
        window = getattr(fold, name)
        if g.first_ns in window:
            return name if g.known_ns <= window.end_ns else "label_unknown_at_cutoff"
    return "test" if g.first_ns in fold.test else "outside_fold"


def assign(plan: SplitPlan, examples: Sequence[TrainingExample], *, exploratory: bool = False) -> tuple[Assignment, ...]:
    """标签没有时间证据的样本默认全部排除；exploratory 为真时按假定时刻使用，结果只供探索。"""
    groups = _groups(plan, examples, exploratory)
    out = []
    for fold in folds(plan):
        places = {g: _place(plan, fold, x) for g, x in groups.items()}
        sets = {name: tuple(e for e in examples if places[e.group_id] == name) for name in ("train", "validation", "test")}
        out.append(Assignment(fold, **sets, excluded=Counter(p for e in examples if (p := places[e.group_id]) not in sets)))
    return tuple(out)


def blind_groups(plan: SplitPlan, examples: Sequence[TrainingExample]) -> frozenset[str]:
    """盲测段包含哪些分组。只返回标识；样本本身只应在登记库开封之后读取。"""
    window = Window(plan.blind_start_ns, plan.blind_end_ns)
    return frozenset(g for g, x in _groups(plan, examples, True).items() if x.first_ns in window)
