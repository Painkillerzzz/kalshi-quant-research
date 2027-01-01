"""一轮训练可以用什么。切分由 kqr.research.splits.allocate 决定，这里只负责不越界。"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from kqr.core.canonical import digest
from kqr.data.types import Slice


@dataclass(frozen=True)
class Scope:
    """拟合隔离：预处理器、权重与校准只接受训练段的样本，混入别的即报错，不静默剔除。"""

    fold: int
    cutoff_ns: int
    ids: frozenset[str]

    @classmethod
    def of(cls, allocation) -> "Scope":
        return cls(allocation.fold.index, allocation.fold.fit_time_ns, frozenset(allocation.ids("train")))

    def require(self, s: Slice) -> None:
        if s.sample.sample_id not in self.ids or s.sample.decision_time_ns >= self.cutoff_ns:
            raise ValueError(f"拟合只能用训练段，混入 {s.sample.entity} 在 {s.sample.decision_time_ns} 的样本")

    def digest(self) -> str:
        return digest([self.fold, self.cutoff_ns, sorted(self.ids)])


def for_training(access) -> None:
    """训练只收以训练用途打开的数据。仅准许本地研究的来源，以训练用途打开时由数据入口拒绝。"""
    if (use := getattr(access, "use", None)) != "training":
        raise PermissionError(f"训练须以训练用途打开数据集（use=\"training\"），现为 {use}")


@dataclass(frozen=True)
class Source:
    """训练用的是哪份数据：训练名单、快照与特征版本。样本键不含快照，名单相同不等于数据相同，修订过的样本键不变。"""

    scope_sha256: str | None
    snapshot_id: str | None
    feature_version: str | None

    @classmethod
    def of(cls, row) -> "Source":
        """取自预处理器、目标或其 to_json；没有记录的为空，核对时即不符。"""
        get = row.get if isinstance(row, Mapping) else lambda k: getattr(row, k, None)
        return cls(*(get(k) for k in ("scope_sha256", "snapshot_id", "feature_version")))

    def require(self, parts: Mapping[str, object]) -> None:
        """预处理器、目标与模型须出自同一份训练数据，否则别的轮次或修订后的均值、填充值与词表会混进来。"""
        bad = []
        for name, part in parts.items():
            have = Source.of(part)
            bad += [f"{name}的{what}" for what, a, b in (("训练范围", have.scope_sha256, self.scope_sha256), ("快照", have.snapshot_id, self.snapshot_id), ("特征版本", have.feature_version, self.feature_version)) if a is None or a != b]
        if bad:
            raise ValueError(f"{'、'.join(bad)}与本轮训练所用的不符，或没有记录。训练范围、快照与特征版本须全部相同")


def only(what: str, found: Iterable[str]) -> str:
    """拟合与目标只能取自一份数据。"""
    if len(found := set(found)) != 1:
        raise ValueError(f"{what}须恰有一种，现有 {sorted(found)}")
    return found.pop()


def still_allowed(access) -> None:
    """缓冲里的样本交出之前再核对一次现行许可。没有许可登记的内存数据不核对。"""
    if ask := getattr(access, "allowed", None):
        if gone := {x.name for x in (*access.features.features, *access.features.sequences)} - ask():
            raise PermissionError(f"来源现已不准许用于 {access.use}: {sorted(gone)}")


@dataclass(frozen=True)
class Split:
    """一轮冻结的切分：训练名单、留出的样本与各自的分组。二级模型据此核对折外预测。"""

    scope: Scope
    held: frozenset[str]
    groups: Mapping[str, str]  # 样本 → 分组，须含训练与留出的全部样本

    def __post_init__(self):
        if missing := (self.scope.ids | self.held) - self.groups.keys():
            raise ValueError(f"{len(missing)} 个样本没有分组")
        if self.scope.ids & self.held or {self.groups[i] for i in self.scope.ids} & {self.groups[i] for i in self.held}:
            raise ValueError("训练段与留出段有相同的样本或分组")

    @classmethod
    def of(cls, allocation, groups: Mapping[str, str], part: str = "test") -> "Split":
        return cls(Scope.of(allocation), frozenset(allocation.ids(part)), groups)


def plain(row):
    """浮点写成最短往返文本，才能按统一规则求摘要。"""
    if isinstance(row, Mapping):
        return {k: plain(x) for k, x in row.items()}
    if isinstance(row, (list, tuple)):
        return [plain(x) for x in row]
    return repr(row) if isinstance(row, float) else row


@dataclass(frozen=True)
class Targets:
    """训练目标，按样本键排序。取值为状态序号或数值；没有目标的训练样本另列，不当作零。"""

    ids: tuple[str, ...]
    y: np.ndarray
    weight: np.ndarray
    without_target: tuple[str, ...]
    digest: str
    scope_sha256: str
    snapshot_id: str
    feature_version: str

    @classmethod
    def of(cls, scope: Scope, values: Mapping[str, int | float], slices: Iterable[Slice]) -> "Targets":
        """values 由调用方以拟合截止为界从标签库取得。同组样本合计一份权重。"""
        if outside := values.keys() - scope.ids:
            raise ValueError(f"目标只能来自训练段，混入 {len(outside)} 个")
        rows = [s for s in slices if s.sample.sample_id in scope.ids]
        groups = {s.sample.sample_id: s.group_id for s in rows}
        if unknown := values.keys() - groups.keys():
            raise ValueError(f"{len(unknown)} 个目标没有对应的样本")
        ids = tuple(sorted(values))
        y = np.array([values[i] for i in ids])
        return cls(ids, y, group_weights([groups[i] for i in ids]), tuple(sorted(groups.keys() - values.keys())), digest(plain([[i, values[i]] for i in ids])), scope.digest(), only("快照", (s.snapshot_id for s in rows)), only("特征版本", (s.feature_version for s in rows)))

    def lookup(self) -> dict[str, tuple[int | float, float]]:
        return {i: (y, w) for i, y, w in zip(self.ids, self.y.tolist(), self.weight.tolist(), strict=True)}


def group_weights(groups) -> np.ndarray:
    """同一组的多次决策合计算一份，不当作多份独立样本。"""
    _, at, n = np.unique(np.array(groups, dtype=str), return_inverse=True, return_counts=True)
    return 1.0 / n[at]
