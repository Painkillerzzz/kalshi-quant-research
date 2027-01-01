"""一轮训练可以用什么。切分由 kqr.research.splits.allocate 决定，这里只负责不越界。"""

import sys
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass

import numpy as np

from kqr.core.canonical import digest
from kqr.data.types import Slice
from kqr.learn.fixed import fixed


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


def roster(ids: Iterable[str]) -> str:
    """样本键名单的摘要，与次序无关。同一样本出现两次会改变统计权重，直接拒绝。"""
    n = Counter(ids)
    if again := [i for i, k in n.items() if k > 1]:
        raise ValueError(f"{len(again)} 个样本重复，例如 {min(again)} 出现 {n[min(again)]} 次")
    return digest(sorted(n))


def counted(groups: Mapping[str, Iterable[str]]) -> dict:
    """各原因的样本数与名单摘要，写进模型的取样记录。"""
    return {why: {"count": len(ids), "sha256": roster(ids)} for why, ids in sorted(groups.items())}


class Tally:
    """登记训练实际用了哪些样本、各用几次。在收批次的一端计数，因此也能查出读取进程或分片重叠。

    每一遍都须恰好给出名单内的全部样本各一次；要调权重用样本权重，不用重复样本。有意不用的样本先以 skip 写明原因。
    """

    def __init__(self, given: Mapping[str, tuple[int | float, float]], permit: Callable[[], None] = lambda: None):
        """given 为样本到目标与权重，取自 Targets.lookup()。批次里的目标与权重也与它核对。permit 在每批交出之前调用，不再准许时报错。"""
        self._permit = permit
        self._given, self._ids, self._skipped = dict(given), frozenset(given), {}
        self._started = self._passes = 0

    def skip(self, ids: Iterable[str], reason: str) -> None:
        ids = set(ids)
        if self._started:
            raise ValueError("训练开始之后不能再改用哪些样本")
        if not reason or ids - self._ids:
            raise ValueError("跳过的样本须写明原因，且不能在名单外或重复登记")
        self._ids -= ids
        self._skipped.setdefault(reason, set()).update(ids)

    def passing(self, batches: Iterable, *, read: Callable[[object], Iterable] = lambda b: (b["sample_id"], b["y"], b["weight"])) -> Iterator:
        """包住一遍训练的全部批次。read 从一个批次取出样本键、目标与权重，默认读 SliceDataset 的批次。"""
        self._started += 1
        seen = set()
        for b in batches:
            ids, *given = read(b)
            now = list(ids)
            if outside := set(now) - self._ids:
                raise ValueError(f"训练批次里有 {len(outside)} 个名单外或已跳过的样本，例如 {min(outside)}")
            if len(now) != len(set(now)) or seen & set(now):
                raise ValueError("同一遍训练里有样本重复")
            for what, k, found in zip(("目标", "权重"), (0, 1), given, strict=True):
                want = np.array([self._given[i][k] for i in now])
                if want.dtype.kind == "f":  # 张量是单精度
                    want, found = want.astype(np.float32), np.asarray(found, np.float32)
                if not np.array_equal(want, np.asarray(found)):
                    raise ValueError(f"训练批次里的{what}与本轮给出的不符")
            seen |= set(now)
            self._permit()
            yield b
        if seen != self._ids:
            raise ValueError(f"这一遍训练缺少 {len(self._ids - seen)} 个样本")
        self._passes += 1

    def whole(self, ids: Iterable[str], y, weight) -> None:
        """一次交给模型的整张表，算一遍。"""
        for _ in self.passing([(ids, y, weight)], read=tuple):
            pass

    def settle(self) -> dict:
        if not self._passes or self._passes != self._started:
            raise ValueError(f"没有完整登记训练所用的样本：开始 {self._started} 遍，完整的 {self._passes} 遍")
        return {"passes": self._passes, "used": len(self._ids), "used_sha256": roster(self._ids), "weights_sha256": digest([[i, repr(self._given[i][1])] for i in sorted(self._ids)]), "skipped": counted(self._skipped)}


def still_allowed(access, rows: Iterable[Slice] | None = None) -> None:
    """样本交给模型之前核对现行许可，rows 为此刻要交出的样本。

    用途与许可须出自同一个可信对象，所以真实样本只收 Dataset 本身：包装器可以丢掉 allowed，也可以自称训练用途却转发按别的用途打开的数据。
    其余对象只许交出合成样本；不给 rows 即看不到环境，一律拒绝。空的 rows 表示要交出的样本此前已核对过环境，且未再改动。
    """
    if not _dataset(access) and (rows is None or any(s.sample.environment != "synthetic" for s in rows)):
        raise PermissionError("非合成样本只收 Dataset 本身，不收转发它的包装器：用途与现行许可须出自同一个对象")
    if ask := getattr(access, "allowed", None):
        if gone := {x.name for x in (*access.features.features, *access.features.sequences)} - ask():
            raise PermissionError(f"来源现已不准许用于 {access.use}: {sorted(gone)}")


class Permit:
    """一次读取或一轮训练的许可核对。用途在开始时固定：allowed 只按当下的用途回答，途中改成本地使用，撤回的训练许可就查不出来。"""

    def __init__(self, access):
        self.access, self._use = access, getattr(access, "use", None)

    def same(self) -> None:
        if (now := getattr(self.access, "use", None)) != self._use:
            raise PermissionError(f"数据的用途在途中由 {self._use} 改为 {now}")

    def __call__(self, rows: Iterable[Slice] | None = None) -> None:
        self.same()
        still_allowed(self.access, rows)

    def reading(self, parts: Iterable) -> Iterator:
        """逐份读取。每份在读之前与读到之后都核对用途，所以用途一变就不再读，也不处理刚读到的。许可由数据集在读取时自行核对。"""
        parts = iter(parts)
        while True:
            self.same()
            try:
                part = next(parts)
            except StopIteration:
                return
            self.same()
            yield part


def _dataset(access) -> bool:
    store = sys.modules.get("kqr.data.store")  # 没有装入过就不可能是它的实例；它依赖 pyarrow，不在这里装入
    return store is not None and type(access) is store.Dataset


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
        object.__setattr__(self, "groups", fixed(self.groups))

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

    def __post_init__(self):
        """原地改动即报错，也不能重新打开写入。"""
        for k in ("y", "weight"):
            object.__setattr__(self, k, fixed(getattr(self, k)))

    @classmethod
    def of(cls, scope: Scope, values: Mapping[str, int | float], slices: Iterable[Slice]) -> "Targets":
        """values 由调用方以拟合截止为界从标签库取得。同组样本合计一份权重。"""
        if outside := values.keys() - scope.ids:
            raise ValueError(f"目标只能来自训练段，混入 {len(outside)} 个")
        rows = [s for s in slices if s.sample.sample_id in scope.ids]
        roster(s.sample.sample_id for s in rows)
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
