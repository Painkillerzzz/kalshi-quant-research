"""决策切片里的序列到定长数组，框架无关。

形状为 [样本, 时间, *轴, 通道]，有效步在前、填充在后。窗口由数据入口逐样本取定，这里只会从末端截短，不跨样本拼接。
填充、真实零与各种缺失由 code 区分，模型须同时使用 observed 或 code，不能只看 x。
"""

import math
from collections.abc import Collection, Iterable, Iterator, Mapping
from collections.abc import Sequence as Rows
from dataclasses import asdict, dataclass, field
from fractions import Fraction

import numpy as np

from kqr.core.canonical import digest
from kqr.core.strict import strict
from kqr.data.types import MISSING, DataAccess, FeatureSet, Sequence, Slice
from kqr.learn.tabular import TabularBatch, TabularPrep
from kqr.learn.training import Permit, Scope, Source, for_training, only, plain, roster

CODES = ("padding", "observed", *MISSING)  # code 数组的取值


@dataclass(frozen=True)
@strict
class Take:
    """先取最近的步，再从最近一步起每隔 stride 取一步。"""

    steps: int
    stride: int = 1

    def __post_init__(self):
        if min(self.steps, self.stride) < 1:
            raise ValueError("步数与步长须为正")


@dataclass(frozen=True)
class Steps:
    x: np.ndarray  # float32。数值已换算并标准化，类别为编号（0 为未知），布尔为 0 或 1；未观测的格子为零
    observed: np.ndarray
    code: np.ndarray  # uint8，见 CODES
    length: np.ndarray  # [样本]
    offset_ns: np.ndarray  # [样本, 时间]，步的时刻减决策时刻，预报与赛程可以为正
    age_ns: np.ndarray  # [样本, 时间]，决策时刻减可见时刻；填充或没有证据为 -1


@dataclass(frozen=True)
class ModelBatch:
    """推理与训练共用，不含目标。"""

    ids: tuple[str, ...]
    groups: tuple[str, ...]
    static: TabularBatch
    series: Mapping[str, Steps]


@dataclass(frozen=True)
@strict
class ChannelFit:
    name: str
    dtype: str
    places: int
    mean: float = 0.0
    std: float = 1.0
    vocabulary: tuple[str, ...] = ()


@dataclass(frozen=True)
class SeriesPrep:
    feature_version: str
    scope_sha256: str
    snapshot_id: str  # 拟合所用的快照。推理可用于别的快照
    samples_sha256: str  # 实际拟合的样本名单
    shapes: Mapping[str, tuple[int, ...]]
    max_steps: Mapping[str, int]
    channels: Mapping[str, tuple[ChannelFit, ...]]
    take: Mapping[str, Take] = field(default_factory=dict)
    trim: bool = False  # 为真时时间轴只留到本批最长的一条，省内存；输出只在尾部填充上不同

    @classmethod
    def fit(cls, features: FeatureSet, slices: Iterable[Slice], scope: Scope, *, take: Mapping[str, Take] | None = None, trim: bool = False) -> "SeriesPrep":
        """均值与标准差取自训练段中实际观测到的格子。相邻样本的窗口重叠，重叠部分按出现次数计。"""
        take = dict(take or {})
        if unknown := take.keys() - {q.name for q in features.sequences}:
            raise ValueError(f"未登记的序列: {sorted(unknown)}")
        if bare := [f"{q.name}.{c.name}" for q in features.sequences for c in q.channels if c.dtype == "category" and not c.categories]:
            raise ValueError(f"序列里的类别须有冻结的词表: {bare}")
        sums = {q.name: [[0, 0, 0] for _ in q.channels] for q in features.sequences}  # 个数、和、平方和，精确累计，与次序和分批无关
        snapshots, ids = set(), []
        for s in slices:
            scope.require(s)
            ids.append(s.sample.sample_id)
            snapshots.add(s.snapshot_id)
            found = _sequences(s, features.feature_version, sums)
            for spec in features.sequences:
                flat = [step.values for step in _pick(found[spec.name], take.get(spec.name))]
                for k, (c, total) in enumerate(zip(spec.channels, sums[spec.name], strict=True)):
                    if c.dtype not in ("fixed", "float"):
                        continue
                    exact = [v if type(v) is int else Fraction(v) for values in flat for v in values[k :: len(spec.channels)] if v is not None]
                    total[0] += len(exact)
                    total[1] += sum(exact)
                    total[2] += sum(v * v for v in exact)
        if not snapshots:
            raise ValueError("训练段为空")
        channels = {q.name: tuple(ChannelFit(c.name, c.dtype, c.places, *_moments(*t, c.places), c.categories) for c, t in zip(q.channels, sums[q.name], strict=True)) for q in features.sequences}
        return cls(features.feature_version, scope.digest(), only("快照", snapshots), roster(ids), {q.name: q.shape for q in features.sequences}, {q.name: q.max_steps for q in features.sequences}, channels, take, trim)

    def transform(self, slices: Rows[Slice]) -> dict[str, Steps]:
        found = [_sequences(s, self.feature_version, self.shapes) for s in slices]
        at = [s.sample.decision_time_ns for s in slices]
        return {name: self._one(name, [f[name] for f in found], at) for name in self.shapes}

    def _one(self, name: str, rows: list[Sequence], at: list[int]) -> Steps:
        take, shape, channels = self.take.get(name), self.shapes[name], self.channels[name]
        picked = [_pick(q, take) for q in rows]
        length = np.array([len(p) for p in picked], np.int64)
        size = (len(rows), self.width(name, length))
        x, code = np.zeros((*size, math.prod(shape)), np.float64), np.zeros((*size, math.prod(shape)), np.uint8)
        offset, age = np.zeros(size, np.int64), np.full(size, -1, np.int64)
        for i, steps in enumerate(picked):
            for t, s in enumerate(steps):
                x[i, t] = [0 if v is None else _value(channels[k % len(channels)], v) for k, v in enumerate(s.values)]
                code[i, t] = [1 if r is None else _CODE[r] for r in s.reasons]
                offset[i, t] = s.at_ns - at[i]
                if s.stamp is not None:
                    age[i, t] = at[i] - s.stamp.visible_at_ns
        return self.standardized(name, x.reshape(*size, *shape), code.reshape(*size, *shape), length, offset, age)

    def width(self, name: str, length: np.ndarray) -> int:
        """时间轴的长度。length 为各样本截短后的步数。"""
        if self.trim:
            return max(1, int(length.max(initial=0)))
        return min(self.take[name].steps, self.max_steps[name]) if name in self.take else self.max_steps[name]

    def standardized(self, name: str, x: np.ndarray, code: np.ndarray, length: np.ndarray, offset: np.ndarray, age: np.ndarray) -> Steps:
        channels, observed = self.channels[name], code == 1
        x = np.where(observed, (x - [c.mean for c in channels]) / [c.std for c in channels], 0).astype(np.float32)
        return Steps(x, observed, code, length, offset, age)

    def to_json(self) -> dict:
        return {
            "feature_version": self.feature_version, "scope_sha256": self.scope_sha256, "snapshot_id": self.snapshot_id, "samples_sha256": self.samples_sha256, "codes": list(CODES), "trim": self.trim, "shapes": {k: list(v) for k, v in self.shapes.items()},
            "max_steps": dict(self.max_steps), "channels": {k: [asdict(c) for c in v] for k, v in self.channels.items()}, "take": {k: asdict(v) for k, v in self.take.items()},
        }  # fmt: skip

    @classmethod
    def from_json(cls, row: Mapping) -> "SeriesPrep":
        if tuple(row["codes"]) != CODES:
            raise ValueError("缺失原因编号已改变，旧模型不能使用")
        channels = {k: tuple(ChannelFit(**c | {"vocabulary": tuple(c["vocabulary"])}) for c in v) for k, v in row["channels"].items()}
        return cls(row["feature_version"], row["scope_sha256"], row["snapshot_id"], row["samples_sha256"], {k: tuple(v) for k, v in row["shapes"].items()}, dict(row["max_steps"]), channels, {k: Take(**v) for k, v in row["take"].items()}, row["trim"])

    def digest(self) -> str:
        return digest(plain(self.to_json()))


_CODE = {name: i for i, name in enumerate(CODES)}


def _pick(q: Sequence, take: Take | None):
    return q.steps if take is None else q.steps[::-1][:: take.stride][: take.steps][::-1]


def _value(c: ChannelFit, v) -> float:
    if c.dtype == "category":
        return c.vocabulary.index(v) + 1 if v in c.vocabulary else 0
    return v / 10**c.places


def _moments(n: int, total, squares, places: int) -> tuple[float, float]:
    """先精确相减再开方，没有大数相消的误差。"""
    if not n:
        return 0.0, 1.0
    return float(Fraction(total) / n / 10**places), math.sqrt(Fraction(n * squares - total * total) / n**2 / 10 ** (2 * places)) or 1.0


def _sequences(s: Slice, feature_version: str, names: Iterable[str]) -> dict[str, Sequence]:
    if s.feature_version != feature_version:
        raise ValueError(f"特征版本 {s.feature_version} 与 {feature_version} 不符")
    by_name = {q.name: q for q in s.sequences}
    if missing := [n for n in names if n not in by_name]:
        raise ValueError(f"切片缺少序列 {missing}")
    return {n: by_name[n] for n in names}


@dataclass(frozen=True)
class Collator:
    """批量与逐时点共用：一个样本就是长度为一的一批。"""

    static: TabularPrep
    series: SeriesPrep

    def fitted_on(self, source: Source) -> None:
        """训练前核对。推理不必，留出样本本来就用本轮的预处理器处理。"""
        source.require({"表格预处理器": self.static, "序列预处理器": self.series})

    def __call__(self, slices: Rows[Slice]) -> ModelBatch:
        x = self.static.transform(slices)
        return ModelBatch(x.ids, x.groups, x, self.series.transform(slices))


def stream(
    access: DataAccess, *, sample_ids: Collection[str] | None = None, batch_size: int = 256, shard: tuple[int, int] = (0, 1), shuffle: tuple[int, Scope] | None = None, buffer: int = 4096,
) -> Iterator[list[Slice]]:  # fmt: skip
    """流式成批。shuffle 为（种子, 训练段），在 buffer 个样本的缓冲内打乱，只许用于训练段，且须以训练用途打开。每批交出前核对现行许可。"""
    if shuffle and (sample_ids is None or set(sample_ids) - shuffle[1].ids):
        raise ValueError("只有训练段内部可以打乱")
    if shuffle:
        for_training(access)
    permit = Permit(access)
    rows = permit.reading(access.slices(sample_ids=sample_ids, shard=shard))
    if shuffle:
        rows = _shuffled(rows, np.random.default_rng([shuffle[0], *shard]), buffer)
    batch = []
    for r in rows:
        batch.append(r)
        if len(batch) == batch_size:
            permit(batch)
            yield batch
            batch = []
    if batch:
        permit(batch)
        yield batch


def _shuffled(rows: Iterable[Slice], rng, buffer: int) -> Iterator[Slice]:
    held = []
    for r in rows:
        held.append(r)
        if len(held) >= buffer:
            k = int(rng.integers(len(held)))
            held[k], held[-1] = held[-1], held[k]
            yield held.pop()
    for k in rng.permutation(len(held)).tolist():
        yield held[k]
