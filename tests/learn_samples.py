"""机器学习接入测试的共用样本。数值全为编造，读取对象只实现数据入口的协议。"""

import importlib.util
import os
from dataclasses import dataclass

import pytest

from kqr.data.types import Axis, FeatureSet, FeatureSpec, Sample, Sequence, SequenceSpec, Slice, Stamp, Step, Value, shard_of

HAVE = {name: importlib.util.find_spec(name) is not None for name in ("numpy", "pyarrow", "torch")}
REQUIRED = os.environ.get("KQR_REQUIRE_ML") == "1"  # 专门的离线任务设为 1：缺依赖即失败，不许静默跳过


def needs(*names: str):
    missing = [n for n in names if not HAVE[n]]
    if missing and REQUIRED:
        raise RuntimeError(f"缺少 {missing}，而本次运行要求机器学习依赖齐全")
    return pytest.mark.skipif(bool(missing), reason=f"未安装可选依赖 {missing}")


S = 10**9
H = 3600 * S
DAY = 24 * H
T0 = 20_000 * DAY
GAP = FeatureSpec("gap", "fixed", "USD", "差", ("index",), places=2)
VENUE = FeatureSpec("venue", "category", "", "场地", ("schedule",))
OPEN = FeatureSpec("open", "bool", "", "是否开市", ("schedule",))
BOOK = SequenceSpec(
    "book", "source", 48 * H, 4, (FeatureSpec("price", "fixed", "USD", "价", ("book",), places=2), FeatureSpec("size", "fixed", "contract", "量", ("book",))),
    axes=(Axis("side", ("bid", "ask")), Axis("level", ("0", "1"))),
)  # fmt: skip
TABLE = FeatureSet("unit", "1", (GAP, VENUE, OPEN))
BOTH = FeatureSet("unit-seq", "1", (GAP, VENUE, OPEN), (BOOK,))


def stamp(at, **kw):
    return Stamp(**dict(evidence_ids=(f"raw:{at}",), tier="V1", available_at_ns=at, received_at_ns=at) | kw)


def step(at, values=(100, 5, None, None, 101, 5, None, None), reason="no_level", seen=None, seq=0):
    return Step(at, tuple(values), tuple(None if v is not None else reason for v in values), stamp(at if seen is None else seen, seq=seq))


def piece(i, *, gap=100, venue="a", opened=True, steps=None, env="synthetic", features=None, **kw):
    """第 i 小时的样本。steps 不给出时只有静态特征。"""
    t = T0 + i * H
    values = tuple(Value(n, v, None if v is not None else "not_yet_available", stamp(t - S) if v is not None else None) for n, v in (("gap", gap), ("venue", venue), ("open", opened)))
    features = features or (TABLE if steps is None else BOTH)
    row = dict(sample=Sample(env, "unit", ("event", f"E{i}"), t, "unit/1"), snapshot_id="snap", feature_version=features.feature_version, group_id=f"g{i}", terms=(), values=values)
    if steps is not None:
        row["sequences"] = (Sequence("book", tuple(steps)) if steps else Sequence("book", (), "not_collected"),)
    out = Slice(**row | kw)
    features.check(out)
    return out


@dataclass(frozen=True)
class Memory:
    """DataAccess 中本模块用到的部分。"""

    use = "training"  # 合成数据

    features: FeatureSet
    rows: tuple[Slice, ...]
    snapshot_id: str = "snap"

    def slices(self, *, start_ns=None, end_ns=None, entities=None, sample_ids=None, columns=None, shard=(0, 1)):
        wanted = None if sample_ids is None else set(sample_ids)
        for r in sorted(self.rows, key=lambda r: (r.sample.decision_time_ns, r.sample.sample_id)):
            if (wanted is None or r.sample.sample_id in wanted) and shard_of(r.sample.sample_id, shard[1]) == shard[0]:
                yield r


def ids(rows):
    return tuple(r.sample.sample_id for r in rows)
