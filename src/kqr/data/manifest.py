"""数据清单：一份快照由什么构成，各来源准许怎样使用、实际有多少。没有回执的一律为空，即未知。"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from kqr.core.canonical import digest
from kqr.core.strict import strict

USES = ("collect", "store", "local_use", "training", "external_transfer", "redistribution")
STATES = ("allowed", "denied", "unknown")


@dataclass(frozen=True)
@strict
class License:
    """各项用途分别核实，互不推出：准许本地研究不等于准许训练或发往外部模型。未知按不准许处理。"""

    collect: str = "unknown"
    store: str = "unknown"
    local_use: str = "unknown"
    training: str = "unknown"
    external_transfer: str = "unknown"
    redistribution: str = "unknown"
    basis: str = ""  # 许可依据：条款链接或负责人的确认

    def __post_init__(self):
        states = [getattr(self, u) for u in USES]
        if any(s not in STATES for s in states):
            raise ValueError("许可状态未知")
        if "allowed" in states and not self.basis.strip():
            raise ValueError("准许须写明依据")

    def allows(self, use: str) -> bool:
        if use not in USES:
            raise ValueError(f"没有这种用途: {use}")
        return getattr(self, use) == "allowed"


Registry = Callable[[], Mapping[str, License]]  # 每次调用都取现行的许可登记


def read_registry(path: Path) -> dict[str, License]:
    """从 JSON 文件读取登记：来源到各用途状态与依据。同一来源或用途写了两次即报错，不取其一。"""

    def once(pairs):
        if len(out := dict(pairs)) != len(pairs):
            raise ValueError(f"许可登记里有重复的键: {path}")
        return out

    return {k: License(**v) for k, v in json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=once).items()}


def registry(licenses: Registry | None) -> Registry | None:
    if licenses is not None and not callable(licenses):
        raise TypeError("licenses 须为返回现行登记的函数，直接给一份登记看不到其后的撤回")
    return licenses


def keeping(environments: Iterable[str], sources: Iterable[str], licenses: Registry | None) -> Callable[[], None]:
    """写盘用的许可核对：各来源须既准许本地使用又准许留存。"""
    return permission(environments, sources, ("local_use", "store"), licenses)


def permission(environments: Iterable[str], sources: Iterable[str], uses: Iterable[str], licenses: Registry | None) -> Callable[[], None]:
    """许可核对：每次调用都按现行登记，要求各来源准许全部所列用途，否则报 PermissionError。

    登记里没有的来源按未知处理。只有合成数据可以不给登记，此时不核对。
    """
    uses, sources = tuple(uses), sorted(set(sources))
    if not uses or set(uses) - set(USES):
        raise ValueError(f"用途须为其中至少一种 {USES}: {uses}")
    if registry(licenses) is None:
        if set(environments) - {"synthetic"}:
            raise ValueError("读写非合成数据须给出现行许可登记 licenses")
        return lambda: None

    def check() -> None:
        now = licenses()
        if bad := {s: no for s in sources if (no := [u for u in uses if not now.get(s, License()).allows(u)])}:
            raise PermissionError(f"来源不准许这些用途: {bad}")

    return check


@dataclass(frozen=True)
@strict
class Coverage:
    """来源的实际情况。五个阶段分开，互不推出。"""

    deployed: bool | None = None  # 录制已部署
    collected: bool | None = None  # 已采到
    rebuildable: bool | None = None  # 可由原始记录重建
    predictable: bool | None = None  # 有可见时间证据，可作预测输入
    executable: bool | None = None  # 有深度证据，可供成交模拟
    earliest_ns: int | None = None  # 最早与最晚的可用时刻
    latest_ns: int | None = None
    days: int | None = None  # 独立的 UTC 日数
    records: int | None = None
    expected: int | None = None
    delay_ms: tuple[tuple[str, int], ...] = ()  # (分位水平, 来源时刻到收到的毫秒数)
    gaps: tuple[tuple[str, int], ...] = ()  # (原因, 缺的条数或毫秒数)
    note: str = ""

    def __post_init__(self):
        if any(x is not None and x < 0 for x in (self.days, self.records, self.expected)):
            raise ValueError("数量不能为负")
        if self.earliest_ns is not None and self.latest_ns is not None and self.latest_ns < self.earliest_ns:
            raise ValueError("最晚时刻早于最早时刻")

    @property
    def absent(self) -> bool:
        """写明一条也没有采到。没有说明的不算。"""
        return self.collected is False and not self.records

    @property
    def missing(self) -> int | None:
        return None if self.expected is None or self.records is None else max(0, self.expected - self.records)

    @property
    def surplus(self) -> int | None:
        """多于应有的条数，与缺失分开报告。"""
        return None if self.expected is None or self.records is None else max(0, self.records - self.expected)


@dataclass(frozen=True)
@strict
class Source:
    name: str  # 特征清单的 source 引用它
    license: License
    coverage: Coverage
    series: tuple[str, ...] = ()  # 适用的系列

    def __post_init__(self):
        if not self.name.strip():
            raise ValueError("来源缺少名称")


@dataclass(frozen=True)
@strict
class Manifest:
    environment: str
    commit: str  # 生成代码的完整提交
    start_ns: int
    end_ns: int
    sources: tuple[Source, ...]
    inputs: tuple[tuple[str, str], ...]  # (输入名称, SHA-256)
    cutoff_ns: int  # 输入的截止时刻，此后收到的内容不在快照内
    versions: Mapping[str, str]  # 日历、规则模板、样本定义等各自的版本
    feature_version: str
    seed: int
    config: Mapping[str, str] = field(default_factory=dict)
    split: str | None = None  # 切分登记的摘要
    terms_sources: tuple[str, ...] = ("contract",)  # 合约条款的来源，读取时与各列的来源一样核对许可
    universe_sources: tuple[str, ...] = ()  # 样本全集实际由哪些来源得出：入选与放弃、分组、市场名单都算。写出非合成数据时必填

    def __post_init__(self):
        object.__setattr__(self, "versions", MappingProxyType(dict(self.versions)))
        object.__setattr__(self, "config", MappingProxyType(dict(self.config)))
        if not (self.environment and self.commit and self.feature_version and self.inputs) or self.end_ns <= self.start_ns:
            raise ValueError("清单不完整")
        if not self.terms_sources:
            raise ValueError("须写明合约条款的来源")
        if any(len({x[0] for x in rows}) != len(rows) for rows in (self.inputs, [(s.name,) for s in self.sources])):
            raise ValueError("输入或来源重名")

    @property
    def snapshot_id(self) -> str:
        """由代码、输入与口径决定。许可与覆盖统计是对数据的说明，更正它们不产生新快照。"""
        return digest({
            "environment": self.environment, "commit": self.commit, "range": [self.start_ns, self.end_ns], "inputs": [list(x) for x in sorted(self.inputs)],
            "cutoff": self.cutoff_ns, "versions": dict(self.versions), "features": self.feature_version, "seed": self.seed, "config": dict(self.config), "split": self.split,
        })  # fmt: skip

    def storing(self, used: Iterable[str]) -> set[str]:
        """写出时须准许的来源：各列、条款与全集用到的，加上清单列出而没有写明未采到的。used 为各列所用。"""
        return {*used, *self.terms_sources, *self.universe_sources, *(s.name for s in self.sources if not s.coverage.absent)}

    def accounted(self, used: Iterable[str], expected: Iterable[str]) -> None:
        """非合成数据的来源须交代清楚：全集写明出自哪些来源，凡有一处提到的来源清单都列出。expected 为各样本的预期来源。"""
        if self.environment == "synthetic":
            return
        if not self.universe_sources:
            raise ValueError("非合成数据须在清单的 universe_sources 写明样本全集出自哪些来源")
        if lost := {*used, *expected, *self.terms_sources, *self.universe_sources} - {s.name for s in self.sources}:
            raise ValueError(f"清单没有列出这些来源，说不清是否用过: {sorted(lost)}")

    def source(self, name: str) -> Source:
        return next(s for s in self.sources if s.name == name)
