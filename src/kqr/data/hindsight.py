"""事后才知道的内容：结算标签、数值目标、数据质量认证。与决策切片分表、分目录、分读取对象。

只供切分、训练与评分使用。特征构建、推理、只读工具与策略不得导入本模块。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Protocol

from kqr.core.strict import strict
from kqr.core.visibility import TIERS
from kqr.models.interface import Label

RESULTS = ("yes", "no", "scalar")


class _Known:
    def known_at_ns(self, *, exploratory: bool = False) -> int | None:
        """可知的时刻，不是到期时刻。没有时间证据的为空，只有探索时才给出假定时刻。"""
        return self.assumed_at_ns if self.tier == "V3" and exploratory else self.available_at_ns


def _filled(*texts: str | None) -> bool:
    return all(x is not None and x.strip() for x in texts)


def _check(row) -> None:
    if not row.evidence_ids or not _filled(*row.evidence_ids) or row.tier not in TIERS or row.revision < 0:
        raise ValueError("标签缺少证据、档位或修订号")
    if (row.tier == "V3") != (row.available_at_ns is None) or (row.tier == "V3") != (row.assumed_at_ns is not None):
        raise ValueError("可见档位与时刻不符")


@dataclass(frozen=True)
@strict
class LabelRow(_Known):
    """一个市场的一版结算，主键为 (environment, ticker, revision)。更正是新修订，旧修订保留。"""

    environment: str
    event_ticker: str
    ticker: str
    revision: int
    regime: str  # 结算制度的标识
    result: str | None  # 被撤回、矛盾或无法辨认时为空
    yes_value_e4: int | None  # YES 每张所得，万分之一美元
    final_value_raw: str | None
    settled_at_ns: int | None  # 市场结算时刻，不能证明账户已到账
    evidence_ids: tuple[str, ...]
    tier: str
    available_at_ns: int | None
    assumed_at_ns: int | None = None  # 仅 V3
    reason: str | None = None  # 结果为空或异常支付的原因

    def __post_init__(self):
        _check(self)
        if not _filled(self.environment, self.event_ticker, self.ticker, self.regime):
            raise ValueError("标签标识不完整")
        if (self.result is None) != (self.yes_value_e4 is None) or self.result is None and not _filled(self.reason):
            raise ValueError("没有结果时须写明原因，且不得写支付")
        if self.result is not None and (self.result not in RESULTS or self.yes_value_e4 != {"yes": 10_000, "no": 0}.get(self.result, self.yes_value_e4) or not 0 <= self.yes_value_e4 <= 10_000):
            raise ValueError("结果与支付不符")

    def label(self) -> Label:
        """转为评分所用的标签。没有结果的不能转。"""
        if self.result is None:
            raise ValueError(f"{self.ticker} 没有可用结果: {self.reason}")
        return Label(self.ticker, self.result, self.evidence_ids[0], self.tier, self.available_at_ns, self.assumed_at_ns)


@dataclass(frozen=True)
@strict
class TargetRow(_Known):
    """一个数值目标的一版取值，例如站日最高温。没有数值真值的不写行，不以分桶结果倒推。"""

    environment: str
    entity: tuple[str, ...]  # 与样本的 entity 相同
    name: str
    revision: int
    value_raw: str
    unit: str
    evidence_ids: tuple[str, ...]
    tier: str
    available_at_ns: int | None
    assumed_at_ns: int | None = None  # 仅 V3

    def __post_init__(self):
        _check(self)
        if not self.entity or not _filled(self.environment, *self.entity, self.name, self.value_raw, self.unit):
            raise ValueError("数值目标不完整")


AUDITS = ("valid", "gap", "unproven")


@dataclass(frozen=True)
@strict
class AuditRow:
    """事后对一个样本所用来源的质量认证，主键为 (sample_id, snapshot_id, source)。只供评估分层与报告。"""

    sample_id: str
    snapshot_id: str
    source: str
    state: str
    cause: str | None
    method: str  # 认证口径与代码版本

    def __post_init__(self):
        if not _filled(self.sample_id, self.snapshot_id, self.source, self.method) or self.state not in AUDITS or (self.state == "valid") != (self.cause is None) or self.cause is not None and not _filled(self.cause):
            raise ValueError("质量认证不完整，或原因与状态不符")


class LabelVault(Protocol):
    """标签的读取入口。调用方先切分，再凭样本键来取；不提供遍历，也不返回没有点名的样本。"""

    def known_at(self, sample_ids: Iterable[str], *, exploratory: bool = False) -> Mapping[str, int | None]:
        """各样本最后一个标签首次可知的时刻，不含标签内容，供切分使用。尚未结算或没有时间证据的为空。"""
        ...

    def labels(self, sample_ids: Iterable[str], known_by_ns: int, *, exploratory: bool = False) -> Mapping[str, tuple[LabelRow, ...]]:
        """各样本每个市场在 known_by_ns 时已知的最新修订。训练传拟合截止，评分传评估终点。尚不可知的市场不列出。"""
        ...

    def targets(self, sample_ids: Iterable[str], name: str, known_by_ns: int, *, exploratory: bool = False) -> Mapping[str, TargetRow]: ...
