"""事后才知道的内容：结算标签、数值目标、数据质量认证。与决策切片分表、分目录、分读取对象。

只供切分、训练与评分使用。特征构建、推理、只读工具与策略不得导入本模块。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import groupby, pairwise
from typing import Protocol

from kqr.core.strict import strict
from kqr.core.visibility import TIERS
from kqr.models.interface import Label

RESULTS = ("yes", "no", "scalar")


NS = 10**9


class _Known:
    _fixed: tuple[str, ...]  # 同一修订内不得改变的字段
    _filled: tuple[str, ...] = ()  # 同一修订内可由空补齐的字段，补上后不得改变或清空

    @property
    def order(self) -> tuple[int, int]:
        """同一对象各版的先后：先比修订，再比同一修订内的第几次观测。"""
        return self.revision, self.observation

    def known_at_ns(self, *, exploratory: bool = False) -> int | None:
        """可知的时刻，不是到期时刻。没有时间证据的为空，只有探索时才给出假定时刻。"""
        return self.assumed_at_ns if self.tier == "V3" and exploratory else self.available_at_ns


def _filled(*texts: str | None) -> bool:
    return all(x is not None and x.strip() for x in texts)


def _check(row) -> None:
    if not row.evidence_ids or not _filled(*row.evidence_ids) or row.tier not in TIERS or row.revision < 0 or row.observation < 0:
        raise ValueError("标签缺少证据、档位或修订号")
    if (row.tier == "V3") != (row.available_at_ns is None) or (row.tier == "V3") != (row.assumed_at_ns is not None):
        raise ValueError("可见档位与时刻不符")


@dataclass(frozen=True)
@strict
class LabelRow(_Known):
    """一个市场在一次观测后的已知结算，主键为 (environment, ticker, revision, observation)。

    结果或已有字段被更正、撤回，是新修订。结果不变、只补齐空着的字段，或把标明只到秒的结算时刻补足到同一秒之内，是同一修订的下一次观测。
    每行只写到那次观测为止已知的字段，可知时刻是那次观测的时刻，因此后补的字段不会提前，先知道的结果也不推迟。旧行全部保留。
    """

    environment: str
    event_ticker: str
    ticker: str
    revision: int
    regime: str  # 结算制度的标识
    result: str | None  # 被撤回、矛盾或无法辨认时为空
    yes_value_e4: int | None  # YES 每张所得，万分之一美元
    final_value_raw: str | None
    settled_at_ns: int | None  # 市场结算时刻，不能证明账户已到账
    evidence_ids: tuple[str, ...]  # 第一项为得出结果的那条，其后为归属等佐证；评分与回放核对都以第一项为准
    tier: str
    available_at_ns: int | None
    assumed_at_ns: int | None = None  # 仅 V3
    reason: str | None = None  # 结果为空或异常支付的原因
    observation: int = 0  # 同一修订内按可知先后编号，同一时刻也以此为序
    settled_at_coarse: bool = False  # 来源只给到秒，例如结算帧。由写入方按来源标明，不从数值推断；没有依据的按精确处理

    _fixed = ("event_ticker", "regime", "result", "yes_value_e4")
    _filled = ("final_value_raw", "settled_at_ns", "reason")

    def __post_init__(self):
        _check(self)
        if not _filled(self.environment, self.event_ticker, self.ticker, self.regime):
            raise ValueError("标签标识不完整")
        if (self.result is None) != (self.yes_value_e4 is None) or self.result is None and not _filled(self.reason):
            raise ValueError("没有结果时须写明原因，且不得写支付")
        if self.result is not None and (self.result not in RESULTS or self.yes_value_e4 != {"yes": 10_000, "no": 0}.get(self.result, self.yes_value_e4) or not 0 <= self.yes_value_e4 <= 10_000):
            raise ValueError("结果与支付不符")
        if self.settled_at_coarse and (self.settled_at_ns is None or self.settled_at_ns % NS):
            raise ValueError("只到秒的结算时刻须为整秒")

    @property
    def key(self) -> tuple:
        return self.environment, self.ticker, self.revision, self.observation

    def label(self) -> Label:
        """转为评分所用的标签。没有结果的不能转。"""
        if self.result is None:
            raise ValueError(f"{self.ticker} 没有可用结果: {self.reason}")
        return Label(self.ticker, self.result, self.evidence_ids[0], self.tier, self.available_at_ns, self.assumed_at_ns)


@dataclass(frozen=True)
@strict
class TargetRow(_Known):
    """一个数值目标的一版取值，例如站日最高温，主键为 (environment, entity, name, revision, observation)。

    没有数值真值的不写行，不以分桶结果倒推。已有数值之后被撤回、相互矛盾或不再是数值的，另立修订，value_raw 为空并写明原因；再次恢复也另立修订，与原值相同也不例外。
    """

    environment: str
    entity: tuple[str, ...]  # 与样本的 entity 相同
    name: str
    revision: int
    value_raw: str | None  # 停用时为空
    unit: str
    evidence_ids: tuple[str, ...]
    tier: str
    available_at_ns: int | None
    assumed_at_ns: int | None = None  # 仅 V3
    observation: int = 0  # 同 LabelRow。取值没有可补齐的字段，改变即为新修订
    reason: str | None = None  # 停用的原因，只在取值为空时写

    _fixed = ("value_raw", "unit", "reason")

    def __post_init__(self):
        _check(self)
        if not self.entity or not _filled(self.environment, *self.entity, self.name, self.unit) or not _filled(self.reason if self.value_raw is None else self.value_raw):
            raise ValueError("数值目标不完整")
        if self.value_raw is not None and self.reason is not None:
            raise ValueError("有取值时不写停用原因")

    @property
    def key(self) -> tuple:
        return self.environment, self.entity, self.name, self.revision, self.observation


def _continues(name: str, a, b) -> bool:
    """b 的字段与 a 相同，或补足了它的精度。精度不得倒退。"""
    was, now = getattr(a, name), getattr(b, name)
    if name == "settled_at_ns" and a.settled_at_coarse:
        return now is not None and was // NS == now // NS
    return was == now and not (name == "settled_at_ns" and b.settled_at_coarse)


def _check_revision(rows: list) -> None:
    """同一修订的各次观测。有时间证据的与 V3 各自连续；两者之间只核对内容不相左，不要求照抄对方补上的字段。"""
    for a, b in pairwise(rows):
        if any(getattr(a, f) != getattr(b, f) for f in a._fixed):
            raise ValueError(f"同一修订内改写了已有内容，须另立修订: {b.key}")
    proven, unproven = [r for r in rows if r.tier != "V3"], [r for r in rows if r.tier == "V3"]
    for f in rows[0]._filled:
        for chain in (proven, unproven):
            for a, b in pairwise(chain):
                if getattr(a, f) is not None and not _continues(f, a, b):
                    raise ValueError(f"同一修订内改写或清空了 {f}，须另立修订: {b.key}")
        # 各自连续之后，最后一次给出的即最精确的
        p, u = (next((r for r in reversed(chain) if getattr(r, f) is not None), None) for chain in (proven, unproven))
        if p and u and not (_continues(f, p, u) or _continues(f, u, p)):
            raise ValueError(f"同一修订内 {f} 相左，须另立修订: {rows[-1].key}")
    for chain in (proven, unproven):
        for a, b in pairwise(chain):
            if a.known_at_ns(exploratory=True) > b.known_at_ns(exploratory=True):
                raise ValueError(f"同一修订内，后一次观测的可知时刻更早: {b.key}")


def history[R: (LabelRow, TargetRow)](rows: Iterable[R]) -> tuple[R, ...]:
    """同一市场或同一目标的全部行，按先后排列。重复导入相同内容的只留一份，主键相同而内容不同即报错。

    同一修订只能补齐，不能改写：改了结果、支付或已给出的字段而没有另立修订，按修订号识别更正的一方会漏掉它。
    """
    found: dict[tuple, R] = {}
    for r in rows:
        if found.setdefault(r.key, r) != r:
            raise ValueError(f"主键相同而内容不同: {r.key}")
    out = sorted(found.values(), key=lambda r: r.order)
    if len({r.key[:-2] for r in out}) > 1:
        raise ValueError("不是同一个市场或目标")
    for _, group in groupby(out, key=lambda r: r.revision):
        _check_revision(list(group))
    return tuple(out)


def known_by[R: (LabelRow, TargetRow)](rows: Iterable[R], t_ns: int, *, exploratory: bool = False) -> R | None:
    """截至 t_ns（含）已知的最新一行。撤回后返回撤回的那一行，其结果为空。"""
    seen = [r for r in history(rows) if (at := r.known_at_ns(exploratory=exploratory)) is not None and at <= t_ns]
    return seen[-1] if seen else None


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
        """各样本每个市场在 known_by_ns 时已知的最新一行，取法即 known_by。训练传拟合截止，评分传评估终点。尚不可知的市场不列出。"""
        ...

    def targets(self, sample_ids: Iterable[str], name: str, known_by_ns: int, *, exploratory: bool = False) -> Mapping[str, TargetRow]:
        """各样本的一个数值目标在 known_by_ns 时已知的最新一行。已停用的返回停用的那一行，取值为空；从未有过数值的不列出。"""
        ...
