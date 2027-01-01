"""实验登记格式。

登记在运行之前写定，标识是全部内容的摘要，改动任何一项都会成为另一个实验。
阈值、概率、参数取值一律为十进制文本，避免浮点写法改变标识。
具体假设与参数属于未公开研究内容，登记库只存在于所有者的机器；仓库里只有合成样例。
"""

import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, is_dataclass
from decimal import Decimal
from fractions import Fraction
from types import UnionType
from typing import get_args, get_origin, get_type_hints

from kqr.core.canonical import FIXED, digest
from kqr.core.strict import strict

DIGEST = re.compile("[0-9a-f]{64}")
KINDS = ("forecast", "trading")  # forecast 只比较概率，没有成本与成交，不能晋级
EFFECTS = ("promote", "reject")
OPS = {"gt": Fraction.__gt__, "ge": Fraction.__ge__, "lt": Fraction.__lt__, "le": Fraction.__le__}
GROUP_RULES = ("event", "station_day", "game_day")  # game_day 供跨场组合：同一赛日的全部比赛为一组
BASE = "base"
SINGLE_STRESS = ("latency_x2", "visible_size_half", "worse_one_tick")
JOINT_STRESS = "joint"
LOWER_BOUND = "net_daily_mean_lower_e6"  # 日净收益均值的分块置信下界，已按尝试次数校正
STRESS_LOSS = "worst_loss_e6"
COVERAGE = "coverage"  # 双方都打分的市场决策数除以预测全集
BOOK_COVERAGE = "book_coverage"  # 盘口有效的市场决策数除以目录当时未收盘的全部市场决策数
WHOLE = re.compile(r"[0-9]+", re.ASCII)
COUNTED = {COVERAGE: "shared", BOOK_COVERAGE: "valid"}  # 比率 → 分子的计数名；分母一律为 total
# 指标的好坏方向：1 越大越好，-1 越小越好。晋级条件须朝好的方向，否决条件须朝坏的方向
DIRECTIONS = {
    LOWER_BOUND: 1, STRESS_LOSS: -1,
    "net_total_e6": 1, "net_daily_mean_e6": 1, "worst_day_e6": 1, "max_drawdown_e6": -1,
    "fill_rate": 1, "return_on_occupied_capital": 1, "top_group_share": -1, "net_without_top_group_e6": 1,
    "brier": -1, "log_loss": -1, COVERAGE: 1, BOOK_COVERAGE: 1, "effective_blocks": 1,
}  # fmt: skip
RELATIVE = ("brier_minus_", "log_loss_minus_")  # 后接基准名，越小越好
PHASES = ("train", "validation", "test", "blind")
STATUSES = ("started", "completed", "failed", "abandoned")


def number(text: str) -> Decimal:
    if not FIXED.fullmatch(text):
        raise ValueError(f"{text!r} 不是定点文本")
    return Decimal(text)


def _open_unit(name: str, text: str) -> None:
    if not 0 < number(text) < 1:
        raise ValueError(f"{name} 须为 0 与 1 之间的概率")


def _text(obj) -> None:
    for f in fields(obj):
        value = getattr(obj, f.name)
        if value == () or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"{type(obj).__name__}.{f.name} 不能为空")


@dataclass(frozen=True)
@strict
class ConditionalPrediction:
    """收益来源若成立，还应当看到什么；看不到则假设被证伪。"""

    statement: str
    metric: str
    expected: str

    def __post_init__(self):
        _text(self)


@dataclass(frozen=True)
@strict
class Hypothesis:
    edge_source: str
    counterparty: str
    valid_when: str
    invalid_when: str
    predictions: tuple[ConditionalPrediction, ...]

    def __post_init__(self):
        _text(self)


@dataclass(frozen=True)
@strict
class Scope:
    environment: str
    series: tuple[str, ...]
    universe_rule: str  # 市场全集如何确定，须在运行前写定
    exclusions: tuple[str, ...]  # 可以为空；被排除的样本仍计入覆盖分母
    decision_interval_ns: int
    evidence_levels: tuple[str, ...]
    exploratory: bool  # 为真时允许 V3 输入，不能设晋级标准

    def __post_init__(self):
        if not (self.environment and self.series and self.universe_rule and self.evidence_levels) or self.decision_interval_ns <= 0:
            raise ValueError("适用范围不完整")
        if set(self.evidence_levels) - {"A", "B", "C"}:
            raise ValueError("证据等级未知")


@dataclass(frozen=True)
@strict
class SplitPlan:
    """滚动切分。区间一律左闭右开；盲测段在全部滚动段之后，开封之前任何阶段都不读取。"""

    start_ns: int
    end_ns: int
    train_ns: int
    validation_ns: int
    test_ns: int
    step_ns: int
    embargo_ns: int
    expanding: bool
    group_rule: str
    blind_start_ns: int
    blind_end_ns: int

    def __post_init__(self):
        if min(self.train_ns, self.validation_ns, self.test_ns) <= 0:
            raise ValueError("训练、验证、测试时长须为正")
        if self.step_ns < self.test_ns:
            raise ValueError("步长小于测试时长，测试段会重叠")
        if self.embargo_ns <= 0:
            raise ValueError("隔离期须为正")
        if self.group_rule not in GROUP_RULES:
            raise ValueError("分组规则未知")
        if self.start_ns + self.train_ns + self.validation_ns + self.test_ns + 2 * self.embargo_ns > self.end_ns:
            raise ValueError("时段放不下一轮切分")
        if self.blind_start_ns < self.end_ns + self.embargo_ns or self.blind_end_ns <= self.blind_start_ns:
            raise ValueError("盲测段须在滚动段结束并隔离之后")


@dataclass(frozen=True)
@strict
class Costs:
    fee_version_ids: tuple[str, ...]
    decision_latency_ns: int
    order_latency_ns: int
    report_latency_ns: int
    depth_discount: str  # 可见深度中假定可成交的比例
    max_participation: str
    extra_cost_e6: int  # 每张尚未计入的其他成本

    def __post_init__(self):
        if not self.fee_version_ids or min(self.decision_latency_ns, self.order_latency_ns, self.report_latency_ns, self.extra_cost_e6) < 0:
            raise ValueError("成本假设不完整")
        for name in ("depth_discount", "max_participation"):
            if not 0 < number(getattr(self, name)) <= 1:
                raise ValueError(f"{name} 须大于 0 且不超过 1")


@dataclass(frozen=True)
@strict
class GridAxis:
    name: str
    values: tuple[str, ...]

    def __post_init__(self):
        if not self.name or not self.values or len(set(self.values)) != len(self.values):
            raise ValueError("参数轴缺名称、无取值或取值重复")


@dataclass(frozen=True)
@strict
class Criterion:
    metric: str
    op: str
    threshold: str
    effect: str  # promote 须全部满足；reject 任一满足即否决
    scenario: str = BASE

    def __post_init__(self):
        if not self.metric or not self.scenario or self.op not in OPS or self.effect not in EFFECTS:
            raise ValueError("判定标准不完整")
        number(self.threshold)
        direction = -1 if self.metric.startswith(RELATIVE) else DIRECTIONS.get(self.metric)
        if direction is None:
            raise ValueError(f"{self.metric} 的方向未知，不能作为判定标准")
        if (self.op in ("gt", "ge")) != ((direction == 1) == (self.effect == "promote")):
            raise ValueError(f"{self.metric} 的比较方向写反")
        if self.effect == "promote" and self.metric == LOWER_BOUND and (self.op != "gt" or number(self.threshold) < 0):
            raise ValueError("置信下界须严格大于不小于零的阈值，否则会放行亏损")

    def value(self, found: Mapping[str, str]) -> Fraction | None:
        """一个情景的指标中供判定的值，没有的为空。两项覆盖率由计数算出，计数不全或不合法即没有证据，不退回取舍后的展示值。"""
        if self.metric not in found:
            return None
        if self.metric not in COUNTED:
            return Fraction(number(found[self.metric]))
        good, total = (found.get(f"{self.metric}:{k}", "") for k in (COUNTED[self.metric], "total"))
        if not (WHOLE.fullmatch(good) and WHOLE.fullmatch(total)) or not 0 <= int(good) <= int(total) or not int(total):
            return None
        return Fraction(int(good), int(total))

    def holds(self, value: Fraction) -> bool:
        return OPS[self.op](value, Fraction(self.threshold))


@dataclass(frozen=True)
@strict
class PowerPlan:
    """样本量事先算出。方差来自先导样本，先导样本不得取自测试段或盲测段。"""

    min_effect_e6: int  # 最小有意义的日净收益
    pilot_sd_e6: int
    pilot_source: str
    alpha: str
    power: str
    required_blocks: int

    def __post_init__(self):
        _open_unit("alpha", self.alpha)
        _open_unit("power", self.power)
        if min(self.min_effect_e6, self.pilot_sd_e6, self.required_blocks) <= 0 or not self.pilot_source:
            raise ValueError("样本量计划不完整")


@dataclass(frozen=True)
@strict
class Resampling:
    """分块重采样。没有交易的日子也是一块，计为零。"""

    day_offset_ns: int  # 每日分界相对 UTC 零点的偏移
    block_days: int  # 连续多少天作为一块，用于保留跨日相关
    resamples: int
    seed: int

    def __post_init__(self):
        if self.block_days <= 0 or self.resamples < 1000 or not 0 <= self.day_offset_ns < 86_400 * 10**9:
            raise ValueError("重采样设置不合法")


@dataclass(frozen=True)
@strict
class Experiment:
    schema_version: str
    kind: str
    family_id: str  # 多重检验校正的范围：同一族的全部尝试一起计数
    title: str
    hypothesis: Hypothesis
    scope: Scope
    split: SplitPlan
    baselines: tuple[str, ...]
    grid: tuple[GridAxis, ...]  # 无参数时为空，算一个配置
    criteria: tuple[Criterion, ...]
    resampling: Resampling
    costs: Costs | None
    power: PowerPlan | None
    loss_budget_e6: int | None
    supersedes: str | None = None  # 由哪个实验修订而来；原实验的尝试仍计入同族

    def __post_init__(self):
        if self.schema_version != "experiment/1" or self.kind not in KINDS or not (self.family_id and self.title and self.baselines):
            raise ValueError("登记不完整或版本未知")
        if len({a.name for a in self.grid}) != len(self.grid):
            raise ValueError("参数轴重名")
        if not any(c.effect == "reject" for c in self.criteria):
            raise ValueError("缺少否决标准")
        if len({(c.metric, c.scenario) for c in self.criteria}) != len(self.criteria):
            raise ValueError("同一情景的同一指标重复设了标准")
        promote = {(c.metric, c.scenario): c for c in self.criteria if c.effect == "promote"}
        if promote and (self.kind == "forecast" or self.scope.exploratory):
            raise ValueError("只比较概率或仅供探索的实验不能设晋级标准")
        if self.kind == "forecast":
            return
        for name in ("no_trade", "market_mid"):
            if name not in self.baselines:
                raise ValueError(f"交易实验的基准缺少 {name}")
        if self.costs is None:
            raise ValueError("交易实验须写明成本假设")
        if self.power is None:
            raise ValueError("交易实验须事先给出样本量")
        if self.loss_budget_e6 is None or self.loss_budget_e6 <= 0:
            raise ValueError("交易实验须预设损失预算")
        covered = {c.scenario: c for c in self.criteria if c.metric == COVERAGE}
        for scenario in dict.fromkeys(c.scenario for c in self.criteria if c.metric.startswith(RELATIVE)):
            if scenario not in covered or not 0 < number(covered[scenario].threshold) <= 1:
                raise ValueError(f"{scenario} 情景设了相对预测标准，须同时预设大于 0 且不超过 1 的 {COVERAGE} 门槛，否则放弃难题没有代价")
        if self.scope.exploratory:
            return
        for scenario in (BASE, *SINGLE_STRESS):
            if (LOWER_BOUND, scenario) not in promote:
                raise ValueError(f"晋级标准缺少 {scenario} 情景的 {LOWER_BOUND}")
        if (STRESS_LOSS, JOINT_STRESS) not in promote:
            raise ValueError(f"晋级标准缺少联合压力的 {STRESS_LOSS}")
        for (metric, _), c in promote.items():
            if metric == STRESS_LOSS and not 0 <= number(c.threshold) <= self.loss_budget_e6:
                raise ValueError("最坏损失的阈值须在零与损失预算之间")

    @property
    def experiment_id(self) -> str:
        return digest(self.as_dict())

    @property
    def configurations(self) -> int:
        return math.prod(len(a.values) for a in self.grid)

    def has_configuration(self, params: Mapping[str, str]) -> bool:
        return set(params) == {a.name for a in self.grid} and all(params[a.name] in a.values for a in self.grid)

    def as_dict(self) -> dict:
        return _plain(asdict(self))

    @classmethod
    def from_dict(cls, row: dict) -> "Experiment":
        return _build(cls, row)


def evidence_names(experiment: Experiment, scenario: str) -> tuple[str, ...]:
    """一个情景的结果须绑定哪些摘要。指标相同而输入或成交不同的两次运行因此可以区分。"""
    if experiment.kind != "trading":
        return ()
    run = "ledger_digest", "input_digest", "manifest_sha256", "trace_sha256"
    names = rivals(experiment, scenario)
    book = ("book_record", "book_roster", "settlements") if any(c.metric == BOOK_COVERAGE for c in experiment.criteria) else ()  # 登记了收样即核对每个情景与对照
    return (*run, *book, *(f"no_trade:{k}" for k in (*run, *book)), *(("forecast_universe", *(f"forecast:{n}" for n in ("model", *names))) if names else ()))


def rivals(experiment: Experiment, scenario: str) -> tuple[str, ...]:
    """该情景的相对预测标准所比较的基准。"""
    relative = [c.metric for c in experiment.criteria if c.scenario == scenario and c.metric.startswith(RELATIVE)]
    return tuple(dict.fromkeys(m.removeprefix(next(p for p in RELATIVE if m.startswith(p))) for m in relative))


def missing_evidence(experiment: Experiment, scenario: str, found: Mapping[str, str | None]) -> tuple[str, ...]:
    """缺少的，或不是 SHA-256 摘要的。任意文本不能充当证据；摘要能否复核仍取决于来源，这里不判断。"""
    return tuple(n for n in evidence_names(experiment, scenario) if not DIGEST.fullmatch(found.get(n) or ""))


def required_scenarios(experiment: Experiment) -> tuple[str, ...]:
    """盲测之前每一轮都须跑完的情景：标准引用的，交易实验另含五个固定情景。"""
    fixed = (BASE, *SINGLE_STRESS, JOINT_STRESS) if experiment.kind == "trading" else (BASE,)
    return tuple(dict.fromkeys((*fixed, *(c.scenario for c in experiment.criteria))))


@dataclass(frozen=True)
@strict
class Trial:
    """一次运行。失败与中止同样登记，尝试次数由登记数得出，不由报告人自述。"""

    experiment_id: str
    params: dict[str, str]
    phase: str
    fold: int | None  # 盲测没有轮次
    scenario: str
    seed: int
    code_commit: str
    run_manifest_digest: str  # 输入清单、参数、种子、同刻排序、延迟模型
    status: str
    exploratory: bool = False  # 任一输入为 V3 即为真
    ledger_digest: str | None = None  # 收益只能来自统一账本
    protocol_digest: str | None = None  # 登记之外、会改变结果的评估口径。不同口径算不同的尝试，盲测只能沿用完成了测试的那一套
    evidence: dict[str, str] | None = None  # 账本摘要之外的证据，至少含 evidence_names 所列
    metrics: dict[str, str] | None = None  # 十进制文本；盲测结果不写在这里
    failure: str | None = None

    def __post_init__(self):
        if not (self.experiment_id and self.scenario and self.code_commit and self.run_manifest_digest):
            raise ValueError("尝试记录不完整")
        if self.phase not in PHASES or self.status not in STATUSES:
            raise ValueError("阶段或状态未知")
        if (self.phase == "blind") != (self.fold is None):
            raise ValueError("滚动阶段须有轮次，盲测没有轮次")
        if (self.status in ("failed", "abandoned")) != bool(self.failure):
            raise ValueError("失败与中止须写明原因，其余状态不写")
        if self.status == "started" and (self.metrics, self.ledger_digest, self.evidence) != (None, None, None):
            raise ValueError("刚开始的运行还没有结果")
        if self.phase == "blind" and self.metrics is not None:
            raise ValueError("盲测数字只进封存文件")
        if self.status == "completed" and self.phase != "blind" and not self.metrics:
            raise ValueError("已完成的尝试须有指标")
        for value in (self.metrics or {}).values():
            number(value)

    @property
    def trial_id(self) -> str:
        return digest(self.as_dict())

    def check(self, experiment: Experiment) -> None:
        if self.experiment_id != experiment.experiment_id:
            raise ValueError("尝试不属于该实验")
        if not experiment.has_configuration(self.params):
            raise ValueError("参数不在登记的网格内")
        if self.exploratory and not experiment.scope.exploratory:
            raise ValueError("用过未证实输入的运行只能登记在探索实验下")
        if experiment.kind == "trading" and not DIGEST.fullmatch(self.protocol_digest or ""):
            raise ValueError("交易实验的尝试须写明评估口径的摘要")
        if experiment.kind == "trading" and self.status == "completed" and self.phase != "train" and (missing := missing_evidence(experiment, self.scenario, {**(self.evidence or {}), "ledger_digest": self.ledger_digest})):
            raise ValueError(f"交易结果须引用账本摘要与其余证据，缺少 {missing}")

    def as_dict(self) -> dict:
        return _plain(asdict(self))

    @classmethod
    def from_dict(cls, row: dict) -> "Trial":
        return _build(cls, row)


def _plain(value):
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _build(kind, value):
    """严格读取：多一项、少一项或类型不符都拒绝，否则写错的登记会被默默接受。"""
    if get_origin(kind) is UnionType:
        options = get_args(kind)
        if value is None and type(None) in options:
            return None
        return _build(next(k for k in options if k is not type(None)), value)
    if get_origin(kind) is tuple:
        if not isinstance(value, list):
            raise ValueError(f"{value!r} 应为数组")
        return tuple(_build(get_args(kind)[0], v) for v in value)
    if get_origin(kind) is dict:
        if not isinstance(value, dict):
            raise ValueError(f"{value!r} 应为对象")
        return {_build(str, k): _build(str, v) for k, v in value.items()}
    if is_dataclass(kind):
        if not isinstance(value, dict):
            raise ValueError(f"{kind.__name__} 应为对象")
        hints = get_type_hints(kind)
        if set(value) != set(hints):
            raise ValueError(f"{kind.__name__} 字段不符: {sorted(set(value) ^ set(hints))}")
        return kind(**{k: _build(t, value[k]) for k, t in hints.items()})
    if type(value) is not kind:
        raise ValueError(f"{value!r} 应为 {kind.__name__}")
    return value
