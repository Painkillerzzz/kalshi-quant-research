"""决策侧的类型与接口：样本键、样本全集、特征清单、决策切片、预测记录。

表格模型、深度模型、统计模型与只读工具都读同一份切片。四条规则由类型保证：
- 样本键只由环境、任务、实体、决策时刻与样本定义决定，与快照、特征版本、标签无关；
- 切片里每个值、每一步、每条缺失结论所依据的证据，可见时刻都不晚于决策时刻；
- 值与缺失原因恰居其一，缺失不补零，填充只由批处理产生，不出现在这里；
- 标签不在这里，见 hindsight。

同刻约定：可见时刻恰等于决策时刻的内容算可见，与 kqr.core.visibility 一致。同一时刻的多条按 Stamp.seq 定先后。
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from typing import Protocol

from kqr.core.canonical import sha256
from kqr.core.strict import strict
from kqr.core.visibility import REASONS, TIERS, Answer
from kqr.models.interface import Feature, MarketTerms, ModelCard, Prediction, PredictionRequest, State

ENVIRONMENTS = ("prod", "demo", "paper", "synthetic")
SAMPLE_SCHEMA = "sample/1"
EXPLORATION_ONLY = "exploration_only"  # 质量标记：时间证据齐全，但依据尚未核准，或经探索查询得来；含它的切片只能是探索切片
# 可见性查询的六种之外，各项含义见 docs/data-access.md 第 4 节
MISSING = (
    *REASONS, "no_level", "halted", "not_open", "closed", "not_started", "strike_pending", "window_unproven", "insufficient_history", "not_collected", "not_applicable",
)  # fmt: skip
# 只表示自己没有观测，不含对外界的判断。其余原因都是由事实得出的结论，须附当时可见的证据
UNOBSERVED = ("not_yet_available", "not_collected", "not_applicable", "insufficient_history", "needs_mapping", "unsupported")
DTYPES = ("fixed", "float", "category", "bool")
LABEL_FIELDS = frozenset({"result", "expiration_value", "settlement_value", "settlement_ts", "yes_value_e4", "final_value_raw"})
Cell = int | float | str | bool | None


def text_sha256(value) -> str:
    """区分类型的摘要：1、1.0、"1"、true 与 null 各不相同。"""
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False))


def _content(row) -> str:
    """内容摘要，不含快照与证据所在位置。"""

    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if k not in ("snapshot_id", "evidence_ids", "evidence_id")}
        return [strip(v) for v in x] if isinstance(x, (list, tuple)) else x

    return text_sha256(strip(asdict(row)))


def _filled(*texts: str) -> bool:
    return all(x.strip() for x in texts)


# ---- 样本 ----


@dataclass(frozen=True)
@strict
class Sample:
    environment: str
    task: str  # 例如 btc15m、weather_high、nba_game
    entity: tuple[str, ...]  # 类别在前，例如 ("slot", 系列, 收盘时刻)、("station_day", 站点, 日期)、("slate", 赛日)
    decision_time_ns: int
    definition: str  # 样本定义的名称与版本，规定决策时刻、分组与入选规则。规则改变即换版本

    def __post_init__(self):
        if self.environment not in ENVIRONMENTS or not self.entity or not _filled(self.task, self.definition, *self.entity):
            raise ValueError("样本键不完整或环境未知")

    @property
    def sample_id(self) -> str:
        return text_sha256([SAMPLE_SCHEMA, self.environment, self.task, self.entity, self.decision_time_ns, self.definition])


@dataclass(frozen=True)
@strict
class UniverseRow:
    """应有的一个样本，由目录、日历与样本定义列出，不从收到的行情推断。没有行情的也在列。

    excluded 只能是决策时已知的原因。事后才发现的缺口、覆盖率与终态写进 hindsight.AuditRow，不能用来剔除样本。
    """

    sample: Sample
    series_ticker: str
    event_tickers: tuple[str, ...]  # 计划内但当时未观测到挂牌的为空，此时须写明放弃原因
    tickers: tuple[str, ...]  # 决策时已知的全部市场
    group_id: str  # 同组样本切分时不拆开
    expected_sources: tuple[str, ...]
    excluded: str | None = None
    excluded_known_at_ns: int | None = None
    ticker_events: tuple[str, ...] = ()  # 与 tickers 逐项对应的事件。含多个事件时必填，只有一个时可省

    def __post_init__(self):
        if not _filled(self.series_ticker, self.group_id, *self.event_tickers, *self.tickers, *self.expected_sources) or not self.expected_sources:
            raise ValueError("样本缺少系列、分组或预期来源，或标识为空白")
        if any(len(set(x)) != len(x) for x in (self.event_tickers, self.tickers, self.expected_sources)):
            raise ValueError("事件、市场或来源重复")
        if (self.excluded is None) != (self.excluded_known_at_ns is None) or self.excluded is not None and not _filled(self.excluded):
            raise ValueError("放弃原因与得知时刻须同时给出")
        if self.excluded_known_at_ns is not None and self.excluded_known_at_ns > self.sample.decision_time_ns:
            raise ValueError("不能用事后才知道的原因剔除样本")
        if self.selected and not (self.event_tickers and self.tickers):
            raise ValueError("入选的样本须有事件与市场")
        if self.ticker_events and len(self.ticker_events) != len(self.tickers) or not self.ticker_events and self.tickers and len(self.event_tickers) > 1:
            raise ValueError("含多个事件时须逐个市场写明所属事件")
        if self.ticker_events and set(self.ticker_events) != set(self.event_tickers):
            raise ValueError("市场所属的事件与事件名单不符")

    @property
    def selected(self) -> bool:
        return self.excluded is None

    def markets(self, event_ticker: str) -> tuple[str, ...]:
        """一个事件在决策时已知的全部市场。"""
        if event_ticker not in self.event_tickers:
            raise ValueError(f"样本不含事件 {event_ticker}")
        return tuple(t for t, e in zip(self.tickers, self.ticker_events or self.event_tickers * len(self.tickers), strict=True) if e == event_ticker)


# ---- 证据与取值 ----


BASES = ("record", "query", "derived")  # 直接取自原始记录；取自可见性查询的答案，档位已由该层核验；由多项证据推导


@dataclass(frozen=True)
@strict
class Stamp:
    """一项内容的证据与各时刻。来源没有给出的时刻写空，不以收到时刻冒充。"""

    evidence_ids: tuple[str, ...]
    tier: str
    available_at_ns: int | None  # V3 为空
    assumed_at_ns: int | None = None  # 仅 V3：探索时假定的可见时刻
    source_time_ns: int | None = None  # 来源声明的生效或发生时刻
    published_at_ns: int | None = None  # 来源声明的发布时刻，不作可见证据
    received_at_ns: int | None = None  # 前向收到的时刻；回补的为空
    complete_at_ns: int | None = None  # 最后一个必需输入可读的时刻
    revision: str | None = None
    seq: int = 0  # 同一时刻多条内容的先后
    age_from_ns: int | None = None  # 龄期从这一刻起算，与 visibility.Answer 同义。限龄的取值必填
    basis: str = "record"  # 见 BASES

    def __post_init__(self):
        if not self.evidence_ids or not _filled(*self.evidence_ids) or self.tier not in TIERS:
            raise ValueError("缺少证据或档位未知")
        if (self.tier == "V3") != (self.available_at_ns is None) or (self.tier == "V3") != (self.assumed_at_ns is not None):
            raise ValueError("可见档位与时刻不符")
        if self.tier == "V2" and self.received_at_ns is not None:
            raise ValueError("V2 为回补，没有收到时刻")
        if self.basis not in BASES or self.basis == "record" and (self.tier == "V1" and self.received_at_ns is None or self.tier == "V2" and self.complete_at_ns is None):
            raise ValueError("直接取自记录的，V1 须有收到时刻，V2 须有齐套时刻")
        if self.tier == "V2" and self.complete_at_ns is not None and self.complete_at_ns >= self.available_at_ns:
            raise ValueError("V2 的可见时刻须在齐套之后另加延迟")
        if self.available_at_ns is not None and any(t is not None and t > self.available_at_ns for t in (self.received_at_ns, self.complete_at_ns)):
            raise ValueError("可见时刻早于收到或齐套时刻")

    @property
    def visible_at_ns(self) -> int:
        return self.assumed_at_ns if self.tier == "V3" else self.available_at_ns


def _check_cell(what: str, value: Cell, reason: str | None, stamp: Stamp | None) -> None:
    if (value is None) != (reason is not None) or reason is not None and reason not in MISSING:
        raise ValueError(f"{what} 须恰有取值与已知的缺失原因之一")
    if stamp is None and (value is not None or reason is not None and reason not in UNOBSERVED):
        raise ValueError(f"{what} 缺少证据")


@dataclass(frozen=True)
@strict
class Value:
    """一项静态特征。定点值为放大后的整数，位数见特征清单，换算由模型适配器做。"""

    name: str
    value: int | float | str | bool | None
    reason: str | None = None
    stamp: Stamp | None = None
    valid_until_ns: int | None = None  # 半开
    quality_flags: tuple[str, ...] = ()  # 决策时已知的质量标记

    def __post_init__(self):
        _check_cell(self.name, self.value, self.reason, self.stamp)


@dataclass(frozen=True)
@strict
class Step:
    """序列的一步。values 按清单的各轴展开，通道在最后，缺失的单元各有原因。"""

    at_ns: int  # 含义见 SequenceSpec.time_axis
    values: tuple[int | float | str | bool | None, ...]
    reasons: tuple[str | None, ...]
    stamp: Stamp | None

    def __post_init__(self):
        if not self.values or len(self.values) != len(self.reasons):
            raise ValueError("每个单元须有对应的原因栏")
        for v, r in zip(self.values, self.reasons, strict=True):
            _check_cell("序列单元", v, r, self.stamp)

    @property
    def key(self) -> tuple[int, int]:
        return self.at_ns, self.stamp.seq if self.stamp else 0


@dataclass(frozen=True)
@strict
class Sequence:
    name: str
    steps: tuple[Step, ...]
    reason: str | None = None  # 一步也没有时的原因
    truncated: bool = False  # 更早的步因步数上限未列出
    stamp: Stamp | None = None  # 一步也没有时，得出该原因的证据

    def __post_init__(self):
        if bool(self.steps) != (self.reason is None) or self.reason is not None and self.reason not in MISSING:
            raise ValueError(f"序列 {self.name} 为空时须写明原因，否则不得写")
        if self.steps and self.stamp is not None or self.truncated and not self.steps:
            raise ValueError(f"序列 {self.name} 有步时证据写在各步，为空时没有截断")
        if not self.steps:
            _check_cell(f"序列 {self.name}", None, self.reason, self.stamp)
        if any(a.key >= b.key for a, b in zip(self.steps, self.steps[1:], strict=False)):
            raise ValueError(f"序列 {self.name} 的步须按时刻与序号的顺序排列，不得重复")

    def content_sha256(self) -> str:
        return _content(self)


# ---- 特征清单 ----


@dataclass(frozen=True)
@strict
class FeatureSpec:
    name: str
    dtype: str  # fixed 为放大 10^places 的整数；float 只用于推导量
    unit: str  # 无量纲写空
    description: str
    source: tuple[str, ...]  # 来源名称，与 manifest.Source 对应，使用许可由此查得
    places: int = 0
    categories: tuple[str, ...] = ()  # 冻结的词表。词表之外的取值照原样给出，由训练侧走未知值路径
    window_ns: int | None = None  # 聚合窗口
    max_age_ns: int | None = None  # 超过即为 stale，恰好相等仍可用；为空表示不设上限
    min_tier: str = "V2"

    def __post_init__(self):
        if self.name.rsplit(".", 1)[-1] in LABEL_FIELDS:
            raise ValueError(f"{self.name} 是标签字段，不能作为特征")
        if set(self.name) & set("=#"):
            raise ValueError("名称不得含 = 与 #")
        if not _filled(self.name, self.description) or not self.source or self.dtype not in DTYPES or self.min_tier not in TIERS:
            raise ValueError(f"特征 {self.name!r} 的登记不完整")
        if self.places < 0 or self.places and self.dtype != "fixed" or self.categories and self.dtype != "category" or len(set(self.categories)) != len(self.categories):
            raise ValueError(f"特征 {self.name} 的位数或词表与类型不符")
        if any(x is not None and x <= 0 for x in (self.window_ns, self.max_age_ns)):
            raise ValueError(f"特征 {self.name} 的窗口与龄期上限须为正")

    def check(self, value: Cell, stamp: Stamp | None, at_ns: int) -> None:
        """at_ns 为计龄时点。"""
        kind = {"fixed": int, "float": float, "category": str, "bool": bool}[self.dtype]
        if value is not None and type(value) is not kind:
            raise ValueError(f"{self.name} 应为 {self.dtype}，实为 {type(value).__name__}")
        if stamp is not None and stamp.tier > self.min_tier:
            raise ValueError(f"{self.name} 的证据档位 {stamp.tier} 低于登记的 {self.min_tier}")
        if self.max_age_ns is not None and value is not None:
            if stamp.age_from_ns is None or stamp.age_from_ns > at_ns:
                raise ValueError(f"{self.name} 限龄，须写明不晚于计龄时点的龄期起点")
            if at_ns - stamp.age_from_ns > self.max_age_ns:
                raise ValueError(f"{self.name} 已超过龄期上限，须写作缺失")


@dataclass(frozen=True)
@strict
class Axis:
    name: str
    labels: tuple[str, ...]

    def __post_init__(self):
        if not self.name or not self.labels or len(set(self.labels)) != len(self.labels):
            raise ValueError("轴须有名称与不重复的标签")


TIME_AXES = ("grid", "source", "visible")  # 决策时刻往前的等距网格；来源时刻；可见时刻


@dataclass(frozen=True)
@strict
class SequenceSpec:
    """单步形状为 (*axes, channels)，按此次序展开，通道变化最快。

    通道限龄时，grid 的各步以该步时刻计龄，即当时的状态当时是否过期；source 与 visible 以决策时刻计龄。
    """

    name: str
    time_axis: str
    lookback_ns: int  # 步的时刻不早于 决策时刻 - lookback_ns
    max_steps: int
    channels: tuple[FeatureSpec, ...]
    step_ns: int | None = None  # 仅 grid
    axes: tuple[Axis, ...] = ()

    def __post_init__(self):
        if not self.name or set(self.name) & set("=#") or self.time_axis not in TIME_AXES or self.lookback_ns <= 0 or self.max_steps < 1 or not self.channels:
            raise ValueError(f"序列 {self.name!r} 的登记不完整")
        if (self.time_axis == "grid") != (self.step_ns is not None) or self.step_ns is not None and self.step_ns <= 0:
            raise ValueError("只有等距网格须给出步长")
        if any(len({x.name for x in group}) != len(group) for group in (self.channels, self.axes)):
            raise ValueError("通道或轴重名")

    @property
    def shape(self) -> tuple[int, ...]:
        return (*(len(a.labels) for a in self.axes), len(self.channels))

    def check(self, sequence: Sequence, decision_time_ns: int) -> None:
        for c in self.channels if sequence.stamp else ():
            c.check(None, sequence.stamp, decision_time_ns)
        if len(sequence.steps) > self.max_steps:
            raise ValueError(f"序列 {self.name} 超出步数上限")
        for s in sequence.steps:
            if len(s.values) != math.prod(self.shape):
                raise ValueError(f"序列 {self.name} 的单步宽度不符")
            if s.at_ns < decision_time_ns - self.lookback_ns:
                raise ValueError(f"序列 {self.name} 超出回看范围")
            if self.time_axis == "grid" and (s.at_ns > decision_time_ns or (decision_time_ns - s.at_ns) % self.step_ns):
                raise ValueError(f"序列 {self.name} 的步不在网格上")
            if self.time_axis == "visible" and (s.stamp is None or s.at_ns != s.stamp.visible_at_ns):
                raise ValueError(f"序列 {self.name} 的时刻须为可见时刻")
            for i, v in enumerate(s.values):
                self.channels[i % len(self.channels)].check(v, s.stamp, s.at_ns if self.time_axis == "grid" else decision_time_ns)


@dataclass(frozen=True)
@strict
class FeatureSet:
    """一套冻结的特征。任何一项登记改变，feature_version 都随之改变。"""

    name: str
    version: str
    features: tuple[FeatureSpec, ...]
    sequences: tuple[SequenceSpec, ...] = ()

    def __post_init__(self):
        names = [x.name for x in (*self.features, *self.sequences)]
        if not _filled(self.name, self.version) or not names or len(set(names)) != len(names):
            raise ValueError("特征清单为空或重名")

    @property
    def feature_version(self) -> str:
        return f"{self.name}/{self.version}:{text_sha256(asdict(self))[:16]}"

    @property
    def sources(self) -> frozenset[str]:
        return frozenset(s for f in (*self.features, *(c for q in self.sequences for c in q.channels)) for s in f.source)

    def check(self, piece: Slice, *, partial: bool = False) -> None:
        """切片须恰好含清单的全部特征与序列，次序相同，类型、档位、龄期与形状相符。partial 用于只读了一部分列的切片，其余要求不变。"""
        if piece.feature_version != self.feature_version:
            raise ValueError("切片的特征版本与清单不符")
        names = {x.name for x in (*piece.values, *piece.sequences)}
        features, sequences = ([x for x in group if not partial or x.name in names] for group in (self.features, self.sequences))
        if [v.name for v in piece.values] != [f.name for f in features] or [q.name for q in piece.sequences] != [q.name for q in sequences]:
            raise ValueError("切片的特征或序列与清单不一致")
        for f, v in zip(features, piece.values, strict=True):
            f.check(v.value, v.stamp, piece.sample.decision_time_ns)
        for spec, q in zip(sequences, piece.sequences, strict=True):
            spec.check(q, piece.sample.decision_time_ns)


# ---- 决策切片 ----


@dataclass(frozen=True)
@strict
class Slice:
    """一个样本在决策时刻看得到的全部输入。主键为 (sample_id, snapshot_id, feature_version)。"""

    sample: Sample
    snapshot_id: str  # 产生它的数据快照，见 manifest.Manifest
    feature_version: str
    group_id: str
    terms: tuple[MarketTerms, ...]  # 当时可见的合约条款
    values: tuple[Value, ...]
    sequences: tuple[Sequence, ...] = ()
    exploratory: bool = False  # 为真时允许 V3 与尚未核准的依据，结果只供探索

    def __post_init__(self):
        if not _filled(self.snapshot_id, self.feature_version, self.group_id):
            raise ValueError("切片标识不完整")
        t = self.sample.decision_time_ns
        for name, tier, at in self._seen():
            if tier == "V3" and not self.exploratory:
                raise ValueError(f"{name} 没有可见时间证据，只能用于探索")
            if at > t:
                raise ValueError(f"{name} 在决策之后才可见")
        for v in self.values:
            if EXPLORATION_ONLY in v.quality_flags and not self.exploratory:
                raise ValueError(f"{v.name} 的依据尚未核准，只能用于探索")
            if v.value is not None and v.valid_until_ns is not None and v.valid_until_ns <= t:
                raise ValueError(f"{v.name} 已过有效期，须写作缺失")

    def _seen(self) -> Iterator[tuple[str, str, int]]:
        for m in self.terms:
            yield m.ticker, m.tier, m.assumed_at_ns if m.tier == "V3" else m.available_at_ns
        for name, stamp in [*((v.name, v.stamp) for v in self.values), *((q.name, x.stamp) for q in self.sequences for x in (q, *q.steps))]:
            if stamp is not None:
                yield name, stamp.tier, stamp.visible_at_ns

    def content_sha256(self) -> str:
        """重新分段、分区或并行重建后不变；取值、各时刻、修订与原因改变则变。"""
        return _content(self)

    def request(self, row: UniverseRow, features: FeatureSet, names: Iterable[str] | None = None, *, event_ticker: str | None = None) -> PredictionRequest:
        """接到既有的概率模型接口。names 为空时含全部特征与序列，请求摘要由此绑定全部输入。

        切片先按清单核对，不合登记的内容不会交给模型。只读了一部分列的切片也可用。
        系列、事件与市场名单取自样本全集，条款须恰好覆盖该事件的全部市场。含多个事件的样本须点名其一。
        定点值在此换算；类别写成“名称=取值”，值为 1；序列写成步数，以其内容摘要为证据标识，序列本身仍从切片读取。
        """
        features.check(self, partial=True)
        if (row.sample, row.group_id) != (self.sample, self.group_id) or not row.selected:
            raise ValueError("样本全集的这一行不是这份切片的")
        if event_ticker is None and len(row.event_tickers) != 1:
            raise ValueError("样本含多个事件，须点名其一")
        event = row.event_tickers[0] if event_ticker is None else event_ticker
        listed, terms = row.markets(event), {m.ticker: m for m in self.terms}
        if len(terms) != len(self.terms) or terms.keys() - set(row.tickers) or set(listed) - terms.keys():
            raise ValueError(f"条款未恰好覆盖 {event} 的全部市场")
        wanted = {v.name for v in (*self.values, *self.sequences)} if names is None else set(names)
        if wanted - {v.name for v in (*self.values, *self.sequences)}:
            raise ValueError("请求了清单之外的特征")
        places = {f.name: f.places for f in features.features}
        out = [_feature(v, places[v.name]) for v in self.values if v.name in wanted]
        out += [f for q in self.sequences if q.name in wanted for f in _sequence_features(q)]
        return PredictionRequest(self.sample.environment, row.series_ticker, event, tuple(terms[t] for t in listed), self.sample.decision_time_ns, self.feature_version, tuple(out), self.exploratory)


def _seen(stamps: list[Stamp]) -> tuple[int | None, str, int | None]:
    """多项证据合起来的可见时刻、档位与假定时刻。"""
    tier, latest = max(s.tier for s in stamps), max(s.visible_at_ns for s in stamps)
    return (None, tier, latest) if tier == "V3" else (latest, tier, None)


def _feature(v: Value, places: int) -> Feature:
    seen = (v.stamp.evidence_ids, *_seen([v.stamp])) if v.stamp else ()
    if isinstance(v.value, str):
        return Feature(f"{v.name}={v.value}", 1.0, None, *seen)
    return Feature(v.name, v.value if v.value is None or isinstance(v.value, float) else float(Decimal(int(v.value)).scaleb(-places)), v.reason, *seen)


def _sequence_features(q: Sequence) -> Iterator[Feature]:
    """没有任何证据的序列不能带证据标识，其内容摘要另写成一项缺失特征“名称#content”，原因栏为摘要。"""
    digest, stamps = q.content_sha256(), [x.stamp for x in (q, *q.steps) if x.stamp]
    if stamps:
        yield Feature(q.name, float(len(q.steps)) if q.steps else None, q.reason, (digest,), *_seen(stamps))
    else:
        yield Feature(q.name, None, q.reason or q.steps[-1].reasons[0])
        yield Feature(f"{q.name}#content", None, f"sha256:{digest}")


# ---- 预测记录 ----

MODES = ("forward", "offline", "out_of_fold")


@dataclass(frozen=True)
@strict
class PredictionRow:
    """一份模型输出。states、value、quantiles 至少有其一，或写明放弃原因；弃权不用 0.5 或零代替。

    forward 是决策当时实际运行的结果，按 available_at_ns 起可用。offline 与 out_of_fold 是事后计算，没有可用时刻，
    不能冒充当时已有的信号；二级模型的训练输入只能取 out_of_fold。
    """

    sample_id: str
    snapshot_id: str
    feature_version: str
    group_id: str
    decision_time_ns: int
    event_ticker: str  # 预测的是哪个事件，与请求相同。一个样本含多个事件时各有一行
    output: str  # 预测量，例如 settlement、daily_high
    model_id: str
    model_version: str
    request_digest: str
    mode: str
    generated_at_ns: int  # 实际算完的时刻
    train_cutoff_ns: int | None = None  # 拟合所用信息的截止；无需拟合的为空
    model_ready_at_ns: int | None = None  # 模型、参数与提示等全部冻结、可以运行的时刻。前向预测必填
    available_at_ns: int | None = None  # 仅 forward
    fold: int | None = None
    states: tuple[State, ...] = ()
    value: float | None = None
    unit: str = ""
    quantiles: tuple[tuple[str, float], ...] = ()  # (分位水平的十进制文本, 取值)，升序
    intervals: tuple[tuple[str, float, float], ...] = ()  # (市场, 下界, 上界)，只随 states。可以整体不给；给则须覆盖该事件的全部市场
    interval_level: str | None = None
    baseline_id: str | None = None  # 对照所用基准的 model_id
    abstained: str | None = None
    exploratory: bool = False

    def __post_init__(self):
        if not _filled(self.sample_id, self.snapshot_id, self.feature_version, self.group_id, self.event_ticker, self.output, self.model_id, self.model_version, self.request_digest) or self.mode not in MODES:
            raise ValueError("预测标识不完整或方式未知")
        if (self.mode == "forward") != (self.available_at_ns is not None):
            raise ValueError("只有前向预测有可用时刻，且必须有")
        if self.mode == "forward" and not self.decision_time_ns <= self.generated_at_ns <= self.available_at_ns:
            raise ValueError("前向预测须在决策之后算完，算完之后才可用")
        ready, cutoff = self.model_ready_at_ns, self.train_cutoff_ns
        if self.mode == "forward" and (ready is None or ready > self.decision_time_ns or cutoff is not None and cutoff > ready):
            raise ValueError("前向预测的模型须在决策之前就绪，且不早于训练截止")
        if (self.mode == "out_of_fold") != (self.fold is not None) or self.fold is not None and self.fold < 0:
            raise ValueError("折外预测须写明非负折号，其他方式不得写")
        if self.train_cutoff_ns is not None and self.train_cutoff_ns > self.decision_time_ns:
            raise ValueError("训练截止晚于决策时刻")
        given = bool(self.states) or self.value is not None or bool(self.quantiles)
        if given == (self.abstained is not None) or self.abstained is not None and (not _filled(self.abstained) or self.intervals):
            raise ValueError("须恰有输出与放弃原因之一")
        if self.intervals and not self.states or self.interval_level is not None and not self.intervals or len({m for m, _, _ in self.intervals}) != len(self.intervals):
            raise ValueError("区间只随状态分布给出，每个市场一个；没有区间时不写覆盖率")
        if self.states:
            self._distribution()
        if (self.value is not None or self.quantiles) and not self.unit:
            raise ValueError("数值输出须写明单位")
        levels, points = [Decimal(q) for q, _ in self.quantiles], [x for _, x in self.quantiles]
        if any(not 0 < q < 1 for q in levels) or sorted(set(levels)) != levels or sorted(points) != points:
            raise ValueError("分位水平须在 0 与 1 之间严格递增，取值不减")

    @property
    def key(self) -> tuple:
        return self.sample_id, self.snapshot_id, self.feature_version, self.event_ticker, self.output, self.model_id, self.model_version, self.mode, self.fold

    def _distribution(self, tickers: Iterable[str] = ()) -> Prediction:
        """借用概率模型接口的约束：恰有一个异常状态、概率之和为一、各市场概率在自己的区间内。没有给区间的按单点核对。"""
        bounds = {m: (low, high) for m, low, high in self.intervals}
        if not bounds:
            for m in {*tickers, *(m for s in self.states for m in s.yes_markets)}:
                p = min(1.0, math.fsum(s.probability for s in self.states if m in s.yes_markets))
                bounds[m] = p, p
        fitted = self.decision_time_ns if self.train_cutoff_ns is None else self.train_cutoff_ns
        card = ModelCard(self.model_id, self.model_version, "raw", self.feature_version, fitted)
        return Prediction(self.request_digest, self.exploratory, "", self.decision_time_ns, card, self.states, bounds, self.interval_level, ())

    def check(self, piece: Slice, row: UniverseRow, request: PredictionRequest, features: FeatureSet) -> None:
        """写入与读回时核对它确由这份切片与请求得出。单看本行无法发现换了样本、事件或请求。

        row 须来自样本全集，不由预测一方提供：系列、事件与市场名单以它为准。
        """
        s = piece.sample
        mine = self.sample_id, self.decision_time_ns, self.snapshot_id, self.feature_version, self.group_id, self.exploratory
        if mine != (s.sample_id, s.decision_time_ns, piece.snapshot_id, piece.feature_version, piece.group_id, piece.exploratory):
            raise ValueError("预测不是由这份切片得出")
        features.check(piece)
        names = {re.split("[=#]", f.name)[0] for f in request.features}
        if self.request_digest != request.digest() or request != piece.request(row, features, names, event_ticker=self.event_ticker):
            raise ValueError("预测不是由这个请求得出")
        if self.states:
            replace(self._distribution(request.tickers), event_ticker=self.event_ticker).check(request)

    def usable_at(self, t_ns: int) -> bool:
        return self.available_at_ns is not None and self.available_at_ns <= t_ns


# ---- 读取接口 ----


class DecisionView(Protocol):
    """已绑定决策时刻的只读视图，特征构建与只读工具共用。调用方不能指定时刻，因此问不到未来。

    前两项与 kqr.replay.api.VisibleState 相同，所以批量构建与逐时点回放可用同一段构建代码。实体首项为环境，不得查询其他环境。
    """

    @property
    def now_ns(self) -> int: ...

    def as_of(self, entity: tuple[str, ...], *, max_age_ns: int | None, min_tier: str = "V2") -> Answer: ...

    def trades(self, market: str, *, since_ns: int | None = None) -> tuple[object, ...]: ...

    def each_as_of(self, entity: tuple[str, ...], *, since=None, until=None, min_tier: str = "V2") -> tuple[tuple[object, Answer], ...]:
        """按观测时刻、批次或赛程项分组，各取当时可见的最新修订。"""
        ...

    def book_at(self, market: str, at_ns: int, *, max_age_ns: int | None) -> Answer:
        """更早时刻当时所见的盘口。at_ns 晚于决策时刻即报错。"""
        ...


class Extractor(Protocol):
    """一个数据域的特征构建。同样的视图必须给出同样的结果，不读时钟、随机数与外部状态。"""

    features: FeatureSet

    def extract(self, row: UniverseRow, view: DecisionView) -> tuple[tuple[MarketTerms, ...], tuple[Value, ...], tuple[Sequence, ...]]: ...


class DataAccess(Protocol):
    """已冻结快照的读取入口。结果按 (决策时刻, sample_id) 排列，与分区、并行度无关。这里取不到标签。"""

    snapshot_id: str
    features: FeatureSet

    def universe(self, *, start_ns: int | None = None, end_ns: int | None = None, entities: Iterable[tuple[str, ...]] | None = None) -> Iterator[UniverseRow]:
        """决策时刻在 [start_ns, end_ns) 内的应有样本，含放弃的。"""
        ...

    def get(self, sample_id: str) -> Slice:
        """单个时点。样本不存在或已放弃时报 KeyError。"""
        ...

    def slices(self, *, start_ns: int | None = None, end_ns: int | None = None, entities: Iterable[tuple[str, ...]] | None = None,
               sample_ids: Iterable[str] | None = None, columns: Iterable[str] | None = None, shard: tuple[int, int] = (0, 1)) -> Iterator[Slice]:  # fmt: skip
        """流式读取。columns 为特征与序列名，给出时切片只含这些列，核对时用 FeatureSet.check(partial=True)。

        shard 为 (第几份, 总份数)，按 sample_id 分配，各份互不重叠，合起来恰为全部。
        """
        ...


def shard_of(sample_id: str, count: int) -> int:
    """确定性分片，只取决于样本键。"""
    if type(count) is not int or count < 1:
        raise ValueError("份数须为正整数")
    return int(sample_id[:16], 16) % count
