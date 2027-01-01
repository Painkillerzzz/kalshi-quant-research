"""概率模型接口。BTC、天气与各基准共用同一套类型，评估与策略只依赖这里。

三条不变量由类型保证：
- 请求里没有标签字段，特征的可用时刻不晚于决策时刻，模型因此看不到未来；
- 同一事件的全部市场由同一份状态分布给出概率，不会各算各的而互相矛盾；
- 异常结算是单独的状态，既不算进 YES，也不算进 NO。

概率用二进制浮点。价格、数量、金额仍一律用整数定点，不经过这里。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from types import MappingProxyType
from typing import Protocol

from kqr.core.canonical import digest
from kqr.core.strict import strict

TOLERANCE = 1e-9
PROVEN = ("V1", "V2")
EVIDENCED_REASONS = ("conflict", "stale")  # 看到了证据才能得出的缺失原因


def _probability(p: float) -> bool:
    return 0 <= p <= 1


def _visibility(tier: str | None, available_at_ns: int | None, assumed_at_ns: int | None) -> None:
    """V1、V2 有可用时刻；V3 没有，只能给出探索时假定的时刻，两者不可混用。"""
    if tier in PROVEN:
        ok = available_at_ns is not None and assumed_at_ns is None
    else:
        ok = tier == "V3" and available_at_ns is None and assumed_at_ns is not None
    if not ok:
        raise ValueError("可见档位与时刻不符")


def _visible(what: str, item: Feature | MarketTerms, decision_time_ns: int, exploratory: bool) -> None:
    if item.tier == "V3" and not exploratory:
        raise ValueError(f"{what} 没有可见时间证据，只能用于探索")
    seen = item.assumed_at_ns if item.tier == "V3" else item.available_at_ns
    if seen is not None and seen > decision_time_ns:
        raise ValueError(f"{what} 在决策之后才可用")


@dataclass(frozen=True)
@strict
class Feature:
    """有值必有证据，缺失必有原因，二者恰居其一。

    缺失分两种：没有任何可见证据，此时证据、档位与时刻全部为空；或由可见证据得出（冲突、超龄），此时与取值同样受检。
    缺失本身可以成为预测信号，所以不能带着未来的证据进入请求。
    """

    name: str
    value: float | None
    reason: str | None = None
    evidence_ids: tuple[str, ...] = ()
    available_at_ns: int | None = None
    tier: str | None = None
    assumed_at_ns: int | None = None  # 仅 V3

    def __post_init__(self):
        if not self.name or (self.value is None) != bool(self.reason):
            raise ValueError(f"特征 {self.name!r} 须恰有取值与缺失原因之一")
        if self.evidence_ids:
            _visibility(self.tier, self.available_at_ns, self.assumed_at_ns)
        elif self.value is not None or self.reason in EVIDENCED_REASONS or (self.tier, self.available_at_ns, self.assumed_at_ns) != (None, None, None):
            raise ValueError(f"特征 {self.name} 缺少证据标识")


@dataclass(frozen=True)
@strict
class MarketTerms:
    """模型计算概率所需的合约条款，取自决策时可见的定义版本。行权价保留原文。"""

    ticker: str
    definition_sha256: str
    strike_type: str
    floor_strike_raw: str | None
    cap_strike_raw: str | None
    strike_unit: str
    close_time_ns: int
    evidence_id: str  # 看到该定义的那次观测
    tier: str
    available_at_ns: int | None
    assumed_at_ns: int | None = None  # 仅 V3，例如回填的最终定义

    def __post_init__(self):
        if not (self.ticker and self.definition_sha256 and self.strike_type and self.evidence_id):
            raise ValueError("合约条款不完整")
        _visibility(self.tier, self.available_at_ns, self.assumed_at_ns)


@dataclass(frozen=True)
@strict
class PredictionRequest:
    environment: str
    series_ticker: str
    event_ticker: str
    markets: tuple[MarketTerms, ...]  # 该事件的全部市场，不能只挑其中几个
    decision_time_ns: int
    feature_version: str
    features: tuple[Feature, ...]
    exploratory: bool = False  # 为真时允许 V3 特征，结果只供探索

    def __post_init__(self):
        if not (self.environment and self.series_ticker and self.event_ticker and self.feature_version and self.markets):
            raise ValueError("请求不完整")
        if len({m.ticker for m in self.markets}) != len(self.markets) or len({f.name for f in self.features}) != len(self.features):
            raise ValueError("市场或特征重名")
        for f in self.features:
            _visible(f"特征 {f.name}", f, self.decision_time_ns, self.exploratory)
        for m in self.markets:
            _visible(f"{m.ticker} 的合约定义", m, self.decision_time_ns, self.exploratory)

    @property
    def tickers(self) -> frozenset[str]:
        return frozenset(m.ticker for m in self.markets)

    @property
    def evidence_ids(self) -> frozenset[str]:
        return frozenset(m.evidence_id for m in self.markets) | {e for f in self.features for e in f.evidence_ids}

    def feature(self, name: str) -> Feature:
        return next(f for f in self.features if f.name == name)

    def digest(self) -> str:
        """只含各层声明的字段，扩展类型的附加字段也在内。字段都是标量或文本元组，直接取用即可，不必逐层复制。"""
        row = lambda x: {n: getattr(x, n) for n in x.__dataclass_fields__}  # noqa: E731
        markets = [row(m) for m in self.markets]
        features = [row(f) | {"value": None if f.value is None else repr(float(f.value)), "evidence_ids": list(f.evidence_ids)} for f in self.features]
        return digest(row(self) | {"markets": markets, "features": features})


@dataclass(frozen=True)
@strict
class ModelCard:
    model_id: str
    model_version: str
    calibration_version: str  # 未校准写 raw
    feature_version: str
    fit_time_ns: int  # 拟合所用信息的截止时刻，不是程序运行的时刻
    params_digest: str | None = None
    training_digest: str | None = None  # 训练样本集合的摘要；无需训练的基准为空
    training_samples: int = 0
    exploratory: bool = False  # 训练中用过 V3 数据

    def __post_init__(self):
        if not (self.model_id and self.model_version and self.calibration_version and self.feature_version):
            raise ValueError("模型标识不完整")
        if (self.training_digest is None) != (self.training_samples == 0):
            raise ValueError("训练样本摘要与样本数须同时给出")


@dataclass(frozen=True)
@strict
class State:
    """一种结算状态。同一状态可令多个市场同时为 YES；不令任何市场为 YES 的普通状态也须列出。

    规则写明按 NO 支付的情形（例如指数缺失）是普通状态；支付无法由规则事先确定的才是异常结算。
    """

    name: str
    probability: float
    yes_markets: tuple[str, ...] = ()
    abnormal: bool = False

    def __post_init__(self):
        if not self.name or not _probability(self.probability):
            raise ValueError(f"状态 {self.name!r} 的概率不在 0 到 1 之间")
        if self.abnormal and self.yes_markets:
            raise ValueError("异常结算的支付未知，不能指定 YES 市场")


@dataclass(frozen=True)
@strict
class Prediction:
    """用 answer 构造，标识、时刻与探索属性一律取自请求。"""

    request_digest: str
    exploratory: bool  # 随结果传播；探索结果不得进入认证评估
    event_ticker: str
    decision_time_ns: int
    card: ModelCard
    states: tuple[State, ...]
    intervals: Mapping[str, tuple[float, float]]  # 各市场 P(YES) 的下界与上界，不含异常结算
    interval_level: str | None  # 名义覆盖率，十进制文本；上下界不是置信区间时（例如买卖价差）为空，评估不核对其覆盖率
    evidence_ids: tuple[str, ...]
    strata: Mapping[str, str] = field(default_factory=dict)  # 决策时已知的分层标签，例如波动档位；剩余时间由评估统一计算
    quality_flags: tuple[str, ...] = ()  # 例如日界不确定；带标记的样本单列，不剔除

    @classmethod
    def answer(cls, request: PredictionRequest, **fields) -> "Prediction":
        return cls(request.digest(), request.exploratory, request.event_ticker, request.decision_time_ns, **fields)

    def __post_init__(self):
        object.__setattr__(self, "intervals", MappingProxyType(dict(self.intervals)))
        object.__setattr__(self, "strata", MappingProxyType(dict(self.strata)))
        if len({s.name for s in self.states}) != len(self.states):
            raise ValueError("状态重名")
        if sum(s.abnormal for s in self.states) != 1:
            raise ValueError("须恰有一个异常结算状态，概率可以为零")
        if abs(math.fsum(s.probability for s in self.states) - 1) > TOLERANCE:
            raise ValueError("各状态概率之和不为一")
        if self.interval_level is not None and not 0 < Decimal(self.interval_level) < 1:
            raise ValueError("区间覆盖率须在 0 与 1 之间")
        if missing := {m for s in self.states for m in s.yes_markets} - set(self.intervals):
            raise ValueError(f"缺少概率区间: {sorted(missing)}")
        for m, (low, high) in self.intervals.items():
            if not (_probability(low) and _probability(high) and low - TOLERANCE <= self.p_yes(m) <= high + TOLERANCE):
                raise ValueError(f"{m} 的概率不在自己的区间内")

    def p_yes(self, ticker: str) -> float:
        if ticker not in self.intervals:
            raise KeyError(ticker)
        return math.fsum(s.probability for s in self.states if ticker in s.yes_markets)

    def p_no(self, ticker: str) -> float:
        if ticker not in self.intervals:
            raise KeyError(ticker)
        return math.fsum(s.probability for s in self.states if not s.abnormal and ticker not in s.yes_markets)

    @property
    def p_abnormal(self) -> float:
        return next(s.probability for s in self.states if s.abnormal)

    def p_yes_given_normal(self, ticker: str) -> float:
        """以正常结算为条件。评估只在正常结算的样本上打分，用的是这个值。"""
        yes, no = self.p_yes(ticker), self.p_no(ticker)
        if yes + no == 0:
            raise ValueError("异常结算概率为一，条件概率无定义")
        return yes / (yes + no)

    def check(self, request: PredictionRequest) -> None:
        """核对这份预测确实由这个请求产生：特征值、证据、合约定义、探索标志任一不同都不算。"""
        _bound(self, request)
        if (self.event_ticker, self.decision_time_ns, self.card.feature_version) != (request.event_ticker, request.decision_time_ns, request.feature_version):
            raise ValueError("预测与请求的事件、决策时刻或特征版本不符")
        if set(self.intervals) != request.tickers:
            raise ValueError("预测须恰好覆盖请求中的全部市场")
        if self.card.fit_time_ns > request.decision_time_ns:
            raise ValueError("模型在决策之后才拟合")
        if self.card.exploratory and not request.exploratory:
            raise ValueError("用未证实数据训练的模型只能用于探索")


@dataclass(frozen=True)
@strict
class Abstention:
    """不给概率。不得用 0.5 代替；评估把它计入覆盖率分母。"""

    reason: str
    request_digest: str
    exploratory: bool
    evidence_ids: tuple[str, ...] = ()

    @classmethod
    def answer(cls, request: PredictionRequest, reason: str, evidence_ids: tuple[str, ...] = ()) -> "Abstention":
        return cls(reason, request.digest(), request.exploratory, evidence_ids)

    def __post_init__(self):
        if not self.reason:
            raise ValueError("放弃须有原因")

    def check(self, request: PredictionRequest) -> None:
        _bound(self, request)


def _bound(answer: Prediction | Abstention, request: PredictionRequest) -> None:
    if (answer.request_digest, answer.exploratory) != (request.digest(), request.exploratory):
        raise ValueError("答案不是由这个请求产生的")
    if unknown := set(answer.evidence_ids) - request.evidence_ids:
        raise ValueError(f"答案引用了请求之外的证据: {sorted(unknown)}")


class ProbabilityModel(Protocol):
    card: ModelCard

    def predict(self, request: PredictionRequest) -> Prediction | Abstention: ...


# ---- 以下只在训练与评估中使用，不会出现在请求里 ----


@dataclass(frozen=True)
@strict
class Label:
    ticker: str
    result: str  # yes、no 或 scalar
    evidence_id: str
    tier: str
    available_at_ns: int | None  # 结果可知的时刻，不是合约到期时刻
    assumed_at_ns: int | None = None  # 仅 V3

    def __post_init__(self):
        if not (self.ticker and self.evidence_id) or self.result not in ("yes", "no", "scalar"):
            raise ValueError("标签不完整或结果未知")
        _visibility(self.tier, self.available_at_ns, self.assumed_at_ns)

    def known_at_ns(self, *, exploratory: bool = False) -> int | None:
        return self.assumed_at_ns if self.tier == "V3" and exploratory else self.available_at_ns


@dataclass(frozen=True)
@strict
class Target:
    """数值型训练目标，例如交易所最终值或剩余时段的最高温。保留原文，由模型自行解析。"""

    name: str
    value_raw: str
    evidence_id: str
    tier: str
    available_at_ns: int | None
    assumed_at_ns: int | None = None  # 仅 V3

    def __post_init__(self):
        if not (self.name and self.value_raw and self.evidence_id):
            raise ValueError("训练目标不完整")
        _visibility(self.tier, self.available_at_ns, self.assumed_at_ns)

    known_at_ns = Label.known_at_ns


@dataclass(frozen=True)
@strict
class TrainingExample:
    request: PredictionRequest
    labels: tuple[Label, ...]
    group_id: str  # 同一赛事、同一站日或同一合约的样本取同一个值，切分时不拆开
    targets: tuple[Target, ...] = ()

    def __post_init__(self):
        if not self.group_id or sorted(x.ticker for x in self.labels) != sorted(self.request.tickers):
            raise ValueError("缺少分组，或标签与市场不是一一对应")
        if len({x.name for x in self.targets}) != len(self.targets):
            raise ValueError("训练目标重名")
        for x in (*self.labels, *self.targets):
            if x.known_at_ns(exploratory=True) <= self.request.decision_time_ns:
                raise ValueError("结果或训练目标在决策时已知")

    def known_at_ns(self, *, exploratory: bool = False) -> int | None:
        """最后一个标签或训练目标可知的时刻；任一项没有时间证据则为空，不能用于认证训练。"""
        times = [x.known_at_ns(exploratory=exploratory) for x in (*self.labels, *self.targets)]
        return None if None in times else max(times)


class ModelTrainer(Protocol):
    def fit(self, examples: Sequence[TrainingExample], *, fit_time_ns: int, params: Mapping[str, str], seed: int) -> ProbabilityModel:
        """样本已由切分模块按 fit_time_ns 过滤；返回模型的 card.fit_time_ns 须等于此值。"""
        ...
