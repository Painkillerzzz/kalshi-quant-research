"""两个只用标准库的小模型，用来检验接口，不代表任何研究结论。

Logistic 读表格特征，可由 LogisticTrainer 训练；Recurrent 按时间次序读一段滞后特征。两者都是普通的 ProbabilityModel，可独立训练与调用。
每个样本只有一个市场；任一所需特征缺失即放弃，不补零。
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from kqr.core.canonical import digest
from kqr.models.interface import Abstention, ModelCard, Prediction, PredictionRequest, State, TrainingExample


def _answer(card: ModelCard, request: PredictionRequest, names: Sequence[str], score) -> Prediction | Abstention:
    (market,) = request.markets
    found = [request.feature(n) for n in names]
    evidence = tuple(sorted({e for f in found for e in f.evidence_ids}))
    if bad := [f for f in found if f.value is None]:
        return Abstention.answer(request, f"{bad[0].name}:{bad[0].reason}", evidence)
    p = 1 / (1 + math.exp(-max(-30.0, min(30.0, score([f.value for f in found])))))
    states = (State("yes", p, (market.ticker,)), State("no", 1 - p), State("abnormal", 0.0, abnormal=True))
    return Prediction.answer(request, card=card, states=states, intervals={market.ticker: (p, p)}, interval_level=None, evidence_ids=evidence)


@dataclass(frozen=True)
class Logistic:
    card: ModelCard
    names: tuple[str, ...]
    weights: tuple[float, ...]  # 末项为截距

    def predict(self, request: PredictionRequest) -> Prediction | Abstention:
        return _answer(self.card, request, self.names, lambda x: math.fsum(w * v for w, v in zip(self.weights, (*x, 1.0), strict=True)))


class LogisticTrainer:
    """整批梯度下降。params 须含 features（逗号分隔）、steps 与 rate。没有随机性，seed 不影响结果。"""

    def fit(self, examples: Sequence[TrainingExample], *, fit_time_ns: int, params: Mapping[str, str], seed: int) -> Logistic:
        names, rate = tuple(params["features"].split(",")), float(params["rate"])
        known = [e.known_at_ns(exploratory=e.request.exploratory) for e in examples]
        if any(t is None or t > fit_time_ns for t in known):
            raise ValueError("训练样本含拟合时尚不可知的标签")
        rows = []
        for e in examples:
            x = [e.request.feature(n).value for n in names]
            if e.labels[0].result in ("yes", "no") and None not in x:
                rows.append(((*x, 1.0), float(e.labels[0].result == "yes")))
        if not rows:
            raise ValueError("没有可用的训练样本")
        w = [0.0] * (len(names) + 1)
        for _ in range(int(params["steps"])):
            errors = [1 / (1 + math.exp(-math.fsum(a * b for a, b in zip(w, x, strict=True)))) - y for x, y in rows]
            w = [a - rate * math.fsum(err * x[i] for err, (x, _) in zip(errors, rows, strict=True)) / len(rows) for i, a in enumerate(w)]
        card = ModelCard(
            "toy_logistic", "1", "raw", examples[0].request.feature_version, fit_time_ns, params_digest=digest({**params, "weights": [repr(a) for a in w]}),
            training_digest=digest([e.request.digest() for e in examples]), training_samples=len(examples), exploratory=any(e.request.exploratory for e in examples),
        )  # fmt: skip
        return Logistic(card, names, tuple(w))


@dataclass(frozen=True)
class Recurrent:
    """一个单元的循环网络：h ← tanh(a·h + b·x)，按 names 的次序（由远到近）逐步读入。权重写定，没有训练。"""

    card: ModelCard
    names: tuple[str, ...]
    a: float
    b: float
    out: float

    @classmethod
    def frozen(cls, names: Sequence[str], a: float, b: float, out: float, *, feature_version: str, fit_time_ns: int) -> "Recurrent":
        card = ModelCard("toy_recurrent", "1", "raw", feature_version, fit_time_ns)
        return cls(replace(card, params_digest=digest([list(names), repr(a), repr(b), repr(out)])), tuple(names), a, b, out)

    def predict(self, request: PredictionRequest) -> Prediction | Abstention:
        def score(steps):
            h = 0.0
            for x in steps:
                h = math.tanh(self.a * h + self.b * x)
            return self.out * h

        return _answer(self.card, request, self.names, score)
