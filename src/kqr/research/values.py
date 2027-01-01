"""数值预测的评分：最高温等目标的点值与分位数。只作诊断，不产生概率，也不产生收益结论。

点值用平均绝对误差与偏差，分位数用 pinball 损失与区间覆盖。与概率评分相同：
各方只在全部都作答且有真值的样本上比较，同组样本归入最早决策所在的那一天，按天分块重采样；
没有真值的（例如代理观测与结算来源不同、缺测）不算误差，留在覆盖率分母里并按原因列数。
数值一律为十进制文本，先精确相减再转浮点。
"""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from decimal import Decimal

from kqr.core.strict import strict
from kqr.research.experiment import Resampling, number
from kqr.research.forecast import Days, group_days, named_days
from kqr.research.stats import TooFewBlocks


@dataclass(frozen=True)
@strict
class Truth:
    sample_id: str
    group_id: str
    decision_time_ns: int
    value: str | None
    reason: str | None = None  # 没有真值的原因
    strata: tuple[str, ...] = ()  # 例如站点、时段、提前期
    resample_day: str | None = None  # 归入哪一天重采样，例如气候日；不给则按组内最早的决策

    def __post_init__(self):
        if not (self.sample_id and self.group_id) or (self.value is None) != bool(self.reason):
            raise ValueError("样本须有键与分组，并恰有真值与缺失原因之一")
        if self.value is not None:
            number(self.value)


@dataclass(frozen=True)
@strict
class Estimate:
    """点值与分位数至少给一项。分位数为 水平 → 取值，都是十进制文本，取值随水平不减。"""

    point: str | None = None
    quantiles: dict[str, str] | None = None

    def __post_init__(self):
        if self.point is None and not self.quantiles:
            raise ValueError("点值与分位数至少给一项，不能给出时写明放弃的原因")
        if self.point is not None:
            number(self.point)
        rows = self.levels
        if any(not 0 < q < 1 for q, _ in rows) or len({q for q, _ in rows}) != len(rows):
            raise ValueError("分位水平须在 0 与 1 之间且不重复")
        if any(a > b for (_, a), (_, b) in zip(rows, rows[1:])):
            raise ValueError("分位数随水平下降，预测自相矛盾")

    @property
    def levels(self) -> list[tuple[Decimal, Decimal]]:
        return sorted((number(q), number(v)) for q, v in (self.quantiles or {}).items())

    @property
    def shape(self) -> tuple:
        return self.point is not None, tuple(q for q, _ in self.levels)


def score_values(truths: Iterable[Truth], answers: Mapping[str, Mapping[str, Estimate | str]], resampling: Resampling, *, alpha: float, attempts: int = 1) -> dict:
    """`answers` 为 预测者 → 样本键 → 估计，或放弃的原因（文本）。每方须对全部样本作答，且自始至终给同样的项目。"""
    rows = sorted(truths, key=lambda t: (t.decision_time_ns, t.sample_id))
    keys = {t.sample_id for t in rows}
    if not rows or len(keys) != len(rows):
        raise ValueError("样本为空或样本键重复")
    if not answers:
        raise ValueError("没有预测者")
    shapes, models = {}, {}
    for name, given in answers.items():
        if given.keys() != keys:
            raise ValueError(f"{name} 漏答或多答了样本: {min(given.keys() ^ keys)}")
        found = {x.shape for x in given.values() if isinstance(x, Estimate)}
        if len(found) > 1:
            raise ValueError(f"{name} 前后给出的项目不同：点值与分位水平须自始至终一致")
        if any(not isinstance(x, Estimate) and not x for x in given.values()):
            raise ValueError("放弃须有原因")
        shapes[name] = next(iter(found), (False, ()))
        models[name] = {"answered": sum(isinstance(x, Estimate) for x in given.values()), "abstained": dict(sorted(Counter(x for x in given.values() if not isinstance(x, Estimate)).items()))}
    known = [t for t in rows if t.value is not None]
    common = [t for t in known if all(isinstance(given[t.sample_id], Estimate) for given in answers.values())]
    place = group_days(rows, resampling, named_days(rows))  # 由全部样本定好，与谁放弃、有无真值无关
    days = Days(common, resampling, alpha, attempts, place)
    out = {
        "samples": len(rows), "without_truth": dict(sorted(Counter(t.reason for t in rows if t.value is None).items())),
        "common_scored": len(common), "common_coverage": len(common) / len(rows), "groups": len({t.group_id for t in common}), "days": days.count, "models": models, "differences": {},
    }  # fmt: skip

    losses = {name: _losses(common, given, shapes[name]) for name, given in answers.items()}
    for name, kinds in losses.items():
        models[name] |= {k: _interval(days, v) for k, v in kinds.items()}
        models[name]["intervals"] = _intervals(common, answers[name], shapes[name][1])
        models[name]["strata"] = {s: {"n": len(at)} | {k: sum(v[i] for i in at) / len(at) for k, v in kinds.items()} for s, at in _strata(common).items()}
    names = list(answers)
    for other in names[1:]:  # 第一个为被评估的一方
        a, b = losses[names[0]], losses[other]
        same = [k for k in ("absolute_error", "pinball") if k in a and k in b and (k != "pinball" or shapes[names[0]][1] == shapes[other][1])]
        scorer = Days(common, resampling, alpha, attempts * (len(names) - 1), place)
        out["differences"][f"{names[0]}_minus_{other}"] = {k: _interval(scorer, [x - y for x, y in zip(a[k], b[k], strict=True)]) for k in same}
    return out


def _interval(days: Days, values: list[float]) -> dict:
    try:
        return asdict(days.interval(values))
    except TooFewBlocks as err:
        return {"insufficient": str(err)}


def _losses(rows: list[Truth], given: Mapping[str, Estimate | str], shape: tuple) -> dict[str, list[float]]:
    out, (point, levels) = {}, shape
    if point:
        errors = [number(given[t.sample_id].point) - number(t.value) for t in rows]
        out |= {"absolute_error": [float(abs(x)) for x in errors], "bias": [float(x) for x in errors]}
    if levels:
        out["pinball"] = [float(sum(max(q * (y - v), (q - 1) * (y - v)) for q, v in given[t.sample_id].levels) / len(levels)) for t in rows for y in (number(t.value),)]
    return out


def _intervals(rows: list[Truth], given: Mapping[str, Estimate | str], levels: tuple[Decimal, ...]) -> list[dict]:
    """上下对称的一对分位数构成区间，列出名义与实际覆盖率及平均宽度。"""
    out = []
    for low in levels:
        if low < Decimal("0.5") and 1 - low in levels and rows:
            pairs = [(q[low], q[1 - low], number(t.value)) for t in rows for q in (dict(given[t.sample_id].levels),)]
            out.append({"nominal": str(1 - 2 * low), "observed": sum(a <= y <= b for a, b, y in pairs) / len(pairs), "mean_width": float(sum(b - a for a, b, _ in pairs) / len(pairs))})
    return out


def _strata(rows: list[Truth]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for i, t in enumerate(rows):
        for s in t.strata:
            out.setdefault(s, []).append(i)
    return dict(sorted(out.items()))
