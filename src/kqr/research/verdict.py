"""按登记的标准判定。先否决，再看证据是否齐全，最后看晋级条件；通过只表示满足登记标准，不是验收或资金授权。"""

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal

from kqr.research.experiment import BASE, Experiment, number

EFFECTIVE_BLOCKS = "effective_blocks"


@dataclass(frozen=True)
class Verdict:
    outcome: str  # rejected、insufficient_evidence、not_met、meets_criteria；没有晋级标准的实验最好结果为 not_rejected
    failed: tuple[str, ...] = ()  # 触发的否决项，或未满足的晋级项，写作 指标@情景，不含数值
    missing: tuple[str, ...] = ()
    prior_blind_uses: int | None = None  # 其他研究族已在同一系列的重叠时段上开过几次盲测


def judge(experiment: Experiment, metrics: Mapping[str, Mapping[str, str]]) -> Verdict:
    """metrics 为 情景 → 指标 → 十进制文本。"""
    rejected, failed, missing = [], [], []
    for c in experiment.criteria:
        name = f"{c.metric}@{c.scenario}"
        value = metrics.get(c.scenario, {}).get(c.metric)
        if value is None:
            missing.append(name)
        elif c.effect == "reject" and c.holds(number(value)):
            rejected.append(name)
        elif c.effect == "promote" and not c.holds(number(value)):
            failed.append(name)
    if experiment.power is not None:
        blocks = metrics.get(BASE, {}).get(EFFECTIVE_BLOCKS)
        if blocks is None or number(blocks) < Decimal(experiment.power.required_blocks):
            missing.append(f"{EFFECTIVE_BLOCKS}@{BASE}")
    if rejected:
        return Verdict("rejected", tuple(rejected), tuple(missing))
    if missing:
        return Verdict("insufficient_evidence", tuple(failed), tuple(missing))
    if failed:
        return Verdict("not_met", tuple(failed))
    return Verdict("meets_criteria" if any(c.effect == "promote" for c in experiment.criteria) else "not_rejected")
