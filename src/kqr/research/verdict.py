"""按登记的标准判定。先否决，再看证据是否齐全，最后看晋级条件；通过只表示满足登记标准，不是验收或资金授权。"""

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal

from kqr.research.experiment import BASE, LOWER_BOUND, Experiment, number
from kqr.research.stats import required_blocks

EFFECTIVE_BLOCKS = "effective_blocks"
ATTEMPTS = "attempts"  # 评估器计算区间时实际采用的校正次数


@dataclass(frozen=True)
class Terms:
    """由研究族到此刻为止的尝试次数决定的判定条件。登记时的样本量只覆盖自己的网格，之后的尝试会提高要求。"""

    attempts: int
    required_blocks: int | None  # 只比较概率的实验没有样本量计划


def terms(experiment: Experiment, attempts: int) -> Terms:
    p = experiment.power
    if p is None:
        return Terms(attempts, None)
    need = required_blocks(p.min_effect_e6, p.pilot_sd_e6, alpha=float(p.alpha), power=float(p.power), attempts=attempts)
    return Terms(attempts, max(need, p.required_blocks))


@dataclass(frozen=True)
class Verdict:
    outcome: str  # rejected、insufficient_evidence、not_met、meets_criteria；没有晋级标准的实验最好结果为 not_rejected
    failed: tuple[str, ...] = ()  # 触发的否决项，或未满足的晋级项，写作 指标@情景，不含数值
    missing: tuple[str, ...] = ()
    attempts: int | None = None
    required_blocks: int | None = None
    prior_blind_uses: int | None = None  # 其他研究族已在同一系列的重叠时段上开过几次盲测


def judge(experiment: Experiment, metrics: Mapping[str, Mapping[str, str]], *, attempts: int) -> Verdict:
    """metrics 为 情景 → 指标 → 十进制文本；attempts 取登记库的 multiplicity。

    置信下界若按更少的次数校正，视为没有证据。
    """
    fixed = terms(experiment, attempts)
    rejected, failed, missing = [], [], []
    for c in experiment.criteria:
        name = f"{c.metric}@{c.scenario}"
        found = metrics.get(c.scenario, {})
        value = found.get(c.metric)
        if c.metric == LOWER_BOUND and number(found.get(ATTEMPTS, "0")) < attempts:
            value = None
        if value is None:
            missing.append(name)
        elif c.effect == "reject" and c.holds(number(value)):
            rejected.append(name)
        elif c.effect == "promote" and not c.holds(number(value)):
            failed.append(name)
    if fixed.required_blocks is not None:
        blocks = metrics.get(BASE, {}).get(EFFECTIVE_BLOCKS)
        if blocks is None or number(blocks) < Decimal(fixed.required_blocks):
            missing.append(f"{EFFECTIVE_BLOCKS}@{BASE}")
    best = "meets_criteria" if any(c.effect == "promote" for c in experiment.criteria) else "not_rejected"
    outcome = "rejected" if rejected else "insufficient_evidence" if missing else "not_met" if failed else best
    return Verdict(outcome, tuple(rejected or failed), tuple(missing), attempts, fixed.required_blocks)
