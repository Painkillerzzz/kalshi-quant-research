"""聚合。票数与概率是两种类型：计票结果没有概率，也就不能误送去概率评分。

结果只取决于有效作答的集合，与次序、重试次数无关。
"""

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from kqr.agents.types import OK, Answer, Member, Statement, Task, _freeze, digest
from kqr.core.strict import strict
from kqr.models.interface import TOLERANCE, Abstention, ModelCard, Prediction, State

SINGLE, MAX_VOTING, MEAN = RULES = ("single", "max_voting", "mean_probability")


@dataclass(frozen=True)
@strict
class Weights:
    """在训练段拟合并冻结的权重。"""

    by_member: Mapping[str, float]
    fit_time_ns: int
    training_digest: str
    training_samples: int
    exploratory: bool = False

    def __post_init__(self):
        _freeze(self, "by_member")
        if not self.by_member or any(w <= 0 for w in self.by_member.values()) or not self.training_digest or self.training_samples <= 0:
            raise ValueError("权重须为正，并写明训练样本")


@dataclass(frozen=True)
@strict
class Rule:
    name: str
    min_valid: int | None = None  # 空为默认：计划人数的严格多数，且至少两票
    strict_majority: bool = False  # 胜出须超过有效票的一半，只用于投票
    weights: Weights | None = None  # 只用于平均

    def __post_init__(self):
        if self.name not in RULES:
            raise ValueError(f"未知的聚合规则 {self.name!r}")
        if (self.strict_majority and self.name != MAX_VOTING) or (self.weights and self.name != MEAN) or (self.min_valid is not None and self.name == SINGLE):
            raise ValueError("该规则不支持这项设置")

    def quorum(self, planned: int) -> int:
        if self.name == SINGLE:
            if planned != 1:
                raise ValueError("single 须恰有一位成员")
            return 1
        need = max(2, planned // 2 + 1) if self.min_valid is None else self.min_valid
        if planned < 2 or not 2 <= need <= planned:
            raise ValueError("成员少于两位，或最低有效人数不在 2 与计划人数之间")
        return need


@dataclass(frozen=True)
class Tally:
    """votes 是票数，不是概率。winner 为空时 reason 写明放弃原因。"""

    winner: str | None
    reason: str | None
    votes: Mapping[str, int]
    valid: int
    planned: int
    invalid: Mapping[str, str]  # 没有投出有效票的成员与原因

    @property
    def partial(self) -> bool:
        return self.valid < self.planned

    @property
    def disagreement(self) -> float | None:
        """有效票中不属于最高票类别的比例。"""
        return 1 - max(self.votes.values()) / self.valid if self.valid else None


@dataclass(frozen=True)
class Pooled:
    answer: Prediction | Abstention
    valid: int
    planned: int
    invalid: Mapping[str, str]
    spread: float | None  # 各状态概率在有效成员间极差的最大值

    @property
    def partial(self) -> bool:
        return self.valid < self.planned


def vote(s: Statement) -> str | None:
    """一位成员的票。最高的两个状态相等（二元即恰在阈值）时没有票。"""
    if s.choice is not None:
        return s.choice
    top = max(s.probabilities.values())
    best = [k for k, p in s.probabilities.items() if p >= top - TOLERANCE]
    return best[0] if len(best) == 1 else None


def tally(rule: Rule, task: Task, roster: Sequence[Member], answers: Sequence[Answer]) -> Tally:
    if rule.name != MAX_VOTING:
        raise ValueError(f"{rule.name} 不是投票规则")
    need = rule.quorum(len(roster))
    good, invalid = _collect(task, roster, answers)
    cast = {m: vote(s) for m, s in good.items()}
    invalid |= {m: "internal_tie" for m, v in cast.items() if v is None}
    count = Counter(v for v in cast.values() if v is not None)
    votes = {s.name: count[s.name] for s in task.states if count[s.name]}
    valid, winner, reason = count.total(), None, None
    top = [k for k, n in votes.items() if n == max(votes.values())]
    if valid < need:
        reason = "quorum"
    elif len(top) > 1:
        reason = "tie"
    elif rule.strict_majority and 2 * votes[top[0]] <= valid:
        reason = "no_majority"
    else:
        winner = top[0]
    return Tally(winner, reason, votes, valid, len(roster), dict(sorted(invalid.items())))


def pool(rule: Rule, task: Task, roster: Sequence[Member], answers: Sequence[Answer]) -> Pooled:
    if rule.name == MAX_VOTING:
        raise ValueError("投票结果不是概率")
    need, w = rule.quorum(len(roster)), rule.weights
    if w and set(w.by_member) != {m.member_id for m in roster}:
        raise ValueError("权重须恰好覆盖全部成员")
    if w and w.fit_time_ns > task.request.decision_time_ns:
        raise ValueError("权重在决策之后才拟合")
    good, invalid = _collect(task, roster, answers)
    invalid |= {m: "label_only" for m, s in good.items() if s.probabilities is None}
    good = {m: s.probabilities for m, s in good.items() if s.probabilities is not None}
    invalid, counts = dict(sorted(invalid.items())), (len(good), len(roster))
    spread = max(max(p[s.name] for p in good.values()) - min(p[s.name] for p in good.values()) for s in task.states) if good else None
    if len(good) < need:
        return Pooled(Abstention.answer(task.request, next(iter(invalid.values())) if rule.name == SINGLE else "quorum"), *counts, invalid, spread)
    weight = {m: w.by_member[m] if w else 1.0 for m in good}
    total = math.fsum(weight[m] * x for m, p in good.items() for x in p.values())
    states = tuple(State(s.name, math.fsum(weight[m] * p[s.name] for m, p in good.items()) / total, s.yes_markets, s.abnormal) for s in task.states)
    return Pooled(_prediction(rule, task, roster, answers, good, states), *counts, invalid, spread)


def _prediction(rule, task, roster, answers, good, states) -> Prediction:
    used = [m for m in roster if m.member_id in good]
    unproven, w = any(m.unproven(task) for m in used), rule.weights
    yes = {m: [math.fsum(p[s.name] for s in task.states if m in s.yes_markets) for p in good.values()] for m in task.request.tickers}
    now = task.request.decision_time_ns
    known = [now if m.knowledge_cutoff_ns is None else min(m.knowledge_cutoff_ns, now) for m in used if not m.unproven(task)]
    card = ModelCard(
        f"council:{rule.name}", digest([rule, sorted(roster, key=lambda m: m.member_id)]), "raw", task.request.feature_version,
        fit_time_ns=max([*known, w.fit_time_ns if w else 0], default=0), training_digest=w.training_digest if w else None, training_samples=w.training_samples if w else 0,
        exploratory=unproven or bool(w and w.exploratory),
    )  # fmt: skip
    cited = {e for a in answers if a.statement and a.member_id in good for e in a.statement.evidence_ids}
    flags = (*([f"partial:{len(good)}/{len(roster)}"] if len(good) < len(roster) else []), *(["knowledge_unproven"] if unproven else []))
    # 区间是成员之间的范围，不是置信区间，因此没有名义覆盖率
    return Prediction.answer(
        task.request, card=card, states=states, intervals={m: (min(1.0, min(v)), min(1.0, max(v))) for m, v in yes.items()}, interval_level=None,
        evidence_ids=tuple(sorted(cited & task.request.evidence_ids)), quality_flags=flags,
    )  # fmt: skip


def _collect(task: Task, roster: Sequence[Member], answers: Sequence[Answer]) -> tuple[dict[str, Statement], dict[str, str]]:
    """每位成员至多一份有效作答。同一份重复送达只算一次；前后不一的无法判断哪份算数，该成员作废。"""
    names = sorted(m.member_id for m in roster)
    if len(set(names)) != len(names):
        raise ValueError("成员重名")
    if strangers := {a.member_id for a in answers} - set(names):
        raise ValueError(f"名单之外的作答: {sorted(strangers)}")
    good, invalid = {}, {}
    for name in names:
        mine = [a for a in answers if a.member_id == name]
        valid = {digest(a.statement): a.statement for a in mine if a.status == OK and a.statement is not None}
        if len(valid) == 1:
            good[name] = next(iter(valid.values()))
            good[name].fits(task)
        else:
            invalid[name] = "conflicting_answers" if valid else min((a.status for a in mine), default="missing")
    return good, invalid
