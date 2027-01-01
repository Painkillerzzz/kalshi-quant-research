"""简单聚合：最高票、平均概率，以及把概率变成一票的取最高概率状态。

票与概率是两种输入，也是两种输出。投票模块不收概率：须先经 top_choice，由它写明并列时没有票。
无效的上游不计票，但留在计划人数里；最低有效数由节点配置给出，宿主核对，quorum 给出建议值。
"""

import math
from collections import Counter
from collections.abc import Mapping

from kqr.models.interface import TOLERANCE
from kqr.modules.graph import Registry
from kqr.modules.types import Choice, Context, Distribution, ModuleSpec, Port, Received, Result, check_payload

VERSION = "1"
RULES = ("plurality", "strict_majority")  # 最高票；最高票且超过有效票的一半


def quorum(planned: int) -> int:
    """建议的最低有效数：计划人数的严格多数，且至少两人。写入节点的 min_valid。"""
    if planned < 2:
        raise ValueError("聚合至少需要两位成员")
    return max(2, planned // 2 + 1)


class MaxVoting:
    """每个有效上游恰好一票。上游自己是一次投票时也只算一票。最高票并列即弃权。"""

    def __init__(self, params: Mapping[str, str]):
        if set(params) != {"rule"} or params["rule"] not in RULES:
            raise ValueError(f"max_voting 须恰有参数 rule，取值为 {RULES}")
        self.spec = ModuleSpec("max_voting", VERSION, params, (Port("members", "choice", many=True, tolerant=True),), "choice")

    def run(self, inputs: Mapping[str, tuple[Received, ...]], ctx: Context) -> Result:
        good = _valid("choice", inputs["members"], ctx)
        if not good:
            return Result.abstain("insufficient_valid")
        count = Counter(r.envelope.payload.state for r in good)
        votes = {s.name: count[s.name] for s in ctx.subject.states if count[s.name]}
        most = max(votes.values())
        top = [k for k, n in votes.items() if n == most]
        cited = _evidence(good)
        if len(top) > 1:
            return Result.abstain("tie", evidence_ids=cited)
        if self.spec.params["rule"] == "strict_majority" and 2 * most <= len(good):
            return Result.abstain("no_majority", evidence_ids=cited)
        return Result.ok(Choice(ctx.subject.table_sha256, top[0], votes, len(inputs["members"])), evidence_ids=cited)


class MeanProbability:
    """逐状态等权平均。区间为成员之间的最小与最大值，不是置信区间，因此没有名义覆盖率。"""

    def __init__(self, params: Mapping[str, str]):
        _no_params("mean_probability", params)
        self.spec = ModuleSpec("mean_probability", VERSION, params, (Port("members", "distribution", many=True, tolerant=True),), "distribution")

    def run(self, inputs: Mapping[str, tuple[Received, ...]], ctx: Context) -> Result:
        good = _valid("distribution", inputs["members"], ctx)
        if not good:
            return Result.abstain("insufficient_valid")
        dists, states = [r.envelope.payload.probabilities for r in good], ctx.subject.states
        total = math.fsum(x for p in dists for x in p.values())  # fsum 精确舍入，结果与次序无关
        mean = {s.name: math.fsum(p[s.name] for p in dists) / total for s in states}
        yes = {t: [min(1.0, math.fsum(p[s.name] for s in states if t in s.yes_markets)) for p in dists] for t in ctx.subject.tickers}
        return Result.ok(Distribution(ctx.subject.table_sha256, mean, {t: (min(v), max(v)) for t, v in yes.items()}), evidence_ids=_evidence(good))


class TopChoice:
    """概率最高的状态得一票。最高概率并列时弃权；没有异常结算概率的二元任务里，即 P(YES) 恰为 0.5。"""

    def __init__(self, params: Mapping[str, str]):
        _no_params("top_choice", params)
        self.spec = ModuleSpec("top_choice", VERSION, params, (Port("p", "distribution"),), "choice")

    def run(self, inputs: Mapping[str, tuple[Received, ...]], ctx: Context) -> Result:
        (item,) = _valid("distribution", inputs["p"], ctx)
        p = item.envelope.payload.probabilities
        most = max(p.values())
        top = [k for k, x in p.items() if x >= most - TOLERANCE]
        if len(top) > 1:
            return Result.abstain("tie", evidence_ids=_evidence([item]))
        return Result.ok(Choice(ctx.subject.table_sha256, top[0], {top[0]: 1}, 1), evidence_ids=_evidence([item]))


def register(registry: Registry) -> None:
    for name, factory in (("max_voting", MaxVoting), ("mean_probability", MeanProbability), ("top_choice", TopChoice)):
        registry.add(name, VERSION, factory)


def _valid(kind: str, items: tuple[Received, ...], ctx: Context) -> list[Received]:
    """有效的上游。输出会绑定本样本的状态表，所以先核对每个上游说的就是这个样本。"""
    good = [r for r in items if r.envelope.ok]
    for r in good:
        check_payload(kind, r.envelope.payload, ctx.subject)
    return good


def _evidence(items: list[Received]) -> tuple[str, ...]:
    return tuple(sorted({e for r in items for e in r.envelope.evidence_ids}))


def _no_params(name: str, params: Mapping[str, str]) -> None:
    if params:
        raise ValueError(f"{name} 没有参数: {sorted(params)}")
