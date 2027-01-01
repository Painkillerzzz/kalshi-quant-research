"""大模型对照实验的公共框架，BTC、天气与 NBA 共用。

同一批样本上比较传统基准、逐家独立预测、投票、平均概率、辩论前后，以及与辩论调用上限相同的独立重复。
辩论可能提前结束，实际调用常少于独立重复，逐样本写明差额；二者之差不能当作等成本下的优劣。
每组成员各自执行，组内的投票、平均与辩论共用一份首轮，组与组之间不共用。
投票、平均与辩论用的是同一份首轮结果。标签在全部作答结束后才进入，`run` 拿不到。
评分沿用 kqr.research.forecast；投票只有分类统计，没有概率，不送去概率评分。

输出是描述性对照，不能代替登记的样本外检验。历史补算只能作为探索。
"""

import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import MISSING, dataclass, field, fields, is_dataclass, replace
from types import UnionType
from typing import get_args, get_origin, get_type_hints

from kqr.agents.aggregate import MAX_VOTING, MEAN, SINGLE, Rule, pool, tally, vote
from kqr.agents.council import CallBudget, Council, Debate, DebatePlan, Phase
from kqr.agents.receipts import Receipts
from kqr.agents.types import OK, Agent, Answer, Egress, Member, Statement, Task, _freeze, digest
from kqr.core.strict import strict
from kqr.models.interface import Abstention, Label, Prediction, PredictionRequest, ProbabilityModel, TrainingExample
from kqr.research.experiment import Resampling
from kqr.research.forecast import Comparison, ForecastReport, ScoreSet, compare, evaluate as evaluate_forecast, score
from kqr.research.stats import TooFewBlocks


BASELINE = "baseline"


def _names(*names: str) -> None:
    """结果名以斜杠分段，比较名以“ vs ”相连，所以各段不得含斜杠或空白，不同方法才不会拼成同一个名字。"""
    if bad := [n for n in names if not re.fullmatch(r"[^\s/]+", n)]:
        raise ValueError(f"名称不得为空，也不得含斜杠或空白: {bad}")


@dataclass(frozen=True)
@strict
class PanelPlan:
    """一组成员。view 选择输入视图，例如只给预报、只给观测或两者都给。"""

    name: str
    view: str
    members: tuple[Member, ...]
    rules: tuple[Rule, ...]
    answer_timeout_ns: int
    debate: DebatePlan | None = None
    repeat_control: bool = False  # 另跑与辩论调用上限相同的独立重复

    def __post_init__(self):
        _names(self.name, *(m.member_id for m in self.members))
        if self.name == BASELINE:
            raise ValueError(f"{BASELINE} 留给传统基准，不能作成员组名")
        if not self.members or self.answer_timeout_ns <= 0 or len({m.member_id for m in self.members}) != len(self.members):
            raise ValueError("成员组缺成员或时限，或成员重名")
        if any(r.name == SINGLE for r in self.rules) or len({_label(r) for r in self.rules}) != len(self.rules):
            raise ValueError("逐家结果自动给出，不列入聚合规则；规则不得重复")
        if (self.debate or self.repeat_control) and not self.rules or self.repeat_control and not self.debate:
            raise ValueError("辩论须有聚合规则，独立重复须与辩论一起设置")
        for r in self.rules:
            r.quorum(len(self.members))


@dataclass(frozen=True)
@strict
class Design:
    """一次对照实验的全部配置，可由 JSON 读取。大模型默认关闭，调用上限由配置给出。"""

    panels: tuple[PanelPlan, ...]
    baselines: Mapping[str, str]  # 传统模型名到输入视图
    reference: str | None  # 其余概率结果都与它比较
    market_price_inputs: tuple[str, ...]  # 含市场价格的特征名与工具名，用于披露
    calls_per_sample: int
    calls_total: int
    llm_enabled: bool = False
    require_evidence: bool = True
    prior_attempts: int = 0  # 此前已做过的比较次数，计入多重检验

    def __post_init__(self):
        _freeze(self, "baselines")
        _names(*self.baselines)
        if len({p.name for p in self.panels}) != len(self.panels):
            raise ValueError("成员组重名")
        if self.reference is not None and self.reference not in self.baselines:
            raise ValueError("参照须是所列基准之一")
        if min(self.calls_per_sample, self.calls_total, self.prior_attempts) < 0:
            raise ValueError("次数不得为负")
        self.arms()

    @property
    def digest(self) -> str:
        return digest(self)

    @property
    def active(self) -> tuple[PanelPlan, ...]:
        """实际执行的成员组。大模型关闭时一组也没有。"""
        return self.panels if self.llm_enabled else ()

    def arms(self) -> dict[str, str]:
        """每种方法的结果名与它的输入视图，不含没有执行的成员组。"""
        found = [(f"{BASELINE}/{name}", view) for name, view in self.baselines.items()]
        for p in self.active:
            kinds = ["", *(["debate/"] if p.debate else []), *(["repeat/"] if p.repeat_control else [])]
            names = [f"single/{m.member_id}" for m in p.members] + [f"{k}{_label(r)}" for r in p.rules for k in kinds]
            found += [(f"{p.name}/{x}", p.view) for x in names]
        if len(dict(found)) != len(found):
            raise ValueError("不同方法的结果名相同")
        return dict(found)


def load_design(row: dict) -> Design:
    return _build(Design, row)


@dataclass(frozen=True)
@strict
class Sample:
    """同一事件同一次决策的各个输入视图。没有标签。"""

    sample_id: str
    group_id: str  # 同一合约、同一站日、同一赛事取同一个值
    tasks: Mapping[str, Task]

    def __post_init__(self):
        _freeze(self, "tasks")
        same = {(t.sample_id, t.request.environment, t.request.event_ticker, t.request.markets, t.request.decision_time_ns, t.states, t.rules_version, t.deadline_ns, t.forward) for t in self.tasks.values()}
        if not self.group_id or len(same) != 1 or next(iter(same))[0] != self.sample_id:
            raise ValueError("各视图须同属一个样本，只有输入特征可以不同")


@dataclass(frozen=True)
class Pin:
    """运行时固定的样本内容：环境、分组，与各输入视图的任务摘要。摘要含状态表、规则版本、快照与请求。"""

    environment: str
    group_id: str
    tasks: Mapping[str, str]

    @classmethod
    def of(cls, s: Sample) -> "Pin":
        return cls(_request(s).environment, s.group_id, {view: t.digest for view, t in sorted(s.tasks.items())})


@dataclass(frozen=True)
class Record:
    """一个样本在一种方法下的结果。"""

    sample_id: str
    arm: str
    answer: Prediction | Abstention | None  # 投票没有概率，恒为空
    choice: str | None  # 分类结论；平票或放弃为空
    reason: str | None  # 没有结论的原因
    available_at_ns: int | None  # 结果可用的时刻；放弃则为空
    latency_ns: int | None
    calls: int  # 实际派发的次数
    known_cost_micro_usd: int
    unknown_cost_calls: int
    planned: int
    valid: int
    failures: Mapping[str, int]  # 没有有效作答的成员，按原因计数
    votes: Mapping[str, int] | None
    disagreement: float | None
    spread: float | None
    reads_market_price: bool
    view: str = ""  # 实际使用的输入视图
    planned_calls: int = 0  # 走完全部轮次时的次数
    calls_over_debate: int | None = None  # 独立重复比同一样本的辩论实际多用的次数，其余方法为空


@dataclass(frozen=True)
class Transcript:
    """一组成员在一个样本上的完整经过，供审计。"""

    sample_id: str
    panel: str
    initial: Phase
    debate: Debate | None
    replicas: tuple[Phase, ...]


@dataclass(frozen=True)
class Run:
    design: Design
    records: tuple[Record, ...]
    transcripts: tuple[Transcript, ...]
    samples: Mapping[str, Pin]  # 评分时须给出完全相同的样本


def run(design: Design, samples: Sequence[Sample], models: Mapping[str, ProbabilityModel], agents: Mapping[str, Agent] | None, egress: Egress | None, *, receipts: Receipts | None = None, mapper: Callable = map) -> Run:
    """逐样本作答。成员有工具时须给出执行器登记用的 receipts。大模型关闭时不触碰 agents 与 egress，只有传统基准。"""
    samples = sorted(samples, key=lambda s: (_request(s).decision_time_ns, s.sample_id))  # 总预算按决策先后使用，与编号无关
    if not samples or len({s.sample_id for s in samples}) != len(samples):
        raise ValueError("样本为空或重复")
    pins = {s.sample_id: Pin.of(s) for s in samples}
    _environment(pins)  # 在任何预测、调用与预留预算之前
    decisions = [(m.ticker, _request(s).decision_time_ns) for s in samples for m in _request(s).markets]
    if len(set(decisions)) != len(decisions):
        raise ValueError("同一市场的同一次决策出现在多个样本中")
    if missing := sorted({(s.sample_id, v) for s in samples for v in design.arms().values() if v not in s.tasks}):
        raise ValueError(f"样本缺少输入视图: {missing[:5]}")
    if missing := sorted(set(design.baselines) - set(models)):
        raise ValueError(f"缺少基准模型: {missing}")
    council = Council(agents, egress, CallBudget(design.calls_per_sample, design.calls_total), receipts=receipts, require_evidence=design.require_evidence, mapper=mapper) if design.llm_enabled else None
    records, transcripts = [], []
    for s in samples:
        for name, view in design.baselines.items():
            records.append(replace(_baseline(design, name, s.tasks[view], models[name]), view=view))
        for plan in design.active:
            found, transcript = _panel(design, plan, s.tasks[plan.view], council)
            records += found
            transcripts.append(transcript)
    return Run(design, tuple(records), tuple(transcripts), pins)


def _request(s: Sample) -> PredictionRequest:
    """各视图只有输入特征不同，环境、市场与决策时刻取任一视图即可。"""
    return next(iter(s.tasks.values())).request


def _environment(pins: Mapping[str, Pin]) -> str:
    """整批样本的唯一环境，没有标签的也算在内。"""
    found = {p.environment for p in pins.values()}
    if len(found) != 1:
        raise ValueError(f"不同环境的样本不能放在一批: {sorted(found)}")
    return found.pop()


def _baseline(design: Design, name: str, task: Task, model: ProbabilityModel) -> Record:
    answer = model.predict(task.request)
    answer.check(task.request)
    given = isinstance(answer, Prediction)
    at = task.request.decision_time_ns if given else None
    return Record(task.sample_id, f"{BASELINE}/{name}", answer, _choice(task, answer), None if given else answer.reason, at, 0 if given else None, 0, 0, 0, 1, int(given), {}, None, None, None, _priced(design, task, ()))


def _panel(design: Design, plan: PanelPlan, task: Task, council: Council) -> tuple[list[Record], Transcript]:
    first = council.ask(task, plan.members, plan.answer_timeout_ns, scope=plan.name)
    debate = council.debate(task, plan.members, first, plan.debate) if plan.debate else None
    replicas = tuple(council.ask(task, plan.members, plan.answer_timeout_ns, replica=i, scope=plan.name) for i in range(1, 1 + 2 * plan.debate.rounds)) if plan.repeat_control else ()
    out, full = [], len(plan.members) * (1 + 2 * plan.debate.rounds) if plan.debate else 0
    spent = len(first.calls) + sum(len(p.calls) for p in debate.phases) if debate else 0

    def add(arm, rule, members, answers, phases, at, failed=None, *, planned=None, over=None):
        r = _record(design, f"{plan.name}/{arm}", rule, task, members, answers, phases, at, failed)
        out.append(replace(r, view=plan.view, planned_calls=len(members) if planned is None else planned, calls_over_debate=over))

    for m in sorted(plan.members, key=lambda m: m.member_id):
        mine = [a for a in first.answers if a.member_id == m.member_id]
        add(f"single/{m.member_id}", Rule(SINGLE), (m,), mine, [_only(first, m.member_id)], mine[0].finished_at_ns)
    for rule in plan.rules:
        add(_label(rule), rule, plan.members, first.answers, [first], first.closes_at_ns)
        if debate:
            final, phases = debate.final, [first, *debate.phases]
            add(f"debate/{_label(rule)}", rule, plan.members, final.answers if final else (), phases, final.closes_at_ns if final else None, None if final else f"debate_{debate.ended}", planned=full)
        if replicas:
            every = [first, *replicas]
            add(f"repeat/{_label(rule)}", rule, plan.members, [_averaged(task, m.member_id, every) for m in plan.members], every, max(p.closes_at_ns for p in every), planned=full, over=sum(len(p.calls) for p in every) - spent)
    return out, Transcript(task.sample_id, plan.name, first, debate, replicas)


def _record(design, arm, rule, task, members, answers, phases, at, failed) -> Record:
    answer, votes, disagreement, spread = None, None, None, None
    if failed:
        answer = None if rule.name == MAX_VOTING else Abstention.answer(task.request, failed)
        choice, reason, valid, invalid = None, failed, 0, {m.member_id: failed for m in members}
    elif rule.name == MAX_VOTING:
        t = tally(rule, task, members, answers)
        choice, reason, valid, invalid, votes, disagreement = t.winner, t.reason, t.valid, t.invalid, t.votes, t.disagreement
    else:
        p = pool(rule, task, members, answers)
        answer, valid, invalid, spread = p.answer, p.valid, p.invalid, p.spread
        choice, reason = _choice(task, answer), answer.reason if isinstance(answer, Abstention) else None
        if rule.name == SINGLE and answers[0].statement:  # 只给类别的成员没有概率，但仍有分类结论
            choice = vote(answers[0].statement)
    usable = choice is not None or isinstance(answer, Prediction)
    calls = [c.reply for p in phases for c in p.calls]
    costs = [0 if r and r.attempts == 0 else r.cost_micro_usd if r else None for r in calls]  # 没有发出的调用没有费用
    return Record(
        task.sample_id, arm, answer, choice, reason, at if usable else None, at - task.request.decision_time_ns if usable else None, len(calls),
        sum(c for c in costs if c is not None), costs.count(None), len(members), valid, dict(sorted(Counter(invalid.values()).items())), votes, disagreement, spread, _priced(design, task, members),
    )  # fmt: skip


def _only(phase: Phase, member_id: str) -> Phase:
    return replace(phase, answers=(), calls=tuple(c for c in phase.calls if c.member_id == member_id))


def _averaged(task: Task, member_id: str, phases: Sequence[Phase]) -> Answer:
    """一位成员多次独立作答合成一份，仍只有一票。有效次数须过半，不足则写出现过的原因。"""
    mine = [a for p in phases for a in p.answers if a.member_id == member_id]
    found = [a.statement for a in mine if a.status == OK]
    if 2 * len(found) <= len(mine):
        return Answer(member_id, min(a.status for a in mine if a.status != OK))
    cited = tuple(sorted({e for s in found for e in s.evidence_ids}))
    dists = [s.probabilities for s in found if s.probabilities is not None]
    if 2 * len(dists) > len(mine):
        total = math.fsum(x for p in dists for x in p.values())
        return Answer(member_id, OK, Statement(probabilities={s.name: math.fsum(p[s.name] for p in dists) / total for s in task.states}, evidence_ids=cited))
    top = Counter(v for s in found if (v := vote(s)) is not None).most_common(2)
    if not top or len(top) == 2 and top[0][1] == top[1][1]:
        return Answer(member_id, "internal_tie")
    return Answer(member_id, OK, Statement(choice=top[0][0], evidence_ids=cited))


def _choice(task: Task, answer: Prediction | Abstention) -> str | None:
    """概率最高的状态。基准的状态名与任务可以不同，因此按支付归并后再比。"""
    if isinstance(answer, Abstention):
        return None
    mass: dict[str, float] = {s.name: 0.0 for s in task.states}
    for s in answer.states:
        name = next(x.name for x in task.states if x.abnormal) if s.abnormal else task.state_of(set(s.yes_markets))
        if name is None:
            return None
        mass[name] += s.probability
    total = math.fsum(mass.values())
    return vote(Statement(probabilities={k: min(1.0, v / total) for k, v in mass.items()}))


def _priced(design: Design, task: Task, members: Sequence[Member]) -> bool:
    names = {f.name for f in task.request.features if f.value is not None} | {t for m in members for t in m.tools}
    return not names.isdisjoint(design.market_price_inputs)


def _label(rule: Rule) -> str:
    extra = (["majority"] if rule.strict_majority else []) + (["weighted"] if rule.weights else []) + ([f"min{rule.min_valid}"] if rule.min_valid is not None else [])
    return "-".join([rule.name, *extra])


# ---- 以下才接触标签 ----


@dataclass(frozen=True)
class ArmReport:
    samples: int
    unsettled: int  # 尚无标签，仍在各项比例的分母里
    abstained: Mapping[str, int]  # 没有结论的样本，按原因计数
    failures: Mapping[str, int]  # 没有有效作答的成员次数，按原因计数，含超时
    partial: int  # 有结论但人数不全的样本
    decided: int  # 能判分类的样本：已结算且有分类结论，平票不算
    correct: int
    forecast: ForecastReport | None  # 投票恒为空。其中的 coverage 只以送去评分的市场为分母，不含未结算的
    note: str | None  # 概率评分缺失的原因
    answered: int  # 有结论或概率的样本，与有无标签无关
    answered_settled: int  # 其中已结算的样本。只说明既有作答又有结果，不保证能判分类或能算概率分，那两项看 decided 与 scored_samples
    answer_rate: float  # 以下各项比例的分母都是 samples，投票与概率方法口径相同
    settled_rate: float
    answered_settled_rate: float
    decided_rate: float
    scored_samples: int | None  # 能算概率分的样本：至少一个市场有概率评分。投票恒为空
    scored_rate: float | None
    markets: int  # 全部市场数，是 scored_markets 的分母，不能与按样本计的比例相比
    scored_markets: int | None  # 有概率评分的市场数，异常结算不评分；投票恒为空
    disagreement: float | None
    spread: float | None
    calls: int
    known_cost_micro_usd: int
    unknown_cost_calls: int  # 费用未知的调用次数，不当作免费
    latency_ns: Mapping[str, int]
    reads_market_price: bool
    planned_calls: int
    calls_over_debate: int | None  # 独立重复比辩论实际多用的总次数。不为零时，两者之差不是等成本比较
    uneven_samples: int | None  # 其中两者次数不同的样本数


@dataclass(frozen=True)
class DebateStats:
    samples: int  # 走完或提前一致的样本
    ended: Mapping[str, int]
    settled: int  # 其中已有结果的样本，以下三项只在这些样本上计
    to_correct: int  # 由错改对的成员票。前后都须有票；平票、只弃权或作答无效都算没有票
    to_wrong: int
    converged_wrong: int  # 原本至少投了两个不同的状态，辩论后全员投同一个错误状态
    changed_votes: int  # 前后都有票且不同
    gained_votes: int  # 原本没有票，辩论后有
    lost_votes: int  # 原本有票，辩论后没有
    spread_before: float | None
    spread_after: float | None


@dataclass(frozen=True)
class Common:
    """各方法都能评价的共同部分。各方法自己的正确数与评分来自不同子集，横向比较只能在这里。

    没有区间，且可能偏向容易作答的样本，只作描述。引用分数时须连同参加的方法与交集数量。
    """

    samples: int  # 全部样本，decided 的分母
    decided_arms: tuple[str, ...]  # 至少有过一次分类结论的方法，其余不参加
    decided: int  # 已结算，且上述方法都有分类结论的样本
    decided_rate: float
    correct: Mapping[str, int]  # 各方法在这些样本上答对的次数
    markets: int  # 全部市场，scored 的分母
    scored_arms: tuple[str, ...]  # 至少给出过一次概率的方法，其余不参加
    scored: int  # 上述方法都有概率评分的市场
    scored_rate: float
    brier: Mapping[str, float]  # 各方法在这些市场上的平均值，没有共同市场时为空
    notes: tuple[str, ...]  # 不能据以比较的原因


@dataclass(frozen=True)
class Report:
    design_digest: str
    samples_digest: str  # 完整样本清单的版本：编号、分组与各视图的任务摘要
    environment: str
    exploratory: bool
    attempts: int  # 多重检验的次数：此前的比较加本次全部比较
    arms: Mapping[str, ArmReport]
    common: Common
    comparisons: Mapping[str, Comparison | None]  # 前者减后者，负值表示前者更好；独立块太少时为空
    debates: Mapping[str, DebateStats]
    repeated_models: Mapping[str, tuple[str, ...]] = field(default_factory=dict)  # 组内由同一模型担任的成员，票数并不独立


def evaluate(run: Run, samples: Sequence[Sample], labels: Mapping[str, tuple[Label, ...]], resampling: Resampling, *, alpha: float, exploratory: bool = False) -> Report:
    by_id, arms = {s.sample_id: s for s in samples}, {}
    if len(by_id) != len(samples) or set(by_id) != set(run.samples) or set(labels) - set(by_id):
        raise ValueError("样本或标签与运行不符")
    if changed := sorted(k for k, s in by_id.items() if Pin.of(s) != run.samples[k]):
        raise ValueError(f"样本的分组、状态表、规则、快照或输入与运行时不同: {changed[:5]}")
    environment, views = _environment(run.samples), run.design.arms()
    if Counter((r.sample_id, r.arm, r.view) for r in run.records) != Counter((s, arm, v) for s in by_id for arm, v in views.items()):
        raise ValueError("结果与设计不符：每种方法在每个样本上须恰有一行，且使用设计指定的输入视图")
    if Counter((t.sample_id, t.panel) for t in run.transcripts) != Counter((s, p.name) for s in by_id for p in run.design.active):
        raise ValueError("执行经过与设计不符：每个成员组在每个样本上须恰有一份")
    for r in run.records:
        arms.setdefault(r.arm, []).append(r)
        if r.answer is not None:
            r.answer.check(by_id[r.sample_id].tasks[r.view].request)  # 没有标签的也核对
    used = [by_id[r.sample_id].tasks[r.view] for r in run.records]
    unproven = any(t.request.exploratory for t in used) or any(x.tier == "V3" for xs in labels.values() for x in xs)
    if unproven and not exploratory:
        raise ValueError("含历史补算或未证实的输入，须显式声明探索")
    truth = {k: _truth(by_id[k], v) for k, v in labels.items()}
    scores: dict[str, ScoreSet] = {}
    for arm, rows in arms.items():
        pairs = [(TrainingExample(by_id[r.sample_id].tasks[r.view].request, labels[r.sample_id], by_id[r.sample_id].group_id), r.answer) for r in rows if r.answer is not None and r.sample_id in labels]
        if pairs:
            scores[arm] = score(pairs)
    wanted = _comparisons(run.design, scores)
    attempts = max(1, run.design.prior_attempts + len(wanted))
    compared = {}
    for a, b in wanted:
        try:
            compared[f"{a} vs {b}"] = compare(scores[a], scores[b], resampling, alpha=alpha, attempts=attempts, exploratory=exploratory)
        except TooFewBlocks:
            compared[f"{a} vs {b}"] = None
    return Report(
        run.design.digest, digest(run.samples), environment, unproven, run.design.prior_attempts + len(wanted),
        {arm: _arm(rows, by_id, truth, scores.get(arm), resampling, alpha, attempts) for arm, rows in arms.items()}, _common(arms, by_id, truth, scores), compared,
        {p.name: _debate(run, p, by_id, truth) for p in run.design.active if p.debate}, {p.name: x for p in run.design.panels if (x := _repeated(p))},
    )  # fmt: skip


def _comparisons(design: Design, scores: Mapping[str, ScoreSet]) -> list[tuple[str, str]]:
    ref = f"{BASELINE}/{design.reference}"
    pairs = [(a, ref) for a in scores if a != ref] if design.reference else []
    for p in design.panels:
        for r in p.rules:
            if r.name == MEAN:
                name, debated = f"{p.name}/{_label(r)}", f"{p.name}/debate/{_label(r)}"
                pairs += [(debated, name), (debated, f"{p.name}/repeat/{_label(r)}")]
    return [(a, b) for a, b in pairs if a in scores and b in scores]


def _common(arms: Mapping[str, list[Record]], by_id, truth, scores: Mapping[str, ScoreSet]) -> Common:
    choices = {arm: {r.sample_id: r.choice for r in rows if r.choice is not None} for arm, rows in arms.items()}
    choices = {arm: found for arm, found in sorted(choices.items()) if found}
    decided = [s for s in truth if choices and all(s in found for found in choices.values())]
    priced = sorted(arm for arm, rows in arms.items() if any(isinstance(r.answer, Prediction) for r in rows))
    rows = {arm: {(r.ticker, r.decision_time_ns): r for r in scores[arm].rows} if arm in scores else {} for arm in priced}
    shared = sorted(set.intersection(*(set(x) for x in rows.values()))) if rows else []
    markets = sum(len(_request(s).markets) for s in by_id.values())
    notes = [f"{kind}：{'没有共同部分' if len(xs) > 1 else '只有一种方法参加，不构成比较' if xs else '没有方法参加'}" for kind, xs, n in (("分类", choices, decided), ("概率", priced, shared)) if len(xs) < 2 or not n]
    return Common(
        len(by_id), tuple(choices), len(decided), len(decided) / len(by_id), {arm: sum(found[s] == truth[s] for s in decided) for arm, found in choices.items()},
        markets, tuple(priced), len(shared), len(shared) / markets, {arm: math.fsum(x[k].brier for k in shared) / len(shared) for arm, x in rows.items()} if shared else {}, tuple(notes),
    )  # fmt: skip


def _arm(rows: list[Record], by_id, truth, scores: ScoreSet | None, resampling, alpha, attempts) -> ArmReport:
    forecast, note = None, None
    if all(r.answer is None for r in rows):
        note = "投票没有概率，只有分类统计"
    elif scores is None:
        note = "没有已结算的样本"
    else:
        try:
            forecast = evaluate_forecast(scores, resampling, alpha=alpha, attempts=attempts)
        except TooFewBlocks:
            note = f"独立块太少，证据不足（已打分 {len(scores.rows)} 个市场）"
    decided = [r for r in rows if r.choice is not None and r.sample_id in truth]
    markets = sum(len(by_id[r.sample_id].tasks[r.view].request.markets) for r in rows)
    usable = [r for r in rows if r.available_at_ns is not None]
    voting = all(r.answer is None for r in rows)
    priced = {(x.ticker, x.decision_time_ns) for x in scores.rows} if scores else set()
    scored = sum(any((m.ticker, q.decision_time_ns) in priced for m in q.markets) for r in rows for q in [by_id[r.sample_id].tasks[r.view].request])
    settled, both = (sum(r.sample_id in truth for r in xs) for xs in (rows, usable))
    over = [r.calls_over_debate for r in rows if r.calls_over_debate is not None]
    failures = Counter()
    for r in rows:
        failures.update(r.failures)
    return ArmReport(
        samples=len(rows), unsettled=sum(r.sample_id not in truth for r in rows), abstained=dict(sorted(Counter(r.reason or "tie" for r in rows if r.available_at_ns is None).items())),
        failures=dict(sorted(failures.items())), partial=sum(r.valid < r.planned for r in usable), decided=len(decided), correct=sum(r.choice == truth[r.sample_id] for r in decided),
        forecast=forecast, note=note, answered=len(usable), answered_settled=both, answer_rate=len(usable) / len(rows), settled_rate=settled / len(rows), answered_settled_rate=both / len(rows), decided_rate=len(decided) / len(rows),
        scored_samples=None if voting else scored, scored_rate=None if voting else scored / len(rows), markets=markets, scored_markets=None if voting else len(priced),
        disagreement=_mean([r.disagreement for r in rows]), spread=_mean([r.spread for r in rows]), calls=sum(r.calls for r in rows), known_cost_micro_usd=sum(r.known_cost_micro_usd for r in rows),
        unknown_cost_calls=sum(r.unknown_cost_calls for r in rows), latency_ns=_quantiles([r.latency_ns for r in usable]), reads_market_price=any(r.reads_market_price for r in rows),
        planned_calls=sum(r.planned_calls for r in rows), calls_over_debate=sum(over) if over else None, uneven_samples=sum(x != 0 for x in over) if over else None,
    )  # fmt: skip


def _debate(run: Run, plan: PanelPlan, by_id, truth) -> DebateStats:
    n, ended, before, after = Counter(), Counter(), [], []
    for t in run.transcripts:
        if t.panel != plan.name:
            continue
        ended[t.debate.ended] += 1
        if t.debate.final is None:
            continue
        n["samples"] += 1
        task = by_id[t.sample_id].tasks[plan.view]
        old, new = ({a.member_id: a.statement for a in p.answers if a.statement} for p in (t.initial, t.debate.final))
        before.append(_spread(task, old))
        after.append(_spread(task, new))
        every = [tuple(vote(x[m.member_id]) if m.member_id in x else None for x in (old, new)) for m in plan.members]
        votes = [(a, b) for a, b in every if a is not None and b is not None]
        n["changed"] += sum(a != b for a, b in votes)
        n["gained"] += sum(a is None and b is not None for a, b in every)
        n["lost"] += sum(a is not None and b is None for a, b in every)
        if t.sample_id not in truth:
            continue
        n["settled"] += 1
        right = truth[t.sample_id]
        n["correct"] += sum(a != right == b for a, b in votes)
        n["wrong"] += sum(a == right != b for a, b in votes)
        one, two = {a for a, _ in every} - {None}, {b for _, b in every}
        n["converged"] += len(one) > 1 and len(two) == 1 and not two & {right, None}
    return DebateStats(n["samples"], dict(sorted(ended.items())), n["settled"], n["correct"], n["wrong"], n["converged"], n["changed"], n["gained"], n["lost"], _mean(before), _mean(after))


def _truth(sample: Sample, labels: tuple[Label, ...]) -> str:
    """结果所在的状态。状态表没有这一组支付时报错：说明状态表不完备，不能悄悄当作答错。"""
    task = next(iter(sample.tasks.values()))
    if any(x.result == "scalar" for x in labels):
        return next(s.name for s in task.states if s.abnormal)
    state = task.state_of({x.ticker for x in labels if x.result == "yes"})
    if state is None:
        raise ValueError(f"{sample.sample_id} 的结果不在状态表中")
    return state


def _spread(task: Task, found: Mapping[str, Statement]) -> float | None:
    dists = [s.probabilities for s in found.values() if s.probabilities is not None]
    return max(max(p[s.name] for p in dists) - min(p[s.name] for p in dists) for s in task.states) if dists else None


def _repeated(plan: PanelPlan) -> tuple[str, ...]:
    count = Counter((m.provider, m.model_id) for m in plan.members)
    return tuple(sorted(m.member_id for m in plan.members if count[m.provider, m.model_id] > 1))


def _mean(values: Sequence[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return math.fsum(known) / len(known) if known else None


def _quantiles(values: Sequence[int]) -> dict[str, int]:
    """最近秩分位数。"""
    ranked = sorted(values)
    return {f"p{q}": ranked[max(0, math.ceil(q * len(ranked) / 100) - 1)] for q in (50, 90, 99)} if ranked else {}


def _build(kind, value):
    """严格读取配置：多出的项、缺少的必填项与类型不符都拒绝；有默认值的项可以省略。"""
    origin, args = get_origin(kind), get_args(kind)
    if origin is UnionType:
        return None if value is None else _build(next(k for k in args if k is not type(None)), value)
    if origin is tuple:
        if not isinstance(value, list):
            raise ValueError(f"{value!r} 应为数组")
        return tuple(_build(args[0], v) for v in value)
    if origin is Mapping:
        if not isinstance(value, dict):
            raise ValueError(f"{value!r} 应为对象")
        return {k: _build(args[1], v) for k, v in value.items()}
    if is_dataclass(kind):
        hints = get_type_hints(kind)
        required = {f.name for f in fields(kind) if f.default is MISSING and f.default_factory is MISSING}
        if not isinstance(value, dict) or set(value) - set(hints) or required - set(value):
            raise ValueError(f"{kind.__name__} 字段不符: {sorted(set(value) - set(hints) | required - set(value)) if isinstance(value, dict) else value!r}")
        return kind(**{k: _build(hints[k], v) for k, v in value.items()})
    return value  # 基本类型由各类构造时核对
