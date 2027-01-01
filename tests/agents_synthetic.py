"""多智能体测试用的合成任务与替身。全部数值为虚构。"""

from dataclasses import replace

from kqr.agents.types import Answer, Member, Reply, StateDef, Statement, Task
from kqr.models.interface import Feature, MarketTerms, PredictionRequest

S = 10**9
T0 = 1_000_000 * S
CLOSE = T0 + 600 * S
BINARY = (StateDef("yes", ("E-A",)), StateDef("no"), StateDef("abnormal", abnormal=True))
BUCKETS = (StateDef("low", ("E-L",)), StateDef("mid", ("E-M",)), StateDef("high", ("E-H",)), StateDef("gap"), StateDef("abnormal", abnormal=True))


def terms(ticker, close=CLOSE):
    return MarketTerms(ticker, "sha", "greater", "1", None, "USD", close, f"def-{ticker}", "V1", T0 - S)


def task(sample="s1", *, states=BINARY, deadline=T0 + 120 * S, event="E", env="synthetic", exploratory=False, forward=False, features=None, sources=None, t0=T0):
    tickers = [m.replace("E-", f"{event}-") for s in states for m in s.yes_markets]
    states = tuple(StateDef(s.name, tuple(m.replace("E-", f"{event}-") for m in s.yes_markets), s.abnormal) for s in states)
    features = (Feature("gap", 1.0, evidence_ids=("idx",), available_at_ns=t0 - S, tier="V1"),) if features is None else features
    request = PredictionRequest(env, "SER", event, tuple(terms(t, CLOSE + t0 - T0) for t in tickers), t0, "f1", features, exploratory)
    return Task(f"task-{sample}", sample, request, states, "rules-1", deadline, "snap-1", sources or {e: "synthetic" for e in request.evidence_ids}, forward)


def member(name, **kw):
    return Member(**{"member_id": name, "provider": "fixture", "model_id": f"model-{name}", "model_version": "1", "prompt_version": "p1", "knowledge_cutoff_ns": T0 - 100 * S, "sources": ()} | kw)


def says(name, value, status="ok"):
    """一位成员的有效作答：数值为 P(YES)，文本为纯分类票，映射为完整分布。"""
    if status != "ok":
        return Answer(name, status)
    if isinstance(value, str):
        return Answer(name, "ok", Statement(choice=value))
    probabilities = value if isinstance(value, dict) else {"yes": value, "no": 1 - value, "abnormal": 0.0}
    return Answer(name, "ok", Statement(probabilities=probabilities))


class Scripted:
    """按阶段返回预先写好的内容。delay 为任务时间线上的耗时。"""

    def __init__(self, *payloads, delay=5 * S, **reply):
        self.payloads, self.delay, self.reply, self.turns = list(payloads), delay, reply, []

    def act(self, turn):
        self.turns.append(turn)
        if turn.phase == "challenge":
            payload = {"challenges": [{"target": p.alias, "point": "依据不足", "evidence_ids": ["idx"]} for p in turn.peers]}
        else:
            payload = self.payloads[min(turn.round, len(self.payloads) - 1)]
        if isinstance(payload, Exception):
            raise payload
        if isinstance(payload, (int, float)):
            payload = {"probabilities": {"yes": payload, "no": 1 - payload, "abnormal": 0.0}, "evidence_ids": ["idx"]}
        return Reply(**{"turn_digest": turn.digest(), "status": "ok", "payload": payload, "started_at_ns": turn.opens_at_ns, "finished_at_ns": turn.opens_at_ns + self.delay, "cost_micro_usd": 0} | self.reply)


class Tooled(Scripted):
    """首轮与修订时先用一次工具，经执行器登记后引用回执。cite 为假则用了却不说。"""

    def __init__(self, receipts, *, source="synthetic", available_at=T0 - S, returned_after=S, cite=True, p=0.6, tool="book"):
        super().__init__(p)
        self.receipts, self.source, self.available_at, self.returned_after, self.cite, self.tool = receipts, source, available_at, returned_after, cite, tool
        self.issued = []

    def act(self, turn):
        reply = super().act(turn)
        if turn.phase == "challenge":
            return reply
        at = turn.opens_at_ns + self.returned_after
        self.issued.append(self.receipts.record(turn, self.tool, {"q": "depth"}, {"bid": "0.40"}, self.source, available_at_ns=self.available_at, returned_at_ns=at))
        return replace(reply, payload=reply.payload | {"evidence_ids": [self.issued[-1].evidence_id]}) if self.cite else reply
