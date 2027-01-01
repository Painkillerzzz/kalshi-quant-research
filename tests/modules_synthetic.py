"""策略模块测试共用的合成样本与小模块。全部可手算，不代表任何真实市场。"""

from dataclasses import dataclass, field

from kqr.models.interface import Feature, MarketTerms, PredictionRequest
from kqr.modules.graph import GraphInput, GraphSpec, Link, NodeSpec, Registry, RunSpec
from kqr.modules.types import Distribution, Envelope, ModuleSpec, Port, Result, StateDef, Subject

ENV, T, MS = "synthetic", 1_000_000_000_000, 1_000_000
YES_NO = lambda ticker: (StateDef("yes", (ticker,)), StateDef("no"), StateDef("abnormal", abnormal=True))  # noqa: E731


def request(name="A", *, at=T, definition="v1", value=1.0, env=ENV):
    terms = MarketTerms(f"{name}-1", f"{definition}-{name}", "greater", "1", None, "degF", at + 10**12, f"def-{name}", "V1", at - 5)
    return PredictionRequest(env, "SYN", name, (terms,), at, "f1", (Feature("x", value, None, (f"x-{name}",), at - 1, "V1"),))


def subject(name="A", **kw):
    r = request(name, **kw)
    return Subject.of(r, f"sample-{name}-{r.decision_time_ns}", YES_NO(f"{name}-1"))


def dist(s, p):
    return Distribution(s.table_sha256, {"yes": p, "no": 1 - p, "abnormal": 0.0})


@dataclass(frozen=True)
class Fixed:
    """给出写定的 P(YES)。"""

    params: dict
    calls: list = field(default_factory=list, compare=False)

    @property
    def spec(self):
        return ModuleSpec("fixed", "1", self.params, (Port("request", "features"),), "distribution")

    def run(self, inputs, ctx):
        self.calls.append(ctx.node)
        return Result.ok(dist(ctx.subject, float(self.params["p"])), evidence_ids=(f"x-{ctx.subject.event_ticker}",))


@dataclass(frozen=True)
class Mean:
    params: dict
    cross: bool = False

    @property
    def spec(self):
        name = "mean_cross" if self.cross else "mean"
        return ModuleSpec(name, "1", self.params, (Port("members", "distribution", many=True, tolerant=True, cross=self.cross),), "distribution")

    def run(self, inputs, ctx):
        good = [r.envelope.payload.probabilities for r in inputs["members"] if r.envelope.ok]
        return Result.ok(Distribution(ctx.subject.table_sha256, {k: sum(p[k] for p in good) / len(good) for k in good[0]}))


@dataclass(frozen=True)
class Label:
    """取概率最高的状态，输出类别票。"""

    params: dict

    spec = ModuleSpec("label", "1", {}, (Port("p", "distribution"),), "choice")

    def run(self, inputs, ctx):
        from kqr.modules.types import Choice

        p = inputs["p"][0].envelope.payload.probabilities
        best = max(p, key=p.get)
        return Result.ok(Choice(ctx.subject.table_sha256, best, {best: 1}, 1))


def registry(**extra):
    r = Registry()
    r.add("fixed", "1", Fixed)
    r.add("mean", "1", Mean)
    r.add("mean_cross", "1", lambda params: Mean(params, cross=True))
    r.add("label", "1", Label)
    for name, factory in extra.items():
        r.add(name, "1", factory)
    return r


def leaf(node_id, p=0.5, source="input:request", **kw):
    return NodeSpec(node_id, "fixed", "1", {"p": str(p)}, (Link("request", source),), **kw)


def mean(node_id, *sources, min_valid=1, **kw):
    return NodeSpec(node_id, "mean", "1", {}, tuple(Link("members", s) for s in sources), min_valid={"members": min_valid}, **kw)


def graph(*nodes, output=None, graph_id="g", scopes=("event",), inputs=(GraphInput("request", "features"),), **kw):
    return GraphSpec(graph_id, "1", scopes, inputs, nodes, output or nodes[-1].node_id, **kw)


def given(r, s, **kw):
    return Envelope.given(r, s, evidence_ids=tuple(sorted(r.evidence_ids)), sources=("syn",), available_at_ns=r.decision_time_ns - 1, **kw)


def run_spec(**kw):
    s, r = subject(), request()
    return RunSpec(**({"run_id": "run", "subjects": {"event": s}, "inputs": {"request": given(r, s)}, "deadline_ns": T + 1000 * MS, "snapshot_id": "snap", "seed": 1} | kw))
