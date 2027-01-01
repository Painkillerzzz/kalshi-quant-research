"""真实推理入口接成策略模块：三个合成域 × 表格与 PyTorch（CPU）。只证明接入，不说明预测能力。"""

from dataclasses import replace

import pytest
from learn_samples import HAVE, needs

from kqr.modules import record
from kqr.modules.adapters import PredictorModule, SliceRequest
from kqr.modules.entry import GraphModel
from kqr.modules.graph import GraphInput, GraphSpec, Link, NodeSpec, Registry, RunSpec, bind, compile_graph
from kqr.modules.run import Session
from kqr.modules.types import Distribution, Envelope, Frozen, ModuleSpec, Port, Result, SliceInput, StateDef, Subject
from kqr.modules.voting import MeanProbability

pytestmark = needs("numpy")
if HAVE["numpy"]:
    from kqr.learn.demo import DOMAINS, build, predictor, splits, train

MS = 1_000_000


class Even:
    """只读请求的对照：正常状态平分。"""

    def __init__(self, params):
        self.spec = ModuleSpec("even", "1", params, (Port("request", "features"),), "distribution")

    def run(self, inputs, ctx):
        normal = [s.name for s in ctx.subject.states if not s.abnormal]
        return Result.ok(Distribution(ctx.subject.table_sha256, {s.name: 0.0 if s.abnormal else 1 / len(normal) for s in ctx.subject.states}))


class Setup:
    def __init__(self, name, path):
        self.world = build(name, seed=0)
        self.fold = splits(self.world)[0]
        self.trained = train(self.world, self.fold, path, seed=3)
        self.artifact = replace(self.trained, ready_at_ns=self.trained.cutoff_ns)  # 样本在过去，假定模型在信息截止时即已训练完；版本不含这一时刻
        self.frozen = Frozen(self.trained.cutoff_ns, "synthetic")
        self.tests = [self.world.access.get(i) for i in sorted(self.fold.test)[:4]]

    def leaves(self, artifact=None, frozen=None, clock=None):
        p = predictor(self.world, artifact or self.artifact)
        p = replace(p, clock=clock) if clock else p
        found = Registry()
        found.add(p.model.model_id, p.model.version, lambda params: PredictorModule(p, params, frozen=frozen))
        for name, factory in (("slice_request", SliceRequest), ("even", Even), ("mean_probability", MeanProbability)):
            found.add(name, "1", factory)
        return found

    def plan(self, leaves, blend=False):
        a = self.artifact
        nodes = [NodeSpec("net", a.model_id, a.version, {}, (Link("slice", "input:slice"),))]
        if blend:
            nodes += [
                NodeSpec("asked", "slice_request", "1", {}, (Link("slice", "input:slice"),)), NodeSpec("even", "even", "1", {}, (Link("request", "asked"),)),
                NodeSpec("mean", "mean_probability", "1", {}, (Link("members", "net"), Link("members", "even")), min_valid={"members": 2}),
            ]  # fmt: skip
        return compile_graph(GraphSpec("learned", "1", ("event",), (GraphInput("slice", "slice"),), tuple(nodes), nodes[-1].node_id), leaves)

    def given(self, s):
        return SliceInput(s, self.world.universe[s.sample.sample_id], self.world.access.features)

    def table(self, s):
        return (*(StateDef(n, yes) for n, yes in self.world.outcomes(s)), StateDef("abnormal", abnormal=True))

    def run(self, s, **kw):
        x, t = self.given(s), s.sample.decision_time_ns
        subject = Subject.of(x.request, s.sample.sample_id, self.table(s))
        e = Envelope.given(x, subject, evidence_ids=tuple(x.request.evidence_ids), sources=(), available_at_ns=t)
        return RunSpec(**({"run_id": f"run-{s.sample.sample_id[:12]}", "subjects": {"event": subject}, "inputs": {"slice": e}, "deadline_ns": t + 1000 * MS, "snapshot_id": s.snapshot_id, "seed": 1} | kw))


@pytest.fixture(scope="module", params=[(d, p) for d in ("btc15m", "weather_high", "nba_game") for p in ("table", "deep")], ids="-".join)
def setup(request):
    if request.param[1] == "deep" and not HAVE["torch"]:
        pytest.skip("未安装可选依赖 torch")
    return Setup(*request.param)


def test_模块输出与直接调用逐值相同_记录可重放(setup, tmp_path):
    leaves = lambda: setup.leaves(frozen=setup.frozen)  # noqa: E731
    plan, direct, done = setup.plan(leaves()), predictor(setup.world, setup.artifact), []
    for s in setup.tests:
        o = Session(plan, setup.run(s).run_id).execute(setup.run(s))
        [(_, answer)] = direct([s])
        assert o.output.ok and not o.output.exploratory and o.output.requests == (setup.given(s).request.digest(),)
        assert dict(o.output.payload.probabilities) == {x.name: x.probability for x in answer.states}
        done.append(o)
    record.write(tmp_path / "r", plan, done)
    assert [o.sha256 for o in record.verify(tmp_path / "r", leaves())] == [o.sha256 for o in done]


def test_与只读请求的模型组合后可交给评估入口(setup):
    w, by_request = setup.world, {setup.given(s).request.digest(): s for s in setup.tests}
    plan = setup.plan(setup.leaves(frozen=setup.frozen), blend=True)
    find = lambda request: by_request[request.digest()]  # noqa: E731
    model = GraphModel(plan, feature_version=w.access.features.feature_version, table=lambda r: setup.table(find(r)), sources=(), snapshot_id=w.access.snapshot_id, budget_ns=MS, slices=lambda r: setup.given(find(r)))
    for s in setup.tests:
        request = setup.given(s).request
        answer = model.predict(request)
        answer.check(request)
        [(_, alone)] = predictor(w, setup.artifact)([s])
        normal = len(alone.states) - 1
        assert [x.probability for x in answer.states[:-1]] == pytest.approx([(x.probability + 1 / normal) / 2 for x in alone.states[:-1]])


def test_事后训练完的模型重放历史只能用于探索(setup):
    s = setup.tests[0]
    plan = setup.plan(setup.leaves(artifact=setup.trained))
    with pytest.raises(ValueError, match="冻结"):
        bind(plan, setup.run(s))
    assert Session(plan, setup.run(s).run_id).execute(setup.run(s, exploratory=True)).output.exploratory
    with pytest.raises(ValueError, match="训练完成"):
        setup.plan(setup.leaves(artifact=setup.trained, frozen=setup.frozen))
    early = min(setup.world.access.slices(), key=lambda x: x.sample.decision_time_ns)
    with pytest.raises(ValueError, match="决策之后"):
        bind(plan, setup.run(early, exploratory=True))  # 训练段的样本早于信息截止


def test_前向结果按声明的可用时刻判定(setup):
    s = setup.tests[0]
    t = s.sample.decision_time_ns
    for made, expected in ((t + MS, ("ok", None)), (t + 2 * MS, ("error", "not_yet_available"))):
        plan = setup.plan(setup.leaves(frozen=setup.frozen, clock=lambda made=made: made))
        e = Session(plan, setup.run(s).run_id, now=lambda: t + MS).execute(setup.run(s, mode="forward")).output
        assert (e.status, e.reason) == expected
