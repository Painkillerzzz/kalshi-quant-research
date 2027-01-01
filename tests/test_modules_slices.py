"""共享数据切片作为端口：请求由切片得出、绑定序列内容，深度模型经推理入口接入。只用合成数据与纯 Python 的小模型。"""

import json
from dataclasses import dataclass, replace

import pytest
from modules_synthetic import MS, graph, registry

from kqr.data.types import FeatureSet, FeatureSpec, PredictionRow, Sample, Sequence, SequenceSpec, Slice, Stamp, Step, UniverseRow, Value
from kqr.models.interface import Abstention, MarketTerms, ModelCard, Prediction, State
from kqr.modules import record
from kqr.modules.adapters import ModelModule, PredictorModule, SliceRequest
from kqr.modules.entry import GraphModel
from kqr.modules.graph import GraphInput, Link, NodeSpec, Permissions, RunSpec, bind, compile_graph
from kqr.modules.run import Session
from kqr.modules.types import Amount, Context, Envelope, Frozen, ModuleSpec, Port, Received, Result, SliceInput, StateDef, Subject
from kqr.modules.voting import MeanProbability
from kqr.replay.api import Clock

S = 10**9
T = 1_800_000_000 * S
GAP = FeatureSpec("gap", "fixed", "USD", "差", ("index",), places=2)
PATH = SequenceSpec("path", "source", 60 * S, 8, (FeatureSpec("price", "fixed", "USD", "价", ("book",), places=2),))
SET = FeatureSet("unit-seq", "1", (GAP,), (PATH,))
TABLE = lambda _=None: (StateDef("yes", ("M1",)), StateDef("no"), StateDef("abnormal", abnormal=True))  # noqa: E731
FROZEN = Frozen(T - S, "commit:1")


def stamp(at):
    return Stamp((f"raw:{at}",), "V1", at, received_at_ns=at)


def given_slice(prices=(10, 20, 40), *, event="E1", markets=("M1",), t=T, exploratory=False, **kw):
    sample = Sample("synthetic", "unit", ("event", event), t, "unit/1")
    steps = tuple(Step(t - (len(prices) - i) * S, (p,), (None,), stamp(t - (len(prices) - i) * S)) for i, p in enumerate(prices))
    terms = tuple(MarketTerms(m, "r1", "greater", "1", None, "USD", t + 10**12, f"def-{m}", "V1", t - 5) for m in markets)
    piece = Slice(sample, "snap", SET.feature_version, event, terms, (Value("gap", 100, stamp=stamp(t - S)),), (Sequence("path", steps),), exploratory)
    return SliceInput(**({"piece": piece, "row": UniverseRow(sample, "SYN", (event,), markets, event, ("book", "index")), "features": SET} | kw))


def subject_of(x):
    return Subject.of(x.request, x.piece.sample.sample_id, TABLE())


def envelope(x, s=None, **kw):
    return Envelope.given(x, s or subject_of(x), **({"evidence_ids": tuple(sorted(x.request.evidence_ids)), "sources": (), "available_at_ns": T} | kw))


@dataclass
class Model:
    weight: float = 0.001
    cutoff: int = T - 10 * S
    ready_at_ns: int = T - 5 * S
    exploratory: bool = False

    def card(self):
        return ModelCard("net", "1", "raw", SET.feature_version, self.cutoff, params_digest=str(self.weight), exploratory=self.exploratory)


class Net:
    """与推理入口 kqr.learn.predictions.Predictor 同形：一组切片进，逐个给出（预测记录, 应答）。读的是序列本身，不是它的摘要。"""

    def __init__(self, change=lambda row, answer: (row, answer), reason=None, **kw):
        self.model, self.change, self.reason, self.modes = Model(**kw), change, reason, []

    def __call__(self, slices, *, mode="offline"):
        self.modes.append(mode)
        out = []
        for s in slices:
            x = replace(given_slice(), piece=s, row=UniverseRow(s.sample, "SYN", (s.group_id,), tuple(m.ticker for m in s.terms), s.group_id, ("book", "index")))
            card, p = self.model.card(), sum(step.values[0] for step in s.sequences[0].steps) * self.model.weight
            states = (State("yes", p, ("M1",)), State("no", 1 - p), State("abnormal", 0.0, abnormal=True))
            answer = Abstention.answer(x.request, self.reason) if self.reason else Prediction.answer(x.request, card=card, states=states, intervals={"M1": (p, p)}, interval_level=None, evidence_ids=())
            row = PredictionRow(
                s.sample.sample_id, s.snapshot_id, s.feature_version, s.group_id, s.sample.decision_time_ns, s.group_id, "settlement", card.model_id, card.model_version, x.request.digest(), mode, T + 1,
                train_cutoff_ns=card.fit_time_ns, model_ready_at_ns=self.model.ready_at_ns, available_at_ns=T + 1 if mode == "forward" else None,
                states=() if self.reason else states, abstained=self.reason, exploratory=s.exploratory,
            )  # fmt: skip
            out.append(self.change(row, answer))
        return out


class Stat:
    """只读请求的统计模型。"""

    card = ModelCard("stat", "1", "raw", SET.feature_version, T - 10 * S)

    def predict(self, request):
        p = request.feature("gap").value / 10
        return Prediction.answer(request, card=self.card, states=(State("up", p, ("M1",)), State("down", 1 - p), State("odd", 0.0, abnormal=True)), intervals={"M1": (p, p)}, interval_level=None, evidence_ids=())


INPUT = (GraphInput("slice", "slice"),)
NET = NodeSpec("net", "net", "1", {}, (Link("slice", "input:slice"),))
BLEND = (
    NET,
    NodeSpec("asked", "slice_request", "1", {}, (Link("slice", "input:slice"),)),
    NodeSpec("stat", "stat", "1", {}, (Link("request", "asked"),)),
    NodeSpec("mean", "mean_probability", "1", {}, (Link("members", "net"), Link("members", "stat")), min_valid={"members": 2}),
)


def leaves(net=None, frozen=FROZEN):
    return registry(
        net=lambda params: PredictorModule(net or Net(), params, frozen=frozen), stat=lambda params: ModelModule(Stat(), params, frozen=frozen),
        slice_request=SliceRequest, mean_probability=MeanProbability,
    )  # fmt: skip


def plan(*nodes, net=None, frozen=FROZEN):
    return compile_graph(graph(*(nodes or (NET,)), inputs=INPUT), leaves(net, frozen))


def spec(x=None, **kw):
    x = x or given_slice()
    return RunSpec(**({"run_id": "run", "subjects": {"event": subject_of(x)}, "inputs": {"slice": envelope(x)}, "deadline_ns": T + 1000 * MS, "snapshot_id": "snap", "seed": 1} | kw))


def run(x=None, *nodes, net=None, **kw):
    return Session(plan(*nodes, net=net), "run").execute(spec(x, **kw)).output


# ---- 载荷 ----


def test_请求由切片得出_序列改变则不同():
    a, b = given_slice(), given_slice((10, 20, 41))
    assert a.request == a.piece.request(a.row, SET) and a.request.digest() != b.request.digest()
    assert envelope(a).requests == (a.request.digest(),)


def test_切片须完整且与登记相符():
    x = given_slice()
    with pytest.raises(ValueError, match="清单不一致"):
        replace(x, piece=replace(x.piece, values=()))
    with pytest.raises(ValueError, match="特征版本"):
        replace(x, features=replace(SET, version="2"))
    with pytest.raises(ValueError, match="样本全集"):
        replace(x, row=replace(x.row, group_id="other"))


def test_来源含切片登记的来源_不能少报():
    assert envelope(given_slice()).sources == ("book", "index")
    assert envelope(given_slice(), sources=("contract",)).sources == ("book", "contract", "index")


def test_切片不能当作另一个样本或事件():
    a, b = given_slice(), given_slice(event="E2")
    with pytest.raises(ValueError, match="样本"):
        bind(plan(), spec(a, inputs={"slice": envelope(b, subject_of(a))}))
    other = replace(subject_of(a), sample_id="other")
    with pytest.raises(ValueError, match="样本"):
        bind(plan(), spec(a, subjects={"event": other}, inputs={"slice": envelope(a, other)}))


def test_探索切片不能进入认证运行():
    x = given_slice(exploratory=True)
    assert envelope(x).exploratory
    with pytest.raises(ValueError, match="探索"):
        bind(plan(), spec(x))
    assert run(x, exploratory=True).exploratory


def test_切片与请求不能混接():
    with pytest.raises(ValueError, match="需要 features"):
        compile_graph(graph(NodeSpec("stat", "stat", "1", {}, (Link("request", "input:slice"),)), inputs=INPUT), leaves())


def test_同一切片换个输入名不算两份():
    class Pair:
        spec = ModuleSpec("pair", "1", {}, (Port("slices", "slice", many=True),), "slice")

        def __init__(self, params):
            pass

        def run(self, inputs, ctx):
            return Result.ok(inputs["slices"][0].envelope.payload)

    two = (GraphInput("a", "slice"), GraphInput("b", "slice"))
    p = compile_graph(graph(NodeSpec("pair", "pair", "1", {}, (Link("slices", "input:a"), Link("slices", "input:b"))), inputs=two), registry(pair=Pair))
    x = given_slice()
    with pytest.raises(ValueError, match="同一来源"):
        bind(p, spec(x, inputs={"a": envelope(x), "b": envelope(x, producer="again", available_at_ns=T - 1)}))


# ---- 推理入口 ----


def test_模型读到序列本身():
    a, b = run(), run(given_slice((10, 20, 41)))
    assert a.payload.probabilities["yes"] == pytest.approx(0.07) and b.payload.probabilities["yes"] == pytest.approx(0.071)
    assert a.requests == (given_slice().request.digest(),) and a.sources == ("book", "index") and not a.exploratory


def test_放弃照原因记录():
    e = run(net=Net(reason="stale"))
    assert (e.status, e.reason, e.payload) == ("abstained", "stale", None)


@pytest.mark.parametrize("change", [
    lambda row, a: (replace(row, snapshot_id="other"), a),
    lambda row, a: (replace(row, request_digest="0" * 64), a),
    lambda row, a: (replace(row, model_version="2"), a),
    lambda row, a: (replace(row, train_cutoff_ns=row.train_cutoff_ns - 1), a),
    lambda row, a: (replace(row, mode="out_of_fold", fold=0), a),
    lambda row, a: (row, replace(a, card=replace(a.card, model_version="2"))),
    lambda row, a: (row, replace(a, states=(State("yes", 0.07, ("M1",)), State("no", 0.92), State("abnormal", 0.01, abnormal=True)))),
    lambda row, a: (replace(row, states=(), abstained="x"), a),
])  # fmt: skip
def test_记录或应答不是由这份切片与模型得出即报错(change):
    assert (run(net=Net(change)).status, run(net=Net(change)).reason) == ("error", "ValueError")


def bounds(low, high, level=None):
    """同一份状态概率，行与应答各写各的区间。"""
    return {"intervals": (("M1", low, high),), "interval_level": level}, {"intervals": {"M1": (low, high)}, "interval_level": level}


ROW, ANSWER = bounds(0.05, 0.08, "0.9")


@pytest.mark.parametrize("row_kw, answer_kw, ok", [
    (ROW, ANSWER, True),
    (ROW, bounds(0.05, 0.09, "0.9")[1], False),
    (ROW, bounds(0.05, 0.08, "0.8")[1], False),
    (ROW, bounds(0.05, 0.08)[1], False),
    (ROW, {}, False),
    ({}, ANSWER, False),
    (bounds(0.07, 0.07)[0], {}, True),  # 没有给区间的与写成单点的相同
])  # fmt: skip
def test_记录与应答的区间和覆盖率须一致(row_kw, answer_kw, ok):
    x = given_slice((10, 20, 40))
    exact = {k: tuple((m, *(sum((10, 20, 40)) * 0.001,) * 2) for m, _, _ in v) if k == "intervals" and v[0][1:] == (0.07, 0.07) else v for k, v in row_kw.items()}
    e = run(x, net=Net(lambda row, a: (replace(row, **exact), replace(a, **answer_kw))))
    assert (e.status, e.reason) == (("ok", None) if ok else ("error", "ValueError"))


def test_逐样本须恰有一份结果():
    class Twice(Net):
        def __call__(self, slices, *, mode="offline"):
            return super().__call__(slices, mode=mode) * 2

    assert run(net=Twice()).status == "error"


def test_构造之后换了权重即报错():
    net = Net()
    session = Session(plan(net=net), "run")
    net.model.weight = 0.002
    assert session.execute(spec()).output.status == "error"


def test_训练切分的前提仍成立():
    """训练样本的决策都早于信息截止，截止不晚于决策，所以被预测的样本不可能参与过拟合。"""
    with pytest.raises(ValueError, match="决策之后"):
        bind(plan(net=Net(cutoff=T + 1, ready_at_ns=T + 1), frozen=None), spec(exploratory=True))
    with pytest.raises(ValueError, match="冻结"):
        bind(plan(frozen=None), spec())
    with pytest.raises(ValueError, match="训练完成"):
        PredictorModule(Net(ready_at_ns=FROZEN.at_ns + 1), frozen=FROZEN)
    with pytest.raises(ValueError, match="探索"):
        bind(plan(net=Net(exploratory=True)), spec())


def test_前向运行按前向方式推理():
    net, clock = Net(), iter(range(T, T + 100 * MS, MS))
    e = Session(plan(net=net), "run", now=lambda: next(clock)).execute(spec(mode="forward")).output
    assert e.ok and net.modes == ["forward"]


@pytest.mark.parametrize("reason", (None, "stale"))
@pytest.mark.parametrize("deadline_ms", (100, 1000))
def test_声明稍后才可用的前向结果不能提前使用(reason, deadline_ms):
    """结果已返回，记录却写着稍后才可用。这里不支持等待，一律记为错误，不进投票，也不进缓存。"""
    late = Net(lambda row, a: (replace(row, available_at_ns=T + 500 * MS), a), reason=reason)
    cache = {}
    forward = lambda net, name: Session(plan(NET, replace(BLEND[3], links=(Link("members", "net"),), min_valid={"members": 1}), net=net), name, now=lambda: T + MS, cache=cache).execute(spec(mode="forward", run_id=name, deadline_ns=T + deadline_ms * MS))  # noqa: E731
    for name in ("a", "b"):
        done = forward(late, name)
        assert (done.envelopes["net"].status, done.envelopes["net"].reason) == ("error", "not_yet_available")
        assert done.output.status == "abstained" and done.output.reason == "insufficient_valid:0/1"
    assert late.modes == ["forward"] * 2 and not any(e.module_id == "net" for e in cache.values())
    assert forward(Net(lambda row, a: (replace(row, available_at_ns=T + MS), a), reason=reason), "c").envelopes["net"].status == ("abstained" if reason else "ok")  # 恰在返回时可用


def test_超时先于可用时刻判定():
    late = Net(lambda row, a: (replace(row, available_at_ns=T + 500 * MS), a))
    clock = iter((T, T + 200 * MS, T + 200 * MS))
    e = Session(plan(net=late), "run", now=lambda: next(clock)).execute(spec(mode="forward", deadline_ns=T + 100 * MS)).output
    assert (e.status, e.reason) == ("expired", "deadline")


# ---- 快照 ----


def other_snapshot(x):
    return replace(x, piece=replace(x.piece, snapshot_id="B"))


def test_切片快照须是本次运行的快照_模型读取之前即拒绝():
    """只换快照，请求完全相同，所以不能凭请求发现。"""
    a, net = given_slice(), Net()
    b = other_snapshot(a)
    assert a.request == b.request
    with pytest.raises(ValueError, match="快照"):
        Session(plan(net=net), "run").execute(spec(b))
    model = GraphModel(plan(net=net), feature_version=SET.feature_version, table=TABLE, sources=(), snapshot_id="snap", budget_ns=MS, slices=lambda request: b)
    with pytest.raises(ValueError, match="快照"):
        model.predict(a.request)
    assert net.modes == []
    assert Session(plan(net=net), "run").execute(spec(b, snapshot_id="B")).output.ok  # 两边一致即可


def test_模块不能换出另一个快照的切片():
    class Swap:
        spec = ModuleSpec("swap", "1", {}, (Port("slice", "slice"),), "slice")

        def __init__(self, params):
            pass

        def run(self, inputs, ctx):
            return Result.ok(other_snapshot(inputs["slice"][0].envelope.payload))

    net, reg = Net(), registry(swap=Swap)
    reg.add("net", "1", lambda params: PredictorModule(net, params, frozen=FROZEN))
    p = compile_graph(graph(NodeSpec("swap", "swap", "1", {}, (Link("slice", "input:slice"),)), replace(NET, links=(Link("slice", "swap"),)), inputs=INPUT), reg)
    done = Session(p, "run").execute(spec())
    assert (done.envelopes["swap"].status, done.envelopes["swap"].reason, done.output.status) == ("error", "bad_output", "missing") and net.modes == []


def test_适配器单独使用时也核对快照():
    x, net = given_slice(), Net()
    b = other_snapshot(x)
    ctx = Context("r", "n", subject_of(x), T, T + MS, "snap", 1, Clock(T, 0, 1), "offline", Amount())
    with pytest.raises(ValueError, match="快照"):
        PredictorModule(net, frozen=FROZEN).run({"slice": (Received("input:slice", subject_of(b), envelope(b)),)}, ctx)
    assert net.modes == []


# ---- 组合 ----


def test_深度模型与统计模型共用一份切片_整图只依据一个请求():
    e = run(None, *BLEND)
    assert e.payload.probabilities["yes"] == pytest.approx((0.07 + 0.1) / 2) and e.requests == (given_slice().request.digest(),)


def test_组合图可以交给既有评估入口():
    x = given_slice()
    model = GraphModel(plan(*BLEND), feature_version=SET.feature_version, table=TABLE, sources=(), snapshot_id="snap", budget_ns=MS, slices=lambda request: x)
    answer = model.predict(x.request)
    answer.check(x.request)
    assert answer.states[0].probability == pytest.approx(0.085)
    with pytest.raises(ValueError, match="请求"):
        model.predict(given_slice((1, 2, 3)).request)
    with pytest.raises(ValueError, match="slices"):
        GraphModel(plan(*BLEND), feature_version=SET.feature_version, table=TABLE, sources=(), snapshot_id="snap", budget_ns=MS)


def test_切片的来源随结果继承_不能绕过外发许可():
    class Remote:
        spec = ModuleSpec("remote", "1", {}, (Port("p", "distribution"),), "distribution", capabilities=("external",), provider="p", frozen=FROZEN)

        def __init__(self, params):
            pass

        def run(self, inputs, ctx):
            raise AssertionError("不应运行")

    reg = leaves()
    reg.add("remote", "1", Remote)
    p = compile_graph(graph(NET, NodeSpec("remote", "remote", "1", {}, (Link("p", "net"),), limits=Amount(1)), inputs=INPUT), reg)
    e = Session(p, "run").execute(spec(permissions=Permissions(("external",), {"p": ("index",)}), limits=Amount(1))).output
    assert (e.status, e.reason) == ("denied", "egress:p:book")


def test_含切片的执行可以写成记录并重放(tmp_path):
    p = plan(*BLEND)
    done = [Session(p, "run").execute(spec())]
    record.write(tmp_path / "r", p, done)
    assert [o.sha256 for o in record.verify(tmp_path / "r", leaves())] == [done[0].sha256]
    row = json.loads((tmp_path / "r" / "runs.jsonl").read_text(encoding="utf-8"))
    assert row["run"]["inputs"]["slice"]["payload"]["piece"]["sequences"][0]["steps"][2]["values"] == [40]
