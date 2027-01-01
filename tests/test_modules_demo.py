"""混合模块的组合、配置入口与记录重放；真实统计模型经模块后数值不变。全部离线，数据为合成。"""

import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import test_btc15m_adapter as btc
from modules_synthetic import dist, given, graph, registry, run_spec
from test_modules_run import Probe, at, count, probe

from kqr.models.btc15m.adapter import IndexProbability, MidProbability, index_features, quote_features
from kqr.models.btc15m.baselines import MarketMid, Quote
from kqr.models.interface import Abstention
from kqr.models.toy import LogisticTrainer
from kqr.modules import record, voting
from kqr.modules.adapters import ModelModule
from kqr.modules.entry import GraphModel
from kqr.modules.graph import GraphInput, GraphSpec, Link, NodeSpec, Registry, compile_graph
from kqr.modules.run import Session
from kqr.modules.types import Amount, Frozen, Halt, Result, StateDef, Subject

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import modules_demo as demo  # noqa: E402

GRAPHS = ROOT / "research/examples/modules"
R = (Link("request", "input:request"),)
I = (GraphInput("request", "features"),)  # noqa: E741


def outcomes(name, external=True):
    plan = demo.load(GRAPHS / f"{name}.json", demo.leaves())
    session = Session(plan, "demo")
    return plan, [session.execute(demo.run_spec(i, external)) for i in range(demo.SAMPLES)]


def test_表格_序列与大模型替身混合投票_票数可由各成员手算():
    _, done = outcomes("vote")
    for o in done:
        votes = [o.envelopes[f"{n}_vote"].payload.state for n in ("local", "table", "llm") if o.envelopes[f"{n}_vote"].ok]
        if o.output.ok:
            best = max(set(votes), key=votes.count)
            assert (o.output.payload.state, dict(o.output.payload.votes)) == (best, {v: votes.count(v) for v in set(votes)})
            assert not hasattr(o.output.payload, "probabilities")
        else:
            assert o.output.reason == "tie" and votes.count("yes") == votes.count("no")
    assert done[2].envelopes["llm"].status == "abstained" and done[4].envelopes["llm"].status == "expired"  # 弃权与超时各自留痕


def test_超时与关闭外部调用时只用本地模型_不补值():
    for o in (outcomes("blend")[1][4], outcomes("blend", external=False)[1][4]):
        assert o.envelopes["llm"].status in ("expired", "denied")
        assert o.envelopes["mean"].payload.probabilities == pytest.approx(o.envelopes["local/mean"].payload.probabilities)


def test_关闭外部调用后没有任何外部消耗_本地结果逐字节不变():
    _, on = outcomes("blend")
    _, off = outcomes("blend", external=False)
    for a, b in zip(on, off, strict=True):
        assert b.used == Amount() and a.used.calls == 1
        assert a.envelopes["local/mean"].payload == b.envelopes["local/mean"].payload


def test_封存记录缺少请求时停下_不改为在线():
    plan = demo.load(GRAPHS / "blend.json", demo.leaves())
    with pytest.raises(Halt):
        Session(plan, "demo").execute(demo.run_spec(demo.SAMPLES, True))


def test_训练入口不经过模块_只用标签之外的字段推理():
    """改动训练之后样本的标签，不影响任何已得输出；模型训练后可直接调用，结果与经模块相同。"""
    r = demo.request(0)
    model = LogisticTrainer().fit(demo.training(), fit_time_ns=demo.START - 1, params={"features": "gap,lag0", "steps": "50", "rate": "0.5"}, seed=0)
    reg = Registry()
    reg.add("toy_logistic", "1", lambda params: ModelModule(model, params, frozen=Frozen(demo.START, "test:fit")))
    plan = compile_graph(GraphSpec("one", "1", ("event",), I, (NodeSpec("m", "toy_logistic", "1", {}, R),), "m"), reg)
    table = lambda q: (StateDef("yes", (q.markets[0].ticker,)), StateDef("no"), StateDef("abnormal", abnormal=True))  # noqa: E731
    graph_model = GraphModel(plan, feature_version="demo/1", table=table, sources=("synthetic",), snapshot_id="s", budget_ns=10)
    a, b = model.predict(r), graph_model.predict(r)
    b.check(r)
    assert a.states == b.states and a.evidence_ids == b.evidence_ids and graph_model.card.fit_time_ns == demo.START - 1


def test_投票图不能进入概率评估入口():
    plan = demo.load(GRAPHS / "vote.json", demo.leaves())
    with pytest.raises(ValueError, match="评分"):
        GraphModel(plan, feature_version="demo/1", table=lambda q: (), sources=(), snapshot_id="s", budget_ns=10)


def test_既有的比特币统计模型经模块后数值不变_并可与市场基准平均():
    t = btc.at(btc.OPEN + 600)
    features = (*index_features(btc.ticks(btc.OPEN + 600), t, btc.WALK.lookback_s, "V1"), *quote_features(Quote(4900, 5100, True, t - 1, "q1"), t, "V1"))
    req = btc.request(features, t)
    walk, mid = IndexProbability(btc.WALK, fit_time_ns=btc.OPEN * btc.S), MidProbability(MarketMid(max_age_ns=10**9), fit_time_ns=0)
    reg = Registry()
    voting.register(reg)
    for name, model in (("walk", walk), ("mid", mid)):
        reg.add(model.card.model_id, model.card.model_version, lambda params, model=model: ModelModule(model, params, frozen=Frozen(t, "test:fit")))
    nodes = [NodeSpec(n, m.card.model_id, m.card.model_version, {}, R) for n, m in (("walk", walk), ("mid", mid))]
    mean = NodeSpec("mean", "mean_probability", "1", {}, (Link("members", "walk"), Link("members", "mid")), min_valid={"members": 2})
    plan = compile_graph(GraphSpec("btc", "1", ("event",), I, (*nodes, mean), "mean"), reg)
    s = Subject.of(req, "s", (StateDef("yes", ("SYN-1",)), StateDef("no"), StateDef("abnormal", abnormal=True)))
    o = Session(plan, "run").execute(run_spec(subjects={"event": s}, inputs={"request": given(req, s)}, deadline_ns=t + 10))
    want = [m.predict(req).p_yes("SYN-1") for m in (walk, mid)]
    got = [o.envelopes[n].payload.probabilities["yes"] for n in ("walk", "mid")]
    assert got == pytest.approx(want, abs=1e-12) and o.output.payload.probabilities["yes"] == pytest.approx(sum(want) / 2)


# ---- 记录与重放 ----


@pytest.fixture
def saved(tmp_path):
    plan, done = outcomes("blend")
    record.write(tmp_path / "r", plan, done)
    return tmp_path / "r", done


def test_只凭记录重新执行_逐次摘要相同(saved):
    path, done = saved
    assert [o.sha256 for o in record.verify(path, demo.leaves())] == [o.sha256 for o in done]
    nodes = [json.loads(x) for x in (path / "nodes.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(nodes) == demo.SAMPLES * 6 and all({"path", "module", "status", "reason", "upstream", "seed", "reserved", "envelope"} <= set(n) for n in nodes)


@pytest.mark.parametrize("name", record.FILES)
def test_记录被改动即报错(saved, name):
    path, _ = saved
    text = (path / name).read_text(encoding="utf-8")
    (path / name).write_text(text.replace("SYN-1", "SYN-9").replace('"version":"1"', '"version":"2"'), encoding="utf-8")
    with pytest.raises(ValueError, match="改动"):
        record.verify(path, demo.leaves())


@pytest.mark.parametrize("total", (Amount(), Amount(1, 500)))
@pytest.mark.parametrize("both", (False, True))
def test_用到跨运行缓存的结果不写成记录(tmp_path, total, both):
    """重放没有那份缓存，用量与来源都会不同，所以写出之前即拒绝，不留下文件。"""
    cache, plan = {}, demo.load(GRAPHS / "blend.json", demo.leaves())
    first = Session(plan, "demo", cache=cache).execute(demo.run_spec(0, True))
    again = Session(plan, "demo2", cache=cache).execute(replace(demo.run_spec(0, True), run_id="demo2", limits=total))
    assert again.output.ok and again.used == Amount()
    with pytest.raises(ValueError, match="缓存"):
        record.write(tmp_path / "r", plan, [first, again] if both else [again])
    assert not (tmp_path / "r").exists()
    record.write(tmp_path / "cold", plan, [first])  # 只是填入缓存、没有命中的，可以重放
    assert len(record.verify(tmp_path / "cold", demo.leaves())) == 1


@pytest.mark.parametrize("mark", ("\x85", "\u2028", "\u2029", "\r", "\n"))
def test_文字里有任何换行符_记录都能照原样重放(tmp_path, mark):
    """记录一行一条，按写出时的换行分行；文字里的其他换行符原样保存，不能把一行拆断。"""
    plan = demo.load(GRAPHS / "blend.json", demo.leaves())
    run = demo.run_spec(0, True)
    name, first = next(iter(run.inputs.items()))
    run = replace(run, inputs={**run.inputs, name: replace(first, sources=(f"来源{mark}甲",))})
    done = [Session(plan, "demo").execute(run)]
    record.write(tmp_path / "r", plan, done)
    assert [o.sha256 for o in record.verify(tmp_path / "r", demo.leaves())] == [o.sha256 for o in done]


@pytest.mark.parametrize("name", ("manifest.json", *record.FILES))
@pytest.mark.parametrize("change", (lambda b: b.replace(b"\n", b"\r\n"), lambda b: b[:-1]), ids=("换成CRLF", "截去末尾换行"))
def test_只改换行也算改动(saved, name, change):
    """按磁盘上的原始字节核对，不先归一换行。"""
    path, _ = saved
    (path / name).write_bytes(change((path / name).read_bytes()))
    with pytest.raises(ValueError, match="改动|清单"):
        record.verify(path, demo.leaves())


def test_没有执行过的图也能写出与核对(tmp_path):
    record.write(tmp_path / "r", demo.load(GRAPHS / "blend.json", demo.leaves()), [])
    assert record.verify(tmp_path / "r", demo.leaves()) == []


def counting():
    def factory(params):
        return Probe(params, count, [], state_version="1")

    return registry(probe=factory)


def test_有状态的图须从头完整写出(tmp_path):
    """重放总是从空状态开始。缺了前面的执行，或从检查点恢复的，无法只凭记录重现。"""
    plan = compile_graph(graph(probe()), counting())
    session = Session(plan, "run")
    done = [session.execute(at(i * 1000)) for i in range(3)]
    record.write(tmp_path / "all", plan, done)
    assert len(record.verify(tmp_path / "all", counting())) == 3
    record.write(tmp_path / "head", plan, done[:2])
    again = Session(plan, "run", checkpoint=session.checkpoint()).execute(at(3000))
    for bad in (done[1:], [done[0], done[2]], [done[1], done[0]], [*done, again], [again]):
        with pytest.raises(ValueError, match="从头"):
            record.write(tmp_path / "bad", plan, bad)
    assert not (tmp_path / "bad").exists()


def test_不同会话的执行不能拼成一条状态链(tmp_path):
    """次序连续还不够：两个会话可以用同一个运行标识，第二步的状态却来自另一个第一步。"""
    plan = compile_graph(graph(probe()), counting())
    a, b = Session(plan, "run"), Session(plan, "run")
    first, second = [a.execute(at(0)), a.execute(at(1000))], [b.execute(replace(at(0), seed=2)), b.execute(at(1000))]
    for bad in ([first[0], second[1]], [second[0], first[1]]):
        with pytest.raises(ValueError, match="前一次"):
            record.write(tmp_path / "bad", plan, bad)
    assert not (tmp_path / "bad").exists()
    record.write(tmp_path / "ok", plan, first)
    assert len(record.verify(tmp_path / "ok", counting())) == 2


def hiding(params):
    """状态随种子不同，第三次执行才输出它。第二次的可见结果因此完全相同，看不出两个会话已经不同。"""

    def work(inputs, ctx):
        seen = [*json.loads(ctx.state or "[]"), ctx.seed]
        return Result.ok(dist(ctx.subject, seen[0] % 997 / 1000 if len(seen) == 3 else 0.5), state=json.dumps(seen))

    return Probe(params, work, [], state_version="1")


def test_第二步看不出差别时_第三步也不能拼接(tmp_path):
    """只对照前一次的可见结果不够，凭据须覆盖从起点开始的全部历史。"""
    plan = compile_graph(graph(probe()), registry(probe=hiding))
    a, b = ([s.execute(replace(at(0), seed=seed)), s.execute(at(1000)), s.execute(at(2000))] for s, seed in ((Session(plan, "run"), 1), (Session(plan, "run"), 2)))
    assert a[1].sha256 == b[1].sha256 and a[2].sha256 != b[2].sha256
    for i, bad in enumerate(([a[0], a[1], b[2]], [b[0], b[1], a[2]], [a[0], b[1], b[2]], [a[0], b[1], a[2]])):
        with pytest.raises(ValueError, match="前一次"):
            record.write(tmp_path / f"bad{i}", plan, bad)
        assert not (tmp_path / f"bad{i}").exists()
    for name, done in (("a", a), ("b", b)):
        record.write(tmp_path / name, plan, done)
        assert [o.sha256 for o in record.verify(tmp_path / name, registry(probe=hiding))] == [o.sha256 for o in done]


def rewrite(path, name, change):
    """改动一个文件，并同步它在清单中的摘要。"""
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (path / name).read_text(encoding="utf-8").splitlines()]
    text = "".join(record._line(x) for x in change(rows))
    (path / name).write_text(text, encoding="utf-8")
    manifest["files"][name] = record.sha256(text)
    (path / "manifest.json").write_text(record._line(manifest), encoding="utf-8")


CHANGES = {
    "原因": lambda rows: [rows[0] | {"reason": "other"}, *rows[1:]],
    "用量": lambda rows: [rows[0] | {"envelope": rows[0]["envelope"] | {"used": {"calls": 9, "tokens": 0, "cost_micro_usd": 0}}}, *rows[1:]],
    "删行": lambda rows: rows[:-1],
    "多行": lambda rows: [*rows, rows[-1]],
    "换序": lambda rows: [rows[1], rows[0], *rows[2:]],
}


@pytest.mark.parametrize("change", CHANGES)
def test_节点记录与重跑不一致即报错_摘要同步也一样(saved, change):
    path, _ = saved
    rewrite(path, "nodes.jsonl", CHANGES[change])
    with pytest.raises(ValueError, match="nodes.jsonl"):
        record.verify(path, demo.leaves())


@pytest.mark.parametrize("field, value", [("outcomes", 5), ("modules", {}), ("extra", 1)])
def test_清单须与重跑内容一致(saved, field, value):
    path, _ = saved
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    (path / "manifest.json").write_text(record._line(manifest | {field: value}), encoding="utf-8")
    with pytest.raises(ValueError, match="清单"):
        record.verify(path, demo.leaves())


def moved(path, **kw):
    """把记录改成出自另一种运行环境。"""
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    (path / "manifest.json").write_text(record._line(manifest | {"environment": manifest["environment"] | kw}), encoding="utf-8")


def test_清单写明运行环境(saved):
    environment = json.loads((saved[0] / "manifest.json").read_text(encoding="utf-8"))["environment"]
    assert environment == record.environment() and {"python", "system", "machine", "libc", "numpy", "torch"} <= set(environment)


def test_环境不同而结果逐字节相同_算重放一致(saved):
    path, done = saved
    moved(path, numpy="0.0.1")
    assert [o.sha256 for o in record.verify(path, demo.leaves())] == [o.sha256 for o in done]


def test_环境不同而浮点结果不同_报不可比较(saved):
    """末位差一也不放宽；环境相同时则说明记录或代码有问题。"""
    path, _ = saved

    class Nudged:
        def __init__(self, inner):
            self._inner, self.spec = inner, inner.spec

        def run(self, inputs, ctx):
            r = self._inner.run(inputs, ctx)
            p = dict(r.payload.probabilities)
            p["yes"], p["no"] = math.nextafter(p["yes"], 1), math.nextafter(p["no"], 0)
            return replace(r, payload=replace(r.payload, probabilities=p))

    def other():
        found = Registry()
        for (name, version), factory in demo.leaves()._items.items():
            found.add(name, version, (lambda params, f=factory: Nudged(f(params))) if name == "mean_probability" else factory)
        return found

    with pytest.raises(ValueError, match="与记录不同$"):
        record.verify(path, other())
    moved(path, numpy="0.0.1")
    with pytest.raises(ValueError, match="不可比较.*numpy"):
        record.verify(path, other())


def test_删去整次执行即报错(saved):
    path, _ = saved
    rewrite(path, "runs.jsonl", lambda rows: rows[:-1])
    with pytest.raises(ValueError, match="nodes.jsonl"):
        record.verify(path, demo.leaves())


def test_训练入口拒绝拟合时尚不可知的标签():
    examples = demo.training()
    last = max(e.known_at_ns() for e in examples)
    params = {"features": "gap,lag0", "steps": "1", "rate": "0.5"}
    LogisticTrainer().fit(examples, fit_time_ns=last, params=params, seed=0)
    with pytest.raises(ValueError, match="尚不可知"):
        LogisticTrainer().fit(examples, fit_time_ns=last - 1, params=params, seed=0)


def test_模型改变后不能冒充原记录(saved):
    path, _ = saved
    other = Registry()
    for (name, version), factory in demo.leaves()._items.items():
        other.add(name, version, (lambda params: demo.SealedModel(params, {})) if name == "sealed_model" else factory)
    with pytest.raises(ValueError, match="不同"):
        record.verify(path, other)


def test_不覆盖已有记录(saved):
    path, done = saved
    with pytest.raises(FileExistsError):
        record.write(path, demo.load(GRAPHS / "blend.json", demo.leaves()), done)


def test_示例命令可写出并重放_坏配置退出码为二(tmp_path):
    run = lambda *a: subprocess.run([sys.executable, str(ROOT / "tools/modules_demo.py"), *map(str, a)], capture_output=True, text=True, timeout=60)  # noqa: E731
    first = run("--graphs", GRAPHS / "vote.json", "--out", tmp_path / "a")
    assert first.returncode == 0, first.stderr
    assert "重放一致: 6 次" in run("--verify", tmp_path / "a").stdout
    graphs = json.loads((GRAPHS / "vote.json").read_text(encoding="utf-8"))
    graphs[-1]["nodes"][0]["module"] = "unknown"
    (tmp_path / "bad.json").write_text(json.dumps(graphs), encoding="utf-8")
    bad = run("--graphs", tmp_path / "bad.json", "--out", tmp_path / "b")
    assert bad.returncode == 2 and "未注册" in bad.stderr and not (tmp_path / "b").exists()


def test_弃权的模型在图里仍是弃权():
    r = demo.request(0)
    gap = replace(r.features[0], value=None, reason="stale")
    model = LogisticTrainer().fit(demo.training(), fit_time_ns=demo.START - 1, params={"features": "gap,lag0", "steps": "1", "rate": "0.5"}, seed=0)
    assert isinstance(model.predict(replace(r, features=(gap, *r.features[1:]))), Abstention)
