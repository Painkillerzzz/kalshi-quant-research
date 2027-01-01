"""接线核对：非法连接、循环与跨事件输入在任何模块运行之前就被拒绝。"""

import dataclasses
import json

import pytest
from modules_synthetic import MS, Fixed, T, dist, given, graph, leaf, mean, registry, request, run_spec, subject

from kqr.modules.graph import MAX_NODES, GraphInput, GraphSpec, Link, NodeSpec, Registry, bind, Permissions, compile_graph, graph_from
from kqr.ledger.types import CancelRequested
from kqr.modules.types import Amount, Envelope, Frozen, Intents, ModuleSpec, Port, Result, Subject

TWO = (GraphInput("a", "features", "a"), GraphInput("b", "features", "b"))


def label(node_id, source, **kw):
    return NodeSpec(node_id, "label", "1", {}, (Link("p", source),), **kw)


def ensemble(graph_id="pair", p=("0.4", "0.6")):
    return graph(leaf("x", p[0]), leaf("y", p[1]), mean("m", "x", "y"), graph_id=graph_id)


def sub(node_id, graph_id="pair", source="input:request", **kw):
    return NodeSpec(node_id, graph_id, "1", {}, (Link("request", source),), **kw)


def test_合法的图按依赖排序且同配置摘要相同():
    spec = graph(mean("m", "x", "y"), leaf("y", 0.6), leaf("x", 0.4), output="m")
    plan = compile_graph(spec, registry())
    assert [n.path for n in plan.nodes] == ["x", "y", "m"]  # 按配置中的连接次序，不按声明先后
    assert plan.sha256 == compile_graph(spec, registry()).sha256
    other = graph(mean("m", "x", "y"), leaf("y", 0.7), leaf("x", 0.4), output="m")
    assert plan.sha256 != compile_graph(other, registry()).sha256


@pytest.mark.parametrize(
    "spec, message",
    [
        (graph(NodeSpec("z", "nope", "1", {}, ())), "未注册"),
        (graph(leaf("x"), label("l", "x"), mean("m", "l")), "choice"),  # 类别票不能接到概率端口
        (graph(NodeSpec("x", "fixed", "1", {"p": "0.5"}, ())), "没有接入"),
        (graph(NodeSpec("x", "fixed", "1", {"p": "0.5"}, (Link("request", "input:request"), Link("other", "input:request")))), "没有端口"),
        (graph(leaf("x"), leaf("y"), NodeSpec("l", "label", "1", {}, (Link("p", "x"), Link("p", "y")))), "只接受一个"),
        (graph(leaf("x"), mean("m", "x", "x")), "重复"),
        (graph(leaf("x", source="input:none")), "不存在"),
        (graph(leaf("x", source="ghost")), "不存在"),
        (graph(leaf("x"), leaf("y"), mean("m", "x")), "没有用到"),
        (graph(leaf("x"), NodeSpec("m", "mean", "1", {}, (Link("members", "x"),))), "最低有效数"),
        (graph(leaf("x"), mean("m", "x", min_valid=2)), "最低有效数"),
        (graph(leaf("x"), mean("m", "x", min_valid=0)), "最低有效数"),
        (graph(leaf("x", min_valid={"request": 1})), "最低有效数"),
        (graph(leaf("x"), entry="strategy"), "intents"),
        (graph(leaf("x"), output="ghost"), "不存在"),
        (graph(leaf("x", limits=Amount(calls=1))), "外部"),  # 没有外发能力的模块不得预留外部消耗
    ],
)
def test_非法接线在编译时拒绝(spec, message):
    with pytest.raises(ValueError, match=message):
        compile_graph(spec, registry())


def test_节点重名在构造时拒绝():
    with pytest.raises(ValueError, match="重名"):
        graph(leaf("x"), leaf("x"), mean("m", "x"))


def test_内容相同的两个节点不能当作两名成员():
    """改个名字不会多出一票；有意的独立重复须写不同的序号。"""
    with pytest.raises(ValueError, match="相同"):
        compile_graph(graph(leaf("x", 0.4), leaf("y", 0.4), mean("m", "x", "y")), registry())
    compile_graph(graph(leaf("x", 0.4), leaf("y", 0.4, replica=1), mean("m", "x", "y")), registry())
    r = registry()
    r.add_graph(ensemble())
    with pytest.raises(ValueError, match="相同"):
        compile_graph(graph(sub("a"), sub("b"), mean("m", "a", "b")), r)


def test_节点循环与子图互相包含都拒绝():
    with pytest.raises(ValueError, match="循环"):
        compile_graph(graph(leaf("x"), mean("a", "x", "b"), mean("b", "a")), registry())
    r = registry()
    r.add_graph(graph(sub("s", "beta"), graph_id="alpha"))
    r.add_graph(graph(sub("s", "alpha"), graph_id="beta"))
    with pytest.raises(ValueError, match="循环"):
        compile_graph(graph(sub("s", "alpha")), r)


def test_两层嵌套展开成带路径的叶节点():
    r = registry()
    r.add_graph(ensemble())
    r.add_graph(graph(sub("left"), leaf("solo", 0.9), mean("top", "left", "solo"), graph_id="outer"))
    plan = compile_graph(graph(sub("o", "outer"), label("vote", "o")), r)
    assert [n.path for n in plan.nodes] == ["o/left/x", "o/left/y", "o/left/m", "o/solo", "o/top", "vote"]
    assert plan.node("o/top").links == (("members", "o/left/m", "left"), ("members", "o/solo", "solo"))  # 末项为所在图内的名称
    assert plan.output == "vote" and plan.kind == "choice"


def test_子模块改变则复合模块与整图的摘要都改变():
    def digest(p):
        r = registry()
        r.add_graph(ensemble(p=("0.4", p)))
        return compile_graph(graph(sub("s"), label("v", "s")), r).sha256

    assert digest("0.6") == digest("0.6") != digest("0.7")


def test_仅改复合模块的版本_各层祖先的摘要都改变():
    """叶节点与路径完全相同，只把最内层的 pair@1 换成 pair@2。"""

    def plan(version):
        r = registry()
        r.add_graph(dataclasses.replace(ensemble(), version=version))
        r.add_graph(graph(dataclasses.replace(sub("left"), version=version), leaf("solo", 0.9), mean("top", "left", "solo"), graph_id="outer"))
        return compile_graph(graph(sub("o", "outer"), label("vote", "o")), r)

    one, same, two = plan("1"), plan("1"), plan("2")
    assert one.sha256 == same.sha256 != two.sha256 and one.composites == same.composites
    assert set(one.composites) == {"o", "o/left"}
    assert all(one.composites[k] != two.composites[k] for k in one.composites)
    assert [n.path for n in one.nodes] == [n.path for n in two.nodes] and [n.spec for n in one.nodes] == [n.spec for n in two.nodes]


def test_复合模块的端口与叶模块同样受检():
    r = registry()
    r.add_graph(ensemble())
    with pytest.raises(ValueError, match="distribution"):
        compile_graph(graph(leaf("x"), sub("s", source="x")), r)
    with pytest.raises(ValueError, match="参数"):
        compile_graph(graph(NodeSpec("s", "pair", "1", {"k": "1"}, (Link("request", "input:request"),))), r)


def test_跨事件连接须由端口声明():
    nodes = leaf("x", source="input:a", scope="a"), leaf("y", source="input:b", scope="b")
    plain = NodeSpec("m", "mean", "1", {}, (Link("members", "x"), Link("members", "y")), "a", {"members": 2})
    with pytest.raises(ValueError, match="跨对象"):
        compile_graph(graph(*nodes, plain, inputs=TWO, scopes=("a", "b")), registry())
    joined = dataclasses.replace(plain, module="mean_cross", scope="slate")
    compile_graph(graph(*nodes, joined, inputs=TWO, scopes=("a", "b", "slate")), registry())
    with pytest.raises(ValueError, match="对象"):
        compile_graph(graph(*nodes, dataclasses.replace(joined, scope="nowhere"), inputs=TWO, scopes=("a", "b", "slate")), registry())
    with pytest.raises(ValueError, match="对象"):  # 多个对象时须逐个节点写明
        compile_graph(graph(leaf("x", source="input:a"), inputs=TWO, scopes=("a", "b")), registry())


def test_子图不能掩盖跨事件连接():
    """子图内两个输入属于同一对象，外层却分别接到两个事件。"""
    r = registry()
    inner = (GraphInput("p", "features"), GraphInput("q", "features"))
    r.add_graph(graph(leaf("x", source="input:p"), leaf("y", source="input:q"), mean("m", "x", "y"), graph_id="two", inputs=inner))
    outer = NodeSpec("s", "two", "1", {}, (Link("p", "input:a"), Link("q", "input:b")), "a")
    with pytest.raises(ValueError, match="对象"):
        compile_graph(graph(outer, inputs=TWO, scopes=("a", "b")), r)


class Both:
    spec = ModuleSpec("both", "1", {}, (Port("t", "choice"), Port("p", "distribution")), "distribution")


def test_展开后的节点数有上限():
    r = registry(both=lambda params: Both())
    r.add_graph(ensemble("l0"))
    for i in range(1, 9):
        r.add_graph(graph(sub("a", f"l{i - 1}"), label("t", "a"), sub("b", f"l{i - 1}"), leaf("z", i / 10), NodeSpec("m", "both", "1", {}, (Link("t", "t"), Link("p", "b"))), leaf("w", i / 10 + 0.05), mean("o", "m", "z", "w"), graph_id=f"l{i}"))
    with pytest.raises(ValueError, match=str(MAX_NODES)):
        compile_graph(graph(sub("s", "l8")), r)


def test_注册表拒绝重复与名不副实的模块():
    r = Registry()
    r.add("fixed", "1", Fixed)
    with pytest.raises(ValueError, match="已注册"):
        r.add("fixed", "1", Fixed)
    with pytest.raises(ValueError, match="已注册"):
        r.add_graph(graph(leaf("x"), graph_id="fixed"))
    r.add("alias", "1", Fixed)
    with pytest.raises(ValueError, match="声明"):
        compile_graph(graph(NodeSpec("x", "alias", "1", {"p": "0.5"}, (Link("request", "input:request"),))), r)


def test_参数没有进入声明即拒绝():
    """工厂悄悄忽略或改写参数时，配置摘要就不能说明行为。"""
    r = Registry()
    r.add("fixed", "1", lambda params: Fixed({"p": "0.5"}))
    with pytest.raises(ValueError, match="参数"):
        compile_graph(graph(leaf("x", 0.9)), r)


# ---- 与实际输入核对 ----


def test_实际输入与图相符才可运行():
    plan = compile_graph(graph(leaf("x")), registry())
    bind(plan, run_spec())
    a, b = subject("A"), subject("B")
    for bad, message in [
        ({"inputs": {"request": given(request("B"), b)}}, "对象"),
        ({"inputs": {}}, "输入"),
        ({"inputs": {"request": Envelope.given(dist(a, 0.5), a, evidence_ids=(), sources=("syn",), available_at_ns=T)}}, "features"),
        ({"subjects": {"event": a, "other": b}}, "对象"),
        ({"deadline_ns": T}, "截止"),
        ({"run_id": ""}, "标识"),
    ]:
        with pytest.raises(ValueError, match=message):
            bind(plan, run_spec(**bad))


@pytest.mark.parametrize("kw", [{"env": "prod"}, {"at": T + 1}])
def test_跨环境或跨时刻的对象不能进入同一次运行(kw):
    nodes = leaf("x", source="input:a", scope="a"), leaf("y", source="input:b", scope="b")
    joined = NodeSpec("m", "mean_cross", "1", {}, (Link("members", "x"), Link("members", "y")), "a", {"members": 2})
    plan = compile_graph(graph(*nodes, joined, inputs=TWO, scopes=("a", "b")), registry())
    ok = {"subjects": {"a": subject("A"), "b": subject("B")}, "inputs": {"a": given(request("A"), subject("A")), "b": given(request("B"), subject("B"))}}
    bind(plan, run_spec(**ok))
    other = subject("B", **kw)
    bad = {"subjects": {"a": subject("A"), "b": other}, "inputs": {"a": ok["inputs"]["a"], "b": given(request("B", **kw), other)}}
    with pytest.raises(ValueError, match="环境|时刻"):
        bind(plan, run_spec(**bad))


def test_跨规则版本的输入拒绝():
    plan = compile_graph(graph(leaf("x")), registry())
    revised = subject("A", definition="v2")
    with pytest.raises(ValueError, match="对象"):
        bind(plan, run_spec(inputs={"request": given(request("A", definition="v2"), revised)}))


class Needy:
    def __init__(self, params, kind="features", output="distribution", name="needy", **kw):
        self.spec = ModuleSpec(name, "1", params, (Port("request", kind),), output, **kw)

    def run(self, inputs, ctx):
        return Result.abstain("unused")


def needy(**kw):
    return compile_graph(graph(NodeSpec("n", "needy", "1", {}, (Link("request", "input:request"),))), registry(needy=lambda p: Needy(p, **kw)))


def test_未授予的能力_未就绪与探索模块在运行前拒绝():
    with pytest.raises(ValueError, match="能力"):
        bind(needy(capabilities=("account_view",)), run_spec())
    bind(needy(capabilities=("external",), provider="acme", frozen=Frozen(T, "commit:1")), run_spec())  # 关闭外部调用时图仍可运行，该节点由调度器记为 denied
    bind(needy(capabilities=("account_view",)), run_spec(permissions=Permissions(("account_view",))))
    with pytest.raises(ValueError, match="决策之后"):
        bind(needy(fit_time_ns=T + 1), run_spec(exploratory=True))
    with pytest.raises(ValueError, match="冻结"):
        bind(needy(artifact_sha256="a", frozen=Frozen(T + 1, "commit:1")), run_spec())
    with pytest.raises(ValueError, match="探索"):
        bind(needy(exploratory=True), run_spec())
    bind(needy(exploratory=True), run_spec(exploratory=True))


PAIR = (GraphInput("a", "distribution"), GraphInput("b", "distribution"))


def outside(p=0.5, producer="input", source="syn", **kw):
    s = subject()
    return Envelope.given(dist(s, p), s, evidence_ids=("x-A",), sources=(source,), producer=producer, **({"available_at_ns": T - 1} | kw))


def test_同一份外部结果换个输入名不能当作两名成员():
    plan = compile_graph(graph(mean("m", "input:a", "input:b", min_valid=2), inputs=PAIR), registry())
    for a, b in [(outside(), outside()), (outside(), outside(available_at_ns=T - 2))]:  # 换个时刻再交一次也还是同一份
        with pytest.raises(ValueError, match="同一来源"):
            bind(plan, run_spec(inputs={"a": a, "b": b}))
    for b in (outside(producer="other"), outside(source="other"), outside(0.6)):  # 独立来源恰好给出相同概率是允许的
        bind(plan, run_spec(inputs={"a": outside(), "b": b}))


def test_重排或重复来源与证据不能多占一个位置():
    plan = compile_graph(graph(mean("m", "input:a", "input:b", min_valid=2), inputs=PAIR), registry())
    s = subject()

    def made(sources, evidence, p=0.5, producer="input"):
        return Envelope.given(dist(s, p), s, evidence_ids=evidence, sources=sources, available_at_ns=T - 1, producer=producer)

    first = made(("x", "y"), ("e1", "e2"))
    for again in (made(("y", "x"), ("e1", "e2")), made(("x", "y", "x"), ("e1", "e2")), made(("x", "y"), ("e2", "e1", "e2"))):
        with pytest.raises(ValueError, match="同一来源"):
            bind(plan, run_spec(inputs={"a": first, "b": again}))
    bind(plan, run_spec(inputs={"a": first, "b": made(("y", "x"), ("e1", "e2"), producer="other")}))
    # 概率写成整数或负零也还是同一份
    whole = lambda yes, no: Envelope.given(dataclasses.replace(dist(s, 0.5), probabilities={"yes": yes, "no": no, "abnormal": 0}), s, evidence_ids=(), sources=("x",), available_at_ns=T - 1)  # noqa: E731
    with pytest.raises(ValueError, match="同一来源"):
        bind(plan, run_spec(inputs={"a": whole(1, 0), "b": whole(1.0, -0.0)}))


def test_重排后的同一来源经相同叶节点转接也只算一次():
    s = subject()
    r = registry(pass_on=lambda p: Needy(p, kind="distribution", name="pass_on"))
    nodes = [NodeSpec(n, "pass_on", "1", {}, (Link("request", f"input:{n}"),)) for n in ("a", "b")]
    plan = compile_graph(graph(*nodes, mean("m", "a", "b", min_valid=2), inputs=PAIR), r)
    a, b = (Envelope.given(dist(s, 0.5), s, evidence_ids=(), sources=x, available_at_ns=T - 1) for x in (("x", "y"), ("y", "x")))
    with pytest.raises(ValueError, match="同一来源"):
        bind(plan, run_spec(inputs={"a": a, "b": b}))


def test_请求内的特征或证据换个次序仍是同一请求():
    r, s = request(), subject()
    extra = dataclasses.replace(r.features[0], name="z", evidence_ids=("e1", "e2"))
    one = dataclasses.replace(r, features=(r.features[0], extra))
    two = dataclasses.replace(r, features=(dataclasses.replace(extra, evidence_ids=("e2", "e1")), r.features[0]))
    inputs = (GraphInput("a", "features"), GraphInput("b", "features"))
    plan = compile_graph(graph(leaf("x", 0.4, "input:a"), leaf("y", 0.4, "input:b"), mean("m", "x", "y", min_valid=2), inputs=inputs), registry())
    with pytest.raises(ValueError, match="同一来源"):
        bind(plan, run_spec(inputs={"a": given(one, s), "b": given(two, s)}))


def test_同一请求换个输入名再经相同模块也不能当作两名成员():
    inputs, r, s = (GraphInput("a", "features"), GraphInput("b", "features")), request(), subject()
    nodes = lambda **kw: graph(leaf("x", 0.4, "input:a"), leaf("y", kw.pop("p", 0.4), "input:b", **kw), mean("m", "x", "y", min_valid=2), inputs=inputs)  # noqa: E731
    twice = run_spec(inputs={"a": given(r, s), "b": dataclasses.replace(given(r, s), sources=("other",))})
    with pytest.raises(ValueError, match="同一来源"):
        bind(compile_graph(nodes(), registry()), twice)
    bind(compile_graph(nodes(replica=1), registry()), twice)  # 有意的独立重复
    bind(compile_graph(nodes(p=0.6), registry()), twice)  # 不同的模型
    bind(compile_graph(nodes(), registry()), run_spec(inputs={"a": given(r, s), "b": given(request(value=2.0), s)}))


def test_两个缺失的输入不算重复():
    plan = compile_graph(graph(mean("m", "input:a", "input:b"), inputs=PAIR), registry())
    gone = Envelope.given(None, subject(), evidence_ids=(), sources=("syn",), available_at_ns=T - 1, reason="no_data")
    bind(plan, run_spec(inputs={"a": gone, "b": gone}))


def test_会给出意图的图须由宿主指定委托环境且不得是真实环境():
    spec = graph(NodeSpec("n", "needy", "1", {}, (Link("request", "input:request"),)))
    plan = compile_graph(spec, registry(needy=lambda p: Needy(p, output="intents")))
    with pytest.raises(ValueError, match="委托环境"):
        bind(plan, run_spec())
    for env in ("synthetic", "replay"):
        bind(plan, run_spec(permissions=Permissions(order_environment=env)))
    with pytest.raises(ValueError, match="委托环境"):  # 合成行情的意图不得进入模拟盘
        bind(plan, run_spec(permissions=Permissions(order_environment="paper")))
    for env in ("prod", "demo", "other"):
        with pytest.raises(ValueError, match="委托环境"):
            Permissions(order_environment=env)


def test_外部给入的撤单同样核对委托环境():
    plan = compile_graph(graph(NodeSpec("n", "needy", "1", {}, (Link("request", "input:i"),)), inputs=(GraphInput("i", "intents"),)), registry(needy=lambda p: Needy(p, kind="intents")))
    s, allowed = subject(), Permissions(order_environment="replay")
    give = lambda env: Envelope.given(Intents((CancelRequested(env, "i0", "e"),)), s, evidence_ids=(), sources=("syn",), available_at_ns=T)  # noqa: E731
    bind(plan, run_spec(inputs={"i": give("replay")}, permissions=allowed))
    with pytest.raises(ValueError, match="环境"):
        bind(plan, run_spec(inputs={"i": give("synthetic")}, permissions=allowed))


def test_组合节点的上游须是它声明的成员():
    nodes = leaf("x", source="input:a", scope="a"), leaf("y", source="input:b", scope="b")
    joined = NodeSpec("m", "mean_cross", "1", {}, (Link("members", "x"), Link("members", "y")), "slate", {"members": 2})
    plan = compile_graph(graph(*nodes, joined, inputs=TWO, scopes=("a", "b", "slate")), registry())
    a, b, c = subject("A"), subject("B"), subject("C")

    def run(*members):
        return run_spec(subjects={"a": a, "b": b, "slate": Subject.slate("s1", "SLATE", members)}, inputs={"a": given(request("A"), a), "b": given(request("B"), b)})

    bind(plan, run(a, b))
    with pytest.raises(ValueError, match="成员"):
        bind(plan, run(a, c))


def test_探索输入不能进入认证运行():
    s, r = subject(), dataclasses.replace(request(), exploratory=True)
    with pytest.raises(ValueError, match="探索"):
        bind(compile_graph(graph(leaf("x")), registry()), run_spec(inputs={"request": given(r, s)}))


def test_配置文件可往返且拒绝多余字段():
    spec = graph(leaf("x", 0.4, timeout_ns=5 * MS, duration_ns=MS), leaf("y", 0.6, limits=Amount()), mean("m", "x", "y"))
    row = json.loads(json.dumps(spec.to_dict()))
    assert graph_from(row) == spec
    for bad in (row | {"extra": 1}, {k: v for k, v in row.items() if k != "output"}, row | {"nodes": [row["nodes"][0] | {"ports": []}]}, row | {"scopes": "event"}):
        with pytest.raises(ValueError):
            graph_from(bad)
    assert isinstance(graph_from(row), GraphSpec)


def test_复合模块的名称与版本分开计入摘要():
    """名称 a@b 配版本 c，与名称 a 配版本 b@c，拼起来相同，却是两个模块。"""
    def plan(name, version):
        r = registry()
        r.add_graph(dataclasses.replace(graph(leaf("x"), graph_id=name), version=version))
        return compile_graph(graph(NodeSpec("n", name, version, {}, (Link("request", "input:request"),))), r)

    one, two = plan("a@b", "c"), plan("a", "b@c")
    assert one.sha256 != two.sha256 and one.composites["n"] != two.composites["n"]
    assert plan("a@b", "c").sha256 == one.sha256
