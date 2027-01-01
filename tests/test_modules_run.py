"""调度：子图嵌套、共享只跑一次、截止与预算不可突破、失败显式处理、缓存不改变时间。"""

from dataclasses import replace

import pytest
from modules_synthetic import MS, T, dist, given, graph, leaf, mean, registry, request, run_spec, subject

from kqr.book.types import TradeCoverage
from kqr.core.visibility import Answer
from kqr.modules.graph import GraphInput, Link, NodeSpec, Permissions, compile_graph
from kqr.modules.run import CACHED, Session
from kqr.ledger.types import CancelRequested
from kqr.modules.types import Amount, Choice, Frozen, Halt, Intents, ModuleSpec, Port, Result


class Probe:
    """行为由函数给出，记录每次执行的上下文。"""

    def __init__(self, params, act, calls, **kw):
        fields = {"inputs": (Port("request", "features"),), "output": "distribution", "frozen": Frozen(0, "test")} | kw
        self.spec, self._act, self._calls = ModuleSpec("probe", "1", params, **fields), act, calls

    def run(self, inputs, ctx):
        self._calls.append(ctx)
        return self._act(inputs, ctx)


def half(inputs, ctx):
    return Result.ok(dist(ctx.subject, 0.5))


def probe(node_id="p", source="input:request", port="request", **kw):
    return NodeSpec(node_id, "probe", "1", {"name": node_id} if kw.pop("named", False) else {}, (Link(port, source),), **kw)


def execute(spec, run=None, r=None, calls=None, act=half, session=None, visible=None, account=None, now=None, cache=None, **kw):
    calls = [] if calls is None else calls
    r = r or registry(probe=lambda params: Probe(params, act, calls, **kw))
    run = run or run_spec()
    return Session(compile_graph(spec, r), run.run_id, now=now, cache=cache).execute(run, visible=visible, account=account), calls


def p_yes(e):
    return e.payload.probabilities["yes"]


# ---- 组合 ----


def test_两层嵌套与手算一致且逐节点留痕():
    r = registry()
    r.add_graph(graph(leaf("x", 0.4), leaf("y", 0.6), mean("m", "x", "y"), graph_id="pair"))
    r.add_graph(graph(NodeSpec("left", "pair", "1", {}, (Link("request", "input:request"),)), leaf("solo", 0.9), mean("top", "left", "solo"), graph_id="outer"))
    out, _ = execute(graph(NodeSpec("o", "outer", "1", {}, (Link("request", "input:request"),)), NodeSpec("v", "label", "1", {}, (Link("p", "o"),))), r=r)
    assert p_yes(out.envelopes["o/left/m"]) == pytest.approx(0.5) and p_yes(out.envelopes["o/top"]) == pytest.approx(0.7)
    assert out.output.payload == Choice(subject().table_sha256, "yes", {"yes": 1}, 1)
    assert [row["path"] for row in out.trace] == ["o/left/x", "o/left/y", "o/left/m", "o/solo", "o/top", "v"]


def test_同一配置与输入重跑逐字节相同():
    spec = graph(leaf("x", 0.4, duration_ns=MS), leaf("y", 0.6), mean("m", "x", "y"))
    a, b = execute(spec)[0], execute(spec)[0]
    assert a.sha256 == b.sha256 and a.trace == b.trace
    assert execute(spec, run_spec(seed=2))[0].sha256 != a.sha256


def test_共享的叶节点只运行一次_跨子图也一样():
    r = registry(probe=lambda params: Probe(params, half, calls))
    calls = []
    for name, p in (("a", 0.4), ("b", 0.6)):
        r.add_graph(graph(probe("shared", limits=Amount()), leaf("own", p), mean("m", "shared", "own"), graph_id=name))
    sub = [NodeSpec(n, n, "1", {}, (Link("request", "input:request"),)) for n in "ab"]
    out, _ = execute(graph(*sub, mean("top", "a", "b")), r=r)
    assert len(calls) == 1 and p_yes(out.output) == pytest.approx(0.5)
    row = next(t for t in out.trace if t["path"] == "b/shared")
    assert row["shared_from"] == "a/shared" and out.envelopes["b/shared"] == out.envelopes["a/shared"]


def test_重复序号不同则各跑一次且种子不同():
    _, calls = execute(graph(probe("a"), probe("b", replica=1), mean("m", "a", "b")))
    assert len(calls) == 2 and calls[0].seed != calls[1].seed


# ---- 时刻 ----


def test_串行推进_可用时刻不早于上游():
    out, _ = execute(graph(leaf("x", 0.4, duration_ns=3 * MS), leaf("y", 0.6, duration_ns=5 * MS), mean("m", "x", "y", duration_ns=MS)))
    assert [(e.started_at_ns - T, e.available_at_ns - T) for e in (out.envelopes[k] for k in "xym")] == [(0, 3 * MS), (3 * MS, 8 * MS), (8 * MS, 9 * MS)]


def test_超时的叶节点不补值_父节点到它的截止才继续():
    """叶节点要 50 毫秒，只给 10：结果作废，父节点只用另一名成员，且不早于 10 毫秒开始。"""
    spec = graph(leaf("slow", 0.9, duration_ns=50 * MS, timeout_ns=10 * MS), leaf("y", 0.6), mean("m", "slow", "y"))
    out, _ = execute(spec)
    slow = out.envelopes["slow"]
    assert (slow.status, slow.payload, slow.available_at_ns) == ("expired", None, T + 10 * MS)
    assert p_yes(out.output) == 0.6 and out.envelopes["y"].started_at_ns == T + 10 * MS
    strict, _ = execute(replace(spec, nodes=(*spec.nodes[:2], replace(spec.nodes[2], min_valid={"members": 2}))))
    assert (strict.output.status, strict.output.reason) == ("abstained", "insufficient_valid:1/2")


def test_恰在截止完成算有效_晚一纳秒即过期():
    run = run_spec(deadline_ns=T + 10)
    assert execute(graph(leaf("x", duration_ns=10)), run)[0].output.ok
    late = execute(graph(leaf("x", duration_ns=11)), run)[0].output
    assert (late.status, late.available_at_ns) == ("expired", T + 10)


def test_嵌套共用上级截止_不因进入子图而重置():
    r = registry()
    r.add_graph(graph(leaf("a", 0.4, duration_ns=6), leaf("b", 0.6, duration_ns=6), mean("m", "a", "b", min_valid=2), graph_id="pair"))
    outer = NodeSpec("s", "pair", "1", {}, (Link("request", "input:request"),), timeout_ns=10)
    out, _ = execute(graph(outer), r=r)
    assert out.envelopes["s/a"].ok and out.envelopes["s/b"].status == "expired" and out.output.status == "expired"
    assert execute(graph(replace(outer, timeout_ns=13)), r=r)[0].output.ok
    calm = execute(graph(replace(outer, timeout_ns=10**9)), run_spec(deadline_ns=T + 10), r=r)[0]  # 放宽子图时限不能越过整次运行
    assert calm.output.status == "expired"


def test_截止已过的节点不再运行():
    out, calls = execute(graph(leaf("x", duration_ns=20), probe("p"), mean("m", "x", "p")), run_spec(deadline_ns=T + 10))
    assert calls == [] and out.envelopes["p"].status == "expired" and out.envelopes["p"].started_at_ns == T + 10


def test_模块报告的封存耗时更长时以它为准():
    out, _ = execute(graph(probe()), act=lambda i, c: Result.ok(dist(c.subject, 0.5), elapsed_ns=7))
    assert out.output.available_at_ns == T + 7


def test_前向运行用实测时刻():
    ticks = iter([T + 5, T + 20])
    out, calls = execute(graph(probe()), run_spec(mode="forward"), now=lambda: next(ticks))
    assert (out.output.started_at_ns, out.output.available_at_ns) == (T + 5, T + 20)
    with pytest.raises(ValueError, match="时钟"):
        execute(graph(probe()), run_spec(mode="forward"))
    with pytest.raises(ValueError, match="时钟"):
        execute(graph(probe()), now=lambda: T)


# ---- 失败 ----


def boom(inputs, ctx):
    raise RuntimeError("含有内部细节的文字")


@pytest.mark.parametrize(
    "act, status, reason",
    [
        (boom, "error", "RuntimeError"),
        (lambda i, c: Result.abstain("tie"), "abstained", "tie"),
        (lambda i, c: Result.failed("refused"), "error", "refused"),
        (lambda i, c: None, "error", "bad_output"),
        (lambda i, c: Result.ok(Choice(c.subject.table_sha256, "yes", {"yes": 1}, 1)), "error", "bad_output"),
        (lambda i, c: Result.ok(dist(subject("B"), 0.5)), "error", "bad_output"),
        (lambda i, c: Result.ok(dist(c.subject, 0.5), evidence_ids=("made-up",)), "error", "unknown_evidence"),
        (lambda i, c: Result.ok(dist(c.subject, 0.5), used=Amount(calls=1)), "over_budget", "used_more_than_reserved"),
        (lambda i, c: Result.ok(dist(c.subject, 0.5), state="x"), "error", "undeclared_state"),
    ],
)
def test_模块出错成为显式状态_严格端口的下游不运行(act, status, reason):
    out, _ = execute(graph(probe(), NodeSpec("v", "label", "1", {}, (Link("p", "p"),))), act=act)
    e = out.envelopes["p"]
    assert (e.status, e.reason, e.payload) == (status, reason, None)
    assert (out.output.status, out.output.reason) == ("missing", f"upstream:p:{status}")


def test_缺失的外部输入向下传递为缺失():
    s = subject()
    run = run_spec(inputs={"request": given(request(), s).__class__.given(None, s, evidence_ids=(), sources=("syn",), available_at_ns=T, reason="stale")})
    out, calls = execute(graph(probe()), run)
    assert calls == [] and (out.output.status, out.output.reason) == ("missing", "upstream:input:request:missing")


def test_要求停下的错误不吞掉():
    def halt(inputs, ctx):
        raise Halt("replay_missing")

    with pytest.raises(Halt):
        execute(graph(probe()), act=halt)


def test_容忍端口收到全部上游_次序取自配置():
    seen = []

    class Look:
        spec = ModuleSpec("look", "1", {}, (Port("m", "distribution", many=True, tolerant=True),), "distribution")

        def run(self, inputs, ctx):
            seen.extend((r.source, r.envelope.status) for r in inputs["m"])
            return Result.ok(dist(ctx.subject, 0.5))

    r = registry(probe=lambda p: Probe(p, boom, []), look=lambda p: Look())
    execute(graph(leaf("x"), probe("bad"), NodeSpec("l", "look", "1", {}, (Link("m", "bad"), Link("m", "x")), min_valid={"m": 1})), r=r)
    assert seen == [("bad", "error"), ("x", "ok")]


def test_没有引用证据时继承有效上游的证据():
    out, _ = execute(graph(leaf("x", 0.4), leaf("y", 0.6), mean("m", "x", "y")))
    assert out.output.evidence_ids == ("x-A",) and out.output.sources == ("syn",)


# ---- 用量与外发 ----

EXTERNAL = {"capabilities": ("external",), "provider": "acme"}
GRANT = Permissions(("external",), {"acme": ("syn",)})


def spend(inputs, ctx):
    return Result.ok(dist(ctx.subject, 0.5), used=Amount(calls=1, tokens=10))


def pair(one=Amount(1, 10), **kw):
    return graph(probe("a", limits=one), probe("b", limits=one, replica=1), mean("m", "a", "b"), **kw)


def test_整次运行的用量上限不可突破():
    out, calls = execute(pair(), run_spec(permissions=GRANT, limits=Amount(1, 100)), act=spend, **EXTERNAL)
    assert len(calls) == 1 and out.envelopes["b"].status == "over_budget" and out.used == Amount(1, 10)
    assert calls[0].limits == Amount(1, 10)
    out, calls = execute(pair(), run_spec(permissions=GRANT, limits=Amount(2, 20)), act=spend, **EXTERNAL)
    assert len(calls) == 2 and out.used == Amount(2, 20)


def test_子图的合计上限与整次上限同时生效():
    r = registry(probe=lambda p: Probe(p, spend, calls, **EXTERNAL))
    calls = []
    r.add_graph(pair(graph_id="pair"))
    outer = NodeSpec("s", "pair", "1", {}, (Link("request", "input:request"),), limits=Amount(1, 10))
    out, _ = execute(graph(outer), run_spec(permissions=GRANT, limits=Amount(9, 999)), r=r)
    assert len(calls) == 1 and out.envelopes["s/b"].status == "over_budget"


def test_实际用量未知按预留全额计_超用的结果作废且如实计入():
    unknown = lambda i, c: Result.ok(dist(c.subject, 0.5), used=None)  # noqa: E731
    out, _ = execute(graph(probe(limits=Amount(1, 10))), run_spec(permissions=GRANT, limits=Amount(1, 10)), act=unknown, **EXTERNAL)
    assert out.output.ok and out.output.used is None and out.used == Amount(1, 10)
    greedy = lambda i, c: Result.ok(dist(c.subject, 0.5), used=Amount(1, 50))  # noqa: E731
    out, _ = execute(graph(probe(limits=Amount(1, 10))), run_spec(permissions=GRANT, limits=Amount(1, 99)), act=greedy, **EXTERNAL)
    assert out.output.status == "over_budget" and out.used == Amount(1, 50)
    out, _ = execute(graph(probe(limits=Amount(1, 10))), run_spec(permissions=GRANT, limits=Amount(1, 99)), act=boom, **EXTERNAL)
    assert out.output.status == "error" and out.used == Amount(1, 10)  # 出错不等于没有花费


def test_共享结果不重复计费():
    r = registry(probe=lambda p: Probe(p, spend, calls, **EXTERNAL))
    calls = []
    for name, p in (("a", 0.4), ("b", 0.6)):
        r.add_graph(graph(probe("s", limits=Amount(1, 10)), leaf("own", p), mean("m", "s", "own"), graph_id=name))
    subs = [NodeSpec(n, n, "1", {}, (Link("request", "input:request"),), limits=Amount(1, 10)) for n in "ab"]
    out, _ = execute(graph(*subs, mean("top", "a", "b")), run_spec(permissions=GRANT, limits=Amount(1, 10)), r=r)
    assert len(calls) == 1 and out.used == Amount(1, 10) and out.output.ok


def test_关闭外部调用后外发节点不运行_本地路径照常():
    spec = graph(leaf("x", 0.4), leaf("y", 0.6), probe("e", limits=Amount(1, 10)), mean("m", "x", "y", "e", min_valid=2))
    out, calls = execute(spec, run_spec(limits=Amount(1, 10)), act=spend, **EXTERNAL)
    assert calls == [] and (out.envelopes["e"].status, out.envelopes["e"].reason) == ("denied", "external_disabled")
    assert p_yes(out.output) == pytest.approx(0.5) and out.used == Amount()


def test_来源逐层继承_经聚合也不能外发():
    """本地模型用过的数据没有外发许可，把它的平均结果交给外部模块同样拒绝。"""
    ext = {"inputs": (Port("p", "distribution"),), **EXTERNAL}
    spec = graph(leaf("x", 0.4), leaf("y", 0.6), mean("m", "x", "y"), probe("e", "m", port="p", limits=Amount(1)))
    s = subject()
    private = replace(given(request(), s), sources=("licensed",))
    out, calls = execute(spec, run_spec(permissions=GRANT, inputs={"request": private}), **ext)
    assert calls == [] and (out.output.status, out.output.reason) == ("denied", "egress:acme:licensed")
    assert execute(spec, run_spec(permissions=GRANT, limits=Amount(1)), **ext)[0].output.ok


def test_失败的上游也带着来源():
    ext = {"inputs": (Port("m", "distribution", many=True, tolerant=True),), **EXTERNAL}
    s = subject()
    two = (GraphInput("request", "features"), GraphInput("secret", "features"))
    run = run_spec(permissions=GRANT, inputs={"request": given(request(), s), "secret": replace(given(request(), s), sources=("licensed",))})
    bad = leaf("bad", 2, source="input:secret")  # 概率不合法，必然出错
    spec = graph(bad, leaf("x"), NodeSpec("e", "probe", "1", {}, (Link("m", "bad"), Link("m", "x")), min_valid={"m": 1}), inputs=two)
    out, calls = execute(spec, run, **ext)
    assert out.envelopes["bad"].status == "error" and calls == [] and out.output.status == "denied"


def outbound(source_act, *, caps, **node):
    """没有输入的本地节点 src 经聚合接到外发节点 e；本地支路 m 与它并行。"""
    calls = []
    r = registry(
        src=lambda p: Named("src", source_act, inputs=(), capabilities=caps, **node),
        send=lambda p: Named("send", lambda i, c: calls.append(c) or half(i, c), inputs=(Port("p", "distribution", many=True, tolerant=True),), **EXTERNAL),
    )
    return calls, r


class Named(Probe):
    def __init__(self, name, act, **kw):
        super().__init__({}, act, [], **kw)
        self.spec = replace(self.spec, module_id=name)


@pytest.mark.parametrize("via", ("直接", "经聚合", "经失败原因"))
@pytest.mark.parametrize("caps, source", ((("account_view",), "account"), (("visible_state",), "visible:book")))
def test_没有输入的本地节点读过的内容不能转交外发(via, caps, source):
    def look(inputs, ctx):
        seen = ctx.account if caps == ("account_view",) else ctx.visible.as_of(("synthetic", "book", "A-1"), max_age_ns=None)
        if via == "经失败原因":
            raise ValueError(str(seen))
        return Result.ok(dist(ctx.subject, 0.25))

    calls, r = outbound(look, caps=caps)
    src = NodeSpec("s", "src", "1", {}, ())
    middle = (mean("q", "s"),) if via == "经聚合" else ()
    send = NodeSpec("e", "send", "1", {}, (Link("p", "q" if middle else "s"), Link("p", "x")), min_valid={"p": 1})
    out, _ = execute(graph(src, *middle, leaf("x", 0.4), send, mean("m", "x", "e")), run_spec(permissions=Permissions(("external", *caps), {"acme": ("syn",)})), r=r, visible=State(), account={"cash": 1})
    assert calls == [] and (out.envelopes["e"].status, out.envelopes["e"].reason) == ("denied", f"egress:acme:{source}")
    assert p_yes(out.output) == pytest.approx(0.4)


@pytest.mark.parametrize("source", ("account", "untraced"))
def test_账户与来源不明的内容不能获得外发许可(source):
    with pytest.raises(ValueError, match="不得外发"):
        Permissions(("external",), {"acme": ("syn", source)})


def test_没有写明来源的输入不能外发_与写明的混在一起也一样():
    ext = {"inputs": (Port("p", "distribution"),), **EXTERNAL}
    s = subject()
    two = (GraphInput("request", "features"), GraphInput("other", "features"))
    spec = graph(leaf("x", 0.4), leaf("y", 0.6, source="input:other"), mean("m", "x", "y"), probe("e", "m", port="p"), inputs=two)
    bare = replace(given(request(value=2.0), s), sources=())
    out, calls = execute(spec, run_spec(permissions=GRANT, inputs={"request": given(request(), s), "other": bare}), **ext)
    assert calls == [] and (out.output.status, out.output.reason) == ("denied", "egress:acme:untraced")


def test_没有读过任何内容的本地节点以自己为来源_须逐个许可():
    calls, r = outbound(half, caps=())
    spec = graph(NodeSpec("s", "src", "1", {}, ()), NodeSpec("e", "send", "1", {}, (Link("p", "s"),), min_valid={"p": 1}, limits=Amount(1)))
    plain = run_spec(permissions=GRANT, inputs={})
    spec = replace(spec, inputs=())
    assert execute(spec, plain, r=r)[0].output.reason == "egress:acme:module:src" and calls == []
    assert execute(spec, run_spec(permissions=Permissions(("external",), {"acme": ("module:src",)}), inputs={}, limits=Amount(1)), r=r)[0].output.ok and len(calls) == 1


@pytest.mark.parametrize("version", ("1", "instance"))
def test_状态里留着的旧来源也要核对_检查点恢复后仍在(version):
    """第一个时刻读过盘口，第二个时刻不再读，只凭状态作答。"""
    def once(inputs, ctx):
        if ctx.clock.decision_index == 0:
            ctx.visible.as_of(("synthetic", "book", "A-1"), max_age_ns=None)
        return Result.ok(dist(ctx.subject, 0.25), state="seen" if version == "1" else None)

    calls, r = outbound(once, caps=("visible_state",), state_version=version)
    spec = replace(graph(NodeSpec("s", "src", "1", {}, ()), NodeSpec("e", "send", "1", {}, (Link("p", "s"),), min_valid={"p": 1})), inputs=())
    grant = Permissions(("external", "visible_state"), {"acme": ("syn", "module:src")})
    plan = compile_graph(spec, r)
    session = Session(plan, "run")
    session.execute(replace(at(0, permissions=grant), inputs={}), visible=State())
    if version == "1":
        session = Session(plan, "run", checkpoint=session.checkpoint())
    out = session.execute(replace(at(1, permissions=grant), inputs={}), visible=State())
    assert calls == [] and out.envelopes["s"].sources == ("visible:book",) and out.output.reason == "egress:acme:visible:book"


@pytest.mark.parametrize("egress, reason", [({}, "egress:acme:unlisted"), ({"other": ("syn",)}, "egress:acme:unlisted"), ({"acme": ()}, "egress:acme:module:send"), ({"acme": ("syn",)}, "egress:acme:module:send")])
def test_没有输入的外发节点也须许可供应商与来源(egress, reason):
    """它仍能从上下文看到样本与市场，所以空来源不等于无需许可。"""
    calls = []
    r = registry(send=lambda p: Named("send", lambda i, c: calls.append(c) or spend(i, c), inputs=(), **EXTERNAL))
    spec = graph(leaf("x", 0.4), NodeSpec("e", "send", "1", {}, (), limits=Amount(1, 10)), mean("m", "x", "e"))
    out, _ = execute(spec, run_spec(permissions=Permissions(("external",), egress), limits=Amount(1, 10)), r=r)
    assert calls == [] and (out.envelopes["e"].status, out.envelopes["e"].reason) == ("denied", reason)
    assert p_yes(out.output) == pytest.approx(0.4) and out.used == Amount()
    allowed = run_spec(permissions=Permissions(("external",), {"acme": ("module:send",)}), limits=Amount(1, 10))
    assert execute(spec, allowed, r=r)[0].envelopes["e"].ok and len(calls) == 1


@pytest.mark.parametrize("node, total", [(Amount(), Amount()), (Amount(), Amount(5, 100)), (Amount(0, 10), Amount(5, 100)), (Amount(1, 10), Amount())])
def test_没有预留到调用次数即不发送(node, total):
    spec = graph(leaf("x", 0.4), probe("e", limits=node), mean("m", "x", "e"))
    out, calls = execute(spec, run_spec(permissions=GRANT, limits=total), act=spend, **EXTERNAL)
    assert calls == [] and out.envelopes["e"].status == "over_budget" and out.used == Amount()
    assert p_yes(out.output) == pytest.approx(0.4)


def test_跨运行缓存命中外发结果时不再发送也不扣费():
    cache, calls, spec = {}, [], graph(probe(limits=Amount(1, 10)))
    for i, total in enumerate((Amount(1, 10), Amount())):
        out, _ = execute(spec, run_spec(run_id=f"r{i}", permissions=GRANT, limits=total), calls=calls, act=spend, cache=cache, **EXTERNAL)
        assert out.output.ok and out.used == (total if i == 0 else Amount())
    assert len(calls) == 1


# ---- 可见状态、账户 ----


class State:
    def as_of(self, entity, *, max_age_ns, min_tier="V2"):
        return Answer(5, evidence_id="book:1", available_at_ns=T - 1, tier="V1") if entity[1] == "book" else Answer(reason="missing")

    def trades(self, market, *, since_ns=None):
        return ()

    def trade_coverage(self, market):
        if market != "A-1":
            return Answer(reason="not_yet_available", detail="disputed_trade", evidence_id="proof:2", available_at_ns=T - 1, tier="V1", related_evidence=("trade:9",))
        return Answer(TradeCoverage(0, T - 2, "a"), evidence_id="proof:1", available_at_ns=T - 1, tier="V1", related_evidence=("trade:7",))


def test_只有声明过的能力才给句柄_读过的证据与来源由宿主记下():
    def read(inputs, ctx):
        ctx.visible.as_of(("synthetic", "book", "A-1"), max_age_ns=None)
        return Result.ok(dist(ctx.subject, 0.5), evidence_ids=("book:1",))

    _, calls = execute(graph(probe()), visible=State(), account={"cash": 1})
    assert calls[0].visible is None and calls[0].account is None
    grant = Permissions(("visible_state", "account_view"))
    out, calls = execute(graph(probe()), run_spec(permissions=grant), act=read, visible=State(), account={"cash": 1}, capabilities=("visible_state", "account_view"))
    assert calls[0].account == {"cash": 1} and out.output.evidence_ids == ("book:1",)
    assert out.output.sources == ("account", "syn", "visible:book")
    assert out.trace[0]["reads"] == [[["synthetic", "book", "A-1"], "book:1", None, {"max_age_ns": None, "min_tier": "V2", "related_evidence": (), "available_at_ns": T - 1, "detail": None, "unknown": ()}]]
    other, _ = execute(graph(probe()), run_spec(permissions=grant), act=read, visible=State(), account={"cash": 2}, capabilities=("visible_state", "account_view"))
    assert other.output.input_sha256 != out.output.input_sha256


@pytest.mark.parametrize("market, answer", [("A-1", (["proof:1", None], ("proof:1", "trade:7"))), ("B-1", (["proof:2", "not_yet_available"], ("proof:2", "trade:9")))])
def test_逐笔是否收全可以查询_答案原样交出_依据与来源由宿主记下(market, answer):
    """没有逐笔不等于没有成交。没有收全的答案同样留下依据。"""
    (row, ids), seen = answer, []

    def read(inputs, ctx):
        seen.append(ctx.visible.trade_coverage(market))
        return Result.ok(dist(ctx.subject, 0.5), evidence_ids=ids)

    grant = Permissions(("visible_state",))
    out, _ = execute(graph(probe()), run_spec(permissions=grant), act=read, visible=State(), capabilities=("visible_state",))
    assert seen == [State().trade_coverage(market)]
    assert out.output.ok and out.output.evidence_ids == ids and out.output.sources == ("syn", "visible:trades")
    a = State().trade_coverage(market)
    assert out.trace[0]["reads"] == [[["trade_coverage", market], *row, {"value": a.value, "related_evidence": a.related_evidence, "available_at_ns": T - 1, "detail": a.detail, "unknown": ()}]]


class Least:
    """只给出公开协议所列四项的回答。"""

    def __init__(self, value=None, reason=None, evidence_id=None, related_evidence=()):
        self.value, self.reason, self.evidence_id, self.related_evidence = value, reason, evidence_id, related_evidence


@pytest.mark.parametrize("value, reason", ((TradeCoverage(0, T - 2, "a"), None), (None, "missing"), (object(), None)), ids=("成功", "缺失", "取值不是约定的类型"))
def test_只给协议所列四项的数据源照常可用_没有给出的记为未知(value, reason):
    """G5-MOD-203-01：多记的审计字段不得让节点出错，也不编造时间、不丢依据与来源。"""
    class Custom:
        def as_of(self, entity, *, max_age_ns, min_tier="V2"):
            return Least(value, reason, "book:1", ("book:0",))

        def trade_coverage(self, market):
            return Least(value, reason, "proof:1", ("trade:7",))

    def look(inputs, ctx):
        a, b = ctx.visible.as_of(("synthetic", "book", "A-1"), max_age_ns=5), ctx.visible.trade_coverage("A-1")
        assert a.value is b.value is value and a.reason == b.reason == reason
        return Result.ok(dist(ctx.subject, 0.25))

    calls, r = outbound(look, caps=("visible_state",))
    send = NodeSpec("e", "send", "1", {}, (Link("p", "s"),), min_valid={"p": 1}, limits=Amount(1))
    out, _ = execute(graph(NodeSpec("s", "src", "1", {}, ()), send), run_spec(permissions=Permissions(("external", "visible_state"), {"acme": ("syn",)})), r=r, visible=Custom())
    s = out.envelopes["s"]
    assert s.ok and s.evidence_ids == ("book:0", "book:1", "proof:1", "trade:7") and s.sources == ("visible:book", "visible:trades")
    first, second = (row[3] for row in next(t for t in out.trace if t["path"] == "s")["reads"])
    assert set(first["unknown"]) == {"available_at_ns", "detail"} and "available_at_ns" not in first
    known = value is None or isinstance(value, TradeCoverage)
    assert set(second["unknown"]) == {"available_at_ns", "detail"} | (set() if known else {"value"}) and ("value" in second) == known
    assert calls == [] and out.output.reason == "egress:acme:visible:book,visible:trades"


@pytest.mark.parametrize("other", ({"max_age_ns": 9}, {"min_tier": "V1"}))
def test_同样的回答_查询要求不同_读取记录能区分(other):
    def run(**ask):
        act = lambda i, c: c.visible.as_of(("synthetic", "book", "A-1"), **{"max_age_ns": 5} | ask) and half(i, c)  # noqa: E731
        return execute(graph(probe()), run_spec(permissions=Permissions(("visible_state",))), act=act, visible=State(), capabilities=("visible_state",))[0].output

    assert run().evidence_ids == run(**other).evidence_ids and run().input_sha256 == run().input_sha256 != run(**other).input_sha256


def test_逐笔没有收全而弃权的_结果照样不能外发():
    """弃权也带着读过的来源与依据，下游不能绕过许可。"""
    def look(inputs, ctx):
        return Result.abstain(ctx.visible.trade_coverage("B-1").detail)

    calls, r = outbound(look, caps=("visible_state",))
    send = NodeSpec("e", "send", "1", {}, (Link("p", "s"), Link("p", "x")), min_valid={"p": 1})
    out, _ = execute(graph(NodeSpec("s", "src", "1", {}, ()), leaf("x", 0.4), send, mean("m", "x", "e")), run_spec(permissions=Permissions(("external", "visible_state"), {"acme": ("syn",)})), r=r, visible=State())
    assert (out.envelopes["s"].status, out.envelopes["s"].evidence_ids) == ("abstained", ("proof:2", "trade:9"))
    assert calls == [] and out.envelopes["e"].reason == "egress:acme:visible:trades"


def test_认证运行不得读取没有时间证据的内容():
    act = lambda i, c: c.visible.as_of(("synthetic", "book", "A-1"), max_age_ns=None, min_tier="V3") and half(i, c)  # noqa: E731
    grant = Permissions(("visible_state",))
    kw = {"act": act, "visible": State(), "capabilities": ("visible_state",)}
    assert execute(graph(probe()), run_spec(permissions=grant), **kw)[0].output.status == "error"
    assert execute(graph(probe()), run_spec(permissions=grant, exploratory=True), **kw)[0].output.exploratory


def test_请求_分层与质量标记经聚合仍由宿主带到顶层():
    def act(inputs, ctx):
        return Result.ok(dist(ctx.subject, 0.5), strata={"phase": ctx.node, "slot": "9"}, quality_flags=(f"flag-{ctx.node}",))

    out, _ = execute(graph(probe("a", named=True), probe("b", named=True), mean("m", "a", "b")), act=act)
    e = out.output
    assert e.requests == (request().digest(),)
    assert (e.strata, e.quality_flags) == ({"phase": "mixed", "slot": "9"}, ("flag-a", "flag-b"))


def test_改写请求的模块不能丢掉原请求或探索标记():
    changed = request(value=2.0)
    out, _ = execute(graph(probe()), act=lambda i, c: Result.ok(changed), output="features")
    assert out.output.requests == tuple(sorted((request().digest(), changed.digest())))
    explore = replace(changed, exploratory=True)
    bad, _ = execute(graph(probe()), act=lambda i, c: Result.ok(explore), output="features")
    assert (bad.output.status, bad.output.reason) == ("error", "bad_output")
    ok, _ = execute(graph(probe()), run_spec(exploratory=True), act=lambda i, c: Result.ok(explore), output="features")
    assert ok.output.exploratory


def test_委托环境由宿主告知模块_写错即作废():
    run = run_spec(permissions=Permissions(order_environment="replay"))
    for env, status in (("replay", "ok"), ("synthetic", "error")):
        out, calls = execute(graph(probe()), run, act=lambda i, c, env=env: Result.ok(Intents((CancelRequested(env, "i0", "e"),))), output="intents")
        assert calls[0].order_environment == "replay" and out.output.status == status


# ---- 有状态模块 ----


def count(inputs, ctx):
    n = int(ctx.state or 0) + 1
    return Result.ok(dist(ctx.subject, n / 10), state=str(n))


def at(i, **kw):
    s, r = subject(at=T + i), request(at=T + i)
    return run_spec(subjects={"event": s}, inputs={"request": given(r, s)}, deadline_ns=T + i + 100, **kw)


def stateful(act=count, **node):
    return compile_graph(graph(probe(**node)), registry(probe=lambda p: Probe(p, act, [], state_version="1")))


def test_状态按运行隔离_时刻只能向前():
    session, other = Session(stateful(), "run"), Session(stateful(), "other")
    assert [p_yes(session.execute(at(i)).output) for i in (0, 1000)] == [0.1, 0.2]
    assert p_yes(other.execute(at(0, run_id="other")).output) == 0.1
    for bad in (at(1000), at(500)):
        with pytest.raises(ValueError, match="时刻"):
            session.execute(bad)
    with pytest.raises(ValueError, match="运行"):
        session.execute(at(2000, run_id="other"))


def test_过期的结果不提交状态():
    session = Session(stateful(duration_ns=200), "run")
    assert session.execute(at(0)).output.status == "expired" and session.checkpoint()["states"] == {}


def test_检查点可恢复_换了图则拒绝():
    session = Session(stateful(), "run")
    session.execute(at(0))
    saved = session.checkpoint()
    again = Session(stateful(), "run", checkpoint=saved)
    assert p_yes(again.execute(at(1000)).output) == p_yes(session.execute(at(1000)).output) == 0.2
    with pytest.raises(ValueError, match="检查点"):
        Session(stateful(duration_ns=1), "run", checkpoint=saved)
    with pytest.raises(ValueError, match="检查点"):
        Session(stateful(), "other", checkpoint=saved)


def both(plan, first):
    """同一会话，以及从检查点恢复的会话。"""
    for restore in (False, True):
        session = Session(plan, "run")
        assert session.execute(first).output.ok
        yield Session(plan, "run", checkpoint=session.checkpoint()) if restore else session


def test_状态在产生之前不可读_排队后重新核对截止():
    """第一次在 T+80 才算完。第二次从 T+1 开始，须等到 T+80，最早 T+160 完成，已过 T+101 的截止。"""
    for session in both(stateful(duration_ns=80), at(0)):
        late = session.execute(at(1)).output
        assert (late.status, late.reason, late.started_at_ns, late.available_at_ns) == ("expired", "deadline", T + 80, T + 101)
        assert session.checkpoint()["states"] == {"p": "1"}
        assert p_yes(session.execute(at(80)).output) == 0.2  # 恰在可用时刻，不必等


def test_等待之后仍来得及则有效_起点为状态可用时刻():
    for session in both(stateful(duration_ns=80), at(0)):
        e = session.execute(replace(at(1), deadline_ns=T + 160)).output
        assert (p_yes(e), e.started_at_ns, e.available_at_ns) == (0.2, T + 80, T + 160)


def test_等到截止仍不可读的不运行_在截止时刻结束():
    for session in both(stateful(duration_ns=80), at(0)):
        e = session.execute(replace(at(1), deadline_ns=T + 50)).output
        assert (e.status, e.reason, e.available_at_ns) == ("expired", "deadline_passed", T + 50)


def test_等待计入复合模块的时限():
    r = registry(probe=lambda p: Probe(p, count, [], state_version="1"))
    r.add_graph(graph(probe(duration_ns=80), graph_id="inner"))
    plan = compile_graph(graph(NodeSpec("n", "inner", "1", {}, (Link("request", "input:request"),), timeout_ns=90)), r)
    for session in both(plan, at(0)):
        e = session.execute(replace(at(1), deadline_ns=T + 500)).output
        assert (e.status, e.available_at_ns) == ("expired", T + 91)


class Counter:
    """状态在对象内部。"""

    def __init__(self):
        self.n = 0

    def __call__(self, inputs, ctx):
        self.n += 1
        return Result.ok(dist(ctx.subject, self.n / 10))


def held(**node):
    return compile_graph(graph(probe(**node)), registry(probe=lambda p: Probe(p, Counter(), [], state_version="instance")))


def test_对象内部的状态同样须等待():
    session = Session(held(duration_ns=80), "run")
    session.execute(at(0))
    e = session.execute(replace(at(1), deadline_ns=T + 160)).output
    assert (p_yes(e), e.started_at_ns, e.available_at_ns) == (0.2, T + 80, T + 160)


def test_超时已改变对象内部状态的节点不再使用():
    session = Session(held(duration_ns=80), "run")
    session.execute(at(0))
    assert session.execute(at(1)).output.reason == "deadline"
    for t in (1000, 2000):
        e = session.execute(at(t)).output
        assert (e.status, e.reason) == ("error", "state_lost")



# ---- 跨运行缓存 ----


def test_缓存命中不重复运行_且保留原可用时刻():
    cache, calls = {}, []
    spec = graph(probe(duration_ns=50))
    first, _ = execute(spec, calls=calls, cache=cache)
    again, _ = execute(spec, run_spec(run_id="run2"), calls=calls, cache=cache)
    assert len(calls) == 1 and again.output == first.output and again.output.available_at_ns == T + 50
    assert again.used == Amount() and again.trace[0]["shared_from"] == CACHED


@pytest.mark.parametrize("change", ["seed", "snapshot", "deadline", "input", "mode_params", "code"])
def test_任一条件不同即不命中(change):
    cache, calls = {}, []
    spec = graph(probe())
    execute(spec, calls=calls, cache=cache)
    s, r = subject(), request(value=2.0)
    run = {"seed": run_spec(seed=2), "snapshot": run_spec(snapshot_id="s2"), "deadline": run_spec(deadline_ns=T + 5), "input": run_spec(inputs={"request": given(r, s)})}.get(change, run_spec())
    if change == "mode_params":
        spec = graph(probe(named=True))
    if change == "code":
        Session(compile_graph(spec, registry(probe=lambda p: Probe(p, half, calls))), "run", cache=cache, version="other").execute(run)
    else:
        execute(spec, run, calls=calls, cache=cache)
    assert len(calls) == 2


def tentative(inputs, ctx):
    """普通输入，给出只能用于探索的请求。"""
    return Result.ok(replace(inputs["request"][0].envelope.payload, exploratory=True))


def relay(calls):
    r = registry(probe=lambda p: Probe(p, tentative, calls, output="features"))
    return graph(probe(), leaf("x", 0.4, source="p")), r


@pytest.mark.parametrize("warm", (False, True))
def test_探索运行的结果不能在正式运行中命中(warm):
    cache, calls = {}, []
    spec, r = relay(calls)
    if warm:
        assert execute(spec, run_spec(run_id="try", exploratory=True), r=r, cache=cache)[0].output.ok
    out, _ = execute(spec, run_spec(), r=r, cache=cache)
    assert (out.envelopes["p"].status, out.envelopes["p"].reason) == ("error", "bad_output") and out.output.status == "missing"
    assert len(calls) == 1 + warm


def test_缓存里标为探索的信封不用于正式运行_即使键相同():
    """键由宿主算出，缓存却由调用方持有，所以命中时再核对一次。"""
    cache, calls, spec = {}, [], graph(probe())
    execute(spec, calls=calls, cache=cache)
    (key,) = cache
    cache[key] = replace(cache[key], exploratory=True)
    out, _ = execute(spec, calls=calls, cache=cache)
    assert len(calls) == 2 and out.output.ok and not out.output.exploratory


@pytest.mark.parametrize("exploratory", (False, True))
def test_同一资格的运行照常复用(exploratory):
    cache, calls, spec = {}, [], graph(probe())
    for i in range(2):
        out, _ = execute(spec, run_spec(run_id=f"r{i}", exploratory=exploratory), calls=calls, cache=cache)
    assert len(calls) == 1 and out.trace[0]["shared_from"] == CACHED and out.output.ok


@pytest.mark.parametrize("restore", (False, True))
def test_探索运行写下的状态不能用于正式运行(restore):
    session = Session(stateful(), "run")
    assert session.execute(at(0, exploratory=True)).output.ok
    if restore:
        session = Session(stateful(), "run", checkpoint=session.checkpoint())
    e = session.execute(at(1000)).output
    assert (e.status, e.reason) == ("error", "exploratory_state")
    assert p_yes(session.execute(at(2000, exploratory=True)).output) == 0.2  # 探索运行之间照常接续


def test_正式运行写下的状态可以继续用于两种运行():
    session = Session(stateful(), "run")
    assert [p_yes(session.execute(at(i * 1000, exploratory=x)).output) for i, x in enumerate((False, False, True))] == [0.1, 0.2, 0.3]


def test_依赖可见状态或账户的结果不进缓存():
    cache, calls = {}, []
    run = run_spec(permissions=Permissions(("account_view",)))
    for cash in (1, 2):
        execute(graph(probe()), run, calls=calls, cache=cache, account={"cash": cash}, capabilities=("account_view",))
    assert len(calls) == 2 and not cache
