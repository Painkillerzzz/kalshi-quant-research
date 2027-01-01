"""大模型模块放进两层嵌套的图，由调度器执行。合成、离线。"""

import hashlib
import json
from dataclasses import replace

import pytest
from modules_synthetic import T, graph, leaf, mean, registry, request, run_spec, subject
from test_llm_gate import fresh
from test_modules_llm import PARAMS, PROB, Bench, sourced

from kqr.llm.budget import Budget, Caps, Price
from kqr.llm.gate import Gate
from kqr.llm.policy import Policy
from kqr.llm.replay import Recorder, Replay, Scripted
from kqr.llm.wire import Reply
from kqr.modules.graph import Link, NodeSpec, Permissions, compile_graph
from kqr.modules.llm import LlmModule
from kqr.modules.run import Session
from kqr.modules.types import Amount, Frozen, Halt

ROOM = Amount(1, 20_000, 0)
OPEN = Permissions(("external",), {"fixture": ("syn", "syn:prompt")})


def execute(reply, *, permissions=OPEN, limits=ROOM, run_id="run"):
    b = Bench(reply)
    reg = registry(llm=lambda params: LlmModule(b.gate, params, Frozen(0, "syn:freeze")))
    params = PARAMS | {"output": "distribution"}
    llm = NodeSpec("llm", "llm", "1", params, (Link("request", "input:request"),), limits=ROOM)
    reg.add_graph(graph(llm, leaf("local", 0.5), mean("mean", "llm", "local"), graph_id="inner"))
    inner = NodeSpec("inner", "inner", "1", {}, (Link("request", "input:request"),), limits=ROOM)
    plan = compile_graph(graph(inner, leaf("other", 0.1), mean("top", "inner", "other", min_valid=2)), reg)
    spec = run_spec(run_id=run_id, inputs={"request": sourced(request(), subject())}, permissions=permissions, limits=limits)
    return Session(plan, run_id).execute(spec), b


def yes(envelope):
    return envelope.payload.probabilities["yes"]


def test_nested_llm_contributes_and_passes_on_its_sources():
    done, b = execute(PROB)
    assert yes(done.output) == pytest.approx(((0.7 + 0.5) / 2 + 0.1) / 2) and len(b.seen) == 1
    assert set(done.output.sources) == {"syn", "syn:prompt"} and done.used == ROOM  # 替身没有报告用量，按预留全额计


@pytest.mark.parametrize("change", [{"permissions": Permissions()}, {"permissions": Permissions(("external",), {"fixture": ("syn",)})}, {"limits": Amount()}])
def test_without_permission_or_budget_nothing_is_sent_and_local_models_go_on(change):
    done, b = execute(PROB, **change)
    assert b.seen == [] and done.used == Amount() and not done.envelopes["inner/llm"].ok
    assert yes(done.output) == pytest.approx((0.5 + 0.1) / 2)


def test_refusal_is_traced_not_filled():
    done, _ = execute(Reply("refused", "safety"))
    assert (done.envelopes["inner/llm"].status, done.envelopes["inner/llm"].reason) == ("error", "refused:safety")
    assert yes(done.output) == pytest.approx((0.5 + 0.1) / 2)


def test_missing_sealed_record_stops_the_whole_run():
    with pytest.raises(Halt):
        execute(Reply("replay_missing", "not_recorded"))


def test_repeat_is_byte_identical():
    assert execute(json.loads(json.dumps(PROB)))[0].sha256 == execute(PROB)[0].sha256


# 跨运行缓存与封存记录：冷热缓存须同样终止，或各自返回本次封存的答案


PAID = Amount(1, 20_000, 10**6)
OTHER = PROB | {"probabilities": {"s0": 0.1, "s1": 0.9, "s2": 0.0}}


def rounds(mode, *, text="", answer=PROB, keep=True, took=10, rules=None, asked=None):
    """一个 Gate：mode 为 replay 时读 text，否则作答并把每次结果写进返回的列表。"""
    now, lines, caps = [T], [], Caps(requests=9, tokens=10**6, cost_microusd=10**6)

    def respond(r):
        (asked if asked is not None else []).append(r)
        now[0] += took
        return Reply(text=json.dumps(answer))

    made = {
        mode: lambda: Scripted(respond, lambda: now[0]),
        "replay": lambda: Replay(text, hashlib.sha256(text.encode()).hexdigest()),
    }
    rules = rules or Policy(llm_enabled=True, mode=mode)
    return Gate(rules, made, Budget(caps, caps), lambda line: None, lambda: now[0], lambda ns: None, prices={("fixture", "syn"): Price(1, 1)}, recorder=Recorder(lines.append, lambda _: keep), ledger=fresh() if mode == "online" else None), lines


def once(gate, cache, *, node="llm", run_id="run"):
    reg = registry(llm=lambda params: LlmModule(gate, params, Frozen(0, "syn:freeze")))
    spec = NodeSpec(node, "llm", "1", PARAMS | {"output": "distribution"}, (Link("request", "input:request"),), limits=PAID)
    plan = compile_graph(graph(spec), reg)
    run = run_spec(run_id=run_id, inputs={"request": sourced(request(), subject())}, permissions=OPEN, limits=PAID)
    try:
        out = Session(plan, run_id, cache=cache).execute(run).output
    except Halt:
        return "halt"
    return out.status, yes(out) if out.ok else None, out.available_at_ns


def sealed(**kw):
    gate, lines = rounds("synthetic", **kw)
    once(gate, None)
    return "".join(lines)


def test_a_warm_cache_never_stands_in_for_this_runs_sealed_record():
    archives = {"甲": sealed(), "乙": sealed(answer=OTHER, took=30), "空": "", "只留来源": sealed(keep=False)}
    asked = []
    replay = lambda name, cache: once(rounds("replay", text=archives[name], asked=asked)[0], cache)  # noqa: E731
    cold = {name: replay(name, None) for name in archives}
    assert cold == {"甲": ("ok", 0.7, T + 10), "乙": ("ok", 0.1, T + 30), "空": "halt", "只留来源": "halt"}
    for first in archives:
        for second in archives:
            cache = {}
            assert (replay(first, cache), replay(second, cache)) == (cold[first], cold[second]), (first, second)
    assert asked == []


def test_a_record_made_for_one_node_does_not_answer_another():
    text, cache = sealed(), {}
    assert once(rounds("replay", text=text)[0], cache)[0] == "ok"
    assert once(rounds("replay", text=text)[0], cache, node="other") == once(rounds("replay", text=text)[0], None, node="other") == "halt"


def test_a_withdrawn_online_model_is_refused_despite_an_earlier_answer():
    allowed, cache = Policy(llm_enabled=True, mode="online", online_models=frozenset({("fixture", "syn")})), {}
    gate, _ = rounds("online", rules=allowed)
    assert once(gate, cache)[0] == "ok"
    asked = []
    gate, _ = rounds("online", rules=replace(allowed, online_models=frozenset()), asked=asked)
    assert once(gate, cache)[0] == "error" and asked == []


@pytest.mark.parametrize("replica, asked", [(0, ["llm-a"]), (1, ["llm-a", "llm-b"])])
def test_only_a_declared_replica_is_an_independent_answer(replica, asked):
    """同一次运行内完全相同的两个节点只问一次、只计一次费；写明不同 replica 的才各问一次、各自留痕。"""
    seen = []
    gate, _ = rounds("synthetic", asked=seen)
    reg = registry(llm=lambda params: LlmModule(gate, params, Frozen(0, "syn:freeze")))
    node = lambda name, n: NodeSpec(name, "llm", "1", PARAMS | {"output": "distribution"}, (Link("request", "input:request"),), limits=ROOM, replica=n)  # noqa: E731
    pair = node("llm-a", 0), node("llm-b", replica)
    if not replica:
        with pytest.raises(ValueError, match="replica"):  # 同一个答案不能在一次聚合里算两票
            compile_graph(graph(*pair, mean("mean", "llm-a", "llm-b")), reg)
    apart = leaf("x", 0.5), leaf("y", 0.1), mean("m-a", "llm-a", "x"), mean("m-b", "llm-b", "y"), mean("top", "m-a", "m-b")
    plan = compile_graph(graph(*pair, *apart), reg)
    done = Session(plan, "run").execute(run_spec(inputs={"request": sourced(request(), subject())}, permissions=OPEN, limits=ROOM + ROOM))
    rows = {row["path"]: row["shared_from"] for row in done.trace}
    assert [r.task_id for r in seen] == asked and done.used.calls == len(asked)
    assert (rows["llm-a"], rows["llm-b"]) == (None, None if replica else "llm-a")
