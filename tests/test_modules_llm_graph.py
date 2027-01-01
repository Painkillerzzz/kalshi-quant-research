"""大模型模块放进两层嵌套的图，由调度器执行。合成、离线。"""

import json

import pytest
from modules_synthetic import graph, leaf, mean, registry, request, run_spec, subject
from test_modules_llm import PARAMS, PROB, Bench, sourced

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
