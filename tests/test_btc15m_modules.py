"""三个既有模型接成策略模块后，答案与直接调用完全相同。全部为合成数据。"""

from functools import cache

import pytest

from kqr.data.store import Dataset
from kqr.models.btc15m.adapter import IndexProbability, MidProbability
from kqr.models.btc15m.baselines import MarketMid, RandomWalk
from kqr.models.btc15m.inputs import SECOND
from kqr.models.btc15m.paths import PathSimulation
from kqr.models.interface import Abstention, Prediction
from kqr.modules import voting
from kqr.modules.entry import GraphModel
from kqr.modules.graph import GraphSpec, GraphInput, Link, NodeSpec, Registry, compile_graph
from kqr.modules.types import Frozen
from kqr.samples.btc15m import develop, modules
from kqr.samples.btc15m.__main__ import make

MS = 10**6


@cache
def models():
    cuts = (0.5, 2.0)
    return {
        "path": IndexProbability(PathSimulation(300, 480, 10, 20, seed=1), 0, outage_probability="0.01", volatility_cuts=cuts),
        "walk": IndexProbability(RandomWalk(300), 0, volatility_cuts=cuts), "mid": MidProbability(MarketMid(900 * SECOND), 0),
    }  # fmt: skip


@pytest.fixture(scope="module")
def requests(tmp_path_factory):
    root = tmp_path_factory.mktemp("btc") / "data"
    make(root)
    return [s.request for s in develop.samples(Dataset(root / "dataset")) if s.request]


def graph(*names, frozen=Frozen(0, "test:fixed"), mean=False):
    registry = Registry()
    modules.register(registry, models().values(), frozen)
    voting.register(registry)
    nodes = [NodeSpec(n, models()[n].card.model_id, models()[n].card.model_version, {}, links=(Link("request", "input:request"),), duration_ns=MS) for n in names]
    if mean:
        nodes.append(NodeSpec("mean", "mean_probability", "1", {}, links=tuple(Link("members", n) for n in names), min_valid={"members": 2}, duration_ns=MS))
    spec = GraphSpec("btc", "1", ("event",), (GraphInput("request", "features"),), tuple(nodes), nodes[-1].node_id)
    return GraphModel(compile_graph(spec, registry), feature_version="btc15m/1", table=modules.states, sources=("synthetic",), snapshot_id="s", budget_ns=SECOND)


@pytest.mark.parametrize("name", ["path", "walk", "mid"])
def test_module_gives_exactly_the_answer_of_the_model(requests, name):
    wrapped, kinds = graph(name), set()
    for q in requests:
        a, b = models()[name].predict(q), wrapped.predict(q)
        kinds.add(type(a))
        assert type(a) is type(b) and set(a.evidence_ids) == set(b.evidence_ids)
        if isinstance(a, Abstention):
            assert a.reason == b.reason
            continue
        t = q.markets[0].ticker
        assert (a.p_yes(t), a.intervals, a.interval_level, a.strata) == (b.p_yes(t), b.intervals, b.interval_level, b.strata)
        assert {s.name for s in b.states} == {"yes", "no", "abnormal"}
    assert kinds == {Prediction, Abstention}


def test_models_can_be_combined_in_one_graph(requests):
    both, t = graph("path", "walk", mean=True), 0
    for q in requests:
        a, b, c = models()["path"].predict(q), models()["walk"].predict(q), both.predict(q)
        if isinstance(a, Prediction) and isinstance(b, Prediction):
            ticker, t = q.markets[0].ticker, t + 1
            assert c.p_yes(ticker) == pytest.approx((a.p_yes(ticker) + b.p_yes(ticker)) / 2)
        else:
            assert isinstance(c, Abstention)
    assert t


def test_unknown_or_late_freeze_cannot_be_used_outside_exploration(requests):
    for frozen in (None, Frozen(max(q.decision_time_ns for q in requests) + 1, "test:late")):
        with pytest.raises(ValueError):
            graph("walk", frozen=frozen).predict(requests[0])
