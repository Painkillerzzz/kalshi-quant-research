"""同一份样本送进正式回放与账本后的执行后指标。全部为合成数据，盈亏没有市场含义。"""

import json
from types import SimpleNamespace

import pytest

from kqr.book.types import Book
from kqr.core.visibility import Answer
from kqr.ledger.types import MarketRef
from kqr.models.btc15m.inputs import SECOND
from kqr.replay.api import Kind
from kqr.research.registry import Registry
from kqr.samples.btc15m import desk, develop, synthetic
from kqr.samples.btc15m.__main__ import main, make

WORLD = {"days": 14, "quarters": 4, "scenarios": ("normal", "unsettled", "strike_late", "unobserved")}
REF = MarketRef("M", "E", "KXBTC15M", 0, 1, "binary_1usd")


def decide(*signals, bid=4900, ask=5100, params=desk.RULE, reason=None):
    """逐个时刻各给一条信号，返回每次的决定与各样本的去处。"""
    table = {t: (s,) for t, s in enumerate(signals)}
    book = Book(((bid, 1000),) if bid else (), ((ask, 1000),) if ask else (), 0, 0, 0, "snap", "lane")
    state = SimpleNamespace(as_of=lambda entity, max_age_ns: Answer(reason=reason, evidence_id="q") if reason else Answer(book, None, "q", 0, "V1"))
    taker = desk.ThresholdTaker(table, fit_cutoff_ns=0, params=params)
    return [taker.decide(SimpleNamespace(now_ns=t), state, None, None) for t in range(len(signals) + 1)], taker.seen


def signal(p, name="a", reason=None):
    return desk.Signal(name, REF, p, reason)


def test_rule_buys_the_side_whose_edge_after_cost_clears_the_threshold():
    """卖一 0.51，费用 0.07 × 0.51 × 0.49 = 0.017493。概率 0.55 的净优势 0.0225，高于门槛 0.02；0.547 为 0.0195，不够。"""
    (d, late), seen = decide(signal(0.55))
    (i,) = d.intents
    assert (i.outcome_side, i.limit_yes_e4, i.count_e2, i.tif) == ("yes", 5100, 100, "ioc")
    assert decide(signal(0.58))[0][0].intents[0].limit_yes_e4 == 5400  # 0.54 时净优势 0.0226，0.55 时 0.0127
    assert late.reason == "not_scheduled" and seen == {"a": "intent:a"}
    assert decide(signal(0.547))[1] == {"a": "below_threshold"}
    (d, _), _ = decide(signal(0.45))  # 买 NO，按买一 0.49
    assert (d.intents[0].outcome_side, d.intents[0].limit_yes_e4) == ("no", 4900)


def test_the_mid_itself_never_clears_any_nonnegative_threshold():
    for bid, ask in ((4900, 5100), (100, 9900), (9800, 9900), (100, 200)):
        assert decide(signal((bid + ask) / 20_000), bid=bid, ask=ask, params={"min_edge_e4": "0", "count_e2": "100"})[1] == {"a": "below_threshold"}


def test_every_abstention_keeps_its_own_reason():
    assert decide(signal(None, reason="abstained:x"))[1] == {"a": "abstained:x"}
    assert decide(signal(0.9), reason="stale")[1] == {"a": "book:stale"}
    assert decide(signal(0.9), bid=None, ask=None)[1] == {"a": "book:no_level"}
    assert decide(signal(0.9, "a"), signal(0.9, "b"))[1] == {"a": "intent:a", "b": "already_ordered"}


def test_events_stop_before_the_end_and_unsettled_contracts_have_no_result():
    w = synthetic.world(quarters=2, scenarios=("normal", "unsettled"))
    normal, unsettled = (next(r for r in w.results if w.scenarios[r.close_ns] == k) for k in ("normal", "unsettled"))
    rows = desk.events(w, 0, 2**62)
    of = lambda r, kind: [e for e in rows if e.entity[1] == r.ticker and e.kind is kind]  # noqa: E731
    assert [e.available_at_ns for e in of(normal, Kind.RESULT)] == [normal.known_at_ns] and not of(unsettled, Kind.RESULT) and not of(unsettled, Kind.FUNDS_AVAILABLE)
    cut = desk.events(w, 0, normal.known_at_ns)
    assert all(e.available_at_ns < normal.known_at_ns for e in cut) and not [e for e in cut if e.kind is Kind.RESULT]


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    root = tmp_path_factory.mktemp("desk")
    make(root / "data", **WORLD)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(develop, "PARAMS", develop.PARAMS | {"paths": "20"})
        assert main(["compare", "--root", str(root / "data"), "--out", str(root / "out")]) == 0
    return root, json.loads((root / "out/scorer/report.json").read_text()), json.loads((root / "out/scorer/execution.json").read_text())


def test_each_predictor_runs_every_fold_and_scenario_once(done):
    root, _, x = done
    assert x["scenarios"] == ["base", "latency_x2", "visible_size_half", "worse_one_tick", "joint", "fee=1.5", "fee=2"]
    assert [(r["predictor"], r["fold"], r["scenario"]) for r in x["runs"]] == [(p, f, s) for p in desk.PREDICTORS for f in (0, 1) for s in x["scenarios"]]
    assert x["status"] == "synthetic_only" and x["attempts"] == 4  # 三个预测者与概率实验同族
    with Registry(root / "out/scorer/registry.sqlite", sealed=root / "out/scorer/sealed") as registry:
        rows = [r for r in registry._bodies("finish") if r["experiment_id"] == x["experiment_id"]]
        assert len(rows) == len(x["runs"]) and {(r["status"], r["phase"]) for r in rows} == {("completed", "test")}
        assert not registry._bodies("blind")


def test_everything_planned_stays_in_the_denominator(done):
    """每个预测者的分母都是两天 × 四个刻钟 × 七个时点，逐项去处之和等于它。尚未结算的合约照样作决定。"""
    x = done[2]
    for r in x["runs"]:
        assert sum(r["samples"].values()) == 2 * 4 * 7 and r["samples"]["excluded:unobserved_listing"] == 2 * 7
        assert "after_last_decision" not in r["samples"]
    base = [r for r in x["runs"] if r["scenario"] == "base" and r["predictor"] == "random_walk"]
    assert sum(r["samples"].get("filled", 0) for r in base) > 0 and any(r["open_positions"] for r in base)


def test_the_market_mid_places_no_order_and_earns_nothing(done):
    for r in (r for r in done[2]["runs"] if r["predictor"] == "market_mid"):
        assert not {k for k in r["samples"] if k.startswith(("filled", "unfilled", "refused"))}
        assert r["daily_net_e6"] == [0, 0] and "fill_rate" not in r["metrics"]


def test_each_stress_actually_changes_something(done):
    """压力情景若与基准完全相同，等于没有施压。"""
    of = lambda name: [(r["daily_net_e6"], r["metrics"].get("fill_rate")) for r in done[2]["runs"] if r["scenario"] == name]  # noqa: E731
    assert all(of(name) != of("base") for name in done[2]["scenarios"][1:] if name != "visible_size_half")


def test_probability_and_execution_are_separate_reports(done):
    _, report, x = done
    assert set(report["models"]) == {"model", "market_mid", "random_walk"} and "runs" not in report
    assert not [k for r in x["runs"] for k in r["metrics"] if "brier" in k or "log_loss" in k]
    assert report["dataset_sha256"] == x["dataset_sha256"] and report["experiment_id"] != x["experiment_id"]


def test_another_world_is_refused_before_anything_is_written(done, tmp_path):
    other = synthetic.world(**WORLD | {"seed": 2})
    with pytest.raises(ValueError, match="合成环境"):
        develop.run(done[0] / "data", tmp_path / "out", world=other)
    assert not (tmp_path / "out").exists()


def test_a_probability_that_differs_between_the_two_experiments_is_refused():
    window = SimpleNamespace(split=desk.experiment(develop.split(synthetic.START_S * SECOND, 14), 1).split)
    fold = develop.folds(window.split)[0]
    request = SimpleNamespace()
    s = SimpleNamespace(sample_id="a", decision_time_ns=fold.test.start_ns, request=request, tickers=("M",), event_ticker="E", excluded=None)
    answer = SimpleNamespace(predict=lambda _: SimpleNamespace(request_digest="q", reason="r"))
    fitted = {n: dict.fromkeys(("model", "random_walk", "market_mid"), answer) for n in (0, 1)}
    row = {"fold": 0, "model": "model", "sample_id": "a", "request_sha256": "q", "p_yes": None}
    assert develop.tables(window, [s], fitted, [row])["path_simulation", fold.test.start_ns]
    for wrong in ({"request_sha256": "other"}, {"p_yes": 0.5}):
        with pytest.raises(ValueError, match="概率不同"):
            develop.tables(window, [s], fitted, [row | wrong])
