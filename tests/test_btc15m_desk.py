"""同一份样本送进正式回放与账本后的执行后指标。全部为合成数据，盈亏没有市场含义。"""

import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from functools import cache
from types import SimpleNamespace

import pytest
from helpers import btc15m_coarse_grid, btc15m_samples_read_once

from kqr.book.types import Book
from kqr.core.visibility import Answer
from kqr.ledger.types import MarketRef
from kqr.models.btc15m.inputs import SECOND
from kqr.replay.api import Kind
from kqr.core.canonical import sha256
from kqr.data.store import Dataset
from kqr.data.vault import Vault, write_labels
from kqr.research.devset import freeze
from kqr.research.registry import Registry
from kqr.samples.btc15m import desk, develop, synthetic
from kqr.samples.btc15m.__main__ import main, make
from kqr.samples.btc15m.labels import write_settled
from kqr.samples.btc15m.slices import label_rows

WORLD = {"days": 14, "quarters": 4, "scenarios": ("normal", "unsettled", "strike_late", "unobserved")}
REF = MarketRef("M", "E", "KXBTC15M", 0, 1, "binary_1usd")


@pytest.fixture(scope="module", autouse=True)
def coarse_grid():
    with btc15m_coarse_grid() as times, btc15m_samples_read_once():
        yield times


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
        registry.verify()  # 关闭后重新打开，登记链完整，尝试次数与报告相同
        assert registry.multiplicity("SYN-BTC15M") == x["attempts"]
        rows = [r for r in registry._bodies("finish") if r["experiment_id"] == x["experiment_id"]]
        assert len(rows) == len(x["runs"]) and {(r["status"], r["phase"]) for r in rows} == {("completed", "test")}
        assert not registry._bodies("blind")


def test_everything_planned_stays_in_the_denominator(done, coarse_grid):
    """每个预测者的分母都是两天 × 四个刻钟 × 每个刻钟的时点数，逐项去处之和等于它。尚未结算的合约照样作决定。"""
    x = done[2]
    for r in x["runs"]:
        assert sum(r["samples"].values()) == 2 * 4 * coarse_grid and r["samples"]["excluded:unobserved_listing"] == 2 * coarse_grid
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


def stub(*asked, isolated=(), withheld=()):
    """开发集的替身：第一轮问了 asked，isolated 在该轮之外，withheld 没有取用。"""
    window = SimpleNamespace(split=desk.experiment(develop.split(synthetic.START_S * SECOND, 14), 1).split)
    fold = develop.folds(window.split)[0]
    rows = [SimpleNamespace(sample_id=i, decision_time_ns=fold.test.start_ns, request=SimpleNamespace(), tickers=("M",), event_ticker="E", excluded=None) for i in (*asked, *isolated, *withheld)]
    dev = SimpleNamespace(
        experiment=window, samples=dict.fromkeys((*asked, *isolated)), questions=lambda f, name: dict.fromkeys(asked) if f == 0 else {},
        allocations=[SimpleNamespace(fold=f, excluded=dict.fromkeys(isolated, "embargo") if f.index == 0 else {}) for f in develop.folds(window.split)],
    )  # fmt: skip
    answer = SimpleNamespace(predict=lambda _: SimpleNamespace(request_digest="q", reason="r"))
    fitted = {n: dict.fromkeys(develop.MODELS, answer) for n in (0, 1)}
    record = [{"fold": 0, "model": m, "sample_id": i, "request_sha256": "q", "p_yes": None, "abstained": "r"} for m in develop.MODELS for i in asked]
    return dev, rows, fitted, record, fold.test.start_ns


def test_a_probability_that_differs_between_the_two_experiments_is_refused():
    dev, rows, fitted, record, start = stub("a")
    assert develop.tables(dev, rows, fitted, record)["path_simulation", start]
    for wrong in ({"request_sha256": "other"}, {"p_yes": 0.5}, {"abstained": "other"}):
        with pytest.raises(ValueError, match="不同"):
            develop.tables(dev, rows, fitted, [record[0] | wrong, *record[1:]])


def test_a_missing_repeated_or_foreign_answer_is_refused_not_filled_in():
    """BTC-153-02：删一行或复制一行预测，都不得由回放一侧悄悄补算。"""
    dev, rows, fitted, record, _ = stub("a", "b")
    develop.tables(dev, rows, fitted, record)
    for wrong in (record[1:], [*record, record[0]], [*record, record[0] | {"sample_id": "c"}], [*record, record[0] | {"fold": 1}]):
        with pytest.raises(ValueError, match="应答"):
            develop.tables(dev, rows, fitted, wrong)
    with pytest.raises(ValueError, match="全集"):  # 问过的样本不在回放的全集里
        develop.tables(dev, rows[1:], fitted, record)


def test_samples_kept_out_of_scoring_are_still_decided_and_counted_apart():
    """应隔离的样本不评分，但决策时并不知道它日后会被隔离，所以照样交给回放。来历不明的则拒绝。"""
    dev, rows, fitted, record, start = stub("a", isolated=("b",), withheld=("c",))
    (signals,) = develop.tables(dev, rows, fitted, record)["market_mid", start].values()
    assert [s.sample_id for s in signals] == ["a", "b", "c"]
    dev.samples["d"] = None
    with pytest.raises(ValueError, match="d "):
        develop.tables(dev, [*rows, SimpleNamespace(**vars(rows[0]) | {"sample_id": "d"})], fitted, record)


@cache
def planned(root):
    """样本全集与其中的问题。下面各例只换结算，样本是同一份，读一次即可。"""
    d = Dataset(root / "data/dataset")
    return develop.samples(d)[0], tuple(d.universe())


def first_test(root):
    m = Dataset(root / "data/dataset").manifest["manifest"]
    return develop.folds(develop.synthetic_experiment(develop.split(m["start_ns"] + 900 * SECOND, 14), 1).split)[0].test


def relabelled(root, out, w, change):
    """同一份样本，标签换成 change 改过的结算。"""
    shutil.copytree(root / "data", out / "data", ignore=shutil.ignore_patterns("labels"))
    rows = label_rows("synthetic", w.plan, w.contracts(), [x for r in w.results if (x := change(r))])
    write_settled(out / "data/labels", Dataset(out / "data/dataset").snapshot_id, rows, w.contracts())
    return out / "data"


@pytest.mark.parametrize("how", ["flip", "drop", "late", "value"])
def test_scoring_and_replay_must_use_the_same_settlement(done, tmp_path, monkeypatch, how):
    """BTC-153-01：请求与概率都不变，只有评分端的结算被改。一边按 YES 评分、另一边按 NO 结账的运行不得有任何输出。"""
    w, test = synthetic.world(**WORLD), first_test(done[0])
    one = next(r for r in w.results if r.result and test.start_ns < r.close_ns < test.end_ns)
    changed = {"flip": lambda: replace(one, result={"yes": "no", "no": "yes"}[one.result]), "drop": lambda: None, "late": lambda: replace(one, known_at_ns=test.end_ns + SECOND), "value": lambda: replace(one, value_e2=one.value_e2 + 1)}[how]()
    data = relabelled(done[0], tmp_path, w, lambda r: changed if r is one else r)
    universe, _ = planned(done[0])
    monkeypatch.setattr(develop, "samples", lambda d: (universe, {}))
    with pytest.raises(ValueError, match=f"{one.ticker}.*结算不一致"):
        develop.run(data, tmp_path / "out", world=w)
    assert not list((tmp_path / "out").rglob("*.json*")) and not (tmp_path / "out/scorer/predictions.parquet").exists()


def test_a_settlement_learned_after_the_replay_ends_is_reconciled_not_refused(done, tmp_path):
    """两边都说回放结束之后才可知：评分用得上，账本里则是未结持仓。这一差异逐份列明，不当作矛盾。"""
    w, test = synthetic.world(**WORLD), first_test(done[0])
    late = next(r for r in w.results if r.result and test.start_ns < r.close_ns < test.end_ns)
    w = replace(w, results=tuple(replace(r, known_at_ns=test.end_ns + SECOND) if r is late else r for r in w.results))
    rows = reconciled(done[0], tmp_path, w)
    status = {r["ticker"]: r["status"] for r in rows}
    assert status[late.ticker] == "settled_after_replay" and Counter(status.values()) == {"settled_in_replay": 7, "settled_after_replay": 1, "unsettled": 4}
    assert {r["result"] for r in rows if r["status"] == "unsettled"} == {None}


class Sealed(synthetic.OfficialResult):
    """未开放的记录：身份与时刻可看，结果、结算值与证据一碰即失败。"""

    def __getattribute__(self, name):
        if name in ("result", "value_e2", "evidence_id", "settled_ns"):
            raise AssertionError(f"开发端读取了未开放记录的 {name}")
        return super().__getattribute__(name)


def outside_tests(root, w):
    """不在任何一轮测试段内的合约：训练、验证、隔离与盲测。"""
    m = Dataset(root / "data/dataset").manifest["manifest"]
    tests = [f.test for f in develop.folds(develop.synthetic_experiment(develop.split(m["start_ns"] + 900 * SECOND, 14), 1).split)]
    return [r for r in w.results if not any(t.start_ns < r.close_ns <= t.end_ns for t in tests)]


@pytest.fixture(scope="module")
def again(done, tmp_path_factory):
    """同一份样本再跑一次，只改两处：测试段以外（含整个盲测段）的结算一碰即失败，运行的代码版本记作 B。"""
    w = synthetic.world(**WORLD)
    shut = {r.ticker for r in outside_tests(done[0], w)}
    assert len([r for r in w.results if r.ticker in shut and r.result and r.close_ns >= w.plan[-8].close_ns]) == 4  # 盲测两天各两份正常结算
    sealed = replace(w, results=tuple(Sealed(*vars(r).values()) if r.ticker in shut else r for r in w.results))
    out = tmp_path_factory.mktemp("again") / "out"
    with pytest.MonkeyPatch.context() as m:
        m.setattr(develop, "PARAMS", develop.PARAMS | {"paths": "20"})
        m.setattr(develop, "code_version", lambda: "B")
        m.setattr(desk, "PREDICTORS", desk.PREDICTORS[:1])  # 只重放会成交的那个预测者
        return out, develop.run(done[0] / "data", out, world=sealed)


def test_results_outside_the_test_segments_are_never_opened(done, again):
    """BTC-153-04：开发端照常完成，预测、对账、分母与逐日盈亏都与原来相同。区间随登记的尝试次数变，不在此比较。"""
    old, new = done[0] / "out/scorer", again[0] / "scorer"
    for name in ("predictions.parquet", "settlements.json"):
        assert (new / name).read_bytes() == (old / name).read_bytes()
    (a, x), (b, y) = ([json.loads((p / name).read_text()) for name in ("report.json", "execution.json")] for p in (new, old))
    assert all(a[k] == b[k] for k in ("universe", "withheld", "devset_digest"))
    assert [f["metrics"] for f in a["folds"]] == [f["metrics"] for f in b["folds"]]
    assert all(x[k] == y[k] for k in ("scope", "settlements", "settlements_sha256"))
    kept = lambda runs: [[r[k] for k in ("predictor", "fold", "scenario", "daily_net_e6", "open_positions", "issues", "samples")] for r in runs if r["predictor"] == "path_simulation"]  # noqa: E731
    assert kept(x["runs"]) == kept(y["runs"]) and len(x["runs"]) == 14


def reconciled(root, out, w, labels=None):
    """对账的逐份结果。labels 为评分端所用的环境，缺省与回放相同。"""
    universe, rows = planned(root)
    given = labels or w
    write_labels(out / "labels", label_rows("synthetic", given.plan, given.contracts(), given.results))
    with Registry(out / "r.sqlite", sealed=out / "sealed") as registry:
        e = develop.synthetic_experiment(develop.split(Dataset(root / "data/dataset").manifest["manifest"]["start_ns"] + 900 * SECOND, 14), 1)
        registry.register(e)
        vault = Vault(out / "labels", rows)
        return develop.settlements(freeze(registry, e.experiment_id, universe, vault), vault, universe, w)


def changed(w, one, **kw):
    return replace(w, results=tuple(replace(r, **kw) if r is one else r for r in w.results))


@pytest.mark.parametrize("bad", [{"evidence_id": None}, {"result": "maybe"}, {"value_e2": 1}, {"settled_ns": 0}])
def test_a_broken_sealed_result_cannot_change_the_reconciliation(done, tmp_path, bad):
    w = synthetic.world(**WORLD)
    one = next(r for r in reversed(w.results) if r.result)  # 第 14 天
    rows = reconciled(done[0], tmp_path, changed(w, one, **bad), labels=w)
    assert rows == json.loads((done[0] / "out/scorer/settlements.json").read_text())


@pytest.mark.parametrize(("edge", "offset", "status"), [
    ("replay_end", -1, "settled_in_replay"), ("replay_end", 0, "settled_after_replay"), ("replay_end", 1, "settled_after_replay"),
    ("blind_start", -1, "settled_after_replay"), ("blind_start", 0, "not_opened"), ("blind_start", 1, "not_opened"),
])  # fmt: skip
def test_what_may_be_opened_turns_exactly_at_the_cutoffs(done, tmp_path, edge, offset, status):
    """可知时刻在截止前 1 纳秒的照常核对，恰在截止及以后的不打开。打开与否都由时刻决定，所以能打开的矛盾仍须拒绝，不能打开的改了也无影响。"""
    w, test = synthetic.world(**WORLD), first_test(done[0])
    at = {"replay_end": test.end_ns, "blind_start": develop.split(w.plan[0].close_ns, 14)["blind_start_ns"]}[edge] + offset
    one = next(r for r in w.results if r.result and test.start_ns < r.close_ns < test.end_ns)
    w = changed(w, one, known_at_ns=at)
    (one,) = (r for r in w.results if r.ticker == one.ticker)
    same = reconciled(done[0], tmp_path / "same", w)
    assert {r["ticker"]: r["status"] for r in same}[one.ticker] == status
    bad = changed(w, one, value_e2=one.value_e2 + 1)
    if status == "not_opened":
        assert reconciled(done[0], tmp_path / "bad", bad, labels=w) == same
    else:
        with pytest.raises(ValueError, match=f"{one.ticker}.*结算不一致"):
            reconciled(done[0], tmp_path / "bad", bad, labels=w)


def test_replay_events_only_open_results_known_within_the_segment(done):
    w, test = synthetic.world(**WORLD), first_test(done[0])
    later = replace(w, results=tuple(r if r.known_at_ns is None or test.start_ns <= r.known_at_ns < test.end_ns else Sealed(*vars(r).values()) for r in w.results))
    assert desk.events(later, test.start_ns, test.end_ns) == desk.events(w, test.start_ns, test.end_ns)


def test_settlement_basis_is_kept_with_the_execution_report(done):
    root, _, x = done
    text = (root / "out/scorer/settlements.json").read_bytes()
    rows = json.loads(text)
    assert x["settlements_sha256"] == sha256(text) and {"ticker", "closed_at_ns", "result", "yes_value_e4", "settled_at_ns", "available_at_ns", "evidence_ids", "status", "fold"} <= rows[0].keys()
    assert x["settlements"] == dict(Counter(r["status"] for r in rows))
    for f in x["scope"]:
        assert f["planned"] == sum(f["excluded"].values()) + f["decidable"] and f["decidable"] == f["scorable"] + f["unsettled"] + sum(f["isolated"].values())
        assert {sum(r["samples"].values()) for r in x["runs"] if r["fold"] == f["fold"]} == {f["planned"]}


def test_parallel_build_from_the_command_line_gives_the_same_samples(tmp_path):
    """以 python -m 运行时，子进程须能找到打开输入的函数。"""
    for jobs in ("1", "2"):
        done = subprocess.run([sys.executable, "-m", "kqr.samples.btc15m", "build", "--out", str(tmp_path / jobs), "--quarters", "2", "--jobs", jobs], capture_output=True, text=True, timeout=120, env=os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)})
        assert done.returncode == 0, done.stderr[-500:]
    assert len({Dataset(tmp_path / j / "dataset").manifest["dataset_sha256"] for j in ("1", "2")}) == 1


def test_a_signal_the_replay_never_reached_is_an_error():
    with pytest.raises(ValueError, match="没有决策"):
        desk._funnel({0: (signal(0.5),)}, {}, [])


def test_runs_are_recorded_under_the_running_code_not_the_code_that_built_the_data(done, again):
    """BTC-153-03：甲版本构建样本，乙版本直接比较。登记、交付与报告都记乙，样本来源仍记甲。"""
    out, report = again
    own = out / "scorer"
    x, built = json.loads((own / "execution.json").read_text()), Dataset(done[0] / "data/dataset").manifest["manifest"]["commit"]
    assert built != "B" and {(r["code_commit"], r["dataset_commit"]) for r in (report, x)} == {("B", built)}
    with Registry(own / "registry.sqlite", sealed=own / "sealed") as registry:
        assert {r["code_commit"] for r in registry._bodies("finish")} == {"B"}
        (batch,) = registry._bodies("dev_finish")
    assert {json.loads(p.read_text())["code_commit"] for p in out.rglob("devset-manifest.json")} == {"B"}
    assert batch["report_sha256"] == sha256((own / "devset-report.json").read_bytes()) == report["devset_report_sha256"]  # 登记的是增补之前的原报告
    assert json.loads((own / "devset-report.json").read_text()).items() <= report.items()


def test_code_version_marks_uncommitted_changes(tmp_path):
    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a], check=True, capture_output=True, text=True).stdout.strip()  # noqa: E731
    assert develop.code_version(tmp_path) == "unknown"
    git("init", "-q")
    (tmp_path / "a.py").write_text("1")
    git("add", ".")
    git("commit", "-qm", "x")
    head = git("rev-parse", "HEAD")
    assert develop.code_version(tmp_path) == head
    (tmp_path / "a.py").write_text("2")
    edited = develop.code_version(tmp_path)
    (tmp_path / "b.py").write_text("new")
    added = develop.code_version(tmp_path)
    (tmp_path / "b.py").write_text("newer")
    assert len({head, edited, added, develop.code_version(tmp_path)}) == 4 and all(v.startswith(f"{head}+dirty.") for v in (edited, added))
