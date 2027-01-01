"""非盲测开发集：盲测段不读、标签不外流、同样本比较、失败也登记。全部为合成数据，答案事先已知。

每天一个事件、两次决策，次日 06 时出结果；奇数日为 YES。
"""

import copy
import json
import math
import subprocess
import sys
import threading
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pytest

from kqr.data.types import Sample as Key
from kqr.data.types import UniverseRow
from kqr.models.interface import Abstention, Feature, Label, MarketTerms, ModelCard, Prediction, PredictionRequest, State
from kqr.research.devset import SCENARIO, Sample, archive, describe, freeze, handout
from kqr.research.experiment import Experiment, Trial
from kqr.research.registry import BlindRefused, Registry
from kqr.research.splits import Unit, allocate, assign

H = 3_600 * 10**9
D = 24 * H
ROW = json.loads((Path(__file__).resolve().parents[1] / "research/examples/experiments.synthetic.json").read_text(encoding="utf-8"))["experiments"][1]
SPLIT = {"start_ns": 0, "end_ns": 40 * D, "train_ns": 10 * D, "validation_ns": 5 * D, "test_ns": 5 * D, "step_ns": 5 * D, "embargo_ns": D, "expanding": True,
         "group_rule": "event", "blind_start_ns": 42 * D, "blind_end_ns": 50 * D}  # fmt: skip


def experiment(**kw):
    row = copy.deepcopy(ROW)
    row["scope"] |= {"series": ["SYN"]}
    row["split"] = dict(SPLIT)
    row["resampling"] |= {"day_offset_ns": 0, "block_days": 1, "resamples": 1000}
    row["baselines"] = ["no_trade", "half"]
    for k, v in kw.items():
        row[k] = row[k] | v if isinstance(v, dict) else v
    return Experiment.from_dict(row)


def sample(d, h, excluded=None, env="synthetic", value=1.0, tier="V1", exploratory=False):
    t, event = d * D + h * H, f"E{d}"
    m = MarketTerms(event + "-A", "sha", "greater", "1", None, "x", (d + 1) * D, "def", "V1", -(10**18))
    seen = {"available_at_ns": None, "assumed_at_ns": t - 1} if tier == "V3" else {"available_at_ns": t - 1}
    request = None if excluded else PredictionRequest(env, "SYN", event, (m,), t, "f1", (Feature("x", value, None, ("e",), tier=tier, **seen),), exploratory)
    return Sample(f"{event}@{h}", "SYN", event, event, t, (m.ticker,), request, excluded)


def world(n=50, skip=()):
    return [sample(d, h, "no_book" if (d, h) in skip else None) for d in range(n) for h in (1, 8)]


class Labels:
    """次日 06 时可知。记下问过哪些样本的时刻，又真正读了哪些样本、以什么为截止。versions 另给 日 → [(可知时刻, 结果)]，结果为空即撤回。"""

    def __init__(self, unsettled=(), result=lambda d: "yes" if d % 2 else "no", known=lambda d: (d + 1) * D + 6 * H, versions=None):
        self.unsettled, self.result, self.known, self.versions, self.asked, self.reads = unsettled, result, known, versions or {}, [], []

    def rows(self, i):
        d = int(i[1:].split("@")[0])
        return d, [] if d in self.unsettled else self.versions.get(d, [(self.known(d), self.result(d))])

    def known_at(self, ids, *, exploratory=False):
        self.asked += ids
        return {i: min((t for t, x in self.rows(i)[1] if x), default=None) for i in ids}

    def scorer(self, known_by_ns, *, exploratory=False):
        def ask(ids):
            self.reads += [(i, known_by_ns) for i in ids]
            seen = {i: (d, max((v for v in rows if v[0] <= known_by_ns), default=None)) for i in ids for d, rows in [self.rows(i)]}
            return {i: (Label(f"E{d}-A", v[1], "e", "V1", v[0]),) for i, (d, v) in seen.items() if v and v[1]}
        return ask

    @property
    def read(self):
        return {int(i[1:].split("@")[0]) for i, _ in self.reads}


class Given(Labels):
    """换掉取标签的回答，可知时刻照旧。"""

    def __init__(self, answer, **kw):
        super().__init__(**kw)
        self.answer = answer

    def scorer(self, known_by_ns, *, exploratory=False):
        return lambda ids: self.answer(ids)


def predict(request, p, fit=0):
    t = request.markets[0].ticker
    return Prediction.answer(request, card=ModelCard("m", "1", "raw", "f1", fit), states=(State("yes", p, (t,)), State("no", 1 - p), State("x", 0.0, abnormal=True)), intervals={t: (0.0, 1.0)}, interval_level=None, evidence_ids=())


def knowing(job, good=0.8):
    """已知答案：模型对实际结果总给 0.8，基准总给 0.5。"""
    model = {i: predict(r, good if int(r.event_ticker[1:]) % 2 else 1 - good) for i, r in job.questions.items()}
    return {"model": model, "half": {i: predict(r, 0.5) for i, r in job.questions.items()}}


@pytest.fixture
def reg(tmp_path):
    with Registry(tmp_path / "r.sqlite", sealed=tmp_path / "sealed") as r:
        yield r


def frozen(reg, samples=None, labels=None, e=None):
    e = e or experiment()
    reg.register(e)
    return freeze(reg, e.experiment_id, world() if samples is None else samples, labels or Labels())


def run(reg, dev, launch=knowing, **kw):
    return describe(reg, dev, launch, **({"params": {}, "seed": 1, "code_commit": "c" * 40} | kw))


# ---- 样本全集 ----


def test_samples_come_from_the_shared_universe():
    """主键、分组与市场名单取自共享数据入口的全集；有请求的照用，没有的留在分母里并写明原因。"""
    request = sample(3, 1).request
    row = UniverseRow(Key("synthetic", "toy", ("day", "3"), request.decision_time_ns, "toy/1"), "SYN", ("E3",), ("E3-A",), "G3", ("book",))
    made = Sample.from_universe(row, request, resample_day="2030-01-04")
    assert (made.sample_id, made.group_id, made.tickers, made.request, made.excluded, made.resample_day) == (row.sample.sample_id, "G3", ("E3-A",), request, None, "2030-01-04")
    assert Sample.from_universe(row, unanswerable="terms_missing").excluded == "terms_missing"
    unlisted = replace(row, event_tickers=(), tickers=(), excluded="not_listed", excluded_known_at_ns=0)
    assert (Sample.from_universe(unlisted).event_ticker, Sample.from_universe(unlisted).excluded, Sample.from_universe(unlisted).weight) == (None, "not_listed", 1)

    for bad, kw, match in (
        (row, {}, "恰有请求与无法作答"),  # 入选而没有请求，不能悄悄漏掉
        (row, {"request": request, "unanswerable": "x"}, "恰有请求与无法作答"),
        (replace(row, excluded="halted", excluded_known_at_ns=0), {"request": request}, "恰有请求与无法作答"),
        (replace(row, excluded="halted", excluded_known_at_ns=0), {"unanswerable": "other"}, "已有放弃原因"),
        (row, {"request": replace(request, environment="demo")}, "环境"),
        (row, {"request": sample(4, 1).request}, "不符"),
        (replace(row, event_tickers=("E3", "E4"), tickers=("E3-A", "E4-A"), ticker_events=("E3", "E4")), {"request": request}, "多个事件"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            Sample.from_universe(bad, **kw)


# ---- 切分 ----


def units(rows):
    return [Unit(f"{e.request.event_ticker}@{e.request.decision_time_ns}", e.group_id, e.request.decision_time_ns, e.known_at_ns()) for e in rows]


def test_allocating_by_key_agrees_with_splitting_labelled_examples():
    from test_splits import days, plan

    rows = days()
    for a, b in zip(allocate(plan(), units(rows)), assign(plan(), rows), strict=True):
        key = lambda e: f"{e.request.event_ticker}@{e.request.decision_time_ns}"  # noqa: E731
        assert [set(a.ids(s)) for s in ("train", "validation", "test")] == [{key(e) for e in getattr(b, s)} for s in ("train", "validation", "test")]
        assert len(a.sets) + len(a.excluded) == len(rows) and sorted(a.excluded.values()) == sorted(b.excluded.elements())


def test_whether_a_test_sample_has_settled_does_not_decide_its_place():
    from test_splits import plan

    rows = [Unit(f"s{d}", f"g{d}", d * D, None) for d in range(50)]
    first = allocate(plan(), rows)[0]
    assert first.ids("test") == tuple(f"s{d}" for d in range(17, 22)) and not first.ids("train")
    assert first.excluded["s1"] == "unproven_label" and first.excluded["s45"] == "blind"
    late = allocate(plan(), [Unit("a", "g", 18 * D, 43 * D), Unit("b", "g", 18 * D + 1, None)])[0]  # 组内另一项的结果已落入盲测段
    assert set(late.excluded.values()) == {"reaches_blind"}
    with pytest.raises(ValueError, match="重复"):
        allocate(plan(), [rows[0], rows[0]])


# ---- 盲测段 ----


def test_labels_are_never_requested_for_the_blind_period(reg):
    labels = Labels()
    dev = frozen(reg, labels=labels)
    assert max(int(i[1:].split("@")[0]) for i in labels.asked) == max(labels.read) == 39 and len(dev.samples) == 80
    assert dev.withheld == {"blind": 16, "outside_period": 4}


def test_a_group_whose_result_comes_in_the_blind_period_is_withheld(reg):
    """G5-EVAL-27：恰在盲测起点可知也算跨入，且只问过时刻，没有读过答案。"""
    labels = Labels(known=lambda d: 42 * D if d == 38 else (d + 1) * D + 6 * H)
    dev = frozen(reg, labels=labels)
    assert "E38@1" not in dev.samples and dev.withheld["blind"] == 18 and 38 not in labels.read
    just = Labels(known=lambda d: 42 * D - 1 if d == 38 else (d + 1) * D + 6 * H)
    assert "E38@1" in frozen(reg, labels=just).samples and 38 in just.read


OTHER = {"end_ns": 27 * D, "blind_start_ns": 30 * D, "blind_end_ns": 35 * D}


def test_another_experiments_blind_period_is_respected(reg):
    """另一研究族在同一系列上的盲测段落在本实验的滚动段内。第 29 天的结果在第 30 天才公布，只问时刻，不读答案。"""
    reg.register(experiment(family_id="OTHER", split=OTHER))
    labels = Labels()
    dev = frozen(reg, labels=labels)
    days = {int(i[1:].split("@")[0]) for i in labels.asked}
    assert not days & set(range(30, 35)) and 29 in days and not labels.read & set(range(29, 35))
    assert not {"E29@1", "E30@1"} & dev.samples.keys()
    assert all(t < 30 * D for i, t in labels.reads if int(i[1:].split("@")[0]) < 30)


def test_one_late_member_withholds_the_whole_group_unread(reg):
    """组内一项的结果跨入盲测段，其余各项的答案也不读。"""
    reg.register(experiment(family_id="OTHER", split=OTHER))
    samples = [replace(s, group_id=f"G{s.decision_time_ns // D // 2}") for s in world()]
    labels = Labels(known=lambda d: (d + 1) * D + 6 * H if d != 29 else 31 * D)
    dev = frozen(reg, samples, labels, experiment(split={"group_rule": "station_day"}))
    assert not {"E28@1", "E29@1"} & dev.samples.keys() and not labels.read & {28, 29} and "E27@1" in dev.samples


@pytest.mark.parametrize("late", ["yes", "no", None])
def test_a_revision_inside_the_blind_period_is_never_returned(reg, tmp_path, late):
    """先公布、后在盲测段内修订或撤回：用段前已知的那一版，修订成什么都不改变任何产物。"""
    reg.register(experiment(family_id="OTHER", split=OTHER))
    first = frozen(reg, labels=Labels(versions={20: [(21 * D, "yes")]}))
    revised = frozen(reg, labels=Labels(versions={20: [(21 * D, "yes"), (31 * D, late)]}))
    assert revised.digest == first.digest and revised._labels["E20@1"][0].available_at_ns == 21 * D


@pytest.mark.parametrize("bad", [(Label("X", "yes", "e", "V1", 31 * D),), (Label("E29-A", "no", "e", "V1", 31 * D),)])
def test_protected_answers_cannot_change_an_error(reg, bad):
    """来源里受保护的标签即使不合约定，也读不到，不报错。"""
    reg.register(experiment(family_id="OTHER", split=OTHER))
    plain = Labels()
    seen = lambda ids: {i: bad for i in ids if i.startswith("E29@")} | {i: (Label(f"{i.split('@')[0]}-A", "yes", "e", "V1", plain.known_at([i])[i]),) for i in ids if int(i[1:].split("@")[0]) < 5}  # noqa: E731

    class Mixed(Given):
        def scorer(self, known_by_ns, *, exploratory=False):
            return lambda ids: {i: x for i, x in seen(ids).items() if x == bad or x[0].available_at_ns <= known_by_ns}
    assert "E29@1" not in frozen(reg, labels=Mixed(None)).samples


def test_data_already_exported_cannot_become_a_blind_period(reg):
    frozen(reg)
    with pytest.raises(ValueError, match="已经看过"):
        reg.register(experiment(family_id="LATER", split={"end_ns": 27 * D, "blind_start_ns": 30 * D, "blind_end_ns": 35 * D}))
    reg.register(experiment(family_id="SAME", title="同一盲测段"))
    reg.register(experiment(family_id="ELSEWHERE", scope={"series": ["OTHER"]}, split={"end_ns": 27 * D, "blind_start_ns": 30 * D, "blind_end_ns": 35 * D}))


def test_a_blind_period_sealed_at_export_may_be_registered_again(reg):
    split = {"end_ns": 27 * D, "blind_start_ns": 30 * D, "blind_end_ns": 35 * D}
    reg.register(experiment(family_id="OTHER", split=split))
    frozen(reg)
    reg.register(experiment(family_id="THIRD", split=split))
    with pytest.raises(ValueError, match="已经看过"):
        reg.register(experiment(family_id="WIDER", split=split | {"blind_end_ns": 36 * D}))


EARLY = {"family_id": "EARLY", "split": {"end_ns": 27 * D, "blind_start_ns": 30 * D, "blind_end_ns": 35 * D}}


@pytest.mark.parametrize("prepare", [
    lambda b: None,  # 只登记了同一实验，从没开放过
    lambda b: b.register(experiment(**EARLY)),  # 另有一段盲测，从没开放过
    lambda b: (b.register(experiment(**EARLY)), frozen(b)),  # 开放过，但封存范围不同
    lambda b: frozen(b),  # 各自开放过，内容碰巧相同
], ids=["never_opened", "another_blind", "opened_with_another_blind", "opened_separately"])
def test_a_set_frozen_in_one_registry_cannot_run_in_another(reg, tmp_path, prepare):
    """G5-EVAL-30：否则会绕过另一库的盲测段，那个库也不知道哪些时段已经看过。"""
    dev = frozen(reg)
    with Registry(tmp_path / "b.sqlite", sealed=tmp_path / "b") as b:
        b.register(experiment())
        prepare(b)
        before = b.head()
        with pytest.raises(ValueError, match="登记库"):
            run(b, dev, lambda job: pytest.fail("不应启动"))
        assert b.head() == before and b.dev_runs(dev.experiment.experiment_id) == []


def test_the_same_registry_may_be_closed_and_reopened(tmp_path):
    path = {"path": tmp_path / "r.sqlite", "sealed": tmp_path / "sealed"}
    with Registry(**path) as r:
        r.register(experiment(**EARLY))
        dev = frozen(r)
        r.register(experiment(family_id="LATER", title="同一盲测段"))
    with Registry(**path) as r:
        assert run(r, dev)["status"] == "descriptive_only"
        assert run(r, frozen(r))["devset_digest"] == dev.digest


def test_descriptive_runs_do_not_open_the_blind(reg):
    dev = frozen(reg)
    run(reg, dev)
    protocol = reg._bodies("begin")[0]["protocol_digest"]
    trial = Trial(dev.experiment.experiment_id, {}, "blind", None, "base", 1, "c" * 40, "m", "started", protocol_digest=protocol)
    with pytest.raises(BlindRefused, match="最近一批测试"):
        reg.blind(trial, lambda terms: pytest.fail("不应读取盲测"))
    assert {b["scenario"] for b in reg._bodies("begin")} == {SCENARIO}


# ---- 交给拟合方的内容 ----


def test_the_launcher_sees_only_labels_known_at_the_cutoff(reg):
    jobs = []
    run(reg, frozen(reg), lambda job: jobs.append(job) or knowing(job))
    first = jobs[0]
    assert {e.request.event_ticker for e in first.training.values()} == {f"E{d}" for d in range(9)}
    assert all(e.known_at_ns() <= first.fold.fit_time_ns for e in first.training.values())
    assert all(e.known_at_ns() <= first.fold.validation.end_ns for e in first.validation.values())
    assert all(isinstance(q, PredictionRequest) for q in first.questions.values()) and not first.questions.keys() & (first.training.keys() | first.validation.keys())
    run(reg, frozen(reg), lambda job: jobs.append(job) or knowing(job), evaluate_on="validation")
    assert jobs[-1].validation == {}


def test_later_labels_and_samples_do_not_change_an_earlier_job(reg, tmp_path):
    """改掉第 20 天以后的结果与样本，第一轮的训练与问题逐项不变。"""
    jobs = []
    keep = lambda job: jobs.append(job) or knowing(job)  # noqa: E731
    run(reg, frozen(reg), keep)
    n = len(jobs)
    flipped = Labels(result=lambda d: ("no" if d % 2 else "yes") if d >= 22 else ("yes" if d % 2 else "no"))
    with Registry(tmp_path / "b.sqlite", sealed=tmp_path / "sb") as other:
        run(other, frozen(other, [s if s.decision_time_ns < 22 * D else sample(s.decision_time_ns // D, s.decision_time_ns % D // H, value=9.0) for s in world()], flipped), keep)
    assert jobs[0] == jobs[n] and jobs[-1] != jobs[n - 1]


def test_training_uses_the_version_known_at_the_cutoff(reg):
    """第 3 天的结果第 4 天公布、第 15 天更正：第 0 轮（第 10 天截止）用原版，第 1 轮（第 15 天截止）起用更正版，评分用更正版。"""
    dev = frozen(reg, labels=Labels(versions={3: [(4 * D + H, "yes"), (15 * D, "no")], 4: [(5 * D + H, "yes"), (9 * D, None)]}))
    assert [dev.training(k)["E3@1"].labels[0].result for k in range(3)] == ["yes", "no", "no"]
    assert dev._labels["E3@1"][0].result == "no"
    assert "E4@1" not in dev.training(0) and "E4@1" in dev.samples  # 截止前已撤回


def test_a_caller_cannot_choose_or_alter_the_allocation(reg):
    """G5-EVAL-26：切分已冻结，轮次只按序号指定，测试标签取不到。"""
    dev = frozen(reg)
    with pytest.raises(TypeError):
        dev.allocations[0].sets["E18@1"] = "train"
    forged = replace(dev.allocations[0], sets={"E18@1": "train"})
    for bad in (forged, True, -1, 99):
        with pytest.raises(ValueError, match="轮次"):
            dev.training(bad)
    with pytest.raises(ValueError, match="只供评分"):
        dev.training(0, "test")
    dev.allocations = (forged, *dev.allocations[1:])  # 连对象的属性也换掉，仍取不到
    assert "E18@1" not in dev.training(0)


# ---- 评分 ----


def test_known_scores_on_common_samples(reg):
    dev = frozen(reg, world(skip={(18, 1)}), Labels(unsettled={19}))
    r = run(reg, dev)
    a = len(dev.allocations)
    assert a == 4 and r["universe"]["market_decisions"] == 40
    assert r["universe"]["not_scorable"] == {"excluded:no_book": 1, "unsettled": 2}
    assert (r["universe"]["common_scored"], r["universe"]["groups"], r["universe"]["days"]) == (37, 19, 19)
    assert r["models"]["model"]["brier"]["mean"] == pytest.approx(0.04) and r["models"]["half"]["log_loss"]["mean"] == pytest.approx(math.log(2))
    assert r["models"]["model"]["coverage"] == 37 / 40
    diff = r["differences"]["model_minus_half"]
    assert diff["brier_diff"]["mean"] == pytest.approx(0.04 - 0.25) and diff["n"] == 37
    assert r["events"]["common_scored"] == 37 and r["events"]["models"]["model"]["brier"]["mean"] == pytest.approx(0.08)  # 单市场时为二元 Brier 的两倍
    assert r["events"]["differences"]["model_minus_half"]["log_loss"]["mean"] == pytest.approx(math.log(0.5 / 0.8))
    assert r["status"] == "descriptive_only" and json.loads(json.dumps(r, allow_nan=False)) == r
    assert not any("net" in k or "verdict" in k for k in r)


def test_abstaining_on_hard_cases_shows_in_coverage_and_drops_them_for_everyone(reg):
    def shy(job):
        out = knowing(job)
        return out | {"model": {i: Abstention.answer(job.questions[i], "unsure") if i.endswith("@8") else a for i, a in out["model"].items()}}
    r = run(reg, frozen(reg), shy)
    assert (r["models"]["model"]["coverage"], r["models"]["half"]["coverage"]) == (0.5, 1.0)
    assert r["models"]["model"]["skipped"] == {"abstained:unsure": 20}
    assert r["models"]["half"]["n"] == r["models"]["model"]["n"] == 20


def test_attempts_widen_the_interval_and_more_rivals_count_as_more_tests(reg):
    dev = frozen(reg)
    first = run(reg, dev)
    second = run(reg, dev, seed=2)
    assert (first["attempts"], second["attempts"]) == (1, 2)
    third = run(reg, dev, lambda job: knowing(job) | {"other": knowing(job, 0.6)["model"]})
    assert third["differences"]["model_minus_other"]["brier_diff"]["attempts"] == 2 * third["attempts"]


def test_too_few_days_give_no_interval(reg):
    r = run(reg, frozen(reg, [s for s in world() if s.decision_time_ns // D == 18]))
    assert "insufficient" in r["models"]["model"] and "brier" not in r["models"]["model"]
    nothing = run(reg, frozen(reg, labels=Labels(unsettled=range(50))))
    assert nothing["insufficient"] and nothing["universe"]["not_scorable"] == {"unsettled": 40} and nothing["models"] == {}


def test_overlapping_validation_windows_are_refused_before_anything_runs(reg):
    """G5-EVAL-28：验证 10 天、步长与测试各 5 天，逐轮可以完成，汇总却会重复计分。测试段不重叠，照常可用。"""
    dev = frozen(reg, e=experiment(split={"validation_ns": 10 * D}))
    with pytest.raises(ValueError, match="重复计分"):
        run(reg, dev, lambda job: pytest.fail("不应启动"), evaluate_on="validation")
    assert reg._bodies("begin") == [] and reg.dev_runs(dev.experiment.experiment_id) == []
    assert run(reg, dev)["universe"]["market_decisions"] == 2 * 5 * len(dev.allocations)
    assert run(reg, frozen(reg), evaluate_on="validation")["universe"]["market_decisions"] == 32  # 步长等于验证时长。四轮各五天，末日的结果在该段结束后才公布，不入验证段


def test_decisions_left_out_of_the_validation_set_stay_visible(reg):
    """G5-EVAL-31：四轮各五天、每天两次共 40 次，末日的结果在该段结束后才公布，不能交给拟合方。全部作答时条件覆盖率为 1，另报对计划数的覆盖率。"""
    def launch(job):
        late = (job.fold.validation.end_ns - 1) // D
        assert not any(f"E{late}@{h}" in {**job.training, **job.validation, **job.questions} for h in (1, 8))
        return knowing(job)
    r = run(reg, frozen(reg), launch, evaluate_on="validation")
    want = {"planned": 40, "not_admitted": {"label_unknown_at_cutoff": 8}, "market_decisions": 32, "common_scored": 32, "common_coverage": 1.0, "planned_coverage": 0.8}
    assert {k: r["universe"][k] for k in want} == want
    assert all((m["scored"], m["coverage"], m["planned_coverage"]) == (32, 1.0, 0.8) for m in r["models"].values())
    assert [(f["planned"], f["not_admitted"]) for f in r["folds"]] == [(10, {"label_unknown_at_cutoff": 2})] * 4
    test = run(reg, frozen(reg))["universe"]
    assert (test["planned"], test["not_admitted"], test["market_decisions"], test["planned_coverage"]) == (40, {}, 40, 1.0)


def test_every_reason_for_leaving_a_decision_out_is_counted(reg):
    """另一实验的盲测段落在评估段内，另有未结算与没有盘口的。各项之和恰为计划数。"""
    reg.register(experiment(**EARLY))
    dev = frozen(reg, world(skip={(18, 1)}), Labels(unsettled={12, 19}))
    for name in ("validation", "test"):
        u = run(reg, dev, evaluate_on=name)["universe"]
        assert u["planned"] == 40 == sum(u["not_admitted"].values()) + sum(u["not_scorable"].values()) + u["common_scored"]
        assert u["not_admitted"]["blind"] > 0
    assert u["not_scorable"] == {"excluded:no_book": 1, "unsettled": 2}


def test_every_batch_ends_with_a_report_or_a_recorded_failure(reg, monkeypatch):
    dev = frozen(reg)
    good = run(reg, dev)
    monkeypatch.setattr("kqr.research.devset._compare", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        run(reg, dev, seed=2)
    a, b = reg.dev_runs(dev.experiment.experiment_id)
    assert (a["status"], a["attempts"]) == ("completed", [f["attempt"] for f in good["folds"]]) and a["report_sha256"]
    assert (b["status"], len(b["attempts"]), b["report_sha256"]) == ("failed", 4, None) and "ZeroDivisionError" in b["failure"]
    reg.begin_dev(dev.experiment.experiment_id, "p", dev.opening)  # 中途被终止：没有结束记录
    assert reg.dev_runs(dev.experiment.experiment_id)[2]["status"] == "started"
    for batch, kw in ((a["batch"], {"failure": "x"}), (1, {"failure": "x"}), (b["batch"], {})):
        with pytest.raises(ValueError):
            reg.finish_dev(batch, [], **kw)


def test_what_each_side_scored_alone_is_reported(reg):
    """G5-EVAL-29：模型只答一半，基准全答。"""
    r = run(reg, frozen(reg), lambda job: shy_early(job) | {"other": knowing(job)["half"]})["differences"]
    want = {"only_model": 0, "only_baseline": 20, "both_scored": 20, "n": 20}
    assert all({k: r[f"model_minus_{n}"][k] for k in want} == want for n in ("half", "other"))


@pytest.mark.parametrize("change", [{"strata": {"vol": "high"}}, {"quality_flags": ("thin",)}])
def test_strata_and_flags_are_part_of_the_evidence(reg, change):
    dev = frozen(reg)
    run(reg, dev)
    run(reg, dev, lambda job: {n: {i: replace(a, **change) for i, a in rows.items()} for n, rows in knowing(job).items()})
    rows = [b["evidence"]["forecast:model"] for b in reg._bodies("finish")]
    assert rows[0] != rows[4]


def late(job):
    return knowing(job) | {"half": {i: predict(r, 0.5, fit=job.fold.fit_time_ns + 1) for i, r in job.questions.items()}}


def short(job):
    out = knowing(job)
    return out | {"half": dict(list(out["half"].items())[1:])}


def swapped(job):
    out, keys = knowing(job), list(job.questions)
    return out | {"model": out["model"] | {keys[0]: out["model"][keys[1]]}}


@pytest.mark.parametrize("launch, match", [
    (late, "训练截止之后"), (short, "漏答"), (swapped, "不是由这个请求"),
    (lambda job: {"model": knowing(job)["model"]}, "half"),
    (lambda job: knowing(job) | {"half": knowing(job)["half"] | {"E0@1": next(iter(knowing(job)["half"].values()))}}, "不在本轮"),
    (lambda job: 1 / 0, "division"),
])  # fmt: skip
def test_a_bad_run_is_a_recorded_failure(reg, launch, match):
    with pytest.raises((ValueError, ZeroDivisionError), match=match):
        run(reg, frozen(reg), launch)
    (row,) = reg._bodies("finish")
    assert row["status"] == "failed" and row["metrics"] is None


def shy_early(job):
    """一组首次决策放弃，不应把这一组挪到别的日子。"""
    out = knowing(job)
    return out | {"model": {i: Abstention.answer(job.questions[i], "unsure") if i.endswith("@1") else a for i, a in out["model"].items()}}


def paired(named):
    """每天两组，首次决策分处日界两侧：X 在 1 时，Y 在前一日 23 时。"""
    rows = []
    for s in world():
        d = s.decision_time_ns // D
        rows.append(replace(s, resample_day=str(date(2030, 1, 1) + timedelta(days=d)) if named else None))
        if d:
            twin = sample(d + 100, 1)
            t = s.decision_time_ns - 2 * H
            market = replace(twin.request.markets[0], close_time_ns=(d + 1) * D)
            rows.append(replace(rows[-1], sample_id=f"E{d + 100}@{s.sample_id[-1]}", event_ticker=twin.event_ticker, group_id=twin.event_ticker, decision_time_ns=t, tickers=(market.ticker,),
                                request=replace(twin.request, decision_time_ns=t, markets=(market,), features=())))  # fmt: skip
    return rows


class Twins(Labels):
    """编号加 100 的为同一天的另一城。"""

    def __init__(self):
        super().__init__(known=lambda d: (d % 100 + 1) * D + 6 * H)


def test_who_abstains_does_not_move_a_group_to_another_day(reg):
    samples = paired(False)
    full, shy = (run(reg, frozen(reg, samples, Twins()), f) for f in (knowing, shy_early))
    assert shy["universe"]["days"] == full["universe"]["days"] == full["models"]["model"]["brier"]["n"] == shy["models"]["model"]["brier"]["n"]


def test_a_named_day_keeps_both_cities_together(reg):
    one = run(reg, frozen(reg, paired(True), Twins()))
    # 测试段为第 17 至 36 日。X 城取到第 17 至 36 日，Y 城早两小时，取到第 18 至 37 日，合计 21 个不同的日，其中 19 日两城都有
    assert (one["universe"]["groups"], one["universe"]["days"], one["models"]["model"]["brier"]["n"]) == (40, 21, 21)
    samples = paired(True)
    for bad, match in ((replace(samples[0], resample_day=None), "全部"), (replace(samples[0], resample_day="2031-01-01"), "前后不一")):
        with pytest.raises(ValueError, match=match):
            frozen(reg, [bad, *samples[1:]], Twins())


def test_reported_days_follow_the_registered_day_boundary(reg):
    """日界偏移 2 时：1 时的决策属前一日，8 时不再另算一天。"""
    r = run(reg, frozen(reg, e=experiment(resampling={"day_offset_ns": 2 * H})))
    assert r["universe"]["days"] == r["models"]["model"]["brier"]["n"] == 20


# ---- 样本核对 ----


class Listed(Labels):
    def rows(self, i):
        return super().rows(i) if not i.endswith("@0") else (int(i[1:-2]), [])


def test_a_decision_before_listing_joins_its_group_without_an_event(reg):
    """同一份合约较早的决策尚未挂牌，较晚的已挂牌：同组，按事件分组也不冲突，未挂牌的留在分母。"""
    unlisted = [replace(sample(d, 0, "not_listed"), sample_id=f"E{d}@0", event_ticker=None, tickers=()) for d in range(50)]
    r = run(reg, frozen(reg, [*world(), *unlisted], Listed()))
    assert r["universe"]["not_scorable"] == {"excluded:not_listed": 20} and r["universe"]["groups"] == 20
    with pytest.raises(ValueError, match="与自己的请求不符"):
        replace(world()[0], event_ticker=None)


@pytest.mark.parametrize("change, match", [
    (lambda w: [*w, w[0]], "重复"),
    (lambda w: [*w, replace(w[0], sample_id="again")], "重复"),
    (lambda w: [], "证据不足"),
    (lambda w: [replace(w[0], group_id="G"), *w[1:]], "两个分组"),
    (lambda w: [replace(s, group_id="G") for s in w], "只能含一个事件"),
    (lambda w: [sample(0, 1, env="production")], "登记范围"),
    (lambda w: [sample(0, 1, tier="V3", exploratory=True)], "探索"),
])  # fmt: skip
def test_bad_samples_are_refused_before_any_label_is_read(reg, change, match):
    labels = Labels()
    with pytest.raises(ValueError, match=match):
        frozen(reg, change(world()), labels)
    assert labels.asked == []


def test_labels_must_match_and_come_after_the_decision(reg):
    with pytest.raises(ValueError, match="没有询问"):
        frozen(reg, labels=Given(lambda ids: {"E45@1": ()}))
    with pytest.raises(ValueError, match="一一对应"):
        frozen(reg, labels=Given(lambda ids: {ids[0]: (Label("X", "yes", "e", "V1", D * 2),)}))
    with pytest.raises(ValueError, match="决策时已知"):
        frozen(reg, labels=Labels(known=lambda d: d * D + 2 * H))
    with pytest.raises(ValueError, match="时间证据"):
        frozen(reg, labels=Given(lambda ids: {ids[0]: (Label("E0-A", "yes", "e", "V3", None, 2 * D),)}))
    with pytest.raises(ValueError, match="截止之后"):
        frozen(reg, labels=Given(lambda ids: {ids[0]: (Label(ids[0].split("@")[0] + "-A", "yes", "e", "V1", 99 * D),)}))
    silent = Labels()
    silent.known_at = lambda ids, exploratory: {}
    with pytest.raises(ValueError, match="逐个回答"):
        frozen(reg, labels=silent)


def test_a_trading_experiment_cannot_use_this_path(reg):
    trading = Experiment.from_dict(json.loads((Path(__file__).resolve().parents[1] / "research/examples/experiments.synthetic.json").read_text(encoding="utf-8"))["experiments"][0])
    reg.register(trading)
    with pytest.raises(ValueError, match="forecast"):
        freeze(reg, trading.experiment_id, world(), Labels())


# ---- 导出 ----


def content(path):
    return {p.name: p.read_text(encoding="utf-8") for p in path.iterdir()}


def jsonl(text):
    return [json.loads(x) for x in text.splitlines()]


def test_the_archive_is_reproducible_and_marked_for_the_scorer(reg, tmp_path):
    dev = frozen(reg, world(skip={(18, 1)}))
    a, b = (archive(dev, tmp_path / n, code_commit="c" * 40) for n in ("a", "b"))
    assert a == b and a["audience"] == "scorer_only" and a["counts"]["withheld"] == {"blind": 16, "outside_period": 4} and a["counts"]["excluded"] == {"no_book": 1}
    files = content(tmp_path / "a")
    assert files == content(tmp_path / "b")
    rows = {n: jsonl(t) for n, t in files.items() if n.endswith("jsonl")}
    assert all("result" not in json.dumps(r) for n in ("samples.jsonl", "folds.jsonl") for r in rows[n])
    fit = {f["fold"]: f["fit_time_ns"] for f in a["folds"]}
    assert all(x["available_at_ns"] <= fit[r["fold"]] for r in rows["labels-train.jsonl"] for x in r["labels"])
    assert not any(int(r["sample_id"][1:].split("@")[0]) >= 40 for r in rows["samples.jsonl"])
    assert len(rows["folds.jsonl"]) == len(dev.allocations) * len(dev.samples)
    with pytest.raises(ValueError, match="已存在"):
        archive(dev, tmp_path / "a", code_commit="c" * 40)


@pytest.mark.parametrize("evaluate_on", ["test", "validation"])
def test_a_handout_holds_no_answer_to_its_own_questions(reg, tmp_path, evaluate_on):
    """G5-EVAL-26：第 0 轮的测试样本到后几轮成为训练样本。第 0 轮的目录里没有它的答案，改掉答案也逐字节不变；后轮照常拿到。"""
    flipped = Labels(result=lambda d: "no" if d % 2 else "yes")
    devs = frozen(reg), None
    with Registry(tmp_path / "b.sqlite", sealed=tmp_path / "sb") as other:
        later = Labels(result=lambda d: flipped.result(d) if d >= (17 if evaluate_on == "test" else 11) else Labels().result(d))
        devs = devs[0], frozen(other, labels=later)
    made = [handout(d, 0, tmp_path / f"h{n}", code_commit="c", evaluate_on=evaluate_on) for n, d in enumerate(devs)]
    first = content(tmp_path / "h0")
    assert first == content(tmp_path / "h1") and made[0] == made[1] and made[0]["audience"] == "fitter"
    asked = {r["sample_id"] for r in jsonl(first["questions.jsonl"])}
    labelled = {r["sample_id"] for n in ("train.jsonl", "validation.jsonl") for r in jsonl(first[n])}
    assert asked == devs[0].questions(0, evaluate_on).keys() and not asked & labelled and "labels" not in first["questions.jsonl"]
    assert bool(first["validation.jsonl"]) == (evaluate_on == "test")
    handout(devs[0], 2, tmp_path / "late", code_commit="c", evaluate_on=evaluate_on)
    assert asked & {r["sample_id"] for r in jsonl(content(tmp_path / "late")["train.jsonl"])}
    job = devs[0].job(0, evaluate_on, params={}, seed=1)
    assert labelled == job.training.keys() | job.validation.keys() and asked == job.questions.keys()


def test_exports_are_not_nested(reg, tmp_path):
    dev = frozen(reg)
    archive(dev, tmp_path / "a", code_commit="c")
    with pytest.raises(ValueError, match="另一份导出"):
        handout(dev, 0, tmp_path / "a/fold-0", code_commit="c")


def test_the_shared_label_vault_plugs_in_directly(reg, tmp_path):
    """用共享数据入口的标签库，不经转换。第 3 天的结果在第 15 天更正。"""
    from kqr.data.hindsight import LabelRow
    from kqr.data.vault import Vault, write_labels

    universe, samples, rows = [], [], []
    for s in (sample(d, 1) for d in range(50)):
        d = s.decision_time_ns // D
        universe.append(UniverseRow(Key("synthetic", "toy", ("day", str(d)), s.decision_time_ns, "toy/1"), "SYN", (s.event_ticker,), s.tickers, s.group_id, ("book",)))
        samples.append(Sample.from_universe(universe[-1], s.request))
        for revision, result, at in [(0, "yes" if d % 2 else "no", (d + 1) * D + 6 * H), *([(1, "no", 15 * D)] if d == 3 else [])]:
            rows.append(LabelRow("synthetic", s.event_ticker, s.tickers[0], revision, "toy", result, 10_000 * (result == "yes"), None, None, ("e",), "V1", at))
    write_labels(tmp_path / "labels", rows, [])
    dev = frozen(reg, samples, Vault(tmp_path / "labels", universe))
    assert [dev.training(k)[samples[3].sample_id].labels[0].result for k in (0, 1)] == ["yes", "no"]
    assert run(reg, dev)["models"]["model"]["brier"]["mean"] == pytest.approx(0.04)


def test_input_order_does_not_matter(reg):
    assert frozen(reg).digest == frozen(reg, world()[::-1]).digest != frozen(reg, world(49)[1:]).digest


def test_real_data_is_not_written_into_a_repository(tmp_path):
    e = experiment(scope={"environment": "production"})
    with Registry(tmp_path / "r.sqlite", sealed=tmp_path / "sealed", anchor=tmp_path / "anchor.sqlite") as reg:
        dev = frozen(reg, [sample(d, 1, env="production") for d in range(40)], e=e)
    (tmp_path / ".git").mkdir()
    with pytest.raises(ValueError, match="Git"):
        archive(dev, tmp_path / "x", code_commit="c" * 40)
    with pytest.raises(ValueError, match="Git"):
        handout(dev, 0, tmp_path / "x", code_commit="c" * 40)
    assert not (tmp_path / "x").exists()


def test_the_demo_runs_end_to_end(tmp_path):
    script = Path(__file__).resolve().parents[1] / "tools/devset_demo.py"
    done = subprocess.run([sys.executable, str(script), "--out", str(tmp_path / "demo")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    report = json.loads((tmp_path / "demo/scorer/report.json").read_text(encoding="utf-8"))
    asked = jsonl((tmp_path / "demo/fit/fold-0/questions.jsonl").read_text(encoding="utf-8"))
    fold0 = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "demo/fit/fold-0").iterdir())
    assert "SYN-E42@1" in {r["sample_id"] for r in asked} and '"result-42"' not in fold0
    assert report["status"] == "descriptive_only" and report["differences"]["model_minus_train_rate"]["brier_diff"]["upper"] < 0


def test_the_attempts_and_the_head_of_a_report_are_of_one_moment(reg, tmp_path, monkeypatch):
    """G5-EVAL-177-03：算出次数之后、取末行之前，另一个连接又登记了同族的新配置。"""
    dev, counted, threads = frozen(reg), Registry.multiplicity, []
    grid = counted(reg, experiment().family_id)

    def rival(row):
        with Registry(tmp_path / "r.sqlite", sealed=tmp_path / "sealed") as other:
            for seed in range(100, 102 + grid):
                other.begin(Trial(**row | {"seed": seed}))

    def slow(self, family):
        n = counted(self, family)
        if not threads:
            threads.append(threading.Thread(target=rival, args=(self._bodies("begin")[-1],)))
            threads[0].start()
            threads[0].join(1)  # 与取末行在同一事务时，对方只能等，这里到时放行
        return n

    monkeypatch.setattr(Registry, "multiplicity", slow)
    report = run(reg, dev)
    threads[0].join()
    rows = [json.loads(b) for (b,) in reg._db.execute("SELECT body FROM log WHERE kind='begin' AND seq<=(SELECT seq FROM log WHERE chain=?)", (report["registry_head"],))]
    assert report["attempts"] == max(grid, len({(r["seed"], json.dumps(r["params"])) for r in rows}))
    assert reg.attempts(experiment().family_id) > grid  # 对方随后登记成功，没有丢
