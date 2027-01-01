"""登记库：先登记后运行，尝试只增不减，盲测只开一次且不返回数字。"""

import copy
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from kqr.research.experiment import Experiment, Trial, evidence_names, required_scenarios
from kqr.research.registry import BlindRefused, Registry, Scored
from kqr.research.splits import folds
from kqr.research.stats import required_blocks
from kqr.research.verdict import Terms, judge

EXAMPLE = Path(__file__).resolve().parents[1] / "research/examples/experiments.synthetic.json"
ROWS = json.loads(EXAMPLE.read_text(encoding="utf-8"))
PASSING = {
    "base": {"net_daily_mean_lower_e6": "10", "brier_minus_market_mid": "-0.01", "coverage": "0.95", "coverage:shared": "95", "coverage:total": "100", "effective_blocks": "500"},
    "latency_x2": {"net_daily_mean_lower_e6": "5"},
    "visible_size_half": {"net_daily_mean_lower_e6": "5"},
    "worse_one_tick": {"net_daily_mean_lower_e6": "1"},
    "joint": {"worst_loss_e6": "100"},
}


def stamped(m, attempts=6):
    """评估器须写明区间按多少次尝试校正。"""
    return {k: v | {"attempts": str(attempts)} for k, v in m.items()}


PROOF = {n: "e" * 64 for n in evidence_names(Experiment.from_dict(ROWS["experiments"][0]), "base")}


def proven(m, attempts=6):
    return {k: Scored(v, PROOF) for k, v in stamped(m, attempts).items()}


def passing(terms):
    return proven(PASSING, terms.attempts)


def experiment(**kw):
    return Experiment.from_dict(copy.deepcopy(ROWS["experiments"][0]) | kw)


def trial(e, **kw):
    row = copy.deepcopy(ROWS["trials"][0]) | {"experiment_id": e.experiment_id} | kw
    return Trial.from_dict(row)


def started(e, **kw):
    return trial(e, status="started", ledger_digest=None, evidence=None, metrics=None, **kw)


@pytest.fixture
def reg(tmp_path):
    with Registry(tmp_path / "reg.sqlite", sealed=tmp_path / "sealed", clock=iter(range(1, 10_000)).__next__) as r:
        yield r


def run_tests(reg, e, skip=(), **kw):
    for f in folds(e.split):
        for s in required_scenarios(e):
            if (f.index, s) not in skip:
                n = reg.begin(started(e, fold=f.index, scenario=s, **kw))
                reg.finish(n, trial(e, fold=f.index, scenario=s, **kw))


def test_trials_require_prior_registration(reg):
    with pytest.raises(ValueError, match="登记"):
        reg.begin(started(experiment()))


def test_registering_twice_is_idempotent(reg):
    e = experiment()
    assert reg.register(e) == reg.register(e) == e.experiment_id
    assert reg.experiment(e.experiment_id) == e


def test_unfinished_and_failed_runs_count_as_attempts(reg):
    e = experiment()
    reg.register(e)
    reg.begin(started(e))
    n = reg.begin(started(e, seed=8))
    reg.finish(n, trial(e, seed=8, status="failed", ledger_digest=None, evidence=None, metrics=None, failure="中断"))
    assert reg.attempts("SYN-FAMILY") == 2


def test_folds_and_scenarios_of_one_configuration_are_one_attempt(reg):
    e = experiment()
    reg.register(e)
    for kw in ({"fold": 0}, {"fold": 1}, {"fold": 0, "scenario": "joint"}):
        reg.begin(started(e, **kw))
    assert reg.attempts("SYN-FAMILY") == 1
    reg.begin(started(e, code_commit="1" * 40))
    assert reg.attempts("SYN-FAMILY") == 2


def test_multiplicity_is_never_below_the_registered_grid_and_survives_revision(reg):
    e = experiment()
    reg.register(e)
    assert reg.multiplicity("SYN-FAMILY") == 6
    reg.register(experiment(title="修订版", supersedes=e.experiment_id))
    assert reg.multiplicity("SYN-FAMILY") == 12


def test_revision_must_stay_in_its_family(reg):
    e = experiment()
    reg.register(e)
    with pytest.raises(ValueError, match="族"):
        reg.register(experiment(family_id="OTHER", supersedes=e.experiment_id))
    with pytest.raises(ValueError, match="登记"):
        reg.register(experiment(supersedes="0" * 64))


def test_finish_must_match_what_was_started_and_only_once(reg):
    e = experiment()
    reg.register(e)
    n = reg.begin(started(e))
    with pytest.raises(ValueError, match="不符"):
        reg.finish(n, trial(e, seed=9))
    reg.finish(n, trial(e))
    with pytest.raises(ValueError, match="已结束"):
        reg.finish(n, trial(e))


def test_underpowered_registration_is_refused(reg):
    row = copy.deepcopy(ROWS["experiments"][0])
    row["power"]["required_blocks"] -= 1
    with pytest.raises(ValueError, match="样本量"):
        reg.register(Experiment.from_dict(row))


def test_rows_cannot_be_changed_or_removed(reg, tmp_path):
    e = experiment()
    reg.register(e)
    reg.begin(started(e))
    db = sqlite3.connect(tmp_path / "reg.sqlite")
    for sql in ("DELETE FROM log", "UPDATE log SET body='{}'"):
        with pytest.raises(sqlite3.DatabaseError):
            db.execute(sql)
    db.close()


def test_tampering_behind_the_triggers_is_detected(reg, tmp_path):
    e = experiment()
    reg.register(e)
    reg.begin(started(e))
    reg.verify()
    db = sqlite3.connect(tmp_path / "reg.sqlite")
    db.execute("DROP TRIGGER log_no_update")
    db.execute("UPDATE log SET body=replace(body, '\"seed\": 7', '\"seed\": 8')")
    db.commit()
    db.close()
    with pytest.raises(ValueError, match="摘要链"):
        reg.verify()


def test_verdict_orders_rejection_before_missing_evidence():
    e = experiment()
    assert judge(e, stamped(PASSING), attempts=6).outcome == "meets_criteria"
    worse = copy.deepcopy(PASSING)
    worse["base"]["brier_minus_market_mid"] = "0.01"
    assert judge(e, stamped(worse), attempts=6).outcome == "rejected"
    del worse["joint"]
    assert judge(e, stamped(worse), attempts=6).outcome == "rejected"
    missing = {k: v for k, v in PASSING.items() if k != "joint"}
    got = judge(e, stamped(missing), attempts=6)
    assert (got.outcome, got.missing) == ("insufficient_evidence", ("worst_loss_e6@joint",))


def test_failed_promotion_is_not_a_rejection_and_small_samples_are_insufficient():
    e = experiment()
    m = copy.deepcopy(PASSING)
    m["worse_one_tick"]["net_daily_mean_lower_e6"] = "-1"
    got = judge(e, stamped(m), attempts=6)
    assert (got.outcome, got.failed) == ("not_met", ("net_daily_mean_lower_e6@worse_one_tick",))
    m["base"]["effective_blocks"] = "3"
    assert judge(e, stamped(m), attempts=6).outcome == "insufficient_evidence"


def test_blind_requires_frozen_configuration_with_all_test_folds_done(reg):
    e = experiment()
    reg.register(e)
    with pytest.raises(BlindRefused, match="测试"):
        reg.blind(started(e, phase="blind", fold=None), passing)
    run_tests(reg, e)
    with pytest.raises(BlindRefused, match="测试"):
        reg.blind(started(e, phase="blind", fold=None, code_commit="1" * 40), passing)
    assert reg.blind(started(e, phase="blind", fold=None), passing).outcome == "meets_criteria"


def test_blind_reveals_only_the_verdict_and_seals_numbers(reg, tmp_path):
    e = experiment()
    reg.register(e)
    run_tests(reg, e)
    m = copy.deepcopy(PASSING)
    m["base"]["net_daily_mean_lower_e6"] = "-987654321"
    got = reg.blind(started(e, phase="blind", fold=None), lambda terms: proven(m, terms.attempts))
    assert got.outcome == "not_met" and "987654321" not in repr(got)
    files = list((tmp_path / "sealed").iterdir())
    assert len(files) == 1 and "987654321" in files[0].read_text()
    assert files[0].stat().st_mode & 0o077 == 0
    db = sqlite3.connect(tmp_path / "reg.sqlite")
    assert not [r for r in db.execute("SELECT body FROM log") if "987654321" in r[0]]
    db.close()
    reg.verify()


def test_blind_is_spent_even_when_evaluation_crashes(reg):
    e = experiment()
    reg.register(e)
    run_tests(reg, e)

    def crash(terms):
        raise RuntimeError("净值为 -987654321")

    with pytest.raises(BlindRefused) as err:
        reg.blind(started(e, phase="blind", fold=None), crash)
    assert "987654321" not in str(err.value) and err.value.__context__ is None
    with pytest.raises(BlindRefused, match="已使用"):
        reg.blind(started(e, phase="blind", fold=None), passing)


def test_a_revision_cannot_reopen_the_same_blind_window(reg):
    e = experiment()
    reg.register(e)
    run_tests(reg, e)
    reg.blind(started(e, phase="blind", fold=None), passing)
    r = experiment(title="修订版", supersedes=e.experiment_id)
    reg.register(r)
    run_tests(reg, r)
    with pytest.raises(BlindRefused, match="已使用"):
        reg.blind(started(r, phase="blind", fold=None), passing)


def test_other_families_reusing_the_window_are_counted(reg):
    for i, family in enumerate(("SYN-FAMILY", "OTHER")):
        e = experiment(family_id=family)
        reg.register(e)
        run_tests(reg, e)
        assert reg.blind(started(e, phase="blind", fold=None), passing).prior_blind_uses == i


def test_blind_trials_cannot_bypass_the_seal(reg):
    e = experiment()
    reg.register(e)
    with pytest.raises(BlindRefused):
        reg.begin(started(e, phase="blind", fold=None))


def test_state_survives_reopening(tmp_path):
    e = experiment()
    with Registry(tmp_path / "r.sqlite", sealed=tmp_path / "s") as r:
        r.register(e)
        r.begin(started(e))
    with Registry(tmp_path / "r.sqlite", sealed=tmp_path / "s") as r:
        r.verify()
        assert r.attempts("SYN-FAMILY") == 1


def test_exploratory_result_never_meets_criteria():
    row = copy.deepcopy(ROWS["experiments"][0])
    row["scope"]["exploratory"] = True
    row["criteria"] = [c for c in row["criteria"] if c["effect"] == "reject"]
    assert judge(Experiment.from_dict(row), stamped(PASSING), attempts=6).outcome == "not_rejected"


def single(**power):
    row = copy.deepcopy(ROWS["experiments"][0])
    row["grid"] = []
    row["power"].update({"required_blocks": 99} | power)
    return Experiment.from_dict(row)


def with_blocks(n):
    m = copy.deepcopy(PASSING)
    m["base"]["effective_blocks"] = str(n)
    return lambda terms: proven(m, terms.attempts)


def test_repeated_seeds_raise_the_blocks_needed_at_the_blind_opening(reg):
    """G5-REG-02：单配置登记时 99 块刚好够；换种子再试一次后不够，结论为证据不足。"""
    e = single()
    reg.register(e)
    run_tests(reg, e, params={})
    run_tests(reg, e, params={}, seed=8)
    got = reg.blind(started(e, params={}, phase="blind", fold=None), with_blocks(99))
    assert (got.outcome, got.missing) == ("insufficient_evidence", ("effective_blocks@base",))
    assert (got.attempts, got.required_blocks) == (2, required_blocks(1e6, 4e6, alpha=0.05, power=0.8, attempts=2))


def test_the_same_sample_suffices_when_only_one_attempt_was_made(reg):
    e = single()
    reg.register(e)
    run_tests(reg, e, params={})
    assert reg.blind(started(e, params={}, phase="blind", fold=None), with_blocks(99)).outcome == "meets_criteria"


def test_a_same_family_revision_also_raises_the_requirement(reg):
    e = single()
    reg.register(e)
    reg.register(experiment(title="修订版", supersedes=e.experiment_id))
    run_tests(reg, e, params={})
    got = reg.blind(started(e, params={}, phase="blind", fold=None), with_blocks(99))
    assert (got.outcome, got.attempts) == ("insufficient_evidence", 7)


def test_bounds_corrected_for_fewer_attempts_are_not_evidence():
    got = judge(experiment(), stamped(PASSING, 5), attempts=6)
    assert got.outcome == "insufficient_evidence" and "net_daily_mean_lower_e6@base" in got.missing
    assert judge(experiment(), PASSING, attempts=6).outcome == "insufficient_evidence"


def test_terms_are_fixed_in_the_log_before_the_evaluator_runs(reg, tmp_path):
    e = single()
    reg.register(e)
    run_tests(reg, e, params={})

    def evaluate(terms):
        db = sqlite3.connect(tmp_path / "reg.sqlite")
        body = json.loads(db.execute("SELECT body FROM log WHERE kind='blind_open'").fetchone()[0])
        db.close()
        assert body["terms"] == {"attempts": 1, "required_blocks": 99}
        reg.begin(started(e, params={}, seed=99))  # 开封之后的新尝试不改变已固定的条件
        return with_blocks(99)(terms)

    assert reg.blind(started(e, params={}, phase="blind", fold=None), evaluate).outcome == "meets_criteria"


def test_the_blind_needs_the_tests_of_its_own_protocol(reg):
    """G5-EVAL-18：甲口径的测试不能替乙口径开封，两套口径算两次尝试；被拒不消耗机会。"""
    a, b = "a" * 64, "b" * 64
    e = experiment()
    reg.register(e)
    run_tests(reg, e, protocol_digest=a)
    assert reg.attempts(e.family_id) == 1
    with pytest.raises(BlindRefused, match="口径"):
        reg.blind(started(e, phase="blind", fold=None, protocol_digest=b), passing)
    assert reg._bodies("blind_open") == []
    run_tests(reg, e, protocol_digest=b)
    assert reg.attempts(e.family_id) == 2
    assert reg.blind(started(e, phase="blind", fold=None, protocol_digest=b), passing).outcome == "meets_criteria"
    with pytest.raises(BlindRefused, match="已使用"):
        reg.blind(started(e, phase="blind", fold=None, protocol_digest=a), passing)


@pytest.mark.parametrize("scenario", required_scenarios(Experiment.from_dict(ROWS["experiments"][0])))
def test_a_failed_required_scenario_blocks_the_blind(reg, scenario):
    e = experiment()
    reg.register(e)
    run_tests(reg, e, skip={(1, scenario)})
    n = reg.begin(started(e, fold=1, scenario=scenario))
    reg.finish(n, trial(e, fold=1, scenario=scenario, status="failed", ledger_digest=None, evidence=None, metrics=None, failure="中断"))
    with pytest.raises(BlindRefused, match=f"第 1 轮 {scenario}"):
        reg.blind(started(e, phase="blind", fold=None), passing)
    assert reg._bodies("blind_open") == []


def begin_unit(reg, e, fold=1, scenario="joint", status="completed"):
    n = reg.begin(started(e, fold=fold, scenario=scenario))
    if status == "completed":
        reg.finish(n, trial(e, fold=fold, scenario=scenario))
    elif status == "failed":
        reg.finish(n, trial(e, fold=fold, scenario=scenario, status="failed", ledger_digest=None, evidence=None, metrics=None, failure="中断"))


@pytest.mark.parametrize("fold, scenario", [(0, "base"), (0, "latency_x2"), (1, "joint")])
@pytest.mark.parametrize("status", ["failed", "started", "completed"])
def test_an_earlier_full_pass_does_not_cover_a_later_partial_one(reg, fold, scenario, status):
    """G5-EVAL-20：整批完成后又重跑一个单元，无论失败、未结束还是完成，都不能与旧的一批拼接；整批重跑后才可开封。"""
    e = experiment()
    reg.register(e)
    run_tests(reg, e)
    begin_unit(reg, e, fold, scenario, status)
    with pytest.raises(BlindRefused, match="未使用"):
        reg.blind(started(e, phase="blind", fold=None), passing)
    assert reg._bodies("blind_open") == []
    run_tests(reg, e)
    assert reg.blind(started(e, phase="blind", fold=None), passing).outcome == "meets_criteria"
    tests, units = reg._bodies("blind_open")[0]["tests"], len(folds(e.split)) * len(required_scenarios(e))
    assert tests == [seq for seq, _ in reg._numbered("begin")][-units:]  # 开封记录写明依据的是哪一批


def test_a_leading_partial_pass_cannot_be_joined_to_the_old_tail(reg):
    e = experiment()
    reg.register(e)
    run_tests(reg, e)
    for s in required_scenarios(e)[:3]:
        begin_unit(reg, e, 0, s)
    with pytest.raises(BlindRefused, match="第 0 轮 worse_one_tick"):
        reg.blind(started(e, phase="blind", fold=None), passing)


def test_diagnostic_scenarios_do_not_break_a_batch(reg):
    e = experiment()
    reg.register(e)
    run_tests(reg, e)
    begin_unit(reg, e, 1, "fee=2", "failed")
    assert reg.blind(started(e, phase="blind", fold=None), passing).outcome == "meets_criteria"


@pytest.mark.parametrize("bad", [None, "", "variant-a", "A" * 64])
def test_a_trading_attempt_states_its_protocol(reg, bad):
    e = experiment()
    reg.register(e)
    with pytest.raises(ValueError, match="口径"):
        reg.begin(started(e, protocol_digest=bad))


@pytest.mark.parametrize("bad", ["x", "E" * 64, "e" * 63, " " + "e" * 64])
def test_evidence_must_look_like_a_digest(reg, bad):
    e = experiment()
    reg.register(e)
    run_tests(reg, e)
    got = reg.blind(started(e, phase="blind", fold=None), lambda terms: {k: Scored(v.metrics, PROOF | {"trace_sha256": bad}) for k, v in passing(terms).items()})
    assert got.outcome == "insufficient_evidence" and "trace_sha256@base" in got.missing


def test_the_seal_tells_apart_equal_scores_from_different_evidence(tmp_path):
    """G5-EVAL-16：指标相同、证据不同，封存摘要也不同；对外的结论相同，不含证据。"""
    seals = []
    for i, trace in enumerate(("a" * 64, "b" * 64)):
        with Registry(tmp_path / f"{i}.sqlite", sealed=tmp_path / f"s{i}") as r:
            e = experiment()
            r.register(e)
            run_tests(r, e)
            got = r.blind(started(e, phase="blind", fold=None), lambda terms: {k: Scored(v.metrics, PROOF | {"trace_sha256": trace}) for k, v in passing(terms).items()})
            assert got.outcome == "meets_criteria" and trace not in repr(got)
            seals.append(r._bodies("blind_close")[0]["sealed_sha256"])
            assert trace in next((tmp_path / f"s{i}").iterdir()).read_text()
    assert len(set(seals)) == 2


@pytest.mark.parametrize("name", PROOF)
def test_missing_blind_evidence_cannot_be_promoted(reg, name):
    e = experiment()
    reg.register(e)
    run_tests(reg, e)
    got = reg.blind(started(e, phase="blind", fold=None), lambda terms: {k: Scored(v.metrics, {n: x for n, x in PROOF.items() if n != name}) for k, v in passing(terms).items()})
    assert got.outcome == "insufficient_evidence" and f"{name}@base" in got.missing
    with pytest.raises(BlindRefused, match="已使用"):
        reg.blind(started(e, phase="blind", fold=None), passing)


def test_missing_evidence_does_not_shield_a_rejection(reg):
    e = experiment()
    reg.register(e)
    run_tests(reg, e)
    m = copy.deepcopy(PASSING)
    m["base"]["brier_minus_market_mid"] = "0.1"
    got = reg.blind(started(e, phase="blind", fold=None), lambda terms: {k: Scored(v, {}) for k, v in stamped(m, terms.attempts).items()})
    assert got.outcome == "rejected"


def test_a_window_too_short_for_the_requirement_is_not_wasted(reg):
    """盲测段天数少于所需块数时开封必然证据不足，因此拒绝开封且不消耗机会。"""
    row = copy.deepcopy(ROWS["experiments"][0])
    row["split"]["blind_end_ns"] = row["split"]["blind_start_ns"] + 100 * 86_400 * 10**9
    e = Experiment.from_dict(row)
    reg.register(e)
    run_tests(reg, e)
    for _ in range(2):
        with pytest.raises(BlindRefused, match="天"):
            reg.blind(started(e, phase="blind", fold=None), passing)


def test_concurrent_openings_call_the_evaluator_once(tmp_path):
    e = experiment()
    with Registry(tmp_path / "r.sqlite", sealed=tmp_path / "s") as r:
        r.register(e)
        run_tests(r, e)
    calls, results, gate = [], [], threading.Barrier(4)

    def evaluate(terms):
        calls.append(1)
        time.sleep(0.05)
        return passing(terms)

    def work():
        with Registry(tmp_path / "r.sqlite", sealed=tmp_path / "s") as r:
            gate.wait()
            try:
                results.append(r.blind(started(e, phase="blind", fold=None), evaluate).outcome)
            except BlindRefused as err:
                results.append(str(err))

    threads = [threading.Thread(target=work) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(calls) == 1 and results.count("meets_criteria") == 1
    assert sum("已使用" in r for r in results) == 3


KILLED = """
import json, os, sys
from pathlib import Path
from kqr.research.experiment import Trial
from kqr.research.registry import Registry
d = Path(sys.argv[1])
with Registry(d / "r.sqlite", sealed=d / "s") as r:
    r.blind(Trial.from_dict(json.loads(sys.argv[2])), lambda terms: os._exit(9))
"""


def test_a_process_killed_after_opening_leaves_the_window_spent_and_its_terms_readable(tmp_path):
    """开封已提交、评估未完成时进程被杀：重开后不再调用评估器，当时固定的条件仍可读出。"""
    e = experiment()
    with Registry(tmp_path / "r.sqlite", sealed=tmp_path / "s") as r:
        r.register(e)
        run_tests(r, e)
    trial_row = json.dumps(started(e, phase="blind", fold=None).as_dict())
    src = Path(__file__).resolve().parents[1] / "src"
    done = subprocess.run([sys.executable, "-c", KILLED, str(tmp_path), trial_row], env=os.environ | {"PYTHONPATH": str(src)})
    assert done.returncode == 9
    with Registry(tmp_path / "r.sqlite", sealed=tmp_path / "s") as r:
        r.verify()
        r.begin(started(e, seed=99))
        calls = []
        with pytest.raises(BlindRefused, match="已使用"):
            r.blind(started(e, phase="blind", fold=None), calls.append)
        assert calls == []
        (left,) = r.interrupted_blinds()
        assert left == (started(e, phase="blind", fold=None), Terms(6, 168))


def test_finished_blinds_are_not_reported_as_interrupted(reg):
    e = experiment()
    reg.register(e)
    run_tests(reg, e)
    reg.blind(started(e, phase="blind", fold=None), passing)
    assert reg.interrupted_blinds() == ()
