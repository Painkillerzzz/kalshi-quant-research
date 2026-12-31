"""登记库：先登记后运行，尝试只增不减，盲测只开一次且不返回数字。"""

import copy
import json
import sqlite3
from pathlib import Path

import pytest

from kqr.research.experiment import Experiment, Trial
from kqr.research.registry import BlindRefused, Registry
from kqr.research.splits import folds
from kqr.research.verdict import judge

EXAMPLE = Path(__file__).resolve().parents[1] / "research/examples/experiments.synthetic.json"
ROWS = json.loads(EXAMPLE.read_text(encoding="utf-8"))
PASSING = {
    "base": {"net_daily_mean_lower_e6": "10", "brier_minus_market_mid": "-0.01", "effective_blocks": "500"},
    "latency_x2": {"net_daily_mean_lower_e6": "5"},
    "visible_size_half": {"net_daily_mean_lower_e6": "5"},
    "worse_one_tick": {"net_daily_mean_lower_e6": "1"},
    "joint": {"worst_loss_e6": "100"},
}


def experiment(**kw):
    return Experiment.from_dict(copy.deepcopy(ROWS["experiments"][0]) | kw)


def trial(e, **kw):
    row = copy.deepcopy(ROWS["trials"][0]) | {"experiment_id": e.experiment_id} | kw
    return Trial.from_dict(row)


def started(e, **kw):
    return trial(e, status="started", ledger_digest=None, metrics=None, **kw)


@pytest.fixture
def reg(tmp_path):
    with Registry(tmp_path / "reg.sqlite", sealed=tmp_path / "sealed", clock=iter(range(1, 10_000)).__next__) as r:
        yield r


def run_tests(reg, e, **kw):
    for f in folds(e.split):
        n = reg.begin(started(e, fold=f.index, **kw))
        reg.finish(n, trial(e, fold=f.index, **kw))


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
    reg.finish(n, trial(e, seed=8, status="failed", ledger_digest=None, metrics=None, failure="中断"))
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
    assert judge(e, PASSING).outcome == "meets_criteria"
    worse = copy.deepcopy(PASSING)
    worse["base"]["brier_minus_market_mid"] = "0.01"
    assert judge(e, worse).outcome == "rejected"
    del worse["joint"]
    assert judge(e, worse).outcome == "rejected"
    missing = {k: v for k, v in PASSING.items() if k != "joint"}
    got = judge(e, missing)
    assert (got.outcome, got.missing) == ("insufficient_evidence", ("worst_loss_e6@joint",))


def test_failed_promotion_is_not_a_rejection_and_small_samples_are_insufficient():
    e = experiment()
    m = copy.deepcopy(PASSING)
    m["worse_one_tick"]["net_daily_mean_lower_e6"] = "-1"
    got = judge(e, m)
    assert (got.outcome, got.failed) == ("not_met", ("net_daily_mean_lower_e6@worse_one_tick",))
    m["base"]["effective_blocks"] = "3"
    assert judge(e, m).outcome == "insufficient_evidence"


def test_blind_requires_frozen_configuration_with_all_test_folds_done(reg):
    e = experiment()
    reg.register(e)
    with pytest.raises(BlindRefused, match="测试"):
        reg.blind(started(e, phase="blind", fold=None), lambda: PASSING)
    run_tests(reg, e)
    with pytest.raises(BlindRefused, match="测试"):
        reg.blind(started(e, phase="blind", fold=None, code_commit="1" * 40), lambda: PASSING)
    assert reg.blind(started(e, phase="blind", fold=None), lambda: PASSING).outcome == "meets_criteria"


def test_blind_reveals_only_the_verdict_and_seals_numbers(reg, tmp_path):
    e = experiment()
    reg.register(e)
    run_tests(reg, e)
    m = copy.deepcopy(PASSING)
    m["base"]["net_daily_mean_lower_e6"] = "-987654321"
    got = reg.blind(started(e, phase="blind", fold=None), lambda: m)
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

    def crash():
        raise RuntimeError("净值为 -987654321")

    with pytest.raises(BlindRefused) as err:
        reg.blind(started(e, phase="blind", fold=None), crash)
    assert "987654321" not in str(err.value) and err.value.__context__ is None
    with pytest.raises(BlindRefused, match="已使用"):
        reg.blind(started(e, phase="blind", fold=None), lambda: PASSING)


def test_a_revision_cannot_reopen_the_same_blind_window(reg):
    e = experiment()
    reg.register(e)
    run_tests(reg, e)
    reg.blind(started(e, phase="blind", fold=None), lambda: PASSING)
    r = experiment(title="修订版", supersedes=e.experiment_id)
    reg.register(r)
    run_tests(reg, r)
    with pytest.raises(BlindRefused, match="已使用"):
        reg.blind(started(r, phase="blind", fold=None), lambda: PASSING)


def test_other_families_reusing_the_window_are_counted(reg):
    for i, family in enumerate(("SYN-FAMILY", "OTHER")):
        e = experiment(family_id=family)
        reg.register(e)
        run_tests(reg, e)
        assert reg.blind(started(e, phase="blind", fold=None), lambda: PASSING).prior_blind_uses == i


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
    assert judge(Experiment.from_dict(row), PASSING).outcome == "not_rejected"
