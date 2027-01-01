"""实验登记格式：先登记后运行，标识由内容决定。"""

import copy
import json
from pathlib import Path

import pytest

from kqr.research.experiment import Experiment, Trial

EXAMPLE = Path(__file__).resolve().parents[1] / "research/examples/experiments.synthetic.json"


def rows():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def trading():
    return copy.deepcopy(rows()["experiments"][0])


def test_examples_round_trip_without_loss():
    for row in rows()["experiments"]:
        assert Experiment.from_dict(row).as_dict() == row
    for row in rows()["trials"]:
        assert Trial.from_dict(row).as_dict() == row


def test_identity_covers_every_registered_choice():
    base = Experiment.from_dict(trading()).experiment_id
    assert Experiment.from_dict(trading()).experiment_id == base
    for path, value in [
        (("hypothesis", "edge_source"), "别的来源"),
        (("split", "embargo_ns"), 1_800 * 10**9),
        (("criteria", 0, "threshold"), "0.5"),
        (("grid", 0, "values"), ["1"]),
        (("scope", "exclusions"), []),
    ]:
        row = trading()
        at = row
        for k in path[:-1]:
            at = at[k]
        at[path[-1]] = value
        assert Experiment.from_dict(row).experiment_id != base, path


def test_unknown_or_missing_fields_are_rejected():
    with pytest.raises(ValueError, match="surprise"):
        Experiment.from_dict(trading() | {"surprise": 1})
    row = trading()
    del row["hypothesis"]["counterparty"]
    with pytest.raises(ValueError, match="counterparty"):
        Experiment.from_dict(row)


def test_grid_size_is_the_number_of_configurations():
    e = Experiment.from_dict(trading())
    assert e.configurations == 6
    assert e.has_configuration({"lookback": "60", "min_edge_e4": "100"})
    assert not e.has_configuration({"lookback": "61", "min_edge_e4": "100"})
    assert not e.has_configuration({"lookback": "60"})


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda r: r["hypothesis"].update(edge_source=" "), "edge_source"),
        (lambda r: r["hypothesis"].update(predictions=[]), "predictions"),
        (lambda r: r.update(criteria=[c for c in r["criteria"] if c["effect"] != "reject"]), "否决"),
        (lambda r: r.update(criteria=[c for c in r["criteria"] if c["scenario"] != "latency_x2"]), "latency_x2"),
        (lambda r: r.update(criteria=[c for c in r["criteria"] if c["metric"] != "net_daily_mean_lower_e6"]), "net_daily_mean_lower_e6"),
        (lambda r: r.update(costs=None), "成本"),
        (lambda r: r.update(power=None), "样本量"),
        (lambda r: r["split"].update(blind_start_ns=r["split"]["end_ns"] - 1), "盲测"),
        (lambda r: r["split"].update(embargo_ns=0), "隔离"),
        (lambda r: r["split"].update(step_ns=r["split"]["test_ns"] - 1), "步长"),
        (lambda r: r["grid"].append(r["grid"][0]), "参数"),
        (lambda r: r["criteria"][0].update(threshold="nan"), "定点"),
        (lambda r: r["power"].update(alpha="1.5"), "概率"),
        (lambda r: r["resampling"].update(block_days=0), "重采样"),
        (lambda r: r["baselines"].remove("no_trade"), "no_trade"),
        (lambda r: r["baselines"].remove("market_mid"), "market_mid"),
    ],
)
def test_incomplete_registrations_are_rejected(change, message):
    row = trading()
    change(row)
    with pytest.raises(ValueError, match=message):
        Experiment.from_dict(row)


def test_forecast_only_experiment_needs_no_costs_but_cannot_promote():
    row = copy.deepcopy(rows()["experiments"][1])
    assert row["kind"] == "forecast" and Experiment.from_dict(row).costs is None
    row["criteria"].append(row["criteria"][0] | {"metric": "brier_minus_market_mid", "op": "lt", "effect": "promote"})
    with pytest.raises(ValueError, match="晋级"):
        Experiment.from_dict(row)


@pytest.mark.parametrize("change", [lambda c: c.pop(), lambda c: c[-1].update(threshold="0"), lambda c: c[-1].update(threshold="1.1"), lambda c: c[-1].update(scenario="joint")])
def test_a_relative_forecast_criterion_needs_a_coverage_threshold(change):
    """G5-EVAL-21：没有覆盖率门槛，放弃难题就没有代价。"""
    row = trading()
    assert row["criteria"][-1]["metric"] == "coverage"
    change(row["criteria"])
    with pytest.raises(ValueError, match="coverage"):
        Experiment.from_dict(row)


def test_completed_trading_trial_must_cite_the_ledger():
    row = copy.deepcopy(rows()["trials"][0])
    assert row["status"] == "completed"
    with pytest.raises(ValueError, match="账本"):
        Trial.from_dict(row | {"ledger_digest": None, "phase": "test"}).check(Experiment.from_dict(trading()))


def test_trial_must_use_a_registered_configuration():
    row = copy.deepcopy(rows()["trials"][0]) | {"params": {"lookback": "7", "min_edge_e4": "100"}}
    with pytest.raises(ValueError, match="参数"):
        Trial.from_dict(row).check(Experiment.from_dict(trading()))


def test_failed_trial_needs_a_reason():
    row = copy.deepcopy(rows()["trials"][1])
    assert row["status"] == "failed"
    with pytest.raises(ValueError, match="原因"):
        Trial.from_dict(row | {"failure": None})


LOWER = [("net_daily_mean_lower_e6", s) for s in ("base", "latency_x2", "visible_size_half", "worse_one_tick")]


@pytest.mark.parametrize("metric, scenario", [*LOWER, ("worst_loss_e6", "joint"), ("brier_minus_market_mid", "base")])
def test_reversing_any_required_criterion_is_rejected(metric, scenario):
    """G5-REG-01：方向写反会奖励亏损或超限。"""
    flip = {"gt": "lt", "ge": "le", "lt": "gt", "le": "ge"}
    row = trading()
    c = next(c for c in row["criteria"] if (c["metric"], c["scenario"]) == (metric, scenario))
    c["op"] = flip[c["op"]]
    with pytest.raises(ValueError, match="方向"):
        Experiment.from_dict(row)


@pytest.mark.parametrize("metric, scenario", LOWER)
def test_lower_bound_threshold_cannot_admit_a_loss(metric, scenario):
    row = trading()
    c = next(c for c in row["criteria"] if (c["metric"], c["scenario"]) == (metric, scenario))
    c["threshold"] = "-0.000001"
    with pytest.raises(ValueError, match="亏损"):
        Experiment.from_dict(row)
    c.update(threshold="0", op="ge")
    with pytest.raises(ValueError, match="亏损"):
        Experiment.from_dict(row)


@pytest.mark.parametrize("threshold", ["50000001", "-1"])
def test_stress_loss_threshold_must_stay_inside_the_budget(threshold):
    row = trading()
    next(c for c in row["criteria"] if c["metric"] == "worst_loss_e6")["threshold"] = threshold
    with pytest.raises(ValueError, match="损失预算"):
        Experiment.from_dict(row)


def test_repeated_or_conflicting_criteria_are_rejected():
    first = trading()["criteria"][0]
    for extra in (first, first | {"threshold": "5"}, first | {"effect": "reject", "op": "lt"}):
        row = trading()
        row["criteria"].append(extra)
        with pytest.raises(ValueError, match="重复"):
            Experiment.from_dict(row)


def test_metrics_without_a_known_direction_cannot_be_criteria():
    row = trading()
    row["criteria"].append({"metric": "mystery", "op": "gt", "threshold": "0", "effect": "promote", "scenario": "base"})
    with pytest.raises(ValueError, match="方向未知"):
        Experiment.from_dict(row)


def test_exploratory_work_cannot_be_promoted():
    row = trading()
    row["scope"]["exploratory"] = True
    with pytest.raises(ValueError, match="晋级"):
        Experiment.from_dict(row)
    row["criteria"] = [c for c in row["criteria"] if c["effect"] == "reject"]
    assert Experiment.from_dict(row).scope.exploratory


def test_exploratory_trial_cannot_enter_a_certified_experiment():
    row = copy.deepcopy(rows()["trials"][0]) | {"exploratory": True}
    with pytest.raises(ValueError, match="探索"):
        Trial.from_dict(row).check(Experiment.from_dict(trading()))


def test_a_started_trial_carries_no_result():
    row = copy.deepcopy(rows()["trials"][0]) | {"status": "started"}
    with pytest.raises(ValueError, match="还没有结果"):
        Trial.from_dict(row)
    Trial.from_dict(row | {"metrics": None, "ledger_digest": None, "evidence": None})
