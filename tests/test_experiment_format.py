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
    row["criteria"].append(row["criteria"][0] | {"effect": "promote"})
    with pytest.raises(ValueError, match="晋级"):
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
