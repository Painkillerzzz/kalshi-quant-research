"""基准自身的核对：期望值独立于被测代码，任何一处算错都必须被发现。"""

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench_pipeline as bench  # noqa: E402

from kqr.build import build  # noqa: E402


@pytest.fixture(scope="module")
def day(tmp_path_factory):
    root = tmp_path_factory.mktemp("bench") / "d"
    made = bench.generate(root, 12_000, 4096, check_every=1800, fault_every=300)
    return made, bench.observed(build(root, made["plan"]))


def test_g1_14_rebuild_matches_the_independent_ledger(day):
    made, actual = day
    assert bench.mismatches(made["expected"], actual) == []
    f = made["faults"]
    assert f["copies_quarantined"] > 0 and f["injected"][0] > f["judgeable"][0] > 0 and f["injected"][1] > f["judgeable"][1] > 0
    e = made["expected"]
    assert set(e["anomalies"]) >= {"", "SYN-OUT", "SYN-W03"} and set(e["batches"].values()) == {"usable", "incomplete"} and list(e["catalog"].values()).count(False) == 1
    assert e["trade_evidence"] > e["trades"] > 0 and e["trade_conflicts"] > 0 and all(sum(v[i] for v in e["rest"].values()) for i in range(3))


def _swap_markets(a):
    a["anomalies"]["SYN-W03"], a["anomalies"]["SYN-OUT"] = a["anomalies"]["SYN-OUT"], a["anomalies"]["SYN-W03"]


def _move_hour(a):
    hours = a["anomalies"]["SYN-W03"]
    hours["0"] = hours.pop(next(iter(hours)))


def _double(a):
    a["trades"] *= 2


@pytest.mark.parametrize("spoil", [
    _swap_markets, _move_hour, _double,
    lambda a: a.update(trades=0, trades_sha256=bench.digest([])),
    lambda a: a["valid"]["SYN-W00"][0].__setitem__(0, a["valid"]["SYN-W00"][0][0] + 1),
    lambda a: a["valid"].pop("SYN-B00-a"),
    lambda a: a["rest"]["SYN-W00"].reverse(),
    lambda a: a["catalog"].update({"SYNA-0": False}),
    lambda a: a["observations"]["KNYC"].__setitem__(1, 288),
])  # fmt: skip
def test_g1_14_any_wrong_output_is_noticed(day, spoil):
    made, actual = day
    actual = copy.deepcopy(actual)
    spoil(actual)
    assert bench.mismatches(made["expected"], actual)


def test_g1_30_out_of_order_stream_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "listings", lambda: iter([(9000, bench._text("/x", {}), []), (25, bench._text("/x", {}), [])]))
    with pytest.raises(AssertionError, match="时间倒退"):
        bench.generate(tmp_path / "d", 3000, 4096, check_every=1800)


def test_g1_29_boundary_check_notices_a_swapped_member(tmp_path):
    root = tmp_path / "d"
    bench.generate(root, 3000, 4096, check_every=1800)
    order = [f"sealed/{x}.jsonl" for x in bench.SegmentReader(root).segments]
    files = bench.boundary(root, dict.fromkeys(order[:200]))
    assert [k for k in files if k.startswith("sealed/")] == order[:200] and bench.mismatches({"f": files}, {"f": files}) == []
    swapped = {**{k: v for k, v in files.items() if k != order[5]}, order[300]: order[300][7:-6]}
    assert len(swapped) == len(files) and bench.mismatches({"f": bench.boundary(root, swapped)}, {"f": swapped})
