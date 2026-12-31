"""R1：时间滚动切分。训练标签在拟合时已知，同组不拆，盲测不泄露，未来标签不改变过去。"""

import dataclasses
import json
from collections import Counter
from pathlib import Path

import pytest

from kqr.models.interface import Label, MarketTerms, PredictionRequest, TrainingExample
from kqr.research.experiment import SplitPlan
from kqr.research.splits import assign, blind_groups, folds

H = 3_600 * 10**9
D = 24 * H


def plan(**kw):
    base = dict(start_ns=0, end_ns=40 * D, train_ns=10 * D, validation_ns=5 * D, test_ns=5 * D, step_ns=5 * D, embargo_ns=D, expanding=False, group_rule="station_day", blind_start_ns=42 * D, blind_end_ns=50 * D)
    return SplitPlan(**(base | kw))


def example(event, t, known, group=None, result="yes", tier="V1"):
    m = MarketTerms(event + "-A", "sha", "greater", "1", None, "degF", known, "def", "V1", -(10**18))
    label = Label(m.ticker, result, "e", tier, None if tier == "V3" else known, known if tier == "V3" else None)
    return TrainingExample(PredictionRequest("synthetic", "SYN", event, (m,), t, "f1", ()), (label,), group or event)


def days(n=50, **kw):
    """每天一组，三个决策时刻，次日 06 时才知道结果。"""
    return [example(f"E{d}", d * D + h * H, (d + 1) * D + 6 * H, **kw) for d in range(n) for h in (1, 8, 15)]


def events(rows):
    return {e.request.event_ticker for e in rows}


def test_windows_roll_forward_with_embargo_between_every_pair():
    got = folds(plan())
    assert [f.index for f in got] == [0, 1, 2, 3]
    f = got[1]
    assert (f.train.start_ns, f.train.end_ns) == (5 * D, 15 * D)
    assert (f.validation.start_ns, f.validation.end_ns) == (16 * D, 21 * D)
    assert (f.test.start_ns, f.test.end_ns) == (22 * D, 27 * D)
    assert got[-1].test.end_ns <= 40 * D
    assert all(a.test.end_ns == b.test.start_ns for a, b in zip(got, got[1:]))


def test_expanding_keeps_the_first_training_day():
    assert {f.train.start_ns for f in folds(plan(expanding=True))} == {0}


def test_training_labels_are_known_at_fit_time():
    """第 9 天的结果第 10 天 06 时才公布，拟合发生在第 10 天零点，所以不能用。"""
    first = assign(plan(), days())[0]
    assert events(first.train) == {f"E{d}" for d in range(9)}
    assert first.excluded["label_unknown_at_cutoff"] == 6  # 训练末与验证末各一天
    assert all(e.known_at_ns() <= first.fold.train.end_ns for e in first.train)
    assert all(e.known_at_ns() <= first.fold.validation.end_ns for e in first.validation)


def test_groups_never_cross_sets_and_nothing_disappears():
    rows = days() + [example(f"L{d}", d * D + 20 * H, (d + 1) * D + 9 * H, group=f"E{d}") for d in range(50)]
    seen = Counter()
    for a in assign(plan(), rows):
        sets = [{e.group_id for e in s} for s in (a.train, a.validation, a.test)]
        assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        assert len(a.train) + len(a.validation) + len(a.test) + sum(a.excluded.values()) == len(rows)
        seen.update(sets[2])
    assert set(seen.values()) == {1}, "测试段彼此不重叠"


def test_a_group_spanning_a_boundary_moves_whole():
    """同组最早的决策落在测试段，则整组进测试段，不会把较晚的决策漏掉。"""
    rows = [example("X", 22 * D - H, 24 * D, group="g"), example("X", 23 * D - H, 24 * D, group="g")]
    a = assign(plan(), rows)[0]
    assert len(a.test) == 2


def test_low_and_high_markets_of_one_station_day_share_the_latest_label():
    """高温已公布、低温未公布时，整组不得进入训练。"""
    rows = [example("H", 8 * D, 9 * D, group="g"), example("L", 8 * D, 10 * D + 1, group="g")]
    a = assign(plan(), rows)[0]
    assert a.train == () and a.excluded["label_unknown_at_cutoff"] == 2


def test_blind_samples_are_counted_but_never_returned():
    rows = days()
    for a in assign(plan(), rows):
        assert a.excluded["blind"] == 8 * 3
        assert not {f"E{d}" for d in range(42, 50)} & events(a.train + a.validation + a.test)
    assert blind_groups(plan(), rows) == frozenset(f"E{d}" for d in range(42, 50))


def test_test_samples_whose_outcome_reaches_the_blind_window_are_excluded():
    p = plan(end_ns=22 * D, blind_start_ns=23 * D, blind_end_ns=30 * D)
    rows = [example("X", 21 * D, 23 * D + 1)]
    a = assign(p, rows)[-1]
    assert a.test == () and a.excluded["reaches_blind"] == 1


def test_changing_future_labels_does_not_change_earlier_sets():
    rows = days()
    flipped = [dataclasses.replace(e, labels=(dataclasses.replace(e.labels[0], result="no"),)) if e.known_at_ns() > 10 * D else e for e in rows]
    a, b = assign(plan(), rows)[0], assign(plan(), flipped)[0]
    assert a.train == b.train
    assert [e.request for e in a.test] == [e.request for e in b.test]


def test_unproven_labels_need_exploratory_mode():
    rows = days(tier="V3")
    a = assign(plan(), rows)[0]
    assert (a.train, a.validation, a.test) == ((), (), ()) and a.excluded["unproven_label"] == len(rows)
    assert assign(plan(), rows, exploratory=True)[0].train


def test_one_event_cannot_belong_to_two_groups():
    rows = [example("X", D, 2 * D, group="g1"), example("X", D + H, 2 * D, group="g2")]
    with pytest.raises(ValueError, match="分组"):
        assign(plan(), rows)


def test_event_rule_rejects_groups_mixing_events():
    rows = [example("X", D, 2 * D, group="g"), example("Y", D, 2 * D, group="g")]
    with pytest.raises(ValueError, match="分组"):
        assign(plan(group_rule="event"), rows)


def test_registered_example_plan_yields_folds():
    path = Path(__file__).resolve().parents[1] / "research/examples/experiments.synthetic.json"
    for row in json.loads(path.read_text(encoding="utf-8"))["experiments"]:
        assert len(folds(SplitPlan(**row["split"]))) >= 1
