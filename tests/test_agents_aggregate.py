"""聚合器：最高票、平均概率、法定人数、平票、权重。数值均为手算。"""

from itertools import permutations

import pytest

from agents_synthetic import BUCKETS, T0, S, member, says, task
from kqr.agents.aggregate import Rule, Weights, pool, tally
from kqr.agents.types import Statement
from kqr.models.interface import Abstention, Prediction

ABC = tuple(member(x) for x in "abc")
VOTE, MEAN = Rule("max_voting"), Rule("mean_probability")


def votes(values, rule=VOTE, **kw):
    t = task(**kw)
    return tally(rule, t, tuple(member(x) for x in "abcd"[: len(values)]), [v if not isinstance(v, (int, float, str, dict)) else says(x, v) for x, v in zip("abcd", values)])


def test_vote_and_mean_disagree_and_are_reported_separately():
    """0.51、0.52、0.02：方向票 2 比 1 支持正类，平均概率只有 0.35。"""
    v = votes([0.51, 0.52, 0.02])
    assert (v.winner, dict(v.votes), v.valid, v.planned) == ("yes", {"yes": 2, "no": 1}, 3, 3)
    assert v.disagreement == pytest.approx(1 / 3)
    p = pool(MEAN, task(), ABC, [says("a", 0.51), says("b", 0.52), says("c", 0.02)])
    assert isinstance(p.answer, Prediction) and p.answer.p_yes("E-A") == pytest.approx(0.35)
    assert p.answer.intervals["E-A"] == (0.02, 0.52) and p.answer.interval_level is None
    assert not hasattr(v, "answer")  # 票数不能当概率送去评分


def test_one_missing_member_still_decides_but_is_marked_partial():
    v = votes([0.6, 0.7, says("c", None, "late")])
    assert (v.winner, v.valid, v.partial) == ("yes", 2, True)
    p = pool(MEAN, task(), ABC, [says("a", 0.6), says("b", 0.7), says("c", None, "late")])
    assert p.partial and "partial:2/3" in p.answer.quality_flags


def test_two_opposed_members_abstain():
    v = votes([0.6, 0.3, says("c", None, "late")])
    assert (v.winner, v.reason) == (None, "tie")


def test_three_different_buckets_abstain():
    assert votes(["low", "mid", "high"], states=BUCKETS).reason == "tie"


def test_plurality_and_strict_majority():
    four = ["mid", "mid", "low", "high"]
    assert votes(four, states=BUCKETS).winner == "mid"
    strict = votes(four, Rule("max_voting", strict_majority=True), states=BUCKETS)
    assert (strict.winner, strict.reason) == (None, "no_majority")


def test_quorum_counts_planned_members_and_never_falls_below_two():
    lone = says("a", 0.9)
    assert votes([lone, says("b", None, "late"), says("c", None, "refused")]).reason == "quorum"
    assert votes([lone, says("b", None, "late")]).reason == "quorum"
    assert votes([0.9, 0.9, says("c", None, "late"), says("d", None, "late")]).reason == "quorum"  # 四人须三票
    assert votes([0.9, 0.9, says("c", None, "late"), says("d", None, "late")], Rule("max_voting", min_valid=2)).winner == "yes"
    p = pool(MEAN, task(), ABC, [lone])
    assert isinstance(p.answer, Abstention) and p.answer.reason == "quorum"


@pytest.mark.parametrize("bad", [1, 5])
def test_quorum_outside_the_roster_is_refused(bad):
    with pytest.raises(ValueError):
        votes([0.9, 0.9, 0.9], Rule("max_voting", min_valid=bad))


def test_member_at_the_threshold_casts_no_vote():
    v = votes([0.5, 0.6, 0.7])
    assert (v.winner, v.valid, v.invalid) == ("yes", 2, {"a": "internal_tie"})
    three = {"low": 0.4, "mid": 0.4, "high": 0.2, "gap": 0.0, "abnormal": 0.0}
    assert votes([three, "mid", "mid"], states=BUCKETS).valid == 2


def test_label_only_votes_never_enter_the_mean():
    answers = [says("a", "yes"), says("b", 0.6), says("c", 0.8)]
    p = pool(MEAN, task(), ABC, answers)
    assert p.answer.p_yes("E-A") == pytest.approx(0.7) and p.invalid == {"a": "label_only"}
    assert tally(VOTE, task(), ABC, answers).votes == {"yes": 3}


def test_input_order_does_not_matter():
    answers = [says("a", 0.1), says("b", 0.7), says("c", 0.30000000000000004)]
    results = {repr((pool(MEAN, task(), ABC, x).answer.states, tally(VOTE, task(), ABC, x))) for x in permutations(answers)}
    assert len(results) == 1


def test_repeated_answers_do_not_add_votes():
    again = [says("a", 0.9), says("a", 0.9), says("b", 0.2), says("c", 0.1)]
    assert votes(again[:1] + again[2:]).votes == tally(VOTE, task(), ABC, again).votes == {"yes": 1, "no": 2}
    conflict = tally(VOTE, task(), ABC, [says("a", 0.9), says("a", 0.1), says("b", 0.9), says("c", 0.9)])
    assert conflict.invalid == {"a": "conflicting_answers"} and conflict.valid == 2


def test_strangers_are_refused():
    with pytest.raises(ValueError):
        tally(VOTE, task(), ABC, [says("z", 0.9)])


def test_single_member():
    p = pool(Rule("single"), task(), ABC[:1], [says("a", 0.8)])
    assert p.answer.p_yes("E-A") == 0.8
    assert pool(Rule("single"), task(), ABC[:1], [says("a", None, "refused")]).answer.reason == "refused"
    with pytest.raises(ValueError):
        pool(Rule("single"), task(), ABC, [])


def test_rules_cannot_be_swapped():
    with pytest.raises(ValueError):
        pool(VOTE, task(), ABC, [])
    with pytest.raises(ValueError):
        tally(MEAN, task(), ABC, [])
    with pytest.raises(ValueError):
        Rule("average")


def test_frozen_weights():
    w = Weights({"a": 3.0, "b": 1.0, "c": 1.0}, T0 - S, "train", 40)
    rule = Rule("mean_probability", weights=w)
    answers = [says("a", 0.8), says("b", 0.4), says("c", None, "late")]
    assert pool(rule, task(), ABC, answers).answer.p_yes("E-A") == pytest.approx(0.7)
    late = Rule("mean_probability", weights=Weights({"a": 1.0, "b": 1.0, "c": 1.0}, T0 + S, "train", 40))
    with pytest.raises(ValueError, match="决策之后"):
        pool(late, task(), ABC, answers)
    with pytest.raises(ValueError):
        pool(Rule("mean_probability", weights=Weights({"a": 1.0}, 0, "train", 1)), task(), ABC, answers)
    with pytest.raises(ValueError):
        Weights({"a": 0.0}, 0, "train", 1)


def test_unproven_knowledge_marks_the_result_exploratory():
    """历史补算时模型可能记得结果：结果只能是探索性的。"""
    t = task(env="production", exploratory=True)
    answers = [says(x, 0.6) for x in "abc"]
    known = pool(MEAN, t, ABC, answers).answer
    unknown = pool(MEAN, t, (*ABC[:2], member("c", knowledge_cutoff_ns=None)), answers).answer
    assert not known.card.exploratory and "knowledge_unproven" not in known.quality_flags
    assert unknown.card.exploratory and "knowledge_unproven" in unknown.quality_flags
    unknown.check(t.request)


def test_statement_needs_exactly_one_form_of_answer():
    for kw in ({}, {"probabilities": {"yes": 1.0}, "choice": "yes"}):
        with pytest.raises(ValueError):
            Statement(**kw)
