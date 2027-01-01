"""最高票、平均概率与取最高概率状态三个模块。数值均为手算。"""

from itertools import permutations

import pytest

from kqr.modules.graph import Link, NodeSpec, compile_graph
from kqr.modules.types import ABSTAINED, EXPIRED, OK, Amount, Choice, Context, Distribution, Envelope, Received, StateDef, Subject
from kqr.modules.voting import MaxVoting, MeanProbability, TopChoice, quorum, register
from kqr.replay.api import Clock
from modules_synthetic import ENV, T, dist, graph, leaf, registry, subject

S = subject()
BUCKETS = Subject(ENV, "day", "D", ("L", "M", "H"), "rules", T, (*(StateDef(x, (x,)) for x in "LMH"), StateDef("gap"), StateDef("abnormal", abnormal=True)))


def context(s=S):
    return Context("run", "node", s, T, T + 100, "snap", 1, Clock(T, 0, 1), "offline", Amount())


def got(name, payload, s=S, status=OK):
    good = status == OK
    e = Envelope("m", "1", "c", "i", s.sha256, status, T, T, T, payload if good else None, None if good else "原因", (f"ev-{name}",) if good else ())
    return Received(name, s, e)


def ballot(state, s=S):
    return Choice(s.table_sha256, state, {state: 1}, 1)


def members(*items, s=S):
    """文本为一票，数值为 P(YES)，None 为过期的上游。"""
    build = lambda x: ballot(x, s) if isinstance(x, str) else dist(s, x)  # noqa: E731
    return tuple(got(f"n{i}", None if x is None else build(x), s, EXPIRED if x is None else OK) for i, x in enumerate(items))


def vote(*items, s=S, **params):
    return MaxVoting({"rule": "plurality"} | params).run({"members": members(*items, s=s)}, context(s))


def mean(*items):
    return MeanProbability({}).run({"members": members(*items)}, context())


def top(p, s=S):
    return TopChoice({}).run({"p": (got("a", p if isinstance(p, Distribution) else dist(s, p), s),)}, context(s))


def test_votes_and_mean_disagree():
    """0.51、0.52、0.02：YES 得两票，平均概率只有 0.35。"""
    ballots = [top(p).payload.state for p in (0.51, 0.52, 0.02)]
    v = vote(*ballots).payload
    assert (v.state, dict(v.votes), v.planned) == ("yes", {"yes": 2, "no": 1}, 3)
    m = mean(0.51, 0.52, 0.02).payload
    assert m.probabilities["yes"] == pytest.approx(0.35)
    assert m.intervals == {"A-1": (0.02, 0.52)} and m.interval_level is None


def test_missing_member_stays_in_the_planned_count():
    v = vote("yes", "yes", None).payload
    assert (v.state, sum(v.votes.values()), v.planned) == ("yes", 2, 3)
    assert mean(0.6, 0.8, None).payload.probabilities["yes"] == pytest.approx(0.7)


@pytest.mark.parametrize("items, s", [(("yes", "no", None), S), (("L", "M", "H"), BUCKETS), (("L", "L", "M", "M"), BUCKETS)])
def test_tied_votes_abstain(items, s):
    r = vote(*items, s=s)
    assert (r.status, r.reason) == (ABSTAINED, "tie")


def test_strict_majority_needs_more_than_half_of_the_valid_votes():
    four = ("M", "M", "L", "H")
    assert vote(*four, s=BUCKETS).payload.state == "M"
    assert vote(*four, s=BUCKETS, rule="strict_majority").reason == "no_majority"
    assert vote("M", "M", "L", None, s=BUCKETS, rule="strict_majority").payload.state == "M"


def test_probability_exactly_at_the_threshold_gives_no_vote():
    assert (top(0.5).status, top(0.5).reason) == (ABSTAINED, "tie")
    assert top(0.50001).payload == ballot("yes")
    p = Distribution(BUCKETS.table_sha256, {"L": 0.4, "M": 0.4, "H": 0.2, "gap": 0.0, "abnormal": 0.0})
    assert top(p, BUCKETS).reason == "tie"


def test_nobody_valid_abstains_without_a_default_value():
    assert vote(None, None).reason == mean(None, None).reason == "insufficient_valid"


def test_an_upstream_poll_counts_as_one_vote():
    """上游本身是多人投票时，在这里仍只算一票，不按它的内部票数加权。"""
    poll = got("poll", Choice(S.table_sha256, "yes", {"yes": 5}, 5))
    others = (got("b", ballot("no")), got("c", ballot("no")))
    r = MaxVoting({"rule": "plurality"}).run({"members": (poll, *others)}, context())
    assert r.payload.state == "no" and r.payload.votes == {"yes": 1, "no": 2}


def test_order_does_not_change_the_result():
    for module, items in ((MaxVoting({"rule": "plurality"}), members("yes", "no", "yes")), (MeanProbability({}), members(0.1, 0.7, 0.30000000000000004))):
        assert len({repr(module.run({"members": x}, context())) for x in permutations(items)}) == 1


def test_only_evidence_of_valid_members_is_cited():
    assert vote("yes", None, "yes").evidence_ids == ("ev-n0", "ev-n2")
    assert mean(0.6, None, 0.7).evidence_ids == ("ev-n0", "ev-n2")
    assert top(0.6).evidence_ids == ("ev-a",)


def test_another_state_table_is_refused_instead_of_relabelled():
    other = subject("B")
    for module, item in ((MaxVoting({"rule": "plurality"}), ballot("yes", other)), (MeanProbability({}), dist(other, 0.6))):
        with pytest.raises(ValueError, match="状态表"):
            module.run({"members": (got("a", item),)}, context())


def test_unknown_settings_are_refused():
    for build in (lambda: MaxVoting({}), lambda: MaxVoting({"rule": "most"}), lambda: MaxVoting({"rule": "plurality", "x": "1"}), lambda: MeanProbability({"x": "1"}), lambda: TopChoice({"x": "1"})):
        with pytest.raises(ValueError):
            build()


def test_default_quorum():
    assert [quorum(n) for n in (2, 3, 4, 5)] == [2, 2, 3, 3]
    with pytest.raises(ValueError):
        quorum(1)


def nodes(port_from):
    leaves = [leaf(x, p) for x, p in zip("abc", (0.51, 0.52, 0.02))]
    tops = [NodeSpec(f"top_{x}", "top_choice", "1", {}, (Link("p", x),)) for x in "abc"]
    links = tuple(Link("members", port_from.format(x)) for x in "abc")
    used = tops if port_from.startswith("top") else []
    return *leaves, *used, NodeSpec("vote", "max_voting", "1", {"rule": "plurality"}, links, min_valid={"members": quorum(3)})


def test_probabilities_cannot_be_wired_straight_into_a_vote():
    r = registry()
    register(r)
    assert compile_graph(graph(*nodes("top_{}")), r).kind == "choice"
    with pytest.raises(ValueError, match="需要 choice"):
        compile_graph(graph(*nodes("{}")), r)
    after = NodeSpec("mean", "mean_probability", "1", {}, (Link("members", "vote"),), min_valid={"members": 1})
    with pytest.raises(ValueError, match="需要 distribution"):
        compile_graph(graph(*nodes("top_{}"), after), r)
