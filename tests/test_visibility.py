"""可见性查询。答案与原因都只能由当时已可见的事实决定。"""

import random

import pytest

from kqr.core.visibility import Fact, FactTable, freeze

E = ("synthetic", "x")


def fact(available, order=0, value="v", *, tier="V1", age_from=None, entity=E, ref=None):
    at = available if age_from is None else age_from
    return Fact(entity, (order,), value, ref or f"r{available}:{value}", available, tier, at)


def ask(facts, t, max_age=None, tier="V2", entity=E):
    return FactTable(facts).as_of(entity, t, max_age_ns=max_age, min_tier=tier)


def test_visible_from_its_available_time_inclusive():
    facts = [fact(10)]
    assert ask(facts, 9).reason == "not_yet_available" and ask(facts, 9).value is None
    a = ask(facts, 10)
    assert a.ok and (a.value, a.evidence_id, a.available_at_ns, a.tier) == ("v", "r10:v", 10, "V1")


def test_newest_business_order_wins_even_if_an_older_run_arrives_later():
    facts = [fact(10, 2, "new run"), fact(20, 1, "old run")]
    assert ask(facts, 30).value == "new run"


def test_absent_and_not_yet_seen_are_indistinguishable():
    assert ask([fact(10)], 5) == ask([], 5) == ask([Fact(E, (0,), "v", "r", None, "V3", 0)], 50)


def test_unproven_fact_never_answers_and_is_listed_for_audit():
    f = Fact(E, (9,), "final", "r", None, "V3", 0)
    table = FactTable([fact(10), f])
    assert table.as_of(E, 99, max_age_ns=None).value == "v"
    assert table.unproven(E) == (f,)
    with pytest.raises(ValueError):
        table.as_of(E, 99, max_age_ns=None, min_tier="V3")


def test_v1_only_query_ignores_v2_entirely():
    facts = [fact(10, 1, "a"), fact(20, 2, "b", tier="V2")]
    assert ask(facts, 30).value == "b" and ask(facts, 30, tier="V1").value == "a"
    assert ask(facts[1:], 30, tier="V1") == ask([], 30, tier="V1")


def test_stale_beyond_max_age_measured_from_business_time():
    facts = [fact(10, age_from=4)]
    assert ask(facts, 14, 10).ok
    a = ask(facts, 15, 10)
    assert (a.reason, a.value, a.evidence_id) == ("stale", None, "r10:v")


def test_conflict_blocks_from_when_it_is_seen_and_clears_with_a_newer_version():
    facts = [fact(10, 1, "a"), fact(20, 1, "b"), fact(30, 2, "c")]
    assert ask(facts, 19).value == "a"  # 冲突出现之前的答案不改写
    assert (ask(facts, 20).reason, ask(facts, 20).value) == ("conflict", None)
    assert ask(facts, 30).value == "c"


def test_same_content_twice_is_not_a_conflict_and_keeps_the_first_evidence():
    assert ask([fact(20, 1, "a"), fact(10, 1, "a")], 30).evidence_id == "r10:a"


def test_entities_do_not_mix():
    other = ("prod", "x")
    assert ask([fact(10, entity=other)], 20).reason == "not_yet_available"


def test_inconsistent_facts_are_rejected():
    for bad in (dict(available_at_ns=None, tier="V1"), dict(available_at_ns=5, tier="V3"), dict(available_at_ns=5, tier="V9")):
        with pytest.raises(ValueError):
            Fact(E, (0,), "v", "r", age_from_ns=0, **bad)
    with pytest.raises(ValueError):
        ask([], 5, max_age=-1)


def test_future_facts_never_change_a_past_answer_and_input_order_is_irrelevant():
    rng = random.Random(7)
    pool = [fact(rng.randrange(100), rng.randrange(6), rng.choice("abc"), tier=rng.choice(("V1", "V2")), ref=str(i)) for i in range(120)]
    pool += [Fact(E, (rng.randrange(9),), "final", f"u{i}", None, "V3", 0) for i in range(10)]
    for t in range(0, 100, 7):
        past = [f for f in pool if f.available_at_ns is not None and f.available_at_ns <= t]
        shuffled = rng.sample(pool, len(pool))
        for tier in ("V1", "V2"):
            for age in (None, 20):
                assert ask(past, t, age, tier) == ask(pool, t, age, tier) == ask(shuffled, t, age, tier)


def test_frozen_values_cannot_be_modified_by_the_reader():
    v = freeze({"a": [1, {"b": 2}]})
    with pytest.raises(TypeError):
        v["a"][1]["b"] = 3
    assert v["a"] == (1, {"b": 2})
