"""可见性查询。答案与原因都只能由当时已可见的事实决定。"""

import random
from collections import deque
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum

import pytest

from kqr.core.visibility import Fact, FactTable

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


def test_conflict_points_at_both_sides_from_when_it_is_seen_and_clears_with_a_newer_version():
    facts = [fact(10, 1, "a"), fact(20, 1, "b"), fact(25, 1, "c"), fact(26, 1, "a", ref="again"), fact(30, 2, "d")]
    a = ask(facts, 19)
    assert (a.value, a.evidence_id, a.related_evidence) == ("a", "r10:a", ())  # 冲突出现之前的答案不改写
    for t in (20, 25, 29):  # 其后的重复不改变首次冲突的记录
        c = ask(facts, t)
        assert (c.reason, c.value, c.available_at_ns, c.evidence_id, c.related_evidence) == ("conflict", None, 20, "r20:b", ("r10:a",))
    assert ask(facts, 30).value == "d"
    assert ask(facts[:1], 19) == ask(facts, 19) and ask(facts[:2], 20) == ask(facts, 20)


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


def test_neither_writer_nor_reader_can_change_history():
    source = {"levels": [1, {"b": [2]}]}
    table = FactTable([fact(10, 1, source), fact(20, 1, {"levels": [1, {"b": [2]}]})])
    source["levels"][1]["b"].append(3)
    before = table.as_of(E, 10, max_age_ns=None)
    for write in (lambda v: v.__setitem__("x", 1), lambda v: v["levels"][1].__setitem__("b", 3), lambda v: v["levels"].append(3), lambda v: v["levels"][1]["b"].append(3)):
        with pytest.raises((TypeError, AttributeError)):
            write(before.value)
    assert before.value == {"levels": (1, {"b": (2,)})} and table.as_of(E, 10, max_age_ns=None) == before
    assert table.as_of(E, 20, max_age_ns=None) == before  # 内容相同，不因写入方后来的修改而变成冲突


@dataclass(frozen=True)
class Frozen:
    items: object


@dataclass
class Loose:
    items: object


def test_records_are_copied_deeply_and_mutable_types_are_refused():
    inner = [1]
    f = fact(10, 1, Frozen(inner))
    inner.append(2)
    assert f.value == Frozen((1,)) and fact(10, 1, Frozen((1, "x"))).value.items == (1, "x")
    assert fact(10, 1, {1, 2}).value == frozenset({1, 2})
    for bad in (Loose(1), bytearray(b"x"), object(), [Loose(1)], {"a": Frozen(bytearray())}, float("nan"), Decimal("NaN"), deque()):
        with pytest.raises(ValueError):
            fact(10, 1, bad)


def test_each_returns_the_latest_visible_revision_of_every_slot():
    def f(at, slot, rev, value, tier="V1"):
        return Fact(E, (slot, rev), value, f"{slot}.{rev}", at, tier, slot)

    table = FactTable([f(10, 1, 0, "a"), f(20, 1, 1, "a2"), f(12, 2, 0, None), f(30, 3, 0, "c"), f(11, 5, 0, "e", "V2"), f(40, 2, 0, "x")])
    show = lambda t, **kw: [(s, a.value, a.reason) for s, a in table.each_as_of(E, t, **kw)]  # noqa: E731
    assert show(9) == []
    assert show(12) == [(1, "a", None), (2, None, None), (5, "e", None)]
    assert show(30) == [(1, "a2", None), (2, None, None), (3, "c", None), (5, "e", None)]
    assert show(30, since=2, until=5) == [(2, None, None), (3, "c", None)]
    assert show(12, min_tier="V1") == [(1, "a", None), (2, None, None)]
    assert show(40, since=2, until=3) == [(2, None, "conflict")]


NOT_INSTANTS = (float("nan"), float("inf"), float("-inf"), 200.0, True, Decimal(200), "200", None)


def test_only_integer_nanoseconds_are_accepted_so_no_query_can_reach_the_future():
    first, second = fact(100, 1, "first"), fact(200, 2, "second")
    table = FactTable([first, second])
    assert table.as_of(E, 199, max_age_ns=None).value == "first" and table.as_of(E, 200, max_age_ns=None).value == "second"
    for t in NOT_INSTANTS:
        with pytest.raises(ValueError):
            table.as_of(E, t, max_age_ns=None)
        with pytest.raises(ValueError):
            table.as_of(("synthetic", "unknown"), t, max_age_ns=None)  # 没有数据时同样拒收
        with pytest.raises(ValueError):
            table.each_as_of(E, t)
        with pytest.raises(ValueError):
            Fact(E, (1,), "v", "r", 100, "V1", t)
        with pytest.raises(ValueError):
            Fact(E, (t if t != "200" else 2.0,), "v", "r", 100, "V1", 0)
        if t is not None:
            with pytest.raises(ValueError):
                table.as_of(E, 200, max_age_ns=t)
            with pytest.raises(ValueError):
                Fact(E, (1,), "v", "r", t, "V1", 0)
        if t is not None and t != "200":
            for bound in ("since", "until"):
                with pytest.raises(ValueError):
                    table.each_as_of(E, 200, **{bound: t})


class Side(Enum):
    YES = "yes"


class Leaky(Enum):
    LEVELS = [1]


class Tagged(Enum):
    A = "a"

    def __init__(self, _):
        self.notes = []


def test_enum_members_must_be_plain_scalars():
    assert fact(10, 1, Side.YES).value is Side.YES
    for bad in (Leaky.LEVELS, Tagged.A):
        with pytest.raises(ValueError):
            fact(10, 1, bad)


def test_mixed_order_keys_within_one_entity_are_refused_and_traced():
    a, b, c = (Fact(E, order, "v", ref, 10, "V1", 0) for order, ref in (((1, 0), "int"), (("1", 0), "text"), ((1,), "short")))
    for other in (b, c):
        for rows in ([a, other], [other, a]):
            with pytest.raises(ValueError, match="synthetic.*(int.*(text|short)|(text|short).*int)"):
                FactTable(rows)
    with pytest.raises(ValueError):
        FactTable([a, Fact(E, ("x",), "v", "unproven", None, "V3", 0)])  # 未证实的也用同一键模式，否则审计排序会失败
    FactTable([a, Fact(("synthetic", "y"), ("1",), "v", "r", 10, "V1", 0)])  # 不同实体可以各用各的模式


def test_nested_order_keys_sort_the_same_in_any_input_order():
    rows = [Fact(E, ((i % 3, str(i % 2)), i), i, str(i), 10 + i, "V1", 0) for i in range(12)]
    want = FactTable(rows)
    for seed in range(5):
        got = FactTable(random.Random(seed).sample(rows, len(rows)))
        assert all(got.as_of(E, t, max_age_ns=None) == want.as_of(E, t, max_age_ns=None) and got.each_as_of(E, t) == want.each_as_of(E, t) for t in range(9, 23))


def test_sharing_one_timeline_between_tiers_never_changes_an_answer():
    """只有 V1 的实体两档共用时间线，混有 V2 的各建各的。与只放该实体、只放合格档位的表逐刻相同，输入次序无关。"""
    other = ("synthetic", "book", "SYN-Z9-A")
    rows = [fact(10, 0, "a"), fact(20, 1, "b"), fact(30, 2, "c"), fact(12, 0, "x", entity=other), fact(22, 1, "y", tier="V2", entity=other), fact(32, 2, "z", entity=other)]
    for order in (rows, rows[::-1]):
        both = FactTable(order)
        for entity in (E, other):
            for tier in ("V1", "V2"):
                alone = FactTable(f for f in order if f.entity == entity and f.tier <= tier)
                for t in range(8, 36, 2):
                    assert both.as_of(entity, t, max_age_ns=None, min_tier=tier) == alone.as_of(entity, t, max_age_ns=None, min_tier="V2")
