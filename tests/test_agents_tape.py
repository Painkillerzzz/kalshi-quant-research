"""封存与离线回放。"""

import pytest

from agents_synthetic import S, Scripted, member, task
from kqr.agents.council import CallBudget, Council, DebatePlan
from kqr.agents.tape import Recorder, Sealed, Tape
from kqr.agents.types import AllowList, MissingRecord, flat

ABC = tuple(member(x) for x in "abc")
OPEN = AllowList({"fixture": frozenset({"synthetic"})})


def play(agents, roster=ABC, t=None):
    c = Council(agents, OPEN, CallBudget(100, 100))
    t = t or task()
    first = c.ask(t, roster, 30 * S)
    return first, c.debate(t, roster, first, DebatePlan(1, 20 * S, 20 * S))


def recorded(**agents):
    tape = Tape()
    agents = {"a": Scripted(0.9, 0.8, cost_micro_usd=None, tokens_in=7), "b": Scripted(0.1 + 0.2), "c": Scripted(0.1, delay=40 * S)} | agents
    return tape, play({k: Recorder(v, tape) for k, v in agents.items()})


def test_replay_rebuilds_the_same_debate_from_text():
    tape, live = recorded(b=Scripted(RuntimeError("x"), 0.4))
    sealed = Sealed(Tape.loads(tape.dumps()))
    again = play(dict.fromkeys("abc", sealed))
    assert flat(again) == flat(live)
    assert {a.member_id: a.status for a in again[0].answers} == {"a": "ok", "b": "agent_error:RuntimeError", "c": "late"}


def test_dump_does_not_depend_on_recording_order():
    tape, _ = recorded()
    rows = tape.dumps().splitlines(keepends=True)
    assert Tape.loads("".join(reversed(rows))).dumps() == tape.dumps()


@pytest.mark.parametrize("change", [{"tools": ("book",)}, {"model_version": "2"}, {"prompt_version": "p2"}])
def test_changed_permission_model_or_prompt_finds_no_record(change):
    tape, _ = recorded()
    with pytest.raises(MissingRecord):
        play(dict.fromkeys("abc", Sealed(tape)), (member("a", **change), *ABC[1:]))


def test_changed_sample_finds_no_record():
    tape, _ = recorded()
    with pytest.raises(MissingRecord):
        play(dict.fromkeys("abc", Sealed(tape)), t=task("s2"))


def test_asking_again_cannot_overwrite_a_sealed_record():
    tape, _ = recorded()
    with pytest.raises(ValueError, match="已封存"):
        play({x: Recorder(Scripted(0.55), tape) for x in "abc"})


def test_altered_record_is_refused():
    tape, _ = recorded()
    with pytest.raises(ValueError):
        Tape.loads(tape.dumps().replace('"yes":0.9', '"yes":0.1'))
