"""封存与离线回放。"""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from time import sleep

import pytest

from agents_synthetic import T0, S, Scripted, Tooled, member, task
from kqr.agents.council import CallBudget, Council, DebatePlan
from kqr.agents.receipts import Receipts
from kqr.agents.tape import Recorder, Sealed, Tape
from kqr.agents.types import AllowList, AlreadySealed, MissingRecord, flat

ABC = tuple(member(x) for x in "abc")
OPEN = AllowList({"fixture": frozenset({"synthetic"})})


def play(agents, roster=ABC, t=None, receipts=None):
    c = Council(agents, OPEN, CallBudget(100, 100), receipts=receipts or Receipts(OPEN))
    t = t or task()
    first = c.ask(t, roster, 30 * S)
    return first, c.debate(t, roster, first, DebatePlan(1, 20 * S, 20 * S))


def recorded(**agents):
    tape = Tape()
    agents = {"a": Scripted(0.9, 0.8, cost_micro_usd=None, tokens_in=7), "b": Scripted(0.1 + 0.2), "c": Scripted(0.1, delay=40 * S)} | agents
    return tape, play({k: Recorder(v, tape, Receipts(OPEN)) for k, v in agents.items()})


def test_replay_rebuilds_the_same_debate_from_text():
    tape, live = recorded(b=Scripted(RuntimeError("x"), 0.4))
    sealed = Sealed(Tape.loads(tape.dumps()), Receipts(OPEN))
    again = play(dict.fromkeys("abc", sealed))
    assert flat(again) == flat(live)
    assert {a.member_id: a.status for a in again[0].answers} == {"a": "ok", "b": "agent_error:RuntimeError", "c": "late"}


@pytest.mark.parametrize("mark", ["\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029", "\r", "\n", "\r\n"])
def test_text_with_any_line_separator_is_replayed_as_it_was(mark, tmp_path):
    """行只以换行符分隔。答案里的其他分行字符不转义，按它们拆行会让整份记录读不回来。"""
    tape, live = recorded(b=Scripted({"abstain": f"前{mark}后"}))
    (tmp_path / "tape.jsonl").write_text(tape.dumps(), encoding="utf-8")
    back = Tape.loads((tmp_path / "tape.jsonl").read_text(encoding="utf-8"))
    assert back.dumps() == tape.dumps()
    assert flat(play(dict.fromkeys("abc", Sealed(back, Receipts(OPEN))))) == flat(live)


def test_empty_tape_can_be_read_back_and_a_cut_line_is_refused():
    assert Tape.loads(Tape().dumps()).dumps() == ""
    with pytest.raises(ValueError):
        Tape.loads(recorded()[0].dumps()[:-10])


def test_dump_does_not_depend_on_recording_order():
    tape, _ = recorded()
    rows = tape.dumps().splitlines(keepends=True)
    assert Tape.loads("".join(reversed(rows))).dumps() == tape.dumps()


@pytest.mark.parametrize("change", [{"tools": ("book",)}, {"model_version": "2"}, {"prompt_version": "p2"}])
def test_changed_permission_model_or_prompt_finds_no_record(change):
    tape, _ = recorded()
    with pytest.raises(MissingRecord):
        play(dict.fromkeys("abc", Sealed(tape, Receipts(OPEN))), (member("a", **change), *ABC[1:]))


def test_changed_sample_finds_no_record():
    tape, _ = recorded()
    with pytest.raises(MissingRecord):
        play(dict.fromkeys("abc", Sealed(tape, Receipts(OPEN))), t=task("s2"))


def test_asking_again_cannot_overwrite_a_sealed_record():
    tape, _ = recorded()
    again = {x: Recorder(Scripted(0.55), tape, Receipts(OPEN)) for x in "abc"}
    with pytest.raises(ValueError, match="已封存"):
        play(again)
    assert all(r._agent.turns == [] for r in again.values())  # 拒绝发生在调用之前


def test_altered_record_is_refused():
    tape, _ = recorded()
    with pytest.raises(ValueError):
        Tape.loads(tape.dumps().replace('"yes":0.9', '"yes":0.1'))


@pytest.mark.parametrize("late", [False, True])
def test_tool_receipts_are_sealed_with_the_call_and_replayed(late):
    def session(wrap):
        receipts = Receipts(OPEN)
        roster = tuple(member(x, tools=("book",)) for x in "abc")
        return receipts, roster, {x: wrap(x, receipts) for x in "abc"}

    tape = Tape()
    receipts, roster, agents = session(lambda x, r: Recorder(Tooled(r, available_at=T0 + late), tape, r))
    live = play(agents, roster, receipts=receipts)
    if late:  # 违规的成员在回放里同样没有票
        assert {a.status for a in live[0].answers} == {"unknown_evidence"} and {a.status for a in live[1].final.answers} == {"exposed"}
    else:
        assert all(a.status == "ok" and a.statement.evidence_ids[0].startswith("tool:") for a in live[0].answers)
    loaded = Tape.loads(tape.dumps())
    receipts, roster, agents = session(lambda x, r: Sealed(loaded, r))
    assert flat(play(agents, roster, receipts=receipts)) == flat(live)


def test_simultaneous_calls_on_one_tape_run_once():
    """先查后调用会让两次都通过；占用与判重一步完成，只有一次能执行。"""
    tape, gate, ran = Tape(), Barrier(8), []

    class Counts(Scripted):
        def act(self, turn):
            ran.append(turn.member.member_id)
            sleep(0.05)
            return super().act(turn)

    def once(_):
        agents = {x: Recorder(Counts(0.6), tape, Receipts(OPEN)) for x in "abc"}
        gate.wait()
        try:
            return Council(agents, OPEN, CallBudget(100, 100)).ask(task(), ABC, 30 * S)
        except AlreadySealed:
            return None

    with ThreadPoolExecutor(8) as ex:
        done = [x for x in ex.map(once, range(8)) if x]
    assert sorted(ran) == ["a", "b", "c"] and len(done) == 1 and len(tape.dumps().splitlines()) == 3
