"""合成替身与封存回放：离线、可复现；缺记录只报缺失，不改为在线调用；回放不缩短历史延迟。"""

import hashlib
import json
from dataclasses import replace

import pytest

from kqr.llm.replay import Recorder, Replay, Scripted
from kqr.llm.types import GenerationRequest, Message, ModelRef, Question, Text, ToolCall, ToolSpec
from kqr.llm.wire import Reply

Q = Question("SYN-1", "收盘不低于门槛", "rule-1", 10_000, ("yes", "no"))
ANSWER = json.dumps({"probabilities": {"s0": 0.6, "s1": 0.4}, "abstain_reason": None, "evidence_ids": ["E1"], "rationale": ""})
R = GenerationRequest("r1", "t", "s", "test", 100, 100, 5000, ModelRef("fixture", "m"), (Message("user", (Text("输入", ("syn:a",), ("E1",)),)),), "p1", "snap", "perm", question=Q)


class Clock:
    def __init__(self, now=100, step=25):
        self.now, self.step = now, step

    def __call__(self):
        self.now += self.step
        return self.now


def scripted(reply=None, clock=None, **kw):
    return Scripted(lambda request: reply or Reply(text=ANSWER), clock or Clock())


def sealed(*requests, generator=None, may_store=lambda sources: True):
    lines = []
    generator = generator or scripted()
    results = [replace(generator.generate(r), cost_microusd=0) for r in requests]
    for r in results:
        Recorder(lines.append, may_store).seal(r, None)
    text = "".join(lines)
    return Replay(text, hashlib.sha256(text.encode()).hexdigest()), results, text


def test_scripted_answers_go_through_the_same_checks_as_real_ones():
    assert scripted().generate(R).forecast.probabilities == (0.6, 0.4)
    assert scripted(Reply(text="不是 JSON")).generate(R).status == "malformed"
    assert scripted(Reply("refused", "safety")).generate(R).status == "refused"


def test_synthetic_answers_are_never_attributed_to_a_real_vendor():
    asked = []
    g = Scripted(lambda r: asked.append(r), Clock())
    assert g.generate(replace(R, model=ModelRef("openai", "m"))).status == "unsupported" and asked == []


def test_replay_returns_the_recorded_result():
    replay, (original,), _ = sealed(R)
    again = replay.generate(R)
    assert replace(again, origin=None) == original and again.origin.request_id == "r1"
    assert replay.generate(replace(R, request_id="r2")).request_id == "r2"


@pytest.mark.parametrize("change", [{"permission_digest": "other"}, {"environment": "other"}, {"snapshot_id": "other"}, {"prompt_version": "p2"}, {"decision_time_ns": 99}, {"round": 1},
                                    {"agent_id": "b"}, {"model": ModelRef("fixture", "m2")}, {"task_id": "t2"}, {"messages": (Message("user", (Text("输入", ("syn:b",), ("E1",)),)),)}])
def test_any_difference_is_a_miss_and_never_an_online_call(change):
    r = sealed(R)[0].generate(replace(R, **change))
    assert (r.status, r.reason, r.forecast) == ("replay_missing", "not_recorded", None)


def test_replay_does_not_shorten_latency():
    replay, (original,), _ = sealed(R)
    assert original.available_at_ns == 150
    assert replay.generate(replace(R, issued_at_ns=110)).available_at_ns == 150  # 不早于原可用时刻
    assert replay.generate(replace(R, issued_at_ns=1000)).available_at_ns == 1025  # 晚发出则加上原耗时
    late = replay.generate(replace(R, issued_at_ns=4990))
    assert (late.status, late.forecast) == ("late", None)


def test_tool_turns_replay_without_native_output():
    call = Reply(calls=(ToolCall("c1", "lookup", "{}"),))
    asked = replace(R, tools=(ToolSpec("lookup", "查询", '{"type":"object","properties":{},"additionalProperties":false}'),))
    replay, (original,), text = sealed(asked, generator=scripted(call))
    assert replay.generate(asked).tool_calls == original.tool_calls and "native" not in text


def test_content_whose_sources_forbid_storage_is_withheld():
    replay, _, text = sealed(R, may_store=lambda sources: False)
    assert "0.6" not in text and "syn:a" in text
    assert (replay.generate(R).status, replay.generate(R).reason) == ("replay_missing", "content_withheld")


def test_altered_or_conflicting_records_are_refused():
    _, _, text = sealed(R)
    good = hashlib.sha256(text.encode()).hexdigest()
    with pytest.raises(ValueError, match="摘要"):
        Replay(text.replace("0.6", "0.7"), good)
    other = text + text.replace('"started_at_ns":125', '"started_at_ns":126')
    with pytest.raises(ValueError, match="冲突"):
        Replay(other, hashlib.sha256(other.encode()).hexdigest())
    Replay(text + text, hashlib.sha256((text + text).encode()).hexdigest())


def test_a_retry_replaces_the_retryable_failure_before_it():
    replies = [Reply("rate_limited", "busy"), Reply(text=ANSWER)]
    replay, (_, second), _ = sealed(R, R, generator=Scripted(lambda r: replies.pop(0), Clock()))
    assert replace(replay.generate(R), origin=None) == replace(second, attempts=2)  # 次数含此前的失败


def lines(*replies, withhold=()):
    """同一请求依次得到的几行记录，withhold 列出只记来源的那几行。"""
    out, clock = [], Clock()
    for i, reply in enumerate(replies):
        result = Scripted(lambda _, reply=reply: reply, clock).generate(R)
        Recorder(out.append, lambda _, i=i: i not in withhold).seal(replace(result, cost_microusd=0), None)
    return out


def load(*rows):
    text = "".join(rows)
    return Replay(text, hashlib.sha256(text.encode()).hexdigest())


GOOD, BUSY = Reply(text=ANSWER), Reply("rate_limited", "busy")


@pytest.mark.parametrize("replies, withhold", [((GOOD, GOOD), {0}), ((GOOD, GOOD), {1}), ((BUSY, GOOD), {0}), ((BUSY, GOOD), {1}), ((GOOD, GOOD, GOOD), {0, 1})])
def test_withheld_content_cannot_come_back_through_another_row(replies, withhold):
    with pytest.raises(ValueError, match="冲突"):
        load(*lines(*replies, withhold=withhold))


def test_repeated_withheld_rows_stay_withheld():
    for rows in (lines(GOOD, withhold={0}), lines(BUSY, GOOD, withhold={0, 1})):
        r = load(*rows).generate(R)
        assert (r.status, r.reason, r.text, r.attempts) == ("replay_missing", "content_withheld", None, 0)
    first = lines(GOOD, withhold={0})[0]
    with pytest.raises(ValueError, match="冲突"):
        load(first, first.replace("syn:a", "syn:b"))


def test_only_a_retryable_failure_gives_way_to_the_next_row():
    assert load(*lines(BUSY, BUSY, GOOD)).generate(R).status == "ok"
    for replies in ((GOOD, BUSY), (Reply("refused", "safety"), GOOD), (Reply("timeout", "timeout"), GOOD)):
        with pytest.raises(ValueError, match="冲突"):
            load(*lines(*replies))


def test_each_row_is_one_result_or_one_withheld_note_for_its_own_key():
    good, hidden = (json.loads(lines(GOOD, withhold=w)[0]) for w in ((), {0}))
    for bad in (good | hidden, {"format": 2, "request": good["request"]}, good | {"request": "x"}, hidden | {"withheld": []}, good | {"说明": 1}):
        with pytest.raises(ValueError, match="记录"):
            load(json.dumps(bad) + "\n")


@pytest.mark.parametrize("sources", ["syn:a", {"syn:a": 1}, [""], [" "], ["syn:a", 1], [], None])
def test_withheld_sources_must_be_a_list_of_labels(sources):
    row = json.loads(lines(GOOD, withhold={0})[0])
    load(json.dumps(row | {"withheld": ["syn:a"]}))
    with pytest.raises(ValueError, match="记录"):
        load(json.dumps(row | {"withheld": sources}))


def test_rows_of_another_format_or_with_a_cost_that_does_not_add_up_are_refused():
    row = json.loads(lines(GOOD)[0])
    load(json.dumps(row))
    old = {k: v for k, v in row.items() if k not in ("format", "price")}
    for bad, why in ((old, "迁移"), (row | {"format": 3}, "迁移"), (row | {"result": row["result"] | {"cost_microusd": 5}}, "单价不符"), (row | {"price": {"input": 0, "output": 1}}, "价格")):
        with pytest.raises(ValueError, match=why):
            load(json.dumps(bad))


def test_a_repeated_row_is_not_another_attempt():
    rows = lines(BUSY, GOOD)
    assert load(rows[0], rows[0], rows[1], rows[1]).generate(R).attempts == 2
