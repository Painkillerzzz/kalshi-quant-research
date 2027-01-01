"""合成替身与封存回放：离线、可复现；缺记录只报缺失，不改为在线调用；回放不缩短历史延迟。"""

import hashlib
import json
from dataclasses import replace

import pytest

from kqr.llm.client import finish
from kqr.llm.replay import Recorder, Replay, Scripted
from kqr.llm.types import GenerationRequest, Message, ModelRef, Question, Text, ToolCall, ToolSpec, Usage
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
    for n, r in enumerate(results):
        Recorder(lines.append, may_store).seal(r, None, attempt=n, last=n + 1 == len(results), counted=(1, 0, 0))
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


def lines(*replies, withhold=(), request=R, clock=None):
    """同一请求依次尝试得到的几行记录，withhold 列出只记来源的那几行。"""
    out, clock = [], clock or Clock()
    for i, reply in enumerate(replies):
        result = Scripted(lambda _, reply=reply: reply, clock).generate(request)
        Recorder(out.append, lambda _, i=i: i not in withhold).seal(replace(result, cost_microusd=0), None, attempt=i, last=i + 1 == len(replies), counted=(1, 0, 0))
    return out


def load(*rows):
    text = "".join(rows)
    return Replay(text, hashlib.sha256(text.encode()).hexdigest())


GOOD, BUSY = Reply(text=ANSWER), Reply("rate_limited", "busy")


@pytest.mark.parametrize("replies, withhold", [((BUSY, GOOD), {0}), ((BUSY, GOOD), {1}), ((BUSY, BUSY, GOOD), {0, 1})])
def test_withheld_content_cannot_come_back_through_another_row(replies, withhold):
    with pytest.raises(ValueError, match="冲突"):
        load(*lines(*replies, withhold=withhold))


def test_repeated_withheld_rows_stay_withheld():
    for rows in (lines(GOOD, withhold={0}), lines(BUSY, GOOD, withhold={0, 1})):
        r = load(*rows).generate(R)
        assert (r.status, r.reason, r.text, r.attempts) == ("replay_missing", "content_withheld", None, 0)
    first = lines(GOOD, withhold={0})[0]
    for second in (first.replace("syn:a", "syn:b"), first.replace('"r1"', '"r2"').replace("syn:a", "syn:b"), lines(GOOD, request=replace(R, request_id="r2"))[0]):
        with pytest.raises(ValueError, match="冲突"):
            load(first, second)


def test_only_a_retryable_failure_is_followed_by_another_attempt():
    assert load(*lines(BUSY, BUSY, GOOD)).generate(R).status == "ok"
    for replies in ((GOOD, BUSY), (GOOD, GOOD), (Reply("refused", "safety"), GOOD), (Reply("timeout", "timeout"), GOOD)):
        with pytest.raises(ValueError, match="冲突"):
            load(*lines(*replies))


def test_each_row_is_one_result_or_one_withheld_note_for_its_own_key():
    good, hidden = (json.loads(lines(GOOD, withhold=w)[0]) for w in ((), {0}))
    for bad in (good | hidden, {k: v for k, v in good.items() if k != "result"}, good | {"request": "x"}, good | {"id": "r2"}, good | {"attempt": -1}, good | {"attempt": True}, good | {"last": 1}, good | {"counted": [1, 0]}, hidden | {"withheld": []}, good | {"说明": 1}):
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
    old = {k: v for k, v in row.items() if k in ("request", "result")}
    for bad, why in ((old, "迁移"), (row | {"format": 3}, "迁移"), (row | {"result": row["result"] | {"cost_microusd": 5}}, "单价不符"), (row | {"price": {"input": 0, "output": 1}}, "价格")):
        with pytest.raises(ValueError, match=why):
            load(json.dumps(bad))


def test_attempts_are_restored_by_number_whatever_the_order_written():
    """重复的行不算新的尝试，次序打乱、隔行重送都不影响。"""
    a1, a2, end = rows = lines(BUSY, BUSY, GOOD)
    want = load(*rows).generate(R)
    assert (want.status, want.attempts, want.usage) == ("ok", 3, None)
    for order in ((a1, a2, a1, end), (end, a2, a1), (a2, end, a1, a2, end)):
        assert load(*order).generate(R) == want
    with pytest.raises(ValueError, match="冲突"):
        load(*rows, a2.replace("busy", "slow"))


@pytest.mark.parametrize("drop", [0, 1, 2])
def test_a_round_with_an_attempt_missing_is_not_complete(drop):
    rows = lines(BUSY, BUSY, GOOD)
    del rows[drop]
    for asked in (R, replace(R, request_id="r2")):
        r = load(*rows).generate(asked)
        assert (r.status, r.reason, r.attempts) == ("replay_missing", "incomplete_record", 0)


def test_separate_predictions_are_never_joined():
    """内容相同、标识不同的两次预测各归各，与写入次序无关；第三者不知该借用哪一个，拒绝。"""
    clock = Clock()
    (a,), (b,) = lines(BUSY, clock=clock), lines(GOOD, request=replace(R, request_id="r2"), clock=clock)
    for order in ((a, b), (b, a), (a, b, a)):
        replay = load(*order)
        mine, other, third = (replay.generate(replace(R, request_id=x)) for x in ("r1", "r2", "r3"))
        assert (mine.status, mine.attempts, other.status, other.attempts) == ("rate_limited", 1, "ok", 1)
        assert (third.status, third.reason) == ("replay_missing", "ambiguous_record")
    first, *_ = lines(BUSY, GOOD)  # 没写完的一轮不借用别人的结局
    replay = load(first, b)
    assert replay.generate(R).reason == "incomplete_record" and replay.generate(replace(R, request_id="r3")).status == "ok"


@pytest.mark.parametrize("exploratory", [True, False])
def test_reuse_takes_the_whole_round_including_earlier_failures_and_waiting(exploratory):
    """0 发、1 限流、9 重发、10 成功，截止 12。从 5 发的要到 15 才可用，已迟到。"""
    asked = replace(R, decision_time_ns=0, issued_at_ns=0, deadline_ns=12, exploratory=exploratory)
    again, rows = replace(asked, issued_at_ns=9), []
    for n, (r, reply, began, ended) in enumerate([(asked, BUSY, 0, 1), (again, GOOD, 9, 10)]):
        Recorder(rows.append, lambda _: True).seal(replace(finish(r, reply, began, ended), cost_microusd=0), None, attempt=n, last=n == 1, counted=(1, 0, 0))
    replay = load(*rows)
    for issued, at in ((0, 10), (1, 11), (2, 12)):
        r = replay.generate(replace(asked, request_id="r2", issued_at_ns=issued))
        assert (r.status, r.available_at_ns, r.attempts) == ("ok", at, 2)
    late = replay.generate(replace(asked, request_id="r2", issued_at_ns=5))
    assert (late.status, late.available_at_ns, late.forecast, late.payload) == ("late", 15, None, None)


@pytest.mark.parametrize("usage, prices", [(Usage(5, 5), [(1, 1), (2, 2)]), (None, [(1, 1), (2, 2)]), (None, [(1, 1), None])], ids=["same_cost", "unknown_cost", "unpriced"])
def test_one_attempt_recorded_at_two_prices_is_a_conflict(usage, prices):
    """小额进位后费用可能相同，用量未知时也看不出换价，所以单价本身也要一致。"""
    asked = replace(R, model=ModelRef("openai", "m"))
    row = json.loads(lines(Reply(text=ANSWER, usage=usage))[0])
    result = finish(asked, Reply(text=ANSWER, usage=usage), 125, 150)
    cost = 1 if usage else None
    row |= {"request": asked.digest(), "result": replace(result, cost_microusd=cost).record(), "counted": [1, usage.total if usage else 9, cost or 9]}
    a, b = (json.dumps(row | {"price": p and {"input": p[0], "output": p[1]}}) + "\n" for p in prices)
    for same in (a, b):
        assert load(same, same).generate(asked).cost_microusd == cost
    for rows in ((a, b), (b, a)):
        with pytest.raises(ValueError, match="冲突"):
            load(*rows)


@pytest.mark.parametrize("mark", ["\x85", "\u2028", "\u2029", "\x0b", "\x0c", "\x1c", "\n", "\r\n"])
def test_text_with_any_line_separator_is_replayed_as_it_was(mark):
    """这些字符在 JSON 里合法，有的不转义就写下；只有 \\n 才分行，换行符本身总是转义的。"""
    body = json.loads(ANSWER) | {"rationale": f"前{mark}后"}
    rows = [x for i in ("r1", "r2") for x in lines(Reply(text=json.dumps(body, ensure_ascii=False)), request=replace(R, request_id=i))]
    for i in ("r1", "r2"):
        r = load(*rows).generate(replace(R, request_id=i))
        assert (r.status, r.forecast.rationale) == ("ok", f"前{mark}后")
    for bad in ((rows[0], rows[1][:-9]), (rows[0][:-9] + "\n", rows[1]), (rows[0].rstrip("\n"), rows[1]), (rows[0], "\n", rows[1])):
        with pytest.raises(ValueError):
            load(*bad)


@pytest.mark.parametrize("usage, counted, fits", [
    (Usage(5, 5), [1, 10, 0], True), (Usage(5, 5), [1, 9, 0], False), (Usage(5, 5), [0, 10, 0], False), (Usage(5, 5), [2, 10, 0], False), (Usage(5, 5), [1, 10, 1], False),
    (None, [1, 4000, 0], True), (Usage(5, None), [1, 4000, 0], True),
])  # fmt: skip
def test_what_was_counted_must_match_known_usage_and_cost(usage, counted, fits):
    """用量未知的按当时的预留计，只有它可以与用量不同。"""
    row = json.loads(lines(Reply(text=ANSWER))[0]) | {"counted": counted}
    row["result"]["usage"] = usage and {"kind": "Usage", "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens, "cached_input_tokens": None, "reasoning_tokens": None}
    if fits:
        assert load(json.dumps(row)).read(R)[1] == tuple(counted)
    else:
        with pytest.raises(ValueError, match="不符"):
            load(json.dumps(row))
