"""大模型调用的类型：中间态不能当预测，弃权不是 0.5，记录里没有隐藏推理，记录能还原同一请求。"""

import ast
import dataclasses
import math
from pathlib import Path

import pytest

from kqr.llm import types
from kqr.llm.types import FAILURES, Forecast, GenerationRequest, GenerationResult, Limits, Message, ModelRef, Native, Question, Sampling, Text, ToolCall, ToolResult, ToolSpec, Usage
from kqr.models.interface import TOLERANCE as MODEL_TOLERANCE

T = 1_000_000_000
BINARY = Question("SYN-15M", "收盘指数不低于 100", "rule-1", T + 900, ("yes", "no"))
BUCKETS = Question("SYN-HIGH", "当日最高温所在分桶", "rule-1", T + 900, ("lt40", "40to42", "gt42", "abnormal"))


def request(**kw):
    base = {
        "request_id": "r1", "task_id": "t1", "sample_id": "s1", "environment": "synthetic", "decision_time_ns": T, "issued_at_ns": T, "deadline_ns": T + 100,
        "model": ModelRef("fixture", "syn-1"), "prompt_version": "p1", "snapshot_id": "snap-1", "permission_digest": "none",
        "messages": (Message("user", (Text("距门槛差 5", ("synthetic",), ("E1",)),)),), "question": BINARY,
    }
    return GenerationRequest(**(base | kw))


def result(req=None, status="ok", **kw):
    req = req or request()
    base = {"started_at_ns": T, "completed_at_ns": T + 10}
    if status == "ok":
        base["forecast"] = Forecast(BINARY.digest(), probabilities=(0.6, 0.4), evidence_ids=("E1",))
    return GenerationResult.of(req, status, **(base | kw))


@pytest.mark.parametrize("states", [("yes",), ("a", "a"), ("a", "")])
def test_state_table_is_exhaustive_and_unique(states):
    with pytest.raises(ValueError, match="状态"):
        Question("E", "d", "r", T, states)


def test_binary_positive_state_is_fixed_by_position_and_changes_the_digest():
    flipped = dataclasses.replace(BINARY, states=("no", "yes"))
    assert BINARY.states[0] == "yes" and flipped.digest() != BINARY.digest()


@pytest.mark.parametrize("p", [(0.6, 0.5), (1.1, -0.1), (math.nan, 1.0), (0.33, 0.33, 0.33), (math.inf, 0.0), ()])
def test_probabilities_must_be_a_distribution(p):
    with pytest.raises(ValueError):
        Forecast("q", probabilities=p)


@pytest.mark.parametrize("kw", [{}, {"probabilities": (1.0, 0.0), "choice": "yes"}, {"choice": "yes", "abstain_reason": "x"}, {"abstain_reason": ""}])
def test_a_forecast_is_exactly_one_of_distribution_vote_or_abstention(kw):
    with pytest.raises(ValueError, match="恰"):
        Forecast("q", **kw)


def test_forecast_is_checked_against_its_own_question():
    Forecast(BUCKETS.digest(), probabilities=(0.1, 0.2, 0.6, 0.1)).check(BUCKETS)
    with pytest.raises(ValueError, match="问题"):
        Forecast(BINARY.digest(), probabilities=(0.5, 0.5)).check(BUCKETS)
    with pytest.raises(ValueError, match="状态"):
        Forecast(BUCKETS.digest(), probabilities=(0.5, 0.5)).check(BUCKETS)
    with pytest.raises(ValueError, match="状态"):
        Forecast(BUCKETS.digest(), choice="43to44").check(BUCKETS)


def test_every_piece_of_content_names_its_source():
    with pytest.raises(ValueError, match="来源"):
        Text("x", ())
    with pytest.raises(ValueError, match="来源"):
        ToolResult("c1", "book", "{}", ())


def test_sources_and_evidence_are_the_union_over_the_request():
    req = request(system=Text("你是预测员", ("prompt",)), messages=(
        Message("user", (Text("a", ("synthetic",), ("E1",)),)),
        Message("assistant", (ToolCall("c1", "book", "{}"),)),
        Message("tool", (ToolResult("c1", "book", "{}", ("kalshi_book",), ("E2",)),)),
    ))
    assert req.sources == ("kalshi_book", "prompt", "synthetic") and req.evidence_ids == ("E1", "E2")
    assert result(req).sources == req.sources  # 结果继承全部来源限制，转发给别家之前据此重新判定


@pytest.mark.parametrize(
    "kw, message",
    [
        ({"issued_at_ns": T - 1}, "时刻"),
        ({"deadline_ns": T - 1}, "时刻"),
        ({"deadline_ns": T + 901}, "期限"),
        ({"messages": ()}, "不完整"),
        ({"sample_id": ""}, "不完整"),
        ({"response_schema": "{}"}, "输出"),
        ({"tools": (ToolSpec("a", "d", "{}"), ToolSpec("a", "d", "{}"))}, "重名"),
        ({"round": -1}, "轮次"),
    ],
)
def test_bad_requests_are_refused(kw, message):
    with pytest.raises(ValueError, match=message):
        request(**kw)


def test_messages_hold_only_what_their_role_may_say():
    with pytest.raises(ValueError, match="角色"):
        Message("user", (ToolCall("c", "n", "{}"),))
    with pytest.raises(ValueError, match="角色"):
        Message("tool", (Text("x", ("s",)),))
    with pytest.raises(ValueError, match="角色"):
        Message("user", (Text("x", ("s",)),), native=Native("anthropic", "[]"))


def test_digest_isolates_runs_but_ignores_hidden_native_state():
    """快照、权限、模型、提示、轮次、成员任一不同都不能共用缓存；重放时没有隐藏推理，请求仍须对得上。"""
    base = request()
    changes = ({"snapshot_id": "x"}, {"permission_digest": "x"}, {"model": ModelRef("fixture", "syn-2")}, {"prompt_version": "p2"}, {"round": 1}, {"agent_id": "b"},
               {"task_id": "x"}, {"environment": "replay"}, {"decision_time_ns": T - 1}, {"sampling": Sampling(temperature=0.5)}, {"exploratory": True})
    digests = {request(**c).digest() for c in changes} | {base.digest()}
    assert len(digests) == len(changes) + 1
    assert request(request_id="r2", issued_at_ns=T + 5).digest() == base.digest()
    turn = (Text("t", ("synthetic",)), ToolCall("c", "n", "{}"))
    tail = Message("tool", (ToolResult("c", "n", "{}", ("synthetic",)),))
    hidden = request(messages=(*base.messages, Message("assistant", turn, native=Native("anthropic", '[{"type":"thinking"}]')), tail))
    assert hidden.digest() == request(messages=(*base.messages, Message("assistant", turn), tail)).digest()


def test_native_state_never_shows_up_in_printed_or_logged_records():
    r = result(status="tool_calls", tool_calls=(ToolCall("c", "n", "{}"),), native=Native("anthropic", "SECRET-THOUGHT"))
    assert "SECRET-THOUGHT" not in repr(r) + str(r.record())


@pytest.mark.parametrize("provider", ["fixture", "anthropic"])
def test_restored_records_cannot_smuggle_native_output(provider):
    hidden = {"native": {"kind": "Native", "provider": provider, "payload": "[]"}}
    asked = result(status="tool_calls", tool_calls=(ToolCall("c", "n", "{}"),), native=Native("fixture", "[]"))
    assert restored(asked) == asked and restored(asked).native is None
    for r in (asked, result(), result(status="denied", reason="x", attempts=0)):
        for extra in (hidden, {"native": None}, {"未知字段": 1}):
            with pytest.raises(ValueError, match="字段"):
                restored(r, **extra)
    for kw in ({}, {"status": "denied", "reason": "x", "attempts": 0}, {"status": "refused", "reason": "x"}):
        with pytest.raises(ValueError, match="原生"):  # 只在工具循环内交接
            result(**kw, native=Native("fixture", "[]"))


def test_late_tool_request_is_not_dispatched_whether_first_or_reused():
    asked = {"status": "tool_calls", "tool_calls": (ToolCall("c", "n", "{}"),)}
    with pytest.raises(ValueError, match="截止"):
        result(**asked, completed_at_ns=T + 101)
    r = result(**asked, completed_at_ns=T + 100)
    with pytest.raises(ValueError, match="截止"):
        restored(r, completed_at_ns=T + 101, available_at_ns=T + 101).check(request())
    used = r.reuse(request(issued_at_ns=T + 1))
    assert (used.status, used.tool_calls) == ("late", ())


def test_tool_calls_are_an_intermediate_state_not_a_prediction():
    with pytest.raises(ValueError, match="工具"):
        result(tool_calls=(ToolCall("c", "n", "{}"),))
    with pytest.raises(ValueError, match="工具"):
        result(status="tool_calls")
    assert not result(status="tool_calls", tool_calls=(ToolCall("c", "n", "{}"),)).final


@pytest.mark.parametrize("status", FAILURES)
def test_failures_carry_a_reason_and_no_forecast(status):
    with pytest.raises(ValueError, match="原因"):
        result(status=status)
    with pytest.raises(ValueError, match="预测"):
        result(status=status, reason="x", forecast=Forecast(BINARY.digest(), choice="yes"))
    assert result(status=status, reason="x").final


def test_abstention_has_its_own_status():
    stay = Forecast(BINARY.digest(), abstain_reason="证据不足")
    assert result(status="abstained", forecast=stay).forecast.probabilities is None
    with pytest.raises(ValueError, match="弃权"):
        result(forecast=stay)
    with pytest.raises(ValueError, match="弃权"):
        result(status="abstained", forecast=Forecast(BINARY.digest(), probabilities=(0.5, 0.5)))


def test_ok_needs_the_output_the_request_asked_for():
    with pytest.raises(ValueError, match="预测"):
        result(forecast=None, text="大约六成")
    with pytest.raises(ValueError, match="问题"):
        result(forecast=Forecast(BUCKETS.digest(), choice="lt40"))
    assert result(request(question=None), forecast=None, text="好").text == "好"


def test_late_answers_cannot_be_reported_as_ok():
    """余 10 秒时开始、12 秒后才返回的预测不能用于该合约。"""
    with pytest.raises(ValueError, match="截止"):
        result(completed_at_ns=T + 101)
    assert result(status="late", reason="deadline", completed_at_ns=T + 101).forecast is None


def test_backfill_keeps_real_clock_and_measures_latency_from_the_decision():
    """历史补算的完成时刻如实记录，可用时刻按真实耗时从当时起算，并始终带探索标记。"""
    later = T * 50
    req = request(exploratory=True, issued_at_ns=T + 20)
    r = result(req, started_at_ns=later, completed_at_ns=later + 30)
    assert (r.completed_at_ns, r.available_at_ns, r.exploratory) == (later + 30, T + 50, True)
    with pytest.raises(ValueError, match="截止"):
        result(req, started_at_ns=later, completed_at_ns=later + 81)


def test_forward_answers_become_available_when_they_really_finish():
    assert result().available_at_ns == T + 10
    with pytest.raises(ValueError, match="时刻"):
        result(started_at_ns=T - 1)  # 前向运行不可能在发出之前开始


def test_unknown_usage_and_version_stay_unknown():
    r = result()
    assert (r.usage, r.cost_microusd, r.served_version) == (None, None, None)
    assert Usage(None, 5).total is None and Usage(3, 5).total == 8


def test_effort_is_limited_to_levels_every_vendor_has():
    with pytest.raises(ValueError, match="力度"):
        Sampling(effort="max")


def test_default_limits_allow_no_spending():
    assert Limits().max_cost_microusd == 0
    with pytest.raises(ValueError, match="上限"):
        Limits(max_attempts=0)


def test_record_round_trips():
    r = result(usage=Usage(3, 5), cost_microusd=0, served_version="v")
    assert GenerationResult.from_record(r.record()) == r


def restored(r, **changes):
    """改动封存记录后再恢复，相当于记录被篡改或写错。"""
    return GenerationResult.from_record(r.record() | changes)


@pytest.mark.parametrize("change", [
    {"completed_at_ns": T + 101}, {"available_at_ns": T + 5}, {"available_at_ns": T + 11}, {"started_at_ns": T + 11}, {"started_at_ns": T - 1}, {"issued_at_ns": T + 5},
])  # fmt: skip
def test_restored_clocks_must_agree_with_each_other(change):
    with pytest.raises(ValueError, match="时刻"):
        restored(result(), **change)


@pytest.mark.parametrize("change", [{"request_id": "x"}, {"task_id": "x"}, {"sample_id": "x"}, {"agent_id": "x"}, {"round": 1}, {"request_digest": "x"}, {"sources": ["x"]},
                                    {"model": {"kind": "ModelRef", "provider": "fixture", "model_id": "syn-2", "deployment": None, "pinned": False}}])  # fmt: skip
def test_restored_results_belong_to_exactly_one_request(change):
    with pytest.raises(ValueError, match="不属于"):
        restored(result(), **change).check(request())


def test_restored_late_answer_is_refused_even_with_consistent_clocks():
    late = restored(result(), completed_at_ns=T + 101, available_at_ns=T + 101)
    with pytest.raises(ValueError, match="截止"):
        late.check(request())
    restored(result(), completed_at_ns=T + 100, available_at_ns=T + 100).check(request())  # 恰好截止


def test_backfill_latency_cannot_be_forged():
    req = request(exploratory=True)
    r = result(req, started_at_ns=T * 50, completed_at_ns=T * 50 + 30)
    restored(r).check(req)
    for change in ({"available_at_ns": T + 10}, {"completed_at_ns": T * 50 + 101}, {"started_at_ns": T * 50 + 31}, {"exploratory": False}):
        with pytest.raises(ValueError, match="时刻"):
            restored(r, **change)
    with pytest.raises(ValueError, match="不属于"):  # 各时刻自洽，但发出时刻不是这个请求的
        restored(r, issued_at_ns=T - 20, available_at_ns=T + 10).check(req)


@pytest.mark.parametrize("exploratory", [False, True])
def test_reuse_keeps_the_origin_and_never_makes_an_answer_earlier(exploratory):
    first = request(exploratory=exploratory)
    r = result(first)
    for issued, available in ((T, T + 10), (T + 5, T + 15), (T + 20, T + 30), (T + 90, T + 100)):
        again = request(request_id="r2", issued_at_ns=issued, exploratory=exploratory)
        with pytest.raises(ValueError, match="不属于"):
            r.check(again)
        used = r.reuse(again)
        assert (used.status, used.request_id, used.issued_at_ns, used.available_at_ns) == ("ok", "r2", issued, available)
        assert (used.origin.request_id, used.origin.issued_at_ns, used.completed_at_ns) == ("r1", T, T + 10)
        restored(used).check(again)
        assert used.reuse(first).origin == used.origin
        with pytest.raises(ValueError, match="时刻"):
            restored(used, available_at_ns=available - 1)


def test_reuse_past_the_deadline_is_late_and_other_requests_cannot_reuse():
    used = result().reuse(request(issued_at_ns=T + 91))
    assert (used.status, used.forecast) == ("late", None)
    with pytest.raises(ValueError, match="不属于"):
        result().reuse(request(sample_id="s2"))


@pytest.mark.parametrize("exploratory", [False, True])
def test_reused_results_cannot_claim_an_impossible_origin(exploratory):
    """相同内容的请求共用决策与截止，原请求不可能在这之外发出。"""
    first, again = request(exploratory=exploratory), request(request_id="r2", issued_at_ns=T + 20, exploratory=exploratory)
    clocks = {"started_at_ns": T + 200, "completed_at_ns": T + 210} if exploratory else {}
    used = result(first, **clocks).reuse(again)
    restored(used).check(again)
    assert restored(used).reuse(again) == used
    origin = used.record()["origin"]
    for issued in (T - 1, *([T + 101] if exploratory else [])):
        bad = {"origin": origin | {"issued_at_ns": issued}} | ({"available_at_ns": max(issued + 10, T + 30)} if exploratory else {})
        for use in (GenerationResult.check, GenerationResult.reuse):
            with pytest.raises(ValueError, match="原请求"):
                use(restored(used, **bad), again)
        direct = restored(result(first, **clocks), issued_at_ns=issued, **({"available_at_ns": issued + 10} if exploratory else {}))
        with pytest.raises(ValueError, match="原请求"):
            direct.reuse(again)
    for blank in BLANKS:
        with pytest.raises(ValueError, match="标识"):
            restored(used, origin=origin | {"request_id": blank})
        with pytest.raises(ValueError, match="标识"):
            restored(result(first, **clocks), request_id=blank)


def test_failures_keep_a_possible_origin_too():
    again = request(request_id="r2", issued_at_ns=T + 20)
    used = result(status="refused", reason="safety").reuse(again)
    with pytest.raises(ValueError, match="原请求"):
        restored(used, origin=used.record()["origin"] | {"issued_at_ns": T - 1}).check(again)


@pytest.mark.parametrize("cited", [(), ("E2",), ("E1", "E2")])
def test_predictions_must_rest_on_visible_evidence(cited):
    r = Forecast(BINARY.digest(), probabilities=(0.6, 0.4), evidence_ids=cited)
    with pytest.raises(ValueError, match="证据"):
        result(forecast=r)
    with pytest.raises(ValueError, match="证据"):
        restored(result(), forecast=result().record()["forecast"] | {"evidence_ids": list(cited)}).check(request())
    with pytest.raises(ValueError, match="预测"):
        result(status="no_evidence", reason="x", forecast=r)


BLANKS = ["", " ", "\n\t", "\u3000"]


@pytest.mark.parametrize("blank", BLANKS)
def test_blank_identifiers_are_neither_evidence_nor_sources(blank):
    """请求与预测写着同一个空白标识时，包含关系成立，却没有可追溯的证据。"""
    for ids in ((blank,), ("E1", blank)):
        for make in (
            lambda: Text("x", ("s",), ids), lambda: Text("x", ids), lambda: ToolResult("c", "n", "{}", ("s",), ids), lambda: ToolResult("c", "n", "{}", ids),
            lambda: Forecast(BINARY.digest(), probabilities=(0.6, 0.4), evidence_ids=ids), lambda: restored(result(), sources=list(ids)),
            lambda: restored(result(), forecast=result().record()["forecast"] | {"evidence_ids": list(ids)}),
        ):  # fmt: skip
            with pytest.raises(ValueError, match="空白"):
                make()
    assert restored(result()).forecast.evidence_ids == ("E1",)
    Text("x", ("s",)), ToolResult("c", "n", "{}", ("s",))  # 没有证据用空元组
    restored(result(status="abstained", forecast=Forecast(BINARY.digest(), abstain_reason="不足"))).check(request())


@pytest.mark.parametrize("field", ["request_id", "task_id", "sample_id", "environment", "prompt_version", "snapshot_id", "permission_digest", "agent_id"])
def test_request_identifiers_cannot_be_blank(field):
    for blank in BLANKS:
        with pytest.raises(ValueError, match="不完整"):
            request(**{field: blank})


def test_optional_evidence_still_has_to_exist():
    free = request(require_evidence=False)
    result(free, forecast=Forecast(BINARY.digest(), probabilities=(0.6, 0.4)))
    with pytest.raises(ValueError, match="证据"):
        result(free, forecast=Forecast(BINARY.digest(), probabilities=(0.6, 0.4), evidence_ids=("E2",)))
    with pytest.raises(ValueError, match="证据"):
        result(status="abstained", forecast=Forecast(BINARY.digest(), abstain_reason="不足", evidence_ids=("E2",)))


@pytest.mark.parametrize("change", [{"cost_microusd": -1}, {"attempts": -1}, {"retry_after_ns": -1}])
def test_amounts_cannot_be_negative(change):
    for make in (lambda: result(**change), lambda: restored(result(), **change)):
        with pytest.raises(ValueError, match="负"):
            make()


@pytest.mark.parametrize("counts", [(-1, 5), (5, -1), (5, 5, -1), (5, 5, 0, -1), (5, 5, 6), (5, 5, 0, 6)])
def test_usage_parts_cannot_be_negative_or_exceed_the_whole(counts):
    with pytest.raises(ValueError):
        Usage(*counts)
    names = ("input_tokens", "output_tokens", "cached_input_tokens", "reasoning_tokens")
    with pytest.raises(ValueError):
        restored(result(usage=Usage(5, 5)), usage=result(usage=Usage(5, 5)).record()["usage"] | dict(zip(names, counts, strict=False)))


def test_usage_boundaries_and_unknown_values_round_trip():
    for usage in (Usage(5, 5, 5, 5), Usage(0, 0, 0, 0), Usage(None, None, 3, 3), Usage(5, None, None, 9)):
        r = result(usage=usage)
        assert restored(r) == r


def test_zero_attempts_means_nothing_was_sent():
    r = result(status="denied", reason="llm_disabled", attempts=0)
    assert restored(r) == r
    for kw in ({}, {"status": "denied", "reason": "x", "cost_microusd": 1}, {"status": "denied", "reason": "x", "usage": Usage(1, 0)}):
        with pytest.raises(ValueError, match="没有发送"):
            result(**kw, attempts=0)


@pytest.mark.parametrize("usage", [Usage(5, None), Usage(None, 5), Usage(None, None, 5), Usage(None, None, None, 5), Usage(0, None, 0, 1)])
def test_unknown_total_does_not_hide_usage_without_sending(usage):
    denied = result(status="denied", reason="x", attempts=0)
    for make in (lambda: result(status="denied", reason="x", usage=usage, attempts=0), lambda: restored(denied, usage=result(usage=usage).record()["usage"])):
        with pytest.raises(ValueError, match="没有发送"):
            make()
    assert restored(result(usage=usage)).usage == usage  # 正常发送时，未知分项照常保留


@pytest.mark.parametrize("status", FAILURES)
def test_only_failures_before_sending_may_have_zero_attempts(status):
    if status in types.UNSENT:
        r = result(status=status, reason="x", attempts=0, usage=Usage(0, None))
        assert restored(r) == r
        for kw in ({"provider_request_id": "p"}, {"served_version": "v"}, {"retry_after_ns": 1}, {"text": "x"}):
            with pytest.raises(ValueError, match="没有发送"):
                result(status=status, reason="x", attempts=0, **kw)
        return
    for make in (lambda: result(status=status, reason="x", attempts=0), lambda: restored(result(status=status, reason="x"), attempts=0)):
        with pytest.raises(ValueError, match="没有发送"):
            make()


@pytest.mark.parametrize("blank", BLANKS)
def test_blank_reasons_and_votes_are_not_answers(blank):
    for kw in ({"abstain_reason": blank}, {"choice": blank}, {"abstain_reason": blank, "probabilities": (0.6, 0.4)}, {"choice": blank, "probabilities": (0.6, 0.4)}):
        with pytest.raises(ValueError):
            Forecast(BINARY.digest(), **kw)
    with pytest.raises(ValueError, match="原因"):
        result(status="refused", reason=blank)


def test_sum_tolerance_matches_the_model_interface():
    assert types.TOLERANCE == MODEL_TOLERANCE
    with pytest.raises(ValueError, match="之和"):
        Forecast("q", probabilities=(0.5, 0.5000005))
    Forecast("q", probabilities=(0.1, 0.2, 0.7))


def looped(*results, issued=T + 20, **kw):
    """宿主执行工具之后最后一次发送的请求。"""
    first = request()
    turn = Message("assistant", tuple(ToolCall(r.call_id, r.name, "{}") for r in results))
    return dataclasses.replace(first, messages=(*first.messages, turn, Message("tool", results)), issued_at_ns=issued, **kw)


def test_tool_evidence_counts_only_when_the_host_ran_the_tool():
    last = looped(ToolResult("c1", "book", "{}", ("kalshi_book",), ("E2",)))
    told = Forecast(BINARY.digest(), probabilities=(0.6, 0.4), evidence_ids=("E2",))
    r = dataclasses.replace(result(last, forecast=told, started_at_ns=T + 20, completed_at_ns=T + 30), tool_evidence=(("E2", "kalshi_book"),))
    r.check(request(), last)
    assert r.sources == ("kalshi_book", "synthetic")
    with pytest.raises(ValueError, match="不属于|工具证据"):
        r.check(request())
    with pytest.raises(ValueError, match="工具证据"):
        dataclasses.replace(r, tool_evidence=(("E2", "synthetic"),)).check(request(), last)


@pytest.mark.parametrize("change", [{"permission_digest": "x"}, {"sample_id": "x"}, {"require_evidence": False}, {"deadline_ns": T + 200}, {"issued": T - 1, "decision_time_ns": T - 1}])
def test_last_request_may_only_continue_the_conversation(change):
    last = looped(ToolResult("c1", "book", "{}", ("s",)), **change)
    assert not last.extends(request())
    with pytest.raises(ValueError, match="延续"):
        result(request()).check(request(), last)
    assert not dataclasses.replace(request(), messages=(*request().messages, Message("user", (Text("夹带", ("x",), ("E3",)),)))).extends(request())


def test_no_vendor_sdk_network_account_or_label_imports():
    """整个包只用标准库里与网络无关的部分，也不导入账户、下单与标签模块。"""
    names = set()
    for path in Path(types.__file__).parent.rglob("*.py"):
        for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names |= {n.module} if isinstance(n, ast.ImportFrom) else {a.name for a in n.names} if isinstance(n, ast.Import) else set()
    allowed = {"__future__", "collections", "concurrent", "dataclasses", "functools", "hashlib", "json", "math", "os", "pathlib", "sqlite3", "sys", "tempfile", "threading", "types", "typing", "kqr"}
    assert {n.split(".")[0] for n in names} <= allowed
    assert {".".join(n.split(".")[:2]) for n in names if n.startswith("kqr")} <= {"kqr.core", "kqr.llm"}
