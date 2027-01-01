"""账本：进程在任何一步被杀掉，重启后都不重发、不少算；问过的给回原结果。全部离线，价格与答案为虚构。

本文件也当作脚本运行：`python tests/test_llm_ledger.py 账本 在哪一步退出`，在子进程里真的退出，不经过任何清理。
"""

import json
import os
import sqlite3
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest
from test_llm_gate import FAILED, FORECAST, GPT, LATER, OK, Bench, answer, call, explode, live, policy

from kqr.llm.budget import Budget, Caps
from kqr.llm.ledger import Ledger
from kqr.llm.types import Limits, RecordFault
from kqr.llm.wire import NotSent

ASK = {"model": GPT, "limits": Limits(max_attempts=2, max_cost_microusd=10**9)}
STAGES = ["before_send", "in_flight", "answered", "waiting", "sealed", "settled", "finished"]


def opened(path, may_store=lambda sources: True, **kw):
    return Ledger(path, may_store, **kw)


def spent(bench):
    t = bench.budget.total
    return t.requests, t.tokens, t.cost_microusd, t.concurrency


def die_at(stage, path):
    """问一次，走到 stage 就让进程立刻消失。"""
    b = live(*([LATER, OK] if stage == "waiting" else [OK]), ledger=opened(path, create=True))

    def die(*_, **__):
        os._exit(9)

    def after(target, name):
        real = getattr(target, name)
        setattr(target, name, lambda *a, **kw: (real(*a, **kw), die()))

    write = b.gate.write
    if stage == "before_send":
        b.gate.write = die
    elif stage == "in_flight":
        b.left[0] = None
        b.gate.generators["online"] = lambda: type("Cut", (), {"generate": die})()
    elif stage == "answered":
        b.gate.ledger.settle = die
    elif stage == "waiting":
        b.gate.sleep = die
    elif stage == "sealed":
        after(b.gate.ledger, "settle")
    elif stage == "settled":
        b.gate.write = lambda line: die() if '"kind":"call"' in line else write(line)
    else:
        after(b.gate.ledger, "finish")
    b.ask(**ASK)


@pytest.mark.parametrize("stage", STAGES)
def test_a_killed_process_never_sends_again_nor_forgets_the_reservation(stage, tmp_path):
    path = tmp_path / "llm.db"
    run = subprocess.run([sys.executable, __file__, str(path), stage], env=os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)}, capture_output=True, text=True)
    assert run.returncode == 9, run.stderr
    ledger = opened(path)
    waiting, known = ledger.unreconciled(), stage in ("sealed", "settled", "finished")
    assert [a.state for a in waiting] == ([] if known else ["unknown" if stage == "waiting" else "open"])
    b = live(ledger=ledger)  # 没有准备任何响应，一发就报错
    b.gate.generators["online"] = explode
    was = spent(b)
    assert was == ((1, 10, 10, 0) if known else (1, waiting[0].tokens, waiting[0].cost_microusd, 0)) and was[2] > 0
    r = b.ask(**ASK)
    if stage == "finished":
        assert (r.status, r.attempts, r.cost_microusd) == ("ok", 1, 10)
    else:
        assert (r.status, r.reason, r.attempts, r.usage, r.cost_microusd) == ("outcome_unknown", "interrupted", 1, None, None)
    assert b.audit("send") == [] and len(b.audit("recalled")) == 1 and spent(b) == was
    ledger.close()
    again = live(ledger=opened(path)).ask(**ASK)  # 再重启一次，结论不变
    assert again == r


@pytest.mark.parametrize("outcomes", [[OK], [LATER, OK], [FAILED, OK], [NotSent("x"), OK], [LATER, LATER]], ids=["ok", "busy_ok", "failed_ok", "unsent_ok", "busy"])
def test_a_restart_returns_the_same_answer_and_the_same_totals(outcomes, tmp_path):
    first = live(*outcomes, ledger=opened(tmp_path / "x", create=True))
    was = first.ask(**ASK)
    first.gate.ledger.close()
    second = live(OK, ledger=opened(tmp_path / "x"))
    assert spent(second) == spent(first) and second.budget.spent("s") == first.budget.spent("s")
    assert second.ask(**ASK) == was == second.ask(**ASK) and len(second.left) == 1
    second.gate.ledger.close()
    third = live(OK, ledger=opened(tmp_path / "x"))
    with pytest.raises(ValueError, match="完全相同"):
        third.ask(**ASK, issued_at_ns=101)


def test_a_recalled_answer_still_needs_todays_permission(tmp_path):
    """重启后总开关关了，或模型撤回了批准，账本里有答案也不给。"""
    first = live(OK, ledger=opened(tmp_path / "x", create=True))
    first.ask(**ASK)
    first.gate.ledger.close()
    b = live(ledger=opened(tmp_path / "x"))
    b.gate.policy = replace(b.policy, online_models=frozenset())
    assert b.ask(**ASK).reason == "online_not_enabled"


def test_caps_cover_what_earlier_processes_spent(tmp_path):
    first = live(OK, ledger=opened(tmp_path / "x", create=True))
    first.ask(**ASK)
    first.gate.ledger.close()
    b = live(OK, ledger=opened(tmp_path / "x"))
    b.budget.caps = (("experiment", Caps(1, 10**7, 10**9)), ("sample", Caps(50, 10**7, 10**9)))
    assert b.ask(**ASK, request_id="r2").reason == "experiment_requests" and len(b.left) == 1


def test_a_refusal_before_anything_was_sent_is_not_remembered(tmp_path):
    first = live(OK, ledger=opened(tmp_path / "x", create=True))
    first.budget.caps = (("experiment", Caps()), ("sample", Caps()))
    assert first.ask(**ASK).status == "budget_exhausted"
    first.gate.ledger.close()
    assert live(OK, ledger=opened(tmp_path / "x")).ask(**ASK).status == "ok"


def test_content_that_may_not_be_stored_is_not_sent_again_either(tmp_path):
    path = tmp_path / "x"
    first = live(OK, ledger=opened(path, lambda sources: False, create=True))
    assert first.ask(**ASK).status == "ok"
    first.gate.ledger.close()
    assert b"rationale" not in path.read_bytes()
    b = live(OK, ledger=opened(path))
    r = b.ask(**ASK)
    assert (r.status, r.reason, len(b.left)) == ("replay_missing", "content_withheld", 1)


@pytest.mark.parametrize("step", ["send", "settle", "finish", "recall", "may_store"])
def test_a_ledger_that_cannot_be_written_stops_everything(step, tmp_path):
    ledger = opened(tmp_path / "x", create=True)
    b = live(OK, OK, ledger=ledger)

    def fail(*_, **__):
        raise OSError("含有原文的说明")

    setattr(ledger, step, fail)
    with pytest.raises(RecordFault) as e:
        b.ask(**ASK)
    assert "原文" not in "".join(traceback.format_exception(e.value))
    with pytest.raises(RecordFault):
        b.ask(**ASK, request_id="r2")
    sent = step not in ("send", "recall")
    assert len(b.left) == 2 - sent and spent(b)[0] == sent and spent(b)[3] == 0


def test_a_send_that_was_never_released_leaves_nothing_behind(tmp_path):
    """账本写下之后，发送审计写不下去：确知没有发出，预留退回，重启后可以再问，内容不同也可以。"""
    b = live(OK, ledger=opened(tmp_path / "x", create=True))
    b.gate.write = explode
    with pytest.raises(RecordFault):
        b.ask(**ASK)
    b.gate.ledger.close()
    again = live(OK, ledger=opened(tmp_path / "x"))
    assert spent(again) == (0, 0, 0, 0) and again.ask(**ASK, issued_at_ns=101).status == "ok"


def test_online_needs_a_ledger_and_replay_leaves_it_alone(tmp_path):
    b = live(OK)
    b.gate.ledger = None
    assert (b.ask(**ASK).reason, len(b.left)) == ("ledger_missing", 1)
    ledger = opened(tmp_path / "x", create=True)
    Bench(rules=policy(mode="replay"), ledger=ledger)
    assert ledger.attached is False


def test_only_one_process_and_one_gate_may_hold_it(tmp_path):
    ledger = opened(tmp_path / "x", create=True)
    with pytest.raises(ValueError, match="另一个进程"):
        opened(tmp_path / "x")
    live(ledger=ledger)
    with pytest.raises(ValueError, match="另一个 Gate"):
        live(ledger=ledger)


def test_a_missing_replaced_or_damaged_file_is_never_started_over(tmp_path):
    path = tmp_path / "x"
    with pytest.raises(ValueError, match="不存在"):
        opened(path)
    opened(path, create=True).close()
    with pytest.raises(FileExistsError):
        opened(path, create=True)
    for content in (b"", b"not a database" * 100, path.read_bytes()[:5000]):
        other = tmp_path / "y"
        other.write_bytes(content)
        with pytest.raises(ValueError, match="账本"):
            opened(other)


def test_unknown_amounts_are_released_only_by_a_written_reconciliation(tmp_path):
    first = live(LATER, LATER, ledger=opened(tmp_path / "x", create=True))
    first.ask(**ASK)
    with pytest.raises(ValueError, match="Gate"):
        first.gate.ledger.reconcile(1, 0, 0, "账单")
    first.gate.ledger.close()
    ledger = opened(tmp_path / "x")
    one, two = ledger.unreconciled()
    for bad in ((-1, 0, "账单"), (0, 0, " ")):
        with pytest.raises(ValueError, match="依据"):
            ledger.reconcile(one.id, *bad)
    ledger.reconcile(one.id, 7, 3, "合成账单第 1 行")
    with pytest.raises(ValueError, match="已经结清"):
        ledger.reconcile(one.id, 7, 3, "合成账单第 1 行")
    assert ledger.unreconciled() == [two]
    b = live(OK, ledger=ledger)
    assert spent(b) == (2, 7 + two.tokens, 3 + two.cost_microusd, 0)
    assert b.ask(**ASK).status == "rate_limited" and len(b.left) == 1  # 对账不等于重发


def test_every_attempt_of_a_tool_loop_belongs_to_the_one_prediction(tmp_path):
    b = Bench(call(), answer("F1"), ledger=opened(tmp_path / "x", create=True))
    was = b.ask(tools=(FORECAST.spec,))
    b.gate.ledger.close()
    again = Bench(ledger=opened(tmp_path / "x"))
    r = again.ask(tools=(FORECAST.spec,))
    assert r == was and r.tool_evidence and spent(again)[0] == 2 and json.loads(again.lines[0])["kind"] == "recalled"


def test_many_predictions_from_many_threads_add_up(tmp_path):
    n = 200
    b = Bench(*[answer() for _ in range(n)], ledger=opened(tmp_path / "x", create=True))
    b.gate.budget = b.budget = Budget(Caps(n, 10**9, 0, 4), Caps(n, 10**9, 0, 4))
    with ThreadPoolExecutor(8) as pool:
        was = list(pool.map(lambda i: b.ask(request_id=f"r{i}", sample_id=f"s{i % 3}"), range(n)))
    b.gate.ledger.close()
    again = Bench(ledger=opened(tmp_path / "x"))
    assert spent(again) == spent(b) and {k: v for k, v in again.budget.samples.items()} == b.budget.samples
    assert [again.ask(request_id=f"r{i}", sample_id=f"s{i % 3}") for i in range(n)] == was
    db = sqlite3.connect(tmp_path / "x", timeout=0)
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        db.execute("SELECT * FROM attempts").fetchall()


if __name__ == "__main__":
    die_at(sys.argv[2], Path(sys.argv[1]))
