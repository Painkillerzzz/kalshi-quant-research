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
from kqr.llm.ledger import Ledger, seal
from kqr.llm.types import Limits, Message, Native, RecordFault, Text, _plain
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


def reopened(bench, *outcomes):
    """关掉 bench 的账本，像重启那样另开一个 Gate。"""
    bench.gate.ledger.close()
    return live(*outcomes, ledger=opened(bench.gate.ledger.path))


def interrupted(path):
    """一次已经发出、没有收回结果的请求。"""
    b = live(OK, ledger=opened(path, create=True))
    b.gate.generators["online"] = lambda: type("Cut", (), {"generate": lambda self, r: (_ for _ in ()).throw(KeyboardInterrupt)})()
    with pytest.raises(KeyboardInterrupt):
        b.ask(**ASK)
    return b


@pytest.mark.parametrize("block", [{"llm_enabled": False}, {"online_models": frozenset()}], ids=["switch", "model"])
@pytest.mark.parametrize("other", [{}, {"issued_at_ns": 101}, {"sample_id": "s9"}], ids=["same", "later", "another"])
def test_a_refusal_at_the_door_never_settles_an_earlier_interruption(block, other, tmp_path):
    """中断之后禁用再投、恢复批准再投：旧请求仍是中断，费用未知，预留不退，也不重发。"""
    b = interrupted(tmp_path / "x")
    held = spent(b)[2]
    b = reopened(b, OK)
    b.gate.policy = replace(b.policy, **block)
    refused = b.ask(**ASK | other)
    assert (refused.status, len(b.audit("denied"))) == ("denied", 1)
    assert [a.state for a in b.gate.ledger.unreconciled()] == ["open"] and b.gate.ledger.db.execute("SELECT done FROM predictions").fetchall() == [(0,)]
    b = reopened(b, OK)
    if other:
        with pytest.raises(ValueError, match="完全相同"):
            b.ask(**ASK | other)
        b = reopened(b, OK)
    r = b.ask(**ASK)
    assert (r.status, r.reason, r.attempts, r.cost_microusd, len(b.left)) == ("outcome_unknown", "interrupted", 1, None, 1)
    assert spent(b) == (1, held, held, 0)


def edit(path, sql, *args):
    db = sqlite3.connect(path)
    with db:
        db.execute(sql, args)
    db.close()


@pytest.mark.parametrize("fields", [("result",), ("result", "link"), ("result", "link", "seal")])
def test_an_answer_stored_under_another_request_is_refused(fields, tmp_path):
    """两次预测的结果互换了位置，哪怕连同核对信息一起换：停机，不当成本次的答案，也不发送。"""
    path = tmp_path / "x"
    b = live(OK, OK, ledger=opened(path, create=True))
    for i in ("1", "2"):
        b.ask(**ASK, request_id=f"r{i}", sample_id=f"s{i}")
    b.gate.ledger.close()
    db = sqlite3.connect(path)
    (one, two) = db.execute(f"SELECT {', '.join(fields)} FROM predictions ORDER BY request_id").fetchall()
    db.close()
    for i, row in (("r1", two), ("r2", one)):
        edit(path, f"UPDATE predictions SET {', '.join(f'{k} = ?' for k in fields)} WHERE request_id = ?", *row, i)
    b = live(OK, ledger=opened(path))
    with pytest.raises(RecordFault, match="账本"):
        b.ask(**ASK, request_id="r1", sample_id="s1")
    with pytest.raises(RecordFault, match="不再发送"):
        b.ask(**ASK, request_id="r3")
    assert len(b.left) == 1 and b.audit("send") == []


@pytest.mark.parametrize("wrong", [{"issued_at_ns": 99}, {"sources": ("syn:a",)}, {"tool_evidence": (("F1", "syn:other"),)}, {"tool_evidence": ()}, {"request_digest": "0" * 64}, {"sample_id": "s9"}, {"model": GPT}, {"agent_id": "z"}])
def test_an_answer_after_tools_is_checked_as_when_it_was_first_given(wrong, tmp_path):
    """工具循环的最后一轮不留正文，只留足以重新核对的关联；时刻、来源、工具证据或归属不符都拒绝。"""
    ask, path = {"tools": (FORECAST.spec,)}, tmp_path / "x"
    b = Bench(call(), answer("F1"), ledger=opened(path, create=True))
    asked, was = b.request(**ask), b.ask(**ask)
    b.gate.ledger.close()
    ledger = opened(path)
    assert ledger.recall(asked).result == was and was.tool_evidence == (("F1", "syn:wx"),)
    row = ledger.db.execute("SELECT link FROM predictions").fetchone()
    assert "输入" not in row[0] and "70" not in json.loads(row[0]).values()
    bad = json.dumps(was.record() | {k: _plain(v) for k, v in wrong.items()})
    ledger.close()
    edit(path, "UPDATE predictions SET result = ?, seal = ?", bad, seal(asked.fingerprint(), bad, row[0]))  # 连校验值也配好，只靠逐项核对拦下
    b = Bench(ledger=opened(path))
    with pytest.raises(RecordFault, match="账本"):
        b.ask(**ask)
    assert b.seen == []


@pytest.mark.parametrize("change", ["replace(result, '0.6', '0.7')", "NULL"])
def test_an_answer_altered_or_lost_in_the_file_is_refused(change, tmp_path):
    """概率被改、正文丢失，逐项核对看不出来，靠绑定值拦下；丢失的也不当成“不许留存”。"""
    b = live(OK, ledger=opened(tmp_path / "x", create=True))
    b.ask(**ASK)
    b.gate.ledger.close()
    edit(tmp_path / "x", f"UPDATE predictions SET result = {change}")
    with pytest.raises(RecordFault, match="账本"):
        live(ledger=opened(tmp_path / "x")).ask(**ASK)


LOSE = "DELETE FROM attempts WHERE request_id = 'r1'"
DAMAGE = {
    "all": LOSE, "one": LOSE + " AND id = (SELECT max(id) FROM attempts WHERE request_id = 'r1')", "sample": "UPDATE attempts SET sample_id = 's9' WHERE request_id = 'r1'",
    "cost": "UPDATE attempts SET cost_microusd = 0 WHERE request_id = 'r1'", "tokens": "UPDATE attempts SET tokens = tokens - 1 WHERE id = 1", "state": "UPDATE attempts SET state = 'reconciled' WHERE id = 1",
    "moved": "UPDATE attempts SET request_id = 'r0' WHERE request_id = 'r1'", "both": LOSE + "; DELETE FROM predictions WHERE request_id = 'r1'",
}  # fmt: skip


@pytest.mark.parametrize("damage", DAMAGE)
@pytest.mark.parametrize("case", ["single", "retry", "tools", "unknown", "withheld", "interrupted"])
def test_lost_or_altered_attempts_never_free_any_budget(case, damage, tmp_path):
    """丢掉全部或部分尝试、记错样本、费用归零：打开账本时就拒绝，不会带着少计的数目接管，更不会重发。"""
    path, ask = tmp_path / "x", ASK
    if case == "interrupted":
        b = interrupted(path)
    else:
        script = {"retry": [FAILED, OK], "unknown": [LATER, LATER]}.get(case, [OK])
        ledger = opened(path, lambda sources: case != "withheld", create=True)
        b, ask = (Bench(call(), answer("F1"), ledger=ledger), {"tools": (FORECAST.spec,)}) if case == "tools" else (live(*script, ledger=ledger), ASK)
        b.ask(**ask)
    b.gate.ledger.close()
    opened(path).close()  # 完好时可以打开
    sql, db = DAMAGE[damage], sqlite3.connect(path)
    before = list(db.iterdump())
    db.executescript(sql)
    changed = list(db.iterdump()) != before
    db.close()
    if not changed:
        assert (case, damage) == ("tools", "cost")  # 合成替身本来就是零费用
        return
    with pytest.raises(ValueError, match="账目对不上"):
        opened(path)


def test_a_settled_prediction_takes_no_more_attempts(tmp_path):
    b = live(OK, ledger=opened(tmp_path / "x", create=True))
    asked, was = b.request(**ASK), b.ask(**ASK)
    ledger = b.gate.ledger
    with pytest.raises(ValueError, match="已经了结"):
        ledger.send(asked, 100, 1, 1)
    with pytest.raises(ValueError, match="已经了结"):
        ledger.finish(asked, asked, was)
    assert ledger.recall(asked).attempts == 1


@pytest.mark.parametrize("name", [":memory:", "./:memory:", "sub/../:memory:", "file::memory:", "file:x?mode=memory", "file:x?mode=memory&cache=shared"])
def test_a_special_name_is_still_a_file_on_disk(name, tmp_path, monkeypatch):
    """SQLite 把这些名字当成内存库：须真的落在那个文件里，进程被杀后仍能恢复。"""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sub").mkdir()
    run = subprocess.run([sys.executable, str(Path(__file__).resolve()), name, "in_flight"], env=os.environ | {"PYTHONPATH": os.pathsep.join(map(os.path.abspath, sys.path))}, capture_output=True, text=True)
    assert run.returncode == 9, run.stderr
    b = live(OK, ledger=opened(name))
    assert Path(name).stat().st_size and spent(b)[2] > 0 and b.ask(**ASK).reason == "interrupted" and len(b.left) == 1


@pytest.mark.parametrize("amount", [3, 10**6])
def test_reconciling_and_taking_over_exclude_each_other(amount, tmp_path):
    """接管恰好插在对账动手之前：对账被拒，库不变。反过来先对完账，接管看到的就是新数目。"""
    b = reopened(interrupted(tmp_path / "x"))
    b.gate.ledger.close()
    ledger = opened(tmp_path / "x")
    (one,), lock, taken = ledger.unreconciled(), ledger.lock, []

    class Gap:
        def __enter__(self):
            if not taken:
                taken.append(None)
                taken[0] = ledger.attach()
            return lock.__enter__()

        def __exit__(self, *args):
            return lock.__exit__(*args)

    ledger.lock = Gap()
    with pytest.raises(ValueError, match="Gate"):
        ledger.reconcile(one.id, amount, amount, "合成账单")
    assert ledger.unreconciled() == [one] and taken == [[("s", 1, one.tokens, one.cost_microusd)]]
    ledger.close()
    ledger = opened(tmp_path / "x")
    ledger.reconcile(one.id, amount, amount, "合成账单")
    b = live(ledger=ledger)
    assert spent(b) == (1, amount, amount, 0) and b.budget.spent("s") == b.budget.total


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


def test_native_content_may_not_come_from_outside(tmp_path):
    """原生内容不进指纹，适配器却会读它，所以只许工具循环内部带。"""
    b = live(OK, ledger=opened(tmp_path / "x", create=True))
    said = Message("assistant", (Text("旧话", ("syn:a",)),), Native("openai", "[]"))
    with pytest.raises(ValueError, match="原生"):
        b.ask(**ASK, messages=(*b.request().messages, said))
    assert len(b.left) == 1 and b.lines == [] and spent(b) == (0, 0, 0, 0)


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
