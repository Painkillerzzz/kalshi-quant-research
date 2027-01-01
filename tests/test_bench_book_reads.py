"""读盘开销的度量：数得对，且不泄露市场代码。"""

import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from test_book import M1, M2, Books, S, store  # noqa: F401

spec = importlib.util.spec_from_file_location("bench_book_reads", Path(__file__).parents[1] / "tools/bench_book_reads.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def library(store, second="10.00"):  # noqa: F811
    t = Books().open(0)
    for i, (m, size) in enumerate(((M1, "10.00"), (M2, second))):
        t.snap(1 + i, 1 + i, m=m, levels={"yes": [["0.4000", size]], "no": [["0.5000", "5.00"]]})
    t.trade(6, "a", 1)
    return store(t).root


def test_shared_files_are_counted_once_per_read(store):  # noqa: F811
    root = library(store)
    start, markets = tool.busiest(json.loads((root / "manifest.json").read_text())["markets"], 8)
    assert markets == sorted((M1, M2))
    instants = [start + 20 * S, start + 30 * S]
    one, alone = tool.scenario(root, markets[:1], instants)
    two, both = tool.scenario(root, markets, instants)
    assert alone[0] == both[0] != both[1]
    assert one["hot"]["file_reads"] == two["hot"]["file_reads"] == 0 and one["hot_same"] and two["hot_same"]
    assert one["cold"]["read_bytes"] == one["cold"]["distinct_bytes"] > 0
    assert two["cold"]["read_bytes"] > two["cold"]["distinct_bytes"] >= one["cold"]["distinct_bytes"]  # 共用的文件各读一遍


def test_the_report_names_no_market(store, capsys):  # noqa: F811
    assert tool.main(["--books", str(library(store)), "--instants", "2", "--repeat", "2"]) == 0
    text = capsys.readouterr().out
    said = json.loads(text)
    assert said["as_expected"] and len(said["multi"]["cold"]["ms"]) == 2 and said["multi"]["cold"]["read_bytes"] > 0
    assert M1 not in text and M2 not in text


def test_an_unusable_library_is_refused(tmp_path):
    assert tool.main(["--books", str(tmp_path)]) == 1


def swap(root, put):
    path = next(root.rglob("part-0.parquet"))
    path.parent.chmod(0o700)
    path.unlink()
    put(path)


def after_step(monkeypatch, nth, act):
    """第 nth 步返回之后做一次 act。步骤依次为 opening、single、multi、closing。返回已完成的步骤与所做的事。"""
    run, steps, done = tool.separately, [], []

    def separately(step, *task, **kw):
        out = run(step, *task, **kw)
        steps.append(step)
        if len(steps) == nth:
            act()
            done.append(nth)
        return out

    monkeypatch.setattr(tool, "separately", separately)
    return steps, done


def refused(capsys, root, *more):
    assert tool.main(["--books", str(root), "--instants", "2", "--repeat", "1", *more]) == 1
    said = capsys.readouterr()
    assert said.out == "" and str(root) not in said.err
    return said.err.removeprefix("输入不可用: ").strip()


def started(monkeypatch):
    made = []

    class Popen(subprocess.Popen):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            made.append(self)

    monkeypatch.setattr(subprocess, "Popen", Popen)
    return made


def test_another_valid_library_between_the_two_scenarios_gives_no_report(store, capsys, monkeypatch):  # noqa: F811
    root, other = library(store), library(store, "11.00")

    def act():
        root.rename(root.with_name("old"))
        shutil.copytree(other, root)

    steps, done = after_step(monkeypatch, 2, act)
    assert refused(capsys, root) == "运行期间库变了"
    assert steps == ["opening", "scenario", "scenario", "closing"] and done  # 都返回过，破坏也确实做了，不是提前失败


@pytest.mark.parametrize("put,why", [(lambda path: None, "FileNotFoundError"), (os.mkfifo, "StoreInvalid")], ids=["移走", "换成管道"])
def test_a_file_replaced_after_the_last_scenario_gives_no_report(store, capsys, monkeypatch, put, why):  # noqa: F811
    root = library(store)
    steps, done = after_step(monkeypatch, 3, lambda: swap(root, put))
    assert refused(capsys, root, "--timeout", "30") == f"末尾核对，{why}"
    assert steps == ["opening", "scenario", "scenario"] and done


def test_a_step_that_hangs_is_stopped_and_reaped(store, capsys, monkeypatch):  # noqa: F811
    """选定市场之后，其中一个文件换成没有写入方的管道，子进程打开时一直等。"""
    root, made = library(store), started(monkeypatch)
    after_step(monkeypatch, 1, lambda: swap(root, os.mkfifo))
    assert refused(capsys, root, "--timeout", "3") == "第 1 遍 single，超过 3 秒"
    assert len(made) == 2 and made[1].returncode is not None


def test_a_manifest_that_is_a_pipe_is_refused_at_once(store, capsys):  # noqa: F811
    root = library(store)
    (root / "manifest.json").unlink()
    os.mkfifo(root / "manifest.json")
    assert refused(capsys, root, "--timeout", "30") == "开始，StoreInvalid"


def test_a_failed_step_says_where_and_what_without_paths(store, capsys):  # noqa: F811
    root = library(store)
    swap(root, lambda path: path.write_bytes(b"?"))
    assert refused(capsys, root) == "第 1 遍 single，StoreInvalid"
