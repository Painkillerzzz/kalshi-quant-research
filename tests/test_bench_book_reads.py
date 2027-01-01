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


@pytest.mark.parametrize("when", ["两次之间换成另一份有效的库", "全部跑完后移走一个文件"])
def test_a_library_that_changes_during_the_run_gives_no_report(store, capsys, monkeypatch, when):  # noqa: F811
    """两次查询须出自同一份库，末尾的统计也是。报错不得带出路径。"""
    root, other, run, calls = library(store), library(store, "11.00"), tool.separately, []
    done = []

    def separately(*task, **kw):
        out = run(*task, **kw)
        calls.append(len(task[1]))
        if when.startswith("两次") and len(calls) == 1:
            root.rename(root.with_name("old"))
            shutil.copytree(other, root)
            done.append("换库")
        elif when.startswith("全部") and calls == [1, 2]:
            path = next(root.rglob("part-0.parquet"))
            path.parent.chmod(0o700)
            path.unlink()
            done.append("移走")
        return out

    monkeypatch.setattr(tool, "separately", separately)
    assert tool.main(["--books", str(root), "--instants", "2", "--repeat", "1"]) == 1
    said = capsys.readouterr()
    assert said.out == "" and str(root) not in said.err 
    assert calls == [1, 2] and len(done) == 1  # 两次情景都返回过，破坏也确实做了，不是提前失败


def started(monkeypatch):
    made = []

    class Popen(subprocess.Popen):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            made.append(self)

    monkeypatch.setattr(subprocess, "Popen", Popen)
    return made


def swap(root, put):
    path = next(root.rglob("part-0.parquet"))
    path.parent.chmod(0o700)
    path.unlink()
    put(path)


def test_a_run_that_hangs_is_stopped_and_reaped(store, capsys, monkeypatch):  # noqa: F811
    """其中一个文件换成没有写入方的管道，子进程打开时一直等。"""
    root, made = library(store), started(monkeypatch)
    swap(root, os.mkfifo)
    assert tool.main(["--books", str(root), "--instants", "2", "--timeout", "3"]) == 1
    said = capsys.readouterr()
    assert said.out == "" and said.err == "输入不可用: 第 1 遍 single，超过 3 秒\n"
    assert len(made) == 1 and made[0].returncode is not None


def test_a_failed_run_says_where_and_what_without_paths(store, capsys):  # noqa: F811
    root = library(store)
    swap(root, lambda path: path.write_bytes(b"?"))
    assert tool.main(["--books", str(root), "--instants", "2"]) == 1
    said = capsys.readouterr()
    assert said.out == "" and said.err == "输入不可用: 第 1 遍 single，StoreInvalid\n"
