"""并行测试入口：任何一个文件失败、没有用例或放错位置，整体都不能算通过。"""

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).parents[1] / "tools/run_tests.py"
GOOD = "def test_ok():\n    pass\n"
SKIPS = "import pytest\n@pytest.mark.skip\ndef test_marked():\n    pass\ndef test_inside():\n    pytest.skip()\n"
# 会话被提前结束，返回码为 0，最后一项本应失败却没有执行
CUT_SHORT = "import pytest\ndef test_first():\n    pass\ndef test_stop():\n    pytest.exit('stop', returncode=0)\ndef test_never_run():\n    assert False\n"


@pytest.mark.parametrize(("files", "code", "why"), [
    ({"test_a.py": GOOD, "test_b.py": GOOD}, 0, "2 个文件，收集 2 项，执行 2 项，跳过 0 项"),
    ({"test_a.py": GOOD, "test_b.py": SKIPS}, 0, "收集 3 项，执行 1 项，跳过 2 项"),
    ({"test_a.py": GOOD, "test_b.py": CUT_SHORT}, 1, "没有跑完 tests/test_b.py::test_never_run"),
    ({"test_a.py": GOOD, "test_b.py": "def test_bad():\n    assert False\n"}, 1, "失败：['test_b.py']"),
    ({"test_a.py": GOOD, "test_b.py": "x = 1\n"}, 1, "失败：['test_b.py']"),
    ({"test_a.py": GOOD, "test_b.py": "import os\nos._exit(3)\n"}, 1, "失败：['test_b.py']"),
    ({"test_a.py": GOOD, "test_b.py": "import os\ndef test_early():\n    os._exit(0)\n" + GOOD}, 1, "没有结束记录"),
    ({"test_a.py": GOOD, "sub/test_b.py": GOOD}, 1, "须直接放在 tests/ 下"),
    ({"test_a.py": GOOD, "b_test.py": GOOD}, 1, "须直接放在 tests/ 下"),
    ({}, 1, "须直接放在 tests/ 下"),
], ids=["all_pass", "skips", "cut_short", "one_fails", "no_cases", "crash", "early_zero_exit", "nested", "wrong_name", "empty"])  # fmt: skip
def test_only_a_complete_pass_counts(tmp_path, files, code, why):
    (tmp_path / "tools").mkdir()
    (tmp_path / "tests").mkdir()
    shutil.copy(TOOL, tmp_path / "tools")
    for name, text in files.items():
        (tmp_path / "tests" / name).parent.mkdir(exist_ok=True)
        (tmp_path / "tests" / name).write_text(text)
    r = subprocess.run([sys.executable, str(tmp_path / "tools/run_tests.py"), "2"], capture_output=True, text=True)
    assert r.returncode == code and why in r.stdout, r.stdout + r.stderr
    if code and "test_b.py" in files:
        assert "失败：['test_b.py']" in r.stdout


def load():
    spec = importlib.util.spec_from_file_location("run_tests", TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


@pytest.mark.parametrize(("collected", "reports", "problem"), [
    (["a", "a"], [], "重复选中 a"),
    (["a"], [["a", "setup", "passed"], ["a", "call", "passed"]], "没有跑完 a"),
    (["a"], [["a", w, "passed"] for w in ("setup", "call", "teardown")] * 2, "没有跑完 a"),
    ([], [["b", "setup", "passed"]], "未选中却有结果 b"),
], ids=["selected_twice", "no_teardown", "ran_twice", "unselected"])  # fmt: skip
def test_every_selected_case_needs_exactly_one_full_result(collected, reports, problem):
    assert problem in load().check(collected, reports)[1]


def test_many_cases_in_any_order_are_counted_and_the_one_unfinished_is_named():
    """五万项：若每个结果都重建一次选中集合，耗时随数量平方增长。"""
    names = [f"n{i}" for i in range(50_000)]
    reports = [[n, w, "passed"] for w in ("setup", "call", "teardown") for n in reversed(names)]
    check = load().check
    assert check(names, reports) == ({"收集": 50_000, "执行": 50_000}, [])
    assert check(names, reports[:-1]) == ({"收集": 50_000, "执行": 49_999}, ["没有跑完 n0"])


def test_known_files_use_their_history_and_unknown_ones_are_estimated_by_size():
    sizes = {"test_a.py": 100, "test_b.py": 1000, "test_new.py": 1500}
    cost = load().estimator(sizes, {"test_a.py": 1, "test_b.py": 30, "test_gone.py": 99})
    assert [cost(n) for n in sizes] == [1, 30, 30]  # 每字节 0.01 与 0.03 秒，中位数 0.02
    bare = load().estimator(sizes, {})
    assert sorted(sizes, key=bare) == ["test_a.py", "test_b.py", "test_new.py"]


def test_every_file_goes_to_exactly_one_shard_and_the_split_is_repeatable():
    cost = {"a": 9, "b": 5, "c": 4, "d": 3, "e": 0}
    assign = load().assign
    assert assign(list(cost), cost.get, 2) == [["a", "d"], ["b", "c", "e"]]
    for n in (1, 2, 3, 7):
        assert sorted(sum(assign(list(cost), cost.get, n), [])) == sorted(cost)


@pytest.mark.parametrize("text", [None, "", "[]", "null", '{"test_a.py": "x", "test_b.py": null, "test_c.py": -1, "test_d.py": NaN}'])
def test_unusable_history_never_changes_what_runs(tmp_path, text):
    """历史文件缺失或损坏时照常全跑。"""
    (tmp_path / "tools").mkdir()
    (tmp_path / "tests").mkdir()
    shutil.copy(TOOL, tmp_path / "tools")
    if text is not None:
        (tmp_path / "tools/test_seconds.json").write_text(text)
    for n in "ab":
        (tmp_path / f"tests/test_{n}.py").write_text(GOOD)
    r = subprocess.run([sys.executable, str(tmp_path / "tools/run_tests.py"), "2"], capture_output=True, text=True)
    assert r.returncode == 0 and "2 个文件，收集 2 项，执行 2 项" in r.stdout, r.stdout + r.stderr


# ---- 分片汇总 ----

DONE = [["setup", "passed"], ["call", "passed"], ["teardown", "passed"]]


def part(k, *names, **kw):
    record = lambda n: {"recorded": True, "code": 0, "collected": [f"{n}::x"], "reports": [[f"{n}::x", *d] for d in DONE]}  # noqa: E731
    return {"shard": k, "shards": 2, "digest": "v", "began_at": 0, "ended_at": 1, "files": {n: record(n) for n in names}} | kw


def spoiled(k, name, **kw):
    p = part(k, name)
    p["files"][name] |= kw
    return p


def test_shards_that_cover_everything_once_pass():
    assert load().merge(["a", "b", "c"], "v", 2, [part(2, "c"), part(1, "a", "b")]) == ({"收集": 3, "执行": 3}, [])


@pytest.mark.parametrize(("parts", "why"), [
    ([part(1, "a")], ["缺第 2 片", "没有跑 b"]),
    ([], ["缺第 1 片", "缺第 2 片", "没有跑 a", "没有跑 b"]),
    ([part(1, "a", "b"), part(1, "a", "b")], ["缺第 2 片", "第 1 片有 2 份", "跑了 2 次 a", "跑了 2 次 b"]),
    ([part(1, "a"), part(2, "a", "b")], ["跑了 2 次 a"]),
    ([part(1, "a"), part(2)], ["没有跑 b"]),
    ([part(1, "a"), part(2, "b", "z")], ["不在清单里 z"]),
    ([part(1, "a"), part(2, "b", digest="w")], ["第 2 片测的不是同一版本"]),
    ([part(1, "a"), part(2, "b", shards=3)], ["第 2 片按 3 片划分，应为 2"]),
    ([part(1, "a"), part(2, "b"), part(3)], ["第 3 片有 1 份"]),
    ([part(1, "a"), spoiled(2, "b", code=1)], ["b 退出码 1"]),
    ([part(1, "a"), spoiled(2, "b", recorded=False, collected=[], reports=[])], ["b 没有结束记录"]),
    ([part(1, "a"), spoiled(2, "b", reports=[["b::x", "setup", "passed"]])], ["b 没有跑完 b::x"]),
    ([part(1, "a"), spoiled(2, "b", reports=[["b::x", "setup", "passed"], ["b::x", "call", "failed"], ["b::x", "teardown", "passed"]])], ["b 失败 b::x"]),
    ([part(1, "a"), spoiled(2, "b", reports=[["b::x", *d] for d in DONE] * 2)], ["b 没有跑完 b::x"]),
    ([part(1, "a"), spoiled(2, "b", collected=[], reports=[])], ["b 没有用例"]),
], ids=["missing", "none", "same_twice", "overlap", "gap", "stranger", "other_version", "other_split", "extra_shard", "nonzero", "no_record", "cut_short", "failed", "ran_twice", "no_cases"])  # fmt: skip
def test_incomplete_or_inconsistent_shards_never_pass(parts, why):
    assert load().merge(["a", "b"], "v", 2, parts)[1] == why


def test_two_shards_run_apart_and_are_merged(tmp_path):
    """各片分别运行再汇总；其后改动任一测试文件，旧记录即不再算数。"""
    (tmp_path / "tools").mkdir()
    (tmp_path / "tests").mkdir()
    shutil.copy(TOOL, tmp_path / "tools")
    for n in "abc":
        (tmp_path / f"tests/test_{n}.py").write_text(GOOD)

    def go(*args):
        r = subprocess.run([sys.executable, str(tmp_path / "tools/run_tests.py"), *args, "--out", str(tmp_path / "out")], capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    code, text = go("2", "--shard", "1", "2")
    assert code == 0 and "2 个文件，收集 2 项" in text, text
    code, text = go("--merge", "2")
    assert code == 1 and "缺第 2 片" in text, text
    assert go("2", "--shard", "2", "2")[0] == 0
    code, text = go("--merge", "2")
    assert code == 0 and "3 个文件，收集 3 项，执行 3 项，跳过 0 项\n全部通过" in text, text
    (tmp_path / "tests/test_a.py").write_text(GOOD + "\n")
    code, text = go("--merge", "2")
    assert code == 1 and "不是同一版本" in text, text


@pytest.mark.parametrize("args", [["--shard", "1", "2"], ["--merge", "2"], ["--shard", "3", "2", "--out", "x"], ["--shard", "0", "2", "--out", "x"], ["--merge", "0", "--out", "x"]])
def test_bad_shard_arguments_are_refused(args):
    assert subprocess.run([sys.executable, str(TOOL), *args], capture_output=True).returncode == 2
