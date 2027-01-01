"""并行测试入口：任何一个文件失败、没有用例或放错位置，整体都不能算通过。"""

import importlib.util
import json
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


CASES = [
    ({"test_a.py": GOOD, "test_b.py": GOOD}, 0, "2 个文件，收集 2 项，执行 2 项，跳过 0 项"),
    ({"test_a.py": GOOD, "test_b.py": SKIPS}, 0, "收集 3 项，执行 1 项，跳过 2 项"),
    ({"test_a.py": GOOD, "test_b.py": CUT_SHORT}, 1, "没有跑完 tests/test_b.py::test_stop"),
    ({"test_a.py": GOOD, "test_b.py": "def test_bad():\n    assert False\n"}, 1, "失败：['test_b.py']"),
    ({"test_a.py": GOOD, "test_b.py": "x = 1\n"}, 1, "失败：['test_b.py']"),
    ({"test_a.py": GOOD, "test_b.py": "import os\nos._exit(3)\n"}, 1, "失败：['test_b.py']"),
    ({"test_a.py": GOOD, "test_b.py": "import os\ndef test_early():\n    os._exit(0)\n" + GOOD}, 1, "没有结束记录"),
    ({"test_a.py": GOOD, "sub/test_b.py": GOOD}, 1, "须直接放在 tests/ 下"),
    ({"test_a.py": GOOD, "b_test.py": GOOD}, 1, "须直接放在 tests/ 下"),
    ({}, 1, "须直接放在 tests/ 下"),
]  # fmt: skip
NAMES = ["all_pass", "skips", "cut_short", "one_fails", "no_cases", "crash", "early_zero_exit", "nested", "wrong_name", "empty"]


def verdict(tmp_path, files, code, why, history=None):
    (tmp_path / "tools").mkdir()
    (tmp_path / "tests").mkdir()
    shutil.copy(TOOL, tmp_path / "tools")
    for name, text in files.items():
        (tmp_path / "tests" / name).parent.mkdir(exist_ok=True)
        (tmp_path / "tests" / name).write_text(text)
    if history:
        (tmp_path / "tools/test_seconds.json").write_text(history)
    r = subprocess.run([sys.executable, str(tmp_path / "tools/run_tests.py"), "2"], capture_output=True, text=True)
    assert r.returncode == code and why in r.stdout, r.stdout + r.stderr
    if code and "test_b.py" in files:
        assert "失败：['test_b.py']" in r.stdout


@pytest.mark.parametrize(("files", "code", "why"), CASES, ids=NAMES)
def test_only_a_complete_pass_counts(tmp_path, files, code, why):
    verdict(tmp_path, files, code, why)


@pytest.mark.parametrize(("files", "code", "why"), CASES, ids=NAMES)
def test_a_file_run_in_parts_gets_the_same_verdict(tmp_path, files, code, why):
    verdict(tmp_path, files, code, why, '{"test_a.py": 1, "test_b.py": 1000}')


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


@pytest.mark.parametrize("text", [None, "", "[]", "null", '{"test_a.py": "x", "test_b.py": null, "test_c.py": -1, "test_d.py": NaN}', f'{{"test_a.py": {10**400}}}', "[" * 200_000])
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


def test_a_huge_but_finite_history_cannot_stop_the_run(tmp_path):
    """PM G0-CI-176-01：新文件比唯一有历史的文件大四倍，折算溢出为无穷。过时的名称也在内，用例照常全跑。"""
    big = GOOD + "#" * (4 * len(GOOD))
    verdict(tmp_path, {"test_a.py": GOOD, "test_b.py": big, "test_c.py": GOOD}, 0, "3 个文件，收集 3 项，执行 3 项", '{"test_a.py": 1e308, "test_gone.py": 1e308}')


def test_files_dominated_by_shared_setup_are_not_split(tmp_path):
    """分份会让每份各建一次模块级夹具，总耗时反而更长。"""
    tool = load()
    for name in tool.WHOLE:
        assert (TOOL.parents[1] / "tests" / name).exists()
    name = min(tool.WHOLE)
    verdict(tmp_path, {name: "def test_x():\n    pass\ndef test_y():\n    pass\n"}, 0, "执行 2 项", f'{{"{name}": 1000}}')
    r = subprocess.run([sys.executable, str(tmp_path / "tools/run_tests.py"), "2"], capture_output=True, text=True)
    assert r.returncode == 0 and "分 2 份" not in r.stdout


def test_parts_of_a_slow_file_together_run_every_case_once(tmp_path):
    """七项分三份：编号不变，每项恰好跑一次，每份是独立进程。"""
    (tmp_path / "tools").mkdir()
    (tmp_path / "tests").mkdir()
    shutil.copy(TOOL, tmp_path / "tools")
    (tmp_path / "tools/test_seconds.json").write_text('{"test_a.py": 1000}')
    log = tmp_path / "log"
    (tmp_path / "tests/test_a.py").write_text(f"import os\nimport pytest\n@pytest.mark.parametrize('n', range(7))\ndef test_n(n):\n    with open({str(log)!r}, 'a') as f:\n        f.write(f'{{n}} {{os.getpid()}}\\n')\n")
    r = subprocess.run([sys.executable, str(tmp_path / "tools/run_tests.py"), "3"], capture_output=True, text=True)
    assert r.returncode == 0 and "1 个文件，收集 7 项，执行 7 项" in r.stdout and "分 3 份" in r.stdout, r.stdout + r.stderr
    ran = dict(line.split() for line in log.read_text().splitlines())
    assert len(log.read_text().splitlines()) == 7 and sorted(ran) == list("0123456") and len(set(ran.values())) == 3


FULL = [["a", w, "passed"] for w in ("setup", "call", "teardown")], [["b", w, "passed"] for w in ("setup", "call", "teardown")]


@pytest.mark.parametrize(("second", "problem"), [
    ((1.0, 0, {"collected": ["a", "b"], "reports": FULL[1]}, ""), None),
    ((1.0, 0, {"collected": ["a", "b"], "reports": []}, ""), "没有跑完 b"),
    ((1.0, 0, {"collected": ["a", "b"], "reports": FULL[0] + FULL[1]}, ""), "没有跑完 a"),
    ((1.0, 0, {"collected": ["b", "a"], "reports": FULL[1]}, ""), "各份收集到的用例不同"),
    ((1.0, 0, None, ""), "没有结束记录"),
    ((1.0, 3, {"collected": ["a", "b"], "reports": FULL[1]}, ""), "退出码 3"),
], ids=["complete", "left_out", "ran_twice", "collected_differently", "no_record", "bad_exit"])  # fmt: skip
def test_parts_pass_only_if_they_add_up_to_the_whole_file(second, problem):
    _, note, _, ok = load().merge([(1.0, 0, {"collected": ["a", "b"], "reports": FULL[0]}, ""), second])
    assert ok is (problem is None) and (problem or "执行 2") in note


# ---- 分到多台机器 ----


@pytest.fixture
def machines(tmp_path):
    """三个文件，其中一个分两份；返回运行工具的函数，记录都放在 out。"""
    (tmp_path / "tools").mkdir()
    (tmp_path / "tests").mkdir()
    shutil.copy(TOOL, tmp_path / "tools")
    (tmp_path / "tools/test_seconds.json").write_text('{"test_a.py": 70, "test_b.py": 30, "test_c.py": 1}')
    (tmp_path / "tests/test_a.py").write_text("import pytest\n@pytest.mark.parametrize('n', range(5))\ndef test_n(n):\n    pass\n")
    for n in "bc":
        (tmp_path / f"tests/test_{n}.py").write_text(GOOD)

    def go(*args):
        r = subprocess.run([sys.executable, str(tmp_path / "tools/run_tests.py"), *args, "--out", str(tmp_path / "out")], capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    return go


def test_two_machines_together_run_every_case_once(machines, tmp_path):
    assert [machines("2", "--shard", k, "2")[0] for k in "12"] == [0, 0]
    runs = [json.loads((tmp_path / f"out/shard-{k}.json").read_text())["runs"] for k in "12"]
    assert all(runs) and sorted(r[:3] for x in runs for r in x) == [["test_a.py", 0, 2], ["test_a.py", 1, 2], ["test_b.py", 0, 1], ["test_c.py", 0, 1]]
    code, text = machines("--merge", "2")
    assert code == 0 and "3 个文件，收集 7 项，执行 7 项，跳过 0 项" in text and "全部通过" in text, text


def edit(change):
    """改动第 2 台的记录。"""

    def apply(root):
        p = root / "out/shard-2.json"
        kept = json.loads(p.read_text())
        change(kept)
        p.write_text(json.dumps(kept))

    return apply


@pytest.mark.parametrize(("spoil", "why"), [
    (lambda root: (root / "out/shard-2.json").unlink(), "缺第 2 台的记录"),
    (lambda root: shutil.rmtree(root / "out"), "缺第 1 台的记录"),
    (lambda root: (root / "out/shard-2.json").write_text("{"), "读不出"),
    (lambda root: shutil.copy(root / "out/shard-1.json", root / "out/shard-2.json"), "缺第 2 台的记录"),
    (lambda root: shutil.copy(root / "out/shard-1.json", root / "out/shard-1b.json"), "第 1 台有 2 份记录"),
    (lambda root: (root / "tests/test_c.py").write_text(GOOD + "\n"), "第 1 台测的不是同一版本"),
    (edit(lambda k: k.update(shards=3)), "第 2 台按 3 台划分"),
    (edit(lambda k: k["runs"].pop()), "各份不齐或有重复"),
    (edit(lambda k: k["runs"].append(k["runs"][0])), "各份不齐或有重复"),
    (edit(lambda k: k["runs"].append(["test_z.py", 0, 1, 1.0, 0, None])), "不在清单里 test_z.py"),
    (edit(lambda k: k["runs"][0].__setitem__(4, 1)), "退出码 1"),
    (edit(lambda k: k["runs"][0].__setitem__(5, None)), "没有结束记录"),
    (edit(lambda k: k["runs"][0][5]["reports"].pop()), "没有跑完"),
], ids=["one_missing", "none", "unreadable", "same_twice", "extra_copy", "other_version", "other_split", "part_missing", "part_twice", "stranger", "bad_exit", "no_record", "cut_short"])  # fmt: skip
def test_incomplete_or_inconsistent_machines_never_pass(machines, tmp_path, spoil, why):
    assert [machines("2", "--shard", k, "2")[0] for k in "12"] == [0, 0]
    spoil(tmp_path)
    code, text = machines("--merge", "2")
    assert code == 1 and why in text and "全部通过" not in text and "Traceback" not in text, text


@pytest.mark.parametrize("bad", ["def test_bad():\n    assert False\n", "x = 1\n", "import os\ndef test_early():\n    os._exit(0)\n"], ids=["fails", "no_cases", "early_zero_exit"])
def test_a_machine_with_a_failure_fails_itself_and_the_whole(machines, tmp_path, bad):
    (tmp_path / "tests/test_b.py").write_text(bad)
    assert sorted(machines("2", "--shard", k, "2")[0] for k in "12") == [0, 1]
    code, text = machines("--merge", "2")
    assert code == 1 and "失败：['test_b.py']" in text, text


@pytest.mark.parametrize("args", [["--shard", "1", "2"], ["--merge", "2"], ["--shard", "3", "2", "--out", "x"], ["--shard", "0", "2", "--out", "x"], ["--merge", "0", "--out", "x"], ["--out", "x"], ["--shard", "1", "2", "--merge", "2", "--out", "x"]])
def test_bad_machine_arguments_are_refused(args):
    assert subprocess.run([sys.executable, str(TOOL), *args], capture_output=True).returncode == 2
