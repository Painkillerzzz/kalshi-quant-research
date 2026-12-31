"""并行测试入口：任何一个文件失败、没有用例或放错位置，整体都不能算通过。"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).parents[1] / "tools/run_tests.py"
GOOD = "def test_ok():\n    pass\n"


@pytest.mark.parametrize(("files", "code", "why"), [
    ({"test_a.py": GOOD, "test_b.py": GOOD}, 0, "2 个文件，2 项用例，其中跳过 0 项"),
    ({"test_a.py": GOOD, "test_b.py": "def test_bad():\n    assert False\n"}, 1, "失败：['test_b.py']"),
    ({"test_a.py": GOOD, "test_b.py": "x = 1\n"}, 1, "失败：['test_b.py']"),
    ({"test_a.py": GOOD, "test_b.py": "import os\nos._exit(3)\n"}, 1, "失败：['test_b.py']"),
    ({"test_a.py": GOOD, "test_b.py": "import os\ndef test_early():\n    os._exit(0)\n" + GOOD}, 1, "没有结束记录"),
    ({"test_a.py": GOOD, "sub/test_b.py": GOOD}, 1, "须直接放在 tests/ 下"),
    ({"test_a.py": GOOD, "b_test.py": GOOD}, 1, "须直接放在 tests/ 下"),
    ({}, 1, "须直接放在 tests/ 下"),
], ids=["all_pass", "one_fails", "no_cases", "crash", "early_zero_exit", "nested", "wrong_name", "empty"])  # fmt: skip
def test_only_a_complete_pass_counts(tmp_path, files, code, why):
    (tmp_path / "tools").mkdir()
    (tmp_path / "tests").mkdir()
    shutil.copy(TOOL, tmp_path / "tools")
    for name, text in files.items():
        (tmp_path / "tests" / name).parent.mkdir(exist_ok=True)
        (tmp_path / "tests" / name).write_text(text)
    r = subprocess.run([sys.executable, str(tmp_path / "tools/run_tests.py"), "2"], capture_output=True, text=True)
    assert r.returncode == code and why in r.stdout, r.stdout + r.stderr
