"""tools/check_ml.sh 缺材料时必须失败。只测装依赖之前的判断，完整运行由 ml-checks 与 merge-check 执行。"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "tools" / "check_ml.sh"
NAMES = re.search(r"^groups=\((.+?)\)", SCRIPT.read_text(), re.M)[1].split()  # 清单只在脚本里写一份
GROUPS = tuple(f"tests/test_learn_{g}.py" for g in NAMES)
PARTS = ("src/kqr/learn/__main__.py", "tests/learn_samples.py", *GROUPS, "requirements-ml.txt")


def run(root, parts):
    """以给定的材料运行。传入的解释器只会报告自己被调用，从而看出检查是否继续往下走。"""
    (root / "tools").mkdir()
    shutil.copy(SCRIPT, root / "tools")
    for p in parts:
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        (root / p).touch()
    python = root / "python"
    python.write_text("#!/bin/sh\necho reached\nexit 7\n")
    python.chmod(0o700)
    return subprocess.run(["bash", str(root / "tools" / "check_ml.sh"), str(python)], capture_output=True, text=True, timeout=30)


def test_everything_removed_fails(tmp_path):
    r = run(tmp_path, ())
    assert r.returncode == 1 and r.stderr.split("缺:")[1].split() == list(PARTS) and "reached" not in r.stdout


@pytest.mark.parametrize("lost", PARTS)
def test_one_missing_part_fails(tmp_path, lost):
    r = run(tmp_path, [p for p in PARTS if p != lost])
    assert r.returncode == 1 and "不完整" in r.stderr and r.stderr.split("缺:")[1].split() == [lost] and "reached" not in r.stdout


@pytest.mark.parametrize("only", [*PARTS, "tests/test_learn_renamed.py"])
def test_one_part_alone_fails(tmp_path, only):
    r = run(tmp_path, [only])
    assert r.returncode == 1 and "不完整" in r.stderr and "reached" not in r.stdout


def test_a_complete_set_is_actually_checked(tmp_path):
    r = run(tmp_path, PARTS)
    assert r.returncode == 7 and "reached" in r.stdout


CASES = {"全部通过": 0, "清空": 1, "改成不可收集的名字": 1, "只剩跳过": 1, "有一项跳过": 1, "有一项失败": 1, "多出未登记的组": 1}


@pytest.mark.parametrize("state", CASES)
def test_every_group_must_actually_run(tmp_path, state):
    """G0-CI-144-01：只看总数时，深度组清空而别组正常仍会通过。这里真的收集并运行每一组。"""
    (tmp_path / "tests").mkdir()
    for g in GROUPS:
        (tmp_path / g).write_text("def test_a(): pass\ndef test_b(): pass\n")
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    skip = "import pytest\n@pytest.mark.skip\ndef test_a(): pass\n"
    extra = ["tests/test_learn_new.py"] if state == "多出未登记的组" else []
    for g in extra:
        (tmp_path / g).write_text("def test_a(): pass\n")
    (tmp_path / GROUPS[-1]).write_text({
        "清空": "", "改成不可收集的名字": "def check_a(): pass\n", "只剩跳过": skip,
        "有一项跳过": skip + "def test_b(): pass\n", "有一项失败": "def test_a(): assert 0\ndef test_b(): pass\n",
    }.get(state, "def test_a(): pass\n"))
    report = tmp_path / "r.xml"
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={report}", *GROUPS, *extra], cwd=tmp_path, capture_output=True, timeout=60)
    r = subprocess.run([sys.executable, str(SCRIPT.with_name("ml_report.py")), str(report), *NAMES], capture_output=True, text=True, timeout=30)
    assert r.returncode == CASES[state], r.stderr
    assert r.returncode == 0 or ("new" if extra else NAMES[-1]) in r.stderr
