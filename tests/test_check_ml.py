"""tools/check_ml.sh 缺材料时必须失败。只测装依赖之前的判断，完整运行由 ml-checks 与 merge-check 执行。"""

import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "tools" / "check_ml.sh"
GROUPS = tuple(f"tests/test_learn_{g}.py" for g in ("demo", "predictions", "sequences", "tabular", "torch"))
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
