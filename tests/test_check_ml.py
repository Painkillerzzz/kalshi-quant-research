"""tools/check_ml.sh 缺材料时必须失败。只测装依赖之前的判断，完整运行由 ml-checks 与 merge-check 执行。"""

import re
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "tools" / "check_ml.sh"
NAMES = re.search(r"^groups=\((.+?)\)", SCRIPT.read_text(), re.M)[1].split()  # 清单只在脚本里写一份
GROUPS = tuple(f"tests/test_learn_{g}.py" for g in NAMES)
PARTS = ("src/kqr/learn/__main__.py", "tests/learn_samples.py", *GROUPS, "requirements-ml.txt")


def run(root, parts, groups=NAMES):
    """以给定的材料运行。传入的解释器只会报告自己被调用，从而看出检查是否继续往下走。"""
    (root / "tools").mkdir()
    (root / "tools" / "check_ml.sh").write_text(SCRIPT.read_text().replace(f"groups=({' '.join(NAMES)})", f"groups=({' '.join(groups)})"))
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


UNKNOWN = {"空文件": ("new", ""), "不可收集": ("new", "def check_a(): pass\n"), "正常": ("new", "def test_a(): pass\n"), "两组名相连": (" ".join(NAMES[:2]), ""), "名字含空白": (f"{NAMES[0]} ", "")}


@pytest.mark.parametrize("case", UNKNOWN)
def test_an_unregistered_file_fails_before_installing(tmp_path, case):
    """G0-CI-154-02、171-01：空的或收集不到的新文件不会出现在报告里，只能逐个比对文件名。"""
    name, content = UNKNOWN[case]
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / f"test_learn_{name}.py").write_text(content)
    r = run(tmp_path, PARTS)
    assert r.returncode == 1 and f"未登记的模型用例文件: tests/test_learn_{name}.py，" in r.stderr and "reached" not in r.stdout


def test_no_variable_touches_a_non_ascii_character():
    """bash 3.2（macOS 自带）会把中文首字节并入 $名字，提示变成乱码，set -u 下还会中途退出。"""
    assert not re.findall(r"\$\w+[^\x00-\x7f]", SCRIPT.read_text(), re.A)


def test_the_list_may_be_reordered_and_extended(tmp_path):
    groups = ["new", *reversed(NAMES)]
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    r = run(tmp_path / "a", PARTS, groups)
    assert r.returncode == 1 and r.stderr.split("缺:")[1].split() == ["tests/test_learn_new.py"]
    assert run(tmp_path / "b", [*PARTS, "tests/test_learn_new.py"], groups).returncode == 7


PATHS = (SCRIPT.parents[1] / ".github" / "workflows" / "ml-checks.yml").read_text().split("paths: &paths")[1].split("push:")[0]
LISTED = {line.strip("- ") for line in PATHS.splitlines()}


def test_a_change_to_any_tool_it_runs_triggers_the_workflow():
    """G0-CI-154-01：只改报告器时也要真正断网跑一遍。"""
    assert {"tools/check_ml.sh", *re.findall(r"tools/\w+\.\w+", SCRIPT.read_text())} <= LISTED


def test_a_change_to_a_sample_the_model_tests_read_triggers_the_workflow():
    """模型用例直接读取 research/ 下的合成样本，只改样本时也要跑。"""
    assert "research/examples/**" in LISTED
    for p in (SCRIPT.parents[1] / "tests").glob("test_learn_*.py"):
        for used in re.findall(r"research/[\w./-]+", p.read_text(encoding="utf-8")):
            assert used.startswith("research/examples/"), f"{p.name} 读取 {used}，请加入 ml-checks.yml 的 paths"


CASES = {"全部通过": 0, "清空": 1, "改成不可收集的名字": 1, "只剩跳过": 1, "有一项跳过": 1, "有一项失败": 1, "多出未登记的组": 1}


@pytest.mark.parametrize("broken", [NAMES[0], NAMES[-1]])
@pytest.mark.parametrize("state", CASES)
def test_every_group_must_actually_run(tmp_path, state, broken):
    """G0-CI-144-01：只看总数时，深度组清空而别组正常仍会通过。这里真的逐组收集并运行。"""
    (tmp_path / "tests").mkdir()
    for g in GROUPS:
        (tmp_path / g).write_text("def test_a(): pass\ndef test_b(): pass\n")
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    skip = "import pytest\n@pytest.mark.skip\ndef test_a(): pass\n"
    extra = ["tests/test_learn_new.py"] if state == "多出未登记的组" else []
    for g in extra:
        (tmp_path / g).write_text("def test_a(): pass\n")
    (tmp_path / f"tests/test_learn_{broken}.py").write_text({
        "清空": "", "改成不可收集的名字": "def check_a(): pass\n", "只剩跳过": skip,
        "有一项跳过": skip + "def test_b(): pass\n", "有一项失败": "def test_a(): assert 0\ndef test_b(): pass\n",
    }.get(state, "def test_a(): pass\n"))
    report = tmp_path / "r.xml"
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={report}", *GROUPS, *extra], cwd=tmp_path, capture_output=True, timeout=60)
    r = subprocess.run([sys.executable, str(SCRIPT.with_name("ml_report.py")), str(report), *NAMES], capture_output=True, text=True, timeout=30)
    assert r.returncode == CASES[state], r.stderr
    assert r.returncode == 0 or ("new" if extra else broken) in r.stderr
