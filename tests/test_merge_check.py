"""合并前检查：逐步验证每个中间结果。用本地合成仓库，不联网。"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).parents[1] / "tools/merge_check.py"
ENV = {"PATH": os.environ["PATH"], "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
       **{f"GIT_{who}_{k}": v for who in ("AUTHOR", "COMMITTER") for k, v in (("NAME", "t"), ("EMAIL", "t@localhost"))}}  # fmt: skip


@pytest.fixture
def repo(tmp_path):
    """master 上 check.py 要求 api.py 的 VALUE 为 1。PR 1 改坏接口，PR 2 叠在其上修复，PR 3 与 PR 1 冲突。"""
    origin = tmp_path / "origin"
    origin.mkdir()

    def git(*a, cwd=origin):
        return subprocess.run(["git", *a], cwd=cwd, env=ENV, check=True, capture_output=True, text=True).stdout.strip()

    def commit(branch, start, text):
        git("checkout", "-q", "-B", branch, *start)
        (origin / "api.py").write_text(text)
        git("add", "-A")
        git("commit", "-q", "-m", branch)
        return git("rev-parse", "HEAD")

    git("init", "-q")
    (origin / "check.py").write_text("import api\nassert api.VALUE == 1\n")
    heads = {"base": commit("master", [], "VALUE = 1\n")}
    for n, start, text in (("1", "master", "VALUE = 2\n"), ("2", "pr1", "VALUE = 1  # 修复\n"), ("3", "master", "VALUE = 1  # 另改\n")):
        heads[n] = commit(f"pr{n}", [start], text)
        git("update-ref", f"refs/pull/{n}/head", heads[n])
    git("checkout", "-q", "master")

    def run(prs, step=None, base=heads["base"]):
        """返回（工具结果，合并后的检查是否通过）。每一步都从干净的检出开始，与工作流相同。"""
        work = tmp_path / f"work{len(list(tmp_path.iterdir()))}"
        git("clone", "-q", str(origin), str(work))
        env = {**ENV, "BASE": base, "PRS": prs, **({"STEP": str(step)} if step else {})}
        r = subprocess.run([sys.executable, str(TOOL), "merge" if step else "plan"], cwd=work, env=env, capture_output=True, text=True)
        checked = r.returncode == 0 and subprocess.run([sys.executable, "-B", "check.py"], cwd=work, capture_output=True).returncode == 0
        return r, checked

    return heads, run


def test_ci_merge_01_later_fix_cannot_vouch_for_an_earlier_break(repo):
    heads, run = repo
    prs = f"1:{heads['1']} 2:{heads['2']}"
    steps = json.loads(run(prs)[0].stdout.removeprefix("matrix="))["include"]
    assert steps == [{"step": k, "pr": n, "os": system} for k, n in ((1, "1"), (2, "2")) for system in ("ubuntu-latest", "macos-latest")]
    (first, first_ok), (second, second_ok) = run(prs, 1), run(prs, 2)
    assert first.returncode == second.returncode == 0 and not first_ok and second_ok  # 第 1 步自己失败，第 2 步通过也不能替它放行


def test_stale_base_wrong_head_and_conflict_are_refused(repo):
    heads, run = repo
    one = f"1:{heads['1']}"
    for args, why in (
        ((one, 1, heads["2"]), "master 已是"),
        ((f"1:{heads['2']}", 1), "head 已是"),
        ((f"{one} 3:{heads['3']}", 2), "Merge conflict"),
        ((one, 2), "没有这一步"),
    ):
        r, _ = run(*args)
        assert r.returncode != 0 and why in r.stderr and not r.stdout


@pytest.mark.parametrize("prs", ["", "1:abc", "1:$(id)", f"1:{'a' * 40};id", f"1:{'a' * 40}\n2:{'a' * 40}", f"1:{'a' * 40} 1:{'b' * 40}"])
def test_malformed_input_is_refused(repo, prs):
    r, _ = repo[1](prs)
    assert r.returncode != 0 and "::error::" in r.stderr and not r.stdout
