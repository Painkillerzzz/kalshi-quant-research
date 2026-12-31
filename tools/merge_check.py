"""合并前检查的队列步骤，供 .github/workflows/merge-check.yml 使用。只用标准库，不推送。

plan:  把队列拆成逐步检查。第 k 步只含前 k 个 PR，每一步都单独跑全部检查，后面的 PR 不能替前面的遮掩失败。
merge: 在当前检出上依次并入前 k 个 PR，并打印合并后的树。

第 k 个 PR 可放行，须第 1 至 k 步在全部平台上都通过。
"""

import json
import os
import re
import subprocess
import sys

SHA = "[0-9a-f]{40}"
SYSTEMS = ["ubuntu-latest", "macos-latest"]


def git(*args: str) -> str:
    r = subprocess.run(["git", *args], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"::error::git {' '.join(args)} 失败：{(r.stdout + r.stderr).strip()[-500:]}")
    return r.stdout.strip()


def queue(base: str, prs: str) -> list[tuple[str, str]]:
    if not re.fullmatch(SHA, base) or not re.fullmatch(rf"[1-9][0-9]*:{SHA}( [1-9][0-9]*:{SHA})*", prs):
        raise SystemExit("::error::输入格式不对")
    items = [tuple(item.split(":")) for item in prs.split(" ")]
    if len({n for n, _ in items}) != len(items):
        raise SystemExit("::error::同一个 PR 出现了两次")
    return items


def plan(items: list[tuple[str, str]]) -> dict:
    return {"include": [{"step": k, "pr": n, "os": system} for k, (n, _) in enumerate(items, 1) for system in SYSTEMS]}


def merge(base: str, items: list[tuple[str, str]], step: int) -> str:
    if git("rev-parse", "HEAD") != base:
        raise SystemExit(f"::error::master 已是 {git('rev-parse', 'HEAD')}，不是 {base}")
    if not 1 <= step <= len(items):
        raise SystemExit("::error::没有这一步")
    for n, head in items[:step]:
        git("fetch", "-q", "origin", f"refs/pull/{n}/head")
        if (now := git("rev-parse", "FETCH_HEAD")) != head:
            raise SystemExit(f"::error::#{n} 的 head 已是 {now}，不是 {head}")
        git("-c", "user.name=merge-check", "-c", "user.email=merge-check@localhost", "merge", "-q", "--no-ff", "-m", f"#{n}", head)
    return git("rev-parse", "HEAD^{tree}")


def main() -> None:
    base, items = os.environ["BASE"], queue(os.environ["BASE"], os.environ["PRS"])
    if sys.argv[1] == "plan":
        print("matrix=" + json.dumps(plan(items)))
    else:
        step = int(os.environ["STEP"])
        tree = merge(base, items, step)
        print(f"第 {step} 步，并入至 #{items[step - 1][0]} {items[step - 1][1]}；基线 {base}；合并后的树 {tree}")


if __name__ == "__main__":
    main()
