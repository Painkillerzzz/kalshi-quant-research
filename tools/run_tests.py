"""按测试文件并行跑全量 pytest，用例与单进程相同。任一文件失败、没有用例或没跑完，整体即失败。

是否跑完不只看退出码：每个进程记下选中的全部用例和各自的阶段结果，逐项核对。进程中途以 0 退出时没有记录；
pytest 会话被提前结束时，没跑的用例会缺结果。

用法：python tools/run_tests.py [并行数]，默认取处理器数，至少 5：不少用例在等超时，macOS 执行机只有 3 个处理器，5 路实测更快。最后列出最慢的文件，便于跟踪耗时。

预计耗时长的文件先跑，免得最后只剩一个长文件。预计值取自 tools/test_seconds.json（macOS 执行机实测，秒）；它只影响先后，
跑哪些文件始终以 tests/ 下实际存在的为准，文件缺失、过时或有多余条目都不影响结果。

预计超过 PART_SECONDS 的文件分几份跑，每份一个进程：各自收集整个文件，再按次序轮流取用例，用例编号不变。各份收集到的
必须相同，合起来仍按整个文件逐项核对，漏跑或重跑都算失败。

分到 N 台机器：第 K 台跑 --shard K N --out 目录，留下记录；收齐后用 --merge N --out 目录 汇总。各台须测同一版本，合起来须是
每个文件的每一份恰好一次，再照上面逐项核对，否则不通过。
"""

import argparse
import compileall
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
PART_SECONDS = 40
WHOLE = {"test_btc15m_desk.py", "test_btc15m_develop.py"}  # 耗时大半在模块级夹具，分份会各建一次，总耗时反而更长


class Recorder:
    """pytest 插件：记下整个文件收集到的用例，只跑第 part 份，并记下每项用例各阶段的结果。"""

    def __init__(self, part: int, parts: int):
        self.part, self.parts, self.collected, self.reports, self.idle = part, parts, [], [], False

    def pytest_collection_finish(self, session):
        """此时选择与排序都已结束。"""
        self.collected = [i.nodeid for i in session.items]
        session.items[:] = session.items[self.part :: self.parts]
        self.idle = bool(self.collected) and not session.items

    def pytest_runtest_logreport(self, report):
        self.reports.append([report.nodeid, report.when, report.outcome])


def run_one(path: str, record: str, part: str, parts: str) -> int:
    """子进程：跑一个文件的一份，会话正常返回后才写记录。"""
    import pytest

    sys.path[0] = str(ROOT)  # 与 python -m pytest 相同，不让 tools/ 进入导入路径
    seen = Recorder(int(part), int(parts))
    code = int(pytest.main([path], plugins=[seen]))
    Path(record).write_text(json.dumps({"collected": seen.collected, "reports": seen.reports}))
    return 0 if seen.idle and code in (0, 5) else code  # 用例比份数少，这一份没有可跑的


def check(collected: list, reports: list) -> tuple[Counter, list[str]]:
    """返回（计数，问题）。每项选中的用例须恰好有一组完整阶段：准备、执行、清理；跳过的可以没有执行。"""
    counts, problems, phases, selected = Counter(收集=len(collected)), [], {}, set(collected)
    for node, when, outcome in reports:
        phases.setdefault(node, []).append((when, outcome))
    if not collected:
        problems.append("没有用例")
    problems += [f"重复选中 {n}" for n, k in Counter(collected).items() if k > 1]
    problems += [f"未选中却有结果 {n}" for n in phases if n not in selected]
    for node in dict.fromkeys(collected):
        got = phases.get(node, [])
        if got == [("setup", "passed"), ("call", "passed"), ("teardown", "passed")]:
            counts["执行"] += 1
        elif got in ([("setup", "skipped"), ("teardown", "passed")], [("setup", "passed"), ("call", "skipped"), ("teardown", "passed")]):
            counts["跳过"] += 1
        else:
            problems.append(f"{'失败' if any(o == 'failed' for _, o in got) else '没有跑完'} {node}")
    return counts, problems


def run(path: Path, results: Path, part: int, parts: int) -> tuple[float, int, dict | None, str]:
    """返回（秒，退出码，记录，输出）。"""
    start, record = time.monotonic(), results / f"{path.stem}.{part}.json"
    r = subprocess.run([sys.executable, "-B", __file__, "--one", str(path), str(record), str(part), str(parts)], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    return time.monotonic() - start, r.returncode, json.loads(record.read_text()) if record.exists() else None, r.stdout


def merge(done: list[tuple[float, int, dict | None, str]]) -> tuple[float, str, Counter, bool]:
    """把一个文件的各份合起来核对，返回（各份秒数之和，说明与输出，计数，是否通过）。"""
    records = [d[2] for d in done]
    if None in records:
        counts, problems = Counter(), ["没有结束记录"]
    else:
        counts, problems = check(records[0]["collected"], [r for x in records for r in x["reports"]])
        if any(x["collected"] != records[0]["collected"] for x in records):
            problems.append("各份收集到的用例不同")
    problems += [f"退出码 {code}" for _, code, *_ in done if code]
    split = f"，分 {len(done)} 份，最长 {max(d[0] for d in done):.1f} 秒" if len(done) > 1 else ""
    note = f"收集 {counts['收集']}，执行 {counts['执行']}，跳过 {counts['跳过']}" + "".join(f"\n  {p}" for p in problems)
    return sum(d[0] for d in done), f"{note}{split}\n" + "".join(d[3] for d in done), counts, not problems


def expected_seconds() -> dict[str, float]:
    """历史耗时。读不出或不合格的条目当作没有。"""
    try:
        known = json.loads((ROOT / "tools/test_seconds.json").read_text())
        return {n: float(s) for n, s in known.items() if type(s) in (int, float) and 0 <= s < float("inf")}
    except (OSError, ValueError, AttributeError, OverflowError, RecursionError):
        return {}


def estimator(sizes: dict[str, int], known: dict[str, float]) -> Callable[[str], float]:
    """预计耗时。没有历史的文件（新增或改名）按大小折算：乘以已知文件每字节耗时的中位数；全无历史时即按大小。折算溢出的当作 0，不分份。"""
    rates = [known[n] / size for n, size in sizes.items() if n in known and size]
    rate = median(rates) if rates else 1.0
    guess = lambda n: known.get(n, sizes[n] * rate)  # noqa: E731
    return lambda n: seconds if math.isfinite(seconds := guess(n)) else 0.0


def digest() -> str:
    """被测内容的摘要：各台与汇总须一致，否则不是对同一版本的检查。"""
    h = hashlib.sha256()
    for p in sorted(p for d in ("src", "tests", "tools") for p in (ROOT / d).rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        data = p.read_bytes()
        h.update(f"{p.relative_to(ROOT).as_posix()}\0{len(data)}\0".encode() + data)
    return h.hexdigest()


def assign(units: list, cost: Callable[[tuple], float], shard: int, shards: int) -> list:
    """从长到短依次交给当前预计累计最短的一台，返回第 shard 台的。各台算法相同，每份恰好归一台。"""
    load, mine = [0.0] * shards, []
    for u in sorted(units, key=lambda u: (-cost(u), u)):
        k = load.index(min(load))
        load[k] += cost(u)
        if k == shard - 1:
            mine.append(u)
    return mine


def gather(names: list[str], shards: int, out: Path) -> tuple[dict[str, list], list[str]]:
    """读各台的记录，返回（各文件按份排好的结果，问题）。names 是本地检出实有的测试文件。"""
    problems, seen, runs, version = [], Counter(), {}, digest()
    for p in sorted(out.rglob("shard-*.json")):
        try:
            kept = json.loads(p.read_text())
        except ValueError:
            problems.append(f"读不出 {p.name}")
            continue
        k = kept["shard"]
        seen[k] += 1
        if kept["shards"] != shards:
            problems.append(f"第 {k} 台按 {kept['shards']} 台划分，应为 {shards}")
        if kept["digest"] != version:
            problems.append(f"第 {k} 台测的不是同一版本")
        for name, part, parts, *result in kept["runs"]:
            runs.setdefault(name, []).append((part, parts, (*result, "")))
        print(f"第 {k} 台：{len(kept['runs'])} 份，{kept['ended_at'] - kept['began_at']:.0f} 秒，{time.strftime('%H:%M:%S', time.gmtime(kept['began_at']))} UTC 开始")
    problems += [f"缺第 {k} 台的记录" for k in range(1, shards + 1) if not seen[k]]
    problems += [f"第 {k} 台有 {n} 份记录" for k, n in sorted(seen.items()) if n > 1]
    problems += [f"不在清单里 {n}" for n in sorted(runs.keys() - set(names))]
    for n in names:
        got = sorted(runs.get(n, []), key=lambda x: x[:2])
        if not got or [x[:2] for x in got] != [(k, got[0][1]) for k in range(got[0][1])]:
            problems.append(f"{n} 各份不齐或有重复：{[x[:2] for x in got]}")
    return {n: [x[2] for x in sorted(runs[n], key=lambda x: x[:2])] for n in names if n in runs}, problems


def finish(files: int, took: list, total: Counter, failed: list, problems: list, how: str) -> int:
    print(f"{files} 个文件，收集 {total['收集']} 项，执行 {total['执行']} 项，跳过 {total['跳过']} 项，{how}。最慢：" + "，".join(f"{n} {s:.0f} 秒" for s, n in sorted(took, reverse=True)[:5]))
    for p in problems:
        print(f"未通过：{p}")
    print(f"失败：{sorted(failed)}" if failed else "" if problems else "全部通过")
    return 1 if failed or problems else 0


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__.partition("。")[0])
    args.add_argument("workers", type=int, nargs="?", default=max(5, os.cpu_count() or 1))
    args.add_argument("--shard", type=int, nargs=2, metavar=("K", "N"), help="只跑分给第 K 台的，共 N 台")
    args.add_argument("--merge", type=int, metavar="N", help="不跑测试，汇总 N 台的记录")
    args.add_argument("--out", type=Path, help="各台记录的目录")
    a = args.parse_args()
    shard, shards = a.shard or (1, 1)
    if (a.out is None) != (a.shard is None and a.merge is None) or a.shard and a.merge is not None or not 1 <= shard <= shards or a.merge is not None and a.merge < 1:
        args.error("分台参数不合格")
    workers, began = a.workers, time.time()
    found = list((ROOT / "tests").glob("test_*.py"))
    nested = [p for p in (ROOT / "tests").rglob("*test*.py") if p.name.startswith("test_") and p.parent != ROOT / "tests" or p.name.endswith("_test.py")]
    if not found or nested:
        print(f"测试文件须直接放在 tests/ 下并以 test_ 开头：{[str(p) for p in nested]}")
        return 1
    failed, took, total = [], [], Counter()

    def settle(name: str, results: list) -> None:
        seconds, output, counts, ok = merge(results)
        took.append((seconds, name))
        print(f"== {name} {seconds:.1f} 秒，{output}", flush=True)
        total.update(counts)
        if not ok:
            failed.append(name)

    if a.merge:
        done, problems = gather(sorted(p.name for p in found), a.merge, a.out)
        for name, results in done.items():
            settle(name, results)
        return finish(len(found), took, total, failed, problems, f"{a.merge} 台机器")
    compileall.compile_dir(ROOT / "src", quiet=2)  # 各进程都以 -B 运行，不先编译就要各自重复编译一遍
    cost = estimator({p.name: p.stat().st_size for p in found}, known := expected_seconds())
    timed = bool(known.keys() & {p.name for p in found})  # 全无历史时预计值不是秒，不拆
    parts = {p: min(workers, max(1, math.ceil(cost(p.name) / PART_SECONDS))) if timed and p.name not in WHOLE else 1 for p in found}
    todo = assign([(p, n) for p in found for n in range(parts[p])], lambda u: cost(u[0].name) / parts[u[0]], shard, shards)  # 长的先跑，少等尾巴；次序确定
    todo.sort(key=lambda u: u[0].name in known)  # 没有历史的估不准，最先跑
    done, runs = {p: {} for p in found}, []
    with tempfile.TemporaryDirectory() as results, ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(run, p, Path(results), n, parts[p]): (p, n) for p, n in todo}
        for job in as_completed(jobs):
            path, n = jobs[job]
            seconds, code, record, output = done[path][n] = job.result()
            runs.append([path.name, n, parts[path], seconds, code, record])
            if a.shard:
                print(f"== {path.name} 第 {n + 1}/{parts[path]} 份 {seconds:.1f} 秒，退出码 {code}{'' if record else '，没有结束记录'}\n{output}", flush=True)
            elif len(done[path]) == parts[path]:
                settle(path.name, [done[path][k] for k in range(parts[path])])
    if not a.shard:
        return finish(len(found), took, total, failed, [], f"{workers} 路并行")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"shard-{shard}.json").write_text(json.dumps({"shard": shard, "shards": shards, "digest": digest(), "began_at": began, "ended_at": time.time(), "runs": runs}))
    bad = sorted({r[0] for r in runs if r[4] or r[5] is None})
    print(f"第 {shard}/{shards} 台：{len(runs)} 份，{time.time() - began:.0f} 秒，{workers} 路并行。" + (f"失败：{bad}" if bad else "本台各份都正常结束，是否通过以汇总为准"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(run_one(*sys.argv[2:]) if sys.argv[1:2] == ["--one"] else main())
