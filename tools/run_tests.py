"""按测试文件并行跑全量 pytest，用例与单进程相同。任一文件失败、没有用例或没跑完，整体即失败。

是否跑完不只看退出码：每个进程记下选中的全部用例和各自的阶段结果，逐项核对。进程中途以 0 退出时没有记录；
pytest 会话被提前结束时，没跑的用例会缺结果。

用法：python tools/run_tests.py [并行数]，默认取处理器数，至少 5：不少用例在等超时，macOS 执行机只有 3 个处理器，5 路实测更快。最后列出最慢的文件，便于跟踪耗时。

预计耗时长的文件先跑，免得最后只剩一个长文件。预计值取自 tools/test_seconds.json（macOS 执行机实测，秒）；它只影响先后，
跑哪些文件始终以 tests/ 下实际存在的为准，文件缺失、过时或有多余条目都不影响结果。

预计超过 PART_SECONDS 的文件分几份跑，每份一个进程：各自收集整个文件，再按次序轮流取用例，用例编号不变。各份收集到的
必须相同，合起来仍按整个文件逐项核对，漏跑或重跑都算失败。

整体超过 LIMIT_SECONDS 仍没跑完的文件判为失败，列出各线程停在哪一行，并停掉它的整个进程组。工作流的步骤限时 12 分钟，由它停掉时
什么都不会留下，看不出是哪个文件卡住。
"""

import compileall
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
PART_SECONDS = 40
LIMIT_SECONDS = 690  # 须小于工作流中测试步骤的 12 分钟
DUMP_SECONDS = 5  # 等它打出停在哪一行，以及强杀后等它退出
POLL_SECONDS = 0.5  # 隔多久看一次有没有中断
CANCEL = threading.Event()  # 每份自成进程组，终端的 Ctrl-C 传不到：主线程只置位，由各份自己的线程停掉；入口被强杀时由各份自己停（follow）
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


def follow(parent: int) -> None:
    """启动本进程的入口一旦不在，就停掉自己所在的整个进程组。组号就是本进程的编号，本进程还在，不会已归别人。"""
    while os.getppid() == parent:
        time.sleep(POLL_SECONDS)
    os.killpg(os.getpid(), signal.SIGKILL)


def run_one(path: str, record: str, part: str, parts: str, parent: str) -> int:
    """子进程：跑一个文件的一份，会话正常返回后才写记录。"""
    threading.Thread(target=follow, args=(int(parent),), daemon=True).start()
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


def stop(p: subprocess.Popen) -> None:
    """停掉没跑完的一份。不是中断时先发 SIGABRT，pytest 会打出各线程停在哪一行；不管打没打出来，都强杀整个进程组。

    每份只由启动它的线程等待、发信号和回收。强杀之前没有回收过，编号就不会已归别的进程。
    """
    try:
        if not CANCEL.is_set():
            os.kill(p.pid, signal.SIGABRT)
            CANCEL.wait(DUMP_SECONDS)  # 此时中断就不再等
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):  # 整组都已退出、只差回收时，macOS 会这样报
            pass
    try:
        p.wait(DUMP_SECONDS)
    except subprocess.TimeoutExpired:  # 停在内核里杀不掉，不再等它
        pass


def run(path: Path, results: Path, part: int, parts: int, deadline: float) -> tuple[float, int, dict | None, str]:
    """返回（秒，退出码，记录，输出）。"""
    start, record = time.monotonic(), results / f"{path.stem}.{part}.json"
    if start >= deadline or CANCEL.is_set():
        return 0.0, 124, None, "到总时限或中断时还没有开始\n"
    with (results / f"{path.stem}.{part}.log").open("w+", encoding="utf-8", errors="replace") as log:  # 写文件而非管道：子孙进程占着管道时，读的一方会一直等
        p = subprocess.Popen([sys.executable, "-B", __file__, "--one", str(path), str(record), str(part), str(parts), str(os.getpid())], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, process_group=0)
        code, note = None, ""
        while code is None:
            try:
                code = p.wait(min(POLL_SECONDS, max(0, deadline - time.monotonic())))
            except subprocess.TimeoutExpired:
                if CANCEL.is_set() or time.monotonic() >= deadline:
                    stop(p)
                    code, note = 124, f"到总时限或中断时仍没有跑完（第 {part + 1} 份，共 {parts} 份）\n"
        log.seek(0)
        output = note + log.read()
    return time.monotonic() - start, code, json.loads(record.read_text()) if record.exists() and not note else None, output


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


def main() -> int:
    deadline = time.monotonic() + LIMIT_SECONDS
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else max(5, os.cpu_count() or 1)
    found = list((ROOT / "tests").glob("test_*.py"))
    nested = [p for p in (ROOT / "tests").rglob("*test*.py") if p.name.startswith("test_") and p.parent != ROOT / "tests" or p.name.endswith("_test.py")]
    if not found or nested:
        print(f"测试文件须直接放在 tests/ 下并以 test_ 开头：{[str(p) for p in nested]}")
        return 1
    compileall.compile_dir(ROOT / "src", quiet=2)  # 各进程都以 -B 运行，不先编译就要各自重复编译一遍
    cost = estimator({p.name: p.stat().st_size for p in found}, known := expected_seconds())
    timed = bool(known.keys() & {p.name for p in found})  # 全无历史时预计值不是秒，不拆
    parts = {p: min(workers, max(1, math.ceil(cost(p.name) / PART_SECONDS))) if timed and p.name not in WHOLE else 1 for p in found}
    todo = sorted(((p, n) for p in found for n in range(parts[p])), key=lambda x: (x[0].name in known, -cost(x[0].name) / parts[x[0]], x[0].name, x[1]))  # 没有历史的估不准，最先跑；其余长的先跑，少等尾巴；次序确定
    failed, took, total, done = [], [], Counter(), {p: {} for p in found}
    with tempfile.TemporaryDirectory() as results, ThreadPoolExecutor(workers) as pool:
        try:
            jobs = {pool.submit(run, p, Path(results), n, parts[p], deadline): (p, n) for p, n in todo}
            for job in as_completed(jobs):
                path, n = jobs[job]
                done[path][n] = job.result()
                if len(done[path]) < parts[path]:
                    continue
                seconds, output, counts, ok = merge([done[path][k] for k in range(parts[path])])
                took.append((seconds, path.name))
                print(f"== {path.name} {seconds:.1f} 秒，{output}", flush=True)
                total += counts
                if not ok:
                    failed.append(path.name)
        except BaseException:  # 离开线程池时要等各份结束，先让它们都停下；没开始的会立即返回
            CANCEL.set()
            raise
    print(f"{len(found)} 个文件，收集 {total['收集']} 项，执行 {total['执行']} 项，跳过 {total['跳过']} 项，{workers} 路并行。最慢：" + "，".join(f"{n} {s:.0f} 秒" for s, n in sorted(took, reverse=True)[:5]))
    print(f"失败：{sorted(failed)}" if failed else "全部通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(run_one(*sys.argv[2:]) if sys.argv[1:2] == ["--one"] else main())
