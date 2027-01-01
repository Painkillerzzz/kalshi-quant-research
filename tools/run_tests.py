"""按测试文件并行跑全量 pytest，用例与单进程相同。任一文件失败、没有用例或没跑完，整体即失败。

是否跑完不只看退出码：每个进程记下选中的全部用例和各自的阶段结果，逐项核对。进程中途以 0 退出时没有记录；
pytest 会话被提前结束时，没跑的用例会缺结果。

用法：python tools/run_tests.py [并行数]，默认取处理器数。最后列出最慢的文件，便于跟踪耗时。

预计耗时长的文件先跑，免得最后只剩一个长文件。预计值取自 tools/test_seconds.json（macOS 执行机实测，秒）；它只影响先后，
跑哪些文件始终以 tests/ 下实际存在的为准，文件缺失、过时或有多余条目都不影响结果。

分到多台机器时，每台跑 --shard K N --out 目录，最后用 --merge N --out 目录 汇总：各片须测同一版本，合起来恰好是全部文件，
每项用例恰有一组完整结果，否则不通过。
"""

import argparse
import compileall
import hashlib
import json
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


class Recorder:
    """pytest 插件：记下选中的用例，以及每项用例各阶段的结果。"""

    def __init__(self):
        self.collected, self.reports = [], []

    def pytest_collection_finish(self, session):
        self.collected = [i.nodeid for i in session.items]

    def pytest_runtest_logreport(self, report):
        self.reports.append([report.nodeid, report.when, report.outcome])


def run_one(path: str, record: str) -> int:
    """子进程：跑一个文件，会话正常返回后才写记录。"""
    import pytest

    sys.path[0] = str(ROOT)  # 与 python -m pytest 相同，不让 tools/ 进入导入路径
    seen = Recorder()
    code = int(pytest.main([path], plugins=[seen]))
    Path(record).write_text(json.dumps({"collected": seen.collected, "reports": seen.reports}))
    return code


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


def run(path: Path, results: Path) -> tuple[Path, float, str, Counter, bool, dict]:
    start, record = time.monotonic(), results / f"{path.stem}.json"
    r = subprocess.run([sys.executable, "-B", __file__, "--one", str(path), str(record)], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    kept = json.loads(record.read_text()) if record.exists() else {"collected": [], "reports": []}
    counts, problems = check(**kept) if record.exists() else (Counter(), ["没有结束记录"])
    if r.returncode:
        problems.append(f"退出码 {r.returncode}")
    note = f"收集 {counts['收集']}，执行 {counts['执行']}，跳过 {counts['跳过']}" + "".join(f"\n  {p}" for p in problems)
    return path, time.monotonic() - start, f"{note}\n{r.stdout}", counts, not problems, {"recorded": record.exists(), "code": r.returncode, **kept}


def expected_seconds() -> dict[str, float]:
    """历史耗时。读不出或不合格的条目当作没有。"""
    try:
        known = json.loads((ROOT / "tools/test_seconds.json").read_text())
        return {n: float(s) for n, s in known.items() if type(s) in (int, float) and 0 <= s < float("inf")}
    except (OSError, ValueError, AttributeError):
        return {}


def estimator(sizes: dict[str, int], known: dict[str, float]) -> Callable[[str], float]:
    """预计耗时。没有历史的文件（新增或改名）按大小折算：乘以已知文件每字节耗时的中位数；全无历史时即按大小。"""
    rates = [known[n] / size for n, size in sizes.items() if n in known and size]
    rate = median(rates) if rates else 1.0
    return lambda n: known.get(n, sizes[n] * rate)


def assign(names: list[str], cost: Callable[[str], float], shards: int) -> list[list[str]]:
    """names 已从长到短；依次交给当前预计累计最短的一片，相同时取编号小的。每个文件恰好归一片。"""
    out, load = [[] for _ in range(shards)], [0.0] * shards
    for n in names:
        k = load.index(min(load))
        out[k].append(n)
        load[k] += cost(n)
    return out


def content_digest() -> str:
    """被测内容的摘要。各片与汇总须一致，否则不是对同一版本的检查。"""
    h = hashlib.sha256()
    for p in sorted(p for d in ("src", "tests", "tools") for p in (ROOT / d).rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        data = p.read_bytes()
        h.update(f"{p.relative_to(ROOT).as_posix()}\0{len(data)}\0".encode() + data)
    return h.hexdigest()


def merge(names: list[str], digest: str, shards: int, parts: list[dict]) -> tuple[Counter, list[str]]:
    """核对各片的记录，返回（计数，问题）。names 为本地检出实有的测试文件；任何一片缺失、重复、没跑完、版本不同，或文件有漏有重，都是问题。"""
    total, problems, ran = Counter(), [], Counter()
    got = Counter(p["shard"] for p in parts)
    problems += [f"缺第 {k} 片" for k in range(1, shards + 1) if not got[k]]
    problems += [f"第 {k} 片有 {n} 份" for k, n in sorted(got.items()) if n > 1 or not 1 <= k <= shards]
    for p in parts:
        if p["shards"] != shards:
            problems.append(f"第 {p['shard']} 片按 {p['shards']} 片划分，应为 {shards}")
        if p["digest"] != digest:
            problems.append(f"第 {p['shard']} 片测的不是同一版本")
        for name, r in p["files"].items():
            ran[name] += 1
            counts, bad = check(r["collected"], r["reports"]) if r["recorded"] else (Counter(), ["没有结束记录"])
            total += counts
            problems += [f"{name} {b}" for b in bad] + ([f"{name} 退出码 {r['code']}"] if r["code"] else [])
    problems += [f"没有跑 {n}" for n in names if not ran[n]]
    problems += [f"跑了 {k} 次 {n}" for n, k in sorted(ran.items()) if k > 1]
    problems += [f"不在清单里 {n}" for n in sorted(ran) if n not in names]
    return total, problems


def test_files() -> list[Path] | None:
    files = sorted((ROOT / "tests").glob("test_*.py"))
    nested = [p for p in (ROOT / "tests").rglob("*test*.py") if p.name.startswith("test_") and p.parent != ROOT / "tests" or p.name.endswith("_test.py")]
    if files and not nested:
        return files
    print(f"测试文件须直接放在 tests/ 下并以 test_ 开头：{[str(p) for p in nested]}")
    return None


def merge_main(out: Path, shards: int) -> int:
    files = test_files()
    if files is None:
        return 1
    parts = [json.loads(p.read_text()) for p in sorted(out.rglob("shard-*.json"))]
    total, problems = merge([p.name for p in files], content_digest(), shards, parts)
    for p in sorted(parts, key=lambda p: p["shard"]):
        print(f"第 {p['shard']} 片：{len(p['files'])} 个文件，{p['ended_at'] - p['began_at']:.0f} 秒")
    if parts:
        print(f"自最早一片开始至汇总核对完成 {time.time() - min(p['began_at'] for p in parts):.0f} 秒，含分片之间的等待")
    print(f"{len(files)} 个文件，收集 {total['收集']} 项，执行 {total['执行']} 项，跳过 {total['跳过']} 项")
    print("\n".join(["未通过：", *problems]) if problems else "全部通过")
    return 1 if problems else 0


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__.partition("。")[0])
    args.add_argument("workers", type=int, nargs="?", default=os.cpu_count() or 1)
    args.add_argument("--shard", type=int, nargs=2, metavar=("K", "N"), help="只跑 N 片中的第 K 片，须同时给出 --out")
    args.add_argument("--merge", type=int, metavar="N", help="不跑测试，核对 --out 下 N 片的记录")
    args.add_argument("--out", type=Path, help="分片记录的目录")
    a = args.parse_args()
    if (a.shard or a.merge is not None) and not a.out or a.shard and not 1 <= a.shard[0] <= a.shard[1] or a.merge is not None and a.merge < 1:
        args.error("分片参数不合格")
    if a.merge:
        return merge_main(a.out, a.merge)
    began, files = time.time(), test_files()
    if files is None:
        return 1
    compileall.compile_dir(ROOT / "src", quiet=2)  # 各进程都以 -B 运行，不先编译就要各自重复编译一遍
    cost = estimator({p.name: p.stat().st_size for p in files}, expected_seconds())
    names = sorted((p.name for p in files), key=lambda n: (-cost(n), n))
    if a.shard:
        names = assign(names, cost, a.shard[1])[a.shard[0] - 1]
    failed, took, total, records = [], [], Counter(), {}
    with tempfile.TemporaryDirectory() as results, ThreadPoolExecutor(a.workers) as pool:
        for done in as_completed([pool.submit(run, ROOT / "tests" / n, Path(results)) for n in names]):
            path, seconds, output, counts, ok, records[path.name] = done.result()
            took.append((seconds, path.name))
            print(f"== {path.name} {seconds:.1f} 秒，{output}", flush=True)
            total += counts
            if not ok:
                failed.append(path.name)
    if a.shard:
        a.out.mkdir(parents=True, exist_ok=True)
        part = {"shard": a.shard[0], "shards": a.shard[1], "digest": content_digest(), "began_at": began, "ended_at": time.time(), "files": records}
        (a.out / f"shard-{a.shard[0]}.json").write_text(json.dumps(part))
    print(f"{len(names)} 个文件，收集 {total['收集']} 项，执行 {total['执行']} 项，跳过 {total['跳过']} 项，{a.workers} 路并行。最慢：" + "，".join(f"{n} {s:.0f} 秒" for s, n in sorted(took, reverse=True)[:5]))
    print(f"失败：{sorted(failed)}" if failed else "全部通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(run_one(*sys.argv[2:]) if sys.argv[1:2] == ["--one"] else main())
