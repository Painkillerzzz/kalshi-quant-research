"""按测试文件并行跑全量 pytest，用例与单进程相同。任一文件失败、没有用例或没跑完，整体即失败。

用法：python tools/run_tests.py [并行数]，默认取处理器数。最后列出最慢的文件，便于跟踪耗时。
"""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(path: Path) -> tuple[Path, int, float, str]:
    start = time.monotonic()
    r = subprocess.run([sys.executable, "-B", "-m", "pytest", str(path)], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    return path, r.returncode, time.monotonic() - start, r.stdout


def main() -> int:
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count() or 1
    files = sorted((ROOT / "tests").glob("test_*.py"), key=lambda p: -p.stat().st_size)  # 大文件先跑，少等尾巴
    nested = [p for p in (ROOT / "tests").rglob("*test*.py") if p.name.startswith("test_") and p.parent != ROOT / "tests" or p.name.endswith("_test.py")]
    if not files or nested:
        print(f"测试文件须直接放在 tests/ 下并以 test_ 开头：{[str(p) for p in nested]}")
        return 1
    failed, took = [], []
    with ThreadPoolExecutor(workers) as pool:
        for done in as_completed([pool.submit(run, p) for p in files]):
            path, code, seconds, output = done.result()
            took.append((seconds, path.name))
            print(f"== {path.name} {seconds:.1f} 秒，退出码 {code}\n{output}", flush=True)
            if code:  # 5 表示没有收集到用例，同样算失败
                failed.append(path.name)
    print(f"{len(files)} 个文件，{workers} 路并行。最慢：" + "，".join(f"{n} {s:.0f} 秒" for s, n in sorted(took, reverse=True)[:5]))
    print(f"失败：{sorted(failed)}" if failed else "全部通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
