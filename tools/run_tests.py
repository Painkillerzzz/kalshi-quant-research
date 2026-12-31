"""按测试文件并行跑全量 pytest，用例与单进程相同。任一文件失败、没有用例或没跑完，整体即失败。

是否跑完以 pytest 结束时写出的结果文件为准，不只看退出码：进程中途以 0 退出时没有结果文件。

用法：python tools/run_tests.py [并行数]，默认取处理器数。最后列出最慢的文件，便于跟踪耗时。
"""

import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(path: Path, results: Path) -> tuple[Path, float, str, dict | None]:
    """最后一项为用例计数；没有跑完、有失败或没有用例时为空。"""
    start, record = time.monotonic(), results / f"{path.stem}.xml"
    r = subprocess.run([sys.executable, "-B", "-m", "pytest", str(path), f"--junitxml={record}"], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    took, counts = time.monotonic() - start, None
    if r.returncode == 0 and record.exists():
        suite = ET.parse(record).getroot().find("testsuite")
        total, skipped, bad = (int(suite.get(k)) for k in ("tests", "skipped", "errors"))
        if total and not bad and not int(suite.get("failures")):
            counts = {"用例": total, "跳过": skipped}
    return path, took, f"退出码 {r.returncode}，" + (f"用例 {counts['用例']}，跳过 {counts['跳过']}" if counts else "未完整通过" if record.exists() else "没有结束记录") + f"\n{r.stdout}", counts


def main() -> int:
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count() or 1
    files = sorted((ROOT / "tests").glob("test_*.py"), key=lambda p: -p.stat().st_size)  # 大文件先跑，少等尾巴
    nested = [p for p in (ROOT / "tests").rglob("*test*.py") if p.name.startswith("test_") and p.parent != ROOT / "tests" or p.name.endswith("_test.py")]
    if not files or nested:
        print(f"测试文件须直接放在 tests/ 下并以 test_ 开头：{[str(p) for p in nested]}")
        return 1
    failed, took, cases, skipped = [], [], 0, 0
    with tempfile.TemporaryDirectory() as results, ThreadPoolExecutor(workers) as pool:
        for done in as_completed([pool.submit(run, p, Path(results)) for p in files]):
            path, seconds, output, counts = done.result()
            took.append((seconds, path.name))
            print(f"== {path.name} {seconds:.1f} 秒，{output}", flush=True)
            if counts is None:
                failed.append(path.name)
            else:
                cases, skipped = cases + counts["用例"], skipped + counts["跳过"]
    print(f"{len(files)} 个文件，{cases} 项用例，其中跳过 {skipped} 项，{workers} 路并行。最慢：" + "，".join(f"{n} {s:.0f} 秒" for s, n in sorted(took, reverse=True)[:5]))
    print(f"失败：{sorted(failed)}" if failed else "全部通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
