"""临时计时用（issue #145）：在同一台机器上依次原样运行各配置的 tools/run_tests.py。测完即删。
参数为若干 配置:目录:并行数。每次运行前后只多做计时、内存采样与保留逐项记录。"""
import contextlib
import json
import os
import re
import runpy
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path


def one(workers):
    keep = Path(tempfile.mkdtemp())
    tempfile.TemporaryDirectory = lambda *a, **k: contextlib.nullcontext(str(keep))
    sys.argv = ["tools/run_tests.py", workers]
    code = 1
    try:
        runpy.run_path(str(Path("tools/run_tests.py").resolve()), run_name="__main__")
    except SystemExit as e:
        code = e.code or 0
    items, got = {}, {}
    for f in sorted(keep.glob("*.json")):  # 一个文件可能分几份记录
        r = json.loads(f.read_text())
        for node, when, outcome in r["reports"]:
            got.setdefault(node, []).append(f"{when}:{outcome}")
        items |= dict.fromkeys(r["collected"])
    items = {n: ",".join(got.get(n, [])) for n in items}
    print("ITEMS " + json.dumps(items))
    sys.exit(code)


def memory(top, peak):
    """每秒合计全部后代进程的常驻内存。"""
    while top.poll() is None:
        rows = [list(map(int, x.split())) for x in subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, text=True).stdout.splitlines()]
        kids, mine = {}, 0
        for pid, parent, rss in rows:
            kids.setdefault(parent, []).append((pid, rss))
        todo = [top.pid]
        while todo:
            for pid, rss in kids.get(todo.pop(), []):
                mine += rss
                todo.append(pid)
        peak[0] = max(peak[0], mine)
        time.sleep(1)


if sys.argv[1] == "--one":
    one(sys.argv[2])
failed, seen = 0, {}
for spec in sys.argv[1:]:
    name, where, workers = spec.split(":")
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=where, capture_output=True, text=True).stdout.strip()
    start, peak = time.monotonic(), [0]
    p = subprocess.Popen([sys.executable, "-B", __file__, "--one", workers], cwd=where, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    threading.Thread(target=memory, args=(p, peak), daemon=True).start()
    out = p.stdout.read()
    code, seconds = p.wait(), time.monotonic() - start
    head, _, items = out.rpartition("ITEMS ")
    items = json.loads(items or "{}")
    files = {m[0]: float(m[1]) for m in re.findall(r"^== (test_\w+\.py) ([\d.]+) 秒", head, re.M)}
    print("[bench] " + json.dumps({"config": name, "sha": sha, "workers": workers, "seconds": round(seconds, 1), "code": code, "load_before": os.getloadavg()[0], "peak_mb": peak[0] // 1024, "collected": len(items), "files": files}, ensure_ascii=False), flush=True)
    if code:
        failed = 1
        print(head[-20000:], flush=True)
    for n, got in items.items():
        seen.setdefault(n, {})[name] = got
names = [s.split(":")[0] for s in sys.argv[1:]]
plain = "setup:passed,call:passed,teardown:passed"
for n, by in sorted(seen.items()):
    if any(by.get(k) != plain for k in names):  # 各配置结果不全是正常通过的：新增、跳过、失败
        print("[item] " + json.dumps([n, by]), flush=True)
print("[common] " + str(sum(all(by.get(k) == plain for k in names) for by in seen.values())))
sys.exit(failed)
