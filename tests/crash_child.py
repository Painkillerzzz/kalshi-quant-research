"""被强杀的子进程：在指定故障点的第 n 次触发时 SIGKILL 自己。"""

import os
import signal
import sys
from pathlib import Path

from kqr.ingest.segments import SegmentStore

root, point, nth = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
hits = 0


def fault(name):
    global hits
    if name == point:
        hits += 1
        if hits == nth:
            os.kill(os.getpid(), signal.SIGKILL)


os.umask(0o022)
store = SegmentStore(root, environment="synthetic", fault=fault)
start = store._seq
for i in range(start, start + 12):
    store.append({"kind": "note", "raw": f"r{i}", "received_at_ns": i, "blob_sha256": store.put_blob(b"same")})
    if i % 2:
        store.flush()
        os.write(1, f"{i}\n".encode())  # 只有 fsync 返回后才声明持久
    if i % 4 == 3:
        store.seal({"s": i})
store.close()
