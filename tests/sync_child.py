"""独立进程：按生产导入，经 SegmentStore 真实落盘一条记录，打印期间的全部刷盘调用。不经 conftest.py，没有任何替换。

命令行为目录与情形：ok 照常；unsupported 系统说不支持 F_FULLFSYNC；broken 首选的刷盘调用报 EIO；misread 平台有 F_FULLFSYNC 而生产初始化取了 None。
除注入的故障外，调用都记下并转发给系统，结果如实记录。
"""

import errno
import fcntl
import json
import os
import sys
from pathlib import Path

import kqr.core.durable as durable
from kqr.ingest.segments import SegmentReader, SegmentStore, StoreFailed

root, mode = Path(sys.argv[1]), sys.argv[2]
if mode == "misread":
    fcntl.F_FULLFSYNC, durable._FULL = getattr(fcntl, "F_FULLFSYNC", 51), None
offered = getattr(fcntl, "F_FULLFSYNC", None)
assert offered is not None or sys.platform != "darwin", "macOS 应提供 F_FULLFSYNC"
assert durable._FULL == offered, f"生产配置为 {durable._FULL}，平台提供 {offered}"

calls, real_fcntl, real_fsync = [], fcntl.fcntl, os.fsync
preferred = "fsync" if offered is None else "full"


def recorded(name, call):
    try:
        if name == "full" and mode == "unsupported":
            raise OSError(errno.ENOTSUP, "注入：不支持")
        if name == preferred and mode == "broken":
            raise OSError(errno.EIO, "注入：写盘错误")
        call()
    except OSError as e:
        calls.append([name, errno.errorcode[e.errno]])
        raise
    calls.append([name, "ok"])


store = SegmentStore(root, environment="synthetic")
store.append({"kind": "note", "raw": "x", "received_at_ns": 1})  # 新建段文件时的目录刷盘在记录之前
fcntl.fcntl = lambda fd, op, *a: recorded("full", lambda: real_fcntl(fd, op, *a)) if op == offered else real_fcntl(fd, op, *a)
os.fsync = lambda fd: recorded("fsync", lambda: real_fsync(fd))
try:
    store.flush()
    flushed = True
except StoreFailed:
    flushed = False
during = list(calls)
if flushed:
    store.close()
print(json.dumps({"flushed": flushed, "flush": during, "all": calls, "kept": [r["raw"] for r in SegmentReader(root).records()] if flushed else None}))
