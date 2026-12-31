"""无损压缩已封段：PYTHONPATH=src python -m kqr.ingest.compact --data-dir <目录> [--watch]

录制入口会自动启动它；也可单独对停录的目录运行一次。只处理 sealed/，不碰正在写的段、清单与其他证据。
顺序固定：压缩 → 落盘 → 从磁盘读回并还原核对 → 改名发布 → 删除原文。任何一步中断，原文或压缩段至少有一份完整。
"""

import argparse
import fcntl
import json
import os
import sys
import time
import uuid
from pathlib import Path

from kqr.core.canonical import sha256
from kqr.core.durable import sync
from kqr.ingest.segments import PACKED, PLAIN, StoreFailed, _fsync_dir, pack, read_regular, unpack

EVERY_S = 10.0


def compact_segment(root: Path, name: str) -> int:
    """返回省下的字节数。原文与段名不符时不处理、不删除。"""
    sealed = root / "sealed"
    plain, packed = sealed / f"{name}{PLAIN}", sealed / f"{name}{PACKED}"
    content = read_regular(plain)
    if sha256(content) != name:
        raise StoreFailed(f"段文件 {name[:12]} 摘要不符，保留原样")
    if not _restores(packed, name):
        tmp = sealed / f"{uuid.uuid4()}.tmp"
        try:
            with open(tmp, "xb") as f:
                f.write(pack(content))
                f.flush()
                sync(f.fileno())
            if not _restores(tmp, name):
                raise StoreFailed(f"段文件 {name[:12]} 压缩后不能还原，保留原文")
            os.chmod(tmp, 0o444)
            os.replace(tmp, packed)
        finally:
            tmp.unlink(missing_ok=True)
    _fsync_dir(sealed)  # 压缩段的目录项先落盘，再删原文
    saved = len(content) - packed.stat().st_size
    plain.unlink()
    _fsync_dir(sealed)
    return saved


def _restores(path: Path, name: str) -> bool:
    if not os.path.lexists(path):
        return False
    try:
        return sha256(unpack(read_regular(path))[0]) == name
    except StoreFailed:
        return False


def compact(root: Path, reported: set[str]) -> tuple[int, int]:
    """压缩现有的全部原文段，先旧后新。单段失败只报告一次，不影响其余。返回 (段数, 省下的字节)。"""
    done = saved = 0
    for plain in sorted((root / "sealed").glob(f"*{PLAIN}"), key=lambda p: p.stat().st_mtime_ns):
        name = plain.name.removesuffix(PLAIN)
        try:
            saved += compact_segment(root, name)
            done += 1
        except (StoreFailed, OSError) as e:
            if name not in reported:
                reported.add(name)
                print(json.dumps({"alert": "compaction_failed", "segment": name[:12], "reason": f"{type(e).__name__}: {e}"}, ensure_ascii=False), file=sys.stderr, flush=True)
    return done, saved


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="无损压缩已封段")
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--watch", action="store_true", help="持续运行，直到启动它的进程退出")
    a = p.parse_args(argv)
    if not (a.data_dir / "sealed").is_dir():
        print("不是数据目录", file=sys.stderr)
        return 1
    parent, reported = os.getppid(), set()
    with open(a.data_dir / "compact.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | (0 if a.watch else fcntl.LOCK_NB))
        except OSError:
            print("另一个压缩进程正在处理该目录", file=sys.stderr)
            return 1
        os.nice(10)
        while True:
            done, saved = compact(a.data_dir, reported)
            if not a.watch:
                print(f"压缩 {done} 段，省下 {saved / 1e6:.1f} MB，失败 {len(reported)} 段")
                return 1 if reported else 0
            if os.getppid() != parent:
                return 0
            time.sleep(EVERY_S)


if __name__ == "__main__":
    sys.exit(main())
