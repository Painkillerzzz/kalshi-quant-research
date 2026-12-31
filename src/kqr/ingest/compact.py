"""无损压缩已封段：PYTHONPATH=src python -m kqr.ingest.compact --data-dir <目录> [--watch | --undo]

录制入口会自动启动它；也可单独对停录的目录运行一次。只处理 sealed/，不碰正在写的段、清单与其他证据。
顺序固定：压缩 → 落盘 → 从磁盘读回并还原核对 → 改名发布 → 删除原文。任何一步中断，原文或压缩段至少有一份完整。
--undo 按同样的顺序把压缩段换回原文，供退回早期版本之前使用，须先停录。
"""

import argparse
import fcntl
import io
import json
import os
import stat
import sys
import time
import uuid
from pathlib import Path

from kqr.core.canonical import sha256
from kqr.core.durable import sync
from kqr.ingest.evidence import SHA
from kqr.ingest.segments import FORMAT, MARKER_NAME, PACKED, PACKING, PLAIN, StoreFailed, _fsync_dir, _parse, load_segment, mark, pack, private, read_regular, restores

EVERY_S = 10.0


def _owned(path: Path, kind) -> None:
    """本人所有、他人不可访问的真实文件或目录，不是链接。"""
    try:
        s = path.lstat()
    except OSError as e:
        raise StoreFailed(f"{path.name} 缺失或不可访问（{type(e).__name__}）") from None
    if not kind(s.st_mode):
        raise StoreFailed(f"{path.name} 是链接，或类型不对")
    if s.st_uid != os.geteuid() or stat.S_IMODE(s.st_mode) & 0o077:
        raise StoreFailed(f"{path.name} 不属于当前用户，或他人可以访问；数据目录由录制入口打开一次即收紧")


def check_directory(root: Path) -> None:
    """确认是本系统的数据目录。在任何写入之前调用，路径填错时不改动任何东西。清单丢失不妨碍压缩。"""
    for path in (root, *(root / d for d in ("open", "sealed", "adopted", "damaged", "blobs"))):
        _owned(path, stat.S_ISDIR)


def lock(path: Path, *, wait: bool):
    """不截断、不跟随链接地打开锁文件并加锁。拿不到返回 None。"""
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    except OSError as e:
        raise StoreFailed(f"{path.name} 无法作为锁文件打开（{type(e).__name__}）") from None
    if not stat.S_ISREG(os.fstat(fd).st_mode) or os.fstat(fd).st_nlink != 1:
        os.close(fd)
        raise StoreFailed(f"{path.name} 不是独立的普通文件")
    f = os.fdopen(fd, "r+b")
    try:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            f.close()
            return None
    except BaseException:
        f.close()
        raise
    return f


def _check_segment(name: str, content: bytes) -> None:
    """名称、内容与格式都符合才处理：恰好以自身摘要命名的其他文件也不碰。"""
    if not SHA.fullmatch(name) or sha256(content) != name:
        raise StoreFailed(f"段文件 {name[:12]} 摘要不符，保留原样")
    for i, line in enumerate(io.BytesIO(content)):
        rec = _parse(line) if line.endswith(b"\n") else None
        if rec is None or i == 0 and (rec["kind"] != "header" or rec.get("format") != FORMAT):
            raise StoreFailed(f"段文件 {name[:12]} 不是 {FORMAT} 格式，保留原样")


def _put(target: Path, data: bytes, good) -> None:
    """落盘并从磁盘读回，核对通过才发布。"""
    tmp = target.with_name(f"{uuid.uuid4()}{PACKING}")
    try:
        with open(tmp, "xb", opener=private) as f:
            f.write(data)
            f.flush()
            sync(f.fileno())
        del data
        if not good(read_regular(tmp)):
            raise StoreFailed(f"段文件 {target.name[:12]} 写入后不能还原，保留原样")
        os.chmod(tmp, 0o400)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def compact_segment(root: Path, name: str) -> int | None:
    """返回省下的字节数。内容、格式或权限不符时不处理、不删除。压缩后不更小则保留原文，返回空。"""
    sealed = root / "sealed"
    plain, packed = sealed / f"{name}{PLAIN}", sealed / f"{name}{PACKED}"
    _owned(plain, stat.S_ISREG)
    content = read_regular(plain)
    _check_segment(name, content)
    size = len(content)
    if not (os.path.lexists(packed) and restores(read_regular(packed), name)):
        stored = pack(content)
        del content
        if len(stored) >= size:
            return None
        mark(root)
        _put(packed, stored, lambda data: restores(data, name))
    else:
        mark(root)
    _fsync_dir(sealed)  # 压缩段的目录项先落盘，再删原文
    saved = size - packed.stat().st_size
    plain.unlink()
    _fsync_dir(sealed)
    return saved


def compact(root: Path, reported: set[str], kept: set[str] | None = None) -> tuple[int, int]:
    """压缩现有的全部原文段，先旧后新。单段失败只报告一次，不影响其余。返回 (段数, 省下的字节)。

    kept 收集压缩后不更小的段，再次调用时跳过。
    """
    done = saved = 0
    kept = set() if kept is None else kept
    waiting = [(p.lstat().st_mtime_ns, p.name.removesuffix(PLAIN)) for p in (root / "sealed").glob(f"*{PLAIN}")]
    for _, name in sorted(waiting):
        if name in kept or name == MARKER_NAME:
            continue
        try:
            if (less := compact_segment(root, name)) is None:
                kept.add(name)
                continue
            saved += less
            done += 1
        except (StoreFailed, OSError) as e:
            if name not in reported:
                reported.add(name)
                print(json.dumps({"alert": "compaction_failed", "segment": name[:12], "reason": f"{type(e).__name__}: {e}"}, ensure_ascii=False), file=sys.stderr, flush=True)
    return done, saved


def undo(root: Path) -> int:
    """把压缩段逐个换回原文，全部完成后撤去标记。返回段数。中断后重跑即可继续。"""
    sealed, done = root / "sealed", 0
    for packed in sorted(sealed.glob(f"*{PACKED}")):
        name = packed.name.removesuffix(PACKED)
        _owned(packed, stat.S_ISREG)
        plain = sealed / f"{name}{PLAIN}"
        if not os.path.lexists(plain):
            _put(plain, load_segment(root, name), lambda data, name=name: sha256(data) == name)
        elif sha256(read_regular(plain)) != name:
            raise StoreFailed(f"段文件 {name[:12]} 的原文已损坏，压缩段保留")
        _fsync_dir(sealed)
        packed.unlink()
        done += 1
    _fsync_dir(sealed)
    (sealed / f"{MARKER_NAME}{PLAIN}").unlink(missing_ok=True)
    _fsync_dir(sealed)
    return done


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="无损压缩已封段")
    p.add_argument("--data-dir", required=True, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--watch", action="store_true", help="持续运行，直到启动它的进程退出")
    mode.add_argument("--undo", action="store_true", help="停录后把压缩段换回原文，以便退回早期版本。所需空间为原文大小")
    a = p.parse_args(argv)
    root, parent, reported, kept = a.data_dir, os.getppid(), set(), set()
    held = []
    try:
        check_directory(root)
        held.append(lock(root / "compact.lock", wait=a.watch))
        if held[-1] is None:
            print("另一个压缩进程正在处理该目录", file=sys.stderr)
            return 1
        for tmp in (root / "sealed").glob(f"*{PACKING}"):  # 上次被强杀的残留。持锁之后才清理，因此不会碰到正在写的
            tmp.unlink(missing_ok=True)
        if a.undo:
            held.append(lock(root / "writer.lock", wait=False))
            if held[-1] is None:
                print("该目录正在录制，请先停录", file=sys.stderr)
                return 1
            print(f"已换回 {undo(root)} 段原文")
            return 0
        os.nice(10)
        while True:
            done, saved = compact(root, reported, kept)
            if not a.watch:
                print(f"压缩 {done} 段，省下 {saved / 1e6:.1f} MB，不更小而保留原文 {len(kept)} 段，失败 {len(reported)} 段")
                return 1 if reported else 0
            if os.getppid() != parent:
                return 0
            time.sleep(EVERY_S)
    except StoreFailed as e:
        print(f"未处理：{e}", file=sys.stderr)
        return 1
    finally:
        for f in filter(None, held):
            f.close()


if __name__ == "__main__":
    sys.exit(main())
