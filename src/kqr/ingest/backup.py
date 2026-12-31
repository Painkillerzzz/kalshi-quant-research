"""备份与恢复。备份可在录制期间进行：只复制不可变文件，SQLite 用在线备份。

先由清单与段内引用算出应有的文件集合并逐个核对，再复制，最后写目录清单。没有目录清单的备份视为未完成。
"""

import json
import os
import re
import shutil
import sqlite3
import time
import uuid
from pathlib import Path

from kqr.core.canonical import digest, sha256
from kqr.core.durable import sync
from kqr.ingest.evidence import NAMES, SHA, member_ok, real_directory, verify_evidence
from kqr.ingest.segments import PACKED, PLAIN, StoreFailed, load_segment, own_directory, private, read_regular, segment_names

FORMAT = "backup/1"


def _sync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        sync(fd)
    finally:
        os.close(fd)


def _write(target: Path, data: bytes, expected: str) -> None:
    """写入、落盘、读回核对。只新建，不覆盖，也不跟随链接。"""
    with open(target, "xb", opener=private) as f:
        f.write(data)
        f.flush()
        sync(f.fileno())
    if sha256(read_regular(target)) != expected:
        raise StoreFailed(f"写入后读回不符: {target.name[:12]}")


def _copy(source: Path, target: Path, expected: str) -> None:
    """目标已存在且相同则跳过，不同则报错。"""
    data = read_regular(source)
    if sha256(data) != expected:
        raise StoreFailed(f"源文件 {source.name[:12]} 摘要不符")
    if os.path.lexists(target):
        if sha256(read_regular(target)) != expected:
            raise StoreFailed(f"备份中已有同名但内容不同的文件 {target.name[:12]}")
        return
    tmp = target.with_name(f"{uuid.uuid4()}.tmp")
    try:
        _write(tmp, data, expected)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def _copy_member(source: Path, target: Path, name: str, expected: str) -> None:
    """段按源处的存放方式复制，按原文核对；备份中已有任一种存放且内容正确即跳过。其余文件原样复制。"""
    if not name.startswith("sealed/"):
        return _copy(source / name, target / name, expected)
    if expected in segment_names(target):
        load_segment(target, expected)
        return
    stored, _, _, packed = load_segment(source, expected)
    out = target / "sealed" / f"{expected}{PACKED if packed else PLAIN}"
    tmp = out.with_name(f"{uuid.uuid4()}.tmp")
    try:
        _write(tmp, stored, sha256(stored))
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)


def _apart(a: Path, b: Path) -> None:
    a, b = a.resolve(), b.resolve()
    if a.is_relative_to(b) or b.is_relative_to(a):
        raise ValueError("数据目录与备份目录不能相互包含")


def backup(root: Path, dest: Path) -> Path:
    """增量备份。返回本次目录清单的路径。源目录缺证据时不写目录清单。"""
    root, dest = Path(root), Path(dest)
    _apart(root, dest)
    own_directory(dest)
    for part in NAMES:
        (dest / part).mkdir(mode=0o700, exist_ok=True)
        real_directory(dest / part)
    stamp = f"{time.time_ns()}"
    db = dest / f"manifest-{stamp}.sqlite3"
    read_regular(root / "manifest.sqlite3")
    try:
        os.close(private(db, os.O_CREAT | os.O_EXCL | os.O_RDWR))
        source, target = sqlite3.connect(f"{(root / 'manifest.sqlite3').absolute().as_uri()}?mode=ro", uri=True), sqlite3.connect(db)
        try:
            source.backup(target)
        finally:
            source.close()
            target.close()
        _sync(db)
        evidence = verify_evidence(root, db)
        for name, expected in evidence.files.items():
            _copy_member(root, dest, name, expected)
        for part in NAMES:
            _sync(dest / part)
        catalog = {"format": FORMAT, "manifest": db.name, "manifest_sha256": sha256(read_regular(db)), "files": evidence.files, "unsealed": evidence.reader.unsealed}
        path, tmp = dest / f"backup-{stamp}.json", dest / f"{uuid.uuid4()}.tmp"
        data = json.dumps({**catalog, "catalog_sha256": digest(catalog)}, indent=1, sort_keys=True).encode()
        _checked(data)  # 恢复端不接受的清单不得发布
        _write(tmp, data, sha256(data))
        os.replace(tmp, path)
    except BaseException as e:
        db.unlink(missing_ok=True)
        if isinstance(e, sqlite3.Error):
            raise StoreFailed(f"清单备份失败: {e}") from e
        raise
    _sync(dest)
    return path


def _checked(data: bytes) -> dict:
    """核对目录清单的结构、自身摘要与每个成员的名称。通过之后才会用到其中的任何路径。"""
    try:
        catalog = json.loads(data)
        claimed = catalog.pop("catalog_sha256")
        files = catalog["files"]
        ok = (
            catalog["format"] == FORMAT
            and claimed == digest(catalog)
            and re.fullmatch(r"manifest-\d+\.sqlite3", catalog["manifest"])
            and all(SHA.fullmatch(d) for d in (catalog["manifest_sha256"], *files.values()))
        )
        for name, expected in files.items():
            part, _, base = name.partition("/")
            ok = ok and member_ok(name) and (part in ("adopted", "damaged") or base.removesuffix(".jsonl") == expected)
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise StoreFailed(f"目录清单无法解析: {type(e).__name__}") from None
    if not ok:
        raise StoreFailed("目录清单的格式、摘要或成员名称不合法")
    return catalog


def restore(catalog_path: Path, root: Path) -> None:
    """恢复到空目录。全部核对通过后才改名发布，失败不留下可用目录。

    暂存目录每次不同名，因此上次中断的残留既不会挡住重试，也不会被当成结果；其中的 SQLite 清单最后写入。
    """
    catalog_path, root = Path(catalog_path), Path(root)
    source = catalog_path.parent
    catalog = _checked(read_regular(catalog_path))
    _apart(source, root)
    if root.is_symlink() or root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise StoreFailed("恢复目标须不存在，或是空目录")
    for part in NAMES:
        real_directory(source / part)
    work = root.with_name(f".{root.name}.restoring-{uuid.uuid4()}")
    work.mkdir(mode=0o700)
    try:
        for part in (*NAMES, "open"):
            (work / part).mkdir(mode=0o700)
        for name, expected in catalog["files"].items():
            _copy_member(source, work, name, expected)
        for part in ("sealed", "blobs"):
            for f in (work / part).iterdir():
                f.chmod(0o400)
        _copy(source / catalog["manifest"], work / "manifest.sqlite3", catalog["manifest_sha256"])
        if verify_evidence(work).files != catalog["files"]:
            raise StoreFailed("恢复出的文件集合与目录清单不符")
        for part in (*NAMES, "open", "."):
            _sync(work / part)
        os.replace(work, root)  # 目标若已被他人写入，改名失败
    except BaseException as e:
        shutil.rmtree(work, ignore_errors=True)
        if isinstance(e, OSError):
            raise StoreFailed(f"恢复失败: {e}") from e
        raise
    _sync(root.parent)
