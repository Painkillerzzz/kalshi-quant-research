"""备份与恢复。备份可在录制期间进行：只复制不可变文件，SQLite 用在线备份。"""

import json
import os
import shutil
import sqlite3
import time
from pathlib import Path

from kqr.core.canonical import sha256
from kqr.ingest.segments import SegmentReader, StoreFailed

# 顺序有意义：先列段再列对象。对象先于引用它的记录落盘，因此列出的段所引用的对象必然已存在。
PARTS = ("sealed", "adopted", "damaged", "blobs")


def _sync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _copy(source: Path, target: Path) -> str:
    """返回内容摘要。目标已存在且相同则跳过，不同则报错。"""
    data = source.read_bytes()
    name = sha256(data)
    if source.parent.name in ("sealed", "blobs") and source.stem != name:
        raise StoreFailed(f"源文件 {source.name[:12]} 摘要不符，停止备份")
    if target.exists():
        if sha256(target.read_bytes()) != name:
            raise StoreFailed(f"备份中已有同名但内容不同的文件 {target.name[:12]}")
        return name
    tmp = target.with_name(target.name + ".tmp")
    tmp.unlink(missing_ok=True)
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, target)
    return name


def backup(root: Path, dest: Path) -> Path:
    """增量备份。返回本次目录清单的路径；清单最后写入，没有清单的备份视为未完成。"""
    root, dest = Path(root), Path(dest)
    stamp = f"{time.time_ns()}"
    dest.mkdir(parents=True, exist_ok=True)
    if dest.resolve().is_relative_to(root.resolve()):
        raise ValueError("备份不能放在数据目录之内")
    db = dest / f"manifest-{stamp}.sqlite3"
    source, target = sqlite3.connect(f"file:{root / 'manifest.sqlite3'}?mode=ro", uri=True), sqlite3.connect(db)
    try:
        source.backup(target)
    finally:
        source.close()
        target.close()
    _sync(db)
    files = {}
    for part in PARTS:
        (dest / part).mkdir(exist_ok=True)
        for p in sorted((root / part).iterdir()):
            if p.suffix != ".tmp":
                files[f"{part}/{p.name}"] = _copy(p, dest / part / p.name)
        _sync(dest / part)
    catalog = {"format": "backup/1", "manifest": db.name, "manifest_sha256": sha256(db.read_bytes()), "files": files}
    path = dest / f"backup-{stamp}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(catalog, indent=1, sort_keys=True))
    _sync(tmp)
    os.replace(tmp, path)
    _sync(dest)
    return path


def restore(catalog_path: Path, root: Path) -> None:
    """恢复到空目录。任一文件缺失或摘要不符即中止，不留下看似可用的目录。"""
    catalog_path, root = Path(catalog_path), Path(root)
    catalog, dest = json.loads(catalog_path.read_text()), catalog_path.parent
    if catalog.get("format") != "backup/1":
        raise StoreFailed("备份格式未知")
    if root.exists() and any(root.iterdir()):
        raise StoreFailed("恢复目标不为空")
    work = root.with_name(root.name + ".restoring")
    if work.exists():
        raise StoreFailed(f"存在未完成的恢复目录 {work.name}，请先检查")
    for part in (*PARTS, "open"):
        (work / part).mkdir(parents=True)
    wanted = {**catalog["files"], catalog["manifest"]: catalog["manifest_sha256"]}
    for name, digest in wanted.items():
        source = dest / name
        if not source.is_file() or sha256(source.read_bytes()) != digest:
            shutil.rmtree(work)
            raise StoreFailed(f"备份文件缺失或损坏: {name[:24]}")
        target = work / ("manifest.sqlite3" if name == catalog["manifest"] else name)
        shutil.copyfile(source, target)
        if name.startswith(("sealed/", "blobs/")):
            target.chmod(0o444)
        _sync(target)
    for _ in SegmentReader(work).records():
        pass
    if root.exists():
        root.rmdir()
    os.replace(work, root)
    _sync(root.parent)
