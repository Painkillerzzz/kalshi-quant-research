"""原始证据核对：清单登记的、记录引用的，都必须真实存在且摘要相符。

重建、备份、恢复共用。段中记载的对象摘要只说明当时收到过什么，不能证明现在还读得回来。
"""

import os
import re
import sqlite3
import stat
from dataclasses import dataclass
from pathlib import Path

from kqr.core.canonical import sha256
from kqr.ingest.segments import SegmentReader, StoreFailed, _parse

SHA = re.compile(r"[0-9a-f]{64}")
# 各子目录允许的文件名。摘要命名的两类还须与内容一致
NAMES = {
    "sealed": re.compile(r"[0-9a-f]{64}\.jsonl"),
    "adopted": re.compile(r"[0-9a-f-]{36}-\d+\.jsonl"),
    "damaged": re.compile(r"[0-9a-f-]{36}-\d+\.jsonl"),
    "blobs": SHA,
}


def read_regular(path: Path) -> bytes:
    """只读普通文件，不跟随链接。上级目录须由调用方核对。"""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as e:
        raise StoreFailed(f"文件缺失或不可读: {path.parent.name}/{path.name[:12]}（{type(e).__name__}）") from None
    with open(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise StoreFailed(f"不是普通文件: {path.parent.name}/{path.name[:12]}")
        return f.read()


def real_directory(path: Path) -> None:
    if path.is_symlink() or not path.is_dir():
        raise StoreFailed(f"目录缺失或是链接: {path.name}")


def registered(manifest: Path) -> dict[str, dict]:
    """清单登记的段、接管与损坏。没有写进程时按不可变文件打开，不在数据目录留下任何痕迹。"""
    read_regular(manifest)
    wal = manifest.with_name(manifest.name + "-wal")
    live = wal.exists()
    try:
        db = sqlite3.connect(f"{manifest.absolute().as_uri()}?{'mode=ro' if live else 'immutable=1'}", uri=True)
        try:
            db.execute("BEGIN")  # 三张表取自同一快照
            rows = lambda q: {k: v for k, *v in db.execute(q)}  # noqa: E731
            found = {
                "sealed": rows("SELECT sha256, records FROM raw_segments"),
                "adopted": rows("SELECT original, segment_sha256, kept_bytes, dropped_bytes FROM adoptions"),
                "damaged": rows("SELECT original, sha256 FROM damages"),
            }
        finally:
            db.close()
        return registered(manifest) if wal.exists() and not live else found  # 读取期间写进程启动，按有写进程重读
    except sqlite3.Error as e:
        raise StoreFailed(f"清单不可读: {e}") from None


@dataclass(frozen=True)
class Evidence:
    reader: SegmentReader
    files: dict[str, str]  # 本次快照的必需文件 → 摘要
    unregistered: list[str]  # 已封但尚未登记的段：封段与登记之间中断，或列目录时刚封好。下次启动会接管


def verify_evidence(root: Path, manifest: Path | None = None) -> Evidence:
    """返回本次快照应有的完整文件集合；缺一件即失败。

    先读清单再列目录：段先发布后登记，因此清单中有而目录中没有的一定是缺失。
    采集序号在全部已封段之间连续，中间少一段即使清单重建过也能发现。
    """
    root = Path(root)
    known = registered(manifest or root / "manifest.sqlite3")
    for part in NAMES:
        real_directory(root / part)
    reader, files = SegmentReader(root), {}
    if lost := sorted(set(known["sealed"]) - set(reader.segments)):
        raise StoreFailed(f"已登记的段缺失 {len(lost)} 个，首个 {lost[0][:12]}")

    needed, following = {}, 0
    for name in reader.segments:
        read_regular(root / "sealed" / f"{name}.jsonl")
        files[f"sealed/{name}.jsonl"], count = name, 0
        for rec in reader.segment(name):
            if rec["ingest_seq"] != following:
                raise StoreFailed(f"采集序号不连续，{following} 起缺段或重复")
            following, count = following + 1, count + 1
            if "blob_sha256" in rec:
                needed.setdefault(rec["blob_sha256"], set()).add(rec["size_bytes"])
        if name in known["sealed"] and known["sealed"][name] != [count]:
            raise StoreFailed(f"段 {name[:12]} 的记录数与清单不符")

    for part in ("adopted", "damaged"):
        present = {p.name for p in (root / part).iterdir()}
        if lost := sorted(set(known[part]) - present):
            raise StoreFailed(f"{part} 中登记的原文件缺失: {lost[0]}")
        for name in sorted(present):
            data = read_regular(root / part / name)
            row = known[part].get(name)
            if part == "damaged":
                good = row is None or row == [sha256(data)]
                # 损坏段内的引用本身未必可信，对象在则保留，不在不算缺失
                for rec in filter(None, map(_parse, data.split(b"\n"))):
                    ref = str(rec.get("blob_sha256"))
                    if SHA.fullmatch(ref) and (root / "blobs" / ref).is_file():
                        needed.setdefault(ref, set())
            else:
                good = row is None or len(data) == row[1] + row[2] and row[0] in (None, sha256(data[: row[1]]))
            if not good:
                raise StoreFailed(f"{part}/{name} 与登记不符")
            files[f"{part}/{name}"] = sha256(data)

    for name, sizes in sorted(needed.items()):
        if not SHA.fullmatch(name):
            raise StoreFailed("记录引用的对象名不合法")
        data = read_regular(root / "blobs" / name)
        if sha256(data) != name or sizes - {len(data)}:
            raise StoreFailed(f"对象 {name[:12]} 的内容或长度与记录不符")
        files[f"blobs/{name}"] = name
    return Evidence(reader, files, sorted(set(reader.segments) - set(known["sealed"])))
