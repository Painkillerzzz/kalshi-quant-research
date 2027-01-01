"""原始证据核对：清单登记的、记录引用的，都必须真实存在且摘要相符。

重建、备份、恢复共用。段中记载的对象摘要只说明当时收到过什么，不能证明现在还读得回来。
"""

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from kqr.core.canonical import sha256
from kqr.ingest.segments import SegmentReader, StoreFailed, _lstat, _parse, adopted_segment, listing, read_regular, segment_names

SHA = re.compile(r"[0-9a-f]{64}")
# 各子目录允许的文件名。摘要命名的两类还须与内容一致
NAMES = {
    "sealed": re.compile(r"[0-9a-f]{64}\.jsonl"),
    "adopted": re.compile(r"[0-9a-f-]{36}-\d+\.jsonl"),
    "damaged": re.compile(r"[0-9a-f-]{36}-\d+\.jsonl"),
    "blobs": SHA,
}


def member_ok(name: str) -> bool:
    """快照成员的唯一命名规则，生成与消费目录清单时共用。"""
    part, _, base = name.partition("/")
    return part in NAMES and NAMES[part].fullmatch(base) is not None


def real_directory(path: Path) -> None:
    if path.is_symlink() or not path.is_dir():
        raise StoreFailed(f"目录缺失或是链接: {path.name}")


def registered(manifest: Path) -> dict[str, dict]:
    """清单登记的段、接管与损坏。没有写进程时按不可变文件打开，不在数据目录留下任何痕迹。"""
    read_regular(manifest)
    wal = manifest.with_name(manifest.name + "-wal")
    live = _lstat(wal) is not None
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
        return registered(manifest) if _lstat(wal) and not live else found  # 读取期间写进程启动，按有写进程重读
    except sqlite3.Error as e:
        raise StoreFailed(f"清单不可读: {e}") from None


@dataclass(frozen=True)
class Evidence:
    reader: SegmentReader
    files: dict[str, str]  # 本次快照的必需文件 → 摘要。段一律记原文名与原文摘要，与是否压缩存放无关
    unregistered: list[str]  # 已封但尚未登记的段：封段与登记之间中断，或列目录时刚封好。下次启动会接管


def _beyond(root: Path, reader: SegmentReader, part: str, unregistered: set[str], following: int) -> set[str]:
    """录制期间核对时，列出能证明在快照之后才产生的接管与损坏文件，不属于本次快照。证明不了的一律纳入或拒绝。

    文件名含其首个采集序号。序号越过最后一个已封段，说明中间还有段：目录里确有新段，是刚刚写入的；没有，则是段缺失。
    接管原件另按内容判断：先发布封段才移入 adopted/，因此有效前缀对应的段必在目录中。在快照内即属快照，刚出现即在其后，
    两处都没有就是段已丢失，原件是唯一幸存的一份。没有完整记录的原件不对应任何段，恰在末尾时照常纳入。
    """
    late, now = set(), None
    for n in sorted(x for x in unregistered if member_ok(f"{part}/{x}")):
        first, segment = int(n.removesuffix(".jsonl").rsplit("-", 1)[1]), None
        if part == "adopted":
            segment, _, torn = adopted_segment(read_regular(root / part / n))
            if segment in reader.segments:
                continue
            if torn and segment is None:
                raise StoreFailed(f"接管原件 {n} 已受损，无法核对；原件须保留")
        if segment is None and first <= following:
            continue
        now = segment_names(root) if now is None else now
        if segment is not None and segment not in now:
            raise StoreFailed(f"接管原件 {n} 的有效内容没有对应的已封段，段已缺失；原件须保留")
        if first > following and now == set(reader.segments):
            raise StoreFailed(f"{part} 中的文件晚于最后一个已封段，其间的段缺失")
        late.add(n)
    return late


def summary(records) -> tuple[int | None, int, dict[str, set]]:
    """一段的首个采集序号、记录数与引用的对象 {摘要: 长度}。段内序号须连续。"""
    first, count, needed = None, 0, {}
    for rec in records:
        if first is None:
            first = rec["ingest_seq"]
        if rec["ingest_seq"] != first + count:
            raise StoreFailed(f"采集序号不连续，{first + count} 起缺段或重复")
        count += 1
        if "blob_sha256" in rec:
            needed.setdefault(rec["blob_sha256"], set()).add(rec["size_bytes"])
    return first, count, needed


def verify_evidence(root: Path, manifest: Path | None = None, scan=None) -> Evidence:
    """返回本次快照应有的完整文件集合；缺一件即失败。

    先读清单再列目录：段先发布后登记，因此清单中有而目录中没有的一定是缺失。
    采集序号在全部已封段之间连续，中间少一段即使清单重建过也能发现。
    scan 给出时，由 scan(reader) 按段的先后给出 (段名, summary 的结果)，段的读取与核对由它完成。
    """
    root = Path(root)
    known = registered(manifest or root / "manifest.sqlite3")
    for part in NAMES:
        real_directory(root / part)
    reader, files = SegmentReader(root), {}
    if lost := sorted(set(known["sealed"]) - set(reader.segments)):
        raise StoreFailed(f"已登记的段缺失 {len(lost)} 个，首个 {lost[0][:12]}")

    needed, following = {}, 0
    for name, (first, count, objects) in scan(reader) if scan else ((n, summary(reader.segment(n))) for n in reader.segments):
        files[f"sealed/{name}.jsonl"] = name
        if count and first != following:
            raise StoreFailed(f"采集序号不连续，{following} 起缺段或重复")
        following += count
        for ref, sizes in objects.items():
            needed.setdefault(ref, set()).update(sizes)
        if name in known["sealed"] and known["sealed"][name] != [count]:
            raise StoreFailed(f"段 {name[:12]} 的记录数与清单不符")

    for part in ("adopted", "damaged"):
        present = {p.name for p in listing(root / part, "")}
        if lost := sorted(set(known[part]) - present):
            raise StoreFailed(f"{part} 中登记的原文件缺失: {lost[0]}")
        for name in sorted(present - _beyond(root, reader, part, present - set(known[part]), following)):
            if not member_ok(f"{part}/{name}"):
                raise StoreFailed(f"{part} 中有不属于本系统的文件: {name[:40]}，请先移走")
            data = read_regular(root / part / name)
            row = known[part].get(name)
            if part == "damaged":
                good = row is None or row == [sha256(data)]
                # 损坏段内的引用本身未必可信，对象在则保留，不在不算缺失
                for rec in filter(None, map(_parse, data.split(b"\n"))):
                    ref = str(rec.get("blob_sha256"))
                    if SHA.fullmatch(ref) and _lstat(root / "blobs" / ref):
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
