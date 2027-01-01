"""追加写段文件、清单与检查点。

持久化边界是 fsync 返回的那一刻。清单可以由已封段文件重建，所以段文件是唯一事实来源。
目录：open/ 正在写，sealed/<sha256>.jsonl 不可变（可由 compact.py 换成等价的 .jsonl.xz），adopted/ 被接管孤段的原文件，damaged/ 中部损坏或读回与写入不符的段（保全证据，不进清单），blobs/<sha256> 二进制对象。

内容按摘要复用，观测按 (recorder_instance_id, ingest_seq) 唯一：同样的字节收到两次就是两次观测。
"""

import contextlib
import fcntl
import hashlib
import io
import json
import lzma
import os
import re
import sqlite3
import stat
import time
import uuid
from bisect import bisect_left
from pathlib import Path

from kqr.core.canonical import sha256
from kqr.core.durable import sync

CHUNK = 2**20  # 一次写出或读回的字节数
SYNC_BYTES = 8 * 2**20  # 写出这么多即刷盘一次，单条记录之内也一样：一次刷盘的量有上限，慢盘才看得出进展
FORMAT = "raw-segment/1"  # 已冻结，不兼容的变更须换版本。/0 为早期试验格式，明确拒读

SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_segments(
  sha256 TEXT PRIMARY KEY, recorder_instance_id TEXT NOT NULL, environment TEXT NOT NULL,
  records INTEGER NOT NULL, bytes INTEGER NOT NULL,
  first_ingest_seq INTEGER, last_ingest_seq INTEGER, first_received_at_ns INTEGER, last_received_at_ns INTEGER,
  header TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS record_index(
  key TEXT NOT NULL, ingest_seq INTEGER NOT NULL, value TEXT NOT NULL, PRIMARY KEY(key, ingest_seq));
CREATE TABLE IF NOT EXISTS checkpoints(stream TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS adoptions(
  original TEXT PRIMARY KEY, segment_sha256 TEXT, kept_bytes INTEGER NOT NULL, dropped_bytes INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS damages(
  original TEXT PRIMARY KEY, sha256 TEXT NOT NULL, intact_prefix_bytes INTEGER NOT NULL, intact_after_damage INTEGER NOT NULL);
"""


class StoreFailed(RuntimeError):
    """写盘失败后存储不可再用，必须停采。"""


def open_regular(path: Path):
    """只打开普通文件，不跟随链接，遇到管道等特殊文件立即失败而不是阻塞。上级目录须由调用方核对。"""
    try:
        f = open(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb")
    except OSError as e:
        raise StoreFailed(f"文件缺失或不可读: {path.parent.name}/{path.name[:12]}（{type(e).__name__}）") from None
    if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
        f.close()
        raise StoreFailed(f"不是普通文件: {path.parent.name}/{path.name[:12]}")
    return f


def read_regular(path: Path) -> bytes:
    with open_regular(path) as f:
        return f.read()


def listing(directory: Path, suffix: str) -> list[Path]:
    """目录中以 suffix 结尾的成员，按名称排序。列不出即报错：Path.glob 遇到读目录出错会当成没有文件，坏段与证据就会被漏掉。"""
    try:
        return sorted(p for p in directory.iterdir() if p.name.endswith(suffix))
    except OSError as e:
        raise StoreFailed(f"目录 {directory.name} 无法列出（{type(e).__name__}），不能确认其中有什么") from e


# 已封段的压缩存放。段内容与段名都不变：段名仍是原文摘要，解压后必须逐字节还原，否则拒读
PLAIN, PACKED = ".jsonl", ".jsonl.xz"
ENCODING = "sealed-xz/1"
PACKED_HEAD = b'{"encoding":"sealed-xz/1"}\n'
FOREVER = 2**63 - 1
_DIGEST_TAIL = re.compile(rb'"raw_sha256":"[0-9a-f]{64}"\}\n?\Z')
_EMPTY_TAIL = b'"raw_sha256":""}\n'
# 目录里一旦有压缩段就放这一份标记。早期版本不认识压缩段，清单丢失时会把目录当成空的，从零号重新写起；
# 它们会把标记当成段读，见到不认识的格式即报错退出。本版本一律忽略它
MARKER = b'{"kind":"header","format":"requires:sealed-xz/1"}\n'
MARKER_NAME = sha256(MARKER)


def pack(content: bytes) -> bytes:
    """每条记录的 raw_sha256 可由 raw 算出，又几乎不可压缩，因此留空存放。逐行送入，不另外持有整段的副本。"""
    c = lzma.LZMACompressor(preset=3)
    out = [c.compress(PACKED_HEAD)]
    for line in io.BytesIO(content):
        out.append(c.compress(_DIGEST_TAIL.sub(_EMPTY_TAIL, line) if line.endswith(b"\n") else line))
    return b"".join([*out, c.flush()])


def _unpacked(stored: bytes, parse: bool):
    """逐行还原，给出 (原文行, 解析结果或 None)。是否还原正确由调用方以段名核对。"""
    try:
        with lzma.open(io.BytesIO(stored)) as lines:
            if lines.readline() != PACKED_HEAD:
                raise ValueError
            for line in lines:
                row = None
                if line.endswith(_EMPTY_TAIL):
                    row = json.loads(line)
                    row["raw_sha256"] = digest = sha256(row["raw"])
                    line = line[:-3] + digest.encode() + b'"}\n'
                elif parse:
                    row = json.loads(line)
                yield line, row
    except (lzma.LZMAError, EOFError, ValueError, KeyError, TypeError, AttributeError):
        raise StoreFailed("压缩段无法还原") from None


def unpack(stored: bytes) -> bytes:
    return b"".join(line for line, _ in _unpacked(stored, False))


def restores(stored: bytes, name: str) -> bool:
    """压缩内容能否还原出该段。逐行核对，不持有原文。"""
    h = hashlib.sha256()
    try:
        for line, _ in _unpacked(stored, False):
            h.update(line)
    except StoreFailed:
        return False
    return h.hexdigest() == name


def segment_names(root: Path) -> set[str]:
    """已封段的名称，不论如何存放。压缩替换的瞬间两种会同时存在。"""
    return {p.name.partition(".")[0] for suffix in (PLAIN, PACKED) for p in listing(root / "sealed", suffix)} - {MARKER_NAME}


def has_segment(root: Path, name: str) -> bool:
    """只看两个可能的位置，不列目录。"""
    return any(os.path.lexists(root / "sealed" / f"{name}{suffix}") for suffix in (PLAIN, PACKED))


def open_segment(root: Path, name: str):
    """返回 (文件, 是否压缩)。只会由原文换成压缩，因此先试原文再试压缩，与压缩同时进行也不会落空。"""
    try:
        return open_regular(root / "sealed" / f"{name}{PLAIN}"), False
    except StoreFailed as e:
        try:
            return open_regular(root / "sealed" / f"{name}{PACKED}"), True
        except StoreFailed:
            raise e from None


def stored_segment(root: Path, name: str) -> tuple[bytes, bool]:
    """返回 (存放的字节, 是否压缩)，已按段名核对。"""
    f, packed = open_segment(root, name)
    with f:
        stored = f.read()
    if not (restores(stored, name) if packed else sha256(stored) == name):
        raise StoreFailed(f"段文件 {name[:12]} 摘要不符或无法还原")
    return stored, packed


def load_segment(root: Path, name: str) -> bytes:
    """原文，已按段名核对。"""
    f, packed = open_segment(root, name)
    with f:
        return restored(name, f.read(), packed)


def restored(name: str, stored: bytes, packed: bool) -> bytes:
    """由段文件存放的字节还原原文，按段名核对。"""
    content = unpack(stored) if packed else stored
    if sha256(content) != name:
        raise StoreFailed(f"段文件 {name[:12]} 摘要不符")
    return content


def put_file(path: Path, data: bytes, suffix: str = ".tmp") -> None:
    """原子写出一个只读小文件并落盘：要么没有，要么完整。"""
    tmp = path.with_name(f"{uuid.uuid4()}{suffix}")
    try:
        with open(tmp, "xb", opener=private) as f:
            f.write(data)
            f.flush()
            sync(f.fileno())
        os.chmod(tmp, 0o400)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    _fsync_dir(path.parent)


def mark(root: Path) -> None:
    """写下标记并落盘。须在删除第一份原文之前完成。"""
    path = root / "sealed" / f"{MARKER_NAME}{PLAIN}"
    if os.path.lexists(path):
        if read_regular(path) != MARKER:
            raise StoreFailed("压缩标记的内容不符")
        return
    put_file(path, MARKER, PACKING)


PACKING = ".packing"  # 压缩进程的临时文件。与录制端的 .tmp 分开，后者启动时会清掉上次中断的残留


EXPECTED = ".sha256"  # open/ 中与段文件同名加此后缀：封段前登记的应有摘要。不放进清单库，清单可以丢失重建，这份证据不能随之消失
PARTS = ("open", "sealed", "adopted", "damaged", "blobs")
_STORE_FILES = re.compile(r"writer\.lock|compact\.lock|manifest\.sqlite3(-wal|-shm|-journal)?")
_BACKUP_FILES = re.compile(r"manifest-\d+\.sqlite3(-wal|-shm|-journal)?|backup-\d+\.json|[0-9a-f-]{36}\.tmp")
_MEMBERS = re.compile(r"[0-9a-f]{64}(\.jsonl(\.xz)?)?|[0-9a-f-]{36}-\d+\.jsonl(\.sha256)?|[0-9a-f-]{36}\.(tmp|packing)")


def _lstat(path: Path):
    try:
        return path.lstat()
    except FileNotFoundError:  # 目录正被另一个进程使用，列出后恰好换下
        return None


def _recognised(path: Path, *, backup: bool = False) -> None:
    """只读核对。已有的非空目录须认得出是本系统的，认不出的一律拒绝，不论权限宽窄。

    子目录与文件的类型都对、属于当前用户，文件没有别的链接（否则改权限会连带改到目录以外）；并且有本系统的标志文件，或除本系统的成员外别无他物。
    """
    mine = _BACKUP_FILES if backup else _STORE_FILES
    sign = re.compile(r"backup-\d+\.json") if backup else re.compile(r"writer\.lock|manifest\.sqlite3")
    if not os.path.lexists(path):
        return
    top = path.lstat()
    if not stat.S_ISDIR(top.st_mode):
        raise StoreFailed(f"{path} 不是真实目录")
    if top.st_uid != os.geteuid():
        raise StoreFailed(f"{path} 不属于当前用户")

    def sound(p: Path, s, *, directory: bool = False) -> None:
        right = stat.S_ISDIR(s.st_mode) if directory else stat.S_ISREG(s.st_mode) and s.st_nlink == 1
        if not right or s.st_uid != os.geteuid():
            raise StoreFailed(f"{path} 中的 {p.relative_to(path)} 类型不对、是链接或另有链接，或不属于当前用户；未改动任何内容")

    signed, strange, parts = False, [], []
    for p in path.iterdir():
        if (s := _lstat(p)) is None:
            continue
        if p.name in PARTS:
            sound(p, s, directory=True)
            parts.append(p)
        elif mine.fullmatch(p.name):
            sound(p, s)
            signed = signed or bool(sign.fullmatch(p.name))
        else:
            strange.append(p.name)
    if strange and not (signed and (path / "sealed").is_dir()):
        raise StoreFailed(f"{path} 不是本系统的目录（其中有 {strange[0][:40]}）；未改动任何内容，请另选空目录或不存在的路径")
    if not backup:  # 备份目录里的成员只新增，不改动
        for p in (p for d in parts for p in d.iterdir() if _MEMBERS.fullmatch(p.name)):
            if s := _lstat(p):
                sound(p, s)


def _owner_only(path: Path) -> None:
    if stat.S_IMODE(path.stat().st_mode) & 0o077:
        path.chmod(0o700)
        if stat.S_IMODE(path.stat().st_mode) & 0o077:
            raise StoreFailed(f"{path} 所在的文件系统不支持权限控制，不能存放原始数据")


def own_directory(path: Path) -> None:
    """确认或新建只许所有者进入的备份目录。先只读核对，全部符合才动手；须在写入任何数据之前调用。"""
    _recognised(path, backup=True)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    _owner_only(path)


def claim_directory(root: Path):
    """核对或新建数据目录并取得写锁，返回锁。取得锁之前不改动已有的任何内容，权限也不例外；取得之后再核对一次，然后收紧。"""
    _recognised(root)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = lock_file(root / "writer.lock")
    if lock is None:
        raise StoreFailed("另一个写进程正在使用该目录")
    try:
        _recognised(root)
        _owner_only(root)
        for d in PARTS:
            (root / d).mkdir(mode=0o700, exist_ok=True)
        _tighten(root)
    except BaseException:
        lock.close()
        raise
    return lock


def lock_file(path: Path, *, wait: bool = False):
    """打开锁文件并加锁：不截断，不跟随链接，须是独立的普通文件。已被占用时返回空。"""
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    except OSError as e:
        raise StoreFailed(f"{path.name} 无法作为锁文件打开（{type(e).__name__}）") from None
    if not stat.S_ISREG(os.fstat(fd).st_mode) or os.fstat(fd).st_nlink != 1:
        os.close(fd)
        raise StoreFailed(f"{path.name} 不是独立的普通文件")
    f = os.fdopen(fd, "r+b")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
    except BlockingIOError:
        f.close()
        return None
    except BaseException:
        f.close()
        raise
    return f


_UUID4 = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")


def clear_leftovers(directory: Path, suffix: str) -> None:
    """删除上次中断留下的临时文件。只删认得出是本系统写的：名称是本系统的格式，且是本人所有、他人不可访问、没有别的链接的普通文件；其余原样保留。

    调用者须先持有相应的锁，否则会删掉另一个进程正在写的文件。
    """
    for path in listing(directory, suffix):
        s = _lstat(path)
        if s and _UUID4.fullmatch(path.name.removesuffix(suffix)) and stat.S_ISREG(s.st_mode) and s.st_nlink == 1 and s.st_uid == os.geteuid() and not s.st_mode & 0o077:
            path.unlink(missing_ok=True)


def private(path, flags) -> int:
    """open 的 opener：新建的文件只有所有者可读写。"""
    return os.open(path, flags, 0o600)


def _tighten(root: Path) -> None:
    """早期版本写下的子目录与文件也收紧，拷到别处时不再带着宽松的权限。只碰认得出的成员，不递归，不跟随链接。持锁后调用。"""
    members = [root / d for d in PARTS] + [p for p in root.iterdir() if _STORE_FILES.fullmatch(p.name)]
    members += [p for d in PARTS for p in (root / d).iterdir() if _MEMBERS.fullmatch(p.name)]
    for p in members:
        with contextlib.suppress(FileNotFoundError):  # 压缩进程可能恰好换下原文
            mode = p.lstat().st_mode
            if stat.S_IMODE(mode) & 0o077 and (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                p.chmod(stat.S_IMODE(mode) & 0o700)


_ENCODER = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"))


def _dump(record: dict) -> bytes:
    return _ENCODER.encode(record).encode() + b"\n"


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        sync(fd)
    finally:
        os.close(fd)


def _parse(line: bytes) -> dict | None:
    try:
        rec = json.loads(line)
        ok = isinstance(rec, dict) and "kind" in rec and ("raw" not in rec or sha256(rec["raw"]) == rec["raw_sha256"])
    except (ValueError, KeyError, AttributeError):
        return None
    return rec if ok else None


def _valid_prefix(data: bytes) -> tuple[int, list[dict], int]:
    """返回完整前缀的长度、其中的记录，以及首个坏行之后仍完好的记录数。

    后者为零是普通的残缺尾部；大于零说明段中部损坏，不能当作尾部截掉。
    """
    end, records = 0, []
    while (nl := data.find(b"\n", end)) >= 0:
        rec = _parse(data[end:nl])
        if rec is None or (not records and rec["kind"] != "header"):
            break
        records.append(rec)
        end = nl + 1
    return end, records, sum(_parse(x) is not None for x in data[end:].split(b"\n")[:-1])


def adopted_segment(data: bytes) -> tuple[str | None, int, bool]:
    """被接管原件的有效前缀所对应的段名、字节数，以及其后是否还有完整的坏行。没有完整记录时不产生段，段名为空。

    残缺尾部只有半行。其后还有整行坏数据，就分不清是接管时已有的，还是原件后来受损；前缀对不上现有的段时不得采信。
    """
    end, records, _ = _valid_prefix(data)
    return sha256(data[:end]) if len(records) > 1 else None, end, b"\n" in data[end:]


def _origin(path: Path) -> tuple[str, int]:
    """未封段的文件名：写它的录制实例与首个采集序号。"""
    instance, _, first = path.name.removesuffix(".jsonl").rpartition("-")
    return instance, int(first)


class _Tally:
    """一段的清单内容，随写入累计。"""

    def __init__(self, header: dict, line: bytes):
        self.header, self.hash = header, hashlib.sha256(line)
        self.rows, self.bytes, self.index = 0, len(line), []
        self.seqs = self.times = (None, None)

    def add(self, rows: list[tuple], data: bytes) -> None:
        self.hash.update(data)
        self.rows += len(rows)
        self.bytes += len(data)
        self.seqs = _span(self.seqs, [seq for seq, *_ in rows])
        self.times = _span(self.times, [at for _, _, at, _ in rows if at is not None])
        self.index += [(index[0], seq, index[1]) for seq, _, _, index in rows if index is not None]


def _span(known: tuple, more: list) -> tuple:
    more = more + [x for x in known if x is not None]
    return min(more, default=None), max(more, default=None)


class SegmentStore:
    full = False  # 直接写盘没有待写队列，见 writer.py

    def __init__(self, root: Path, *, environment: str, config: dict | None = None, fault=lambda point: None, clock=time.time_ns):
        if environment not in ("prod", "demo", "synthetic"):
            raise ValueError("必须显式给出采集环境")
        self.root, self.environment, self._fault, self._clock = Path(root), environment, fault, clock
        self.recorder_instance_id = str(uuid.uuid4())
        self._config = config or {}
        self._lock = claim_directory(self.root)
        os.close(private(self.root / "manifest.sqlite3", os.O_CREAT | os.O_RDWR))  # SQLite 的附属文件沿用主文件的权限
        self.db = sqlite3.connect(self.root / "manifest.sqlite3", isolation_level=None, check_same_thread=False)  # 可整体交给写盘线程，见 writer.py。任一时刻只有一个线程使用
        self._file, self._count = None, 0
        self.failed = self._abandoned = False
        self._failure: Exception | None = None  # 首个写盘错误。其后各路的失败都归因于它
        self._synced = float("-inf")
        self._unsynced = 0  # 已写出而未刷盘的字节数
        self.progress = 0  # 每写出、读回一块或刷盘、封段一次即加一，停机时据此分辨慢与卡死
        self.claims: set[str] = set()  # 正在录制的逻辑订阅。目录只有一个写进程，因此在此登记即全局唯一
        try:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute("PRAGMA fullfsync=ON")  # 以下两项只在 macOS 起作用，含义同 core/durable.py
            self.db.execute("PRAGMA checkpoint_fullfsync=ON")
            self.db.executescript(SCHEMA)
            self._clear_temporaries()
            self.rebuild_manifest()
            self._adopt_orphans()
            if self.db.execute("SELECT 1 FROM raw_segments WHERE environment<>?", (environment,)).fetchone():
                raise StoreFailed("目录内已有其他环境的数据")
            for (header,) in self.db.execute("SELECT header FROM raw_segments"):
                if (found := json.loads(header).get("format")) != FORMAT:
                    raise StoreFailed(f"目录内有 {found} 格式的段，本版本只读 {FORMAT}")
        except BaseException:
            self.db.close()
            self._lock.close()
            raise
        self._seq = self.db.execute("SELECT coalesce(max(last_ingest_seq), -1) FROM raw_segments").fetchone()[0] + 1

    # ---- 写入 ----

    def append(self, record: dict) -> dict:
        """写入一条记录。返回后尚不保证持久，须等 flush。"""
        rec, line = self.prepare(record)
        self.write([(rec["ingest_seq"], line, rec.get("received_at_ns"), rec.get("index"))])
        return rec

    def prepare(self, record: dict) -> tuple[dict, bytes]:
        """编上采集序号，给出记录与待写的一行。不碰磁盘。各行须按序号先后逐一交给 write。"""
        self.check()
        rec = {**record, "ingest_seq": self._seq}
        if "raw" in rec:
            rec["raw_sha256"] = sha256(rec["raw"])
        line = _dump(rec)
        self._seq += 1
        return rec, line

    def write(self, rows: list[tuple]) -> None:
        """写入一批：(采集序号, 一行, 收到时刻, 索引)，合成一次写出。段的统计与摘要在此累计，封段时不再逐行解析。"""
        self.check()
        if self._file is None:
            self._open_segment(rows[0][0])
        data = b"".join([line for _, line, *_ in rows])

        def put():
            for at in range(0, len(data), CHUNK):
                part = memoryview(data)[at : at + CHUNK]
                self._file.write(part)
                self._unsynced += len(part)
                self.progress += 1
                if self._unsynced >= SYNC_BYTES:
                    self._push()

        self._guard(put)
        self._tally.add(rows, data)
        self._count += len(rows)
        self._fault("after_write")

    @property
    def unsealed(self) -> int:
        """当前段的记录数。各路共用，达到上限时由最先看到的一路封段。"""
        return self._count if self._file is not None else 0

    def check(self) -> None:
        if self.failed:
            raise StoreFailed(f"存储此前写入失败: {self._failure}") from self._failure

    def put_blob(self, data: bytes) -> str:
        """先于引用它的记录落盘。相同内容只存一份。"""
        self.check()
        name = sha256(data)
        self._guard(lambda: self._write_once(self.root / "blobs" / name, name, data))
        return name

    def blob(self, name: str) -> bytes:
        data = (self.root / "blobs" / name).read_bytes()
        if sha256(data) != name:
            raise StoreFailed(f"对象 {name[:12]} 摘要不符")
        return data

    def verify(self, name: str) -> None:
        """一个已封段仍可读，且内容与摘要相符。"""
        stored_segment(self.root, name)

    def flush(self, *, unless_within_s: float = 0.0) -> None:
        """返回后，此前 append 的记录不会因进程或主机重启而丢失。

        unless_within_s 供多路定时刷盘共用：该时长内已刷过则跳过。各路都按同一间隔调用时，最长未落盘时间不超过间隔的两倍。
        """
        if self._file is None or unless_within_s and time.monotonic() - self._synced < unless_within_s:
            return

        self._guard(self._push)
        self._fault("after_fsync")

    def _push(self) -> None:
        self._file.flush()
        self._fault("before_fsync")
        sync(self._file.fileno())
        self._synced, self._unsynced = time.monotonic(), 0
        self.progress += 1

    def seal(self, checkpoints: dict | None = None) -> str | None:
        """封段、写清单，最后推进检查点。检查点永远不早于它依赖的数据。"""
        digest = None
        if self._file is not None and self._count:
            self.flush()
            self._file.close()
            path, self._file = self._path, None
            digest = self._guard(lambda: self._promote(path), StoreFailed)  # 读回不符同样使存储不可再用，检查点不再推进
            self.progress += 1
        if checkpoints:
            self._guard(lambda: self._advance(checkpoints))
            self._fault("after_checkpoint")
        return digest

    def _advance(self, checkpoints: dict) -> None:
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.db.executemany(
                "INSERT INTO checkpoints VALUES(?,?) ON CONFLICT(stream) DO UPDATE SET value=excluded.value",
                [(k, json.dumps(v)) for k, v in checkpoints.items()],
            )

    def first_indexed(self, key: str) -> str | None:
        """已封段中该键最早的登记值。"""
        row = self.db.execute("SELECT value FROM record_index WHERE key=? ORDER BY ingest_seq LIMIT 1", (key,)).fetchone()
        return row[0] if row else None

    def checkpoint(self, stream: str):
        row = self.db.execute("SELECT value FROM checkpoints WHERE stream=?", (stream,)).fetchone()
        return json.loads(row[0]) if row else None

    def abandon(self, reason: str) -> None:
        """另一线程仍卡在写盘中而必须退出时调用。不再碰文件与清单，目录锁留到进程结束；未落盘的记录没有保存。"""
        self._failure = self._failure or TimeoutError(reason)
        self.failed = self._abandoned = True

    def close(self) -> None:
        if self._abandoned:
            return
        try:
            if not self.failed:
                self.seal()
        finally:
            if self._file:
                try:
                    self._file.close()
                except OSError:
                    pass  # 已按写盘失败处理
            try:
                self.db.close()
            except sqlite3.Error:
                if not self.failed:
                    raise
            finally:
                self._lock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _guard(self, action, *also):
        try:
            return action()
        except (OSError, sqlite3.Error, *also) as e:
            self.failed, self._failure = True, self._failure or e
            raise StoreFailed(f"写盘失败，停止采集: {self._failure}") from self._failure

    def _open_segment(self, first: int) -> None:
        self._path = self.root / "open" / f"{self.recorder_instance_id}-{first}.jsonl"
        header = {
            "kind": "header",
            "format": FORMAT,
            "environment": self.environment,
            "recorder_instance_id": self.recorder_instance_id,
            "opened_at_ns": self._clock(),
            "config": self._config,
        }

        line = _dump(header)

        def create():
            self._file = open(self._path, "xb", opener=private)
            self._file.write(line)
            _fsync_dir(self.root / "open")

        self._guard(create)
        self._count, self._tally, self._unsynced = 0, _Tally(header, line), len(line)

    # ---- 封段与恢复 ----

    def _write_once(self, target: Path, name: str, data: bytes) -> None:
        """临时名每次不同，因此上次中断留下的只读残留不会挡住重试。"""
        if _lstat(target):
            if sha256(target.read_bytes()) != name:
                raise StoreFailed(f"已有文件 {name[:12]} 内容与摘要不符")
            return
        tmp = target.with_name(f"{uuid.uuid4()}.tmp")
        with open(tmp, "xb", opener=private) as f:
            f.write(data)
            f.flush()
            sync(f.fileno())
        os.chmod(tmp, 0o400)
        self._fault("before_rename")
        os.replace(tmp, target)
        _fsync_dir(target.parent)

    def _clear_temporaries(self) -> None:
        """未改名的临时文件没有被任何记录引用，其来源仍在 open/，可以删除。调用时已持有写锁。"""
        for d in ("open", "sealed", "blobs"):
            clear_leftovers(self.root / d, ".tmp")

    def _promote(self, path: Path) -> str:
        """写完并已刷盘的段直接改名进入 sealed/，不再写第二遍。改名是原子的，中断时文件恰在其中一处：在 open/ 的下次接管，在 sealed/ 的下次补登记。

        读回整个文件求摘要，须与写入时累计的相同。不逐行解析：那是上千万步的纯 Python 计算，即使在另一线程也会拖住接收。
        不符的移入 damaged/：改动可能恰好仍是合法的记录（例如收到时刻变了一位），接管时逐行检查看不出来。
        应有的摘要在读回之前先落盘在段文件旁边，因此移走之前中断或移走失败的，即使清单也丢失，下次接管仍认得出。
        """
        name = self._tally.hash.hexdigest()
        expected = path.with_name(path.name + EXPECTED)
        put_file(expected, name.encode())
        found = hashlib.sha256()
        with open(path, "rb") as f:
            while data := f.read(CHUNK):
                found.update(data)
                self.progress += 1
        if found.hexdigest() != name:
            self._set_aside(path)
            raise StoreFailed(f"段 {path.name} 读回的内容与写入的不符")
        target = self.root / "sealed" / f"{name}.jsonl"
        if _lstat(target):
            raise StoreFailed(f"已有段文件 {name[:12]}，不应再次封出")  # 段头含录制实例与时刻，不会相同
        os.chmod(path, 0o400)
        self._fault("before_rename")
        os.replace(path, target)
        _fsync_dir(self.root / "sealed")
        _fsync_dir(self.root / "open")
        self._fault("after_seal")
        self._enter(name, self._tally)
        self._fault("after_manifest")
        expected.unlink()
        return name

    def _set_aside(self, path: Path) -> None:
        os.replace(path, self.root / "damaged" / path.name)
        _fsync_dir(self.root / "damaged")
        _fsync_dir(path.parent)

    def _publish(self, source: Path, data: bytes) -> str:
        """以内容摘要命名并原子发布。重复执行结果相同。"""
        name = sha256(data)
        self._write_once(self.root / "sealed" / f"{name}.jsonl", name, data)
        self._fault("after_seal")
        self._register(name, data)
        self._fault("after_manifest")
        return name

    def _register(self, name: str, data: bytes) -> None:
        end, records, _ = _valid_prefix(data)
        if sha256(data) != name or end != len(data):
            raise StoreFailed(f"段文件 {name[:12]} 与摘要不符或内容损坏")
        header = records[0]
        if header.get("format") != FORMAT:
            raise StoreFailed(f"段文件 {name[:12]} 的格式为 {header.get('format')}，本版本只读 {FORMAT}")
        tally = _Tally(header, b"")
        tally.add([(r["ingest_seq"], b"", r.get("received_at_ns"), r.get("index")) for r in records[1:]], b"")
        tally.bytes = len(data)
        self._enter(name, tally)

    def _enter(self, name: str, tally: "_Tally") -> None:
        header = tally.header
        self.db.execute("BEGIN IMMEDIATE")
        # 索引来自段内记录，与清单行同一事务写入，因此丢失检查点或重建 SQLite 后仍然完整
        self.db.executemany("INSERT OR IGNORE INTO record_index VALUES(?,?,?)", tally.index)
        self.db.execute(
            "INSERT OR IGNORE INTO raw_segments VALUES(?,?,?,?,?,?,?,?,?,?)",
            (name, header["recorder_instance_id"], header["environment"], tally.rows, tally.bytes, *tally.seqs, *tally.times,
             json.dumps(header, ensure_ascii=False, sort_keys=True)),
        )
        self.db.execute("COMMIT")

    def rebuild_manifest(self) -> None:
        """清单缺行时由段文件补齐。已登记的段不重读。"""
        known = {r[0] for r in self.db.execute("SELECT sha256 FROM raw_segments")}
        present = segment_names(self.root)
        if known - present:
            raise StoreFailed("清单引用的段文件缺失，须先从备份恢复")
        for name in sorted(present - known):
            self._register(name, load_segment(self.root, name))

    def _adopt_orphans(self) -> None:
        """接管上次未封的段：截去残缺尾行，完整前缀封成新段，原文件移入 adopted/ 保留。

        段中部损坏，或与封段前登记的摘要不符时，整段移入 damaged/ 并登记，不进清单，所覆盖的时段因此成为缺口。
        """
        self._resettle_adopted()
        self._adopt_open()

    def _resettle_adopted(self) -> None:
        """清单重建之后，由 adopted/ 中的原件补回登记。

        前缀正是某个已封段的，照原样登记。段已丢失而原件完好的，由原件重新封出同一段，否则新记录会占用它的序号。
        原件后来受损，或其序号已被别的段占用的，不发布任何段，原样移入 damaged/：相应时段记为缺口；
        完整的段若仍在，以段为准，不因原件受损而产生缺口（见 SegmentReader.damaged_spans）。
        """
        for path in listing(self.root / "adopted", PLAIN):
            if self.db.execute("SELECT 1 FROM adoptions WHERE original=?", (path.name,)).fetchone():
                continue
            data = path.read_bytes()
            name, end, torn = adopted_segment(data)
            if not (name and self.db.execute("SELECT 1 FROM raw_segments WHERE sha256=?", (name,)).fetchone()):
                first, last = _origin(path)[1], None
                if name:
                    last = _parse(data[:end].splitlines()[-1])["ingest_seq"]
                taken = name and self.db.execute("SELECT 1 FROM raw_segments WHERE first_ingest_seq<=? AND last_ingest_seq>=?", (last, first)).fetchone()
                if torn or taken:
                    self._set_aside(path)
                    continue
                if name:
                    self._publish(path, data[:end])
            self.db.execute("INSERT INTO adoptions VALUES(?,?,?,?)", (path.name, name, end, len(data) - end))

    def _adopt_open(self) -> None:
        for path in listing(self.root / "open", PLAIN):
            data = path.read_bytes()
            end, records, after = _valid_prefix(data)
            expected = path.with_name(path.name + EXPECTED)
            if after or _lstat(expected) and read_regular(expected) != sha256(data).encode():  # 已写完并刷盘、正在封段的，内容须与写入时一字不差
                self._set_aside(path)
                continue
            name = self._publish(path, data[:end]) if len(records) > 1 else None
            self.db.execute("INSERT OR IGNORE INTO adoptions VALUES(?,?,?,?)", (path.name, name, end, len(data) - end))
            os.replace(path, self.root / "adopted" / path.name)
            _fsync_dir(self.root / "adopted")
            _fsync_dir(self.root / "open")
        left = {p.name for p in listing(self.root / "open", "")}
        for name in left:
            if name.endswith(EXPECTED) and _MEMBERS.fullmatch(name) and name.removesuffix(EXPECTED) not in left:  # 段仍在的，证据留着
                (self.root / "open" / name).unlink()

        for path in listing(self.root / "damaged", PLAIN):
            data = path.read_bytes()
            end, _, after = _valid_prefix(data)
            self.db.execute("INSERT OR IGNORE INTO damages VALUES(?,?,?,?)", (path.name, sha256(data), end, after))

    @property
    def damages(self) -> list[tuple]:
        """中部损坏或读回与写入不符的段。非空时，相应时段不得用于认证。"""
        return self.db.execute("SELECT * FROM damages ORDER BY original").fetchall()

    def records(self):
        """按采集顺序读出全部已封记录。"""
        for (name,) in self.db.execute("SELECT sha256 FROM raw_segments ORDER BY first_ingest_seq").fetchall():
            yield from _read_sealed(self.root, name)


def _read_sealed(root: Path, name: str):
    f, packed = open_segment(root, name)
    with f:
        stored = f.read()
    return read_sealed(name, stored, packed)


def read_sealed(name: str, stored: bytes, packed: bool, sized=None):
    """由段文件存放的字节逐条给出记录，先按段名核对整段。sized 接收原文的字节数。"""
    if packed:  # 边还原边核对，只留解析结果，不同时持有原文
        h, rows, size = hashlib.sha256(), [], 0
        for line, row in _unpacked(stored, True):
            h.update(line)
            size += len(line)
            rows.append(row)
        found = h.hexdigest()
    else:
        found, rows, size = sha256(stored), (json.loads(x) for x in stored.splitlines()), len(stored)
    if found != name:
        raise StoreFailed(f"段文件 {name[:12]} 摘要不符")
    if sized:
        sized(size)
    header, *body = rows
    del stored, rows
    if header.get("format") != FORMAT:
        raise StoreFailed(f"段文件 {name[:12]} 的格式为 {header.get('format')}，本版本只读 {FORMAT}")
    for i, rec in enumerate(body, 1):
        yield {**rec, "environment": header["environment"], "recorder_instance_id": header["recorder_instance_id"], "raw_ref": f"{name}:{i}"}


class SegmentReader:
    """只读访问，不取写锁，不依赖 SQLite，不改动目录。供离线重建与备份核对使用。"""

    def __init__(self, root: Path):
        self.root = Path(root)
        if not (self.root / "sealed").is_dir():
            raise StoreFailed("不是数据目录")
        found, self._origins = [], set()
        for name in segment_names(self.root):
            f, packed = open_segment(self.root, name)
            try:
                with f, lzma.open(f) if packed else f as lines:
                    if packed and lines.readline() != PACKED_HEAD:
                        raise ValueError
                    instance = json.loads(lines.readline())["recorder_instance_id"]
                    first = json.loads(lines.readline())["ingest_seq"]
                    found.append((first, name))
                    self._origins.add((instance, first))
            except (OSError, EOFError, lzma.LZMAError, ValueError, KeyError, TypeError):
                raise StoreFailed(f"段文件 {name[:12]} 不可读或内容损坏") from None
        self._names = [name for _, name in sorted(found)]
        self._firsts = sorted(first for first, _ in found)

    @property
    def segments(self) -> list[str]:
        return list(self._names)

    @property
    def unsealed(self) -> int:
        """尚未封段的文件数。其内容不参与重建。"""
        return len(listing(self.root / "open", PLAIN))

    def records(self):
        for name in self._names:
            yield from _read_sealed(self.root, name)

    def segment(self, name: str):
        return _read_sealed(self.root, name)

    def damaged_spans(self) -> list[dict]:
        """每个损坏段可能覆盖的时段。段内的时刻已不可信（改动可能恰好是收到时刻，且仍是合法的记录），因此由前后仍完好的段划定：

        起点不晚于此前最后一条已封记录的收到时刻，此前没有段的取 0；止点不早于其后首条即时写入的记录之前一刻，其后没有的没有终点。
        REST 页先取时刻、后写入，读数偏低，不能用来定止点。段内完好的记录若在此之外（例如时钟回拨），再向外放宽。

        同一录制实例从同一序号写起的段仍在的，不算缺口：那是接管时由它封出的完整段，受损的只是留作证据的原件。
        """
        out = []
        for p in listing(self.root / "damaged", PLAIN):
            if _origin(p) in self._origins:
                continue
            rows = [r for x in read_regular(p).split(b"\n") if (r := _parse(x))]
            times = [t for r in rows if (t := r.get("received_at_ns")) is not None]  # 段头的时刻是写盘时取的，积压时晚于其中的记录
            at = bisect_left(self._firsts, _origin(p)[1])
            before = next((t for name in reversed(self._names[:at]) if (t := self._last_time(name)) is not None), 0)
            after = next((r["received_at_ns"] - 1 for name in self._names[at:] for r in self.segment(name) if r["kind"].startswith("ws_") or r["kind"] == "storage_event"), FOREVER)
            out.append({"name": p.name, "start_ns": min([before, after, *times]), "end_ns": max([before, after, *times])})
        return out

    def _last_time(self, name: str) -> int | None:
        last = None
        for r in self.segment(name):
            last = last if r.get("received_at_ns") is None else r["received_at_ns"]
        return last
