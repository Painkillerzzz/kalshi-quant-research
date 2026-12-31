"""把已写入的数据推到持久介质。

macOS 的 fsync 只交给磁盘，不要求磁盘清空自身缓存，断电仍可能丢失；真正的保证是 F_FULLFSYNC。
部分文件系统（多为网络盘）不支持它，此时退回 fsync。
"""

import errno
import fcntl
import os
import sqlite3

_FULL = getattr(fcntl, "F_FULLFSYNC", None)  # 仅 macOS 有
_UNSUPPORTED = {errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOTTY, errno.EINVAL}  # 只有明确不支持才降级


def sync(fd: int) -> None:
    if _FULL is not None:
        try:
            fcntl.fcntl(fd, _FULL)
            return
        except OSError as e:
            if e.errno not in _UNSUPPORTED:
                raise  # 真正的写盘错误只报这一次，随后的 fsync 可能照样成功
    os.fsync(fd)


def out_of_space(error: BaseException | None) -> bool:
    """是否因空间、配额或 inode 用尽而失败。只看明确的错误码，不看剩余容量，也不看只是先后发生的其他异常。"""
    while error is not None:
        if isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT):
            return True
        if isinstance(error, sqlite3.Error) and (getattr(error, "sqlite_errorcode", None) or 0) & 0xFF == sqlite3.SQLITE_FULL:
            return True
        error = error.__cause__
    return False
