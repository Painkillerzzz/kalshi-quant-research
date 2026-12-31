"""把已写入的数据推到持久介质。

macOS 的 fsync 只交给磁盘，不要求磁盘清空自身缓存，断电仍可能丢失；真正的保证是 F_FULLFSYNC。
部分文件系统（多为网络盘）不支持它，此时退回 fsync。
"""

import fcntl
import os

_FULL = getattr(fcntl, "F_FULLFSYNC", None)  # 仅 macOS 有


def sync(fd: int) -> None:
    if _FULL is not None:
        try:
            fcntl.fcntl(fd, _FULL)
            return
        except OSError:
            pass  # 真正的写盘错误会由下面的 fsync 再次报出
    os.fsync(fd)
