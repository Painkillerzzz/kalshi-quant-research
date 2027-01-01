import functools
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest


@pytest.fixture(scope="session", autouse=True)
def costs_paid_once():
    """两项与断言无关、却逐次重复的开销。只处理测试模块已经导入的部分，子进程不受影响。

    源码摘要：每次回放或建簿都重读并散列整个 src，测试期间源码不变，每个进程真实计算一次。
    刷盘：macOS 的 F_FULLFSYNC 让磁盘清空缓存，只防断电，用例验证不了；这里改用真实的 fsync，与 Linux 相同。
    生产的选用、真实调用、退回与报错由 test_helpers.py 在独立进程里检查，那里不受这里影响。
    """
    changed = pytest.MonkeyPatch()
    for module, name in (("kqr.replay.engine", "source_sha256"), ("kqr.book.build", "code_sha256")):
        if m := sys.modules.get(module):
            changed.setattr(m, name, functools.cache(getattr(m, name)))
    if m := sys.modules.get("kqr.core.durable"):
        changed.setattr(m, "_FULL", None)
    yield
    changed.undo()


@pytest.fixture
def plain_dir():
    """普通用户可写的目录。root 会绕过只读位，掩盖恢复失败，所以子进程一律以普通用户运行。"""
    d = Path(tempfile.mkdtemp(prefix="kqr-", dir="/tmp"))
    if os.geteuid() == 0:
        os.chown(d, 65534, 65534)
    yield d
    shutil.rmtree(d)
