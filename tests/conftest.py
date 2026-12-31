import os
import shutil
import tempfile
from pathlib import Path

import pytest


@pytest.fixture
def plain_dir():
    """普通用户可写的目录。root 会绕过只读位，掩盖恢复失败，所以子进程一律以普通用户运行。"""
    d = Path(tempfile.mkdtemp(prefix="kqr-", dir="/tmp"))
    if os.geteuid() == 0:
        os.chown(d, 65534, 65534)
    yield d
    shutil.rmtree(d)
