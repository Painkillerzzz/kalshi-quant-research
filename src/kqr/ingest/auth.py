"""录制密钥。只从录制机器的本地目录读取，只能为行情读取签名。

目录内恰好用到两个文件：key_id（密钥标识）与 private_key.pem（私钥）。目录与文件只允许所有者访问。
异常与日志只写问题类别，不含路径、标识或内容。
"""

import base64
import os
import re
import stat
import time
from collections.abc import Callable
from pathlib import Path

from kqr.ingest.rest import RequestRefused, Signer
from kqr.ingest.segments import StoreFailed, open_regular

KEY_ID, PRIVATE_KEY = "key_id", "private_key.pem"
MAX_BYTES = 16_384


class KeyRefused(RuntimeError):
    """本地密钥缺失、不合格或存放方式不安全。"""


def inside_repository(path: Path) -> bool:
    here = path.resolve()
    return any((p / ".git").exists() for p in (here, *here.parents))


def _private(info: os.stat_result, what: str) -> None:
    if info.st_uid != os.geteuid():
        raise KeyRefused(f"{what} 的所有者不是当前用户")
    if stat.S_IMODE(info.st_mode) & 0o077:
        raise KeyRefused(f"{what} 可被其他用户访问，请收紧权限（目录 700，文件 600）")


def _read(directory: Path, name: str) -> bytes:
    try:
        f = open_regular(directory / name)
    except StoreFailed:
        raise KeyRefused(f"{name} 缺失、不可读或不是普通文件") from None
    with f:
        _private(os.fstat(f.fileno()), name)
        data = f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise KeyRefused(f"{name} 过大，不像密钥文件")
    return data


def _signature(pem: bytes) -> Callable[[bytes], bytes]:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519, padding, rsa

    try:
        key = serialization.load_pem_private_key(pem, password=None)
    except Exception:  # 库的报错可能带出内容，不向外传
        raise KeyRefused("私钥无法解析：须为未加密的 PEM") from None
    if isinstance(key, ed25519.Ed25519PrivateKey):
        return key.sign
    if isinstance(key, rsa.RSAPrivateKey) and key.key_size >= 2048:
        pss = padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH)
        return lambda text: key.sign(text, pss, hashes.SHA256())
    raise KeyRefused("只接受 Ed25519 或至少 2048 位的 RSA 私钥")


def load_signer(directory: Path, *, clock: Callable[[], int] = time.time_ns) -> Signer:
    """签名文本固定为 毫秒时间戳 + GET + 路径，因此得到的签名不能用于任何写请求。"""
    try:
        info = os.lstat(directory)
    except OSError:
        raise KeyRefused("密钥目录不存在或不可读") from None
    if not stat.S_ISDIR(info.st_mode):
        raise KeyRefused("密钥目录不是真实目录")
    _private(info, "密钥目录")
    if inside_repository(directory):
        raise KeyRefused("密钥目录位于代码仓库内，请移到仓库之外")
    key_id = _read(directory, KEY_ID).decode("ascii", "replace").strip()
    if not re.fullmatch(r"[A-Za-z0-9-]{8,64}", key_id):
        raise KeyRefused(f"{KEY_ID} 内容不是合法的密钥标识")
    signature = _signature(_read(directory, PRIVATE_KEY))

    def sign(path: str) -> dict:
        if "?" in path:
            raise RequestRefused("签名路径不得包含查询参数")
        ms = str(clock() // 1_000_000)
        signed = base64.b64encode(signature(f"{ms}GET{path}".encode())).decode()
        return {"KALSHI-ACCESS-KEY": key_id, "KALSHI-ACCESS-TIMESTAMP": ms, "KALSHI-ACCESS-SIGNATURE": signed}

    return Signer(key_id, sign)
