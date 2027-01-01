"""把一轮的拟合与预测放进另一个进程：它只读得到代码与本轮任务，读不到标签库、登记库与其他轮。

子进程先由操作系统收紧权限，再核对收紧确实生效，然后才导入接入方的代码。Linux 用 Landlock，macOS 用系统沙箱；
两者都没有、或核对不过的，一律不运行。任务经标准输入交入，应答以 JSON 交回，不反序列化子进程给出的对象。

能力边界：挡住的是读取文件与建立 TCP 连接。代码目录与 Python 环境仍可读，其中不得存放数据；文件是否存在、大小与时刻可能仍看得见；
Linux 上不拦 UDP，真实执行须另有独立的断网。训练集以外的答案若已写死在模型代码或预训练参数里，这里发现不了。
"""

import ctypes
import importlib
import json
import os
import pickle
import socket
import struct
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, fields
from pathlib import Path

from kqr.models.interface import Abstention, ModelCard, Prediction, State
from kqr.research.devset import Answers, Job

SRC = Path(__file__).resolve().parents[2]
SYSTEM = ("/usr", "/bin", "/lib", "/lib64", "/etc", "/System", "/Library", "/private/etc", "/private/var/db", "/dev/null", "/dev/zero", "/dev/urandom", "/dev/random", "/dev/dtracehelper")
START = "import sys; sys.path[:0] = sys.argv[1:]; from kqr.research.fitbox import _child; _child()"


class NotIsolated(RuntimeError):
    """拟合进程没有隔离，或仍读得到不该读的内容。"""


def isolated(entry: str, *, forbidden: Sequence[Path], code: Sequence[Path] = (), timeout_s: float = 3_600) -> Callable[[Job], Answers]:
    """返回可直接交给 devset.describe 的 launch。entry 形如 `包.模块:函数`，函数收 Job、返回 Answers。

    forbidden 列出标签库、登记库、全量归档与各轮交付目录，每轮都在子进程里逐个试读，须全部被拒。code 为接入方代码所在的目录。
    """
    roots = tuple(dict.fromkeys(Path(p).resolve(strict=True) for p in (SRC, *code)))
    closed = tuple(Path(p).resolve(strict=True) for p in forbidden)
    if not closed:
        raise ValueError("须列出拟合方不得读取的路径")
    readable = tuple(dict.fromkeys(str(p) for p in (*roots, *(Path(x).resolve() for x in (sys.prefix, sys.base_prefix, sys.exec_prefix)), *map(Path, SYSTEM))))
    for p in closed:
        if any(p.is_relative_to(r) for r in readable):
            raise NotIsolated(f"{p} 在拟合进程可读的目录之内，须移到别处")
        if any(r.is_relative_to(p) for r in roots):
            raise NotIsolated(f"拟合代码放在不得读取的目录 {p} 之内")

    def launch(job: Job) -> Answers:
        with tempfile.TemporaryDirectory() as outer:
            outer = Path(outer).resolve()
            work, canary = outer / "work", outer / "canary"
            work.mkdir()
            canary.write_text("x", encoding="utf-8")
            spec = {"entry": entry, "roots": list(map(str, roots)), "readable": readable, "work": str(work), "closed": [str(canary), *map(str, closed)]}
            sent = json.dumps(spec).encode() + b"\n" + pickle.dumps(job)
            # 不沿用环境变量，其中可能有密钥；-I 不读用户目录与 PYTHONPATH
            env = {"HOME": str(work), "TMPDIR": str(work), "PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
            try:
                done = subprocess.run([sys.executable, "-I", "-B", "-c", START, str(SRC)], input=sent, capture_output=True, cwd=work, env=env, timeout=timeout_s)
            except subprocess.TimeoutExpired:
                raise RuntimeError(f"拟合进程超过 {timeout_s} 秒未结束") from None
        if done.returncode:
            note = done.stderr.decode(errors="replace").strip()[-2_000:]
            raise (NotIsolated if done.returncode == 77 else RuntimeError)(f"拟合进程退出码 {done.returncode}: {note}")
        return {name: {i: _decode(a) for i, a in rows.items()} for name, rows in json.loads(done.stdout).items()}

    return launch


def _encode(a: Prediction | Abstention) -> dict:
    """各字段逐个写出；映射是只读视图，asdict 复制不了。"""
    row = {f.name: getattr(a, f.name) for f in fields(a)}
    if isinstance(a, Prediction):
        row |= {"card": asdict(a.card), "states": [asdict(s) for s in a.states], "intervals": dict(a.intervals), "strata": dict(a.strata)}
    return row


def _decode(a: Mapping) -> Prediction | Abstention:
    """重新构造应答，各类型自身的核对因此照常进行。"""
    if "reason" in a:
        return Abstention(**a | {"evidence_ids": tuple(a["evidence_ids"])})
    states = tuple(State(**s | {"yes_markets": tuple(s["yes_markets"])}) for s in a["states"])
    return Prediction(**a | {"card": ModelCard(**a["card"]), "states": states, "intervals": {k: tuple(v) for k, v in a["intervals"].items()}, "evidence_ids": tuple(a["evidence_ids"]), "quality_flags": tuple(a["quality_flags"])})


# ---- 以下在子进程内执行 ----


def _child() -> None:
    spec = json.loads(sys.stdin.buffer.readline())
    sent = sys.stdin.buffer.read()
    out = os.dup(1)
    os.dup2(2, 1)  # 接入方代码打印的内容不混进应答
    try:
        {"linux": _landlock, "darwin": _seatbelt}[sys.platform](spec["readable"], spec["work"])
        for p in spec["closed"]:
            _refused(p)
        _offline()
    except (KeyError, OSError, NotIsolated) as err:
        print(f"{type(err).__name__}: {err}", file=sys.stderr)
        sys.exit(77)
    # 隔离核对完才开放接入方的目录，并排在可信目录之后：重名时以本项目、标准库与已安装的依赖为准
    sys.path += [p for p in spec["roots"] if p not in sys.path]
    module, name = spec["entry"].split(":")
    found = importlib.import_module(module)
    source = getattr(found, "__file__", None) or "/"  # 内建模块没有文件
    if not any(Path(source).resolve().is_relative_to(r) for r in spec["roots"]):
        raise RuntimeError(f"入口 {module} 与别的模块重名，导入的 {source} 不在接入方的代码目录内")
    answers = getattr(found, name)(pickle.loads(sent))
    body = json.dumps({n: {i: _encode(a) for i, a in rows.items()} for n, rows in answers.items()}, allow_nan=False)
    with os.fdopen(out, "w", encoding="utf-8") as f:
        f.write(body)


def _refused(path: str) -> None:
    """逐个试读。目录连同其中第一层都须读不到。"""
    try:
        if os.path.isdir(path):
            os.listdir(path)
        else:
            open(path, "rb").close()
    except PermissionError:
        return
    raise NotIsolated(f"拟合进程仍能读取 {path}")


def _offline() -> None:
    """连接与监听各试一次，都须因权限被拒。连不上不算，那说明不了限制已经生效。"""
    for name in ("connect", "bind"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(1)
                getattr(s, name)(("127.0.0.1", 1 if name == "connect" else 0))
        except PermissionError:
            continue
        except OSError:
            pass
        raise NotIsolated("拟合进程仍能建立 TCP 连接或监听")


READ, WRITE = 0b1101, 1 << 1 | 0b111111111 << 4  # 执行、读文件、列目录；写文件与增删各类目录项
FILE_ONLY = 0b111 | 1 << 14  # 可授予单个文件的权限


def _landlock(readable: Sequence[str], work: str) -> None:
    libc = ctypes.CDLL(None, use_errno=True)

    def call(number: int, *args) -> int:
        got = libc.syscall(ctypes.c_long(number), *args)
        if got < 0:
            raise OSError(ctypes.get_errno(), f"Landlock 系统调用 {number} 失败")
        return got

    abi = call(444, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
    if abi < 4:
        raise NotIsolated(f"Landlock 版本 {abi} 过低，限制不了 TCP 连接（需要 4，即 Linux 6.7）")
    fs = READ | WRITE | 1 << 13 | 1 << 14
    attr = struct.pack("=QQQ", fs, 0b11, 0b11 if abi >= 6 else 0)[: 24 if abi >= 6 else 16]
    rules = call(444, attr, ctypes.c_size_t(len(attr)), ctypes.c_uint32(0))
    for path, rights in (*((p, READ) for p in readable), (work, fs)):
        try:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        except FileNotFoundError:
            continue
        call(445, ctypes.c_int(rules), ctypes.c_int(1), struct.pack("=Qi", rights if os.path.isdir(path) else rights & FILE_ONLY, fd), ctypes.c_uint32(0))
        os.close(fd)
    if libc.prctl(38, ctypes.c_ulong(1), ctypes.c_ulong(0), ctypes.c_ulong(0), ctypes.c_ulong(0)):
        raise OSError(ctypes.get_errno(), "不能关闭提权")
    call(446, ctypes.c_int(rules), ctypes.c_uint32(0))
    os.close(rules)


def _seatbelt(readable: Sequence[str], work: str) -> None:
    under = lambda paths: " ".join(f"(subpath {json.dumps(p, ensure_ascii=False)})" for p in paths)  # noqa: E731
    profile = f"""(version 1)
(allow default)
(deny network*)
(deny file-write*)
(deny file-read-data)
(allow file-read-data (literal "/") {under(readable)} {under([work])})
(allow file-write* {under([work])} (literal "/dev/null"))"""
    libc, err = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True), ctypes.c_char_p()
    libc.sandbox_init.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_char_p)]
    if libc.sandbox_init(profile.encode(), 0, ctypes.byref(err)):
        raise NotIsolated(f"系统沙箱没有生效: {(err.value or b'').decode(errors='replace')}")
