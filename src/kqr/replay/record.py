"""运行记录的序列化与摘要。"""

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import fields, is_dataclass
from decimal import Decimal
from enum import StrEnum

from kqr.replay.api import Event


def plain(value):
    """转为可写成 JSON 的内容，用于记录与摘要。"""
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, StrEnum):
        return str(value)
    if isinstance(value, Decimal):
        return format(value, "f")
    if value is None or isinstance(value, (str, int)):
        return value
    raise TypeError(f"{type(value).__name__} 不能写入回放记录")


def _line(row) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"


def lines(rows: Iterable) -> str:
    return "".join(map(_line, rows))


def lines_sha256(rows: Iterable) -> str:
    """与 sha256(lines(rows)) 相同，但不把全部内容拼成一段，长轨迹时省内存。"""
    h = hashlib.sha256()
    for r in rows:
        h.update(_line(r).encode())
    return h.hexdigest()


def _shallow(value):
    """json 不认识的类型逐层展开一层，其余交给 json 自己处理。"""
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in fields(value)}
    if isinstance(value, Mapping):
        return dict(value)
    return plain(value)


_ENCODE = json.JSONEncoder(ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=_shallow).encode


class Tally:
    """一个来源的事件摘要，边读边算：与 sha256(lines(plain(e) for e in events)) 逐字节相同，但不逐层转换盘口。

    只用于事件：其内容构造时已核验，不含浮点等 plain 会拒绝而 json 会放行的类型。
    """

    def __init__(self, events: Iterable[Event] = ()):
        self.kinds, self._hash = Counter(), hashlib.sha256()
        for e in events:
            self.add(e)

    def add(self, event: Event) -> None:
        self.kinds[str(event.kind)] += 1
        self._hash.update((_ENCODE(event) + "\n").encode())

    def row(self) -> dict:
        return {"count": self.kinds.total(), "kinds": dict(sorted(self.kinds.items())), "sha256": self._hash.hexdigest()}
