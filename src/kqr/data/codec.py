"""数据类与 Parquet 列的对应。类型取自数据类的标注，读回时重新构造，因此再次通过全部核验。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import fields, is_dataclass
from functools import cache
from types import NoneType, UnionType
from typing import get_args, get_origin, get_type_hints

import pyarrow as pa

PLAIN = {int: pa.int64(), str: pa.string(), float: pa.float64(), bool: pa.bool_()}


@cache
def _optional(kind) -> tuple[object, bool]:
    if get_origin(kind) is UnionType:
        rest = [k for k in get_args(kind) if k is not NoneType]
        if len(rest) != 1:
            raise TypeError(f"不支持 {kind}")
        return rest[0], True
    return kind, False


def arrow_type(kind) -> pa.DataType:
    kind, _ = _optional(kind)
    if kind in PLAIN:
        return PLAIN[kind]
    if is_dataclass(kind):
        return pa.struct(columns(kind))
    args = get_args(kind)
    if get_origin(kind) is tuple and args[-1] is Ellipsis:
        return pa.list_(arrow_type(args[0]))
    if get_origin(kind) is tuple:
        return pa.struct([pa.field(f"_{i}", arrow_type(k), _optional(k)[1]) for i, k in enumerate(args)])
    raise TypeError(f"不支持 {kind}")


@cache
def _hints(cls) -> dict[str, object]:
    found = get_type_hints(cls)
    return {f.name: found[f.name] for f in fields(cls)}


@cache
def columns(cls) -> tuple[pa.Field, ...]:
    return tuple(pa.field(name, arrow_type(kind), _optional(kind)[1]) for name, kind in _hints(cls).items())


def encode(value, kind):
    kind, _ = _optional(kind)
    if value is None or kind in PLAIN:
        return value
    if is_dataclass(kind):
        return {name: encode(getattr(value, name), k) for name, k in _hints(kind).items()}
    args = get_args(kind)
    if args[-1] is Ellipsis:
        return [encode(v, args[0]) for v in value]
    return {f"_{i}": encode(v, k) for i, (v, k) in enumerate(zip(value, args, strict=True))}


def decode(value, kind):
    return _decoder(kind)(value)


def _same(value):
    return value


@cache
def _decoder(kind) -> Callable[[object], object]:
    """每种类型只解析一次，返回它的还原函数。"""
    kind, _ = _optional(kind)
    if kind in PLAIN:
        return _same
    if is_dataclass(kind):
        parts = tuple((name, _decoder(k)) for name, k in _hints(kind).items())
        return lambda value: None if value is None else kind(**{name: read(value[name]) for name, read in parts})
    args = get_args(kind)
    if args[-1] is Ellipsis:
        each = _decoder(args[0])
        return lambda value: None if value is None else tuple(map(each, value))
    parts = tuple((f"_{i}", _decoder(k)) for i, k in enumerate(args))
    return lambda value: None if value is None else tuple(read(value[name]) for name, read in parts)


def row(value) -> dict:
    return encode(value, type(value))


def table(cls, rows) -> pa.Table:
    return pa.Table.from_pylist([row(r) for r in rows], pa.schema(columns(cls)))
