"""数据类构造时按声明类型严格核对。

NaN 与任何数比较都为假，会让“晚于决策时刻”的检查失效；布尔值是整数的子类，会冒充时刻。
因此先核对类型与有限性，再执行各类自己的规则。用法：@dataclass(frozen=True) 之下、类定义之上加 @strict。
"""

import math
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from datetime import date
from functools import cache
from types import NoneType, UnionType
from typing import get_args, get_origin, get_type_hints

_hints = cache(get_type_hints)


def strict(cls):
    rules = cls.__dict__.get("__post_init__")

    def __post_init__(self):
        hints = _hints(type(self))
        for f in fields(self):
            if not _fits(getattr(self, f.name), hints[f.name]):
                raise ValueError(f"{type(self).__name__}.{f.name} 应为 {hints[f.name]}，实为 {_show(getattr(self, f.name))}")
        if rules is not None:
            rules(self)

    cls.__post_init__ = __post_init__
    cls.__strict__ = True
    return cls


def _show(value) -> str:
    try:
        return repr(value)[:80]
    except ValueError:  # 超过解释器允许转成文本的位数
        return type(value).__name__


def _finite(value: int | float) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:  # 整数超出浮点范围
        return False


def _fits(value, kind) -> bool:
    if kind in (int, str, bool, date, NoneType):
        return type(value) is kind
    if kind is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and _finite(value)
    if is_dataclass(kind):
        return isinstance(value, kind)
    origin, args = get_origin(kind), get_args(kind)
    if origin is UnionType:
        return any(_fits(value, k) for k in args)
    if origin is tuple:
        if type(value) is not tuple:
            return False
        if args[-1] is Ellipsis:
            return all(_fits(v, args[0]) for v in value)
        return len(value) == len(args) and all(map(_fits, value, args))
    if origin in (dict, Mapping):
        return isinstance(value, Mapping) and all(_fits(k, args[0]) and _fits(v, args[1]) for k, v in value.items())
    raise TypeError(f"不支持核对 {kind}")
