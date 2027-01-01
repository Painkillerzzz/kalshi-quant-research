"""数据类构造时按声明类型严格核对。

NaN 与任何数比较都为假，会让“晚于决策时刻”的检查失效；布尔值是整数的子类，会冒充时刻。
因此先核对类型与有限性，再执行各类自己的规则。用法：@dataclass(frozen=True) 之下、类定义之上加 @strict。
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import fields, is_dataclass
from datetime import date
from functools import cache
from types import NoneType, UnionType
from typing import get_args, get_origin, get_type_hints

EXACT = (int, str, bool, date, NoneType)


@cache
def _plan(cls) -> tuple[tuple[str, frozenset, Callable[[object], bool], object], ...]:
    """每个字段直接放行的类型、其余值的核对函数与声明，每个类只解析一次。"""
    hints = get_type_hints(cls)
    return tuple((f.name, _exact(hints[f.name]), _checker(hints[f.name]), hints[f.name]) for f in fields(cls))


def strict(cls):
    rules = cls.__dict__.get("__post_init__")

    def __post_init__(self):
        for name, exact, fits, kind in _plan(type(self)):
            value = getattr(self, name)
            if type(value) not in exact and not fits(value):
                raise ValueError(f"{type(self).__name__}.{name} 应为 {kind}，实为 {_show(value)}")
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


def _float(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and _finite(value)


def _fits(value, kind) -> bool:
    return _checker(kind)(value)


def _exact(kind) -> frozenset:
    """声明中只看类型就能定的部分，多数字段到此为止。"""
    return frozenset(k for k in (get_args(kind) if get_origin(kind) is UnionType else (kind,)) if k in EXACT)


@cache
def _checker(kind) -> Callable[[object], bool]:
    if kind in EXACT:
        return lambda value: type(value) is kind
    if kind is float:
        return _float
    if is_dataclass(kind):
        return lambda value: isinstance(value, kind)
    origin, args = get_origin(kind), get_args(kind)
    if origin is UnionType:
        exact, rest = _exact(kind), tuple(_checker(k) for k in args if k not in EXACT)
        return lambda value: type(value) in exact or any(fits(value) for fits in rest)
    if origin is tuple and args[-1] is Ellipsis:
        if args[0] in EXACT:
            return lambda value: type(value) is tuple and {*map(type, value)} <= {args[0]}
        each = _checker(args[0])
        return lambda value: type(value) is tuple and all(map(each, value))
    if origin is tuple:
        parts = tuple(map(_checker, args))
        return lambda value: type(value) is tuple and len(value) == len(parts) and all(fits(v) for fits, v in zip(parts, value, strict=True))
    if origin in (dict, Mapping):
        key, item = map(_checker, args)
        return lambda value: isinstance(value, Mapping) and all(key(k) and item(v) for k, v in value.items())
    raise TypeError(f"不支持核对 {kind}")
