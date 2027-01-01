"""规范化 JSON、摘要与定点数。"""

import hashlib
import json
import re
from datetime import datetime
from decimal import Decimal


def _decimal(text: str) -> Decimal:
    value = Decimal(text)
    if abs(value.adjusted()) > 400:  # 展开成定点文本会耗尽内存；真实数值远在此之内
        raise ValueError("数值的指数过大")
    return value


_ENCODER = json.JSONEncoder(ensure_ascii=False, sort_keys=True, separators=(",", ":"))  # json.dumps 带参数时每次都新建编码器
DEEPEST = 100  # 对象与数组的嵌套层数上限。此后逐层递归的规范化、比较与摘要在此范围内不会耗尽调用栈
_DECODER = json.JSONDecoder(parse_float=_decimal)  # json.loads 带参数时每次都新建解码器，占解析的三分之一


def loads(text: str | bytes):
    """外来 JSON 的唯一入口。凡是后续无法规范化的内容都在这里报 ValueError，由调用方按坏记录处理，不会中止录制或重建：
    指数超限的数值、过深的嵌套、孤立的代理字符（不能编码，也就不能求摘要）。
    """
    try:
        value = _DECODER.decode(text) if isinstance(text, str) and text[:1] != "\ufeff" else json.loads(text, parse_float=_decimal)
        if "\\ud" in (text if isinstance(text, str) else text.decode("utf-8", "replace")).lower():
            json.dumps(value, ensure_ascii=False, default=str).encode()
    except (ArithmeticError, RecursionError) as e:
        raise TooDeep if isinstance(e, RecursionError) else ValueError(f"JSON 无法解析（{type(e).__name__}）") from None
    if sum(map(text.count, "[{" if isinstance(text, str) else (b"[", b"{"))) > DEEPEST and _too_deep(value):
        raise TooDeep
    return value


class TooDeep(ValueError):
    def __init__(self):
        super().__init__(f"嵌套超过 {DEEPEST} 层")


def _too_deep(value) -> bool:
    """逐层展开，不递归。"""
    level = [value]
    for _ in range(DEEPEST):
        level = [c for v in level for c in (v.values() if type(v) is dict else v) if type(c) in (dict, list)]
        if not level:
            return False
    return True


def _plain(value):
    """数字统一成十进制文本，使 60000 与 60000.0 相同；空值与缺失视为同一件事。"""
    if type(value) is str:
        return value
    if type(value) is int and -(10**18) < value < 10**18:
        return str(value)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items() if v is not None and v != ""}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, bool) or isinstance(value, str):
        return value
    if isinstance(value, (int, Decimal)):
        text = format(Decimal(value), "f")
        return text.rstrip("0").rstrip(".") if "." in text else text
    return value


def _text(value) -> str:
    return _ENCODER.encode(_plain(value))


def digest(value) -> str:
    return sha256(_text(value))


class ListDigest:
    """逐项累计的列表摘要，与 digest(完整列表) 相等，但不必把列表留在内存里。"""

    def __init__(self):
        self.count, self._hash = 0, hashlib.sha256(b"[")

    def add(self, item) -> None:
        self._hash.update((("," if self.count else "") + _text(item)).encode())
        self.count += 1

    def hexdigest(self) -> str:
        whole = self._hash.copy()
        whole.update(b"]")
        return whole.hexdigest()


def sha256(data: str | bytes) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def is_sha256(value) -> bool:
    """是否为本项目写法的 SHA-256 摘要：64 位小写十六进制文本。"""
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


FIXED = re.compile(r"(-?)([0-9]+)(?:\.([0-9]+))?")


def fixed(text: str, places: int) -> int:
    """定点文本转整数；精度不够时报错，不舍入。

    直接按位处理文本：Decimal 的运算先按上下文舍入到 28 位有效数字，超长小数的非零尾数会在核对之前消失；
    它还接受空白、下划线与指数，这些都不是协议的写法。
    """
    m = FIXED.fullmatch(text)
    if not m:
        raise ValueError(f"{text[:40]!r} 不是定点文本")
    fraction = m[3] or ""
    if fraction[places:].strip("0"):
        raise ValueError(f"{text[:40]!r} 超出 {places} 位小数")
    return int(m[1] + m[2] + fraction[:places].ljust(places, "0"))


def utc_ns(text: str) -> int:
    """带时区的时间文本转纳秒整数。不可按字符串比较：整秒与带小数秒的写法长度不同。"""
    m = re.fullmatch(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d{1,9}))?(Z|[+-]\d\d:\d\d)", text)
    if not m:
        raise ValueError(f"{text!r} 不是带时区的时间")
    return int(datetime.fromisoformat(m[1] + m[3]).timestamp()) * 10**9 + int((m[2] or "").ljust(9, "0"))
