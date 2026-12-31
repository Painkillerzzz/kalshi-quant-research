"""规范化 JSON、摘要与定点数。"""

import hashlib
import json
import re
from datetime import datetime
from decimal import Decimal


def loads(text: str | bytes):
    return json.loads(text, parse_float=Decimal)


def _plain(value):
    """数字统一成十进制文本，使 60000 与 60000.0 相同；空值与缺失视为同一件事。"""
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


def digest(value) -> str:
    text = json.dumps(_plain(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(text)


def sha256(data: str | bytes) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def fixed(text: str, places: int) -> int:
    """定点文本转整数；精度不够时报错，不舍入。"""
    scaled = Decimal(text).scaleb(places)
    if scaled != scaled.to_integral_value():
        raise ValueError(f"{text!r} 超出 {places} 位小数")
    return int(scaled)


def utc_ns(text: str) -> int:
    """带时区的时间文本转纳秒整数。不可按字符串比较：整秒与带小数秒的写法长度不同。"""
    m = re.fullmatch(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d{1,9}))?(Z|[+-]\d\d:\d\d)", text)
    if not m:
        raise ValueError(f"{text!r} 不是带时区的时间")
    return int(datetime.fromisoformat(m[1] + m[3]).timestamp()) * 10**9 + int((m[2] or "").ljust(9, "0"))
