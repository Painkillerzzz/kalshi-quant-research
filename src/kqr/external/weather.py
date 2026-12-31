"""天气文本的内容核对。采集与离线重建共用：HTTP 成功只说明收到了响应，不说明内容可用。"""

from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal

from kqr.core.canonical import digest, loads, utc_ns

CLOCK_TOLERANCE_NS = 120 * 10**9  # 对方时间最多可超前本机多少，超过即视为异常
STATION_PATH, LISTING_PATH, PRODUCT_PATH = "/stations/{}/observations/latest", "/products/types/CLI/locations/{}", "/products/{}"


def _object(raw: str) -> dict:
    body = loads(raw)
    if not isinstance(body, dict):
        raise ValueError("正文不是对象")
    return body


@dataclass(frozen=True)
class Observation:
    """problem 为 invalid 或 future 时其余字段不可用。陈旧、重复、缺温度都不是坏响应，由报告另行区分。"""

    observed_at_ns: int | None
    problem: str | None
    temperature_c: str | None = None  # 十进制文本；质控完成前数据源可返回 null，此时为空
    version: str | None = None  # 全部字段的摘要，同一观测时间补值或修订后会变


def observation(raw: str, station: str, received_ns: int) -> Observation:
    try:
        p = _object(raw)["properties"]
        at = utc_ns(p["timestamp"])
        if not isinstance(p["station"], str) or not p["station"].endswith(f"/{station}"):
            return Observation(None, "invalid")
    except (ValueError, KeyError, TypeError):
        return Observation(None, "invalid")
    if at > received_ns + CLOCK_TOLERANCE_NS:
        return Observation(at, "future")
    return Observation(at, None, _celsius(p.get("temperature")), digest(_typed(p)))


def _typed(value):
    """每个值都带上类型名，因此不同类型的原文绝不会得到相同编码：5 是温度，"5" 与 {"number": "5"} 都不是。

    通用摘要会把 5 与 "5" 视为相同，那条规则已用于市场定义，不改。5 与 5.0、null 与缺字段仍视为相同。
    """
    if value is None:
        return None
    if isinstance(value, dict):
        return ["object", {k: _typed(v) for k, v in value.items()}]
    if isinstance(value, list):
        return ["array", *(_typed(v) for v in value)]
    return ["number" if isinstance(value, (int, Decimal)) and not isinstance(value, bool) else type(value).__name__, value]


def _celsius(field) -> str | None:
    """只接受摄氏度的数值。缺字段、null、其他单位或明显不可能的数值都算没有温度，不换算也不猜测。"""
    if not isinstance(field, dict) or field.get("unitCode") != "wmoUnit:degC":
        return None
    value = field.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, Decimal)) or not -90 <= value <= 60:
        return None
    return format(Decimal(value), "f")


def listing(raw: str) -> list[tuple[str, int]] | None:
    """返回 [(产品编号, 签发时刻)]，结构不合法时为 None。只有空数组表示目前没有产品，空对象、空字符串都不是。"""
    try:
        graph = _object(raw)["@graph"]
        if not isinstance(graph, list):
            return None
        items = [(p["id"], utc_ns(p["issuanceTime"])) for p in graph]
    except (ValueError, KeyError, TypeError):
        return None
    ok = all(isinstance(i, str) and len(i) == 36 and set(i) <= set("0123456789abcdef-") for i, _ in items)
    return sorted(items, key=lambda x: (x[1], x[0])) if ok else None


def product_problem(raw: str, product: str, issued_ns: int, received_ns: int) -> str | None:
    """正文须与列表所列的编号、签发时间一致，且有内容。"""
    try:
        body = _object(raw)
        if body["id"] != product or utc_ns(body["issuanceTime"]) != issued_ns:
            return "mismatch"
        if not isinstance(body["productText"], str) or not body["productText"].strip():
            return "empty"
    except (ValueError, KeyError, TypeError):
        return "invalid"
    return "future" if issued_ns > received_ns + CLOCK_TOLERANCE_NS else None


def recent(items: Iterable[tuple[str, int]], now_ns: int, lookback_ns: int) -> list[tuple[str, int]]:
    """采集范围：签发不早于回看时限。采集与报告须用同一范围，否则会把没打算取的列为缺失。"""
    return [(i, t) for i, t in items if t >= now_ns - lookback_ns]
