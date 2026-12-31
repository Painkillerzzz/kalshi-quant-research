"""天气文本的内容核对。采集与离线重建共用：HTTP 成功只说明收到了响应，不说明内容可用。"""

from collections.abc import Iterable

from kqr.core.canonical import loads, utc_ns

CLOCK_TOLERANCE_NS = 120 * 10**9  # 对方时间最多可超前本机多少，超过即视为异常
STATION_PATH, LISTING_PATH, PRODUCT_PATH = "/stations/{}/observations/latest", "/products/types/CLI/locations/{}", "/products/{}"


def _object(raw: str) -> dict:
    body = loads(raw)
    if not isinstance(body, dict):
        raise ValueError("正文不是对象")
    return body


def observation(raw: str, station: str, received_ns: int) -> tuple[int | None, str | None]:
    """返回 (观测时刻, 问题)。问题为 invalid 或 future；陈旧与重复不是坏响应，由报告另行区分。"""
    try:
        p = _object(raw)["properties"]
        at = utc_ns(p["timestamp"])
        if not str(p["station"]).endswith(f"/{station}"):
            return None, "invalid"
    except (ValueError, KeyError, TypeError):
        return None, "invalid"
    return (at, "future") if at > received_ns + CLOCK_TOLERANCE_NS else (at, None)


def listing(raw: str) -> list[tuple[str, int]] | None:
    """返回 [(产品编号, 签发时刻)]，结构不合法时为 None。空列表是合法的：目前没有产品。"""
    try:
        items = [(p["id"], utc_ns(p["issuanceTime"])) for p in _object(raw)["@graph"]]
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
