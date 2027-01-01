"""市场定义的来源摘要与两侧合并。

source_definition_sha256 只覆盖接口原样给出的定义字段。合同里的 definition_sha256 还需要系列、费率、
条款与规则模板，属于 G2。
"""

from kqr.core.canonical import TooDeep, digest, loads

# 易变与标签之外的字段一律算定义，包括将来新增的未知字段：宁可多出一个版本，不悄悄忽略变化。
VOLATILE = {
    "status", "updated_time", "is_provisional", "last_price_dollars", "volume_fp", "volume_24h_fp", "open_interest_fp",
    "yes_bid_dollars", "yes_bid_size_fp", "yes_ask_dollars", "yes_ask_size_fp", "no_bid_dollars", "no_ask_dollars",
    "previous_yes_bid_dollars", "previous_yes_ask_dollars", "previous_price_dollars",
    "title", "subtitle", "no_sub_title",
}  # fmt: skip
LABEL = {"result", "settlement_value_dollars", "settlement_ts", "expiration_value"}


def source_definition(market: dict) -> dict:
    return {k: v for k, v in market.items() if k not in VOLATILE | LABEL}


class PageError(ValueError):
    """目录页结构不合法。整页不用，不从中挑出看似完好的行。"""


def market_rows(raw: str) -> tuple[list[dict], dict]:
    """目录页的唯一结构规则：正文是对象，markets 是数组，每行是对象且 ticker 为非空字符串。返回 (行, 正文)。"""
    try:
        body = loads(raw)
    except TooDeep as e:
        raise PageError(str(e)) from None
    except ValueError:
        raise PageError("正文不是合法 JSON") from None
    rows = body.get("markets") if isinstance(body, dict) else None
    if not isinstance(rows, list):
        raise PageError("缺少 markets 数组")
    if not all(isinstance(r, dict) and isinstance(r.get("ticker"), str) and r["ticker"] for r in rows):
        raise PageError("有市场缺少 ticker")
    return rows, body


def merge_markets(records, rejected: list | None = None) -> tuple[dict, list]:
    """坏页整页隔离并记入 rejected；没有给出 rejected 时直接报错。返回 {(环境, ticker, 摘要): 定义} 与逐次观测。同一定义从两侧各来一次，只留一条定义、两条观测。"""
    definitions, observations = {}, []
    for rec in records:
        if rec["kind"] != "rest_page" or rec["path"] not in ("/markets", "/historical/markets"):
            continue
        try:
            rows, _ = market_rows(rec["raw"])
        except PageError as e:
            if rejected is None:
                raise
            rejected.append({"raw_ref": rec["raw_ref"], "path": rec["path"], "reason": str(e)})
            continue
        for market in rows:
            definition = source_definition(market)
            key = (rec["environment"], market["ticker"], digest(definition))
            definitions.setdefault(key, definition)
            observations.append({"key": key, "observed_at_ns": rec["received_at_ns"], "ingest_seq": rec["ingest_seq"], "evidence_ref": rec["raw_ref"]})
    return definitions, observations
