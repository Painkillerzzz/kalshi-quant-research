"""市场定义的来源摘要与两侧合并。

source_definition_sha256 只覆盖接口原样给出的定义字段。合同里的 definition_sha256 还需要系列、费率、
条款与规则模板，属于 G2。
"""

from kqr.core.canonical import digest, loads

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


def merge_markets(records) -> tuple[dict, list]:
    """返回 {(环境, ticker, 摘要): 定义} 与逐次观测。同一定义从两侧各来一次，只留一条定义、两条观测。"""
    definitions, observations = {}, []
    for rec in records:
        if rec["kind"] != "rest_page" or rec["path"] not in ("/markets", "/historical/markets"):
            continue
        for market in loads(rec["raw"])["markets"]:
            definition = source_definition(market)
            key = (rec["environment"], market["ticker"], digest(definition))
            definitions.setdefault(key, definition)
            observations.append({"key": key, "observed_at_ns": rec["received_at_ns"], "ingest_seq": rec["ingest_seq"], "evidence_ref": rec["raw_ref"]})
    return definitions, observations
