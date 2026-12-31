"""逐笔去重：事实按 trade_id，证据全部保留。绝不按价格、数量、时间去重。"""

from datetime import datetime

from kqr.core.canonical import fixed, loads


def _fact(t: dict, ticker: str, ts_ms: int) -> dict:
    return {
        "ticker": ticker,
        "yes_price_e4": fixed(t["yes_price_dollars"], 4),
        "count_e2": fixed(t["count_fp"], 2),
        "taker_outcome_side": t["taker_outcome_side"],
        "is_block_trade": bool(t.get("is_block_trade", False)),
        "trade_time_ms": ts_ms,
    }


def _iso_ms(text: str) -> int:
    whole = datetime.fromisoformat(text)
    if whole.tzinfo is None:
        raise ValueError("成交时间缺少时区")
    return int(whole.replace(microsecond=0).timestamp()) * 1000 + whole.microsecond // 1000


def _from_record(rec: dict):
    if rec["kind"] == "rest_page" and rec["path"] in ("/markets/trades", "/historical/trades"):
        for t in loads(rec["raw"])["trades"]:
            yield t["trade_id"], _fact(t, t["ticker"], _iso_ms(t["created_time"]))
    elif rec["kind"] == "ws_frame":
        try:
            msg = loads(rec["raw"])
        except ValueError:
            return
        if isinstance(msg, dict) and msg.get("type") == "trade":
            t = msg["msg"]
            yield t["trade_id"], _fact(t, t["market_ticker"], t["ts_ms"])


def merge_trades(records) -> tuple[dict, list, list]:
    """返回事实、证据、冲突。

    同 ID 而内容（含市场）不同时，该成交整体隔离：不进事实表，全部证据进冲突表。结果与读入顺序无关。
    """
    seen, evidence = {}, []
    for rec in records:
        for trade_id, fact in _from_record(rec):
            key = ("kalshi", rec["environment"], trade_id)
            row = {"key": key, "raw_sha256": rec["raw_sha256"], "raw_ref": rec["raw_ref"], "content": fact}
            evidence.append(row)
            seen.setdefault(key, []).append(row)
    facts = {k: rows[0]["content"] for k, rows in seen.items() if all(r["content"] == rows[0]["content"] for r in rows)}
    return facts, evidence, [r for k, rows in seen.items() if k not in facts for r in rows]
