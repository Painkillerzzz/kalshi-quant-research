"""逐笔去重：事实按 trade_id，证据全部保留。绝不按价格、数量、时间去重。"""

from dataclasses import dataclass
from datetime import datetime

from kqr.core.canonical import fixed, loads
from kqr.standard.continuity import FrameVerdicts, judge_frames, ordered


def _fact(t: dict, ticker: str, ts_ms: int) -> dict:
    return {
        "ticker": ticker,
        "yes_price_e4": fixed(t["yes_price_dollars"], 4),
        "count_e2": fixed(t["count_fp"], 2),
        "taker_outcome_side": t["taker_outcome_side"],
        "is_block_trade": bool(t.get("is_block_trade", False)),
        "trade_time_ms": ts_ms,
    }


def _identified(trade_id, ticker, t: dict) -> str:
    """归并主键与参与比较的必要字段。不合格的记录不得进入去重。"""
    if not all(isinstance(x, str) and x.strip() for x in (trade_id, ticker)):
        raise ValueError("缺少合法的 trade_id 或市场")
    if t["taker_outcome_side"] not in ("yes", "no") or not isinstance(t.get("is_block_trade", False), bool):
        raise ValueError("成交方向或大宗标记不合法")
    return trade_id


def _iso_ms(text: str) -> int:
    whole = datetime.fromisoformat(text)
    if whole.tzinfo is None:
        raise ValueError("成交时间缺少时区")
    return int(whole.replace(microsecond=0).timestamp()) * 1000 + whole.microsecond // 1000


def _from_record(rec: dict):
    if rec["kind"] == "rest_page" and rec["path"] in ("/markets/trades", "/historical/trades"):
        for t in loads(rec["raw"])["trades"]:
            yield _identified(t["trade_id"], t["ticker"], t), _fact(t, t["ticker"], _iso_ms(t["created_time"]))
    elif rec["kind"] == "ws_frame":
        try:
            msg = loads(rec["raw"])
        except ValueError:
            return
        if isinstance(msg, dict) and msg.get("type") == "trade":
            t = msg["msg"]
            yield _identified(t["trade_id"], t["market_ticker"], t), _fact(t, t["market_ticker"], t["ts_ms"])


@dataclass(frozen=True)
class TradeMerge:
    facts: dict
    evidence: list
    conflicts: list
    affected_subscriptions: set
    rejected: list  # 结构不合法的记录，整条不用


def merge_trades(records, verdicts: FrameVerdicts | None = None) -> TradeMerge:
    """从已封记录到成交事实的唯一路径：帧判定 → 逐笔解析 → 按 trade_id 归并。

    - 同帧键不同内容：两帧都进冲突，对任何成交既不能认证也不能否决。
    - 独立的 REST 证据，或其他正常帧，仍可单独认证同一成交。
    - 有效证据之间同 ID 而内容（含市场）不同：整笔隔离，不进事实表。

    结果与读入顺序无关。verdicts 为同一批记录已有的帧判定，给出时不再重算。
    """
    source = ordered(records)
    verdicts = verdicts or judge_frames(source)
    seen, evidence, conflicts, rejected = {}, [], [], []
    for rec in source():
        if rec["raw_ref"] in verdicts.duplicates:
            continue
        reason = "frame_conflict" if rec["raw_ref"] in verdicts.conflicts else None
        try:
            rows = list(_from_record(rec))
        except (ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as e:
            rejected.append({"raw_ref": rec["raw_ref"], "reason": type(e).__name__})
            continue
        for trade_id, fact in rows:
            key = ("kalshi", rec["environment"], trade_id)
            row = {"key": key, "raw_sha256": rec["raw_sha256"], "raw_ref": rec["raw_ref"], "content": fact, "conflict": reason}
            evidence.append(row)
            if reason:
                conflicts.append(row)
            else:
                seen.setdefault(key, []).append(row)
    facts = {}
    for key, group in seen.items():
        if all(r["content"] == group[0]["content"] for r in group):
            facts[key] = group[0]["content"]
        else:
            conflicts += [{**r, "conflict": "content_conflict"} for r in group]
    return TradeMerge(facts, evidence, conflicts, verdicts.affected, rejected)
