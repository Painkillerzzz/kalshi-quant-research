"""逐笔去重：事实按 trade_id，证据全部保留。绝不按价格、数量、时间去重。"""

import gzip
import heapq
import json
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from itertools import groupby

from kqr.core.canonical import ListDigest, fixed, loads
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
    elif rec["kind"] == "ws_frame" and ('"trade"' in rec["raw"] or "\\u" in rec["raw"]):  # 其余帧不可能是成交，不必解析
        try:
            msg = loads(rec["raw"])
        except ValueError:
            return
        if isinstance(msg, dict) and msg.get("type") == "trade":
            t = msg["msg"]
            yield _identified(t["trade_id"], t["market_ticker"], t), _fact(t, t["market_ticker"], t["ts_ms"])


class _Sorted:
    """按归并主键排序的（主键，内容）。攒满一批就排好序写入临时文件，读取时多路归并，内存只随批大小增长。

    同一批内相同的主键与内容只留一份：冗余录制的两路几乎同时到达，多数重复在此合并。
    """

    def __init__(self, batch: int):
        self.batch, self._rows, self._runs = batch, set(), []

    def add(self, key: tuple, content: dict) -> None:
        self._rows.add((*key, json.dumps(content, sort_keys=True)))
        if len(self._rows) >= self.batch:
            self._runs.append(tempfile.NamedTemporaryFile())
            with gzip.open(self._runs[-1].name, "wt", compresslevel=1, encoding="ascii") as f:
                f.writelines(json.dumps(row) + "\n" for row in sorted(self._rows))
            self._rows.clear()

    @staticmethod
    def _read(run) -> Iterator[tuple]:
        with gzip.open(run.name, "rt", encoding="ascii") as f:
            yield from (tuple(json.loads(line)) for line in f)

    def groups(self) -> Iterator[tuple[tuple, list]]:
        """逐个主键给出其全部不同内容。"""
        rows = heapq.merge(*map(self._read, self._runs), sorted(self._rows))
        for key, group in groupby(rows, lambda r: r[:-1]):
            yield key, sorted({r[-1] for r in group})


@dataclass(frozen=True)
class TradeMerge:
    _sorted: _Sorted
    evidence_count: int
    evidence_sha256: str
    conflicts: list
    affected_subscriptions: set
    rejected: list  # 结构不合法的记录，整条不用

    def facts(self) -> Iterator[tuple[tuple, dict]]:
        """按主键顺序逐笔给出成交事实。"""
        return ((key, json.loads(contents[0])) for key, contents in self._sorted.groups() if len(contents) == 1)


def _evidence(source, verdicts: FrameVerdicts, rejected: list | None = None) -> Iterator[dict]:
    for rec in source():
        if rec["raw_ref"] in verdicts.duplicates:
            continue
        reason = "frame_conflict" if rec["raw_ref"] in verdicts.conflicts else None
        try:
            rows = list(_from_record(rec))
        except (ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as e:
            if rejected is not None:
                rejected.append({"raw_ref": rec["raw_ref"], "reason": type(e).__name__})
            continue
        for trade_id, fact in rows:
            key = ("kalshi", rec["environment"], trade_id)
            yield {"key": key, "raw_sha256": rec["raw_sha256"], "raw_ref": rec["raw_ref"], "content": fact, "conflict": reason}


def merge_trades(records, verdicts: FrameVerdicts | None = None, batch: int = 200_000) -> TradeMerge:
    """从已封记录到成交事实的唯一路径：帧判定 → 逐笔解析 → 按 trade_id 归并。

    - 同帧键不同内容：两帧都进冲突，对任何成交既不能认证也不能否决。
    - 独立的 REST 证据，或其他正常帧，仍可单独认证同一成交。
    - 有效证据之间同 ID 而内容（含市场）不同：整笔隔离，不进事实表。

    结果与读入顺序、批大小无关。verdicts 为同一批记录已有的帧判定，给出时不再重算。
    内存只随批大小与异常数量增长，成交与证据本身不留在内存里。
    """
    source = ordered(records)
    verdicts = verdicts or judge_frames(source)
    seen, evidence, conflicts, rejected = _Sorted(batch), ListDigest(), [], []
    for row in _evidence(source, verdicts, rejected):
        evidence.add({**row, "key": list(row["key"])})
        if row["conflict"]:
            conflicts.append(row)
        else:
            seen.add(row["key"], row["content"])
    if disputed := {key for key, contents in seen.groups() if len(contents) > 1}:
        first = {}  # 保持各笔首次出现的顺序
        for row in _evidence(source, verdicts):
            if row["key"] in disputed and not row["conflict"]:
                first.setdefault(row["key"], []).append({**row, "conflict": "content_conflict"})
        conflicts += [r for group in first.values() for r in group]
    return TradeMerge(seen, evidence.count, evidence.hexdigest(), conflicts, verdicts.affected, rejected)
