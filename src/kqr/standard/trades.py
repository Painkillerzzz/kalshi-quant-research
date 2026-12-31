"""逐笔去重：事实按 trade_id，证据全部保留。绝不按价格、数量、时间去重。"""

import contextlib
import gzip
import heapq
import json
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from itertools import groupby, islice
from pathlib import Path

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


def may_trade(rec: dict) -> bool:
    """推送帧是否可能是成交。其余帧不必解析。"""
    return rec["kind"] == "ws_frame" and ('"trade"' in rec["raw"] or "\\u" in rec["raw"])


def _from_record(rec: dict):
    if rec["kind"] == "rest_page" and rec["path"] in ("/markets/trades", "/historical/trades"):
        for t in loads(rec["raw"])["trades"]:
            yield _identified(t["trade_id"], t["ticker"], t), _fact(t, t["ticker"], _iso_ms(t["created_time"]))
    elif may_trade(rec):
        try:
            msg = loads(rec["raw"])
        except ValueError:
            return
        if isinstance(msg, dict) and msg.get("type") == "trade":
            t = msg["msg"]
            if type(t["ts_ms"]) is not int:  # 布尔也是 int 的子类
                raise ValueError("成交时间不是整数毫秒")
            yield _identified(t["trade_id"], t["market_ticker"], t), _fact(t, t["market_ticker"], t["ts_ms"])


FAN_IN = 16  # 同时归并的路数上限。归并时打开的临时文件至多为这么多份输入，另加一份输出


class _Sorted:
    """按归并主键排序的（主键，内容）。攒满一批就排好序写入临时文件并关闭；每满 FAN_IN 份归并成一份更大的。

    因此内存只随批大小增长，打开的文件数与归并缓冲有固定上限，都与成交笔数无关。同一主键的相同内容在排序与每轮归并中只留一份。
    临时文件放在系统临时目录下只有所有者可进入的子目录里，close 时整个删除；归并时输入在输出写完之后才删，所需空间至多约为内容的两倍。
    """

    def __init__(self, batch: int):
        self.batch, self._rows, self._levels, self._named = batch, set(), [], 0
        self._dir = tempfile.TemporaryDirectory(prefix="kqr-trades-")

    def __enter__(self):
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        self._rows.clear()
        self._levels.clear()
        self._dir.cleanup()

    def add(self, key: tuple, content: dict) -> None:
        self._rows.add((*key, json.dumps(content, sort_keys=True)))
        if len(self._rows) >= self.batch:
            self._store(0, self._write(sorted(self._rows)))
            self._rows.clear()

    def _write(self, rows) -> Path:
        self._named += 1
        path = Path(self._dir.name) / f"{self._named}.gz"
        with gzip.open(path, "xt", compresslevel=1, encoding="ascii") as f:
            f.writelines(json.dumps(row) + "\n" for row in rows)
        return path

    def _store(self, level: int, run: Path) -> None:
        if level == len(self._levels):
            self._levels.append([])
        self._levels[level].append(run)
        if len(self._levels[level]) >= FAN_IN:
            merged = self._combine(self._levels[level])
            self._levels[level] = []
            self._store(level + 1, merged)

    def _combine(self, runs: list[Path]) -> Path:
        with self._merged(runs) as rows:
            path = self._write(rows)
        for run in runs:
            run.unlink()
        return path

    @staticmethod
    @contextlib.contextmanager
    def _merged(runs: list[Path], extra: list = ()) -> Iterator[Iterator[tuple]]:
        with contextlib.ExitStack() as opened:
            files = [opened.enter_context(gzip.open(run, "rt", encoding="ascii")) for run in runs]
            yield (row for row, _ in groupby(heapq.merge(*((tuple(json.loads(line)) for line in f) for f in files), extra)))

    def groups(self) -> Iterator[tuple[tuple, list]]:
        """逐个主键给出其内容，至多两份：一份即事实，两份即冲突，更多的不改变结论，也不读进内存。可反复读取。"""
        runs = [run for level in self._levels for run in level]  # 从小到大
        while len(runs) > FAN_IN:
            runs = [*runs[FAN_IN:], self._combine(runs[:FAN_IN])]
            self._levels = [[], runs]
        with self._merged(runs, sorted(self._rows)) as rows:
            for key, group in groupby(rows, lambda r: r[:-1]):
                yield key, [r[-1] for r in islice(group, 2)]


@dataclass(frozen=True)
class TradeMerge:
    """归并结果。内部接口：事实以 facts() 逐笔读取，不再是字典；证据只给条数与摘要，不是明细。

    需要证据明细时，以同一批记录重新调用 trade_evidence()，逐条得到与摘要所对应的内容。
    临时文件到 close（或 with 结束）为止有效，之后 facts() 不可再用；冲突、拒绝与摘要不受影响。
    """

    _sorted: _Sorted
    evidence_count: int
    evidence_sha256: str
    conflicts: list
    affected_subscriptions: set
    rejected: list  # 结构不合法的记录，整条不用

    def __enter__(self):
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        self._sorted.close()

    def facts(self) -> Iterator[tuple[tuple, dict]]:
        """按主键顺序逐笔给出成交事实。"""
        return ((key, json.loads(contents[0])) for key, contents in self._sorted.groups() if len(contents) == 1)


def trade_evidence(source, verdicts: FrameVerdicts, rejected: list | None = None) -> Iterator[dict]:
    """逐条给出成交证据，次序与内容同 evidence_sha256。source 为 ordered(records)。"""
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
    try:
        for row in trade_evidence(source, verdicts, rejected):
            evidence.add({**row, "key": list(row["key"])})
            if row["conflict"]:
                conflicts.append(row)
            else:
                seen.add(row["key"], row["content"])
        if disputed := {key for key, contents in seen.groups() if len(contents) > 1}:
            first = {}  # 保持各笔首次出现的顺序
            for row in trade_evidence(source, verdicts):
                if row["key"] in disputed and not row["conflict"]:
                    first.setdefault(row["key"], []).append({**row, "conflict": "content_conflict"})
            conflicts += [r for group in first.values() for r in group]
        return TradeMerge(seen, evidence.count, evidence.hexdigest(), conflicts, verdicts.affected, rejected)
    except BaseException:
        seen.close()
        raise
