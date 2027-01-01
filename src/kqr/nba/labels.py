"""NBA 结算标签：由留存的目录页与生命周期帧，为一份数据集的全部市场写出标签行。口径见 docs/nba.md 第 6 节。

只供切分、训练与评分。特征构建不得导入本模块。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator

from kqr.catalog.settlements import SettlementTable
from kqr.data.hindsight import LabelRow, known_by
from kqr.data.settled import label_rows, standing
from kqr.data.types import UniverseRow

KINDS = ("listing", "lifecycle")  # 许可登记里的来源名称：目录页，生命周期帧
REGIME = "nba-winner-pair/1"
PAGES = ("/markets", "/historical/markets")
ASSUMED_DELAY_NS = 3600 * 10**9  # 历史接口回补的结果假定在结算后一小时可知，仅供探索


def relevant(rows: Iterable[dict]) -> Iterator[dict]:
    """结算表与归属所读的记录。盘口帧占绝大多数，边读边略去。"""
    for r in rows:
        if r["kind"] == "rest_page" and r["path"] in PAGES or r["kind"] == "ws_frame" and "market_lifecycle_v2" in r["raw"]:
            yield r


def pairs(universe: Iterable[UniverseRow]) -> dict[str, tuple[str, ...]]:
    """{比赛: 全集里出现过的市场}，含不能入样的比赛。标签是否取得不因能否入样而异。"""
    out: dict[str, dict[str, None]] = {}
    for r in universe:
        for e in r.event_tickers:
            out.setdefault(e, {}).update(dict.fromkeys(r.markets(e)))
    return {e: tuple(sorted(t)) for e, t in sorted(out.items())}


def labels(records: Iterable[dict], environment: str, universe: Iterable[UniverseRow]) -> tuple[tuple[LabelRow, ...], dict[str, str]]:
    """(标签行, {市场: 现状})。现状只有 usable 与 scalar 有结果可用。

    同一场的两个市场须一是一否，或都按比例结算。任一时刻两边都有结果而不合的，整场不写，记 pair_conflict；事件代码与全集不符的记 event_conflict。
    """
    rows, games = list(records), pairs(universe)
    made, left = label_rows(SettlementTable(rows), rows, environment, [t for two in games.values() for t in two], regime=REGIME, assumed_delay_ns=ASSUMED_DELAY_NS)
    by_ticker: dict[str, list[LabelRow]] = {}
    for r in made:
        by_ticker.setdefault(r.ticker, []).append(r)
    out, states = [], {}
    for event, two in games.items():
        found = {t: by_ticker.get(t, []) for t in two}
        why = "event_conflict" if any(r.event_ticker != event for rows in found.values() for r in rows) else "pair_conflict" if _contradict(list(found.values())) else None
        for t, known in found.items():
            states[t] = why or standing(known, left.get(t))[0]
            out += [] if why else known
    return tuple(out), states


def _contradict(two: list[list[LabelRow]]) -> bool:
    for t in sorted({r.known_at_ns(exploratory=True) for rows in two for r in rows}):
        results = sorted(r.result for rows in two if (r := known_by(rows, t, exploratory=True)) and r.result)
        if len(results) > 1 and results not in (["no", "yes"], ["scalar", "scalar"]):
            return True
    return False


def summary(states: dict[str, str]) -> dict[str, int]:
    return dict(sorted(Counter(states.values()).items()))
