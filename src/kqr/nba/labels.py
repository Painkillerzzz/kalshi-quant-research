"""NBA 结算标签：由留存的目录页与生命周期帧，为一份数据集的全部市场写出标签行。口径见 docs/nba.md 第 6 节。

只供切分、训练与评分。特征构建不得导入本模块。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import replace

from kqr.catalog.settlements import SettlementTable
from kqr.core.canonical import loads
from kqr.data.hindsight import LabelRow, known_by
from kqr.data.settled import label_rows, standing
from kqr.data.types import UniverseRow
from kqr.models.interface import Label

KINDS = ("listing", "lifecycle")  # 许可登记里的来源名称：目录页，生命周期帧
REGIME = "nba-winner-pair/1"
PAGES = ("/markets", "/historical/markets")
FRAMES = ("market_lifecycle_v2", "event_lifecycle")  # 后者不给出结果，但与前者同频道、共用帧键，撞号即是矛盾，由结算表判断
ASSUMED_DELAY_NS = 3600 * 10**9  # 历史接口回补的结果假定在结算后一小时可知，仅供探索


def relevant(rows: Iterable[dict]) -> Iterator[dict]:
    """结算表与归属所读的记录。盘口帧占绝大多数，边读边略去。"""
    for r in rows:
        if r["kind"] == "rest_page" and r["path"] in PAGES or r["kind"] == "ws_frame" and _lifecycle(r["raw"]):
            yield r


def _lifecycle(raw: str) -> bool:
    """按解析后的类型判断。原文既没有这两个名称、又没有 Unicode 转义的，解析后也不会是，不必解析。"""
    if "\\u" not in raw and not any(f'"{x}"' in raw for x in FRAMES):
        return False
    try:
        msg = loads(raw)
    except ValueError:
        return False  # 结算表同样不认
    return isinstance(msg, dict) and msg.get("type") in FRAMES


def pairs(universe: Iterable[UniverseRow]) -> dict[str, tuple[str, ...]]:
    """{比赛: 全集里出现过的市场}，含不能入样的比赛。标签是否取得不因能否入样而异。"""
    out: dict[str, dict[str, None]] = {}
    for r in universe:
        for e in r.event_tickers:
            out.setdefault(e, {}).update(dict.fromkeys(r.markets(e)))
    return {e: tuple(sorted(t)) for e, t in sorted(out.items())}


def labels(records: Iterable[dict], environment: str, universe: Iterable[UniverseRow]) -> tuple[tuple[LabelRow, ...], dict[str, tuple[str, str | None]]]:
    """(标签行, {市场: (现状, 证据等级)})。现状只有 usable 与 scalar 有结果可用，V3 仅供探索。

    只凭截至各时刻已知的内容逐行写出，所以截短留存再算，截止之前的正式标签不变。回补的结果没有可见时刻，不参与正式一侧的核对。
    """
    rows, games = list(records), pairs(universe)
    made, left = label_rows(SettlementTable(rows), rows, environment, [t for two in games.values() for t in two], regime=REGIME, assumed_delay_ns=ASSUMED_DELAY_NS)
    by_ticker: dict[str, list[LabelRow]] = {}
    for r in made:
        by_ticker.setdefault(r.ticker, []).append(r)
    out, states = [], {}
    for event, two in games.items():
        found = {}
        for t in two:
            found[t] = by_ticker.get(t, [])
            if any(r.event_ticker != event for r in found[t]):  # 首份现行目录页就与全集不符，此前没有可知的结果
                found[t], left[t] = [], "event_conflict"
        for t, known in _paired(found, left).items():
            states[t] = standing(known, left.get(t))
            out += known
    return tuple(out), states


def _paired(found: dict[str, list[LabelRow]], left: dict[str, str]) -> dict[str, list[LabelRow]]:
    """同一场的两个市场须一是一否，或都按比例结算。前向记录逐时刻核对，相冲期间停用；回补的只用来补齐，与前向记录或彼此相冲的不写。"""
    out = _agreed({t: [r for r in rows if r.tier != "V3"] for t, rows in found.items()})
    alone = {t for t, rows in found.items() if rows and not out[t]}
    if alone and _contradict(list(found.values())):
        left |= dict.fromkeys(alone, "backfill_disagrees")
        return out
    for t, rows in found.items():
        for r in (r for r in rows if r.tier == "V3"):
            if t in alone:
                out[t].append(r)
            elif (last := out[t][-1]).result is not None:
                out[t].append(replace(r, revision=last.revision, observation=last.observation + 1, assumed_at_ns=max(r.assumed_at_ns, last.known_at_ns(exploratory=True))))
    return out


def _agreed(found: dict[str, list[LabelRow]]) -> dict[str, list[LabelRow]]:
    """按可知时刻走一遍。两边都有结果而不合的，自那一刻起两边各立一条没有结果的修订；到两边都有结果且相合时，各以当时的内容另立修订恢复。

    停用期间的改动不单独成行。恢复的那一行先列本市场当前结果的证据，评分一方取第一项，其后是停用与恢复的依据。一侧被撤回不算消除了矛盾，仍停用。
    """
    out: dict[str, list[LabelRow]] = {t: [] for t in found}
    latest: dict[str, LabelRow] = {}
    stopped, cited = False, ()
    for at in sorted({r.available_at_ns for rows in found.values() for r in rows}):
        new = {t: [r for r in rows if r.available_at_ns == at] for t, rows in found.items()}
        before = dict(latest)
        latest |= {t: rows[-1] for t, rows in new.items() if rows}
        results = sorted(r.result for r in latest.values() if r.result is not None)
        fits = len(results) < 2 or results in (["no", "yes"], ["scalar", "scalar"])
        if stopped or not fits:
            cited = tuple(dict.fromkeys((*cited, *(e for r in (*latest.values(), *(r for rows in new.values() for r in rows)) for e in r.evidence_ids))))
            resumes = fits and len(results) == len(found)
            if resumes or not stopped:
                tier = max(r.tier for r in latest.values())
                for t, r in latest.items():
                    kept = {} if resumes else {"result": None, "yes_value_e4": None, "final_value_raw": None, "settled_at_ns": None, "settled_at_coarse": False, "reason": "pair_conflict"}
                    out[t].append(replace(r, revision=out[t][-1].revision + 1 if out[t] else 0, observation=0, evidence_ids=tuple(dict.fromkeys((*r.evidence_ids, *cited))), tier=tier, available_at_ns=at, **kept))
            stopped, cited = not resumes, () if resumes else cited
            continue
        for t, rows in new.items():
            was = before.get(t)
            for r in rows:
                n = (out[t][-1].revision, out[t][-1].observation + 1) if was and was.revision == r.revision else (out[t][-1].revision + 1 if out[t] else 0, 0)
                out[t].append(replace(r, revision=n[0], observation=n[1]))
                was = r
    return out


def _contradict(two: list[list[LabelRow]]) -> bool:
    """仅供探索的一侧: 连同假定时刻一起看，任一时刻相冲。"""
    for t in sorted({r.known_at_ns(exploratory=True) for rows in two for r in rows}):
        results = sorted(r.result for rows in two if (r := known_by(rows, t, exploratory=True)) and r.result)
        if len(results) > 1 and results not in (["no", "yes"], ["scalar", "scalar"]):
            return True
    return False


def summary(rows: Iterable[LabelRow], states: Mapping[str, tuple[str, str | None]], universe: Iterable[UniverseRow], score: Callable[[Iterable[str]], Mapping[str, tuple[Label, ...]]]) -> dict:
    """分列各市场现状、证据等级、两侧齐全的场数与可正式评分的样本数。score 为标签库的正式读取入口，不含 V3，截止不限。"""
    universe, by_ticker = list(universe), {}
    for r in rows:
        by_ticker.setdefault(r.ticker, []).append(r)
    games = {e: [by_ticker.get(t, ()) for t in two] for e, two in pairs(universe).items()}
    both = lambda picked: sum(len(two := list(rows)) == 2 and all(r and r.result is not None for r in two) for rows in picked)  # noqa: E731
    chosen = [r.sample.sample_id for r in universe if r.selected]
    return {
        "markets": _tally(s for s, _ in states.values()),
        "tiers": _tally(tier for _, tier in states.values() if tier),
        "games": {
            "all": len(games),
            "paired": both([r[-1] if r else None for r in two] for two in games.values()),
            "paired_formal": both([next((x for x in reversed(r) if x.tier != "V3"), None) for r in two] for two in games.values()),
        },
        "samples": {"selected": len(chosen), "scorable": len(score(chosen))},
    }


def _tally(items: Iterable[str]) -> dict[str, int]:
    return dict(sorted(Counter(items).items()))
