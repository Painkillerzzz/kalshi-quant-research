"""按规则指纹归类 KXNBAGAME 的市场，供复核映射登记。离线读取已存下的公开页，不联网。

    PYTHONPATH=src python tools/nba_rules.py 页面.json ... --source "the Governing League" --source ESPN

页面为 /markets 或 /historical/markets?series_ticker=KXNBAGAME 的原样响应，可给多页，同一市场只计一次。
历史页与现行页会有重叠：同一市场的规则、归属或结果前后不一时，整场不归类，另列在 conflicts。
结算源按系列页的次序逐个给出。输出各指纹的场次、上市与比赛日期、结算结果，以及已登记的各版去掉球队名与日期后的文字差异。
"""

import argparse
import difflib
import json
from collections import Counter, defaultdict
from pathlib import Path

from kqr.nba.fixtures import event_day
from kqr.nba.rules import APPROVALS, RuleInvalid, fingerprint, template


FIXED = ("event_ticker", "yes_sub_title", "custom_strike", "open_time", "rules_primary", "rules_secondary", "early_close_condition", "market_type", "strike_type", "notional_value_dollars", "settlement_bounds_type")


def merge(pages: list[dict]) -> tuple[dict[str, list[dict]], dict[str, list[str]]]:
    """(各场的市场, 前后不一的市场与字段)。结果由未出变为已出属正常更新，两种不同的结果才算不一。"""
    markets, conflicts, disputed = {}, defaultdict(set), set()
    for m in (m for page in pages for m in page["markets"]):
        old = markets.setdefault(m["ticker"], m)
        differing = [k for k in FIXED if old.get(k) != m.get(k)] + ["result"] * bool(old.get("result") and m.get("result") and old["result"] != m["result"])
        if differing:
            conflicts[m["ticker"]] |= set(differing)
            disputed |= {old["event_ticker"], m["event_ticker"]}
        elif m.get("result"):
            markets[m["ticker"]] = m
    events = defaultdict(list)
    for m in markets.values():
        if m["event_ticker"] not in disputed:
            events[m["event_ticker"]].append(m)
    return events, {k: sorted(v) for k, v in sorted(conflicts.items())}


def classify(events: dict[str, list[dict]], sources: tuple[str, ...]) -> tuple[dict, dict]:
    groups, texts = defaultdict(list), {}
    for event, rows in events.items():
        names, day, prints = [m.get("yes_sub_title") for m in rows], event_day(event), set()
        for i, m in enumerate(rows if len(rows) == 2 and all(names) and day else ()):
            try:
                prints.add(found := fingerprint(m, (names[i], names[1 - i]), day, sources))
                texts[found] = template(m, (names[i], names[1 - i]), day)
            except RuleInvalid:
                prints.add("对不上")
        groups[prints.pop() if len(prints) == 1 else "对不上"].append((day, rows))
    out = {}
    for key, games in groups.items():
        days, opened = sorted(str(d) for d, _ in games), sorted(m["open_time"] for _, rows in games for m in rows)
        results = Counter("/".join(sorted(m.get("result") or "未结算" for m in rows)) for _, rows in games)
        out[key] = {"games": len(games), "days": [days[0], days[-1]], "listed": [opened[0], opened[-1]], "results": dict(sorted(results.items()))}
    return out, texts


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pages", type=Path, nargs="+")
    p.add_argument("--source", action="append", required=True)
    a = p.parse_args(argv)
    events, conflicts = merge([json.loads(f.read_text(encoding="utf-8")) for f in a.pages])
    groups, texts = classify(events, tuple(a.source))
    known = [x.fingerprint for x in APPROVALS if x.fingerprint in texts]
    diffs = [[x for x in difflib.ndiff(*("\n".join(texts[k]).replace(" ", "\n").split("\n") for k in pair)) if x[0] in "+-"] for pair in zip(known, known[1:])]
    print(json.dumps({"groups": groups, "conflicts": conflicts, "registered_differences": diffs}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
