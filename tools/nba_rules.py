"""按规则指纹归类 KXNBAGAME 的市场，供复核映射登记。离线读取已存下的公开页，不联网。

    PYTHONPATH=src python tools/nba_rules.py 页面.json ... --source "the Governing League" --source ESPN

页面为 /markets 或 /historical/markets?series_ticker=KXNBAGAME 的原样响应，可给多页，同一市场只计一次，先给的优先。
结算源按系列页的次序逐个给出。输出各指纹的场次、上市与比赛日期、结算结果，以及已登记的各版去掉球队名与日期后的文字差异。
"""

import argparse
import difflib
import json
from collections import Counter, defaultdict
from pathlib import Path

from kqr.nba.fixtures import event_day
from kqr.nba.rules import APPROVALS, RuleInvalid, fingerprint, template


def classify(pages: list[dict], sources: tuple[str, ...]) -> tuple[dict, dict]:
    markets, events = {}, defaultdict(list)
    for m in (m for page in pages for m in page["markets"]):
        if markets.setdefault(m["ticker"], m) is m:
            events[m["event_ticker"]].append(m)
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
    groups, texts = classify([json.loads(f.read_text(encoding="utf-8")) for f in a.pages], tuple(a.source))
    known = [x.fingerprint for x in APPROVALS if x.fingerprint in texts]
    diffs = [[x for x in difflib.ndiff(*("\n".join(texts[k]).replace(" ", "\n").split("\n") for k in pair)) if x[0] in "+-"] for pair in zip(known, known[1:])]
    print(json.dumps({"groups": groups, "registered_differences": diffs}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
