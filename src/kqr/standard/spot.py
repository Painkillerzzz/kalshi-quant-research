"""REST 盘口抽检与重算簿的核对。只产出差异，不影响区间，也不改动任何增量。

REST 没有序号，只知道它反映请求发出到收到之间的某一刻。因此与该时间窗（两端再放宽，容纳推送延迟）内
出现过的每个本地簿比较，任一相同即为一致；窗内连续性无法证明时不下结论。
"""

import re

from kqr.core.canonical import fixed, loads
from kqr.standard.continuity import book_difference

PATH = re.compile(r"/markets/([A-Za-z0-9_.-]+)/orderbook")
TOLERANCE_NS = 2 * 10**9


def rest_book(raw: str) -> dict:
    book = {}
    sides = loads(raw)["orderbook_fp"]
    for side in ("yes", "no"):
        for price, count in sides[f"{side}_dollars"]:
            book[side, fixed(price, 4)] = fixed(count, 2)
    if any(c <= 0 for c in book.values()):
        raise ValueError("快照含非正深度")
    return book


def spot_checks(records) -> dict[str, list[dict]]:
    """市场 → 按时间排列的抽检。"""
    out = {}
    for rec in records:
        if rec["kind"] != "rest_page" or not (m := PATH.fullmatch(rec["path"])) or "requested_at_ns" not in rec:
            continue
        try:
            book = rest_book(rec["raw"])
        except (ValueError, KeyError, TypeError, ArithmeticError):
            book = None
        out.setdefault(m[1], []).append({"ref": rec["raw_ref"], "asked": rec["requested_at_ns"], "at": rec["received_at_ns"], "book": book})
    return {k: sorted(v, key=lambda c: (c["asked"], c["at"])) for k, v in out.items()}


class SpotProbe:
    """随重算推进，对照一个逻辑订阅的簿。这里只比较内容；连续性等全部记录处理完，由 verdict 按最终区间判定。"""

    def __init__(self, checks: dict[str, list[dict]], tolerance_ns: int = TOLERANCE_NS):
        self.waiting = {m: list(reversed(c)) for m, c in checks.items()}
        self.active, self.compared, self.unified = [], {}, False
        self.tolerance_ns = tolerance_ns

    def verdict(self, check: dict, market: str, c, damaged: list[tuple[int, int]]) -> tuple[str, list | None]:
        """须在 finish 之后调用：之后的快照可能追溯撤销早先看似有效的时段。整个容差窗都可信才下结论。"""
        start, end = check["asked"] - self.tolerance_ns, check["at"] + self.tolerance_ns
        entry = self.compared.get(check["ref"])
        if entry is None or any(a <= end and b > start for a, b in damaged) or not _valid_throughout(c.markets[market].spans, start, end):
            return "incomparable", None
        return ("agreed", None) if entry["equal"] else ("differed", entry["best"])

    def before(self, rec: dict, c) -> None:
        """窗口起点的簿，是起点之后第一条记录生效之前的簿。"""
        if rec["kind"] == "ws_open":
            self.unified = bool(rec["subscription"].get("use_yes_price"))
        for market, queue in self.waiting.items():
            while queue and queue[-1]["asked"] - self.tolerance_ns <= rec["received_at_ns"]:
                check = queue.pop()
                if check["book"] is not None and market in c.markets:
                    self.active.append(entry := {**check, "market": market, "best": None, "equal": False})
                    self._compare(entry, c)

    def after(self, c) -> None:
        left = []
        for entry in self.active:
            if c.good_ns <= entry["at"] + self.tolerance_ns:
                self._compare(entry, c)
                left.append(entry)
            else:
                self.compared[entry["ref"]] = entry
        self.active = left

    def _compare(self, entry: dict, c) -> None:
        local = c.markets[entry["market"]].book
        if local is None or entry["equal"]:
            return
        # 统一轴订阅的 NO 侧以 YES 价报出，REST 仍是 NO 价
        other = {(s, 10_000 - p if s == "no" and self.unified else p): n for (s, p), n in entry["book"].items()}
        levels = book_difference(local, other)
        entry["equal"] = not levels
        if entry["best"] is None or len(levels) < len(entry["best"]):
            entry["best"] = levels


def _valid_throughout(spans: list, start: int, end: int) -> bool:
    inside = [s for s in spans if s[0] <= start][-1:] + [s for s in spans if start < s[0] <= end]
    return bool(inside) and inside[0][0] <= start and all(s[1] == "valid" for s in inside)
