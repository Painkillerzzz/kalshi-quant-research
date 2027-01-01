"""正式样本的收样：盘口须同源，并按事先登记的目标、龄期上限与共同分母计算覆盖率。

目标市场取自时点目录，不由运行结果反推。分母为每个目标市场当时未收盘的各次决策，没有盘口的、定义不可用的都留在其中，
是否足够由登记的 `book_coverage` 门槛判定。来源不符、策略出错、实际所用的龄期上限与登记不符的，整次作废。
"""

from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields

from kqr.book.store import BookStore
from kqr.book.types import BookWindow
from kqr.core.canonical import digest, is_sha256
from kqr.core.strict import strict
from kqr.ledger.types import CancelRequested
from kqr.replay.api import Kind
from kqr.replay.engine import ReplayResult
from kqr.replay.provenance import Unverified, _coverage, _intact, _rules, orders, require_sample, valid_runs, verify_book_events
from kqr.replay.record import Tally
from kqr.replay.timeline import by_stream
from kqr.research.universe import Roster
from kqr.sim.venue import SimVenue

CANCEL = {f.name for f in fields(CancelRequested)}


@dataclass(frozen=True)
@strict
class SampleRule:
    """在运行前写定，计入评估口径的摘要。"""

    max_age_ns: int  # 策略查询盘口时允许的最大龄期，须与策略实际所用相同
    joint: bool  # 策略须同时持有同一事件的多个市场：一次决策里任一腿无效，该事件的各腿都不算有效；该系列当时有归属不明的市场，则各事件都不算
    evidence_sha256: str  # 盘口所出的原始输入，取自同一批原始段质量报告的同名字段
    quality_sha256: str  # 该质量报告自己的摘要（build_sha256）

    def __post_init__(self):
        if self.max_age_ns <= 0:
            raise ValueError("盘口的龄期上限须为正")
        if not is_sha256(self.evidence_sha256):
            raise ValueError("收样须登记原始输入的摘要")
        if not is_sha256(self.quality_sha256):
            raise ValueError("收样须登记质量报告的摘要")


def recheck(result: ReplayResult, record: Mapping, books: BookStore) -> None:
    """同源记录由接入方交来，旧算法留下的或改写过的也可以自洽。这里用已核实的库重算撮合事件与逐次覆盖，不符即拒绝。"""
    m = result.manifest
    windows = [BookWindow(**w | {"usable": tuple(map(tuple, w["usable"]))}) for w in record["windows"]]
    verify_book_events(m, books, windows)
    times = range(m["start_ns"], m["end_ns"], m["step_ns"])
    for w in windows:
        if _coverage(books, w, times, m["latency"]["feed_stress_ns"], record["max_age_ns"]) != [list(x) for x in record["coverage"][w.market]]:
            raise Unverified(f"{w.market} 的覆盖记录与盘口库重算的结果不符，须重跑")


def recheck_venue(result: ReplayResult, record: Mapping, venue: SimVenue, rebuilt: Mapping[str, tuple]) -> None:
    """撮合能否成交取决于停牌、规则与它自己的簿，只凭盘口库算不出，没有委托时运行记录也看不出。

    rebuilt 取自导出时用另一个撮合对同一清单的重跑，venue 即该撮合。规则来源须与同源记录所写的相同。
    """
    events, rules = _rules(venue, result.manifest["environment"], {})
    replayed = {name: row for name, row in result.manifest["streams"].items() if Kind.MARKET_RULES in row["kinds"]}
    if rules is None or rules != record["rules"] or {name: Tally(rows).row() for name, rows in by_stream(events).items()} != replayed:
        raise Unverified("重跑所用撮合的规则来源与同源记录不符")
    if wrong := sorted(m for m, rows in record["venue_coverage"].items() if tuple(map(tuple, rows)) != rebuilt.get(m)):
        raise Unverified(f"撮合的覆盖记录与重建的结果不符，须重跑：{', '.join(wrong[:5])}，共 {len(wrong)} 个")


def trade_reads(result: ReplayResult, record: Mapping, books: BookStore) -> dict[str, int]:
    """策略逐次查询的逐笔有没有连续证明，由已核实的库逐次重算。只供诊断，不作门槛，也不能据此断定某段时间没有成交。

    查询按可见时刻取，证明按成交时刻计，且只随下一笔成交前移，其后的静默不算已证明。`trade_reads` 为查过逐笔的（决策，市场）数，其中：
    `history` 当时已有某段连续证明，不论是否盖住所查的时段；`unbounded` 有不给下限的查询，是否盖住所用时段由特征一侧自己核对；
    `bounded` 有给了下限的查询，只看回看最长的一次；`proven` 为 `bounded` 中证明不晚于下限开始、且止于下限之后的，即与所查时段相交；
    `tail_max_ns` 为 `bounded` 各次所查时段末尾没有证明的最长一段，完全没有盖住的计整段。
    """
    start, step, stress = result.manifest["start_ns"], result.manifest["step_ns"], result.manifest["latency"]["feed_stress_ns"]
    found = Counter({"trade_reads": 0} | {f"trade_reads:{k}": 0 for k in ("history", "unbounded", "bounded", "proven", "tail_max_ns")})
    for market, runs in record["policy_trades"].items():
        for a, b, back, unbounded in runs:
            found["trade_reads"] += b - a
            found["trade_reads:unbounded"] += (b - a) * unbounded
            found["trade_reads:bounded"] += (b - a) * (back is not None)
            for now in range(start + a * step, start + b * step, step):
                known = now - stress
                proof = books.trade_coverage_as_of(market, known)
                found["trade_reads:history"] += proof.ok
                if back is None:
                    continue
                since = now - back
                end = max(since, proof.value.proved_ns) if proof.ok else since
                found["trade_reads:proven"] += end > since and proof.value.since_ns <= since
                found["trade_reads:tail_max_ns"] = max(found["trade_reads:tail_max_ns"], known - end)
    return dict(found)


def measure(result: ReplayResult, record: Mapping | None, known: Roster, decisions: range, rule: SampleRule, books: BookStore, venue: SimVenue, rebuilt: Mapping[str, tuple]) -> tuple[dict[str, int], dict[str, str]]:
    """核对一次运行能否收入样本，返回各项计数与证据摘要。不能收入的抛出 Unverified。books 为已核实来源的盘口库，venue 与 rebuilt 见 recheck_venue，同源记录逐项据此重算。"""
    if record is None:
        raise Unverified("没有同源记录，不得收入正式样本")
    total = _intact(result, record)
    if total != len(decisions):
        raise Unverified("同源记录的决策次数与登记的决策表不符")
    if record["books_sha256"] != books.manifest["books_sha256"]:
        raise Unverified("回放所用的标准层不是登记的那一份")
    if type(record["max_age_ns"]) is not int or record["max_age_ns"] != rule.max_age_ns:
        raise Unverified(f"同源记录的龄期上限 {record['max_age_ns']} 与登记的 {rule.max_age_ns} 不符")
    recheck(result, record, books)
    recheck_venue(result, record, venue, rebuilt)
    if not any(known.due(s, t) for s, t in known.members):
        raise Unverified("目录在整个时段里没有未收盘的市场，构不成样本")
    targets = {m.ticker for s, t in known.members for m in known.due(s, t) if m.reason is None}
    if absent := sorted(targets - record["coverage"].keys()):
        raise Unverified(f"目标市场没有盘口窗口：{', '.join(absent[:5])}，共 {len(absent)} 个")  # 没有数据的市场也有空窗口，所以这是遗漏
    runs = valid_runs(result, record, targets) if targets else {}

    def valid(m, i: int) -> bool:
        k = bisect_right(r := runs.get(m.ticker, []), i, key=lambda x: x[0])
        return m.reason is None and k > 0 and i < r[k - 1][1]

    # 未收盘、定义可用与盘口有效须在同一次决策成立。从无一次同时成立的留在分母里，向它们发出请求则作废；在途委托的终结与撤单不另受限
    due = {(m.ticker, t): m for s, t in known.members for m in known.due(s, t)}
    seen = {k for (k, t), m in due.items() if valid(m, decisions.index(t))}
    require_sample(result, record, seen, evidence_sha256=rule.evidence_sha256, allow_empty=True)
    for gate in (x for x in result.trace if x["type"] == "gate"):
        for s in gate["submissions"]:
            m = due.get((s["entity"][1], gate["at_ns"]))
            if s["body"].keys() != CANCEL and (m is None or m.reason is not None):
                raise Unverified(f"{s['entity'][1]} 在 {gate['at_ns']} 下单时，目录里没有可用的定义或已收盘")

    found = {"total": len(known.unseen), "valid": 0, "unusable": len(known.unseen), "missing_markets": len(targets - seen)}
    sent = [(i, due[m, t]) for t, i, m in orders(result)]  # 上面已核对每一单的定义当时可用
    found |= {"orders": len(sent), "orders_invalid": sum(not valid(m, i) for i, m in sent)}  # 策略当时无从得知盘口是否事后获认证，所以只计数，不作废
    for s, t in known.members:
        i, events = decisions.index(t), defaultdict(list)
        for m in known.due(s, t):
            events[m.event_ticker].append((valid(m, i), m))
        joint, unproven = rule.joint, known.unowned(s, t)
        for legs in events.values():
            good = sum(v for v, _ in legs)
            found["total"] += len(legs)
            found["valid"] += 0 if joint and (unproven or good < len(legs)) else good
            found["unusable"] += sum(m.reason is not None for _, m in legs)
    members = [[s, t, [asdict(m) for m in known.members[s, t]]] for s, t in sorted(known.members)]
    return found, {"book_record": record["record_sha256"], "book_roster": digest([members, known.unseen, known.listings])}
