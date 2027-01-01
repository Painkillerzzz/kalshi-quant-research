"""回放中的结算须与标签库逐份相同。

盈亏与预测评分都由回放中的结算事件得出，而事件由接入方给出。自洽但与标签库不同的结算，账本重放与对账都发现不了。
标签库由持有标签的一方打开，只问、也只使用本段市场在本段终点之前可知的各行。
这只是逻辑上的截断：标签库打开时会读入整库，封存的盲测标签须另库保管，且开发环境无权读取，查询不返回不能当作隔离。
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from kqr.core.canonical import digest
from kqr.ledger.types import FACTS, CashMove, Determination, SettlementPaid
from kqr.replay.api import Event, Kind


class SettlementMismatch(ValueError):
    """回放中的结算与标签库不符，这次运行不能评估。"""


class Row(Protocol):
    """标签库中一个市场的一次观测，字段同 kqr.data.hindsight.LabelRow。"""

    ticker: str
    revision: int
    result: str | None  # yes、no 或 scalar。比例结算的支付可以恰为 0 或 1 美元，不能由支付反推
    yes_value_e4: int | None  # 被撤回或无法辨认时为空
    observation: int  # 同一修订的第几次观测
    settled_at_ns: int | None  # 市场结算时刻，还不知道时为空
    settled_at_coarse: bool  # 结算时刻只到秒，真实时刻在其后的一秒之内
    evidence_ids: tuple[str, ...]  # 第一项为得出结果的那条，其余如归属目录页每一版都可能引用
    available_at_ns: int | None


SECOND = 10**9


class Settlements(Protocol):
    def settlements(self, environment: str, tickers: Iterable[str], known_by_ns: int) -> Mapping[str, Sequence[Row]]:
        """各市场截至 known_by_ns（含）可知的全部行，按先后排列。没有的市场不列出。kqr.data.vault.Vault 即可。"""
        ...


@dataclass(frozen=True)
class Basis:
    """一次核对所依据的内容。"""

    sha256: str
    results: Mapping[tuple[str, int], str]  # (市场, 修订号) → 结果类型。回放只有支付，评分所用的类型以这里为准


# 账户事件与内容的对应。费用更正还没有对应的账本事实，评估不收
CONTENT = {Kind.RESULT: (Determination,), Kind.RESULT_CORRECTION: (Determination,), Kind.FUNDS_AVAILABLE: (SettlementPaid, CashMove), Kind.FEE_CORRECTION: ()}


def check_content(events: Iterable[Event]) -> None:
    """账户按内容入账，别处按种类挑选事件，两者须说的是同一件事：种类与内容互相对应，环境与市场也相同，不得夹带。

    账户在送达时入账，所以内容写明的出结果或到账时刻不得晚于送达，也不得晚于来源发布所能及的最晚一刻，否则现金会提前可用，或只是预告。
    早于来源时刻的照收：来源可以迟发，各处时钟不必相等。
    """
    for e in events:
        b, where = e.payload, f"{e.entity[1]} 的事件 {e.evidence_id}"
        if e.kind in CONTENT and type(b) not in CONTENT[e.kind] or e.kind not in CONTENT and isinstance(b, tuple(FACTS.values())):
            raise SettlementMismatch(f"{where} 种类为 {e.kind}，内容却是 {type(b).__name__}")
        if e.kind in CONTENT and (b.environment, getattr(b, "ticker", e.entity[1])) != e.entity:
            raise SettlementMismatch(f"{where} 的环境或市场与内容不符")
        at = b.determined_at_ns if isinstance(b, Determination) else b.paid_at_ns if isinstance(b, SettlementPaid) else None
        if at is not None and (e.available_at_ns is not None and at > _delivered(e) or e.exchange_at_ns is not None and at >= e.exchange_at_ns + e.exchange_precision_ns):
            raise SettlementMismatch(f"{where} 写明的时刻 {at} 晚于来源发布或送达的时刻")


def _delivered(e: Event) -> int:
    """不计附加延迟时送达账户的时刻，与调度相同。"""
    return max(e.available_at_ns, e.exchange_at_ns or e.available_at_ns)


def reconcile(events: Iterable[Event], labels: Settlements, environment: str, expected: Iterable[str], start_ns: int, end_ns: int) -> Basis:
    """逐个市场核对每一版结算的支付、可知时刻与证据，返回所依据内容的摘要与各版的结果类型。

    各版按修订号对应，到账引用的也是修订号，须是标签库已有的一版，
    且写明的到账时刻不早于送达时已知的结算时刻：公布结果不等于资金可用。来源时间的精度不能用来放宽；
    停用的一版没有结果，写有结算时刻也不能作依据；其后才被更正或撤回的不受影响。结算时刻只到秒的，到账须不早于那一秒的最后一刻，除非送达时已补足精度。据以放行的那次观测记入摘要。
    `expected` 为本段内目录列为未收盘的市场，含定义不可用的，它们也在分母里；另核对事件中出现的全部市场；后者在本段开始前已有结算、回放又没有重述的，与本段无关，只有到账的仍须有依据并记入摘要。
    标签库已知而回放没有的同样拒绝，否则漏送不利的结算只会显示为未结持仓。
    """
    events, expected, replayed, paid = list(events), set(expected), {}, {}
    check_content(events)
    tickers = set(expected)
    for e in events:
        tickers.add(e.entity[1])
        b = e.payload
        if isinstance(b, (Determination, SettlementPaid)) and e.available_at_ns is None:
            raise SettlementMismatch(f"{e.entity[1]} 的结算事件没有可知时刻，不能与标签库核对")
        if isinstance(b, SettlementPaid):
            paid.setdefault(e.entity[1], []).append((b.revision, b.paid_at_ns, _delivered(e), e.evidence_id))
            if e.evidence_id != b.evidence_id:
                raise SettlementMismatch(f"{e.entity[1]} 的到账事件与内容引用的证据不同")
        elif isinstance(b, Determination):
            replayed.setdefault(e.entity[1], {}).setdefault(b.revision, []).append((e.available_at_ns, b.yes_value_e4, {e.evidence_id, b.evidence_id}))
    known = labels.settlements(environment, sorted(tickers), end_ns - 1)
    basis, results = [], {}
    for ticker in sorted(tickers):
        first: dict[int, Row] = {}
        dated: dict[int, list[Row]] = {}  # 各版给出了结算时刻的各次观测，后一次只会更精确
        for r in known.get(ticker, ()):
            if r.ticker != ticker or r.available_at_ns is None or r.available_at_ns >= end_ns:
                raise SettlementMismatch(f"标签库对 {ticker} 的应答不是该市场的，或晚于索取的截止时刻")
            first.setdefault(r.revision, r)  # 同一修订的后续观测只补齐字段，以最早得知的为准
            if r.settled_at_ns is not None:
                dated.setdefault(r.revision, []).append(r)
        relied = []
        for revision, at, delivered, evidence in paid.get(ticker, ()):
            r = next((r for r in reversed(dated.get(revision, ())) if r.available_at_ns <= delivered), None)
            if r is None or r.result is None or at < r.settled_at_ns + (SECOND - 1 if r.settled_at_coarse else 0):
                raise SettlementMismatch(f"{ticker} 第 {revision} 版的到账没有依据：这一版没有结果（已停用），或送达时标签库还没有它的结算时刻，或不能证明到账在结算之后")
            relied.append([revision, at, delivered, evidence, _content(r)])
        if ticker not in expected and ticker not in replayed and all(r.available_at_ns < start_ns for r in first.values()):
            if relied:
                basis.append([ticker, [], sorted(relied)])
            continue
        ours = replayed.get(ticker, {})
        if any(len({value for _, value, _ in told}) > 1 for told in ours.values()):
            raise SettlementMismatch(f"{ticker} 的同一版结算在回放中有两种支付")
        if ours.keys() != first.keys() or not all(_same(ours[n], r) for n, r in first.items()):
            raise SettlementMismatch(f"{ticker} 在回放中的结算与标签库不符：回放 {len(ours)} 版，标签库 {len(first)} 版，支付、可知时刻与证据须逐版相同")
        results |= {(ticker, n): r.result for n, r in first.items()}
        basis.append([ticker, [_content(r) for _, r in sorted(first.items())], sorted(relied)])
    return Basis(digest([sorted(tickers), basis]), results)


def _content(r: Row) -> list:
    return [r.revision, r.observation, r.result, r.yes_value_e4, r.available_at_ns, r.settled_at_ns, r.settled_at_coarse, list(r.evidence_ids)]


def _same(told: list[tuple[int, int, set[str]]], row: Row) -> bool:
    """回放中最早得知这一版的各条，须与标签库首次观测同刻、同支付，且两处标识都指向得出结果的那条证据。其后的重复观测不改变首次。"""
    at = min(t for t, _, _ in told)
    return (at, told[0][1]) == (row.available_at_ns, row.yes_value_e4) and set().union(*(ids for t, _, ids in told if t == at)) == {row.evidence_ids[0]}
