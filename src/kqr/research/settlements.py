"""回放中的结算须与标签库逐份相同。

盈亏与预测评分都由回放中的结算事件得出，而事件由接入方给出。自洽但与标签库不同的结算，账本重放与对账都发现不了。
标签库由持有标签的一方打开，只问本段市场在本段终点之前可知的各行，因此不会打开之后的时段与封存的盲测段。
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Protocol

from kqr.core.canonical import digest
from kqr.ledger.types import Determination
from kqr.replay.api import Event, Kind


class SettlementMismatch(ValueError):
    """回放中的结算与标签库不符，这次运行不能评估。"""


class Row(Protocol):
    """标签库中一个市场的一次观测，字段同 kqr.data.hindsight.LabelRow。"""

    ticker: str
    revision: int
    yes_value_e4: int | None  # 被撤回或无法辨认时为空
    evidence_ids: tuple[str, ...]  # 第一项为得出结果的那条，其余如归属目录页每一版都可能引用
    available_at_ns: int | None


class Settlements(Protocol):
    def settlements(self, environment: str, tickers: Iterable[str], known_by_ns: int) -> Mapping[str, Sequence[Row]]:
        """各市场截至 known_by_ns（含）可知的全部行，按先后排列。没有的市场不列出。kqr.data.vault.Vault 即可。"""
        ...


def reconcile(events: Iterable[Event], labels: Settlements, environment: str, expected: Iterable[str], start_ns: int, end_ns: int) -> str:
    """逐个市场核对每一版结算的支付、可知时刻与证据，返回所依据内容的摘要。

    `expected` 为本段内目录列为未收盘的市场，另核对事件中出现的全部市场；后者在本段开始前已有结算、回放又没有重述的，与本段无关。
    标签库已知而回放没有的同样拒绝，否则漏送不利的结算只会显示为未结持仓。
    """
    expected, replayed = set(expected), {}
    tickers = set(expected)
    for e in events:
        tickers.add(e.entity[1])
        if e.kind in (Kind.RESULT, Kind.RESULT_CORRECTION):
            b: Determination = e.payload
            replayed.setdefault(e.entity[1], {}).setdefault(b.revision, []).append((e.available_at_ns, b.yes_value_e4, {e.evidence_id, b.evidence_id}))
    known = labels.settlements(environment, sorted(tickers), end_ns - 1)
    basis = []
    for ticker in sorted(tickers):
        first: dict[int, Row] = {}
        for r in known.get(ticker, ()):
            if r.ticker != ticker or r.available_at_ns is None or r.available_at_ns >= end_ns:
                raise SettlementMismatch(f"标签库对 {ticker} 的应答不是该市场的，或晚于索取的截止时刻")
            first.setdefault(r.revision, r)  # 同一修订的后续观测只补齐字段，以最早得知的为准
        if ticker not in expected and ticker not in replayed and all(r.available_at_ns < start_ns for r in first.values()):
            continue
        ours, theirs = [v for _, v in sorted(replayed.get(ticker, {}).items())], [r for _, r in sorted(first.items())]
        if any(len({value for _, value, _ in told}) > 1 for told in ours):
            raise SettlementMismatch(f"{ticker} 的同一版结算在回放中有两种支付")
        if len(ours) != len(theirs) or not all(_same(told, r) for told, r in zip(ours, theirs, strict=True)):
            raise SettlementMismatch(f"{ticker} 在回放中的结算与标签库不符：回放 {len(ours)} 版，标签库 {len(theirs)} 版，支付、可知时刻与证据须逐版相同")
        basis += [[ticker, r.revision, r.yes_value_e4, r.available_at_ns, list(r.evidence_ids)] for r in theirs]
    return digest([sorted(tickers), basis])


def _same(told: list[tuple[int, int, set[str]]], row: Row) -> bool:
    """回放中最早得知这一版的各条，须与标签库首次观测同刻、同支付，且两处标识都指向得出结果的那条证据。其后的重复观测不改变首次。"""
    at = min(t for t, _, _ in told)
    return (at, told[0][1]) == (row.available_at_ns, row.yes_value_e4) and set().union(*(ids for t, _, ids in told if t == at)) == {row.evidence_ids[0]}
