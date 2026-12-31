"""上游接口的本地替身，字段名与各自负责方一致，合入后整文件删除。

Answer、Book 对应 kqr.core.visibility 与 kqr.book.types；FeeTerms 对应 kqr.catalog.types.FeeVersion 与 kqr.ledger.types.FeeTerms。扫描只用这里列出的字段。
"""

from dataclasses import dataclass

Level = tuple[int, int]  # (yes_price_e4, count_e2)


@dataclass(frozen=True)
class Book:
    bids: tuple[Level, ...]  # YES 轴，从高到低
    asks: tuple[Level, ...]  # YES 轴，从低到高


@dataclass(frozen=True)
class Answer:
    value: Book | None
    reason: str | None
    evidence_id: str | None
    available_at_ns: int | None


@dataclass(frozen=True)
class FeeTerms:
    fee_version_id: str
    taker_rate: str  # 系数乘以乘数
    effective_from_ns: int
    effective_to_ns: int | None
    status: str  # verified 或 scenario
    evidence_url: str

    def covers(self, at_ns: int) -> bool:
        return self.effective_from_ns <= at_ns and (self.effective_to_ns is None or at_ns < self.effective_to_ns)
