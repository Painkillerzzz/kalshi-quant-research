"""结算分桶。最终值为整数时，全部分桶须互斥且完备，否则拒绝。"""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from kqr.core.strict import strict


class BucketError(ValueError):
    pass


@dataclass(frozen=True)
@strict
class Bucket:
    """两端都含；空表示无界。"""

    ticker: str
    lo: int | None
    hi: int | None


def _strike(text: str | None) -> Decimal:
    try:
        value = Decimal(text)
    except (InvalidOperation, TypeError):
        raise BucketError(f"行权值 {text!r} 不合法") from None
    if not value.is_finite():
        raise BucketError(f"行权值 {text!r} 不合法")
    return value


def bucket(ticker: str, strike_type: str, floor: str | None, cap: str | None) -> Bucket:
    """greater 与 less 为严格比较，between 两端都含。"""
    if strike_type == "greater":
        return Bucket(ticker, math.floor(_strike(floor)) + 1, None)
    if strike_type == "less":
        return Bucket(ticker, None, math.ceil(_strike(cap)) - 1)
    if strike_type == "between":
        lo, hi = math.ceil(_strike(floor)), math.floor(_strike(cap))
        if lo > hi:
            raise BucketError("区间内没有整数")
        return Bucket(ticker, lo, hi)
    raise BucketError(f"比较方式 {strike_type!r} 未知")


def partition(buckets: Iterable[Bucket]) -> tuple[Bucket, ...]:
    rows = sorted(buckets, key=lambda b: (b.lo is not None, b.lo or 0))
    if len({b.ticker for b in rows}) != len(rows):
        raise BucketError("ticker 重复")
    if len(rows) < 2 or rows[0].lo is not None or rows[-1].hi is not None:
        raise BucketError("两端没有开区间")
    for a, b in zip(rows, rows[1:]):
        if a.hi is None or b.lo != a.hi + 1:
            raise BucketError(f"{a.ticker} 与 {b.ticker} 之间重叠或有空档")
    return tuple(rows)
