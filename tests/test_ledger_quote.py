"""报价与实际预留一致：查询不写账。"""

import pytest

from test_ledger_book import ONCE, book, feed, held_long, reserve


@pytest.mark.parametrize("wrap", ONCE.values(), ids=ONCE)
@pytest.mark.parametrize("others", [(), (reserve("A", "no", 6000, 100),)], ids=["无他单", "已有平仓单"])
@pytest.mark.parametrize("count", [200, 300, 500], ids=["部分平仓", "恰好平完", "反手"])
def test_quote_against_an_opposite_position_equals_the_markets_added_hold(count, others, wrap):
    """新单会改变同市场其他订单的占用，报价须等于整个市场的增量，且查询不写账。"""
    b, r = book(*held_long(), *others), reserve("N", "no", 6000, count)
    before, entries, held = b.snapshot(), len(b.entries), b.shard(2).reserved_e6
    quoted = b.quote(r.intent, wrap(r.fees))
    assert b.snapshot() == before and len(b.entries) == entries
    assert feed(b, r)[0].status == "applied"
    assert quoted == b.shard(2).reserved_e6 - held
