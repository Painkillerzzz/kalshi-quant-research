from kqr.book.types import PublicTrade, taker_volume_e2


def trade(i, side="yes", count=200, block=False, at=1):
    return PublicTrade(i, "SYN-M", 4000, count, side, block, 1, at, f"r{at}")


def test_n8_block_trades_do_not_count_as_taker_volume():
    assert taker_volume_e2([trade("A"), trade("B", count=900, block=True), trade("C", "no", 100)]) == {"yes": 200, "no": 100}


def test_repeated_delivery_of_one_trade_counts_once_and_a_disputed_one_not_at_all():
    """G2-BOOK-01：同编号同内容只计一次，与收到几次、何时收到无关；同编号不同内容不计，与次序无关。"""
    assert taker_volume_e2([trade("A"), trade("A", at=9), trade("B")]) == {"yes": 400, "no": 0}
    for rows in ([trade("A"), trade("A", count=300), trade("A"), trade("C", "no")], [trade("A", block=True), trade("A"), trade("C", "no")]):
        assert taker_volume_e2(rows) == taker_volume_e2(rows[::-1]) == {"yes": 0, "no": 200}
