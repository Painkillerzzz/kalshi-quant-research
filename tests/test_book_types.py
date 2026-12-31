from kqr.book.types import PublicTrade, taker_volume_e2


def test_n8_block_trades_do_not_count_as_taker_volume():
    t = lambda side, count, block: PublicTrade("T", "SYN-M", 4000, count, side, block, 1, 1, "r")  # noqa: E731
    assert taker_volume_e2([t("yes", 200, False), t("yes", 900, True), t("no", 100, False)]) == {"yes": 200, "no": 100}
