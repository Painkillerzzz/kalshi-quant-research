"""决策样本的逐笔统计接真实的盘口库实现：覆盖证明与逐笔都取自 BookStore。全部为合成帧。"""

from test_book import M1, S, Books, store  # noqa: F401

from kqr.data.types import Stamp
from kqr.data.view import bind
from kqr.samples.btc15m.slices import Spec, TradeProofs, _Tape


def flow(s, at):
    view = bind({"book": s, "trade_feed": TradeProofs(s)}, s.environment, int(at * S))
    tape = _Tape(view, s.environment, M1, Spec(), Stamp(("terms",), "V1", 0, basis="query"))
    got = {v.name: (v.value, v.reason) for v in tape.values()}
    return got["trade_count"], got["trade_window_age"], tape.stamp.available_at_ns


def frames(lost=False):
    t = Books().open(0)
    t.snap(1, 1)
    for i, at in enumerate((2, 30, 70, 95), 1):
        t.trade(at, f"a{i}", i + (lost and i > 2))
    return t


def test_counts_follow_the_stores_own_proof(store):  # noqa: F811
    s = store(frames())
    assert flow(s, 60)[0] == (None, "window_unproven")  # 证明到 29 秒，已超过 30 秒龄期
    count, age, seen = flow(s, 100)
    assert count == (1, None) and age == (6 * S, None) and seen // S == 95  # 窗口为 [34, 94)，只含 70 秒的一笔；95 秒那笔推进了证明，自己不在内


def test_a_lost_sequence_number_is_missing_not_zero(store):  # noqa: F811
    assert flow(store(frames(lost=True)), 100)[0] == (None, "window_unproven")
