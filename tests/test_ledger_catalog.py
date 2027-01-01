"""合约目录的费率表直接接到账本：公告 → 费率区间 → 报价、预留、成交。均为合成公告。"""

from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction
from types import SimpleNamespace

import pytest

from kqr.catalog.fees import FeeTable
from kqr.core.visibility import Answer
from kqr.ledger.book import Book
from kqr.ledger.fees import covers_window, fee_segments_as_of, terms_as_of, terms_from_version
from kqr.ledger.types import CashMove, Fill, FillBooking, Intent, MarketRef, Reserve
from test_fees import SCHEDULE, T0, H, Polls, S, fee_frame
from test_ledger_fees import ODD_DECIMALS

ENV, START, END = "synthetic", T0 + 2 * H, T0 + 4 * H
HALF = ("a", "quadratic", 0.5, 3 * H)  # 有效期中间乘数由 1 降为 0.5


def terms(polls, start=START, end=END, decided=START, schedule=SCHEDULE, precision=100, series="SYN"):
    return terms_as_of(FeeTable(polls.rows, schedule), ENV, series, "SYN-E", start, end, decided, precision)


def intent(tif="ioc", start=START, end=END):
    return Intent(ENV, "O1", "S", MarketRef("SYN-E-A", "SYN-E", "SYN", 0, 1, "binary_1usd"), "yes", 5500, 400, tif, start, end, ("sig",), None)


def funded():
    b = Book(ENV, 100, True)
    b.apply(CashMove(ENV, "D", "external_flow", 0, 100_000_000, "ev"), T0)
    return b


def test_announced_change_splits_the_window_and_is_reserved_at_the_higher_rate():
    fees = terms(Polls().quiet(H).quiet(2 * H, HALF))
    assert [(t.effective_from_ns, t.effective_to_ns, float(t.taker_rate)) for t in fees] == [(T0 + H, T0 + 3 * H, 0.07), (T0 + 3 * H, None, 0.035)]
    b, i = funded(), intent()
    quoted = b.quote(i, fees)
    assert b.apply(Reserve(i, fees, False, "ev"), START).status == "applied"
    # 4 × 0.55，费用 0.07 × 4 × 0.55 × 0.45，缓冲 401 步
    assert quoted == b.order("O1").reserved_e6 == 2_200_000 + 69_300 + 40_100
    # 换费率后成交，按成交时刻那一段计费，不算异常
    late = T0 + 3 * H
    (fee,) = terms(Polls().quiet(H).quiet(2 * H, HALF), late, late, late)
    assert b.apply(FillBooking(Fill(ENV, "F1", "O1", "SYN-E-A", "yes", 5500, 400, "taker", late, 1, "ev"), fee), late).status == "applied"
    assert b.postings()["F1"].trade_fee_e6 == 34_650 and not b.incidents() and not any("fee" in x for x in b.certification_issues())


def test_change_announced_after_the_decision_is_not_used():
    p = Polls().quiet(H).quiet(2 * H + 1, HALF)
    assert [float(t.taker_rate) for t in terms(p)] == [0.07]
    assert [float(t.taker_rate) for t in terms(p, decided=START + 1)] == [0.07, 0.035]


def test_doubtful_fees_can_be_computed_but_never_certified():
    fees = terms(Polls().quiet(H), schedule=replace(SCHEDULE, confirmed_series=frozenset()))
    b = funded()
    assert b.apply(Reserve(intent(), fees, False, "ev"), START).status == "applied"
    assert b.certification_issues()[0] == f"scenario_fee: {fees[0].fee_version_id}"


@pytest.mark.parametrize("polls", [
    Polls(),  # 没有任何公告
    Polls().quiet(H).quiet(2 * H, ("a", "flat", 1, 3 * H)),  # 后半段费用类型不支持
    Polls().quiet(H).quiet(2 * H, HALF, ("b", "quadratic", 2, 3 * H)),  # 同一时刻两条公告互相矛盾
])  # fmt: skip
def test_any_unknown_stretch_leaves_no_terms_and_no_order(polls):
    fees, b = terms(polls), funded()
    assert fees == () and not covers_window(fees, START, END)
    assert b.apply(Reserve(intent(), fees, False, "ev"), START).reason == "unknown_fee" and b.shard(0).reserved_e6 == 0


def test_window_before_the_first_known_statement_is_unknown():
    assert terms(Polls().quiet(H), start=T0 + H - 1) == () and terms(Polls().quiet(H), start=T0 + H) != ()


def test_unproven_maker_multiplier_allows_taker_orders_only():
    p = Polls().quiet(H)
    p.series(2 * H, "quadratic_with_maker_fees")
    fees = terms(p)
    assert fees[0].maker_rate is None
    assert funded().apply(Reserve(intent(), fees, False, "ev"), START).status == "applied"
    assert funded().apply(Reserve(intent("gtc"), fees, False, "ev"), START).reason == "unknown_fee"


def test_rate_that_returns_to_an_earlier_value_shares_its_version_without_conflict():
    p = Polls().quiet(H).quiet(2 * H, HALF, ("b", "quadratic", 1, 3 * H + 10**9))
    fees = terms(p)
    assert len(fees) == 3 and fees[0].fee_version_id == fees[2].fee_version_id != fees[1].fee_version_id
    assert funded().apply(Reserve(intent(), fees, False, "ev"), START).status == "applied"


def test_segments_carry_the_announcement_behind_each_rate():
    p = Polls().quiet(H).quiet(2 * H, HALF)
    table = FeeTable(p.rows, SCHEDULE)
    got = fee_segments_as_of(table, ENV, "SYN", "SYN-E", START, END, START, 100)
    assert tuple(s.terms for s in got) == terms(p)
    for s in got:  # 与逐刻直接查询同源
        a = table.fee_as_of(ENV, "SYN", "SYN-E", max(s.terms.effective_from_ns, START), START)
        assert (s.evidence_id, s.available_at_ns, s.status_reason) == (a.evidence_id, a.available_at_ns, None)
    assert [s.available_at_ns - T0 for s in got] == [H, 2 * H] and len({s.evidence_id for s in got}) == 2
    assert all(s.decided_at_ns == START for s in got)


def test_same_rate_from_another_announcement_keeps_its_own_evidence():
    """数值相同而来源不同，费率版本号相同，证据与知晓时刻不同。"""
    late = Polls().quiet(H + 1)
    late.rows = [r | {"raw_ref": f"other-{r['raw_ref']}"} for r in late.rows]
    a, b = (fee_segments_as_of(FeeTable(p.rows, SCHEDULE), ENV, "SYN", "SYN-E", START, END, START, 100)[0] for p in (Polls().quiet(H), late))
    assert a.terms.fee_version_id == b.terms.fee_version_id and a.terms.taker_rate == b.terms.taker_rate
    assert (a.evidence_id, a.available_at_ns) != (b.evidence_id, b.available_at_ns) and a.terms.effective_from_ns != b.terms.effective_from_ns


def test_doubtful_segment_says_why_and_unknown_window_gives_nothing():
    (s,) = fee_segments_as_of(FeeTable(Polls().quiet(H).rows, replace(SCHEDULE, confirmed_series=frozenset())), ENV, "SYN", "SYN-E", START, END, START, 100)
    assert (s.terms.status, s.status_reason) == ("scenario", "series_not_confirmed")
    gone = Polls().quiet(H).quiet(2 * H, ("a", "flat", 1, 3 * H))
    assert fee_segments_as_of(FeeTable(gone.rows, SCHEDULE), ENV, "SYN", "SYN-E", START, END, START, 100) == ()


def test_a_window_touching_a_stop_or_a_possible_announcement_gives_no_rate():
    """停用的时段里没有费率，只在其外的窗口照常。"""
    for bad in ({"seq": 0}, {"mult": 0.5}):  # 撞不了号的坏帧；与未到期排期相同的推送
        p = Polls().quiet(H)
        p.event_changes(H + 1, ("c", "SYN-E", "quadratic", 0.5, 3 * H))
        fee_frame(p, 2 * H + 1, **bad)
        assert terms(p, decided=END) == () and len(terms(p, start=T0 + H, end=T0 + 2 * H, decided=END)) == 1


def test_segments_after_a_stop_carry_the_page_that_ended_it():
    p = Polls().quiet(H)
    fee_frame(p, H + 1, seq=0)
    page = p.event(H + 10)
    (s,) = fee_segments_as_of(FeeTable(p.rows, SCHEDULE), ENV, "SYN", "SYN-E", START, END, START, 100)
    assert (s.evidence_id, s.available_at_ns) == (page, T0 + H + 10) and s.terms.effective_from_ns == T0 + H + 10


def test_a_window_reaching_into_a_change_that_cannot_be_ordered_gives_no_rate():
    p = Polls().quiet(H)
    p.event(3 * H, asked=3 * H - 3 * S, fee_type_override="quadratic", fee_multiplier_override=3)
    booked = terms(p, decided=T0 + 3 * H)
    fee_frame(p, 3 * H + S, sent=3 * H - 2 * S)
    assert terms(p, decided=END) == () and terms(p, decided=T0 + 3 * H) == booked and len(booked) == 2
    assert len(terms(p, end=T0 + 3 * H, decided=END)) == 2  # 停用之前的窗口照常


def test_a_window_opening_on_overlapping_pages_during_a_stop_gives_no_rate():
    p, three, four = Polls().quiet(H), {"fee_type_override": "quadratic", "fee_multiplier_override": 3}, {"fee_type_override": "quadratic", "fee_multiplier_override": 4}
    p.event(H + 3 * S, asked=H, **three)
    fee_frame(p, H + 4 * S, sent=H + S)
    p.event(H + 8 * S, asked=H + 3 * S + S // 2, **four)
    p.event(H + 9 * S, asked=H + 5 * S, **three)
    at = T0 + H + 9 * S
    assert terms(p, start=at, end=at + H, decided=at) == ()
    p.event(H + 20 * S, asked=H + 19 * S, **four)
    assert terms(p, start=at, end=at + H, decided=END) == () and len(terms(p, start=T0 + H + 20 * S, end=END, decided=END)) == 1


def test_a_notice_arriving_after_its_change_took_effect_leaves_no_rate_from_then_on():
    """603 秒才收到的排期不改写 602 秒的决定，此后的窗口没有费率，恢复后回看仍没有。"""
    p = Polls().quiet(H)
    fee_frame(p, H + 602 * S, sent=H + 599 * S)
    then, now = T0 + H + 602 * S, T0 + H + 603 * S
    booked = terms(p, start=then, end=END, decided=then)
    p.event_changes(H + 603 * S, ("c", "SYN-E", "quadratic", 3, H + 600 * S), asked=H + 598 * S)
    assert terms(p, start=then, end=END, decided=then) == booked and len(booked) == 1
    assert terms(p, start=now, end=END, decided=now) == ()
    p.event(H + 900 * S, fee_type_override="quadratic", fee_multiplier_override=3)
    assert terms(p, start=now, end=END, decided=END) == () and len(terms(p, start=T0 + H + 900 * S, end=END, decided=END)) == 1


def test_a_late_series_notice_prices_the_window_as_if_it_had_come_in_time():
    got = []
    for notice in (H + 599 * S, H + 603 * S):
        p, row = Polls().quiet(H), ("c", "quadratic", 3, H + 600 * S)
        for at, call in sorted([(notice, lambda: p.series_changes(notice, row)), (H + 602 * S, lambda: p.page(H + 602 * S, "/series/SYN", {"series": {"ticker": "SYN", "fee_type": "quadratic", "fee_multiplier": 1}}, H + 601 * S))], key=lambda x: x[0]):
            call()
        now = T0 + H + 603 * S
        (s,) = fee_segments_as_of(FeeTable(p.rows, SCHEDULE), ENV, "SYN", "SYN-E", now, END, now, 100)
        got.append(s.terms)
        assert s.available_at_ns == T0 + notice
    assert got[0] == got[1] and got[0].effective_from_ns == T0 + H + 600 * S


def test_a_push_that_may_only_announce_a_later_noticed_change_gives_no_rate_until_it_is_due():
    p = Polls().quiet(H)
    fee_frame(p, 2 * H)
    p.event_changes(2 * H + S, ("c", "SYN-E", "quadratic", 2, 3 * H), asked=2 * H - S)
    now = T0 + 2 * H + S
    assert terms(p, start=now, end=T0 + 3 * H - 1, decided=now) == terms(p, start=now, end=END, decided=now) == ()
    assert len(terms(p, decided=T0 + 2 * H)) == 1 and len(terms(p, start=T0 + 3 * H, end=END, decided=now)) == 1


def test_a_segment_after_a_clearing_carries_the_clearing():
    p = Polls().quiet(H)
    fee_frame(p, H + S)
    clearing = fee_frame(p, H + 2 * S, kind=None, mult=None, seq=2)
    (s,) = fee_segments_as_of(FeeTable(p.rows, SCHEDULE), ENV, "SYN", "SYN-E", START, END, START, 100)
    assert (s.evidence_id, s.available_at_ns, s.terms.effective_from_ns) == (clearing, T0 + H + 2 * S, T0 + H + 2 * S)


def test_each_segment_is_queried_exactly_once():
    calls = []

    class Query:
        def fee_as_of(self, *a):
            calls.append(a)
            return FeeTable(Polls().quiet(H).quiet(2 * H, HALF).rows, SCHEDULE).fee_as_of(*a)

    assert len(fee_segments_as_of(Query(), ENV, "SYN", "SYN-E", START, END, START, 100)) == len(calls) == 2


@pytest.mark.parametrize("patch,version", [
    ({"evidence_id": None}, {}),
    ({"evidence_id": ""}, {}),
    ({"available_at_ns": None}, {}),
    ({"available_at_ns": START + 1}, {}),  # 晚一纳秒才可知
    ({"available_at_ns": True}, {}),
    ({"available_at_ns": -1}, {}),
    ({"available_at_ns": float(START)}, {}),
    ({"value": None}, {}),
    ({"tier": "V3"}, {}),  # V3 没有可证的可见时间，所填时刻是伪造的（G3-FEE-08）
    ({"tier": "V3", "available_at_ns": None}, {}),
    ({"tier": None}, {}),
    ({"tier": "V9"}, {}),
    ({"tier": ["V1"]}, {}),
    ({}, {"status": "certified"}),
    ({}, {"scope_ticker": "OTHER"}),
    ({}, {"scope": "event"}),  # 事件层却给出系列代码
    ({}, {"scope": "market"}),
    ({}, {"scope": None, "scope_ticker": None}),
    ({}, {"taker_coefficient": 0.07}),  # 合同只收十进制文本，浮点数转换后不再是 0.07
    ({}, {"maker_coefficient": Decimal("0.0175")}),
    ({}, {"multiplier": 1}),
    ({}, {"maker_multiplier": 0.0}),
    ({}, {"taker_coefficient": "NaN"}),
    ({}, {"taker_coefficient": "-0.07"}),
    ({}, {"multiplier": "Infinity"}),
    ({}, {"multiplier": "一"}),
    *(({}, {"taker_coefficient": x}) for x in ODD_DECIMALS),  # G3-FEE-09
    ({}, {"taker_coefficient": None}),  # 只有挂单乘数可以为空
    ({}, {"effective_from_ns": START + 1}),  # 所给区间不含所问时刻
    ({}, {"effective_to_ns": START}),
])  # fmt: skip
@pytest.mark.parametrize("read", [fee_segments_as_of, terms_as_of])
def test_answer_that_breaks_the_query_contract_is_refused_loudly(read, patch, version):
    """换用别的查询实现时，不合约定的答案不得当作费率，也不得悄悄当作“未知”（G3-FEE-07）。"""

    class Query:
        def fee_as_of(self, *a):
            good = FeeTable(Polls().quiet(H).rows, SCHEDULE).fee_as_of(*a)
            fake = SimpleNamespace(**vars(good) | {"value": replace(good.value, **version)} | patch)
            return fake

    with pytest.raises(ValueError, match="费率(答案|版本)"):
        read(Query(), ENV, "SYN", "SYN-E", START, END, START, 100)


def test_answer_known_exactly_at_the_decision_is_accepted():
    p = Polls().quiet(H).quiet(2 * H, HALF)
    assert [s.available_at_ns for s in fee_segments_as_of(FeeTable(p.rows, SCHEDULE), ENV, "SYN", "SYN-E", START, END, START, 100)][-1] == START


@pytest.mark.parametrize("read", [fee_segments_as_of, terms_as_of])
@pytest.mark.parametrize("patch", [{"tier": "V3"}, {"evidence_id": None}, {"available_at_ns": START + 1}])
def test_one_bad_answer_in_a_later_segment_spoils_the_whole_window(read, patch):
    class Query:
        def fee_as_of(self, env, series, event, at, decided):
            a = FeeTable(Polls().quiet(H).quiet(2 * H, HALF).rows, SCHEDULE).fee_as_of(env, series, event, at, decided)
            return a if at < T0 + 3 * H else SimpleNamespace(**vars(a) | patch)

    with pytest.raises(ValueError, match="费率答案"):
        read(Query(), ENV, "SYN", "SYN-E", START, END, START, 100)


@pytest.mark.parametrize("tier", ["V1", "V2"])
def test_trusted_tier_is_carried_with_the_segment(tier):
    class Query:
        def fee_as_of(self, *a):
            return replace(FeeTable(Polls().quiet(2 * H).rows, SCHEDULE).fee_as_of(*a), tier=tier)

    (s,) = fee_segments_as_of(Query(), ENV, "SYN", "SYN-E", START, END, START, 100)
    assert (s.tier, s.available_at_ns) == (tier, START)  # 恰在决策时刻可知


@pytest.mark.parametrize("reason", ["not_yet_available", "conflict", "unsupported"])
def test_unavailable_answer_stays_unavailable_whatever_else_it_carries(reason):
    class Query:
        def fee_as_of(self, *_):
            return Answer(None, reason, evidence_id="e", available_at_ns=START, tier="V1")

    assert fee_segments_as_of(Query(), ENV, "SYN", "SYN-E", START, END, START, 100) == terms_as_of(Query(), ENV, "SYN", "SYN-E", START, END, START, 100) == ()


@pytest.mark.parametrize("precision", [3, 28, 100])
def test_rate_is_the_exact_product_whatever_the_ambient_precision(precision):
    """允许的最长系数与乘数，乘积有 24 位小数，不随调用处的十进制上下文变化（G3-FEE-09）。"""
    a, b = "0.000999999999", "999.999999999999"

    class Query:
        def fee_as_of(self, *args):
            good = FeeTable(Polls().quiet(H).rows, SCHEDULE).fee_as_of(*args)
            return replace(good, value=replace(good.value, taker_coefficient=a, multiplier=b))

    with localcontext(prec=precision):
        (t,) = terms_as_of(Query(), ENV, "SYN", "SYN-E", START, END, START, 100)
        assert t == terms_from_version(Query().fee_as_of(ENV, "SYN", "SYN-E", START, START).value, 100)
    assert Fraction(t.taker_rate) == Fraction(a) * Fraction(b)
