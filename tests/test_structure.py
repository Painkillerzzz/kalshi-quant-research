"""结构定价扫描。盘口全部为合成数据，不代表真实行情。"""

import json
import random
import subprocess
import sys
from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import cache
from pathlib import Path

import pytest

from kqr.book.types import Book
from kqr.catalog.contracts import as_row
from kqr.catalog.types import PriceRange
from kqr.core.canonical import digest, utc_ns
from kqr.core.visibility import Answer
from kqr.ledger.fees import charge
from kqr.ledger.types import FeeTerms
from kqr.structure.costs import buy_cost, fee_bound, order_fee, take
from kqr.structure.load import load
from kqr.structure.scan import Query, _scan, fee_content_id, next_price, scan
from kqr.structure.states import Evidence, state_matrix, worst_payout
from test_ledger_fees import ODD_DECIMALS

ROOT = Path(__file__).parents[1]
EX = ROOT / "research/examples"
NOW = utc_ns("2030-01-01T12:00:00Z")
EXAMPLE = json.loads((EX / "structure_scan.synthetic.json").read_text())
LOADED = load(EXAMPLE)
WEATHER = [a.value for a in LOADED["contracts"].values()]
TICKERS = [c.definition.ticker for c in WEATHER]
FEE = LOADED["fees"][TICKERS[0]].value
TERMS = WEATHER[0].definition.terms_sha256
RATES = FeeTerms("syn", "0.07", None, 0, None, "verified")
QUERY = Query("visible", "synthetic", 0, 0, 0)  # 判定逻辑的用例直接进内层；对外的认证入口见 test_structure_evidence.py
ALL_KINDS = ("off_grid", "no_data", "split", "refund", "non_atomic")


def book(ask=1500, bid=1000, count=1000, at=NOW, bids=None, asks=None):
    value = Book(tuple(bids if bids is not None else [(bid, count)]), tuple(asks if asks is not None else [(ask, count)]), at, at, None, "syn-snapshot", "syn")
    return Answer(value, None, "syn-book", at, "V1")


def altered(c, **kw):
    """改动定义字段并重算摘要；comparison、rule、market_day 属于合约本身。"""
    outer = {k: kw.pop(k) for k in ("comparison", "rule", "market_day", "payout_model") if k in kw}
    d = replace(c.definition, **kw)
    d = replace(d, definition_sha256=digest({k: v for k, v in as_row(d).items() if k != "definition_sha256"}))
    return replace(c, definition=d, **outer)


def changed(i, **kw):
    return [altered(c, **kw) if j == i else c for j, c in enumerate(WEATHER)]


def every(**kw):
    return [altered(c, **kw) for c in WEATHER]


def refee(**kw):
    """内容变动后版本号随之改变。"""
    v = replace(FEE, **kw)
    return replace(v, fee_version_id=fee_content_id(v))


def answered(value, **kw):
    return replace(Answer(value, None, "syn-page", NOW, "V1", age_from_ns=NOW), **kw)


def proof(kind, **kw):
    """假设规则写明了这一条。正例都建立在这种虚构依据上，现行条款没有。"""
    fields = {"claim": kind, "environment": "synthetic", "terms_sha256": TERMS, "ref": "synthetic:hypothetical-terms", "locator": f"clause:{kind}",
              "valid_from_ns": NOW - 1, "valid_to_ns": NOW + 1, "status": "verified", "verified_by": "synthetic-reviewer", "verified_at_ns": NOW,
              "value_step": "1" if kind == "off_grid" else None, "endpoints_verified": kind == "off_grid",
              "mechanism": "synthetic:all-or-none-basket" if kind == "non_atomic" else None}  # fmt: skip
    return Evidence(**fields | kw)


def excluded(*kinds):
    return {k: proof(k) for k in kinds}


def run(books=None, contracts=WEATHER, fees=None, **kw):
    """fees 可以是一份费率，也可以是按市场覆盖的答案。"""
    tickers = [c.definition.ticker for c in contracts]
    fees = {t: answered(fees or FEE) for t in tickers} if not isinstance(fees, dict) else {t: answered(FEE) for t in tickers} | fees
    books = {t: book() for t in tickers} | (books or {})
    return _scan({c.definition.ticker: answered(c) for c in contracts}, books, fees, **{"decision_ns": NOW, "precisions_e6": (100,), "query": QUERY} | kw)


def basket(report, *legs):
    return next(b for b in report["baskets"] if [(x["ticker"], x["side"]) for x in b["legs"]] == list(legs))


YES_SET = tuple((t, "yes") for t in TICKERS)
NO_SET = tuple((t, "no") for t in TICKERS)


# 结算状态矩阵


def test_every_integer_lands_in_exactly_one_bucket():
    states = state_matrix(WEATHER)
    grid = [s for s in states if s.kind == "grid"]
    assert grid and all(sum(s.yes) == 1 for s in grid)


def test_fractional_values_between_buckets_pay_nobody():
    gaps = [s for s in state_matrix(WEATHER) if s.kind == "off_grid" and sum(s.yes) == 0]
    assert [s.label for s in gaps] == ["(43, 44)", "(45, 46)", "(47, 48)"]


def test_finer_value_step_turns_gaps_into_ordinary_states():
    states = state_matrix(WEATHER, value_step=Fraction(1, 10))
    assert min(sum(s.yes) for s in states if s.kind == "grid") == 0


def test_boundary_operators():
    def one(kind, floor=None, cap=None):
        c = altered(WEATHER[0], comparison=kind, strike_type=kind, floor_strike=floor, cap_strike=cap)
        return {s.label: s.yes[0] for s in state_matrix([c])}

    assert one("greater", "49")["49"] == 0 and one("greater_or_equal", "49")["49"] == 1
    assert one("less", None, "42")["42"] == 0 and one("less_or_equal", None, "42")["42"] == 1
    between = one("between", "42", "43")
    assert (between["42"], between["43"], between["(-inf, 42)"], between["(43, +inf)"]) == (1, 1, 0, 0)


def test_missing_bucket_leaves_the_yes_set_incomplete():
    report = run(contracts=WEATHER[:2] + WEATHER[3:])
    assert report["event"]["complete_on_grid"] is False and report["event"]["exclusive"] is True
    assert not any(b["shape"] == "yes_set" for b in report["baskets"])


def test_overlapping_buckets_are_not_exclusive():
    wide = altered(WEATHER[2], cap_strike="46")
    report = run(contracts=WEATHER[:2] + [wide] + WEATHER[3:])
    assert report["event"]["exclusive"] is False
    pair = [(wide.definition.ticker, "no"), (TICKERS[3], "no")]
    assert not any([(x["ticker"], x["side"]) for x in b["legs"]] == pair for b in report["baskets"])


# 费用与深度


HUGE = 10**30


@pytest.mark.parametrize(("kind", "rows", "counts", "principals", "want"), [
    ("grid", [(10_000, 0)], [3, 5], [0, 0], 30_000),
    ("grid", [(10_000, 0), (0, 10_000)], [3, 5], [0, 0], 30_000),
    ("grid", [], [3, 5], [0, 0], None),
    ("split", [(10_000, 0)], [3, 5], [0, 0], 30_000),
    ("split", [(10_000, 0), (0, 10_000), (10_000, 10_000)], [3, 5], [0, 0], 0),
    ("split", [(10_000, 0), (10_000, 10_000)], [3, 5], [0, 0], 30_000),
    ("refund", [(10_000, 0)], [3, 5], [7_000, 9_000], 7_000),  # 兑付高于本金的腿以退回本金为最差
    ("refund", [(10_000, 0), (0, 10_000)], [3, 5], [40_000, 9_000], 9_000),  # 本金高于兑付时不取本金
    ("no_data", [(10_000, 10_000)], [3, 5], [7_000, 9_000], 0),
    ("grid", [(10_000, 10_000)], [HUGE, 1], [0, 0], 10_000 * HUGE + 10_000),
    ("split", [(10_000, 10_000), (0, 10_000)], [HUGE, HUGE + 1], [0, 0], 10_000 * HUGE + 10_000),
    ("refund", [(10_000, 10_000)], [HUGE, 1], [10_000 * HUGE - 1, 10_000], 10_000 * HUGE + 9_999),
])  # fmt: skip
def test_worst_payout_by_hand(kind, rows, counts, principals, want):
    """单行、多行、超出 64 位的整数与退款本金上限。"""
    got = worst_payout(kind, {"grid": rows, "off_grid": []}, counts, principals, ("grid", "off_grid"))
    assert got == want and type(got) is type(want)


@pytest.mark.parametrize("kind", ["grid", "split", "refund"])
def test_worst_payout_refuses_legs_that_do_not_line_up(kind):
    for counts in ([1], [1, 1, 1]):
        with pytest.raises(ValueError):
            worst_payout(kind, {"grid": [(10_000, 0)], "off_grid": []}, counts, [0, 0], ("grid", "off_grid"))


@pytest.mark.parametrize("rows", [[(10_000, 0), (10_000, 0, 10_000)], [(10_000, 0, 10_000), (10_000, 0)]])
@pytest.mark.parametrize("kind", ["grid", "split", "refund"])
def test_worst_payout_refuses_rows_of_different_widths_in_either_order(kind, rows):
    """短行恰与张数等宽时，长行多出的一腿不得被忽略。"""
    with pytest.raises(ValueError):
        worst_payout(kind, {"grid": rows, "off_grid": []}, [1, 1], [0, 0], ("grid", "off_grid"))


def test_order_fee_matches_published_cases():
    for case in json.loads((EX / "fees.synthetic.json").read_text())["cases"]:
        rate = str(Decimal(case["coefficient"]) * Decimal(case["multiplier"]))
        fees = order_fee([(f["price_e4"], f["count_e2"]) for f in case["fills"]], replace(RATES, taker_rate=rate), case["precision_e6"])
        assert fees == sum(w["trade_fee_e6"] + w["rounding_e6"] - w["rebate_e6"] for w in case["expected"]), case["id"]


@pytest.mark.parametrize("precision", [100, 10_000])
@pytest.mark.parametrize("sell", [False, True])
def test_fee_bound_covers_any_split(precision, sell):
    rng = random.Random(7)
    for _ in range(150):
        levels = [(rng.choice([1, 9, 137, 550, 1500, 5000, 9900]), rng.randint(1, 60)) for _ in range(rng.randint(1, 3))]
        fills = []
        for price, left in levels:
            while left:
                part = rng.randint(1, min(left, rng.choice([1, 5, 60])))
                fills.append((price, part))
                left -= part
        assert order_fee(fills, RATES, precision, sell=sell) <= fee_bound(levels, RATES, precision, step_e2=1)


@pytest.mark.parametrize("legs, sides, own", [
    (YES_SET, {"asks": [(1400, 37), (1500, 963)]}, lambda p: p),
    (NO_SET, {"asks": [(9000, 1)], "bids": [(2500, 37), (2400, 963)]}, lambda p: 10_000 - p),
])  # fmt: skip
def test_reported_fee_is_the_ledger_charge_for_the_same_fills(legs, sides, own):
    """两档成交属于同一张订单，舍入差额跨档结转；NO 腿按 YES 价计费。"""
    carried, fee = 0, 0
    for p, n in sides.get("bids") or sides["asks"]:
        c = charge(RATES, "taker", p, n, -own(p) * n, carried, 10_000)
        carried, fee = c.accumulator_e6, fee + c.net_fee_e6
    got = basket(run({t: book(**sides) for t in TICKERS}, precisions_e6=(10_000,)), *legs)
    assert got["count_e2"] == 1000 and got["fee_e6"] == 6 * fee


def test_depth_is_walked_level_by_level():
    levels = [(5400, 200), (5600, 300)]
    assert take(levels, 400) == [(5400, 200), (5600, 200)]
    assert take(levels, 501) is None
    assert buy_cost(take(levels, 200), RATES, (100,), 1).level == 1_114_800


# 全套成本


def test_full_set_cost_by_hand():
    """六腿各 10 张、0.15：本金 9.0，每腿费 0.0893，到期 10。"""
    b = basket(run(), *YES_SET)
    assert (b["count_e2"], b["gross_e6"], b["fee_e6"]) == (1000, 9_000_000, 535_800)
    assert b["net_by_state_e6"]["grid"] == 464_200
    assert b["net_by_state_e6"]["off_grid"] == -9_535_800


def test_no_set_uses_yes_bids_and_pays_n_minus_one():
    b = basket(run({t: book(ask=2500, bid=2000) for t in TICKERS}), *NO_SET)
    assert b["gross_e6"] == 6 * 8000 * 1000
    assert b["net_by_state_e6"]["grid"] == 50_000_000 - 48_000_000 - b["fee_e6"]
    assert b["net_by_state_e6"]["off_grid"] == b["net_by_state_e6"]["grid"]


def test_size_stops_where_the_next_level_no_longer_pays():
    deep = {t: book(asks=[(1500, 1000), (3000, 5000)]) for t in TICKERS}
    assert basket(run(deep), *YES_SET)["count_e2"] == 1000


def test_shallowest_leg_limits_size():
    assert basket(run({TICKERS[2]: book(count=37)}), *YES_SET)["count_e2"] == 37


def test_unknown_account_precision_uses_the_worse_one():
    known, unknown = (basket(run(precisions_e6=p), *YES_SET) for p in ((100,), (100, 10_000)))
    assert unknown["fee_e6"] > known["fee_e6"]


# 判定


def test_apparent_free_money_is_only_relative_value_under_published_terms():
    b = basket(run(), *YES_SET)
    assert b["verdict"] == "relative_value"
    assert set(b["blocking"]) == set(ALL_KINDS)


@pytest.mark.parametrize("missing", ALL_KINDS)
def test_each_unexcluded_state_or_path_blocks_arbitrage(missing):
    b = basket(run(exclusions=excluded(*(k for k in ALL_KINDS if k != missing))), *YES_SET)
    assert (b["verdict"], b["blocking"]) == ("relative_value", [missing])


def test_arbitrage_needs_every_state_and_path_positive():
    b = basket(run(exclusions=excluded(*ALL_KINDS)), *YES_SET)
    assert b["verdict"] == "arbitrage" and b["floor_net_e6"] > 0
    assert set(b["relies_on"]) == set(ALL_KINDS)


def test_no_subset_survives_fractional_values():
    books = {t: book(ask=6000, bid=5500) for t in TICKERS[:2]}
    b = basket(run(books, exclusions=excluded("no_data", "split", "refund", "non_atomic")), (TICKERS[0], "no"), (TICKERS[1], "no"))
    assert b["verdict"] == "arbitrage" and "off_grid" not in b["relies_on"]


def test_unverified_fee_blocks_certification():
    b = basket(run(fees=replace(FEE, status="scenario", status_reason="syn"), exclusions=excluded(*ALL_KINDS)), *YES_SET)
    assert (b["verdict"], b["blocking"]) == ("relative_value", ["fee_unverified"])


def coarse_steps(first):
    """第一腿可按 0.01 张成交，其余须 10 张一步，因此数量只能是 10 张，第一腿被迫吃到深档。"""
    contracts = [altered(c, count_step_e2=1 if i == 0 else 1000) for i, c in enumerate(WEATHER)]
    books = {t: book(ask=1000, bid=500) for t in TICKERS} | {TICKERS[0]: book(asks=first, bid=500)}
    return contracts, books


@pytest.mark.parametrize("first, precision, blocking", [
    ([(1000, 900), (5000, 100)], 100, ["price_move"]),  # 阶梯 0.64 为正；全部按限价仅本金就要 1.00
    ([(1000, 1000)], 10_000, ["fee_rounding"]),  # 只有一档，没有价可变，翻负只因逐笔舍入
    ([(1000, 900), (5000, 100)], 10_000, ["price_move", "fee_rounding"]),  # 各自都足以翻负
    ([(1000, 900), (3000, 100)], 100, []),
])  # fmt: skip
def test_negative_floor_names_its_cause(first, precision, blocking):
    contracts, books = coarse_steps(first)
    b = basket(run(books, contracts=contracts, precisions_e6=(precision,), exclusions=excluded(*ALL_KINDS)), *YES_SET)
    assert b["count_e2"] == 1000 and b["net_by_state_e6"]["grid"] > 0
    assert (b["blocking"], b["verdict"]) == (blocking, "relative_value" if blocking else "arbitrage")
    margin = b["full_fill_margin_e6"]
    assert min(margin.values()) >= 0 and (margin["price_move"] > 0) == (len(first) > 1)
    assert b["floor_net_e6"] == b["net_by_state_e6"]["grid"] - sum(margin.values())


@pytest.mark.parametrize("ticker", TICKERS)
def test_one_leg_with_a_scheduled_fee_change_is_enough_to_deny_arbitrage(ticker):
    """其余阻断都有虚构依据排除，只有一腿的费率有已公布的终点。"""
    clear, ending = (basket(run(fees={ticker: answered(replace(FEE, effective_to_ns=end))}, exclusions=excluded(*ALL_KINDS)), *YES_SET) for end in (None, NOW + 1))
    assert (clear["verdict"], clear["blocking"]) == ("arbitrage", [])
    assert (ending["verdict"], ending["blocking"]) == ("relative_value", ["fee_change_scheduled"])
    assert ending["floor_net_e6"] == clear["floor_net_e6"] > 0


def test_causes_that_only_together_turn_the_floor_negative_are_both_named():
    """按限价计仍剩一分多，逐笔舍入单独也不足以翻负，合起来为负。"""
    contracts, books = coarse_steps([(1000, 900), (4400, 100)])
    contracts[0] = altered(contracts[0], count_step_e2=100, price_ranges=(PriceRange(0, 10_000, 10),))  # 分币价位使每笔都可能多付近一分
    b = basket(run(books, contracts=contracts, precisions_e6=(10_000,), exclusions=excluded(*ALL_KINDS)), *YES_SET)
    grid, margin = b["net_by_state_e6"]["grid"], b["full_fill_margin_e6"]
    assert grid - margin["price_move"] > 0 and grid - margin["fee_rounding"] > 0 > b["floor_net_e6"]
    assert b["blocking"] == ["price_move", "fee_rounding"]


def test_coarse_account_precision_blocks_certification():
    """非直接会员按 0.01 张逐笔成交时，每笔都可能多付近一分钱。"""
    b = basket(run(precisions_e6=(10_000,), exclusions=excluded(*ALL_KINDS)), *YES_SET)
    assert (b["verdict"], b["blocking"]) == ("relative_value", ["fee_rounding"])


def test_fair_prices_leave_no_edge():
    report = run({t: book(ask=2000) for t in TICKERS})
    assert basket(report, *YES_SET)["verdict"] == "no_edge"
    assert report["counts"].get("arbitrage", 0) == 0


@pytest.mark.parametrize("kind, change", [
    ("no_data", {"terms_sha256": "0" * 64}), ("no_data", {"environment": "prod"}), ("no_data", {"ref": " "}), ("no_data", {"locator": ""}),
    ("no_data", {"claim": "off_grid"}), ("no_data", {"status": "likely"}), ("no_data", {"verified_by": " "}), ("no_data", {"verified_at_ns": None}),
    ("no_data", {"valid_to_ns": NOW - 1}),
    ("off_grid", {"value_step": None}), ("off_grid", {"value_step": "0.1"}), ("off_grid", {"endpoints_verified": False}),
    ("non_atomic", {"mechanism": None}), ("non_atomic", {"mechanism": " "}),
])
def test_evidence_that_does_not_prove_its_claim_is_refused(kind, change):
    with pytest.raises(ValueError):
        run(exclusions=excluded(*ALL_KINDS) | {kind: proof(kind, **change)})


def test_unknown_exclusion_is_refused():
    with pytest.raises(ValueError):
        run(exclusions={"typo": proof("typo")})


def test_one_clause_cannot_prove_several_claims():
    """只证明数值精度的一条引用，不能挪去排除其余四项。"""
    precision = proof("off_grid")
    with pytest.raises(ValueError):
        run(exclusions={k: precision for k in ALL_KINDS})
    with pytest.raises(ValueError):
        run(exclusions={k: proof(k, locator=precision.locator) for k in ALL_KINDS})


@pytest.mark.parametrize("change, reason", [
    ({"valid_from_ns": NOW - 9, "valid_to_ns": NOW}, "expired"),
    ({"valid_from_ns": NOW + 1, "valid_to_ns": NOW + 2}, "not_yet_effective"),
    ({"verified_at_ns": NOW + 1}, "verified_after_decision"),
])
@pytest.mark.parametrize("kind", ALL_KINDS)
def test_evidence_outside_its_time_never_upgrades(kind, change, reason):
    report = run(exclusions=excluded(*ALL_KINDS) | {kind: proof(kind, **change)})
    b = basket(report, *YES_SET)
    assert (b["verdict"], b["blocking"]) == ("relative_value", [kind])
    assert report["exclusions"][kind]["applied"] == reason


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_unverified_evidence_only_yields_a_conditional_scenario(kind):
    assumed = proof(kind, status="assumed", verified_by=None, verified_at_ns=None)
    b = basket(run(exclusions=excluded(*ALL_KINDS) | {kind: assumed}), *YES_SET)
    assert (b["verdict"], b["blocking"], b["assumes"]) == ("relative_value", [kind], [kind])
    assert b["floor_net_e6"] <= 0 < b["conditional_floor_net_e6"]


def test_synthetic_results_are_marked_hypothetical():
    report = run(exclusions=excluded(*ALL_KINDS))
    assert report["hypothetical"] is True and basket(report, *YES_SET)["hypothetical"] is True


# 费率与证据留痕


def test_same_version_number_with_other_content_is_refused_and_leaves_a_trace():
    """版本号不变，内容换成零费率。"""
    report = run(fees=replace(FEE, taker_coefficient="0"))
    assert report["unusable"] == {t: "fee_content_mismatch" for t in TICKERS}
    assert report["baskets"] == [] and any(s["shape"] == "yes_set" and s["unusable"] == TICKERS for s in report["skipped"])


@pytest.mark.parametrize("field, value", [("multiplier", "0"), ("maker_coefficient", "0"), ("evidence_url", "synthetic:other"), ("scope_ticker", "SYN"), ("rounding_rule", "x")])
def test_every_content_field_is_covered_by_the_version_number(field, value):
    assert set(run(fees=replace(FEE, **{field: value}))["unusable"].values()) == {"fee_content_mismatch"}


@pytest.mark.parametrize("fee, reason", [
    (answered(FEE, available_at_ns=NOW + 1), "fee_not_yet_available"),  # 公告晚于决策
    (answered(FEE, available_at_ns=None), "fee_not_yet_available"),
    (answered(FEE, evidence_id=" "), "fee_no_evidence"),
    (Answer(None, "conflict", "syn-page", NOW, "V1"), "fee_conflict"),
    (None, "no_fee"),
    (answered(refee(scope_ticker="SYNOTHER")), "fee_scope_mismatch"),
    (answered(refee(scope="event", scope_ticker="SYN-OTHER")), "fee_scope_mismatch"),
    (answered(replace(FEE, effective_to_ns=NOW)), "fee_not_in_effect"),
    (answered(replace(FEE, effective_from_ns=NOW + 1)), "fee_not_in_effect"),
    (answered(refee(fee_type="flat")), "fee_unsupported"),
    (answered(refee(rounding_rule="other")), "fee_unsupported"),
    (answered(refee(multiplier="20")), "fee_unsupported"),
    (answered(refee(multiplier="NaN")), "fee_unsupported"),
    (answered(refee(taker_coefficient="x")), "fee_unsupported"),
    (answered(refee(multiplier="-1")), "fee_unsupported"),
    *((answered(refee(taker_coefficient=x, multiplier="1")), "fee_unsupported") for x in ODD_DECIMALS),  # 摘要相符不证明格式合法
    (answered(replace(FEE, account_precision_e6=10_000)), "fee_precision_mismatch"),
])
def test_unusable_fee_removes_only_its_own_baskets(fee, reason):
    report = run(fees={TICKERS[0]: fee}, exclusions=excluded(*ALL_KINDS))
    assert report["unusable"] == {TICKERS[0]: reason} and report["baskets"]
    assert all(x["ticker"] != TICKERS[0] for b in report["baskets"] for x in b["legs"])


@pytest.mark.parametrize("precision", [3, 28, 100])
def test_scan_uses_the_exact_rate_whatever_the_ambient_precision(precision):
    a, b = "0.000999999999", "999.999999999999"
    fee = refee(taker_coefficient=a, multiplier=b)
    with localcontext(prec=precision):
        report = run(fees=fee, contracts=every(fee_version_id=fee.fee_version_id))
    rates = {Fraction(x["taker_rate"]) for y in report["baskets"] for x in y["legs"]}
    assert not report["unusable"] and rates == {Fraction(a) * Fraction(b)}


@pytest.mark.parametrize("text", ["7e-2", "0.0_7"])
def test_odd_fee_text_bound_by_matching_digests_is_still_never_priced(text):
    fee = refee(taker_coefficient=text, multiplier="1")
    report = run(fees=fee, contracts=every(fee_version_id=fee.fee_version_id), exclusions=excluded(*ALL_KINDS))
    assert set(report["unusable"].values()) == {"fee_unsupported"} and not report["baskets"]


def test_event_override_is_charged_but_cannot_certify_until_the_definition_catches_up():
    """合约定义里的版本号只供追溯，计费按当时查到的费率；两者不同则不认证。"""
    free = refee(scope="event", scope_ticker="SYN-HIGH", multiplier="0")
    b = basket(run(fees=free, exclusions=excluded(*ALL_KINDS)), *YES_SET)
    assert b["fee_e6"] == 0 and (b["verdict"], b["blocking"]) == ("relative_value", ["fee_version_changed"])
    settled = basket(run(fees=free, contracts=every(fee_version_id=free.fee_version_id), exclusions=excluded(*ALL_KINDS)), *YES_SET)
    assert settled["verdict"] == "arbitrage"


@pytest.mark.parametrize("url", ["", " ", "\t\n"])
def test_fee_without_evidence_cannot_certify(url):
    fee = refee(evidence_url=url)
    b = basket(run(fees=fee, contracts=every(fee_version_id=fee.fee_version_id), exclusions=excluded(*ALL_KINDS)), *YES_SET)
    assert b["blocking"] == ["fee_unverified"]


def test_every_leg_keeps_its_book_and_fee_evidence():
    books = {TICKERS[0]: replace(book(), evidence_id="syn-book-0")}
    leg = basket(run(books), *YES_SET)["legs"][0]
    assert leg == {"ticker": TICKERS[0], "side": "yes", "book_evidence_id": "syn-book-0", "book_available_at_ns": NOW,
                   "definition_sha256": WEATHER[0].definition.definition_sha256, "definition_evidence_id": "syn-page", "definition_available_at_ns": NOW,
                   "fee_version_id": FEE.fee_version_id, "definition_fee_version_id": FEE.fee_version_id, "taker_rate": "0.07", "fee_status": "verified",
                   "fee_status_reason": None, "fee_source": "synthetic:fee-schedule", "fee_evidence_id": "syn-page", "fee_available_at_ns": NOW, "fee_effective_to_ns": None}  # fmt: skip


@pytest.mark.parametrize("ref", ["", " ", "\t\n", None])
def test_book_without_evidence_is_unusable(ref):
    assert run({TICKERS[0]: replace(book(), evidence_id=ref)})["unusable"] == {TICKERS[0]: "no_evidence"}


# 数量步长


def in_hundreds(books):
    return basket(run(books, contracts=every(count_step_e2=100)), *YES_SET)


def test_halved_exit_depth_is_rounded_down_level_by_level():
    """两档各 1 张，减半后每档不足一步，不能凑成一张。"""
    leg = in_hundreds({TICKERS[0]: book(bids=[(1000, 100), (900, 100)])})["paths"]["single_leg"][0]
    assert leg["exit_e6"]["stressed"] is None and leg["exit_e6"]["visible"] > leg["hold_worst_e6"]


def test_halved_exit_keeps_whole_steps_of_each_level():
    leg = in_hundreds({TICKERS[0]: book(bids=[(1000, 300), (900, 500)])})["paths"]["single_leg"][0]
    fills = [(900, 100), (800, 200)]
    got = sum(p * n for p, n in fills) - order_fee(fills, RATES, 100, sell=True)
    assert leg["exit_e6"]["stressed"] - leg["hold_worst_e6"] == got


def test_visible_depth_below_one_step_is_not_pooled():
    split = in_hundreds({TICKERS[0]: book(asks=[(1500, 150), (1600, 150)], bids=[(1000, 50), (900, 50)])})
    assert split["count_e2"] == 200
    assert split["gross_e6"] == 1500 * 100 + 1600 * 100 + 5 * 1500 * 200
    assert split["paths"]["single_leg"][0]["exit_e6"]["visible"] is None


# 价格网格


GRID = (PriceRange(0, 1000, 10), PriceRange(1000, 9000, 100), PriceRange(9000, 10_000, 10))


@pytest.mark.parametrize("price, down, up", [(1000, 990, 1100), (9000, 8900, 9010), (500, 490, 510), (5000, 4900, 5100), (10, None, 20), (9990, 9980, None)])
def test_worse_tick_follows_direction_across_grid_segments(price, down, up):
    assert (next_price(GRID, price, up=False), next_price(GRID, price, up=True)) == (down, up)


def test_stressed_exit_crosses_the_shared_endpoint_on_both_sides():
    """YES 买一 0.10 降到 0.099；NO 撤出要按 YES 0.10 的卖盘买回，恶化后为 0.11。"""
    contracts = every(price_ranges=GRID)
    yes = basket(run({TICKERS[0]: book(ask=1100, bid=1000)}, contracts=contracts), *YES_SET)["paths"]["single_leg"][0]
    paid = 1_100_000 + order_fee([(1100, 1000)], RATES, 100)
    got = 990 * 500 - order_fee([(990, 500)], RATES, 100, sell=True)
    assert yes["exit_e6"]["stressed"] == got - paid  # 剩余一半按最差结算为零

    books = {TICKERS[0]: book(ask=1000, bid=990), TICKERS[1]: book(ask=9990, bid=9980)}
    no = basket(run(books, contracts=contracts), (TICKERS[0], "no"), (TICKERS[1], "no"))["paths"]["single_leg"]
    paid = 9010 * 1000 + order_fee([(9010, 1000)], RATES, 100)
    got = 8900 * 500 - order_fee([(8900, 500)], RATES, 100, sell=True)
    assert no[0]["exit_e6"]["stressed"] == got - paid
    assert no[1]["exit_e6"]["stressed"] is None  # 恶化后到 1 美元，越界不计可撤量


# 部分成交与撤退


def test_partial_fill_losses_and_exit_cost_by_hand():
    """只成交第一腿：付 1.5 与费 0.0893；按买一 0.10 撤出收回 1.0，费 0.063。"""
    b = basket(run(), *YES_SET)
    single = b["paths"]["single_leg"][0]
    assert single["ticker"] == TICKERS[0]
    assert single["hold_worst_e6"] == -1_589_300
    assert single["exit_e6"]["visible"] == 1_000_000 - 63_000 - 1_589_300
    assert single["exit_e6"]["none"] is None


def test_worst_path_deepens_as_exits_worsen():
    worst = {k: v["worst_net_e6"] for k, v in basket(run(), *YES_SET)["paths"]["scenarios"].items()}
    assert worst["none"] <= worst["stressed"] <= worst["visible"] < 0


def test_path_enumeration_counts_every_combination():
    paths = basket(run(), *YES_SET)["paths"]["scenarios"]["visible"]
    assert paths["enumerated"] == 3**6 - 1 and 0 < paths["losing"] < paths["enumerated"]


# 与独立的逐笔暴力计算对照


def random_case(rng):
    books = {}
    for t in TICKERS:
        bid = rng.randrange(500, 1800, 100)
        books[t] = book(bids=[(bid, rng.randint(1, 9)), (bid - 100, rng.randint(1, 9))],
                        asks=[(bid + 100, rng.randint(1, 9)), (bid + 300, rng.randint(1, 9))])
    return books


def ladder(answer, side):
    return list(answer.value.asks) if side == "yes" else [(10_000 - p, n) for p, n in answer.value.bids]


def split_cost(rng, levels, count):
    """把 count 随机拆成多笔，返回实际现金支出。"""
    fills = []
    for price, available in levels:
        left = min(available, count)
        count -= left
        while left:
            part = rng.randint(1, left)
            fills.append((price, part))
            left -= part
    return sum(p * c for p, c in fills) + order_fee(fills, RATES, 100)


def test_floors_hold_for_random_outcomes_fills_and_splits():
    rng = random.Random(11)
    for exclude in (excluded(*ALL_KINDS), excluded("no_data", "split", "refund")):
        for _ in range(4):
            books = random_case(rng)
            for b in run(books, exclusions=exclude)["baskets"]:
                legs = [(x["ticker"], x["side"], ladder(books[x["ticker"]], x["side"])) for x in b["legs"]]
                for _ in range(8):
                    # 47.5 是空隙；排除后只取整数
                    value = Fraction(rng.randint(38, 53)) if "off_grid" in exclude else Fraction(rng.randint(76, 106), 2)
                    full = "non_atomic" in exclude
                    net = 0
                    for ticker, side, levels in legs:
                        d = next(c.definition for c in WEATHER if c.definition.ticker == ticker)
                        low, high = (Fraction(x) if x else None for x in (d.floor_strike, d.cap_strike))
                        hit = value < high if low is None else value > low if high is None else low <= value <= high
                        n = b["count_e2"] if full else rng.randint(0, b["count_e2"])
                        net += n * 10_000 * (hit == (side == "yes")) - split_cost(rng, levels, n)
                    assert net >= b["floor_net_e6"]


def test_chosen_size_is_best_among_all_sizes():
    rng = random.Random(5)
    for _ in range(3):
        books = {t: book(asks=[(1400, rng.randint(1, 9)), (1500, rng.randint(1, 9)), (1700, 30)]) for t in TICKERS}
        b = basket(run(books), *YES_SET)
        depth = min(sum(n for _, n in books[t].value.asks) for t in TICKERS)

        def net(n):
            return n * 10_000 - sum(buy_cost(take(list(books[t].value.asks), n), RATES, (100,), 1).level for t in TICKERS)

        assert b["net_by_state_e6"]["grid"] >= max(map(net, range(1, depth + 1))) - 6 * 100  # 每腿至多一个精度单位


def test_nested_thresholds_pair_low_yes_with_high_no():
    top = next(c for c in WEATHER if c.comparison == "greater")
    pair = [altered(top, ticker="SYN-HIGH-T45", floor_strike="45"), top]
    report = run({"SYN-HIGH-T45": book(ask=5000, bid=4500), top.definition.ticker: book(ask=6500, bid=6000)}, contracts=pair)
    assert report["event"]["exclusive"] is False
    b = basket(report, ("SYN-HIGH-T45", "yes"), (top.definition.ticker, "no"))
    assert (b["shape"], b["verdict"]) == ("mixed", "relative_value")
    assert b["net_by_state_e6"]["grid"] > 0 and "off_grid" not in b["net_by_state_e6"]


def test_nothing_filled_costs_nothing():
    assert buy_cost([], RATES, (100, 10_000), 1).upper == 0


# 不可用的输入


@pytest.mark.parametrize("answer, reason", [
    (Answer(None, "invalid_book", "x", NOW, "V1"), "invalid_book"),
    (book(at=NOW + 1), "not_yet_available"),
    (book(bid=1600), "crossed_book"),
    (book(ask=1550), "off_price_grid"),
    (book(asks=[(1600, 10), (1500, 10)]), "malformed_book"),
    (book(asks=[(1500, 0)]), "malformed_book"),
])
def test_unusable_book_removes_only_its_own_baskets(answer, reason):
    report = run({TICKERS[1]: answer})
    assert report["unusable"] == {TICKERS[1]: reason}
    assert report["baskets"] and all(x["ticker"] != TICKERS[1] for b in report["baskets"] for x in b["legs"])
    assert report["event"]["complete_on_grid"] is True
    assert {"legs": [{"ticker": t, "side": "yes"} for t in TICKERS], "shape": "yes_set", "unusable": [TICKERS[1]]} in report["skipped"]


def test_empty_side_is_a_valid_book_without_depth():
    report = run({TICKERS[1]: book(asks=[])})
    assert report["unusable"] == {} and any(s["shape"] == "yes_set" and s["no_depth"] == [TICKERS[1]] for s in report["skipped"])


def test_missing_book_is_reported():
    assert run({TICKERS[0]: None})["unusable"] == {TICKERS[0]: "no_book"}


@pytest.mark.parametrize("change, reason", [
    ({"strike_status": "pending", "cap_strike": None}, "strike_pending"),
    ({"market_type": "scalar"}, "not_binary"),
    ({"payout_model": "scalar"}, "malformed"),
    ({"count_step_e2": 0}, "bad_grid"),
    ({"price_ranges": (PriceRange(0, 10_000, 0),)}, "bad_grid"),
    ({"strike_type": "less_or_equal"}, "comparison_mismatch"),
    ({"floor_strike": "40"}, "bad_strikes"),
    ({"close_time_ns": NOW}, "not_open"),
])
def test_unusable_contract(change, reason):
    assert run(contracts=changed(0, **change))["unusable"] == {TICKERS[0]: reason}


def test_definition_altered_after_the_fact_is_unusable():
    forged = replace(WEATHER[0], definition=replace(WEATHER[0].definition, cap_strike="43"))
    assert run(contracts=[forged, *WEATHER[1:]])["unusable"] == {TICKERS[0]: "definition_content_mismatch"}


@pytest.mark.parametrize("answer, reason", [
    (Answer(None, "needs_mapping", "x", NOW, "V1"), "needs_mapping"),
    (answered(WEATHER[0], available_at_ns=NOW + 1), "not_yet_available"),
    (answered(WEATHER[0], evidence_id=""), "no_evidence"),
    (None, "no_contract"),
])
def test_unusable_contract_answer(answer, reason):
    contracts = {c.definition.ticker: answered(c) for c in WEATHER} | {TICKERS[0]: answer}
    report = scan(contracts, {t: book() for t in TICKERS}, {t: answered(FEE) for t in TICKERS}, decision_ns=NOW, precisions_e6=(100,))
    assert report["unusable"] == {TICKERS[0]: reason} and report["event"]["complete_on_grid"] is False and report["baskets"]


# 时刻、可见等级与内容类型

NAN, INF = float("nan"), float("inf")
BAD_TIMES = [(NAN, "invalid_time"), (INF, "invalid_time"), (-INF, "invalid_time"), (True, "invalid_time"), (float(NOW), "invalid_time"), (NOW + 1, "not_yet_available")]
BAD_ANSWERS = [({"available_at_ns": t}, why) for t, why in BAD_TIMES] + [({"tier": t}, "unproven_tier") for t in ("V3", None, "", "v1")]
BAD_BOOKS = [({"changed_at_ns": NOW + 1, "proved_at_ns": NOW + 1}, "future_book"), ({"proved_at_ns": NOW + 1}, "future_book"),
             ({"changed_at_ns": NOW - 1, "proved_at_ns": NOW - 2}, "inconsistent_book_times")] + [
    ({name: bad}, "malformed") for name in ("changed_at_ns", "proved_at_ns", "event_time_ns") for bad in (NAN, INF, True)
] + [({"asks": ((NAN, 1000),)}, "malformed"), ({"asks": ((1500, True),)}, "malformed"), ({"bids": [(1000, 1000)]}, "malformed")]  # fmt: skip
BAD_FEES = [({"effective_from_ns": NAN}, "fee_malformed"), ({"effective_to_ns": NAN}, "fee_malformed"), ({"effective_to_ns": INF}, "fee_malformed"),
            ({"account_precision_e6": True}, "fee_malformed"), ({"status": "certain"}, "fee_malformed"), ({"evidence_url": None}, "fee_malformed")]  # fmt: skip


def without_first(kind, answer):
    """只换掉第一腿的某一类答案，其余全部可用且给足排除依据。"""
    given = {
        "contracts": {c.definition.ticker: answered(c) for c in WEATHER},
        "books": {t: book() for t in TICKERS},
        "fees": {t: answered(FEE) for t in TICKERS},
    }
    if answer is not None:
        given[kind][TICKERS[0]] = answer
    return _scan(**given, decision_ns=NOW, query=QUERY, precisions_e6=(100,), exclusions=excluded(*ALL_KINDS))


def first_answer(kind):
    return {"contracts": answered(WEATHER[0]), "books": book(), "fees": answered(FEE)}[kind]


@cache
def untouched():
    return without_first(None, None)


def assert_only_first_leg_dropped(report, reason):
    keep = [b for b in untouched()["baskets"] if all(x["ticker"] != TICKERS[0] for x in b["legs"])]
    assert report["unusable"] == {TICKERS[0]: reason}
    assert keep and report["baskets"] == keep


@pytest.mark.parametrize("change, reason", BAD_ANSWERS)
@pytest.mark.parametrize("kind", ["contracts", "books", "fees"])
def test_untrusted_answer_removes_only_its_own_baskets(kind, change, reason):
    report = without_first(kind, replace(first_answer(kind), **change))
    assert_only_first_leg_dropped(report, f"fee_{reason}" if kind == "fees" else reason)


@pytest.mark.parametrize("change, reason", BAD_BOOKS)
def test_book_contents_must_agree_with_the_answer(change, reason):
    a = book()
    assert_only_first_leg_dropped(without_first("books", replace(a, value=replace(a.value, **change))), reason)


def test_book_changed_after_it_was_available_is_inconsistent():
    a = book()
    assert_only_first_leg_dropped(without_first("books", replace(a, available_at_ns=NOW - 1)), "inconsistent_book_times")


@pytest.mark.parametrize("change, reason", BAD_FEES)
def test_fee_contents_are_type_checked(change, reason):
    assert_only_first_leg_dropped(without_first("fees", answered(replace(FEE, **change))), reason)


@pytest.mark.parametrize("field", ["open_time_ns", "close_time_ns", "latest_expiration_time_ns"])
@pytest.mark.parametrize("bad", [NAN, INF, True])
def test_definition_times_are_type_checked(field, bad):
    broken = replace(WEATHER[0], definition=replace(WEATHER[0].definition, **{field: bad}))
    assert_only_first_leg_dropped(without_first("contracts", answered(broken)), "malformed")


@pytest.mark.parametrize("kind", ["contracts", "books", "fees"])
def test_answer_holding_something_else_is_malformed(kind):
    reason = "fee_malformed" if kind == "fees" else "malformed"
    assert_only_first_leg_dropped(without_first(kind, answered("text")), reason)
    assert_only_first_leg_dropped(without_first(kind, "text"), reason)


@pytest.mark.parametrize("tier", ["V1", "V2"])
@pytest.mark.parametrize("kind", ["contracts", "books", "fees"])
def test_answer_visible_at_the_decision_instant_is_accepted(kind, tier):
    report = without_first(kind, replace(first_answer(kind), tier=tier))
    assert report["unusable"] == {} and basket(report, *YES_SET)["verdict"] == "arbitrage"


def test_quiet_book_proved_after_its_last_change_is_accepted():
    a = book(at=NOW - 10)
    assert without_first("books", replace(a, value=replace(a.value, proved_at_ns=NOW)))["unusable"] == {}


@pytest.mark.parametrize("bad", [NAN, INF, -INF, True, float(NOW), None, str(NOW)])
def test_invalid_decision_time_is_refused(bad):
    with pytest.raises(ValueError):
        run(decision_ns=bad)


@pytest.mark.parametrize("kw", [{"precisions_e6": (True,)}, {"precisions_e6": (NAN,)}, {"precisions_e6": (0,)}, {"value_step": NAN}, {"value_step": Fraction(0)}])
def test_invalid_settings_are_refused(kw):
    with pytest.raises(ValueError):
        run(**kw)


@pytest.mark.parametrize("field", ["valid_from_ns", "valid_to_ns", "verified_at_ns"])
@pytest.mark.parametrize("bad", [NAN, INF, True])
def test_exclusion_times_are_type_checked(field, bad):
    with pytest.raises(ValueError):
        proof("no_data", **{field: bad})


def test_no_usable_contract_still_reports_why():
    report = scan({t: Answer(None, "needs_mapping", "x", NOW, "V1") for t in TICKERS}, {}, {}, decision_ns=NOW)
    assert report["unusable"] == dict.fromkeys(sorted(TICKERS), "needs_mapping") and report["baskets"] == []


def test_answer_for_another_market_is_refused():
    with pytest.raises(ValueError):
        scan({TICKERS[0]: answered(WEATHER[1])}, {}, {}, decision_ns=NOW)


@pytest.mark.parametrize("change", [{"event_ticker": "SYN-OTHER"}, {"terms_sha256": "0" * 64}, {"strike_unit": "degC"}, {"exchange_index": 2},
                                    {"environment": "paper"}, {"market_day": "2030-01-02"}, {"rule": replace(WEATHER[0].rule, station="OTHER")}])
def test_contracts_from_different_rules_are_refused(change):
    with pytest.raises(ValueError):
        run(contracts=changed(0, **change))


def test_timing_reports_close_skew_and_longest_lock():
    timing = run(contracts=changed(0, close_time_ns=utc_ns("2030-01-02T03:59:00Z")))["timing"]
    assert timing["close_skew_seconds"] == 3600
    assert timing["max_lock_seconds"] == (utc_ns("2030-01-08T15:00:00Z") - NOW) // 10**9 + 300


def test_same_input_same_report_and_input_order_does_not_matter():
    assert run() == run(contracts=WEATHER[::-1])


def command_line(path):
    return subprocess.run([sys.executable, "-m", "kqr.structure", str(path)], capture_output=True, text=True, env={"PYTHONPATH": str(ROOT / "src")})


def test_command_line_reproduces_the_synthetic_example():
    done = command_line(EX / "structure_scan.synthetic.json")
    report = json.loads(done.stdout)
    assert done.returncode == 0 and report["unusable"] == {}
    assert report["counts"].get("arbitrage", 0) == 0 and report["counts"]["relative_value"] > 0


def test_command_line_refuses_real_data_environment(tmp_path):
    (tmp_path / "x.json").write_text(json.dumps(EXAMPLE | {"environment": "prod"}))
    done = command_line(tmp_path / "x.json")
    assert done.returncode != 0 and "synthetic" in done.stderr


def test_scanner_has_no_path_to_orders_or_network():
    for f in (ROOT / "src/kqr/structure").glob("*.py"):
        text = f.read_text()
        assert not any(w in text for w in ("kqr.ingest", "Intent", "OrderRequest", "urllib", "http.client", "websockets")), f


# 查询口径与龄期


def test_direct_input_is_diagnostic_even_with_every_exclusion():
    """与认证路径完全相同的答案，直接传入也不得认证；对外入口没有可以自称口径的参数。"""
    given = {"contracts": {t: answered(c) for t, c in zip(TICKERS, WEATHER)}, "books": {t: book() for t in TICKERS}, "fees": {t: answered(FEE) for t in TICKERS}}
    options = {"decision_ns": NOW, "precisions_e6": (100,), "exclusions": excluded(*ALL_KINDS)}
    assert basket(_scan(**given, **options, query=QUERY), *YES_SET)["verdict"] == "arbitrage"
    direct = scan(**given, **options)
    assert direct["query"] is None and "arbitrage" not in direct["counts"]
    assert basket(direct, *YES_SET)["blocking"] == ["query_unspecified"]
    with pytest.raises(TypeError):
        scan(**given, **options, query=QUERY)


@pytest.mark.parametrize("kind, answer, reason", [
    ("contracts", answered(WEATHER[0], age_from_ns=NOW - 6), "stale"),
    ("contracts", answered(WEATHER[0], age_from_ns=None), "no_age_evidence"),
    ("contracts", answered(WEATHER[0], age_from_ns=float("nan")), "no_age_evidence"),
    ("contracts", answered(WEATHER[0], age_from_ns=NOW + 1), "no_age_evidence"),
    ("books", book(at=NOW - 6), "stale"),
])  # fmt: skip
def test_scan_checks_age_on_its_own(kind, answer, reason):
    given = {"contracts": {t: answered(c, age_from_ns=NOW - 5) for t, c in zip(TICKERS, WEATHER)}, "books": {t: book(at=NOW - 5) for t in TICKERS}, "fees": {t: answered(FEE) for t in TICKERS}}
    options = {"decision_ns": NOW, "query": replace(QUERY, max_contract_age_ns=5, max_book_age_ns=5)}
    assert _scan(**given, **options)["unusable"] == {}
    given[kind][TICKERS[0]] = answer
    assert _scan(**given, **options)["unusable"] == {TICKERS[0]: reason}


def test_contracts_of_another_environment_do_not_match_the_query():
    with pytest.raises(ValueError, match="环境"):
        run(query=replace(QUERY, environment="production"))
