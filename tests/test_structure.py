"""结构定价扫描。盘口全部为合成数据，不代表真实行情。"""

import json
import random
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from kqr.core.canonical import utc_ns
from kqr.structure.costs import buy_cost, fee_bound, fill_fees, take
from kqr.structure.local import Answer, Book, FeeTerms
from kqr.structure.scan import scan
from kqr.structure.states import Evidence, state_matrix

ROOT = Path(__file__).parents[1]
EX = ROOT / "research/examples"
NOW = utc_ns("2030-01-01T12:00:00Z")
FEE = FeeTerms("synthetic-quadratic-1", "0.07", 0, None, "verified")
WEATHER = [c for c in json.loads((EX / "contract_versions.synthetic.json").read_text()) if c["event_ticker"] == "SYN-HIGH"]
TEMPLATES = json.loads((EX / "rule_templates.synthetic.json").read_text())
TICKERS = [c["ticker"] for c in WEATHER]
TERMS = WEATHER[0]["terms_sha256"]
ALL_KINDS = ("off_grid", "no_data", "split", "refund", "non_atomic")


def book(ask=1500, bid=1000, count=1000, at=NOW, bids=None, asks=None):
    value = Book(tuple(bids if bids is not None else [(bid, count)]), tuple(asks if asks is not None else [(ask, count)]))
    return Answer(value, None, "syn-book", at)


def excluded(*kinds, terms=TERMS, environment="synthetic"):
    return {k: Evidence(environment, terms, f"synthetic:{k}") for k in kinds}


def run(books=None, contracts=WEATHER, **kw):
    books = {t: book() for t in TICKERS} | (books or {})
    args = {"templates": TEMPLATES, "fees": {FEE.fee_version_id: FEE}, "decision_ns": NOW, "precisions_e6": (100,)} | kw
    return scan(contracts, books, **args)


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
        c = {"strike_type": kind, "floor_strike_raw": floor, "cap_strike_raw": cap}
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
    wide = WEATHER[2] | {"cap_strike_raw": "46"}
    report = run(contracts=WEATHER[:2] + [wide] + WEATHER[3:])
    assert report["event"]["exclusive"] is False
    assert not any(b["legs"] == [{"ticker": wide["ticker"], "side": "no"}, {"ticker": TICKERS[3], "side": "no"}] for b in report["baskets"])


# 费用与深度


def test_fee_stand_in_matches_published_cases():
    for case in json.loads((EX / "fees.synthetic.json").read_text())["cases"]:
        rate = str(Fraction(case["coefficient"]) * Fraction(case["multiplier"]))
        fees = fill_fees([(f["price_e4"], f["count_e2"]) for f in case["fills"]], rate, case["precision_e6"])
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
        assert fill_fees(fills, "0.07", precision, sell=sell) <= fee_bound(levels, "0.07", precision, step_e2=1)


def test_depth_is_walked_level_by_level():
    levels = [(5400, 200), (5600, 300)]
    assert take(levels, 400) == [(5400, 200), (5600, 200)]
    assert take(levels, 501) is None
    assert buy_cost(take(levels, 200), "0.07", (100,), 1).level == 1_114_800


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
    fee = FeeTerms(FEE.fee_version_id, "0.07", 0, None, "scenario")
    b = basket(run(fees={fee.fee_version_id: fee}, exclusions=excluded(*ALL_KINDS)), *YES_SET)
    assert (b["verdict"], b["blocking"]) == ("relative_value", ["fee_unverified"])


def test_coarse_account_precision_blocks_certification():
    """非直接会员按 0.01 张逐笔成交时，每笔都可能多付近一分钱。"""
    b = basket(run(precisions_e6=(10_000,), exclusions=excluded(*ALL_KINDS)), *YES_SET)
    assert (b["verdict"], b["blocking"]) == ("relative_value", ["fee_rounding"])


def test_fair_prices_leave_no_edge():
    report = run({t: book(ask=2000) for t in TICKERS})
    assert basket(report, *YES_SET)["verdict"] == "no_edge"
    assert report["counts"].get("arbitrage", 0) == 0


@pytest.mark.parametrize("bad", [excluded("no_data", terms="0" * 64), excluded("no_data", environment="prod"), excluded("typo"),
                                 {"no_data": Evidence("synthetic", TERMS, "")}])
def test_evidence_must_match_the_terms(bad):
    with pytest.raises(ValueError):
        run(exclusions=bad)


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
    return sum(p * c for p, c in fills) + fill_fees(fills, "0.07", 100)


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
                        c = next(c for c in WEATHER if c["ticker"] == ticker)
                        low, high = (Fraction(c[k]) if c[k] else None for k in ("floor_strike_raw", "cap_strike_raw"))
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
            return n * 10_000 - sum(buy_cost(take(list(books[t].value.asks), n), "0.07", (100,), 1).level for t in TICKERS)

        assert b["net_by_state_e6"]["grid"] >= max(map(net, range(1, depth + 1))) - 6 * 100  # 每腿至多一个精度单位


def test_nested_thresholds_pair_low_yes_with_high_no():
    top = next(c for c in WEATHER if c["strike_type"] == "greater")
    pair = [top | {"ticker": "SYN-HIGH-T45", "floor_strike_raw": "45"}, top]
    report = run({"SYN-HIGH-T45": book(ask=5000, bid=4500), top["ticker"]: book(ask=6500, bid=6000)}, contracts=pair)
    assert report["event"]["exclusive"] is False
    b = basket(report, ("SYN-HIGH-T45", "yes"), (top["ticker"], "no"))
    assert (b["shape"], b["verdict"]) == ("mixed", "relative_value")
    assert b["net_by_state_e6"]["grid"] > 0 and "off_grid" not in b["net_by_state_e6"]


def test_nothing_filled_costs_nothing():
    assert buy_cost([], "0.07", (100, 10_000), 1).upper == 0


# 不可用的输入


@pytest.mark.parametrize("answer, reason", [
    (Answer(None, "invalid_book", "x", NOW), "invalid_book"),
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
    books = {t: book() for t in TICKERS[1:]}
    report = scan(WEATHER, books, templates=TEMPLATES, fees={FEE.fee_version_id: FEE}, decision_ns=NOW, precisions_e6=(100,))
    assert report["unusable"] == {TICKERS[0]: "no_book"}


def changed(i, **kw):
    return [c | kw if j == i else c for j, c in enumerate(WEATHER)]


@pytest.mark.parametrize("contracts, reason", [
    (changed(0, strike_status="pending", cap_strike_raw=None), "strike_pending"),
    (changed(0, market_type="scalar"), "not_binary"),
    (changed(0, template_fingerprint="9bb4e2e4cbc2ad95d064c787c0599916e828a949e696692936a49056c655b8d9"), "needs_mapping"),
    (changed(0, template_fingerprint="0" * 64), "needs_mapping"),
    (changed(0, strike_type="less_or_equal"), "comparison_mismatch"),
    (changed(0, close_time="2030-01-01T12:00:00Z"), "not_open"),
    (changed(0, fee_version_id="other"), "no_fee"),
])
def test_unusable_contract(contracts, reason):
    assert run(contracts=contracts)["unusable"] == {TICKERS[0]: reason}


@pytest.mark.parametrize("field, value", [("event_ticker", "SYN-OTHER"), ("terms_sha256", "0" * 64), ("strike_unit", "degC"),
                                          ("exchange_index", 2), ("environment", "paper"), ("ticker", TICKERS[1])])
def test_contracts_from_different_rules_are_refused(field, value):
    with pytest.raises(ValueError):
        run(contracts=changed(0, **{field: value}))


def test_templates_must_share_source_station_and_window():
    templates = [t | {"station_or_index": "OTHER"} if t["comparison"] == "less" else t for t in TEMPLATES]
    with pytest.raises(ValueError):
        run(templates=templates)


def test_timing_reports_close_skew_and_longest_lock():
    timing = run(contracts=changed(0, close_time="2030-01-02T03:59:00Z"))["timing"]
    assert timing["close_skew_seconds"] == 3600
    assert timing["max_lock_seconds"] == (utc_ns("2030-01-08T15:00:00Z") - NOW) // 10**9 + 300


def test_same_input_same_report_and_input_order_does_not_matter():
    assert run() == run(contracts=WEATHER[::-1])


def test_command_line_reproduces_the_synthetic_example():
    cmd = [sys.executable, "-m", "kqr.structure", str(EX / "structure_books.synthetic.json"),
           "--contracts", str(EX / "contract_versions.synthetic.json"), "--templates", str(EX / "rule_templates.synthetic.json")]
    out = subprocess.run(cmd, capture_output=True, text=True, env={"PYTHONPATH": str(ROOT / "src")}, check=True).stdout
    report = json.loads(out)
    assert report["counts"].get("arbitrage", 0) == 0 and report["counts"]["relative_value"] > 0


def test_command_line_refuses_real_data_environment(tmp_path):
    doc = json.loads((EX / "structure_books.synthetic.json").read_text()) | {"environment": "prod"}
    (tmp_path / "x.json").write_text(json.dumps(doc))
    cmd = [sys.executable, "-m", "kqr.structure", str(tmp_path / "x.json"),
           "--contracts", str(EX / "contract_versions.synthetic.json"), "--templates", str(EX / "rule_templates.synthetic.json")]
    assert subprocess.run(cmd, capture_output=True, env={"PYTHONPATH": str(ROOT / "src")}).returncode != 0


def test_scanner_has_no_path_to_orders_or_network():
    for f in (ROOT / "src/kqr/structure").glob("*.py"):
        text = f.read_text()
        assert not any(w in text for w in ("kqr.ingest", "Intent", "OrderRequest", "urllib", "http.client", "websockets")), f
