import copy
import json
import re
from html.parser import HTMLParser

import pytest

from kqr.core.canonical import digest
from kqr.report import alerts, demo
from kqr.report.__main__ import main, render
from kqr.report.attribution import attribute, net_fee
from kqr.report.html import Book, hours, scaled, usd
from kqr.report.inputs import InputRejected, check_quality, check_section

S, T0, M = demo.S, demo.T0, "SYN-X"


def desk(cash=100_000_000):
    d = demo.Desk()
    d.deposit(0, cash)
    return d


def dollars(result, *names):
    return [usd(result["total"]["items_half"][n]) for n in names]


def failed(result):
    return [c["name"] for c in result["checks"] if c["status"] == "fail"]


def resealed(build):
    build["quality"]["report_sha256"] = digest({k: v for k, v in build["quality"].items() if k != "report_sha256"})
    build["build_sha256"] = digest({k: v for k, v in build.items() if k != "build_sha256"})
    return build


# ---- 归因：逐笔手算 ----


def test_settlement_costs_are_measured_from_the_mid_and_counted_once():
    d = desk()
    # 决策 0.52/0.53，到达 0.53/0.54，吃 2 张 0.54、1 张 0.55，到期 1 美元
    d.order("O", M, "yes", 300, 5500, 10, (5200, 5300), (5300, 5400))
    d.fill("F1", "O", 200, 5400)
    d.fill("F2", "O", 100, 5500)
    d.settle(M, 100, 10_000)
    r = attribute(d.section())
    # 3 × (1 − 0.525)；3 × 0.005；3 × 0.01；1 × 0.01
    assert dollars(r, "settlement", "spread", "latency", "slippage", "early_exit", "no_benchmark") == ["1.425", "−0.015", "−0.03", "−0.01", "0.00", "0.00"]
    fees = sum(map(net_fee, d.fills))
    assert r["total"]["net_half"] == 2 * (2 * 460_000 + 450_000 - fees)  # 收款 3 − 成本 1.63 − 费用
    assert r["total"]["residual_half"] == 0 and not failed(r)


def test_buying_no_is_the_mirror_image():
    d = desk()
    d.order("O", M, "no", 100, 4500, 10, (4700, 4800), (4600, 4700))
    d.fill("F", "O", 100, 4600)
    d.settle(M, 100, 0)
    r = attribute(d.section())
    assert dollars(r, "settlement", "spread", "latency", "slippage") == ["0.475", "−0.005", "−0.01", "0.00"]
    assert r["total"]["net_half"] == 2 * (460_000 - net_fee(d.fills[0]))


def test_early_exit_uses_both_mids_first_in_first_out():
    d = desk()
    d.order("A", M, "yes", 100, 5000, 10, (3900, 4100), (3900, 4100))
    d.fill("F1", "A", 100, 4100)
    d.order("B", M, "yes", 100, 5000, 20, (4900, 5000), (4900, 5000))
    d.fill("F2", "B", 100, 5000)
    d.order("C", M, "no", 150, 5000, 30, (6000, 6200), (5900, 6100))
    d.fill("F3", "C", 150, 5900)
    s = d.section()
    s["positions"] = [{"market": M, "side": "yes", "qty_e2": 50, "cost_e6": 250_000, "value_low_e6": 0, "value_high_e6": 500_000, "at_ns": T0 + 40 * S, "evidence_id": "FUND"}]
    r = attribute(check_section("account", s))
    assert [(p["qty_e2"], p["fill_ids"]) for p in r["pieces"]] == [(100, ["F1", "F3"]), (50, ["F2", "F3"])]
    # 1 × (0.61 − 0.40) + 0.5 × (0.61 − 0.495)；点差 1×(0.01+0.01) + 0.5×(0.005+0.01)；延迟 1.5×0.01
    assert dollars(r, "early_exit", "spread", "latency", "slippage", "settlement") == ["0.2675", "−0.0275", "−0.015", "0.00", "0.00"]
    assert r["total"]["residual_half"] == 0 and not failed(r)


def test_missing_benchmark_is_not_replaced_by_another_price():
    for decision, arrival in ((None, (5200, 5300)), ((5200, 5300), None)):
        d = desk()
        d.order("O", M, "yes", 100, 5500, 10, decision, arrival)
        d.fill("F", "O", 100, 5300)
        d.settle(M, 100, 10_000)
        r = attribute(d.section())
        assert dollars(r, "no_benchmark", "settlement", "spread", "latency", "slippage") == ["0.47", "0.00", "0.00", "0.00", "0.00"]
        assert r["total"]["residual_half"] == 0


def test_correction_replaces_the_reversed_settlement():
    d = desk()
    d.order("O", M, "yes", 100, 5500, 10, (5200, 5300), (5200, 5300))
    d.fill("F", "O", 100, 5300)
    d.settle(M, 100, 10_000)
    before = attribute(d.section())
    d.settle(M, 300, 0, revision=2)
    after = attribute(check_section("account", d.section()))
    assert before["total"]["net_half"] - after["total"]["net_half"] == 2_000_000
    assert dollars(after, "settlement") == ["−0.525"] and after["total"]["residual_half"] == 0 and not failed(after)
    assert len(d.entries) == 5  # 原分录与冲销都保留


def test_unfilled_opportunity_and_capital_stay_outside_net_pnl():
    d = desk()
    d.order("O", M, "yes", 1000, 5400, 10, (5200, 5300), (5300, 5400), "canceled", "fok_unfilled")
    d.order("P", "SYN-Y", "yes", 100, 5400, 10, (5200, 5300), (5300, 5400), "canceled", "ioc_remainder")
    d.order("Q", M, "yes", 100, 5400, 10, (5200, 5300), (5300, 5400), "unknown")
    d.settlements.append({"settlement_id": f"{M}#1", "market": M, "yes_value_e4": 10_000, "announced_at_ns": T0 + 50 * S, "paid_at_ns": None, "supersedes": None, "evidence_id": "FUND"})
    r = attribute(d.section())
    assert r["total"]["net_half"] == 0 and not failed(r)
    assert [(o["order_id"], o["half"], o["unknown"]) for o in r["opportunities"]] == [("O", 9_400_000, None), ("P", None, "尚无结算")]


def test_capital_usage_integrates_cost_over_time():
    d = desk()
    d.order("O", M, "yes", 100, 5500, 10, (5200, 5300), (5200, 5300))
    d.fill("F", "O", 100, 5300)
    d.settle(M, 100, 10_000)
    r = attribute(d.section())
    assert r["capital_e6_ns"] == 530_000 * 150 * S and r["capital_peak_e6"] == 530_000


def test_reordering_unrelated_input_lists_changes_nothing():
    a = demo.account()
    b = copy.deepcopy(a)
    for k in ("orders", "fills", "settlements", "evidence", "equity"):
        b[k].reverse()
    x, y = attribute(a), attribute(b)
    assert (x["total"], x["markets"], x["pieces"]) == (y["total"], y["markets"], y["pieces"])


def test_stress_price_is_not_reported_as_slippage():
    d = desk()
    d.order("O", M, "no", 100, 4000, 10, (4700, 4800), (4600, 4700))
    d.fill("F", "O", 100, 4400, level=4500)
    d.settle(M, 100, 0)
    r = attribute(check_section("account", d.section()))
    assert dollars(r, "spread", "latency", "slippage", "stress") == ["−0.005", "−0.01", "−0.01", "−0.01"]
    assert r["total"]["residual_half"] == 0


def test_grades_are_listed_apart_and_a_band_needs_every_scenario():
    s = demo.account() | {"certification_issues": []}
    r = attribute(s)
    assert set(r["grades"]) == {"B", "C"} and sum(r["grades"].values()) == r["total"]["net_half"]
    page = render(sections={"account": s})["account.html"]
    assert "不作单一收益结论" in page and "−0.662 至 −0.315" in page
    s["scenario_results"].pop()
    page = render(sections={"account": s})["account.html"]
    assert "缺情景：联合压力" in page and "−0.662" not in page


def test_uncertified_run_is_labelled():
    page = render(sections={"account": demo.account()})["account.html"]
    assert "不作收益结论" in page and "account_precision_unverified" in page


def test_settlement_of_a_position_already_closed_needs_no_entry():
    d = desk()
    d.order("A", M, "yes", 100, 5000, 10, (3900, 4100), (3900, 4100))
    d.fill("F1", "A", 100, 4100)
    s = {"settlement_id": f"{M}#0", "market": M, "yes_value_e4": 0, "announced_at_ns": T0 + 50 * S, "paid_at_ns": T0 + 60 * S, "supersedes": None, "evidence_id": "FUND"}
    d.settlements.append(s)
    assert "成交与结算均已入账" in failed(attribute(d.section()))
    d.order("B", M, "no", 100, 5000, 20, (4900, 5000), (4900, 5000))
    d.fill("F2", "B", 100, 4900)
    assert not failed(attribute(d.section()))


def test_one_weak_fill_lowers_the_whole_market():
    d = desk()
    for i, grade in enumerate(("C", "unusable")):
        d.order(f"O{i}", M, "yes", 100, 5500, 10 + i, (5200, 5300), (5200, 5300), grade=grade)
        d.fill(f"F{i}", f"O{i}", 100, 5300)
    d.settle(M, 100, 10_000)
    assert set(attribute(d.section())["grades"]) == {"unusable"}


def test_unmodelled_resting_fill_blocks_certification():
    s = demo.account()
    s["orders"][0]["maker_unmodeled"] = True
    page = render(sections={"account": s})["account.html"]
    assert "不可认证" in page and "挂单成交未建模" in page


# ---- 对账与告警 ----


@pytest.mark.parametrize("change,name", [
    (lambda s: s["fills"][0].update(trade_fee_e6=s["fills"][0]["trade_fee_e6"] + 1), "账本费用与每笔成交费用一致"),
    (lambda s: s["entries"].append({**s["entries"][1], "entry_id": "DUP"}), "同一成交至多一条有效分录"),
    (lambda s: s["entries"][1]["legs"][0].update(debit_e6=1), "每条分录借贷相等"),
    (lambda s: s["entries"].pop(1), "成交与结算均已入账"),
    (lambda s: s["equity"][-1].update(cash_available_e6=1), "权益记录的现金与账本一致"),
    (lambda s: s["positions"].clear(), "持仓数量与成交推算一致"),
    (lambda s: s["positions"][0].update(cost_e6=1), "持仓成本与账本一致"),
    (lambda s: s["entries"][0]["legs"][0].update(debit_e6=1), "可用现金不为负"),
    (lambda s: s["fills"][0].update(yes_price_e4=5500), "归因残差为零"),
    (lambda s: s["entries"][1].update(cause_id="NOWHERE"), "分录原因可查"),
])  # fmt: skip
def test_each_reconciliation_fault_is_reported_as_an_alert(change, name):
    s = demo.account()
    change(s)
    r = attribute(s)
    assert name in failed(r)
    found = [a for a in alerts.from_account(s, r) if a["effect"].startswith(name)]
    assert found and found[0]["severity"] == "critical" and found[0]["recovery"] is None
    page = render(sections={"account": s})["account.html"]
    assert name in page and "此数不可采用" in page


FEES = "账本费用与每笔成交费用一致"


def without_fee_lines(s):
    """把费用行改记到调整科目，借贷仍相等。"""
    for e in s["entries"]:
        fee = sum(x["debit_e6"] - x["credit_e6"] for x in e["legs"] if x["account"] == "fees")
        if fee:
            e["legs"] = [x for x in e["legs"] if x["account"] != "fees"] + [{"account": "adjustment", "debit_e6": fee, "credit_e6": 0}]


def two_fills():
    d = desk()
    d.order("O", M, "yes", 200, 5500, 10, (5200, 5300), (5200, 5300))
    d.fill("F1", "O", 100, 5300)
    d.fill("F2", "O", 100, 5400)
    d.settle(M, 100, 10_000)
    return d.section()


def test_missing_fee_lines_fail_the_fee_check_and_point_at_fill_and_entry():
    s = two_fills()
    without_fee_lines(s)
    assert not any(x["account"] == "fees" for e in s["entries"] for x in e["legs"])
    c = next(c for c in attribute(s)["checks"] if c["name"] == FEES)
    assert c["status"] == "fail" and set(c["refs"]) == {("fill", "F1"), ("entry", "E2"), ("fill", "F2"), ("entry", "E3")}
    a = next(a for a in alerts.from_account(s, attribute(s)) if a["effect"].startswith(FEES))
    assert a["markets"] == [M] and a["ref"][0] in ("fill", "entry")


def test_two_opposite_fee_errors_do_not_cancel():
    s = two_fills()
    s["fills"][0]["trade_fee_e6"] += 5
    s["fills"][1]["trade_fee_e6"] -= 5
    r = attribute(s)
    assert r["total"]["residual_half"] == 0  # 残差看不出来，只有逐笔核对能发现
    c = next(c for c in r["checks"] if c["name"] == FEES)
    assert c["status"] == "fail" and {("fill", "F1"), ("fill", "F2")} <= set(c["refs"])
    assert "F1 相差 -5" in c["detail"] and "F2 相差 5" in c["detail"]


def test_genuinely_free_fill_passes():
    s = two_fills()
    for f in s["fills"]:
        f.update(trade_fee_e6=0, rounding_e6=0, rebate_e6=0)
    for e in s["entries"]:
        fee = sum(x["debit_e6"] for x in e["legs"] if x["account"] == "fees")
        e["legs"] = [{**x, "credit_e6": x["credit_e6"] - (fee if x["account"] == "cash_available" else 0)} for x in e["legs"] if x["account"] != "fees"]
    s["equity"] = []
    r = attribute(check_section("account", s))
    assert not failed(r) and r["total"]["items_half"]["fees"] == 0


def test_rounding_is_rebated_within_an_order_as_in_the_official_rule():
    d = desk()
    d.order("O", M, "yes", 300, 5500, 10, (5400, 5500), (5400, 5500))
    for i in range(3):
        d.fill(f"F{i}", "O", 100, 5500)
    # docs/replay-and-ledger.md 的 F3：0.0174、0.0173、0.0173
    assert [net_fee(f) for f in d.fills] == [17_400, 17_300, 17_300] and any(f["rebate_e6"] for f in d.fills)


def test_position_cost_errors_in_two_markets_do_not_cancel():
    d = desk()
    for m in (M, "SYN-Y"):
        d.order(m, m, "yes", 100, 5500, 10, (5200, 5300), (5200, 5300))
        d.fill(f"F-{m}", m, 100, 5300)
        d.positions.append({"market": m, "side": "yes", "qty_e2": 100, "cost_e6": 530_000 + (1 if m == M else -1), "value_low_e6": 0, "value_high_e6": 1_000_000, "at_ns": T0 + 20 * S, "evidence_id": "FUND"})
    assert failed(attribute(d.section())) == ["持仓成本与账本一致"]


def test_unknown_order_is_critical_and_unresolved():
    s = demo.account()
    a = next(a for a in alerts.from_account(s, attribute(s)) if a["kind"] == "unknown_order")
    assert (a["severity"], a["end_ns"], a["recovery"], a["markets"]) == ("critical", None, None, ["SYN-HIGH-B72"])


def test_gap_alert_covers_the_wait_for_a_snapshot_and_cites_the_recovery():
    b = demo.quality()
    found = [a for a in alerts.from_quality(b) if a["markets"] == ["SYN-BTC15M-2"]]
    assert [((a["start_ns"] - T0) // S, (a["end_ns"] - T0) // S) for a in found] == [(1440, 1532)]
    good = next(s for s in b["quality"]["markets"]["SYN-BTC15M-2"]["intervals"] if s["start_ns"] == T0 + 1532 * S)
    assert good["state"] == "valid" and found[0]["recovery"] == good["evidence_ref"]


def test_end_of_gap_without_valid_book_is_not_called_a_recovery():
    by = {tuple(a["markets"]): a for a in alerts.from_quality(demo.quality()) if a["recovery"] is None}
    never, tail = by[("SYN-BTC15M-3",)], by[("SYN-HIGH-B70", "SYN-HIGH-B72")]
    assert never["end_ns"] == T0 + 2700 * S and "没有恢复" in never["effect"]
    assert tail["end_ns"] is None


def test_every_lost_nanosecond_is_covered_by_an_alert():
    b = demo.quality()
    found = alerts.from_quality(b)
    for m, r in b["quality"]["markets"].items():
        covered = sum((a["end_ns"] or b["quality"]["end_ns"]) - a["start_ns"] for a in found if m in a["markets"])
        assert covered == r["time_ns"]["gap"] + r["time_ns"]["resync"]


def test_unknown_cause_and_unplaced_damage_are_shown():
    b = demo.quality()
    spans = b["quality"]["markets"]["SYN-BTC15M-3"]["intervals"]
    next(s for s in spans if s["state"] == "gap")["cause"] = "brand_new"
    b["damaged"] = [{"name": "x.seg", "start_ns": None, "end_ns": None}]
    found = alerts.from_quality(b)
    assert any(a["kind"] == "damaged_segment" for a in found)
    assert next(a for a in found if a["markets"] == ["SYN-BTC15M-3"])["severity"] == "critical"


def test_failed_replay_check_is_an_alert():
    s = demo.replay()
    s["checks"][0]["status"] = "fail"
    assert "收益不可采用" in render(sections={"replay": s})["replay.html"]


# ---- 输入 ----


@pytest.mark.parametrize("name,change", [
    ("account", lambda s: s.update(extra=1)),
    ("account", lambda s: s.pop("fills")),
    ("account", lambda s: s["fills"][0].update(qty_e2=1.0)),
    ("account", lambda s: s["fills"][0].update(qty_e2=True)),
    ("account", lambda s: s["fills"][0].update(evidence_id="MISSING")),
    ("account", lambda s: s["fills"][0].update(side="no")),
    ("account", lambda s: s["fills"][0].update(qty_e2=10**6)),
    ("account", lambda s: s["fills"].append(s["fills"][0])),
    ("account", lambda s: s["orders"][0]["decision_quote"].update(yes_bid_e4=5300)),
    ("account", lambda s: s["settlements"][-1].update(supersedes=None)),
    ("account", lambda s: s["fills"][0].update(yes_price_e4=5300)),
    ("account", lambda s: s["orders"][0].update(unfilled_model_e2=101)),
    ("account", lambda s: s["fills"][0].update(rebate_e6=10**7)),
    ("account", lambda s: s["scenario_results"].append(s["scenario_results"][0])),
    ("account", lambda s: s.update(environment="live")),
    ("account", lambda s: s.update(lot_method="average")),
    ("account", lambda s: s["positions"][0].update(value_low_e6=9 * 10**6)),
    ("model", lambda s: s["evaluations"][0].update(brier=0.1)),
    ("model", lambda s: s["evaluations"][0].update(brier="1.2")),
    ("model", lambda s: s["evaluations"][0].update(brier="nan")),
    ("model", lambda s: s["evaluations"][-1].update(brier="0.1")),
    ("model", lambda s: s["evaluations"][-1].update(verdict=None)),
    ("model", lambda s: s["evaluations"][-1].update(strata=s["evaluations"][0]["strata"])),
    ("model", lambda s: s["evaluations"][0].update(coverage=None)),
    ("model", lambda s: s["evaluations"][0].update(alpha=None)),
    ("replay", lambda s: s["spans"].append(s["spans"][0])),
    ("replay", lambda s: s["alerts"][0].update(end_ns=0)),
    ("replay", lambda s: s["alerts"][0].update(recovery_evidence_id="MISSING")),
])  # fmt: skip
def test_malformed_sections_are_refused(name, change):
    s = getattr(demo, name)()
    check_section(name, s)
    change(s)
    with pytest.raises(InputRejected):
        check_section(name, s)


def test_edited_quality_report_is_refused():
    b = demo.quality()
    check_quality(b)
    b["quality"]["total"]["coverage_ppm"] = 1_000_000
    with pytest.raises(InputRejected):
        check_quality(b)
    with pytest.raises(InputRejected):
        check_quality({"quality": {}})


# ---- 页面 ----


class Page(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.tags, self.ids, self.hrefs, self.attrs = [], set(), [], []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attrs += [k for k, _ in attrs]
        d = dict(attrs)
        if "id" in d:
            assert d["id"] not in self.ids, "锚点重复"
            self.ids.add(d["id"])
        if "href" in d:
            self.hrefs.append(d["href"])


def everything():
    return render(demo.quality(), "synthetic", {k: getattr(demo, k)() for k in ("replay", "model", "account")})


def test_pages_are_inert_and_every_link_resolves():
    files = everything()
    pages = {k: Page(v) for k, v in files.items()}
    assert len(pages) == 8
    for name, p in pages.items():
        assert not {"script", "form", "button", "input", "select", "textarea", "iframe", "object", "link", "img"} & set(p.tags)
        assert not [a for a in p.attrs if a.startswith("on")]
        assert "default-src 'none'" in files[name] and "合成数据" in files[name]
        for h in p.hrefs:
            target, _, mark = h.partition("#")
            assert (target or name) in pages and (not mark or mark in pages[target or name].ids), h


def test_every_metric_reaches_raw_evidence():
    for name, text in everything().items():
        if not name.startswith("evidence-"):
            continue
        links = {}
        for block in re.findall(r'<article id="(\w+)">(.*?)</article>', text, re.S):
            links[block[0]] = re.findall(r'href="#(\w+)"', block[1])
        kind = "原始段清单" if name == "evidence-index.html" else "synthetic:"
        roots = {i for i, body in re.findall(r'<article id="(\w+)">(.*?)</article>', text, re.S) if not links[i] and kind in body or "质量报告摘要" in body[:60]}
        for start in links:
            seen, todo = set(), [start]
            while todo:
                x = todo.pop()
                if x not in seen:
                    seen.add(x)
                    todo += links[x]
            assert seen & roots, f"{name} 的 {start} 追不到证据"


def test_metric_without_source_or_with_missing_source_cannot_be_published():
    b = Book("x")
    with pytest.raises(ValueError):
        b.metric("a", "1", "f", [])
    b.metric("a", "1", "f", [("fill", "gone")])
    with pytest.raises(ValueError):
        b.evidence()


def test_missing_input_is_said_not_shown_as_zero():
    files = render(sections={"model": demo.model()})
    for page in ("index", "replay", "account"):
        assert "没有输入" in files[f"{page}.html"] and "0.00" not in files[f"{page}.html"]


def test_model_page_shows_what_was_not_scored_and_only_the_blind_verdict():
    page = render(sections={"model": demo.model()})["model.html"]
    for text in ("abstained:stale", "abnormal_settlement", "探索性", "证据不足", "单侧水平 0.05 ÷ 3", "33.5"):
        assert text in page, text


def test_text_from_inputs_is_escaped():
    s = demo.replay()
    s["excluded"][0]["reason"] = s["evidence"][0]["ref"] = '<script>alert(1)</script>"'
    files = render(sections={"replay": s})
    assert all("<script" not in v for v in files.values()) and "&lt;script&gt;" in files["evidence-replay.html"]


def test_empty_ledger_and_empty_lists_render():
    s = demo.account()
    s |= {k: [] for k in ("entries", "orders", "fills", "settlements", "positions", "equity", "evidence", "scenario_results")}
    assert "没有分录" in render(sections={"account": s})["account.html"]
    m = demo.model() | {"evaluations": []}
    r = demo.replay() | {"spans": [], "funnel": [], "checks": [], "excluded": []}
    render(sections={"model": m, "replay": r})


def test_weather_coverage_shape_is_displayed():
    b = demo.quality()
    b["external"] = {
        "configured": True, "config": {}, "unlisted_products": [],
        "batches": [{"batch": ["synthetic", "noaa_gfs", "gfs_0p25", "h", "2030010100"], "status": "incomplete", "available_at_ns": None, "available_by_end": False, "missing": ["f006"]}],
        "observations": [{"station": "SYNX", "slots": 4, "answered": 3, "timely": 3, "with_temperature": 2, "unanswered_from_ns": [T0], "failed_from_ns": [], "untimely_from_ns": [], "without_temperature_from_ns": [], "responses": {}, "observations": []}],
        "climate": [{"location": "SYN", "slots": 1, "answered": 1, "usable": 1, "unanswered_from_ns": [], "failed_from_ns": [], "unusable_from_ns": [], "empty_listings": 0, "products": [{"product": "p", "status": "missing"}]}],
    }  # fmt: skip
    page = render(resealed(b), "synthetic")["index.html"]
    assert "3/4" in page and page.count("外部数据缺失") == 3


def test_numbers_are_exact():
    assert (usd(1), usd(-1), usd(2_000_000), scaled(1_234_567_890, 6)) == ("0.0000005", "−0.0000005", "1.00", "1,234.56789")
    assert (hours(0), hours(1), hours(1_500_000_000), hours(3600 * S)) == ("0.000 秒", "<0.001 秒（1 纳秒）", "1.500 秒", "1.000 小时")


# ---- 命令行 ----


def test_cli_writes_once_and_is_reproducible(tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    assert main(["--demo", "--out", str(a)]) == 0 and main(["--demo", "--out", str(b)]) == 0
    assert {p.name: p.read_bytes() for p in a.iterdir()} == {p.name: p.read_bytes() for p in b.iterdir()}
    assert main(["--demo", "--out", str(a)]) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a", "b"]


def test_cli_refuses_real_data_inside_a_repository(tmp_path):
    source = tmp_path / "q.json"
    source.write_text(json.dumps(demo.quality()))
    before = source.read_bytes()
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    argv = ["--quality", str(source), "--quality-environment", "prod", "--out"]
    assert main([*argv, str(tmp_path / "repo" / "out")]) == 1 and not (tmp_path / "repo" / "out").exists()
    assert main([*argv, str(tmp_path / "out")]) == 0
    page = (tmp_path / "out" / "index.html").read_text()
    assert "合成数据" not in page and "没有输入" in (tmp_path / "out" / "account.html").read_text()
    assert source.read_bytes() == before


def test_report_depends_on_nothing_that_can_write_the_ledger_or_reach_the_network():
    import ast
    from pathlib import Path

    import kqr.report

    allowed = {"kqr.report", "kqr.core", "kqr.standard"}
    for path in Path(kqr.report.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) else []
            for n in names:
                assert n.split(".")[0] not in {"socket", "http", "urllib", "sqlite3", "subprocess", "websockets"}
                assert not n.startswith("kqr") or ".".join(n.split(".")[:2]) in allowed, f"{path.name} 导入 {n}"


def rebooked():
    """同一笔成交冲销后按原类型补记，其后结算又更正两次。"""
    d = desk()
    d.order("O", M, "yes", 100, 5500, 10, (5200, 5300), (5200, 5300))
    d.fill("F", "O", 100, 5300)
    first = d.entries[-1]
    d.entry(20, "correction", "F", "FUND", [(x["account"], x["credit_e6"] - x["debit_e6"]) for x in first["legs"]], first["entry_id"])
    d.entry(20, "fill", "F", "FUND", [(x["account"], x["debit_e6"] - x["credit_e6"]) for x in first["legs"]])
    d.settle(M, 100, 10_000)
    d.settle(M, 300, 0, revision=2)
    d.settle(M, 500, 10_000, revision=3)
    return check_section("account", d.section())


def test_only_effective_entries_count_after_reversal_and_rebooking():
    s = rebooked()
    r = attribute(s)
    assert not failed(r) and r["total"]["residual_half"] == 0
    assert r["total"]["net_half"] == 2 * (470_000 - net_fee(s["fills"][0]))
    assert len(r["pieces"]) == 1 and r["pieces"][0]["settlement_id"] == f"{M}#3"


def test_fee_fault_in_the_rebooked_entry_is_found_even_if_the_reversed_one_was_right():
    s = rebooked()
    legs = next(e for e in s["entries"][3:] if e["cause_type"] == "fill")["legs"]
    fee = next(x for x in legs if x["account"] == "fees")
    fee["debit_e6"] += 100
    next(x for x in legs if x["account"] == "cash_available")["credit_e6"] += 100
    r = attribute(s)
    assert FEES in failed(r) and "F 相差 100 " in next(c["detail"] for c in r["checks"] if c["name"] == FEES)


# ---- 格式版本 ----


def past(n):
    """旧版文件，分别由 #18、#60、#104 合入时的代码生成。"""
    from pathlib import Path

    return json.loads((Path(__file__).resolve().parents[1] / f"research/examples/report_input_v{n}.synthetic.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("n", [1, 2, 3])
def test_older_files_still_read_with_the_same_numbers(n):
    """转换只改名与补空字段，不动数值，页面注明来源。"""
    old, untouched, came = past(n), past(n), f"report-input/{n}"
    new = {k: check_section(k, s) for k, s in old.items()}
    assert old == untouched
    for k, s in new.items():
        assert (s["schema_version"], s["converted_from"], s["source"]) == ("report-input/4", came, {"schema_version": came, "sha256": digest(old[k])})
        now, runs = getattr(demo, k)(), ("evidence", "scenario_results")  # 样例的情景证据编号含情景名，单独比较
        for row in (*now.get("orders", []), *now.get("funnel", [])):  # 旧样例没有注明原因来源
            row |= {x: None for x in ("unfilled_reason_source", "reason_source") if x in row}
        now |= {"converted_from": came, "source": s["source"]} | ({"market_environment": None} if k == "account" else {})
        assert {x: v for x, v in s.items() if x not in runs} == {x: v for x, v in now.items() if x not in runs}
        assert [(r["scenario"], r["grade"], r["net_e6"]) for r in s.get("scenario_results", [])] == [(r["scenario"], r["grade"], r["net_e6"]) for r in now.get("scenario_results", [])]
        assert check_section(k, s) == s
    assert [r["scenario"] for r in new["account"]["scenario_results"]] == ["base", "latency_x2", "visible_size_half", "worse_one_tick", "joint"]
    assert f"由 {came} 转换，原件摘要 {digest(old['account'])[:12]}" in render(sections=old)["account.html"] and "转换" not in render(sections={"account": demo.account()})["account.html"]


@pytest.mark.parametrize("n", [2, 3])
def test_file_already_converted_before_keeps_its_first_origin_as_a_claim(n):
    """自称由更早版本转来的旧文件：实际读到的是它自己，摘要也是它的；更早的来源没有证据，页面写明。"""
    s = past(n)["account"] | {"converted_from": "report-input/1"}
    got = check_section("account", s)
    assert (got["converted_from"], got["source"]) == ("report-input/1", {"schema_version": f"report-input/{n}", "sha256": digest(s)})
    page = render(sections={"account": s})["account.html"]
    assert f"由 report-input/{n} 转换，原件摘要 {digest(s)[:12]}" in page and "自称更早由 report-input/1 转来，未核对" in page


@pytest.mark.parametrize("change", [
    {"converted_from": None, "source": None},  # 抹去标记，冒充原生文件
    {"converted_from": None},
    {"source": None},
    {"converted_from": "report-input/3"},  # 比实际读到的还新
    {"source": {"schema_version": "report-input/4", "sha256": "0" * 64}},
    {"source": {"schema_version": "report-input/2", "sha256": "short"}},
])
@pytest.mark.parametrize("name", ["account", "replay"])
def test_conversion_marks_cannot_be_dropped_or_half_written(name, change):
    """G4-REPORT-15：改标记不能让来源未注明的原因显得已核对。"""
    with pytest.raises(InputRejected):
        check_section(name, check_section(name, past(2)[name]) | change)


def test_page_reads_the_original_not_a_converted_copy():
    """转换后的副本可以自行填写摘要，页面无从核对，所以只收原件。"""
    with pytest.raises(InputRejected, match="原件"):
        render(sections={"account": check_section("account", past(2)["account"])})


@pytest.mark.parametrize("name, rows, field", [("account", "orders", "unfilled_reason_source"), ("replay", "funnel", "reason_source")])
def test_native_files_must_name_the_source_of_each_reason(name, rows, field):
    s = getattr(demo, name)()
    row = next(r for r in s[rows] if r[field])
    row[field] = None
    with pytest.raises(InputRejected, match="来源"):
        check_section(name, s)


BANNER = "合成数据：只用于验证"


@pytest.mark.parametrize("account, market, synthetic, unknown", [
    ("synthetic", "synthetic", True, False), ("synthetic", None, True, False), ("replay", "synthetic", True, False), ("paper", "synthetic", True, False),
    ("replay", "prod", False, False), ("replay", None, False, True), ("prod", None, False, True),
])
def test_banner_follows_the_market_data_too(account, market, synthetic, unknown):
    """账户环境不是合成，行情却是合成的，仍须在账户页与证据页顶部标明。"""
    files = render(sections={"account": demo.account() | {"environment": account, "market_environment": market}})
    for page in ("account.html", "evidence-account.html"):
        top = files[page].split("<main>")[0]
        assert (BANNER in top, "行情环境未注明" in top) == (synthetic, unknown)
        assert ("历史回放" in top) == (account == "replay")


@pytest.mark.parametrize("account, market", [("synthetic", "prod"), ("prod", "synthetic"), ("demo", "prod"), ("replay", "replay")])
def test_impossible_pairs_of_environments_are_refused(account, market):
    with pytest.raises(InputRejected, match="market_environment"):
        check_section("account", demo.account() | {"environment": account, "market_environment": market})


@pytest.mark.parametrize("change", [
    lambda s: s.update(schema_version="report-input/5"),
    lambda s: s.update(schema_version="report-input/4"),
    lambda s: s.update(schema_version=None),
    lambda s: s.update(schema_version=["report-input/1"]),
    lambda s: s.pop("schema_version"),
    lambda s: s.update(schema_version="report-input/2"),  # 旧内容冒充新版
    lambda s: s.update(schema_version="report-input/3"),
    lambda s: s.update(scenario="latency_x2"),  # 新名字写在旧版里
    lambda s: s["orders"][0].update(state="closing"),
    lambda s: s["orders"][0].update(grade=None),
])
def test_unknown_versions_and_mixed_vocabularies_are_refused(change):
    s = past(1)["account"]
    change(s)
    with pytest.raises(InputRejected):
        check_section("account", s)


def test_newer_versions_refuse_v1_names():
    for s in (demo.account(), past(2)["account"]):
        with pytest.raises(InputRejected):
            check_section("account", s | {"scenario": "delay_x2"})


def test_v3_refuses_v4_vocabulary():
    for name, change in (("account", {"market_environment": "synthetic"}), ("account", {"source": None}), ("replay", {"source": None})):
        with pytest.raises(InputRejected):
            check_section(name, past(3)[name] | change)
    s = past(3)["replay"]
    next(f for f in s["funnel"] if f["reason"] == "ioc_remainder")["reason_source"] = "replay_trace"
    with pytest.raises(InputRejected):
        check_section("replay", s)


@pytest.mark.parametrize("change", [{"state": "disputed"}, {"closure": None}])
def test_v2_refuses_v3_vocabulary(change):
    s = past(2)["account"]
    s["orders"][0] |= change
    with pytest.raises(InputRejected):
        check_section("account", s)


def test_disputed_order_must_show_what_is_disputed():
    s = demo.account()
    s["orders"][0]["state"] = "disputed"
    with pytest.raises(InputRejected, match="终态未对齐"):
        check_section("account", s)


def ended(state, reason, filled, qty, why, closed):
    """一张已了结的订单；filled 为实际入账的成交，closed 为账本终态声明的数量。"""
    s = demo.account()
    o = next(o for o in s["orders"] if o["state"] == "filled")
    rows = [f for f in s["fills"] if f["order_id"] == o["order_id"]]
    s["fills"] = [f for f in s["fills"] if f not in rows] + ([rows[0] | {"qty_e2": filled}] if filled else [])
    o |= {"state": state, "qty_e2": qty, "unfilled_reason": why, "unfilled_reason_source": why and ("venue_report" if why == reason else "order_management"), "unfilled_model_e2": 0, "closure": {"reason": reason, "filled_e2": closed, "evidence_id": o["evidence_id"], "claims": []}}
    return s


@pytest.mark.parametrize("args", [
    ("filled", "filled", 400, 400, None, 400), ("canceled", "ioc_remainder", 200, 400, "ioc_remainder", 200), ("canceled", "expired", 0, 400, "expired", 0),
    ("canceled", "fok_unfilled", 0, 400, "fok_unfilled", 0), ("rejected", "rejected", 0, 400, "rejected", 0),
])  # fmt: skip
def test_settled_order_that_agrees_with_the_ledger_is_read(args):
    check_section("account", ended(*args))


@pytest.mark.parametrize("args", [
    ("filled", "rejected", 400, 400, None, 400),  # 满成交而账本写拒收
    ("filled", "filled", 200, 400, None, 200),
    ("filled", "filled", 400, 400, None, 300),
    ("filled", "filled", 400, 400, "expired", 400),
    ("canceled", "filled", 200, 400, "filled", 200),
    ("canceled", "cancelled", 400, 400, "cancelled", 400),
    ("canceled", "cancelled", 200, 400, "cancelled", 300),
    ("canceled", "cancelled", 200, 400, "expired", 200),
    ("canceled", "fok_unfilled", 200, 400, "fok_unfilled", 200),
    ("canceled", "whatever", 0, 400, "whatever", 0),
    ("rejected", "cancelled", 0, 400, "cancelled", 0),
    ("rejected", "rejected", 200, 400, "rejected", 200),
])
def test_settled_order_that_contradicts_the_ledger_is_refused(args):
    """G4-REPORT-12：证据编号存在还不够，状态、原因与成交量须相容。"""
    with pytest.raises(InputRejected, match="账本终态"):
        check_section("account", ended(*args))


def sourced(state, reason, filled, qty, why, closed, source, closure=True):
    s = ended(state, reason, filled, qty, why, closed)
    o = next(o for o in s["orders"] if o["closure"])
    o["unfilled_reason_source"] = source
    if not closure:
        o["closure"] = None
    return s


def test_own_reason_for_a_rejected_order_is_read_and_labelled():
    page = render(sections={"account": sourced("rejected", "rejected", 0, 400, "reviewed_absent", 0, "order_management")})["account.html"]
    assert "reviewed_absent（订单管理）" in page.split("已了结订单")[1]
    page = render(sections={"account": sourced("rejected", "rejected", 0, 400, "rejected", 0, "venue_report")})["account.html"]
    assert "rejected（回报已核对）" in page.split("已了结订单")[1]


@pytest.mark.parametrize("why,source", [("expired", "venue_report"), ("expired", "venue_record"), ("expired", None), (None, None)])
def test_only_order_management_may_explain_a_rejection_differently(why, source):
    """G4-REPORT-13：账本是拒收，却写成已核对的过期。"""
    with pytest.raises(InputRejected, match="账本终态"):
        check_section("account", sourced("rejected", "rejected", 0, 400, why, 0, source))


@pytest.mark.parametrize("state,why", [("rejected", "expired"), ("canceled", "rejected"), ("canceled", "filled")])
def test_verified_reason_must_fit_the_state_even_without_a_ledger_terminal(state, why):
    with pytest.raises(InputRejected, match="回报"):
        check_section("account", sourced(state, "rejected", 0, 400, why, 0, "venue_report", closure=False))


@pytest.mark.parametrize("closure", [True, False])
@pytest.mark.parametrize("args,source", [
    (("rejected", "rejected", 100, 400, "rejected", 100), "venue_report"),
    (("canceled", "fok_unfilled", 100, 400, "fok_unfilled", 100), "venue_report"),
    (("canceled", "cancelled", 400, 400, "cancelled", 400), "venue_report"),
    (("rejected", "rejected", 100, 400, "reviewed_absent", 100), "order_management"),
    (("rejected", "rejected", 100, 400, "rejected", 100), None),
    (("canceled", "fok_unfilled", 100, 400, "fok_unfilled", 100), "venue_record"),
])
def test_terminal_that_contradicts_booked_fills_is_refused(args, source, closure):
    """G4-REPORT-14：有没有账本终态都一样，拒收与 FOK 未成交必须零成交，已核对的撤销不能全部成交。"""
    with pytest.raises(InputRejected, match="账本终态" if closure else "已入账的成交"):
        check_section("account", sourced(*args, source, closure=closure))


@pytest.mark.parametrize("closure", [True, False])
@pytest.mark.parametrize("args", [
    ("rejected", "rejected", 0, 400, "rejected", 0), ("canceled", "fok_unfilled", 0, 400, "fok_unfilled", 0),
    ("canceled", "cancelled", 100, 400, "cancelled", 100), ("canceled", "ioc_remainder", 300, 400, "ioc_remainder", 300),
])  # fmt: skip
def test_verified_terminal_that_fits_booked_fills_is_read(args, closure):
    s = sourced(*args, "venue_report", closure=closure)
    assert f"{args[4]}（回报已核对）" in render(sections={"account": s})["account.html"]


@pytest.mark.parametrize("n", [1, 2])
def test_old_file_with_fills_and_an_unknown_source_is_still_read_as_unverified(n):
    s = past(n)["account"]
    o = next(o for o in s["orders"] if o["order_id"] in {f["order_id"] for f in s["fills"]})
    o |= {"state": "canceled", "unfilled_reason": "fok_unfilled"}
    page = render(sections={"account": s})["account.html"]
    assert "fok_unfilled（来源未注明）" in page and "已核对" not in page
    if n == 2:  # 旧版写明已核对的，同样不得矛盾
        o["unfilled_reason_source"] = "venue_report"
        with pytest.raises(InputRejected, match="已入账的成交"):
            check_section("account", s)


def test_old_file_without_a_source_stays_unverified():
    s = past(1)["account"]
    o = s["orders"][0]
    s["fills"] = [f for f in s["fills"] if f["order_id"] != o["order_id"]]
    o |= {"state": "rejected", "unfilled_reason": "expired", "unfilled_model_e2": 0}
    page = render(sections={"account": s})["account.html"]
    assert "expired（来源未注明）" in page.split("已了结订单")[1] and "已核对" not in page


def unsettled(state, closed, claims=(200, 300), filled=200, qty=400):
    s = ended("canceled", "expired", filled, qty, "expired", closed)
    o = next(o for o in s["orders"] if o["closure"])
    o["state"] = state
    o["closure"]["claims"] = [{"filled_e2": n, "reason": "expired", "evidence_id": o["evidence_id"]} for n in claims]
    return s


@pytest.mark.parametrize("args", [("disputed", 200), ("disputed", 300), ("closing", 300), ("cancel_pending", 0, (), 0)])
def test_unsettled_order_with_possible_quantities_is_read(args):
    page = render(sections={"account": unsettled(*args)})["account.html"]
    assert "未了结订单" in page


@pytest.mark.parametrize("args", [
    ("disputed", 500), ("disputed", 100), ("closing", 500), ("closing", 100),  # 大于委托量、小于已入账
    ("closing", 200),  # 已到齐却写未到齐
    ("disputed", 300, (300, 500)),  # 对方的说法超过委托量
    ("open", 300), ("partially_filled", 300), ("pending", 300), ("unknown", 300),  # 账本已记终态，不可能仍在场
])  # fmt: skip
def test_unsettled_order_with_impossible_quantities_is_refused(args):
    with pytest.raises(InputRejected, match="账本终态"):
        check_section("account", unsettled(*args))


@pytest.mark.parametrize("make", [demo.replay, lambda: past(2)["replay"]])
def test_funnel_source_without_a_reason_is_refused(make):
    s = make()
    s["funnel"][0]["reason_source"] = "venue_report"
    assert s["funnel"][0]["reason"] is None
    with pytest.raises(InputRejected, match="有原因来源而没有原因"):
        check_section("replay", s)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_funnel_reason_without_a_source_says_so_whatever_the_old_version(n):
    """旧版没有来源：转换后仍为空，部分成交与未成交都写明未注明，不算已核对。"""
    s = past(n)["replay"]
    assert {f["reason_source"] for f in check_section("replay", s)["funnel"]} == {None}
    row = next(f for f in s["funnel"] if f["reason"] == "ioc_remainder")
    s["funnel"] = [row | {"stage": stage} for stage in ("partially_filled", "unfilled")]
    page = render(sections={"replay": s})["replay.html"]
    assert page.count("ioc_remainder（来源未注明）") == 2 and "已核对" not in page


@pytest.mark.parametrize("n", [2, 3])
def test_old_funnel_keeps_named_and_unnamed_sources_apart(n):
    s = past(n)["replay"]
    row = next(f for f in s["funnel"] if f["reason"] == "ioc_remainder")
    s["funnel"] = [row | {"reason_source": x} for x in (None, "venue_report", "venue_record")]
    page = render(sections={"replay": s})["replay.html"]
    assert [page.count(f"ioc_remainder（{x}）") for x in ("来源未注明", "回报已核对", "仅见于撮合记录，未核对")] == [1, 1, 1]


def test_reason_derived_from_the_replay_record_is_named():
    s = demo.replay()
    row = next(f for f in s["funnel"] if f["reason"] == "ioc_remainder")
    s["funnel"] = [row | {"stage": "unfilled", "reason": "not_arrived", "reason_source": "replay_trace"}]
    assert "not_arrived（由回放记录推出）" in render(sections={"replay": s})["replay.html"]


def test_same_funnel_reason_from_two_sources_stays_apart():
    s = demo.replay()
    row = next(f for f in s["funnel"] if f["reason"] == "ioc_remainder")
    s["funnel"] = [row | {"reason_source": "venue_report", "count": 2}, row | {"reason_source": "venue_record", "count": 3}]
    page = render(sections={"replay": s})["replay.html"]
    assert page.count("ioc_remainder（回报已核对）") == 1 and page.count("ioc_remainder（仅见于撮合记录，未核对）") == 1


def test_correction_chain_must_start_somewhere_and_may_keep_its_announcement_time():
    s = rebooked()
    a, b, c = s["settlements"]
    b["announced_at_ns"] = c["announced_at_ns"] = a["announced_at_ns"]
    s["orders"][0]["qty_e2"] = 200
    s["settlements"].reverse()
    assert attribute(check_section("account", s))["opportunities"][0]["settlement_id"] == f"{M}#3"
    a["announced_at_ns"] = b["announced_at_ns"] = c["announced_at_ns"]
    a["supersedes"] = c["settlement_id"]
    with pytest.raises(InputRejected, match="没有起点"):
        check_section("account", s)
