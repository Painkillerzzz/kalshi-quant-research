"""样本外入口的收样：盘口经可信入口取自同一份标准层，目标取自时点目录，分母不剔除缺失（G5-EVAL-25）。

每天一个市场 M，1 时差一分起有盘口，2 时买入，12 时收盘结算；可另有同一事件的市场 N。全部为合成数据。
"""

import json
from dataclasses import replace

import pytest
from test_book import EVIDENCE, Books, store  # noqa: F401 夹具
from test_outofsample import CASH, ENV, FREE, D, Fees, Fitted, H, Listing, S, World, experiment, go, member
from test_trading_export import RULES

from kqr.core.canonical import digest
from kqr.ledger.fees import terms_from_version
from kqr.replay.api import Decision
from kqr.replay.baselines import NeverTrade
from kqr.replay.engine import ReplayConfig
from kqr.replay.provenance import Unverified, replay_from_books
from kqr.replay.timeline import book_events
from kqr.research.experiment import Experiment, evidence_names
from kqr.research.export import Source
from kqr.research.outofsample import NO_TRADE, Completed, OutOfSample, Protocol
from kqr.research.registry import BlindRefused, Registry
from kqr.research.sample import SampleRule
from kqr.research.verdict import judge
from kqr.sim.evidence import Grade
from kqr.sim.venue import SimVenue

DAYS, AGE = range(7, 27), 30 * H
LEVELS = {"yes": [["0.4000", "4.00"]], "no": [["0.5000", "4.00"], ["0.4000", "4.00"]]}  # 卖一 0.50


def tape(names=("M",), skip=lambda name, day: False, at=lambda name, day: 1):
    """`skip` 的市场全程没有盘口；`at` 为当天第几时起决策看得到盘口，快照早一分钟到。"""
    t = Books().open(0, markets=tuple(f"{n}{d}" for n in names for d in DAYS))
    rows = sorted((d * 24 + at(n, d), f"{n}{d}") for n in names for d in DAYS if not skip(n, d))
    for seq, (hour, m) in enumerate(rows):
        t.snap(hour * 3600 - 60, seq + 1, m, levels=LEVELS)
    for n, (_, m) in enumerate(rows):  # 后续增量证明此前一直连续
        t.delta(28 * 86400, len(rows) + 1 + n, m, price="0.1000")
    return t


def catalog(names=("M",), reason=lambda name, day: None):
    """当天零时起已知，12 时收盘。同一天的市场属于同一事件。"""
    def edit(t, r):
        d = t // D
        return replace(r, members=tuple(member(f"{n}{d}", f"EV-M{d}", d * D + 12 * H, reason(n, d)) for n in names))
    return Listing(edit)


class Reader(Fitted):
    """每次决策都按 `age` 查询当天市场的盘口，再按计划下单。"""

    age, broken = AGE, False

    def decide(self, clock, state, account, params):
        if self.broken and clock.index == 3:
            raise RuntimeError("synthetic")
        state.as_of((ENV, "book", f"M{clock.now_ns // D}"), max_age_ns=self.age)
        return super().decide(clock, state, account, params)


class Lab:
    def __init__(self, books, names=("M",), change=lambda setup, parts: None):
        self.books, self.names, self.change = books, names, change

    def __call__(self, setup):
        w = World(fees=setup.fees)
        w.moves = [(replace(w.moves[0][0], amount_e6=setup.opening_cash_e6), setup.start_ns)]
        days = range(setup.start_ns // D, setup.end_ns // D)
        markets = [f"{n}{d}" for d in days for n in self.names]
        for d in days:
            w.order(f"o{d}", d * D + 2 * H, ticker=f"M{d}")
            w.settle(d * D + 12 * H, 10_000, f"M{d}")
        w.terms = terms_from_version(setup.fees.fee_as_of(ENV, "SYN", "E", setup.start_ns, setup.start_ns).value, 100)
        config = ReplayConfig(setup.environment, setup.start_ns, setup.decision_end_ns, setup.step_ns, setup.latency, setup.tie_policy, setup.seed, setup.params, setup.inputs, setup.code_version)
        strategy = NeverTrade() if setup.role == NO_TRADE else Reader(w.plan, config.decision_times(), setup.fit_cutoff_ns)
        parts = {"world": w, "strategy": strategy, "markets": markets, "age": AGE, "books": self.books, "record": lambda r: r}
        self.change(setup, parts)
        account, books = w.account(w), parts["books"]
        venue = lambda: SimVenue(data_environment=ENV, rules=lambda t, at: replace(RULES, close_ns=100 * D), grade=lambda t, at: Grade.C, model=setup.fill)  # noqa: E731
        until = setup.end_ns
        result, record = replay_from_books(config, books.root, books.manifest["books_sha256"], parts["markets"], until, w.events, {}, parts["strategy"], venue(), account, max_age_ns=parts["age"])
        events = [*w.events, *(e for m in parts["markets"] for e in book_events((ENV, m), books.window(m, setup.start_ns, until)[1]))]
        return Completed(account.book, account.facts, Source(result, config, tuple(events), venue(), lambda t, at: Grade.C, setup.fees), {}, parts["record"](record))


def gated(threshold="0.9", **kw):
    row = experiment().as_dict()
    row["criteria"] = [*(c for c in row["criteria"]), {"metric": "book_coverage", "op": "lt", "threshold": threshold, "effect": "reject", "scenario": "base"}]
    return Experiment.from_dict(row | kw)


@pytest.fixture
def registry(tmp_path):
    with Registry(tmp_path / "r.sqlite", sealed=tmp_path / "sealed") as r:
        yield r


def desk(registry, lab, names=("M",), e=None, listing=None, inputs=None, **kw):
    e = e or gated()
    registry.register(e)
    protocol = Protocol(**({"opening_cash_e6": CASH, "max_quote_age_ns": D, "group_of": lambda m: m.event_ticker, "group_rule": "event/1", "settlement_tail_ns": H, "max_listing_age_ns": D, "sample": SampleRule(AGE, False, EVIDENCE)} | kw))
    return OutOfSample(registry, e.experiment_id, lab, fees=Fees(FREE), inputs=inputs or {"book": lab.books.manifest["books_sha256"]}, protocol=protocol, catalog=listing or catalog(names))


def rejected(e, out):
    return "book_coverage@base" in judge(e, {o.scenario: o.metrics for o in out[:5]}, attempts=1).failed


def test_a_sample_is_taken_from_the_registered_books(registry, store):  # noqa: F811
    """每天 12 次决策在收盘之前，第一次尚无盘口：11/12。对照与候选同样核对。"""
    e = gated()
    out = go(desk(registry, Lab(store(tape())), e=e))
    m = out[0].metrics
    assert (m["book_coverage:total"], m["book_coverage:valid"], m["book_coverage:missing_markets"]) == ("24", "22", "0")
    assert float(m["book_coverage"]) == pytest.approx(11 / 12) and not rejected(e, out)
    assert out[0].report.daily_net_e6 == (500_000, 500_000)
    found = registry._bodies("finish")[0]["evidence"]
    assert {"book_record", "book_roster"} <= set(evidence_names(e, "base")) <= set(found) | {"ledger_digest"} and found["no_trade:book_roster"] == found["book_roster"] != found["book_record"]


def test_a_market_missing_all_along_stays_in_the_denominator(registry, store):  # noqa: F811
    """市场 N 目录里有，全程没有盘口。多腿策略缺一腿即整次无效。"""
    books, e = store(tape(("M", "N"), skip=lambda n, d: n == "N")), gated()
    out = go(desk(registry, Lab(books, ("M", "N")), ("M", "N"), e=e))
    m = out[0].metrics
    assert (m["book_coverage:total"], m["book_coverage:valid"], m["book_coverage:missing_markets"]) == ("48", "22", "2") and rejected(e, out)
    joint = go(desk(registry, Lab(books, ("M", "N")), ("M", "N"), e=e, sample=SampleRule(AGE, True, EVIDENCE)))[0].metrics
    assert joint["book_coverage:valid"] == "0" == joint["book_coverage"].rstrip("0").rstrip(".")
    with pytest.raises(Unverified, match="没有盘口窗口：N7"):  # 缺数据的市场也有空窗口，不给窗口即隐瞒
        go(desk(registry, Lab(books), ("M", "N"), e=e))
    assert "N7" in registry._bodies("finish")[-1]["failure"]


def test_legs_valid_at_different_times_do_not_count_as_joint(registry, store):  # noqa: F811
    """N 自 6 时才有盘口：单独计 11 + 6 次，共同有效 6 次、两腿各计。"""
    books = store(tape(("M", "N"), at=lambda n, d: 1 if n == "M" else 6))
    got = [go(desk(registry, Lab(books, ("M", "N")), ("M", "N"), sample=SampleRule(AGE, j, EVIDENCE)))[0].metrics["book_coverage:valid"] for j in (False, True)]
    assert got == ["34", "24"]


def test_a_stale_leg_is_not_valid(registry, store):  # noqa: F811
    """快照之后没有更新，龄期上限 2 小时：只有 1、2 时有效。"""
    def change(setup, parts):
        parts["age"] = 2 * H
        if setup.role != NO_TRADE:
            parts["strategy"].age = 2 * H
    e = gated()
    out = go(desk(registry, Lab(store(tape()), change=change), e=e, sample=SampleRule(2 * H, False, EVIDENCE)))
    assert (out[0].metrics["book_coverage:total"], out[0].metrics["book_coverage:valid"]) == ("24", "4") and rejected(e, out)


@pytest.mark.parametrize("joint, valid", [(False, "22"), (True, "0")])
def test_a_market_without_a_usable_definition_counts_against_the_sample(registry, store, joint, valid):  # noqa: F811
    books = store(tape(("M", "N")))
    listing = catalog(("M", "N"), lambda n, d: "needs_mapping" if n == "N" else None)
    m = go(desk(registry, Lab(books, ("M", "N")), listing=listing, sample=SampleRule(AGE, joint, EVIDENCE)))[0].metrics
    assert (m["book_coverage:total"], m["book_coverage:unusable"], m["book_coverage:valid"]) == ("48", "24", valid)


def forged(r):
    stated = {k: v for k, v in r.items() if k != "record_sha256"} | {"coverage": {m: [[0, rows[-1][1], True, None, None]] for m, rows in r["coverage"].items()}, "trace_sha256": "0" * 64}
    return stated | {"record_sha256": digest(stated)}


@pytest.mark.parametrize("change, match", [
    (lambda s, p: p.update(record=lambda r: None), "没有同源记录"),
    (lambda s, p: p.update(record=forged), "不属于这次运行"),
    (lambda s, p: p.update(record=lambda r: json.loads(json.dumps(r)) | {"coverage": {}}), "没有完好"),
    (lambda s, p: p.update(age=AGE + 1), "与登记的"),  # 记录用另一上限
    (lambda s, p: p.update(age=None), "与登记的"),
    (lambda s, p: setattr(p["strategy"], "age", D), "不一致"),  # 策略实际用另一上限
    (lambda s, p: setattr(p["strategy"], "age", None), "不一致"),
    (lambda s, p: setattr(p["strategy"], "broken", True), "出错"),
])  # fmt: skip
def test_a_run_that_is_not_a_sample_is_a_recorded_failure(registry, store, change, match):  # noqa: F811
    candidate = lambda s, p: None if s.role == NO_TRADE else change(s, p)  # noqa: E731
    with pytest.raises((Unverified, ValueError), match=match):
        go(desk(registry, Lab(store(tape()), change=candidate)))
    assert [r["status"] for r in registry._bodies("finish")] == ["failed"]


def test_the_control_run_must_be_a_sample_too(registry, store):  # noqa: F811
    with pytest.raises(Unverified, match="没有同源记录"):
        go(desk(registry, Lab(store(tape()), change=lambda s, p: p.update(record=lambda r: None) if s.role == NO_TRADE else None)))


def test_an_order_in_a_market_that_never_had_a_book_voids_the_run(registry, store):  # noqa: F811
    with pytest.raises(Unverified, match="不在目标市场之内"):
        go(desk(registry, Lab(store(tape(skip=lambda n, d: d == 8)))))


def test_a_catalog_without_open_markets_gives_no_sample(registry, store):  # noqa: F811
    with pytest.raises(Unverified, match="没有未收盘的市场"):
        go(desk(registry, Lab(store(tape())), listing=Listing()))


def test_books_built_from_other_raw_records_are_refused(registry, store):  # noqa: F811
    with pytest.raises(Unverified, match="输入证据"):
        go(desk(registry, Lab(store(tape())), sample=SampleRule(AGE, False, "0" * 64)))
    with pytest.raises(ValueError, match="原始输入"):
        SampleRule(AGE, False, "e")


def test_another_set_of_books_is_refused(registry, store):  # noqa: F811
    """登记一份标准层，回放用另一份。"""
    a, b = store(tape()), store(tape(at=lambda n, d: 3))
    with pytest.raises(Unverified, match="标准层"):
        go(desk(registry, Lab(a), inputs={"book": b.manifest["books_sha256"]}))


def test_the_blind_is_gated_without_revealing_numbers(registry, store, tmp_path):  # noqa: F811
    """滚动测试合格而盲测段缺半数盘口：只回否决结论。"""
    lab = Lab(store(tape(at=lambda n, d: 1 if d < 15 else 2)))
    d = desk(registry, lab, e=gated("0.9"))
    go(d)
    verdict = d.blind({"size": "100"}, seed=1, code_commit="c" * 40)
    assert verdict.outcome == "rejected" and "book_coverage@base" in verdict.failed
    assert "book_coverage" not in json.dumps([r.get("metrics") for r in registry._bodies("finish") if r.get("phase") == "blind"])


@pytest.mark.parametrize("kw", [
    {"sample": None}, {"e": experiment()}, {"e": gated("0")}, {"max_listing_age_ns": None}, {"inputs": {"x": "1"}}, {"inputs": {"book": "1" * 63}},
])  # fmt: skip
def test_the_rule_threshold_catalog_and_books_are_registered_together(registry, store, kw):  # noqa: F811
    with pytest.raises(ValueError, match="收样"):
        desk(registry, Lab(store(tape())), **kw)


def test_the_rule_is_part_of_the_protocol():
    base = {"opening_cash_e6": CASH, "max_quote_age_ns": D, "group_of": None, "group_rule": "x"}
    rules = None, SampleRule(AGE, False, "0" * 64), SampleRule(AGE, False, EVIDENCE), SampleRule(AGE, True, EVIDENCE), SampleRule(AGE + 1, False, EVIDENCE)
    assert len({Protocol(**base, sample=r).digest for r in rules}) == 5
    for bad in (0, -1, 1.5, True):
        with pytest.raises((ValueError, TypeError)):
            SampleRule(bad, False, EVIDENCE)
