"""样本外入口的收样：盘口经可信入口取自同一份标准层，目标取自时点目录，分母不剔除缺失（G5-EVAL-25）。

每天一个市场 M，1 时差一分起有盘口，2 时买入，12 时收盘结算；可另有同一事件的市场 N。全部为合成数据。
"""

import json
from collections import Counter
from dataclasses import replace

import pytest
from replay_stubs import StubRules
from test_book import Books
from test_outofsample import CASH, ENV, FREE, D, Fees, Fitted, H, Listing, S, World, answer, cases, experiment, go, judged, member
from test_quality import plan
from test_trading_export import RULES

from kqr.book.build import main as build_books
from kqr.book.build import write_books
from kqr.book.origin import Origin
from kqr.book.store import BookStore, StoreInvalid
from kqr.build import build
from kqr.core.canonical import digest, is_sha256
from kqr.data.hindsight import LabelRow
from kqr.data.vault import Vault, write_labels
from kqr.ingest.segments import SegmentStore
from kqr.ledger.book import Book
from kqr.ledger.fees import terms_from_version
from kqr.ledger.types import CancelRequested, CashMove, Determination, SettlementPaid
from kqr.replay.api import Decision, Event, Kind, Tier
from kqr.replay.baselines import NeverTrade
from kqr.replay.engine import ReplayConfig
from kqr.replay.provenance import Unverified, replay_from_books
from kqr.replay.timeline import book_events
from kqr.research.experiment import Experiment, evidence_names, missing_evidence, required_scenarios
from kqr.research.export import Source
from kqr.research.outofsample import NO_TRADE, Completed, OutOfSample, Protocol
from kqr.research.registry import BlindRefused, Registry
from kqr.research.sample import SampleRule
from kqr.research.settlements import SettlementMismatch, check_content, reconcile
from kqr.research.verdict import judge
from kqr.sim.evidence import Grade
from kqr.sim.venue import SimVenue

@pytest.fixture(autouse=True, scope="module")
def rows_read_once():
    """每次回放都新开一个库，逐分区重读同样的内容。打开时已逐文件核对摘要，清单摘要即确定全部内容，所以同一份库的行在本文件内只读一次。"""
    real, kept = BookStore._read, {}

    def read(self, table, column, value):
        key = self.manifest["books_sha256"], table, column, value
        if key not in kept:
            kept[key] = real(self, table, column, value)
        return list(kept[key])  # 库只读取各行，不改写

    with pytest.MonkeyPatch.context() as m:
        m.setattr(BookStore, "_read", read)
        yield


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
        if self.broken and clock.decision_index == 3:
            raise RuntimeError("synthetic")
        state.as_of((ENV, "book", f"M{clock.now_ns // D}"), max_age_ns=self.age)
        return super().decide(clock, state, account, params)


class OpenRules(StubRules):
    """各市场一直开放，没有规则变更。"""

    def rules(self, ticker, at_ns):
        return replace(RULES, close_ns=100 * D) if ticker in self.tickers else None

    def unusable(self, ticker, at_ns):
        return None if ticker in self.tickers else "unknown"

    def graded(self, grade):
        return grade


class Recorded:
    """运行结束时交出账本与全部事实，见 RecordedAccount。其余原样转交。"""

    def __init__(self, inner):
        self._inner, self.ledger = inner, inner.book

    def facts(self):
        return self._inner.facts

    def __getattr__(self, name):
        return getattr(self._inner, name)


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
        parts = {"world": w, "strategy": strategy, "markets": markets, "age": AGE, "books": self.books, "record": lambda r: r, "rules": OpenRules(*markets), "account": Recorded, "told": lambda book, facts: (book, facts)}
        parts["again"] = parts["rules"]
        self.change(setup, parts)
        account, books = w.account(w), parts["books"]
        venue = lambda rules: SimVenue.from_contracts(rules, lambda t, at: Grade.C, model=setup.fill)  # noqa: E731
        until = setup.end_ns
        result, record = replay_from_books(config, books.root, books.manifest["books_sha256"], parts["markets"], until, w.events, {}, parts["strategy"], venue(parts["rules"]), parts["account"](account), max_age_ns=parts["age"])
        events = [*w.events, *(e for m in parts["markets"] for e in book_events((ENV, m), books.window(m, setup.start_ns, until)[1]))]
        return Completed(*parts["told"](account.book, account.facts), Source(result, config, tuple(events), venue(parts["again"]), lambda t, at: Grade.C, setup.fees), {}, parts["record"](record))


def gated(threshold="0.9", **kw):
    row = experiment().as_dict()
    row["criteria"] = [*(c for c in row["criteria"]), {"metric": "book_coverage", "op": "lt", "threshold": threshold, "effect": "reject", "scenario": "base"}]
    return Experiment.from_dict(row | kw)


def recorded(root, tape):
    """封存的原始段与同一批段的质量报告。"""
    root.mkdir()
    with SegmentStore(root / "raw", environment="synthetic") as s:
        for row in tape.rows:
            s.append({k: v for k, v in row.items() if k not in ("ingest_seq", "raw_ref", "environment")})
    (root / "quality.json").write_text(json.dumps(build(root / "raw", plan(28 * 86400, markets=("M7",)))), encoding="utf-8")
    return Origin(root / "raw", root / "quality.json", root / "books")


class Stored(BookStore):
    """由封存的原始段构建的盘口库，附三样来源的位置。"""

    def __init__(self, origin):
        super().__init__(origin.books)
        self.origin = origin

    def rule(self, age=AGE, joint=False, **kw):
        q = json.loads(self.origin.report.read_text(encoding="utf-8"))
        return SampleRule(**{"max_age_ns": age, "joint": joint, "evidence_sha256": q["evidence_sha256"], "quality_sha256": q["build_sha256"]} | kw)


@pytest.fixture
def store(tmp_path):
    n = iter(range(100))

    def make(tape):
        origin = recorded(tmp_path / str(next(n)), tape)
        assert build_books(["--data-dir", str(origin.data_dir), "--out", str(origin.books)]) == 0
        return Stored(origin)
    return make


@pytest.fixture
def registry(tmp_path):
    with Registry(tmp_path / "r.sqlite", sealed=tmp_path / "sealed") as r:
        yield r


class Settled:
    """标签库。每天 12 时公布 YES；`edit` 改写各行，`asked` 留下每次索取的截止时刻。"""

    def __init__(self, edit=lambda rows: rows):
        self.edit, self.asked = edit, []

    def settlements(self, environment, tickers, known_by_ns):
        self.asked.append(known_by_ns)
        rows = self.edit([label(d) for d in range(30)])
        return {t: found for t in tickers if (found := tuple(r for r in rows if r.ticker == t and r.available_at_ns <= known_by_ns))}


def label(day, value=10_000, revision=0, at=None, evidence="ev-r", ticker=None, **kw):
    at = day * D + 12 * H if at is None else at
    result = {10_000: "yes", 0: "no", None: None}.get(value, "scalar")
    return LabelRow(ENV, f"EV-{ticker or f'M{day}'}", ticker or f"M{day}", revision, "synthetic", result, value, None, None if value is None else at, (evidence,), "V1", at, **kw)


def desk(registry, lab, names=("M",), e=None, listing=None, inputs=None, origin=None, labels=None, **kw):
    e = e or gated()
    registry.register(e)
    protocol = Protocol(**({"opening_cash_e6": CASH, "max_quote_age_ns": D, "group_of": lambda m: m.event_ticker, "group_rule": "event/1", "settlement_tail_ns": H, "max_listing_age_ns": D, "sample": lab.books.rule()} | kw))
    return OutOfSample(registry, e.experiment_id, lab, fees=Fees(FREE), inputs=inputs or {"book": lab.books.manifest["books_sha256"]}, protocol=protocol, catalog=listing or catalog(names), origin=origin or (protocol.sample and lab.books.origin), labels=labels or (protocol.sample and Settled()))


def rejected(e, out):
    return "book_coverage@base" in judge(e, {o.scenario: o.metrics for o in out[:5]}, attempts=1).failed


def test_a_sample_is_taken_from_the_registered_books(registry, store):
    """每天 12 次决策在收盘之前，第一次尚无盘口：11/12。对照与候选同样核对。"""
    e = gated()
    out = go(desk(registry, Lab(store(tape())), e=e))
    m = out[0].metrics
    assert (m["book_coverage:total"], m["book_coverage:valid"], m["book_coverage:missing_markets"]) == ("24", "22", "0")
    assert (m["book_coverage:orders"], m["book_coverage:orders_invalid"], m["trade_reads"]) == ("2", "0", "0")
    assert float(m["book_coverage"]) == pytest.approx(11 / 12) and not rejected(e, out)
    assert out[0].report.daily_net_e6 == (500_000, 500_000)
    found = registry._bodies("finish")[0]["evidence"]
    assert {"book_record", "book_roster"} <= set(evidence_names(e, "base")) <= set(found) | {"ledger_digest"} and found["no_trade:book_roster"] == found["book_roster"] != found["book_record"]


def test_a_market_missing_all_along_stays_in_the_denominator(registry, store):
    """市场 N 目录里有，全程没有盘口。多腿策略缺一腿即整次无效。"""
    books, e = store(tape(("M", "N"), skip=lambda n, d: n == "N")), gated()
    out = go(desk(registry, Lab(books, ("M", "N")), ("M", "N"), e=e))
    m = out[0].metrics
    assert (m["book_coverage:total"], m["book_coverage:valid"], m["book_coverage:missing_markets"]) == ("48", "22", "2") and rejected(e, out)
    joint = go(desk(registry, Lab(books, ("M", "N")), ("M", "N"), e=e, sample=books.rule(joint=True)))[0].metrics
    assert joint["book_coverage:valid"] == "0" == joint["book_coverage"].rstrip("0").rstrip(".")
    with pytest.raises(Unverified, match="没有盘口窗口：N7"):  # 缺数据的市场也有空窗口，不给窗口即隐瞒
        go(desk(registry, Lab(books), ("M", "N"), e=e))
    assert "N7" in registry._bodies("finish")[-1]["failure"]


@pytest.mark.parametrize("joint, valid", [(False, "44"), (True, "0")])
def test_a_leg_of_unknown_event_leaves_no_event_proven_complete(registry, store, joint, valid):
    """G5-EVAL-150-01：X 归属不明，可能是任何一个事件缺的那条腿。要求各腿共同有效时，当时的事件都不算有效。"""
    def edit(t, r):
        d = t // D
        return replace(r, members=tuple(member(f"{n}{d}", event and f"{event}{d}", d * D + 12 * H, None if event else "conflict") for n, event in (("M", "EV-M"), ("N", "EV-N"), ("X", None))))
    books = store(tape(("M", "N")))
    m = go(desk(registry, Lab(books, ("M", "N")), listing=Listing(edit), sample=books.rule(joint=joint)))[0].metrics
    assert (m["book_coverage:total"], m["book_coverage:unusable"], m["book_coverage:valid"]) == ("72", "24", valid)


class Shrinking(Listing):
    """第 `after` 次问到同一时刻起，不再提市场 N。"""

    def __init__(self, after):
        full, short = catalog(("M", "N")), catalog(("M",))
        self.asked = Counter()
        super().__init__(lambda t, r: (full if self.asked[t] <= after else short).edit(t, r))

    def roster_as_of(self, environment, series, t, **kw):
        self.asked[t] += 1
        return super().roster_as_of(environment, series, t, **kw)


@pytest.mark.parametrize("after", [1, 2, 3], ids=["只有对照见到", "压力情景漏掉", "较后的情景漏掉"])
def test_every_role_and_scenario_shares_one_frozen_roster(registry, store, tmp_path, after):
    """G5-EVAL-150-02：N 全程没有盘口，两者都有窗口。目录前后回答不同，也不能把 22/48 变成 22/24 而跨过门槛。"""
    books, e = store(tape(("M", "N"), skip=lambda n, d: n == "N")), gated()
    listing = Shrinking(after)
    d = desk(registry, Lab(books, ("M", "N")), e=e, listing=listing)
    out = go(d)
    assert {(o.metrics["book_coverage:total"], o.metrics["book_coverage:valid"]) for o in out} == {("48", "22")} and rejected(e, out)
    for fold in (0, 1):
        found = [r["evidence"] for r in registry._bodies("finish") if r["fold"] == fold]
        assert len({x[k] for x in found for k in ("book_roster", "no_trade:book_roster")}) == 1
    verdict = d.blind({"size": "100"}, seed=1, code_commit="c" * 40)
    assert verdict.outcome == "rejected" and "book_coverage@base" in verdict.failed
    (sealed,) = [json.loads(p.read_text(encoding="utf-8")) for p in (tmp_path / "sealed").iterdir()]
    assert len({x[k] for x in sealed["evidence"].values() for k in ("book_roster", "no_trade:book_roster")}) == 1
    assert set(listing.asked.values()) == {1}


def test_the_sample_evidence_is_required_of_every_scenario_and_the_control():
    """G5-EVAL-150-02：收样时，每个必跑情景与对照的两项摘要缺一项都不完整。"""
    e = gated()
    for s in required_scenarios(e):
        full = dict.fromkeys(evidence_names(e, s), "a" * 64)
        for name in ("book_record", "book_roster", "settlements", "no_trade:book_record", "no_trade:book_roster", "no_trade:settlements"):
            assert missing_evidence(e, s, {k: v for k, v in full.items() if k != name}) == (name,)
    assert not [n for n in evidence_names(experiment(), "base") if "book" in n]


def test_legs_valid_at_different_times_do_not_count_as_joint(registry, store):
    """N 自 6 时才有盘口：单独计 11 + 6 次，共同有效 6 次、两腿各计。"""
    books = store(tape(("M", "N"), at=lambda n, d: 1 if n == "M" else 6))
    got = [go(desk(registry, Lab(books, ("M", "N")), ("M", "N"), sample=books.rule(joint=j)))[0].metrics["book_coverage:valid"] for j in (False, True)]
    assert got == ["34", "24"]


def test_a_stale_leg_is_not_valid(registry, store):
    """快照之后没有更新，龄期上限 2 小时：只有 1、2 时有效。"""
    def change(setup, parts):
        parts["age"] = 2 * H
        if setup.role != NO_TRADE:
            parts["strategy"].age = 2 * H
    e = gated()
    books = store(tape())
    out = go(desk(registry, Lab(books, change=change), e=e, sample=books.rule(2 * H)))
    assert (out[0].metrics["book_coverage:total"], out[0].metrics["book_coverage:valid"]) == ("24", "4") and rejected(e, out)


@pytest.mark.parametrize("joint, valid", [(False, "22"), (True, "0")])
def test_a_market_without_a_usable_definition_counts_against_the_sample(registry, store, joint, valid):
    books = store(tape(("M", "N")))
    listing = catalog(("M", "N"), lambda n, d: "needs_mapping" if n == "N" else None)
    m = go(desk(registry, Lab(books, ("M", "N")), listing=listing, sample=books.rule(joint=joint)))[0].metrics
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
def test_a_run_that_is_not_a_sample_is_a_recorded_failure(registry, store, change, match):
    candidate = lambda s, p: None if s.role == NO_TRADE else change(s, p)  # noqa: E731
    with pytest.raises((Unverified, ValueError), match=match):
        go(desk(registry, Lab(store(tape()), change=candidate)))
    assert [r["status"] for r in registry._bodies("finish")] == ["failed"]


def test_the_control_run_must_be_a_sample_too(registry, store):
    with pytest.raises(Unverified, match="没有同源记录"):
        go(desk(registry, Lab(store(tape()), change=lambda s, p: p.update(record=lambda r: None) if s.role == NO_TRADE else None)))


def test_an_order_in_a_market_that_never_had_a_book_voids_the_run(registry, store):
    with pytest.raises(Unverified, match="不在目标市场之内"):
        go(desk(registry, Lab(store(tape(skip=lambda n, d: d == 8)))))


def planned(edit):
    """改写下单计划：edit 收到 (世界, 原有意图)，写入新的计划。"""
    def change(setup, parts):
        w = parts["world"]
        before, w.plan = [x for xs in w.plan.values() for x in xs], {}
        edit(w, before)
        if setup.role != NO_TRADE:
            parts["strategy"] = Reader(w.plan, range(setup.start_ns, setup.decision_end_ns, setup.step_ns), setup.fit_cutoff_ns)
    return change


@planned
def no_orders(w, before):
    pass


def usable(hours):
    """偶数日的市场 M 只在 `hours` 里有可用的定义。每轮两天，恰有一天如此。"""
    def edit(t, r):
        d, h = t // D, t % D // H
        return replace(r, members=(member(f"M{d}", f"EV-M{d}", d * D + 12 * H, "needs_mapping" if d % 2 == PARITY and h not in hours else None),))
    return Listing(edit)


PARITY = 1  # 首轮测试段自奇数日开始


@pytest.mark.parametrize("book, hours", [
    (1, [0]),  # 定义只在零时可用，盘口自 1 时才有：从无一次同时合格
    (13, range(24)),  # 收盘之后才有盘口
    (1, [0, 1]),  # 1 时同时合格，2 时下单时定义已不可用
], ids=["错开", "收盘后", "下单时不可用"])  # fmt: skip
def test_an_order_needs_a_usable_definition_and_a_book_at_the_same_decisions(registry, store, book, hours):
    """G5-EVAL-150-03：整次拒收并留下失败；没有下单的，照常留在分母。"""
    books, e = store(tape(at=lambda n, d: book if d % 2 == PARITY else 1)), gated("0.4")
    with pytest.raises(Unverified, match="目标市场之内|可用的定义"):
        go(desk(registry, Lab(books), e=e, listing=usable(hours)))
    assert [r["status"] for r in registry._bodies("finish")] == ["failed"]
    m = go(desk(registry, Lab(books, change=no_orders), e=e, listing=usable(hours)))[0].metrics
    never = len(hours) != 2
    assert (m["book_coverage:total"], m["book_coverage:valid"], m["book_coverage:missing_markets"]) == ("24", "11" if never else "12", str(int(never)))


def test_a_window_without_one_valid_decision_is_a_sample_of_nothing(registry, store):
    """全程没有盘口也没有下单：覆盖率为零，由门槛否决，不是运行失败。"""
    books, e = store(tape(("M", "Z"), skip=lambda n, d: n == "M")), gated()
    out = go(desk(registry, Lab(books, change=no_orders), e=e))
    assert (out[0].metrics["book_coverage:total"], out[0].metrics["book_coverage:missing_markets"]) == ("24", "2") and rejected(e, out)


def test_a_window_without_one_usable_definition_is_a_sample_of_nothing(registry, store):
    listing, e = catalog(("M",), lambda n, d: "needs_mapping"), gated()
    out = go(desk(registry, Lab(store(tape()), change=no_orders), e=e, listing=listing))
    assert (out[0].metrics["book_coverage:total"], out[0].metrics["book_coverage:unusable"]) == ("24", "24") and rejected(e, out)
    with pytest.raises(Unverified, match="目标市场之内"):
        go(desk(registry, Lab(store(tape())), e=e, listing=listing))


def test_an_order_at_the_last_valid_decision_may_finish_afterwards(registry, store):
    """11 时是收盘前最后一次决策，也只有这一次同时合格；回报在其后到达。"""
    @planned
    def late(w, before):
        for x in before:
            w.order(x.intent_id, x.decided_at_ns + 9 * H, ticker=x.market.ticker)
    books = store(tape(at=lambda n, d: 11))
    m = go(desk(registry, Lab(books, change=late), listing=usable([11])))[0]
    assert (m.metrics["book_coverage:valid"], m.metrics["book_coverage:missing_markets"]) == ("2", "0") and len([x for x in m.report.daily_net_e6 if x]) == 2


def test_an_open_order_may_be_cancelled_after_its_definition_turns_unusable(registry, store):
    """2 时挂单，3 时起定义不可用，4 时撤单：撤单与终结不算新的开仓。"""
    @planned
    def rest(w, before):
        for x in before:
            w.order(x.intent_id, x.decided_at_ns, limit=4500, ticker=x.market.ticker, tif="gtc", until=x.decided_at_ns + 8 * H)
            w.plan[x.decided_at_ns + 2 * H] = [CancelRequested(ENV, x.intent_id, "s")]
    m = go(desk(registry, Lab(store(tape()), change=rest), e=gated("0.4"), listing=usable([0, 1, 2])))[0]
    assert m.metrics["book_coverage:valid"] == "13" and m.report.daily_net_e6 == (0, 0)


def test_a_catalog_without_open_markets_gives_no_sample(registry, store):
    with pytest.raises(Unverified, match="没有未收盘的市场"):
        go(desk(registry, Lab(store(tape())), listing=Listing()))


def test_registered_digests_must_all_match_the_stored_evidence(registry, store):
    books = store(tape())
    for kw, match in (({"evidence_sha256": "0" * 64}, "输入证据"), ({"quality_sha256": "0" * 64}, "质量报告")):
        with pytest.raises(StoreInvalid, match=match):
            desk(registry, Lab(books), sample=books.rule(**kw))
        with pytest.raises(ValueError, match="摘要"):
            books.rule(**dict.fromkeys(kw, "e"))
    assert registry._bodies("begin") == []


def test_books_from_other_records_claiming_the_same_evidence_are_refused(registry, store, tmp_path):
    """G2-125-02：两份不同的输入声明同一证据。库、摘要与登记都自洽，只有由原始段重建才看得出。"""
    honest = store(tape())
    claimed = {k: honest.manifest[k] for k in ("segments", "evidence_sha256")}
    for n, rows in enumerate((tape(at=lambda name, d: 3).rows, tape(skip=lambda name, d: d == 9).rows)):
        write_books(rows, tmp_path / f"f{n}", inputs=claimed)
        fake = Stored(replace(honest.origin, books=tmp_path / f"f{n}"))
        assert fake.manifest["evidence_sha256"] == honest.manifest["evidence_sha256"]
        with pytest.raises(StoreInvalid, match="重建的结果不同"):
            desk(registry, Lab(fake))
    assert registry._bodies("begin") == []


def test_a_report_or_segments_of_another_recording_are_refused(registry, store):
    a, b = store(tape()), store(tape(at=lambda n, d: 3))
    for origin in (replace(a.origin, report=b.origin.report), replace(a.origin, data_dir=b.origin.data_dir), replace(a.origin, books=b.origin.books)):
        with pytest.raises(StoreInvalid):
            desk(registry, Lab(a), origin=origin)
    changed = json.loads(a.origin.report.read_text(encoding="utf-8")) | {"damaged": ["x"]}
    a.origin.report.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(StoreInvalid, match="质量报告"):
        desk(registry, Lab(a))


def test_another_set_of_books_is_refused(registry, store):
    """登记一份标准层，回放用另一份。"""
    a, b = store(tape()), store(tape(at=lambda n, d: 3))
    with pytest.raises(Unverified, match="标准层"):
        go(desk(registry, Lab(a, change=lambda s, p: p.update(books=b))))


def test_a_consistent_record_left_by_an_older_rule_is_refused(registry, store):
    """记录与运行成对、摘要自洽，但覆盖不是现行算法所得：把尚无盘口的第一次也算有效。"""
    def older(r):
        body = {k: v for k, v in r.items() if k != "record_sha256"} | {"coverage": {m: [[0, rows[-1][1], True, None, None, None]] for m, rows in r["coverage"].items()}}
        return body | {"record_sha256": digest(body)}
    with pytest.raises(Unverified, match="重算的结果不符"):
        go(desk(registry, Lab(store(tape()), change=lambda s, p: p.update(record=older))))


def halted(edit=None, record=lambda r: r):
    """奇数日的市场自零时起停牌，全程不恢复，盘口照常。"""
    def change(setup, parts):
        w = parts["world"]
        days = [d for d in range(setup.start_ns // D, setup.end_ns // D) if d % 2 == PARITY]
        w.events += [Event("status", d, Kind.MARKET_HALT, (ENV, f"M{d}"), d * D, 1, d * D, Tier.V1, f"halt-{d}") for d in days]
        if edit:
            edit(setup, parts)
        parts["record"] = record
    return change


def open_all_along(r):
    """改成全程可以撮合，并更新记录摘要。"""
    body = {k: v for k, v in r.items() if k != "record_sha256"} | {"venue_coverage": {m: [[0, rows[-1][1], None]] for m, rows in r["venue_coverage"].items()}}
    return body | {"record_sha256": digest(body)}


def test_a_halted_market_stays_in_the_denominator_and_its_record_is_rebuilt(registry, store):
    """G4-142-05：没有委托时，运行记录看不出停牌。须由入口重建撮合状态，与同源记录比对。"""
    books, e = store(tape()), gated("0.4")
    m = go(desk(registry, Lab(books, change=halted(no_orders)), e=e))[0].metrics
    assert (m["book_coverage:total"], m["book_coverage:valid"], m["book_coverage:missing_markets"]) == ("24", "11", "1")
    with pytest.raises(Unverified, match="重建的结果不符"):
        go(desk(registry, Lab(books, change=halted(no_orders, open_all_along)), e=e))
    with pytest.raises(Unverified, match="目标市场之内"):  # 停牌期间下了单
        go(desk(registry, Lab(books, change=halted()), e=e))
    assert [r["status"] for r in registry._bodies("finish")][-2:] == ["failed"] * 2


def test_orders_sent_while_the_book_was_invalid_are_counted(registry, store):
    def halt(setup, parts):
        parts["world"].event(7 * D + 3 * H // 2, Kind.MARKET_HALT, None, "M7", stream="status")  # 1 时有效，2 时下单已停牌
    m = go(desk(registry, Lab(store(tape()), change=halt), e=gated("0.4")))[0].metrics
    assert (m["book_coverage:valid"], m["book_coverage:orders"], m["book_coverage:orders_invalid"]) == ("12", "2", "1")


def test_the_rebuilt_venue_must_state_the_same_rules(registry, store):
    def change(setup, parts):
        parts["again"] = OpenRules(*parts["markets"])
        parts["again"].edge = "early"
    with pytest.raises(Unverified, match="规则来源"):
        go(desk(registry, Lab(store(tape()), change=change)))


def test_the_blind_is_gated_without_revealing_numbers(registry, store, tmp_path):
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
def test_the_rule_threshold_catalog_and_books_are_registered_together(registry, store, kw):
    with pytest.raises(ValueError, match="收样"):
        desk(registry, Lab(store(tape())), **kw)


def test_the_coverage_gate_must_be_a_rejection(registry, store):
    """G5-EVAL-150-04：其余晋级与否决条款齐全，只把收样门槛写成晋级条件，低覆盖就只会是“未达到”而不是否决。"""
    row = gated().as_dict()
    row["criteria"][-1] |= {"op": "ge", "effect": "promote"}
    soft = Experiment.from_dict(row)
    with pytest.raises(ValueError, match="否决"):
        desk(registry, Lab(store(tape())), e=soft)
    assert registry._bodies("begin") == []


@pytest.mark.parametrize("threshold, outcome", [("0.5", False), ("0.500000001", True)])
def test_coverage_equal_to_the_threshold_is_not_rejected(registry, store, threshold, outcome):
    """两天分别自 5 时与 7 时起有盘口，12 时收盘：7 + 5 次，恰为 12/24。"""
    e = gated(threshold)
    books = store(tape(at=lambda n, d: 5 + 2 * (d % 2)))
    out = go(desk(registry, Lab(books, change=no_orders), e=e))
    assert rejected(e, out) is outcome


def covered(metric, good, total, threshold, op, shown):
    """只看一条覆盖率否决条款：shown 为取舍后的展示值。"""
    row = (gated() if metric == "book_coverage" else experiment()).as_dict()
    row["criteria"] = [c for c in row["criteria"] if c["metric"] != metric] + [{"metric": metric, "op": op, "threshold": threshold, "effect": "reject", "scenario": "base"}]
    part = {"book_coverage": "valid", "coverage": "shared"}[metric]
    return f"{metric}@base" in judge(Experiment.from_dict(row), {"base": {metric: shown, f"{metric}:{part}": str(good), f"{metric}:total": str(total)}}, attempts=1).failed


@pytest.mark.parametrize("metric", ["book_coverage", "coverage"])
@pytest.mark.parametrize("good, total, threshold, op, shown, hit", [
    (16, 24, "0.666666666667", "lt", "0.666666666667", True),  # 展示值恰等于门槛，实际更小
    (8, 24, "0.333333333333", "le", "0.333333333333", False),  # 反向：实际略大于门槛
    (12, 24, "0.5", "lt", "0.500000000000", False),
    (12, 24, "0.5", "le", "0.500000000000", True),
])  # fmt: skip
def test_coverage_is_judged_on_the_counts_not_the_rounded_text(metric, good, total, threshold, op, shown, hit):
    """G5-EVAL-150-05。"""
    assert covered(metric, good, total, threshold, op, shown) is hit


def only(day, *rows):
    return lambda every: [r for r in every if r.ticker != f"M{day}"] + list(rows)


@pytest.mark.parametrize("edit", [
    only(7, label(7, 0)),  # 结果相反
    only(7, label(7, 4000)),  # 支付不同
    only(7, label(7, at=7 * D + 12 * H + 1)),  # 可知时刻相差 1 ns
    only(7, label(7, evidence="other")),  # 证据不是同一份
    only(7),  # 标签库没有，回放却有
    only(7, label(7), label(7, 0, 1, 7 * D + 13 * H)),  # 段内已有更正，回放漏掉
    only(7, label(7), label(7, None, 1, 7 * D + 13 * H, reason="withdrawn")),  # 段内已撤回
])  # fmt: skip
def test_replayed_settlements_must_be_those_of_the_vault(registry, store, edit):
    """盈亏与评分都由回放中的结算得出。接入方给出自洽但不同的结算，逐笔对账发现不了。"""
    with pytest.raises(SettlementMismatch, match="M7"):
        go(desk(registry, Lab(store(tape())), labels=Settled(edit)))
    assert registry._bodies("finish")[-1]["status"] == "failed"


def test_a_settlement_left_out_of_the_replay_is_found(registry, store):
    def drop(setup, parts):
        w = parts["world"]
        w.events = [x for x in w.events if x.entity[1] != "M7" or x.kind not in (Kind.RESULT, Kind.FUNDS_AVAILABLE)]
    with pytest.raises(SettlementMismatch, match="M7"):
        go(desk(registry, Lab(store(tape()), change=drop)))


def test_markets_settled_before_the_window_need_not_be_replayed(registry, store):
    """目录一直列着早已结算的市场，预热事件也可能提到它，都与本段无关。"""
    def edit(t, r):
        return replace(r, members=(*r.members, member("M1", "EV-M1", D + 12 * H)))
    daily = catalog()
    def warm(setup, parts):
        parts["world"].event(2 * D, Kind.MARKET_CLOSE, None, "M2", stream="old")
    go(desk(registry, Lab(store(tape()), change=warm), listing=Listing(lambda t, r: edit(t, daily.edit(t, r)))))


def test_one_revision_replayed_with_two_payouts_is_refused():
    at = 7 * D + 12 * H
    told = [Event("life", n, Kind.RESULT, (ENV, "M7"), at, 1, at, Tier.V1, "ev-r", Determination(ENV, "M7", 0, value, at, "ev-r")) for n, value in enumerate((10_000, 0))]
    assert is_sha256(reconcile(told[:1] * 2, Settled(), ENV, ["M7"], 7 * D, 8 * D).sha256)
    with pytest.raises(SettlementMismatch, match="M7"):
        reconcile(told, Settled(), ENV, ["M7"], 7 * D, 8 * D)


def result(at=7 * D + 12 * H, outer="ev-r", inner="ev-r", value=10_000):
    return Event("life", 1, Kind.RESULT, (ENV, "M7"), at, 1, at, Tier.V1, outer, Determination(ENV, "M7", 0, value, at, inner))


@pytest.mark.parametrize("told", [
    [result(outer="other")], [result(inner="other")],  # 两处标识只对了一处
    [result(outer="ev-owner", inner="ev-owner")],  # 归属目录页每一版都引用，说明不了是哪一版
    [result(), result(outer="other")],  # 同刻另有一条依据不同
    [result(), result(7 * D + 12 * H - 1)],  # 更早的一条排在后面
])  # fmt: skip
def test_the_replayed_settlement_must_cite_what_gave_the_result(told):
    labels = Settled(only(7, replace(label(7), evidence_ids=("ev-r", "ev-owner"))))
    assert is_sha256(reconcile([result(), result(7 * D + 13 * H, "later", "later")], labels, ENV, ["M7"], 7 * D, 8 * D).sha256)  # 其后的重复观测不改变首次
    with pytest.raises(SettlementMismatch, match="M7"):
        reconcile(told, labels, ENV, ["M7"], 7 * D, 8 * D)


def misfiled(kind, at=7 * D + 13 * H, ticker="M7", body=None, inner="M7", env=ENV, evidence="ev-r"):
    """第 1 版改判为 NO，种类、市场、环境或证据与内容不符，其后照常到账。标签库只有第 0 版。"""
    def change(w):
        w.event(at, kind, body or Determination(env, inner, 1, 0, at, "ev-r"), ticker, stream="life", evidence=evidence)
        w.event(at + 1, Kind.FUNDS_AVAILABLE, SettlementPaid(ENV, "M7", 1, at + 1, "ev-p"), "M7", stream="life", evidence="ev-p")
    return change


PAID = SettlementPaid(ENV, "M7", 0, 7 * D + 13 * H, "ev-r")


@pytest.mark.parametrize("edit", [
    misfiled(Kind.FUNDS_AVAILABLE), misfiled(Kind.FEE_CORRECTION), misfiled(Kind.MARKET_HALT),  # 结果记在别的种类下
    misfiled(Kind.RESULT, body=PAID), misfiled(Kind.RESULT, body=CashMove(ENV, "x", "adjustment", 0, 100, "ev-r")), misfiled(Kind.RESULT, body={"yes_value_e4": 0}),  # 结果事件里是别的内容
    misfiled(Kind.FUNDS_AVAILABLE, body=(Determination(ENV, "M7", 1, 0, 7 * D, "ev-r"),)),  # 夹带
    misfiled(Kind.RESULT, ticker="M8"), misfiled(Kind.RESULT, env="prod"),
    misfiled(Kind.RESULT_CORRECTION, evidence="other"), misfiled(Kind.RESULT_CORRECTION),  # 种类相符，标签库没有这一版
    misfiled(Kind.RESULT, body=Determination(ENV, "M7", 0, 0, 7 * D + 12 * H, "ev-r"), at=7 * D + 12 * H),  # 同刻相反
])  # fmt: skip
@pytest.mark.parametrize("role, scenario", [(None, None), ("candidate", "base"), ("candidate", "latency_x2"), (NO_TRADE, "base")])
def test_a_result_cannot_reach_the_books_without_being_checked(registry, store, edit, role, scenario):
    """G5-EVAL-177-01：账本按内容入账，标签核对按种类挑选，两者看到的结果就可能不同。"""
    def change(setup, parts):
        if setup.start_ns <= 7 * D < setup.end_ns and (role is None or (setup.role, setup.scenario) == (role, scenario)):  # 全部共用同一错误时，组间比较发现不了
            edit(parts["world"])
    with pytest.raises(ValueError, match="M7|M8|账本事实|环境不符"):  # 夹带与环境不符的，账本自己先拒绝；换一种账户不一定，另见下一用例
        go(desk(registry, Lab(store(tape()), change=change)))
    assert registry._bodies("finish")[-1]["status"] == "failed"


@pytest.mark.parametrize("kind, entity, body", [
    (Kind.FUNDS_AVAILABLE, "M7", {}), (Kind.FUNDS_AVAILABLE, "M7", (PAID,)), (Kind.RESULT, "M7", {"yes_value_e4": 0}), (Kind.RESULT, "M7", None), (Kind.FEE_CORRECTION, "M7", None),
    (Kind.TRADE, "M7", PAID), (Kind.FUNDS_AVAILABLE, "M8", PAID), (Kind.FUNDS_AVAILABLE, "M7", replace(PAID, environment="prod")), (Kind.FUNDS_AVAILABLE, "M7", CashMove("prod", "x", "adjustment", 0, 100, "e")),
])  # fmt: skip
def test_kind_and_content_must_say_the_same(kind, entity, body):
    with pytest.raises(SettlementMismatch):
        check_content([Event("life", 1, kind, (ENV, entity), D, 1, D, Tier.V1, "ev-r", body)])


@pytest.mark.parametrize("paid", [
    SettlementPaid(ENV, "M7", 1, 7 * D + 13 * H, "ev-p"),  # 到账引用标签库没有的一版
    SettlementPaid(ENV, "M7", 0, 7 * D + 13 * H, "other"),  # 两处标识不同
])
def test_a_payment_must_refer_to_a_known_revision(paid):
    told = [result(), Event("life", 2, Kind.FUNDS_AVAILABLE, (ENV, "M7"), paid.paid_at_ns, 1, paid.paid_at_ns, Tier.V1, "ev-p", paid)]
    with pytest.raises(SettlementMismatch, match="M7"):
        reconcile(told, Settled(), ENV, ["M7"], 7 * D, 8 * D)


def test_revisions_are_matched_by_number_since_payments_refer_to_them():
    with pytest.raises(SettlementMismatch, match="M7"):
        reconcile([result()], Settled(only(7, label(7, revision=1))), ENV, ["M7"], 7 * D, 8 * D)


@pytest.mark.parametrize("row", [label(7, 0, ticker="N7"), label(7, None, ticker="N7", reason="withdrawn")])
@pytest.mark.parametrize("names", [("M",), ("M", "N")])
def test_a_market_only_the_vault_knows_is_asked_about_even_without_a_definition(registry, store, row, names):
    """G5-EVAL-177-02：定义不可用的市场计入分母，没有盘口、也没有事件时，它的结算同样要核对。"""
    books, asked = store(tape(names)), Settled(lambda rows: [*rows, row])
    listing = catalog(("M", "N"), lambda n, d: "needs_mapping" if n == "N" else None)
    with pytest.raises(SettlementMismatch, match="N7"):
        go(desk(registry, Lab(books, names), listing=listing, labels=asked))


def split_deposit(book, facts):
    """事后另造一份自洽的账：期初入金拆成两笔，总额不变。"""
    (first, at), *rest = facts
    half = first.amount_e6 // 2
    facts = [(replace(first, amount_e6=half), at), (replace(first, move_id="D0b", amount_e6=first.amount_e6 - half, evidence_id="ev-b"), at), *rest]
    again = Book(ENV, book.precision, book.precision_verified)
    for f, t in facts:
        again.apply(f, t)
    return again, facts


@pytest.mark.parametrize("edit", [{"told": split_deposit}, {"account": lambda account: account}])
@pytest.mark.parametrize("role", ["candidate", NO_TRADE])
def test_the_books_scored_are_those_of_the_run(registry, store, edit, role):
    """账本与事实在运行之后才由接入方交来，自洽不等于出自这次运行：须与入口当时记下的摘要相同。账户交不出事实的，同样不能收样。"""
    def change(setup, parts):
        if setup.role == role:
            parts.update(edit)
    with pytest.raises(Unverified, match="账本事实"):
        go(desk(registry, Lab(store(tape()), change=change)))
    assert registry._bodies("finish")[-1]["status"] == "failed"


def stated(field, ahead, kind=Kind.FUNDS_AVAILABLE):
    """只改内层写明的时刻，外层来源时刻、可知时刻与证据都不动。"""
    def change(w):
        for n, x in enumerate(w.events):
            if x.entity[1] == "M7" and x.kind is kind:
                w.events[n] = replace(x, payload=replace(x.payload, **{field: getattr(x.payload, field) + ahead}))
    return change


@pytest.mark.parametrize("edit", [*(stated("paid_at_ns", x) for x in (1, 2 * H, 10 * D)), *(stated("determined_at_ns", x, Kind.RESULT) for x in (1, 2 * H))])
@pytest.mark.parametrize("role, scenario", [(None, None), ("candidate", "base"), ("candidate", "latency_x2"), (NO_TRADE, "base")])
def test_cash_is_never_released_before_the_stated_time(registry, store, edit, role, scenario):
    """G5-EVAL-177-04：事件 12 时送达，内容却写明更晚才出结果或到账。账本按送达入账，现金会提前可用。"""
    def change(setup, parts):
        if role is None or (setup.role, setup.scenario) == (role, scenario):
            edit(parts["world"])
    with pytest.raises(SettlementMismatch, match="M7.*晚于"):
        go(desk(registry, Lab(store(tape()), change=change)))
    assert registry._bodies("finish")[-1]["status"] == "failed"


S = 10**9


@pytest.mark.parametrize("stated_ns, at, precision, seen, ok", [
    (5 * H, 5 * H, 1, 6 * H, True),  # 事件晚到
    (5 * H - S, 5 * H, 1, 5 * H, True),  # 来源稍后才发布，时钟不必相等
    (5 * H + S // 2, 5 * H, S, 5 * H + S // 2, True),  # 来源只到秒，内容更细
    (5 * H + S // 2, 5 * H, S, 5 * H + S // 2 - 1, False),  # 在来源的精度之内，但收到时还没有到
    (5 * H + S, 5 * H, S, 6 * H, False),  # 收到时已过，但来源发布时还没有到，只能是预告
    (5 * H, None, 1, 5 * H, True), (5 * H + 1, None, 1, 5 * H, False),  # 没有来源时刻
    (5 * H, 5 * H, 1, 5 * H - S, True),  # 来源时钟偏快，送达取较晚者
])  # fmt: skip
@pytest.mark.parametrize("kind", [Kind.RESULT, Kind.RESULT_CORRECTION, Kind.FUNDS_AVAILABLE])
def test_the_stated_time_must_fit_the_source_and_the_delivery(kind, stated_ns, at, precision, seen, ok):
    body = SettlementPaid(ENV, "M7", 0, stated_ns, "e") if kind is Kind.FUNDS_AVAILABLE else Determination(ENV, "M7", 0, 0, stated_ns, "e")
    events = [Event("life", 1, kind, (ENV, "M7"), at, precision, seen, Tier.V1, "e", body)]
    if ok:
        return check_content(events)
    with pytest.raises(SettlementMismatch, match="晚于"):
        check_content(events)


@pytest.mark.parametrize("rows, paid, ok", [
    ([label(7)], 12 * H, True), ([label(7)], 20 * H, True),
    ([label(7)], 12 * H - 1, False),  # 早于标签库所知的结算
    ([replace(label(7), settled_at_ns=None)], 13 * H, False),  # 只有结果，没有结算时刻
    ([replace(label(7), settled_at_ns=None), replace(label(7), observation=1, available_at_ns=7 * D + 14 * H)], 13 * H, False),  # 结算时刻 14 时才得知
    ([replace(label(7), settled_at_ns=None), replace(label(7), observation=1, available_at_ns=7 * D + 14 * H)], 14 * H, True),
    ([replace(label(7), settled_at_ns=7 * D + 15 * H)], 13 * H, False),
])  # fmt: skip
def test_a_payment_needs_the_settlement_to_be_known(rows, paid, ok):
    """公布结果不等于资金可用：到账不得早于标签库所知的结算时刻，也不得在得知它之前送达。"""
    at = 7 * D + paid
    told = [result(), payment(at, at, 1, at)]
    if ok:
        assert is_sha256(reconcile(told, Settled(only(7, *rows)), ENV, ["M7"], 7 * D, 8 * D).sha256)
        return
    with pytest.raises(SettlementMismatch, match="M7.*到账"):
        reconcile(told, Settled(only(7, *rows)), ENV, ["M7"], 7 * D, 8 * D)


def payment(paid, at, precision, seen):
    return Event("life", 2, Kind.FUNDS_AVAILABLE, (ENV, "M7"), at, precision, seen, Tier.V1, "ev-p", SettlementPaid(ENV, "M7", 0, paid, "ev-p"))


NOON = 7 * D + 12 * H
LATE = NOON + S // 2  # 标签 12 时整可知，写明的结算时刻却晚半秒：两处时钟不同
FINE = [replace(label(7), settled_at_ns=LATE)]
COARSE = [replace(label(7), settled_at_coarse=True)]  # 只知道在 12 时整起的一秒之内
def refined(seen):
    return [*COARSE, replace(FINE[0], observation=1, available_at_ns=seen)]


@pytest.mark.parametrize("rows, paid, at, precision, seen, ok", [
    (FINE, NOON, NOON, S, NOON, False),  # 来源只到秒，说明不了到账在结算之后
    (FINE, LATE - 1, NOON, S, NOON + S, False), (FINE, LATE - 1, LATE - 1, 1, NOON + S, False),  # 早 1 ns，送达再晚也不能自证
    (FINE, LATE, NOON, S, LATE, True), (FINE, LATE, LATE, 1, LATE, True),  # 恰好相等
    (FINE, LATE + 1, NOON + 2 * S, S, NOON + 3 * S, True),  # 来源迟发，到账时刻合法
    (FINE, LATE - 1, None, S, NOON + S, False), (FINE, LATE, None, S, LATE, True),  # 没有来源时刻
    (COARSE, NOON, NOON, S, NOON + S, False), (COARSE, NOON + S - 2, NOON, S, NOON + S, False), (COARSE, NOON + S - 1, NOON, S, NOON + S, True),
    (refined(LATE), LATE, NOON, S, LATE, True), (refined(LATE), LATE - 1, NOON, S, LATE, False),  # 同一秒内补足精度，送达时已知
    (refined(LATE + 1), LATE, NOON, S, LATE, False),  # 送达之后才补足，当时不能证明
])  # fmt: skip
def test_the_precision_of_the_source_never_releases_cash_early(rows, paid, at, precision, seen, ok):
    """G5-EVAL-177-05：精度说的是来源时间，不能用来放宽到账的下界。"""
    told, labels = [result(), payment(paid, at, precision, seen)], Settled(only(7, *rows))
    if ok:
        assert is_sha256(reconcile(told, labels, ENV, ["M7"], 7 * D, 8 * D).sha256)
        return
    with pytest.raises(SettlementMismatch, match="M7.*到账"):
        reconcile(told, labels, ENV, ["M7"], 7 * D, 8 * D)


@pytest.mark.parametrize("at", [NOON, None])
@pytest.mark.parametrize("paid, rows, ok", [(NOON, FINE, False), (LATE - 1, FINE, False), (LATE, FINE, True), (LATE + H, FINE, True), (NOON, COARSE, False), (LATE, refined(LATE), True), (LATE, refined(LATE + 1), False)])
@pytest.mark.parametrize("role, scenario", [(None, None), ("candidate", "base"), ("candidate", "latency_x2"), (NO_TRADE, "base")])
def test_every_run_proves_its_cash_came_after_the_settlement(registry, store, at, paid, rows, ok, role, scenario):
    def change(setup, parts):
        w, here = parts["world"], role is None or (setup.role, setup.scenario) == (role, scenario)
        for n, x in enumerate(w.events):
            if x.entity[1] == "M7" and x.kind is Kind.FUNDS_AVAILABLE:
                t = paid if here else NOON + 2 * H  # 其余各组合法
                w.events[n] = replace(x, exchange_at_ns=at, exchange_precision_ns=S, available_at_ns=t, payload=replace(x.payload, paid_at_ns=t)) if at is None or t < NOON + S else replace(x, exchange_at_ns=t, available_at_ns=t, payload=replace(x.payload, paid_at_ns=t))
    d = desk(registry, Lab(store(tape()), change=change), labels=Settled(only(7, *rows)))
    if ok and role is None:  # 只改一组会使各组输入不同，另有拒绝
        go(d)
        return
    with pytest.raises(SettlementMismatch if not ok else ValueError):
        go(d)
    assert registry._bodies("finish")[-1]["status"] == "failed"


def test_the_digest_names_the_observation_a_payment_relied_on():
    """G5-EVAL-177-06：首次观测没有结算时刻，据以放行的是其后补齐的一次，摘要须随它改变。"""
    bare = replace(label(7), settled_at_ns=None)
    def proof(*later, paid=15 * H):
        told = [result(), payment(7 * D + paid, 7 * D + paid, 1, 7 * D + paid)]
        return reconcile(told, Settled(only(7, bare, *later)), ENV, ["M7"], 7 * D, 8 * D).sha256
    filled = replace(label(7), observation=1, available_at_ns=7 * D + 13 * H)
    others = [
        replace(filled, available_at_ns=7 * D + 14 * H), replace(filled, settled_at_ns=NOON + S), replace(filled, settled_at_coarse=True), replace(filled, evidence_ids=("ev-other",)),
        replace(filled, evidence_ids=("ev-r", "ev-owner")), replace(filled, observation=2),
    ]  # fmt: skip
    assert len({proof(x) for x in [filled, *others]}) == 7
    assert proof(filled) == proof(filled, label(7, 0, 1, 8 * D))  # 段尾之外的改判不影响本段
    assert proof(filled) != proof(filled, paid=16 * H)
    with pytest.raises(SettlementMismatch, match="M7.*到账"):
        proof(replace(filled, available_at_ns=7 * D + 15 * H + 1))


def kind(day, result, value):
    """结果类型与支付分别给出：比例结算的支付可以恰为 0 或 1 美元。"""
    return replace(label(day, value), result=result)


@pytest.mark.parametrize("result, value", [("yes", 10_000), ("no", 0), ("scalar", 10_000), ("scalar", 0), ("scalar", 5_000)])
@pytest.mark.parametrize("told", ["yes", "no", "scalar"])
def test_a_label_is_scored_by_the_kind_of_result_in_the_vault(registry, result, value, told):
    """G5-EVAL-177-07：回放只有支付，支付相同不等于类型相同。类型取自标签库，比例结算留在分母里、不进二元评分。"""
    def universe(times, end):
        return [replace(c, labels=tuple(replace(x, result=told) for x in c.labels)) if c.event_ticker == "EV-M7" else c for c in cases(times, end)]
    def change(setup, parts):
        w = parts["world"]
        w.events = [replace(x, payload=replace(x.payload, yes_value_e4=value)) if (x.entity[1], x.kind) == ("M7", Kind.RESULT) else x for x in w.events]
        asked = universe(range(setup.start_ns, setup.decision_end_ns, H), setup.end_ns)
        parts["forecasts"] = {k: [answer(c, p) for c in asked] for k, p in (("model", 0.8), ("random_walk", 0.5))}
    def run():
        return judged(registry, change, universe=universe, labels=Settled(only(7, kind(7, result, value))))[0]
    if told != result:
        with pytest.raises(ValueError, match="M7 的标签与回放中的结算不符"):
            run()
        assert registry._bodies("finish")[-1]["status"] == "failed"
        return
    m = run()[0].metrics
    assert (m["coverage:total"], m["coverage:shared"]) == ("22", "22" if result != "scalar" else "11")  # 两天各 11 次决策
    if result != "scalar":
        assert float(m["brier_minus_random_walk"]) == pytest.approx({"yes": 0.04 - 0.25, "no": (0.04 + 0.64) / 2 - 0.25}[result])


def test_the_digest_names_the_kind_of_result():
    proof = lambda r: reconcile([result()], Settled(only(7, r)), ENV, ["M7"], 7 * D, 8 * D)  # noqa: E731
    yes, scalar = proof(kind(7, "yes", 10_000)), proof(kind(7, "scalar", 10_000))
    assert yes.sha256 != scalar.sha256 and (yes.results, scalar.results) == ({("M7", 0): "yes"}, {("M7", 0): "scalar"})


def old_payment(w, at=7 * D + 2 * H):
    w.event(at, Kind.FUNDS_AVAILABLE, SettlementPaid(ENV, "M1", 0, at, "ev-p"), "M1", stream="life", evidence="ev-p")


def old_rows(evidence="ev-r", at=7 * D + H):
    """本段之前已出结果，段内才补齐结算时刻。"""
    first = replace(label(1), settled_at_ns=None)
    return only(1, first, replace(label(1), observation=1, available_at_ns=at, evidence_ids=(evidence,)))


def test_a_payment_for_an_older_market_is_in_the_digest_too():
    """G5-EVAL-177-06：旧市场不重述结果、只有到账的，据以放行的观测同样记入摘要。"""
    w = World()
    old_payment(w)
    proof = lambda rows, more=(): reconcile([result(), *more], Settled(rows), ENV, ["M7"], 7 * D, 8 * D).sha256  # noqa: E731
    assert proof(old_rows(), w.events) != proof(old_rows("other"), w.events)
    assert proof(old_rows()) == proof(old_rows("other"))  # 没有到账的与本段无关
    with pytest.raises(SettlementMismatch, match="M1.*到账"):
        proof(old_rows(at=7 * D + 2 * H + 1), w.events)


def test_an_older_market_may_still_be_paid_within_the_window(registry, store):
    def change(setup, parts):
        if setup.start_ns <= 7 * D < setup.end_ns:
            old_payment(parts["world"])
    go(desk(registry, Lab(store(tape()), change=change), labels=Settled(old_rows())))


def withdrawn(r):
    return replace(r, result=None, yes_value_e4=None, reason="withdrawn")


@pytest.mark.parametrize("later", [(), (replace(label(1), revision=1, available_at_ns=3 * D),)])  # 其后是否另有有效的一版，都不能替它作证
def test_a_version_without_a_result_cannot_justify_a_payment(registry, store, later):
    """G5-EVAL-177-09：停用的一版也可以写有结算时刻，有时刻不等于有结果。没有到账时，它与本段无关。"""
    rows = only(1, withdrawn(label(1)), *later)
    pays = [True]
    def change(setup, parts):
        if pays and setup.start_ns <= 7 * D < setup.end_ns:
            old_payment(parts["world"])
    d = desk(registry, Lab(store(tape()), change=change), labels=Settled(rows))
    with pytest.raises(SettlementMismatch, match="M1.*到账"):
        go(d)
    assert registry._bodies("finish")[-1]["status"] == "failed"
    pays.clear()
    go(d)


def test_a_version_later_superseded_may_still_have_been_paid(registry, store):
    def change(setup, parts):
        if setup.start_ns <= 7 * D < setup.end_ns:
            old_payment(parts["world"])
    go(desk(registry, Lab(store(tape()), change=change), labels=Settled(only(1, label(1), withdrawn(replace(label(1), revision=1, available_at_ns=3 * D))))))


class Swapping(Settled):
    """第 `turn` 次索取起，补齐结算时刻的那次观测换了证据。"""

    def __init__(self, turn):
        super().__init__()
        self.turn = turn

    def settlements(self, environment, tickers, known_by_ns):
        evidence = "other" if len(self.asked) >= self.turn else "ev-r"
        self.edit = only(7, replace(label(7), settled_at_ns=None), replace(label(7), observation=1, available_at_ns=NOON + H, evidence_ids=(evidence,)))
        return super().settlements(environment, tickers, known_by_ns)


@pytest.mark.parametrize("turn, ok", [(0, True), (1, False), (2, False), (5, False), (99, True)])
def test_one_fold_relies_on_one_set_of_settlements(registry, store, turn, ok):
    """G5-EVAL-177-08：对照先跑，随后是候选的各情景。各自都能通过核对，依据却不同的，不能放在一起比较。"""
    def change(setup, parts):
        w = parts["world"]
        w.events = [replace(x, exchange_at_ns=NOON + 2 * H, available_at_ns=NOON + 2 * H, payload=replace(x.payload, paid_at_ns=NOON + 2 * H)) if (x.entity[1], x.kind) == ("M7", Kind.FUNDS_AVAILABLE) else x for x in w.events]
    d = desk(registry, Lab(store(tape()), change=change), labels=Swapping(turn))
    if ok:
        go(d)
        return
    with pytest.raises(ValueError, match="结算依据不同"):
        go(d)
    assert registry._bodies("finish")[-1]["status"] == "failed"


def test_late_payment_and_repeated_observation_are_still_accepted(registry, store):
    def change(setup, parts):
        w = parts["world"]
        w.events = [x for x in w.events if (x.entity[1], x.kind) != ("M7", Kind.FUNDS_AVAILABLE)]
        if setup.start_ns <= 7 * D < setup.end_ns:
            w.settle(7 * D + 14 * H, 10_000, "M7")  # 同一版再次送达，随后才到账
    go(desk(registry, Lab(store(tape()), change=change)))


def test_a_correction_known_to_both_is_accepted_and_later_ones_are_not_opened(registry, store):
    def correct(setup, parts):
        if setup.start_ns <= 7 * D < setup.end_ns:
            parts["world"].settle(7 * D + 13 * H, 0, "M7", revision=1)
    labels = Settled(only(7, label(7), label(7, 0, 1, 7 * D + 13 * H), label(7, 10_000, 2, 20 * D)))  # 第二次更正在本段之后
    d = desk(registry, Lab(store(tape()), change=correct), labels=labels)
    go(d)
    assert set(labels.asked) == {f.end_ns - 1 for f in (x.test for x in d._folds)}  # 不问本段终点及以后，封存的盲测段因此没有打开


def test_a_vault_answer_from_after_the_window_is_refused(registry, store):
    class Leaky(Settled):
        def settlements(self, environment, tickers, known_by_ns):
            return super().settlements(environment, tickers, 100 * D)
    with pytest.raises(SettlementMismatch, match="截止"):
        go(desk(registry, Lab(store(tape())), labels=Leaky(only(7, label(7), label(7, 0, 1, 20 * D)))))


def test_a_sample_needs_the_label_vault(registry, store):
    lab = Lab(store(tape()))
    d = desk(registry, lab)
    with pytest.raises(ValueError, match="标签库"):
        OutOfSample(registry, gated().experiment_id, lab, fees=Fees(FREE), inputs=d._inputs, protocol=d._protocol, catalog=d._catalog, origin=lab.books.origin)


def test_the_vault_answers_by_market_with_every_row_known_by_then(tmp_path):
    rows = [label(7), label(7, 0, 1, 7 * D + 13 * H), label(8)]
    write_labels(tmp_path / "v", rows)
    v = Vault(tmp_path / "v", ())
    assert v.settlements(ENV, ["M7", "M8", "M9"], 7 * D + 13 * H) == {"M7": tuple(rows[:2])}
    assert v.settlements(ENV, ["M7"], 7 * D + 13 * H - 1) == {"M7": (rows[0],)} and v.settlements("production", ["M7"], 99 * D) == {}


@pytest.mark.parametrize("metric, part", [("book_coverage", "valid"), ("coverage", "shared")])
@pytest.mark.parametrize("counts", [
    {"total": "24"}, {"part": "16"}, {}, {"part": "-1", "total": "24"}, {"part": "25", "total": "24"}, {"part": "0", "total": "0"}, {"part": "16.0", "total": "24"}, {"part": "x", "total": "24"},
])  # fmt: skip
@pytest.mark.parametrize("op", ["lt", "le"])
def test_coverage_without_whole_counts_is_no_evidence(metric, part, counts, op):
    """G5-EVAL-150-05：16/24 的展示值恰等于门槛。计数缺失或不合法时不得退回展示值。"""
    row = (gated() if metric == "book_coverage" else experiment()).as_dict()
    row["criteria"] = [c for c in row["criteria"] if c["metric"] != metric] + [{"metric": metric, "op": op, "threshold": "0.666666666667", "effect": "reject", "scenario": "base"}]
    found = {metric: "0.666666666667"} | {f"{metric}:{part if k == 'part' else k}": v for k, v in counts.items()}
    v = judge(Experiment.from_dict(row), {"base": found}, attempts=1)
    assert f"{metric}@base" in v.missing and f"{metric}@base" not in v.failed and v.outcome in ("insufficient_evidence", "rejected")


def test_the_rule_and_the_origin_come_together(registry, store):
    lab = Lab(store(tape()))
    desk(registry, lab)
    with pytest.raises(ValueError, match="来源"):
        desk(registry, lab, e=experiment(), sample=None, origin=lab.books.origin)


def test_the_rule_is_part_of_the_protocol():
    base = {"opening_cash_e6": CASH, "max_quote_age_ns": D, "group_of": None, "group_rule": "x"}
    a, b = "a" * 64, "b" * 64
    rules = None, SampleRule(AGE, False, a, a), SampleRule(AGE, False, b, a), SampleRule(AGE, False, a, b), SampleRule(AGE, True, a, a), SampleRule(AGE + 1, False, a, a)
    assert len({Protocol(**base, sample=r).digest for r in rules}) == 6
    for bad in (0, -1, 1.5, True):
        with pytest.raises((ValueError, TypeError)):
            SampleRule(bad, False, a, a)
