"""KXBTC15M 决策切片。全部为合成数据。反例：迟到、缺秒、冲突、平局、提早收盘、维护内挂牌、未来数据被改。"""

import math
from dataclasses import replace
from decimal import Decimal

import pytest

from kqr.core.visibility import FactTable
from kqr.data.report import coverage
from kqr.data.store import Dataset, write
from kqr.data.vault import Vault, write_labels
from kqr.data.view import bind, build
from kqr.models.btc15m.inputs import SECOND, IndexTick
from kqr.models.btc15m.settlement import Convention, window_seconds
from kqr.samples.btc15m import slices as x
from kqr.samples.btc15m import synthetic
from kqr.samples.btc15m.__main__ import main, make
from kqr.samples.btc15m.synthetic import SCENARIOS, world

W = world()
CLOSE = {k: c for c, k in W.scenarios.items()}


@pytest.fixture(autouse=True, scope="module")
def tables_built_once():
    """原始合成数据 W 的时点表在本文件内只建一次。事实与表都不可变；改过的任何一组照常另建。"""
    real, kept = x.index_facts, {}
    index = real(W.ticks, synthetic.ENVIRONMENT)
    shared = {id(rows) for rows in (W.definitions, W.books, W.feeds, index)}  # W 与 index 一直留着，标识不会被别的对象占用

    def table(rows):
        if id(rows) not in shared:
            return FactTable(rows)
        if id(rows) not in kept:
            kept[id(rows)] = FactTable(rows)
        return kept[id(rows)]

    with pytest.MonkeyPatch.context() as m:
        m.setattr(x, "index_facts", lambda ticks, environment: index if ticks is W.ticks and environment == synthetic.ENVIRONMENT else real(ticks, environment))
        m.setattr(x, "FactTable", table)
        m.setattr(synthetic, "FactTable", table)
        yield


def built(w=W, kinds=SCENARIOS, spec=x.Spec()):
    rows = x.universe("synthetic", [p for p in w.plan if w.scenarios[p.close_ns] in kinds], w.contracts())
    return rows, {(s.sample.entity[2], s.sample.decision_time_ns): s for s in build(rows, lambda: w.open(spec), "snap")}


ROWS, ALL = built()


def at(kind, remaining, pieces=ALL):
    return pieces[str(CLOSE[kind] // SECOND), CLOSE[kind] - remaining * SECOND]


def one(kind, remaining, w=W, spec=x.Spec()):
    return at(kind, remaining, built(w, (kind,), spec)[1])


def value(s, name):
    return cell(s, name).value


def reason(s, name):
    return cell(s, name).reason


def cell(s, name):
    return next(v for v in s.values if v.name == name)


@pytest.mark.parametrize("kind", SCENARIOS)
def test_future_records_never_change_a_slice(kind):
    for d in (840, 120, 10):
        t = CLOSE[kind] - d * SECOND
        bend = lambda rows, change: tuple(r if r.available_at_ns <= t else change(r) for r in rows)  # noqa: E731
        bent = replace(W, definitions=bend(W.definitions, lambda f: replace(f, value=replace(f.value, comparison="less"))), books=bend(W.books, lambda f: replace(f, value=None)),
                       trades=bend(W.trades, lambda r: replace(r, count_e2=10**9)), feeds=bend(W.feeds, lambda f: replace(f, value=None)), ticks=bend(W.ticks, lambda r: replace(r, value=r.value * 2)))  # fmt: skip
        plan = [p for p in W.plan if p.close_ns == CLOSE[kind]]
        pick = lambda w: next(r for r in x.universe("synthetic", plan, w.contracts()) if r.sample.decision_time_ns == t)  # noqa: E731
        assert pick(bent) == pick(W)
        if pick(W).selected:
            assert next(build([pick(W)], bent.open, "snap")) == at(kind, d)


def test_unlisted_and_unpublished_strike_stay_in_the_denominator():
    by = {(r.sample.entity[2], r.sample.decision_time_ns): r for r in ROWS}
    gone = by[str(CLOSE["unobserved"] // SECOND), CLOSE["unobserved"] - 300 * SECOND]
    assert (gone.excluded, gone.tickers, gone.event_tickers) == ("unobserved_listing", (), ())
    early = at("strike_late", 840)
    assert cell(early, "strike").reason == cell(early, "distance").reason == "strike_pending" and early.terms[0].floor_strike_raw is None
    assert cell(early, "bid").value is not None
    assert len({r.group_id for r in ROWS}) == len(W.plan) and len(ROWS) == 7 * len(W.plan)


def test_only_the_settlement_index_is_accepted():
    spot = IndexTick("SOME_EXCHANGE_SPOT", W.ticks[0].second, W.ticks[0].value, 1, "spot")
    with pytest.raises(ValueError, match="BRTI"):
        x.index_facts([*W.ticks, spot], "synthetic")


def grid(s, name):
    return next(q for q in s.sequences if q.name == name)


FLOW = ("taker_yes", "taker_no", "trade_count", "trade_window_age")


def test_zero_trades_needs_proof_from_the_trade_feed_itself():
    """盘口完全相同且每秒可用。只有逐笔频道自己证明连续，没有成交才是真实的零。"""
    t = CLOSE["normal"] - 60 * SECOND
    near = [k for k in W.trades if k.market.endswith(str(CLOSE["normal"] // SECOND)) and t - 20 * SECOND < k.available_at_ns <= t - 10 * SECOND][:1]
    assert near
    broken = tuple(replace(f, value=None, age_from_ns=f.available_at_ns) if t - 45 * SECOND < f.available_at_ns <= t - 30 * SECOND
                   else replace(f, value=replace(f.value, since_ns=t - 30 * SECOND)) if f.available_at_ns > t - 30 * SECOND and f.value.proved_ns >= t - 30 * SECOND else f for f in W.feeds)  # fmt: skip
    proven, never, cut = (one("normal", 60, replace(W, **k)) for k in ({"trades": ()}, {"trades": (), "feeds": ()}, {"trades": tuple(near), "feeds": broken}))
    assert grid(proven, "book_levels") == grid(never, "book_levels") == grid(cut, "book_levels")
    assert [value(proven, n) for n in FLOW[:3]] == [0, 0, 0] and grid(proven, "trades").reason == "not_yet_available"
    for s in (never, cut):
        assert {reason(s, n) for n in FLOW} == {"window_unproven"}
    assert grid(never, "trades").reason == "window_unproven" and {k.reasons for k in grid(never, "trade_feed").steps} == {("window_unproven",)}
    assert len(grid(cut, "trades").steps) == 1  # 已见的一笔照留，但逐秒标明哪些秒没有证明
    assert {k.reasons[0] for k in grid(cut, "trade_feed").steps} == {None, "window_unproven"}


def test_trade_window_ends_where_the_proof_ends_and_is_visible_no_earlier_than_the_proof():
    s = at("normal", 60)
    t, end = s.sample.decision_time_ns, s.sample.decision_time_ns - value(s, "trade_window_age")
    inside = [k for k in W.trades if k.market == s.terms[0].ticker and not k.is_block_trade and end - 60 * SECOND <= k.trade_time_ms * 10**6 < end]
    assert value(s, "trade_count") == len(inside) and end == t - 5 * SECOND  # 决策当刻的心跳 0.1 秒后才到
    assert cell(s, "trade_count").stamp.available_at_ns == end + SECOND // 10
    assert cell(s, "trade_count").stamp.evidence_ids[-1].startswith("heartbeat-")
    edge = tuple(replace(W.trades[0], trade_id=n, is_block_trade=n == "block", market=s.terms[0].ticker, trade_time_ms=at // 10**6, available_at_ns=at + 2 * SECOND) for n, at in (("first", end - 60 * SECOND), ("before", end - 61 * SECOND), ("end", end), ("block", end - 30 * SECOND)))
    assert value(one("normal", 60, replace(W, trades=edge)), "trade_count") == 1  # 左闭右开，按成交时刻而不是收到时刻
    stale = one("normal", 60, replace(W, feeds=tuple(f for f in W.feeds if f.available_at_ns < t - 40 * SECOND or f.available_at_ns > t)))
    assert reason(stale, "trade_count") == "window_unproven"
    quiet_book = one("normal", 60, replace(W, books=tuple(f for f in W.books if f.available_at_ns < t - 90 * SECOND)))
    assert reason(quiet_book, "bid") == "stale" and value(quiet_book, "trade_count") == len(inside)


def one_trade(traded, seen, proved, *, known=True):
    """距收盘 60 秒处，只有一笔非大宗成交、只有一次覆盖证明。时刻都相对决策时刻，单位纳秒。"""
    t, ticker = CLOSE["normal"] - 60 * SECOND, at("normal", 60).terms[0].ticker
    k = replace(W.trades[0], trade_id="only", market=ticker, is_block_trade=False, count_e2=100, trade_time_ms=(t + traded) // 10**6, available_at_ns=t + seen)
    proof = next(f for f in W.feeds if f.entity[2] == ticker)
    proof = replace(proof, value=x.TradeFeed(t + proved - 90 * SECOND, t + proved), available_at_ns=t)
    return one("normal", 60, replace(W, trades=(k,), feeds=(proof,) if known else ()))


def test_a_trade_on_the_left_edge_is_counted_even_if_the_local_clock_is_slow():
    """BTC-117-04：证明恰到决策前 30 秒，唯一一笔成交在窗口左端点，本地时钟慢 5 秒，所以收到时刻写成决策前 95 秒。"""
    s = SECOND
    assert value(one_trade(-90 * s, -95 * s, -30 * s), "trade_count") == 1
    assert value(one_trade(-30 * s, -35 * s, -30 * s), "trade_count") == 0  # 右端点不计
    assert reason(one_trade(-90 * s, -95 * s, -30 * s - 1), "trade_count") == "window_unproven"  # 证明再旧 1 纳秒即过期


def test_a_clock_off_by_more_than_allowed_voids_the_proof():
    """成交不可能在发生之前收到。早过 5 秒说明本地时钟不可信，整段不给统计，不当作没有成交。"""
    s = one_trade(-90 * SECOND, -95 * SECOND - 1, -30 * SECOND)
    assert {reason(s, n) for n in FLOW} == {"window_unproven"} and {k.reasons for k in grid(s, "trade_feed").steps} == {("window_unproven",)}


class Store(synthetic.Books):
    """盘口库的形状：同一份快照既给盘口与逐笔，也给逐笔的覆盖证明，见 #136。"""

    environment, broken = "synthetic", False
    kept = FactTable(W.feeds)  # 不可变，逐次答复共用

    def trade_coverage_as_of(self, market, decision_time_ns):
        a = self.kept.as_of(("synthetic", "trade_feed", market), decision_time_ns, max_age_ns=None)
        return replace(a, value=None, reason="not_yet_available", detail="trade_gap") if self.broken else a


def test_trade_proofs_kept_by_the_book_store_are_used_unchanged():
    """接上后与登记成事实的同一份证明给出同样的切片，证明作废时写缺失而不是零。"""
    store, rows = Store(W.books, W.trades), [r for r in x.universe("synthetic", W.plan, W.contracts()) if r.selected]
    made = lambda: list(build(rows, lambda: (x.Btc15m(), x.sources(W.contracts(), store, x.TradeProofs(store), W.ticks, "synthetic")), "snap"))  # noqa: E731
    assert made() == list(ALL.values())  # ALL 即以登记成事实的证明建成
    store.broken = True
    for s in made():
        v = {v.name: v for v in s.values}["trade_count"]
        assert (v.value, v.reason) == (None, "window_unproven") and v.stamp.evidence_ids
    with pytest.raises(ValueError, match="龄期"):
        x.TradeProofs(store).as_of(("synthetic", "trade_feed", "M"), 0, max_age_ns=1)


def test_proofs_and_trades_must_come_from_the_same_store():
    """BTC-117-07：甲库证明齐全，乙库同一市场同一时刻缺逐笔。拿甲的证明配乙的逐笔，会把窗口写成确定的零。"""
    whole, lacking = Store(W.books, W.trades), Store(W.books, ())
    ready = lambda books, feeds, environment="synthetic": x.sources(W.contracts(), books, feeds, (), environment)  # noqa: E731
    with pytest.raises(ValueError, match="同一个"):
        ready(lacking, x.TradeProofs(whole))
    with pytest.raises(ValueError, match="环境"):
        ready(whole, x.TradeProofs(whole), "production")
    with pytest.raises(ValueError, match="不回答"):
        x.TradeProofs(whole).as_of(("production", "trade_feed", "M"), 0, max_age_ns=None)
    with pytest.raises(ValueError, match="合成"):  # 手写的证明事实只供合成
        ready(whole, FactTable(W.feeds), "production")
    row = next(r for r in ROWS if r.sample.decision_time_ns == CLOSE["normal"] - 60 * SECOND)
    quiet = next(build([row], lambda: (x.Btc15m(), x.sources(W.contracts(), lacking, x.TradeProofs(lacking), W.ticks, "synthetic")), "snap"))
    assert value(quiet, "trade_count") == 0  # 同一库既有证明又没有成交，才是真实的零
    bare = next(build([row], lambda: (x.Btc15m(), x.sources(W.contracts(), lacking, None, W.ticks, "synthetic")), "snap"))
    assert reason(bare, "trade_count") == "window_unproven"


def test_a_voided_proof_cites_the_trade_that_voided_it():
    """BTC-117-08：决策前 10 秒收到证明，前 1 秒才收到一笔时刻晚 6 秒的逐笔。作废的依据不能只指向旧证明。"""
    t, ticker = CLOSE["normal"] - 60 * SECOND, at("normal", 60).terms[0].ticker
    odd = replace(W.trades[0], trade_id="odd", evidence_id="odd", market=ticker, is_block_trade=False, trade_time_ms=(t + 5 * SECOND) // 10**6, available_at_ns=t - SECOND)
    feeds = tuple(f for f in W.feeds if f.entity[2] != ticker or f.available_at_ns <= t - 10 * SECOND)
    before, after = (built(replace(W, trades=rows, feeds=feeds), ("normal",))[1] for rows in (W.trades, (*W.trades, odd)))
    assert at("normal", 120, before) == at("normal", 120, after)  # 收到之前的决策不变
    s, old = at("normal", 60, after), cell(at("normal", 60, before), "trade_count")
    for stamp in (*(cell(s, n).stamp for n in FLOW), *(k.stamp for k in grid(s, "trade_feed").steps)):
        assert stamp.available_at_ns == t - SECOND and "odd" in stamp.evidence_ids and any(e.startswith("heartbeat-") for e in stamp.evidence_ids)
    assert old.value is not None and {reason(s, n) for n in FLOW} == {"window_unproven"} and {k.reasons for k in grid(s, "trade_feed").steps} == {("window_unproven",)}


def test_missing_trade_proof_shows_in_the_coverage_report(tmp_path):
    w = replace(W, feeds=())
    rows, m = x.universe("synthetic", w.plan, w.contracts()), synthetic.manifest(w, seed=1, commit="test")
    write(tmp_path / "data", m, w.open()[0].features, rows, build(rows, w.open, m.snapshot_id))
    c = coverage(Dataset(tmp_path / "data"))
    assert c["features"]["trade_count"] == {"window_unproven": c["selected"]}
    assert c["sequences"]["trade_feed"]["cells"] == {"window_unproven": 60 * c["selected"]}


def test_shared_store_roundtrip_report_and_labels(tmp_path):
    e, _ = W.open()
    m = synthetic.manifest(W, seed=1, commit="test")
    write(tmp_path / "data", m, e.features, ROWS, (replace(s, snapshot_id=m.snapshot_id) for s in ALL.values()))
    d = Dataset(tmp_path / "data")
    key = at("index_conflict", 30).sample.sample_id
    assert d.get(key).content_sha256() == at("index_conflict", 30).content_sha256()
    c = coverage(d)
    assert (c["samples"], c["groups"]) == (84, 12) and c["excluded"] == {"closed_early": 2, "unobserved_listing": 7}
    assert c["features"]["strike"]["strike_pending"] == 1
    write_labels(tmp_path / "labels", x.label_rows("synthetic", W.plan, W.contracts(), W.results))
    vault = Vault(tmp_path / "labels", d.universe())
    tie, open_ = at("tie", 60).sample.sample_id, at("unsettled", 60).sample.sample_id
    found = vault.scorer(2**62)([tie, open_])
    assert [r.result for r in found[tie]] == ["yes"] and open_ not in found
    assert vault.known_at([tie])[tie] == CLOSE["tie"] + 61 * SECOND


def test_view_is_bound_to_the_decision():
    e, s = W.open()
    row = next(r for r in ROWS if r.selected)
    view = bind(s, "synthetic", row.sample.decision_time_ns)
    with pytest.raises(ValueError):
        e.extract(row, bind(s, "prod", row.sample.decision_time_ns))
    assert e.extract(row, view)[1] == ALL[row.sample.entity[2], row.sample.decision_time_ns].values


def test_after_the_fact_audit_separates_late_from_lost():
    table = x.index_facts(W.ticks, "synthetic")
    late, lost = (x.audit(at(k, 30), table)["settlement"] for k in ("index_late_in_window", "index_gap_in_window"))
    assert (late["late"], late["never"], late["max_delay_ns"]) == (2, 0, 15 * SECOND)
    assert (lost["late"], lost["never"]) == (1, 1)


def test_slices_do_not_depend_on_input_order_or_on_backfill_without_visible_time():
    shuffled = replace(W, ticks=W.ticks[::-1], books=W.books[::-1], trades=W.trades[::-1], feeds=W.feeds[::-1], definitions=W.definitions[::-1])
    extra = tuple(replace(k, available_at_ns=None, value=Decimal(1), evidence_id="backfill") for k in W.ticks)
    for w in (shuffled, replace(W, ticks=W.ticks + extra)):
        assert built(w, ("normal", "index_gap_in_window"))[1].items() <= ALL.items()


def test_sample_key_ignores_feature_settings_but_feature_version_does_not():
    narrow = one("normal", 60, spec=x.Spec(levels=3))
    assert narrow.sample == at("normal", 60).sample and narrow.feature_version != at("normal", 60).feature_version
    assert x.feature_set(x.Spec(convention=Convention("down", "close_exclusive"))).feature_version != x.feature_set(x.Spec(convention=Convention("down", "close_inclusive"))).feature_version
    with pytest.raises(ValueError):
        x.Spec(levels=0)


def test_maintenance_never_removes_a_quarter_but_proof_of_absence_does():
    """维护日历只是候选：维护内实际挂牌的照常取样，未观测到的留待核对，有证据确认未挂牌才豁免。"""
    step = 900 * SECOND
    start = synthetic.START_S // 900 * 900 * SECOND
    plan = x.planned(start, start + 3 * step, {start + step: "A"}, absent={start + 2 * step: "notice-1"}, maintenance=[(start, start + 3 * step)])
    assert [(p.status, p.in_maintenance) for p in plan] == [("listed", True), ("verified_absent", True), ("unobserved", True)]
    assert {int(r.sample.entity[2]) * SECOND for r in x.universe("synthetic", plan, W.contracts())} == {start + step, start + 3 * step}
    with pytest.raises(ValueError, match="不在计划"):
        x.planned(start, start + step, {start + 1: "A"})
    with pytest.raises(ValueError, match="同时"):
        x.Planned(start, "A", "notice-1")


def test_first_visible_time_restarts_when_the_strike_changes():
    first = next(f for f in W.definitions if f.entity[2].endswith(str(CLOSE["normal"] // SECOND)) and f.order == (1,))
    d = first.value.definition
    again = lambda order, seconds, **new: replace(first, order=(order,), value=replace(first.value, definition=replace(d, **new)), evidence_id=f"v{order}", available_at_ns=first.available_at_ns + seconds * SECOND)  # noqa: E731
    t = CLOSE["normal"] - 300 * SECOND
    assert value(one("strike_late", 600), "strike_age") == 200 * SECOND
    revised = replace(W, definitions=(*W.definitions, again(2, 60, floor_strike="1.00"), again(3, 90)))
    assert value(one("normal", 300, revised), "strike_age") == t - first.available_at_ns - 90 * SECOND
    touched = replace(W, definitions=(*W.definitions, again(2, 60, can_close_early=False)))
    assert value(one("normal", 300, touched), "strike_age") == t - first.available_at_ns


def test_early_close_counts_only_once_it_has_been_announced():
    before, known = at("closed_early", 120), at("closed_early", 60)
    assert (value(before, "remaining"), value(known, "remaining")) == (120 * SECOND, 15 * SECOND)
    assert value(before, "settle_known") == 0 < value(known, "settle_known")
    gone = [r for r in ROWS if r.sample.entity[2] == str(CLOSE["closed_early"] // SECOND) and not r.selected]
    assert {r.excluded for r in gone} == {"closed_early"} and {CLOSE["closed_early"] - r.sample.decision_time_ns for r in gone} == {30 * SECOND, 10 * SECOND}


@pytest.mark.parametrize("endpoint", ["close_inclusive", "close_exclusive"])
def test_settlement_samples_match_hand_count(endpoint):
    s = one("normal", 30, spec=x.Spec(convention=Convention("half_up", endpoint)))
    now, truth = s.sample.decision_time_ns // SECOND, {k.second: k.value for k in W.ticks}
    seconds = [k for k in window_seconds(CLOSE["normal"] // SECOND, endpoint) if k < now]  # 决策当秒的值 200 毫秒后才到
    assert value(s, "settle_known") == len(seconds) == (29 if endpoint == "close_inclusive" else 30)
    assert value(s, "settle_sum") == sum(int(truth[k] * 10**8) for k in seconds)
    assert (value(s, "settle_gap"), value(s, "settle_awaited")) == (0, 1)


def test_late_and_lost_seconds_look_the_same_at_decision_time():
    assert value(at("index_late_in_window", 30), "settle_gap") == value(at("index_gap_in_window", 30), "settle_gap") == 1
    assert (value(at("index_late_in_window", 10), "settle_gap"), value(at("index_gap_in_window", 10), "settle_gap")) == (0, 1)


def test_conflicting_second_blocks_what_it_touches_only():
    s = at("index_conflict", 30)
    assert reason(s, "settle_sum") == reason(s, "volatility_60s") == "conflict"
    assert value(s, "index_last") is not None and value(s, "bid") is not None
    assert [k.reasons[0] for k in s.sequences[0].steps].count("conflict") == 1
    assert value(at("index_conflict", 120), "settle_known") == 0


def test_volatility_matches_hand_calculation_and_zero_is_not_missing():
    s, truth = at("normal", 300), {k.second: float(k.value) for k in W.ticks}
    last = (s.sample.decision_time_ns - value(s, "index_age")) // SECOND
    squares = [(truth[k] / truth[k - 1] - 1) ** 2 for k in range(last - 59, last + 1)]
    assert value(s, "volatility_60s") == pytest.approx(math.sqrt(sum(squares) / 60) * 1e12, abs=0.6)
    flat = replace(W, ticks=tuple(replace(k, value=Decimal(60000)) for k in W.ticks))
    assert value(one("normal", 300, flat), "volatility_60s") == 0


def test_stale_or_absent_index_gives_reason_but_keeps_its_age():
    t = CLOSE["normal"] - 300 * SECOND
    stale = one("normal", 300, replace(W, ticks=tuple(k for k in W.ticks if k.second * SECOND < t - 20 * SECOND)))
    assert reason(stale, "index_last") == reason(stale, "distance") == reason(stale, "volatility_60s") == "stale"
    assert value(stale, "index_age") == 21 * SECOND
    assert reason(one("normal", 300, replace(W, ticks=())), "index_last") == "not_yet_available"


def test_broken_or_one_sided_book_is_not_filled():
    broken, half = at("book_break", 60), at("one_sided_book", 60)
    assert reason(broken, "bid") == reason(broken, "bid_depth") == "invalid_book"
    assert reason(half, "ask") == reason(half, "spread") == "no_level"
    assert value(half, "bid") is not None and value(half, "ask_depth") == 0  # 空的一侧是真实的零


def test_sequences_have_fixed_grids_and_the_tape_keeps_the_latest():
    for s in ALL.values():
        index, book, _, feed = s.sequences
        assert len(feed.steps) == 60
        assert (len(index.steps), len(book.steps), len(book.steps[0].values)) == (600, 60, 20)
        assert index.steps[-1].at_ns == book.steps[-1].at_ns == s.sample.decision_time_ns
    full, cut = at("normal", 60).sequences[2], one("normal", 60, spec=x.Spec(max_trades=3)).sequences[2]
    assert cut.truncated and not full.truncated and [k.values for k in cut.steps] == [k.values for k in full.steps[-3:]]


def test_results_must_match_the_planned_quarter_and_carry_evidence():
    quarter, r = 900 * SECOND, next(r for r in W.results if W.scenarios[r.close_ns] == "normal")
    early = next(r for r in W.results if W.scenarios[r.close_ns] == "closed_early")
    for bad in (replace(r, ticker="OTHER"), replace(r, evidence_id=None), replace(r, known_at_ns=r.settled_ns - 1), replace(r, close_ns=r.close_ns + quarter),
                replace(r, closed_ns=r.close_ns + 1), replace(r, closed_ns=r.close_ns - quarter), replace(r, closed_ns=r.settled_ns + 1)):  # fmt: skip
        with pytest.raises(ValueError):
            x.label_rows("synthetic", W.plan, W.contracts(), [bad])
    with pytest.raises(ValueError, match="多份"):
        x.label_rows("synthetic", W.plan, W.contracts(), [r, r])
    assert early.closed_ns == early.close_ns - 45 * SECOND and len(x.label_rows("synthetic", W.plan, W.contracts(), [r, early])) == 2


def test_a_result_must_name_the_event_of_its_contract():
    """BTC-117-05：市场与全部时刻都对、只有事件不对的结果不得写成标签。事件名与市场名本可不同，不能拿两者相比。"""
    r = next(r for r in W.results if W.scenarios[r.close_ns] == "normal")
    with pytest.raises(ValueError, match="事件"):
        x.label_rows("synthetic", W.plan, W.contracts(), [replace(r, event_ticker="OTHER")])
    named = lambda f: replace(f, value=replace(f.value, definition=replace(f.value.definition, event_ticker="SYN-EVENT"))) if f.entity[2] == r.ticker else f  # noqa: E731
    w = replace(W, definitions=tuple(named(f) for f in W.definitions))
    assert x.label_rows("synthetic", w.plan, w.contracts(), [replace(r, event_ticker="SYN-EVENT")])[0].event_ticker == "SYN-EVENT"
    with pytest.raises(ValueError, match="事件"):
        x.label_rows("synthetic", w.plan, w.contracts(), [r])
    with pytest.raises(ValueError, match="定义"):
        x.label_rows("synthetic", W.plan, replace(W, definitions=()).contracts(), [r])


def test_rounding_changes_the_manifest_but_not_the_features():
    """BTC-117-06：舍入只影响标签，端点决定窗口取哪些秒。"""
    of = lambda *c: x.Spec(convention=Convention(*c))  # noqa: E731
    made = lambda s: synthetic.manifest(W, seed=1, commit="test", spec=s)  # noqa: E731
    down, half = of("down", "close_exclusive"), of("half_up", "close_exclusive")
    assert x.feature_set(down) == x.feature_set(half) and one("normal", 10, spec=down) == one("normal", 10, spec=half)
    assert made(down).snapshot_id != made(half).snapshot_id


def test_plan_must_name_each_quarter_and_contract_once():
    a, b = W.plan[:2]
    for plan, what in (([a, a], "刻钟"), ([a, replace(b, ticker=a.ticker)], "合约")):
        for use in (lambda p: x.universe("synthetic", p, W.contracts()), lambda p: x.label_rows("synthetic", p, W.contracts(), [])):
            with pytest.raises(ValueError, match=what):
                use(plan)
    with pytest.raises(ValueError, match="不属于"):  # 定义的收盘在另一个刻钟
        x.universe("synthetic", [replace(a, ticker=b.ticker)], W.contracts())


def test_failed_build_publishes_nothing(tmp_path, monkeypatch):
    real = synthetic.world
    moved = lambda **kw: replace(w := real(**kw), results=(replace(w.results[0], close_ns=w.results[0].close_ns + 900 * SECOND), *w.results[1:]))  # noqa: E731
    monkeypatch.setattr(synthetic, "world", moved)
    assert main(["build", "--out", str(tmp_path / "a"), "--quarters", "2"]) == 1
    monkeypatch.setattr(synthetic, "world", real)
    monkeypatch.setattr("kqr.samples.btc15m.__main__.write_settled", lambda *_, **k: (_ for _ in ()).throw(OSError("磁盘")))
    assert main(["build", "--out", str(tmp_path / "a"), "--quarters", "2"]) == 1
    assert not list(tmp_path.iterdir())


def test_a_contract_closing_at_midnight_belongs_to_the_day_of_its_decisions(tmp_path):
    """按决策时刻的 UTC 日分区。零点收盘的合约七行都在前一日，零点后开盘的都在当日，同一合约不跨分区。"""
    midnight = 1_768_521_600
    make(tmp_path / "a", quarters=2, scenarios=("normal",), start_s=midnight - 900)
    d, day = Dataset(tmp_path / "a/dataset"), 86_400 * SECOND
    assert len(list((tmp_path / "a/dataset/features").iterdir())) == 2
    before, after = ([s.sample.entity[2] for s in d.slices(start_ns=a, end_ns=a + day)] for a in (midnight * SECOND - day, midnight * SECOND))
    assert before == [str(midnight)] * 7 and after == [str(midnight + 900)] * 7


def test_command_line_rebuild_is_identical_and_labels_cannot_reach_features(tmp_path):
    for name, jobs in (("a", "1"), ("b", "2")):
        assert main(["build", "--out", str(tmp_path / name), "--quarters", "3", "--jobs", jobs]) == 0
    a, b = (Dataset(tmp_path / n / "dataset").manifest for n in "ab")
    assert a == b
    flipped = replace(W, results=tuple(replace(r, result={"yes": "no", "no": "yes"}.get(r.result)) for r in W.results))
    assert synthetic.manifest(flipped, seed=1, commit="c").snapshot_id == synthetic.manifest(W, seed=1, commit="c").snapshot_id
    assert main(["build", "--out", str(tmp_path / "a")]) == 1 == main(["build", "--out", str(tmp_path / "y"), "--quarters", "0"])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a", "b"]
