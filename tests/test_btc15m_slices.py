"""KXBTC15M 决策切片。全部为合成数据。反例：迟到、缺秒、冲突、平局、提早收盘、维护内挂牌、未来数据被改。"""

import json
import math
from dataclasses import replace
from decimal import Decimal

import pyarrow.parquet as pq
import pytest

from kqr.samples.btc15m import dataset
from kqr.samples.btc15m.__main__ import main
from kqr.models.btc15m.inputs import SECOND, IndexTick
from kqr.models.btc15m.settlement import Convention, window_seconds
from kqr.samples.btc15m.slices import CONFLICT, MISSING, OBSERVED, REMAINING_S, Cell, Planned, Spec, audit, build, planned, sample_id, slice_at
from kqr.samples.btc15m.synthetic import SCENARIOS, START_S, world

SPEC = Spec()
W = world()
CLOSE = {k: c for c, k in W.scenarios.items()}


def at(kind, remaining, w=W, spec=SPEC):
    return slice_at(w.source(), next(p for p in w.plan if p.close_ns == CLOSE[kind]), remaining, spec)


def value(s, name):
    return s.cells[name].value


def reason(s, name):
    return s.cells[name].reason


def closing(s):
    return next(a for a in audit(W.source(), s, SPEC) if a.scope == "settlement")


# —— 样本全集 ——

def test_every_planned_quarter_has_seven_rows_even_when_nothing_was_listed():
    rows = build(W.source(), W.plan, SPEC)
    assert len(rows) == len(W.plan) * 7 == len({s.sample_id for s in rows})
    assert {(s.entity, s.remaining_s) for s in rows} == {(p.entity, d) for p in W.plan for d in REMAINING_S}
    missing = at("unobserved", 300)
    assert missing.abandoned == reason(missing, "bid_e4") == reason(missing, "strike_e2") == "unobserved_listing"
    assert value(missing, "index_last_e8") is not None  # 指数照常可见，只是没有合约


def test_maintenance_never_removes_a_quarter_but_proof_of_absence_does():
    """维护日历只是候选：维护内实际挂牌的照常取样，未观测到的留待核对，有证据确认未挂牌才豁免。"""
    step = 900 * SECOND
    start = START_S // 900 * 900 * SECOND
    plan = planned(start, start + 3 * step, {start + step: "A"}, absent={start + 2 * step: "notice-1"}, maintenance=[(start, start + 3 * step)])
    assert [(p.status, p.in_maintenance) for p in plan] == [("listed", True), ("verified_absent", True), ("unobserved", True)]
    assert {s.close_ns for s in build(W.source(), plan, SPEC)} == {start + step, start + 3 * step}
    assert at("listed_in_maintenance", 60).abandoned is None
    with pytest.raises(ValueError, match="不在计划"):
        planned(start, start + step, {start + 1: "A"})
    with pytest.raises(ValueError, match="同时"):
        Planned(start, "A", "notice-1")


def test_sample_key_follows_identity_and_definition_only():
    s = at("normal", 60)
    assert s.sample_id == sample_id("synthetic", s.entity, s.decision_ns, SPEC)
    assert s.sample_id != sample_id("prod", s.entity, s.decision_ns, SPEC)
    for changed in (replace(SPEC, levels=3), replace(SPEC, vol_windows_s=(60, 300)), replace(SPEC, convention=Convention("down", "close_exclusive"))):
        assert at("normal", 60, spec=changed).sample_id != s.sample_id
    assert s.sample_id == at("normal", 60, replace(W, ticks=W.ticks[:10])).sample_id


# —— 防泄漏 ——

@pytest.mark.parametrize("kind", SCENARIOS)
def test_future_records_never_change_a_slice(kind):
    """决策之后才可见的定义、盘口、逐笔、指数，改成任何值或整个删去，切片逐字段不变。"""
    for d in (840, 120, 30, 10):
        t, before = CLOSE[kind] - d * SECOND, at(kind, d)
        past = lambda rows: tuple(x for x in rows if x.available_at_ns <= t)  # noqa: E731
        future = lambda rows, change: tuple(x if x.available_at_ns <= t else change(x) for x in rows)  # noqa: E731
        cut = replace(W, definitions=past(W.definitions), books=past(W.books), trades=past(W.trades), ticks=past(W.ticks))
        bent = replace(W, definitions=future(W.definitions, lambda f: replace(f, value=replace(f.value, comparison="less"))), books=future(W.books, lambda f: replace(f, value=None)),
                       trades=future(W.trades, lambda x: replace(x, count_e2=10**9)), ticks=future(W.ticks, lambda x: replace(x, value=x.value * 2)))  # fmt: skip
        assert at(kind, d, cut) == before
        assert at(kind, d, bent) == before


def test_slice_does_not_depend_on_input_order():
    shuffled = replace(W, ticks=W.ticks[::-1], books=W.books[::-1], trades=W.trades[::-1], definitions=W.definitions[::-1])
    for kind in ("normal", "index_conflict"):
        assert at(kind, 30, shuffled) == at(kind, 30)


def test_backfill_without_visible_time_stays_invisible():
    extra = tuple(replace(x, available_at_ns=None, value=Decimal(1), evidence_id="backfill") for x in W.ticks)
    assert at("index_gap_in_window", 30, replace(W, ticks=W.ticks + extra)) == at("index_gap_in_window", 30)


# —— 目标价 ——

def test_late_strike_is_not_used_for_earlier_decisions():
    early, later = at("strike_late", 840), at("strike_late", 600)
    assert early.abandoned == reason(early, "strike_e2") == reason(early, "distance_e8") == "strike_pending"
    opened = CLOSE["strike_late"] - 900 * SECOND
    assert later.abandoned is None and value(later, "strike_first_visible_ns") == opened + 100 * SECOND
    assert value(later, "distance_e8") == value(later, "index_last_e8") - value(later, "strike_e2") * 10**6


def test_first_visible_time_restarts_when_the_strike_changes():
    first = next(f for f in W.definitions if f.entity[2].endswith(str(CLOSE["normal"] // SECOND)) and f.order == (1,))
    d = first.value.definition
    again = lambda order, seconds, strike: replace(first, order=(order,), value=replace(first.value, definition=replace(d, floor_strike=strike, definition_sha256=str(order))), evidence_id=f"v{order}", available_at_ns=first.available_at_ns + seconds * SECOND)  # noqa: E731
    revised = replace(W, definitions=(*W.definitions, again(2, 60, "1.00"), again(3, 90, d.floor_strike)))
    assert value(at("normal", 300, revised), "strike_first_visible_ns") == first.available_at_ns + 90 * SECOND
    touched = replace(W, definitions=(*W.definitions, replace(again(2, 60, d.floor_strike), value=replace(first.value, definition=replace(d, can_close_early=False)))))
    assert value(at("normal", 300, touched), "strike_first_visible_ns") == first.available_at_ns


def test_early_close_is_listed_separately_once_it_has_been_announced():
    before, known, after = (at("closed_early", d) for d in (120, 60, 30))
    assert value(before, "visible_close_ns") == before.close_ns and before.abandoned is None
    assert value(known, "visible_close_ns") == known.close_ns - 45 * SECOND and known.abandoned is None
    assert after.abandoned == "closed_early"
    assert value(before, "settle_known_count") == 0 < value(known, "settle_known_count")


# —— 指数 ——

@pytest.mark.parametrize("endpoint", ["close_inclusive", "close_exclusive"])
def test_settlement_samples_match_hand_count(endpoint):
    s = at("normal", 30, spec=replace(SPEC, convention=Convention("half_up", endpoint)))
    now = s.decision_ns // SECOND
    truth = {x.second: x.value for x in W.ticks}
    seconds = [x for x in window_seconds(s.close_ns // SECOND, endpoint) if x < now]  # 决策当秒的值 200 毫秒后才到
    assert value(s, "settle_known_count") == len(seconds) == (29 if endpoint == "close_inclusive" else 30)
    assert value(s, "settle_known_sum_e8") == sum(int(truth[x] * 10**8) for x in seconds)
    assert (value(s, "settle_gap_count"), value(s, "settle_awaited_count")) == (0, 1)


def test_late_and_lost_seconds_look_the_same_then_and_differ_afterwards():
    """收盘前 40 秒那一点，一份晚到 15 秒，一份从未收到。收盘前 30 秒决策时两者都只是缺口。"""
    late, lost = at("index_late_in_window", 30), at("index_gap_in_window", 30)
    for s in (late, lost):
        assert value(s, "settle_gap_count") == 1
    assert (closing(late).late, closing(late).never, closing(late).max_delay_ns) == (2, 0, 15 * SECOND)  # 另一秒是决策当秒
    assert (closing(lost).late, closing(lost).never) == (1, 1)
    assert value(at("index_late_in_window", 10), "settle_gap_count") == 0
    assert value(at("index_gap_in_window", 10), "settle_gap_count") == 1


def test_conflicting_second_blocks_what_it_touches_only():
    s = at("index_conflict", 30)
    assert reason(s, "settle_known_sum_e8") == reason(s, "volatility_60s_e12") == "conflict"
    assert value(s, "index_last_e8") is not None and value(s, "bid_e4") is not None
    assert s.sequences.index_state.count(CONFLICT) == 1
    assert at("index_conflict", 120).cells["settle_known_count"].value == 0


def test_volatility_matches_hand_calculation_and_zero_is_not_missing():
    s = at("normal", 300)
    last = value(s, "index_source_ns") // SECOND
    truth = {x.second: float(x.value) for x in W.ticks}
    squares = [(truth[k] / truth[k - 1] - 1) ** 2 for k in range(last - 59, last + 1)]
    assert value(s, "volatility_60s_e12") == pytest.approx(math.sqrt(sum(squares) / 60) * 1e12, abs=0.6)
    flat = replace(W, ticks=tuple(replace(x, value=Decimal(60000)) for x in W.ticks))
    assert value(at("normal", 300, flat), "volatility_60s_e12") == 0


def test_stale_or_absent_index_gives_reason_but_keeps_its_age():
    t = CLOSE["normal"] - 300 * SECOND
    stale = at("normal", 300, replace(W, ticks=tuple(x for x in W.ticks if x.second * SECOND < t - 20 * SECOND)))
    assert reason(stale, "index_last_e8") == reason(stale, "distance_e8") == reason(stale, "volatility_60s_e12") == "stale"
    assert value(stale, "index_age_ns") == 21 * SECOND
    assert reason(at("normal", 300, replace(W, ticks=())), "index_last_e8") == "index_not_visible"


def test_other_spot_price_is_refused_as_settlement_index():
    spot = IndexTick("SOME_EXCHANGE_SPOT", W.ticks[0].second + 1700, Decimal(1), 1, "spot")
    near = replace(spot, second=CLOSE["normal"] // SECOND - 100)
    with pytest.raises(ValueError, match="BRTI"):
        at("normal", 60, replace(W, ticks=(*W.ticks, near)))


# —— 盘口与逐笔 ——

def test_broken_or_one_sided_book_is_not_filled():
    broken, half = at("book_break", 60), at("one_sided_book", 60)
    assert reason(broken, "bid_e4") == reason(broken, "bid_depth_e2") == "invalid_book"
    assert reason(half, "ask_e4") == reason(half, "spread_e4") == "one_sided_book"
    assert value(half, "bid_e4") is not None and value(half, "ask_depth_e2") == 0  # 空的一侧是真实的零


def test_no_trades_counts_as_zero_only_while_the_feed_was_continuous():
    silent = replace(W, trades=())
    assert value(at("normal", 60, silent), "trade_count") == value(at("normal", 60, silent), "taker_yes_e2") == 0
    recovered = at("book_break", 10)
    assert value(recovered, "bid_e4") is not None and reason(recovered, "trade_count") == "trade_window_unproven"


def test_sequences_have_fixed_shape_and_marked_padding():
    spec = replace(SPEC, max_trades=3)
    for kind in SCENARIOS:
        for d in (840, 60, 10):
            q = at(kind, d, spec=spec).sequences
            assert {len(getattr(q, f"index_{x}")) for x in ("state", "e8", "offset_ns", "received_offset_ns")} == {600}
            assert (len(q.book_reason), len(q.book_levels), len(q.book_price_e4), len(q.book_count_e2)) == (60, 120, 600, 600)
            assert all((v == 0) == (s != OBSERVED) for v, s in zip(q.index_e8, q.index_state, strict=True))
            for i, n in enumerate(q.book_levels):
                level = q.book_price_e4[i * 5 : i * 5 + 5]
                assert all(level[:n]) and not any(level[n:]) and (n == 0 or q.book_reason[i // 2] is None)
            assert max(q.index_offset_ns) <= 0 and max(q.index_received_offset_ns) <= 0 and max(q.trade_offset_ns, default=0) <= 0
    full, cut = at("normal", 60).sequences, at("normal", 60, spec=spec).sequences
    assert cut.trade_offset_ns == full.trade_offset_ns[-3:] and cut.trades_dropped == len(full.trade_offset_ns) - 3
    assert at("normal", 60).sequences.index_state[-1] == MISSING


def test_cell_rejects_value_without_time_or_reason_conflict():
    for bad in ({"value": None}, {"value": 1, "reason": "stale", "available_at_ns": 1}, {"value": 1}, {"value": 1.5, "available_at_ns": 1}, {"value": True, "available_at_ns": 1}):
        with pytest.raises(ValueError):
            Cell(**bad)


# —— 数据集 ——

def write(path, w=W, spec=SPEC):
    return dataset.write(path, w.source(), w.plan, w.results, spec, origin={"kind": "synthetic"})


def test_rebuild_is_identical_and_labels_cannot_reach_features(tmp_path):
    first, again = write(tmp_path / "a"), write(tmp_path / "b")
    assert first == again == dataset.verify(tmp_path / "a")
    flipped = tuple(replace(r, result={"yes": "no", "no": "yes"}.get(r.result), value_e2=1) for r in W.results)
    changed = write(tmp_path / "c", replace(W, results=flipped))
    differs = {n.split("/")[0] for n in first["files"] if first["files"][n] != changed["files"][n]}
    assert differs == {"labels"}


def test_dataset_rows_cover_universe_and_tie_resolves_yes(tmp_path):
    write(tmp_path / "a")
    rows = {t: dataset.read(tmp_path / "a", t).to_pylist() for t in ("universe", "features", "sequences", "labels")}
    assert [r["sample_id"] for r in rows["features"]] == [r["sample_id"] for r in rows["sequences"]]
    assert not {"result", "value_e2", "settled_ns"} & set(rows["features"][0])
    labels = {r["entity"]: r for r in rows["labels"]}
    tie = labels[f"KXBTC15M@{CLOSE['tie'] // SECOND}"]
    assert (tie["result"], tie["value_e2"]) == ("yes", 6_000_000)
    assert labels[f"KXBTC15M@{CLOSE['unsettled'] // SECOND}"]["status"] == "unsettled"
    c = json.loads((tmp_path / "a/coverage.json").read_text())
    assert c["quarters"] == {"planned": 12, "listed": 11, "unobserved": 1, "in_maintenance": 2} and c["samples"] == 84
    assert c["labels"] == {"settled": 10, "unsettled": 1} and c["by_remaining_s"]["840"]["abandoned"] == {"strike_pending": 1, "unobserved_listing": 1}


def test_no_samples_is_reported_as_insufficient_evidence():
    assert dataset.coverage((), (), (), ())["evidence"] == "insufficient"


def test_results_must_match_the_plan_and_carry_evidence():
    r = next(r for r in W.results if r.result)
    for bad in ([r, replace(r, value_e2=1)], [replace(r, ticker="OTHER")], [replace(r, evidence_id=None)], [replace(r, known_at_ns=r.settled_ns - 1)]):
        with pytest.raises(ValueError):
            dataset.label_rows("synthetic", W.plan, bad)


def test_command_line_builds_checks_and_fails_without_leftovers(tmp_path, capsys):
    out = tmp_path / "x"
    assert main(["build", "--out", str(out), "--quarters", "2"]) == 0 == main(["check", "--root", str(out)])
    assert main(["build", "--out", str(out)]) == 1
    assert main(["build", "--out", str(tmp_path / "y"), "--quarters", "0"]) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x"]
    part = next(out.glob("features/*/*.parquet"))
    pq.write_table(pq.read_table(part).slice(1), part)
    assert main(["check", "--root", str(out)]) == 1
    assert "摘要不符" in capsys.readouterr().err
