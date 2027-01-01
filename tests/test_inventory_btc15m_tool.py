"""BTC 15 分钟数据盘点：逐刻钟、逐决策点说明可用与否及原因。全部为合成数据。"""

import importlib.util
import json
import re
import shutil
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest
from test_book import Books
from test_cfbench import tick
from test_contracts import AVERAGE, GRID, TERMS, approve, series_body
from test_rules import btc

from kqr.book.build import write_books
from kqr.catalog import settlements
from kqr.catalog.rules import template
from kqr.external.cfbench import HISTORY_PATH
from kqr.ingest.segments import SegmentStore

spec = importlib.util.spec_from_file_location("inventory_btc15m", Path(__file__).parents[1] / "tools/inventory_btc15m.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

CLOSE = 1_893_510_000  # 2030-01-01T15:00:00Z
OPEN, S = CLOSE - 900, 10**9
LEFT = (840, 600, 300, 120, 60, 30, 10)
MARKET = btc()["ticker"]
STRIKE, FINAL = "60123.45", "60234.56"


def iso(s):
    return tool.iso(s)


def row(**kw):
    return {**btc(strike_type="greater_or_equal", floor_strike=Decimal(STRIKE)), "exchange_index": 2, "can_close_early": True, "latest_expiration_time": iso(CLOSE + 604_800), "settlement_timer_seconds": 1,
            "price_ranges": GRID, "updated_time": iso(OPEN), "status": "active", "result": "", **kw}  # fmt: skip


def settled_row(**kw):
    return row(**{"updated_time": iso(CLOSE + 40), "status": "finalized", "result": "yes", "settlement_value_dollars": "1.0000", "expiration_value": FINAL, "settlement_ts": iso(CLOSE + 30), **kw})


MADE = {}  # 输入 → 已生成的目录，只供复制


@pytest.fixture(autouse=True, scope="module")
def made_once(tmp_path_factory):
    """盘口库、实录与历史目录很大，而多数用例只改目录记录。输入相同的只真实生成一次，每例拿自己的可写副本。"""
    MADE["root"] = tmp_path_factory.mktemp("made")
    yield
    MADE.clear()


def kept(name, *given):
    """given 为决定内容的全部字段。"""
    def wrap(make):
        def go(self):
            out, key = self.root / name, (name, repr([getattr(self, g) for g in given]))
            if key not in MADE:
                make(self)
                MADE[key] = shutil.copytree(out, MADE["root"] / str(len(MADE)))
            else:
                shutil.copytree(MADE[key], out)
            return out
        return go
    return wrap


class World:
    """一份各项齐全的合约，各用例改动其中一项。时刻一律为 Unix 秒。"""

    def __init__(self, root):
        self.root, self.env = root, "synthetic"
        self.pages = [(OPEN + 1, "/markets", row()), (CLOSE + 60, "/markets", settled_row())]
        self.frames = []  # (收到时刻, 合约, 事件, 其他字段)，序号默认依次递增；seq、conn、kind 属于帧而不是正文
        self.nested = None  # 嵌在事件页里的市场
        self.written = str  # 目录页原文的写法
        self.seconds = {s: 0.3 for s in range(OPEN - 700, CLOSE + 1)}  # 源时刻 → 晚到几秒
        self.wrong = {}  # 源时刻 → 另一份不同的数值
        self.book_gap, self.book_late, self.one_sided = (), (), ()
        self.levels = {"yes": [["0.4000", "10.00"]], "no": [["0.5000", "5.00"]]}
        self.hours = (CLOSE - 7200, CLOSE - 3600, CLOSE)

    def records(self):
        d = self.root / "records"
        with SegmentStore(d, environment=self.env) as s:
            page = lambda at, path, body, **params: s.append({"kind": "rest_page", "source": "kalshi_rest", "path": path, "params": params, "received_at_ns": at * S, "raw": self.written(json.dumps(body, default=float))})  # noqa: E731
            page(OPEN - 900, "/series/SYNBTC", series_body("SYNBTC", "Synthetic Index"))
            s.append({"kind": "contract_terms", "url": TERMS, "blob_sha256": "a" * 64, "size_bytes": 1, "received_at_ns": (OPEN - 899) * S})
            page(OPEN - 898, "/events", {"events": [{"event_ticker": btc()["event_ticker"], "series_ticker": "SYNBTC"}], "cursor": ""})
            if self.nested:
                page(OPEN - 897, "/events", {"events": [{"event_ticker": btc()["event_ticker"], "series_ticker": "SYNBTC", "markets": self.nested}], "cursor": ""}, with_nested_markets="true")
            for at, path, *rows in self.pages:
                page(at, path, {"markets": rows, "cursor": ""}, series_ticker="SYNBTC")
            for n, (at, ticker, event, kw) in enumerate(self.frames, 1):
                msg = {"type": "market_lifecycle_v2", "sid": 1, "seq": kw.get("seq", n), "sending_ts_ms": at * 1000, "msg": {"market_ticker": ticker, "event_type": event, **{k: v for k, v in kw.items() if k not in ("seq", "conn", "kind", "sid", "written")}}}
                if kw.get("kind"):
                    msg = {**msg, "type": kw["kind"], "msg": {"event_ticker": ticker}}
                if "sid" in kw:
                    msg["sid"] = kw["sid"]
                msg = {k: v for k, v in msg.items() if v is not None}
                s.append({"source": "kalshi_ws", "connection_instance_id": kw.get("conn", "c"), "kind": "ws_frame", "received_at_ns": at * S, "raw": kw.get("written", str)(json.dumps(msg))})
        return d

    @kept("books", "levels", "book_gap", "book_late", "one_sided")
    def books(self):
        t = Books().open(OPEN, markets=(MARKET,))
        t.snap(OPEN + 1, 1, MARKET, levels=self.levels)
        for n, at in enumerate((x for x in range(OPEN + 2, CLOSE) if x not in self.book_gap), 2):
            if at in self.one_sided:
                t.delta(at, n, MARKET, side="no", price="0.5000", d="-5.00" if at == self.one_sided[0] else "5.00")
                continue
            t.delta(at, n, MARKET, **({"ts_ms": (at - 20) * 1000} if at in self.book_late else {}))
        write_books(t.rows, self.root / "books")

    @kept("live", "env", "seconds", "wrong")
    def live(self):
        rows = [(s + late, s, "60000.25") for s, late in self.seconds.items()] + [(s + 0.4, s, v) for s, v in self.wrong.items()]
        with SegmentStore(self.root / "live", environment=self.env) as s:
            for n, (at, source, value) in enumerate(sorted(rows)):
                s.append({"source": "kalshi_ws", "connection_instance_id": "c", "kind": "ws_frame", "received_at_ns": round(at * 1000) * 10**6, "raw": json.dumps(tick(source * 1000, value, seq=n))})

    @kept("history", "env", "hours")
    def history(self):
        with SegmentStore(self.root / "history", environment=self.env) as s:
            for h in self.hours:
                body = {"data": {"payload": [{"time": ms, "value": "60000.25"} for ms in range(h * 1000, (h + 3600) * 1000, 1000)]}}
                s.append({"kind": "rest_page", "source": "kalshi_rest", "path": HISTORY_PATH, "params": {}, "period_start_s": h, "received_at_ns": (CLOSE + 9000) * S, "backfilled_at_ns": (CLOSE + 9000) * S, "visibility_tier": "V3", "raw": json.dumps(body)})


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(tool, "SERIES", "SYNBTC")
    monkeypatch.setattr(tool, "APPROVALS", (approve(template(row(), series_body("SYNBTC", "Synthetic Index")["series"]).fingerprint, AVERAGE),))
    return World(tmp_path)


@pytest.fixture
def take(world, capsys):
    def go(*extra, first=OPEN - 900, last=CLOSE + 900, without=(), notes=None, out=None):
        inputs = {"--records": world.records, "--books": world.books, "--index-live": world.live, "--index-history": world.history}
        args = [str(x) for k, make in inputs.items() if k not in without for x in (k, make())]
        if notes is not None:
            (world.root / "notes.json").write_text(json.dumps(notes))
            args += ["--notes", str(world.root / "notes.json")]
        out = out or world.root / "out.json"
        code = tool.main([*args, "--from", iso(first), "--to", iso(last), "--out", str(out), *extra])
        text = capsys.readouterr()
        if code:
            return code, text.err
        return json.loads(text.out), json.loads(out.read_text())

    return go


def slot(detail, close=CLOSE):
    return next(c for c in detail["slots"] if c["close"] == iso(close))


def missing(detail):
    return {p["left_s"]: p["missing"] for p in slot(detail)["points"]}


def test_a_complete_contract_is_usable_at_every_point_and_unlisted_quarters_stay_in_the_denominator(take):
    summary, detail = take()
    assert missing(detail) == {n: [] for n in LEFT}
    assert summary["slots"] == {"planned": 3, "listed": 1, "unobserved": 2, "ambiguous": 0, "in_maintenance": 0}
    assert summary["samples"] == {"planned": 21, "comparable": 7, "comparable_with_forward_label": 7}
    assert summary["by_left"]["840"] == {"planned": 3, "comparable": 1, "missing": {"contract:unobserved_listing": 2}}
    c = slot(detail)
    assert c["label"] == {"state": "usable", "tier": "V1"} and c["settlement_window"]["live"] == {"missing": 0, "after_close": 0, "conflict": 0, "max_delay_ms": 300}
    assert c["settlement_window"]["history_missing"] == 0
    assert c["points"][0]["index"] == {"due": 600, "visible": 599, "late": 1, "never": 0, "conflict": 0, "age_s": 1}
    assert c["points"][1]["book"] == {"steps": 60, "certified": 60, "causes": {}} and c["points"][1]["trades"] == "not_checked"
    assert slot(detail, CLOSE + 900)["points"][0]["missing"] == ["contract:unobserved_listing"]


def test_an_unapproved_rule_mapping_leaves_nothing_comparable(world, take, monkeypatch):
    """其余材料完整，只差批准。假设批准的统计另列，不进正式计数。"""
    monkeypatch.setattr(tool, "APPROVALS", tuple(replace(a, status="proposed") for a in tool.APPROVALS))
    world.pages.insert(0, (OPEN + 1, "/markets", row(floor_strike=None, strike_type=None, updated_time=iso(OPEN - 5))))
    world.pages[1] = (OPEN + 400, "/markets", row(updated_time=iso(OPEN + 399)))
    summary, detail = take()
    assert missing(detail) == {n: ["contract:needs_mapping"] for n in LEFT}
    assert summary["rule_mapping"] == {"proposed": 1} and summary["samples"] == {"planned": 21, "comparable": 0, "comparable_with_forward_label": 0}
    assert all(g["comparable"] == 0 for k in ("by_left", "by_close_hour") for g in summary[k].values())
    assert {p["left_s"]: p["exploratory_if_mapped"]["missing"] for p in slot(detail)["points"]} == {n: ["contract:strike_pending"] if n >= 600 else [] for n in LEFT}
    assert summary["exploratory_if_mapped"] == {"comparable": 5, "first_missing": {"contract:strike_pending": 2, "contract:unobserved_listing": 14}}


def test_an_approved_mapping_has_no_exploratory_part(take):
    summary, detail = take()
    assert summary["rule_mapping"] == {"mapped": 1} and summary["samples"]["comparable"] == 7
    assert summary["exploratory_if_mapped"] is None and "exploratory_if_mapped" not in slot(detail)["points"][0]


def test_rules_changed_since_the_review_are_missing(take, monkeypatch):
    monkeypatch.setattr(tool, "APPROVALS", tuple(replace(a, terms_sha256="b" * 64) for a in tool.APPROVALS))
    _, detail = take()
    assert set(map(tuple, missing(detail).values())) == {("contract:needs_mapping",)}


def test_a_target_published_late_is_missing_only_before_it_was_received(world, take):
    world.pages.insert(0, (OPEN + 1, "/markets", row(floor_strike=None, strike_type=None, updated_time=iso(OPEN - 5))))
    world.pages[1] = (OPEN + 400, "/markets", row(updated_time=iso(OPEN + 399)))
    _, detail = take()
    assert [n for n, why in missing(detail).items() if why == ["contract:strike_pending"]] == [840, 600]
    assert missing(detail)[300] == []


def test_a_listing_first_seen_after_the_close_is_not_visible_at_any_decision(world, take):
    world.pages = [(CLOSE + 7200, "/historical/markets", settled_row())]
    _, detail = take()
    assert set(map(tuple, missing(detail).values())) == {("contract:not_yet_available",)} and slot(detail)["label"] == {"state": "usable", "tier": "V3"}


def test_seconds_missing_from_the_settlement_window_only_affect_points_inside_it(world, take):
    del world.seconds[CLOSE - 45]
    world.seconds[CLOSE - 20] = 15
    _, detail = take()
    got = missing(detail)
    assert got[60] == [] and got[30] == ["index:settlement_gap"] and got[10] == ["index:settlement_gap"]
    last = slot(detail)["points"][-1]["index"]
    assert (last["visible"], last["never"], last["late"]) == (597, 1, 2)
    assert slot(detail)["settlement_window"]["live"] == {"missing": 1, "after_close": 0, "conflict": 0, "max_delay_ms": 15000}


@pytest.mark.parametrize("change, left, reason", [
    (lambda w: [w.seconds.pop(s) for s in range(CLOSE - 306, CLOSE - 298)], 300, "index:stale"),
    (lambda w: [w.seconds.pop(s) for s in range(CLOSE - 330, CLOSE - 320)], 300, "index:insufficient_history"),
    (lambda w: w.wrong.update({CLOSE - 400: "60000.26"}), 300, "index:conflict"),
    (lambda w: [w.seconds.pop(s) for s in range(OPEN - 700, CLOSE - 290)], 300, "index:not_yet_available"),
])  # fmt: skip
def test_why_the_index_cannot_be_used(world, take, change, left, reason):
    change(world)
    assert missing(take()[1])[left] == [reason]


def test_the_same_number_written_differently_is_not_a_conflict(world, take):
    world.wrong[CLOSE - 400] = "60000.250"
    assert missing(take()[1])[300] == []


def test_a_book_gap_is_missing_until_the_next_snapshot(world, take):
    world.book_gap = range(CLOSE - 340, CLOSE - 100)  # 序号照常连续，只是很久没有帧
    got = missing(take()[1])
    assert got[300] == ["book:stale"] and got[600] == [] and got[30] == []
    assert got[60] == ["book:stale"]  # 决策时已恢复，回看的前半段仍断着


def test_a_book_that_reached_us_late_is_visible_but_not_certified(world, take):
    """A 路晚了 20 秒才收到：当时看得到盘口，事后才知道它是旧的。"""
    world.book_late = range(CLOSE - 310, CLOSE - 298)
    _, detail = take()
    assert missing(detail)[300] == ["book:uncertified_received_late"] and missing(detail)[120] == []
    assert slot(detail)["points"][2]["book"]["certified"] < 60


@pytest.mark.parametrize("change, reason, sound", [
    (lambda w: setattr(w, "book_gap", range(CLOSE - 390, CLOSE - 329)), "stale", 30),  # 最后证明在 −391 秒，−359 至 −330 超过 30 秒
    (lambda w: setattr(w, "book_late", range(CLOSE - 340, CLOSE - 329)), "uncertified_received_late", 31),  # 失效段 [−360, −330)
    (lambda w: setattr(w, "one_sided", (CLOSE - 340, CLOSE - 329)), "one_sided", 60),
])  # fmt: skip
def test_a_look_back_that_failed_early_blocks_the_point_even_if_the_last_second_recovered(world, take, change, reason, sound):
    change(world)
    summary, detail = take()
    p = slot(detail)["points"][2]
    assert p["left_s"] == 300 and p["missing"] == [f"book:{reason}"] and p["book"]["certified"] == sound
    assert sum(p["book"]["causes"].values()) == p["book"]["causes"][reason] > 0 and summary["by_left"]["300"]["comparable"] == 0
    assert missing(detail)[120] == [] and missing(detail)[600] == []


def test_a_contract_that_moved_to_another_quarter_belongs_to_neither(world, take):
    world.pages.insert(0, (OPEN - 5, "/markets", row(close_time=iso(CLOSE + 900), updated_time=iso(OPEN - 6))))
    summary, _ = take()
    assert summary["slots"]["ambiguous"] == 2


def test_a_one_sided_book_is_named(world, take):
    world.levels = {"yes": [["0.4000", "10.00"]]}
    assert missing(take()[1])[600] == ["book:one_sided"]


def test_registered_intervals_with_unusable_receive_times_are_named(take):
    notes = [{"source": "book", "from": iso(CLOSE - 310), "to": iso(CLOSE - 305), "effect": "unusable", "why": "disk"}, {"source": "index", "from": iso(CLOSE - 15), "to": iso(CLOSE), "effect": "upper_bound", "why": "slow"}]
    summary, detail = take(notes=notes)
    assert {n for n, why in missing(detail).items() if why == ["book:receive_time_unusable"]} == {300}  # 回看 60 秒内碰到即算
    assert slot(detail)["points"][-1]["flags"] == ["index:receive_time_upper_bound"] and not slot(detail)["points"][0]["flags"]
    assert summary["flags"] == {"index:receive_time_upper_bound": 1}


@pytest.mark.parametrize("effect", ["unusable", "upper_bound"])
@pytest.mark.parametrize("age", [0, 1, 5])
@pytest.mark.parametrize("status", ["mapped", "proposed"])
def test_an_interval_is_checked_against_the_seconds_actually_used(world, take, monkeypatch, age, effect, status):
    """波动窗口从最新可见的一秒往前数 600 秒，不从决策时刻数。首秒碰到即算，再早一秒不算。"""
    monkeypatch.setattr(tool, "APPROVALS", tuple(replace(a, status=status) for a in tool.APPROVALS))
    t = CLOSE - 300
    world.seconds = {s: 0 for s in world.seconds if not t - age < s <= t}
    for start, hit in ((t - age - 600, True), (t - age - 601, False)):
        world.root = world.root / str(hit)
        world.root.mkdir()
        summary, detail = take(notes=[{"source": "index", "from": iso(start), "to": iso(start + 1), "effect": effect, "why": "disk"}])
        p = next(p for p in slot(detail)["points"] if p["left_s"] == 300)
        why = ["index:receive_time_unusable"] * (hit and effect == "unusable")
        told = p["missing"] if status == "mapped" else p["exploratory_if_mapped"]["missing"]
        assert p["index"]["age_s"] == age and told == why and p["flags"] == ["index:receive_time_upper_bound"] * (hit and effect == "upper_bound")
        assert p["missing"] == ["contract:needs_mapping"] * (status == "proposed") + why
        group = summary["by_left"]["300"]
        assert group["planned"] == 3 and group["comparable"] == (status == "mapped" and not why) and group["missing"].get("index:receive_time_unusable", 0) == len(why)
        assert summary["samples"]["planned"] == 21 and (status == "mapped" or summary["exploratory_if_mapped"]["first_missing"].get("index:receive_time_unusable", 0) >= len(why))


def test_a_second_received_before_its_source_time_is_still_covered(world, take):
    """两边时钟不齐时，收到时刻可以早于源时间。"""
    world.seconds[CLOSE - 900] = -1.5
    notes = [{"source": "index", "from": iso(CLOSE - 902), "to": iso(CLOSE - 901), "effect": "unusable", "why": "disk"}]
    assert missing(take(notes=notes)[1])[300] == ["index:receive_time_unusable"]


def test_a_conflict_before_the_seconds_actually_used_does_not_count(world, take):
    world.wrong = {CLOSE - 902: "60001.00"}  # 最新可见为 t−1，用到 t−601
    assert missing(take()[1])[300] == []


def test_a_book_interval_reaches_back_to_the_oldest_proof_a_look_back_may_rest_on(world, take):
    """回看的第一秒可以依据 30 秒前的证明。"""
    for start, hit in ((CLOSE - 389, True), (CLOSE - 390, False)):
        world.root = world.root / str(hit)
        world.root.mkdir()
        got = missing(take(notes=[{"source": "book", "from": iso(start), "to": iso(start + 1), "effect": "unusable", "why": "disk"}])[1])
        assert got[300] == ["book:receive_time_unusable"] * hit


def test_every_reason_is_listed_and_a_partition_keeps_one_each(world, take):
    world.levels, world.pages = {"yes": [["0.4000", "10.00"]]}, world.pages[:1]
    summary, detail = take()
    assert missing(detail)[600] == ["book:one_sided", "label:not_settled"]
    assert summary["by_left"]["600"]["missing"] == {"book:one_sided": 1, "label:not_settled": 1, "contract:unobserved_listing": 2}
    assert summary["first_missing"] == {"book:one_sided": 7, "contract:unobserved_listing": 14}


@pytest.mark.parametrize("page, state", [
    (row(updated_time=iso(CLOSE + 50)), "withdrawn"),
    (settled_row(updated_time=iso(CLOSE + 50), result="scalar", settlement_value_dollars="0.5000"), "scalar"),
    (settled_row(updated_time=iso(CLOSE + 50), result="odd"), "invalid"),
])  # fmt: skip
def test_a_result_that_cannot_be_used_is_not_a_label(world, take, page, state):
    world.pages.append((CLOSE + 70, "/markets", page))
    _, detail = take()
    assert slot(detail)["label"]["state"] == state and missing(detail)[840] == [f"label:{state}"]


def test_a_result_without_a_settlement_time_is_not_final(world, take):
    world.pages[1] = (CLOSE + 60, "/markets", settled_row(settlement_ts=None, status="determined"))
    assert slot(take()[1])["label"]["state"] == "not_final"


NO = {"result": "no", "settlement_value_dollars": "0.0000"}


@pytest.mark.parametrize("forward, past, state, tier", [
    ({"settlement_ts": None}, NO, "backfill_disagrees", "V1"),
    ({**NO, "settlement_ts": None}, {}, "backfill_disagrees", "V1"),
    ({}, NO, "backfill_disagrees", "V1"),
    ({"settlement_ts": None}, {"expiration_value": "60000.01"}, "backfill_disagrees", "V1"),
    ({"settlement_ts": None}, {}, "usable", "V3"),
    ({}, {"event_ticker": "SYNBTC-OTHER"}, "event_conflict", "V1"),
])  # fmt: skip
def test_the_label_state_is_the_one_the_label_store_would_give(world, take, forward, past, state, tier):
    world.pages[1:] = [(CLOSE + 60, "/markets", settled_row(**forward)), (CLOSE + 7200, "/historical/markets", settled_row(**past))]
    summary, detail = take()
    usable = state == "usable"
    assert slot(detail)["label"] == {"state": state, "tier": tier} and summary["labels"] == {state: 1}
    assert set(map(tuple, missing(detail).values())) == ({()} if usable else {(f"label:{state}",)})
    assert summary["samples"]["comparable"] == 7 * usable and all(g["comparable"] == usable for g in summary["by_left"].values())
    assert sum(g["comparable"] for g in summary["by_close_hour"].values()) == 7 * usable and summary["first_missing"].get(f"label:{state}", 0) == 7 * (not usable)


def test_samples_whose_label_has_only_backfill_are_counted_apart(world, take):
    world.pages[1:] = [(CLOSE + 60, "/markets", settled_row(settlement_ts=None)), (CLOSE + 7200, "/historical/markets", settled_row())]
    assert take()[0]["samples"] == {"planned": 21, "comparable": 7, "comparable_with_forward_label": 0}
    world.root = world.root / "forward"
    world.root.mkdir()
    world.pages.pop()
    world.pages[1] = (CLOSE + 60, "/markets", settled_row())
    assert take()[0]["samples"]["comparable_with_forward_label"] == 7


@pytest.fixture
def parsed(monkeypatch):
    """结算解析入口实际收到的内容。"""
    got = {"tables": 0, "raws": [], "pages": [], "results": []}
    init, page, result = settlements.SettlementTable.__init__, settlements._from_page, settlements._result

    def table(self, records):
        records = list(records)
        got["tables"] += 1
        got["raws"] += [r.get("raw", "") for r in records]
        init(self, records)

    monkeypatch.setattr(settlements.SettlementTable, "__init__", table)
    monkeypatch.setattr(settlements, "_from_page", lambda rec, row, live: (got["pages"].append(row["ticker"]), page(rec, row, live))[1])
    monkeypatch.setattr(settlements, "_result", lambda *a: (got["results"].append(a), result(*a))[1])
    return got


def other(close, **kw):
    """另一刻钟的合约。"""
    name = f"SYNBTC-Q{close - CLOSE:+d}"
    return {"ticker": f"{name}-00", "event_ticker": name, "open_time": iso(close - 900), "close_time": iso(close), **kw}


SECRET = {"result": "scalar", "settlement_value_dollars": "0.1357", "expiration_value": "61357.13"}


def test_a_range_that_is_all_sealed_reports_recording_only_and_builds_no_settlement_table(world, take, parsed, monkeypatch):
    monkeypatch.setattr(tool, "SEALED", (CLOSE - 900, CLOSE))
    summary, detail = take(last=CLOSE)
    c = slot(detail)
    assert c["label"] == {"state": "sealed", "tier": None} and set(map(tuple, missing(detail).values())) == {("label:sealed",)}
    assert c["settlement_window"]["live"]["missing"] == 0 and summary["samples"]["comparable"] == 0 and summary["slots"]["planned"] == 2
    assert parsed == {"tables": 0, "raws": [], "pages": [], "results": []}


def test_sealed_results_are_removed_before_settlements_are_parsed(world, take, parsed, monkeypatch):
    """盲区为 (起, 止]：收盘恰在起点的不算，恰在终点的算。同一页、同一连接里混有两边的市场。"""
    monkeypatch.setattr(tool, "SEALED", (CLOSE, CLOSE + 900))
    sealed, after = other(CLOSE + 900), other(CLOSE + 1800)
    world.pages[1:] = [(CLOSE + 2000, "/markets", settled_row(), settled_row(**sealed, **SECRET), settled_row(**after)), (CLOSE + 7200, "/historical/markets", settled_row(**sealed, **SECRET), settled_row())]
    done = {"result": "yes", "settlement_value": "1.0000"}
    world.frames = [(CLOSE + 1900, MARKET, "determined", done), (CLOSE + 1901, sealed["ticker"], "determined", {"result": "scalar", "settlement_value": "0.1357"}), (CLOSE + 1902, sealed["ticker"], "settled", {"settled_ts": CLOSE + 1357}), (CLOSE + 1903, after["ticker"], "determined", done)]
    summary, detail = take(last=CLOSE + 1800)
    assert [slot(detail, q)["label"] for q in (CLOSE, CLOSE + 900, CLOSE + 1800)] == [{"state": "usable", "tier": "V1"}, {"state": "sealed", "tier": None}, {"state": "usable", "tier": "V1"}]
    assert all("label:sealed" in p["missing"] for p in slot(detail, CLOSE + 900)["points"]) and summary["samples"]["planned"] == 28
    assert parsed["tables"] == 1 and set(parsed["pages"]) == {MARKET, after["ticker"]} and set(parsed["results"]) == {("yes", "1.0000")}
    assert not [r for r in parsed["raws"] if sealed["ticker"] in r or "1357" in r]


def test_a_market_claiming_both_a_sealed_and_an_open_quarter_is_not_parsed(world, take, parsed, monkeypatch):
    monkeypatch.setattr(tool, "SEALED", (CLOSE, CLOSE + 900))
    world.pages[1:] = [(CLOSE + 1000, "/markets", settled_row(**SECRET, close_time=iso(CLOSE + 900)))]
    _, detail = take(last=CLOSE + 1800)
    assert slot(detail)["state"] == slot(detail, CLOSE + 900)["state"] == "ambiguous" and parsed["tables"] == 0


def test_a_frame_replaced_by_sealed_content_still_makes_the_open_market_a_conflict(world, take, parsed, monkeypatch):
    """同一帧号先后给出两份内容，一份属盲区。非盲区的那份照样不可信，盲区的结果仍不传入。"""
    monkeypatch.setattr(tool, "SEALED", (CLOSE, CLOSE + 900))
    sealed = other(CLOSE + 900)
    world.pages[1:] = [(CLOSE + 1000, "/markets", row(**sealed))]
    world.frames = [(CLOSE + 50, MARKET, "determined", {"seq": 1, "result": "yes", "settlement_value": "1.0000"}), (CLOSE + 51, sealed["ticker"], "determined", {"seq": 1, "result": "scalar", "settlement_value": "0.1357"})]
    _, detail = take()
    assert slot(detail)["label"]["state"] == "conflict" and not [r for r in parsed["raws"] if sealed["ticker"] in r or "1357" in r]


YES_FRAME = {"seq": 7, "result": "yes", "settlement_value": "1.0000"}
ELSEWHERE = {"seq": 7, "result": "scalar", "settlement_value": "0.1357"}


def whole(world, at=None):
    """不裁剪，用全部记录直接建两张表的判断。"""
    records = list(tool.SegmentReader(world.root / "records").records())
    a = tool.ContractTable(records, tool.APPROVALS).contract_as_of("synthetic", MARKET, (at or CLOSE - 10) * S, max_age_ns=None)
    rows, left = tool.label_rows(settlements.SettlementTable(records), records, "synthetic", [MARKET], regime="R", assumed_delay_ns=0)
    return tool.standing(rows, left.get(MARKET)), None if a.ok else a.reason


@pytest.mark.parametrize("ours_first", [True, False])
@pytest.mark.parametrize("frames, state", [
    ([ELSEWHERE], "conflict"),
    ([{**ELSEWHERE, "conn": "other"}], "usable"),  # 不同连接的同一序号无关
    ([{**ELSEWHERE, "seq": 8}], "usable"),
])  # fmt: skip
def test_a_frame_shared_with_another_series_is_judged_as_by_the_whole_record(world, take, parsed, ours_first, frames, state):
    """另一系列的帧原文完全不含本系列。目录页先给出可信结果，矛盾随后到达。"""
    pair = [(MARKET, YES_FRAME), *(("OTHER-1-A", f) for f in frames)]
    world.frames = [(CLOSE + 100 + n, ticker, "determined", kw) for n, (ticker, kw) in enumerate(pair if ours_first else reversed(pair))]
    summary, detail = take()
    raws, parsed["raws"] = parsed["raws"], []
    assert slot(detail)["label"]["state"] == state == whole(world)[0][0]
    assert summary["samples"]["comparable"] == (7 if state == "usable" else 0) and not [r for r in raws if "OTHER" in r or "1357" in r]


def test_a_newer_page_restores_a_market_after_a_shared_frame(world, take):
    world.frames = [(CLOSE + 100, MARKET, "determined", YES_FRAME), (CLOSE + 101, "OTHER-1-A", "determined", ELSEWHERE)]
    world.pages.append((CLOSE + 200, "/markets", settled_row(updated_time=iso(CLOSE + 190))))
    assert slot(take()[1])["label"]["state"] == "usable" == whole(world)[0][0]


def test_the_same_frame_delivered_twice_is_not_a_conflict(world, take):
    world.frames = [(CLOSE + 100, MARKET, "determined", YES_FRAME)]
    records = world.records

    def twice():
        d = records()
        with SegmentStore(d, environment="synthetic") as s:
            raw = next(r["raw"] for r in tool.SegmentReader(d).records() if r["kind"] == "ws_frame")
            s.append({"source": "kalshi_ws", "connection_instance_id": "c", "kind": "ws_frame", "received_at_ns": (CLOSE + 150) * S, "raw": raw})
        return d

    world.records = twice
    assert slot(take()[1])["label"]["state"] == "usable" == whole(world)[0][0]


def escaped(word):
    """把原文里的 word 写成等价的转义，解码后不变。"""
    return lambda raw: raw.replace(word, "".join(f"\\u{ord(c):04x}" for c in word))


@pytest.mark.parametrize("ours_first", [True, False])
@pytest.mark.parametrize("word", ["_", "lifecycle", "market_lifecycle_v2"])
def test_an_escaped_type_does_not_hide_a_shared_frame(world, take, parsed, ours_first, word):
    pair = [(MARKET, YES_FRAME), ("OTHER-1-A", {**ELSEWHERE, "written": escaped(word)})]
    world.frames = [(CLOSE + 100 + n, ticker, "determined", kw) for n, (ticker, kw) in enumerate(pair if ours_first else reversed(pair))]
    summary, detail = take()
    assert slot(detail)["label"]["state"] == "conflict" == whole(world)[0][0] and summary["samples"]["comparable"] == 0
    world.root = world.root / "restored"
    world.root.mkdir()
    world.pages.append((CLOSE + 200, "/markets", settled_row(updated_time=iso(CLOSE + 190))))
    assert slot(take()[1])["label"]["state"] == "usable" == whole(world)[0][0]


def test_a_market_named_only_by_escapes_is_found_everywhere(world, take):
    """目录页、系列页与帧里的系列名全部写成转义，结论与普通写法相同。"""
    world.frames = [(CLOSE + 100, MARKET, "determined", {**YES_FRAME, "written": escaped("SYNBTC")})]
    _, plain = take()
    world.root, world.written = world.root / "escaped", escaped("SYNBTC")
    world.root.mkdir()
    _, same = take()
    assert same["slots"] == plain["slots"] and slot(same)["label"]["state"] == "usable"


def test_an_escaped_page_with_secrets_moved_to_the_sealed_range_is_not_parsed(world, take, parsed, monkeypatch):
    """旧页收盘恰在盲区起点，改期帧的类型写成转义，把收盘移进盲区。"""
    monkeypatch.setattr(tool, "SEALED", (CLOSE, CLOSE + 900))
    after = other(CLOSE + 1800)
    world.pages[1:] = [(CLOSE + 2000, "/markets", settled_row(**SECRET), settled_row(**after))]
    world.frames = [(OPEN + 500, MARKET, "close_date_updated", {"close_ts": CLOSE + 1, "written": escaped("_")})]
    summary, detail = take(last=CLOSE + 1800)
    assert set(map(tuple, missing(detail).values())) == {("contract:ambiguous_listing",)} and slot(detail, CLOSE + 1800)["label"]["state"] == "usable"
    assert set(parsed["pages"]) == {after["ticker"]} and not [r for r in parsed["raws"] if MARKET in r or "1357" in r] and summary["samples"]["planned"] == 28


def test_an_escaped_index_channel_is_still_counted(world, take, monkeypatch):
    dumps = json.dumps
    live = world.live

    def written():
        monkeypatch.setattr(json, "dumps", lambda *a, **kw: escaped("_")(dumps(*a, **kw)))
        out = live()
        monkeypatch.setattr(json, "dumps", dumps)
        return out

    world.live = written
    assert set(map(tuple, missing(take()[1]).values())) == {()}


@pytest.mark.parametrize("bad", [{"sid": None}, {"sid": "1"}, {"sid": True}])
def test_frames_without_a_whole_identity_never_give_a_label(world, take, bad):
    """只剩挂牌页。判定与结算两帧序号递增，但订阅号缺失或不是整数。"""
    world.pages.pop()
    world.frames = [(CLOSE + 50, MARKET, "determined", {**YES_FRAME, **bad}), (CLOSE + 60, MARKET, "settled", {"seq": 8, "settled_ts": CLOSE + 30, **bad})]
    assert slot(take()[1])["label"]["state"] == "not_settled" == whole(world)[0][0]
    world.root = world.root / "whole"
    world.root.mkdir()
    world.frames += [(CLOSE + 70, MARKET, "determined", {**YES_FRAME, "seq": 9}), (CLOSE + 80, MARKET, "settled", {"seq": 10, "settled_ts": CLOSE + 30})]
    assert slot(take()[1])["label"] == {"state": "usable", "tier": "V1"}


@pytest.mark.parametrize("ours_first", [True, False])
@pytest.mark.parametrize("theirs", [{"seq": "7"}, {"sid": "1"}])
def test_a_key_written_as_text_elsewhere_is_judged_as_by_the_whole_record(world, take, ours_first, theirs):
    """帧号不是整数的帧，结算表与合约规则表都不采信，也不算撞号。裁剪后两处都与全量一致。"""
    pair = [(MARKET, "close_date_updated", {"seq": 7, "close_ts": CLOSE}), ("OTHER-1-A", "determined", {"seq": 7, **theirs})]
    world.frames = [(OPEN + 400 + n, *x) for n, x in enumerate(pair if ours_first else reversed(pair))]
    got, (said, contract) = take()[1], whole(world)
    assert slot(got)["label"]["state"] == said[0] == "usable" and missing(got)[10] == [] and contract is None


@pytest.mark.parametrize("ours_first", [True, False])
@pytest.mark.parametrize("kind", [None, "event_lifecycle"])
def test_a_shared_frame_also_stops_the_contract_definition(world, take, ours_first, kind):
    """合约规则表按同一帧号判断矛盾，事件消息与市场消息共用序号。"""
    pair = [(MARKET, "close_date_updated", {"seq": 7, "close_ts": CLOSE}), ("OTHER-1", "determined", {"seq": 7, "kind": kind})]
    world.frames = [(OPEN + 400 + n, *x) for n, x in enumerate(pair if ours_first else reversed(pair))]
    got = missing(take()[1])
    assert got[600] == [] and got[300] == ["contract:conflict"] and whole(world)[1] == "conflict" and whole(world, CLOSE - 600)[1] is None


@pytest.mark.parametrize("close", ["half", None, "x"])
@pytest.mark.parametrize("newer_first", [True, False])
def test_a_market_whose_quarter_cannot_be_told_is_not_parsed(world, take, parsed, monkeypatch, close, newer_first):
    """旧页收盘恰在盲区起点，带结果的新页收盘多半秒、缺失或读不出。同一页里的正常邻居照常核对。"""
    monkeypatch.setattr(tool, "SEALED", (CLOSE, CLOSE + 900))
    after = other(CLOSE + 1800)
    late = iso(CLOSE)[:-1] + ".5Z" if close == "half" else close
    newer = (CLOSE + 1000, "/markets", settled_row(**SECRET, close_time=late))
    world.pages[1:] = [(CLOSE + 2000, "/markets", settled_row(updated_time=iso(CLOSE + 1990)), settled_row(**after))]
    world.pages.insert(0 if newer_first else 2, newer if not newer_first else (OPEN - 1, *newer[1:]))
    summary, detail = take(last=CLOSE + 1800)
    assert slot(detail)["state"] == "ambiguous" and set(map(tuple, missing(detail).values())) == {("contract:ambiguous_listing",)}
    assert slot(detail, CLOSE + 900)["state"] == ("ambiguous" if close == "half" else "unobserved") and slot(detail, CLOSE + 1800)["label"]["state"] == "usable"
    assert set(parsed["pages"]) == {after["ticker"]} and not [r for r in parsed["raws"] if MARKET in r or "1357" in r]
    assert summary["samples"]["planned"] == 28 and summary["slots"]["planned"] == 4


@pytest.mark.parametrize("frame_first", [True, False])
@pytest.mark.parametrize("written", [str, escaped("_")])
@pytest.mark.parametrize("event", ["created", "close_date_updated", "determined"])
@pytest.mark.parametrize("closes, clear", [
    ({"close_ts": CLOSE + 1}, False), ({"close_ts": CLOSE + 900}, False), ({"close_ts": "x"}, False), ({"close_ts": None}, False), ({"close_ts": True}, False),
    ({"close_ts": CLOSE}, True), ({"close_ts": CLOSE - 899}, True), ({}, None),
])  # fmt: skip
def test_every_close_a_frame_states_counts_toward_the_quarter(world, take, parsed, monkeypatch, frame_first, written, event, closes, clear):
    """唯一可读的页收盘恰在盲区起点。帧里写了的收盘时刻须与它同属一个刻钟；没写的不虚构，只有改期帧必须写。"""
    monkeypatch.setattr(tool, "SEALED", (CLOSE, CLOSE + 900))
    clear = event != "close_date_updated" if clear is None else clear
    after = other(CLOSE + 1800)
    result = {} if clear else SECRET
    world.pages = [(CLOSE + 2000, "/markets", settled_row(**result), settled_row(**after))]
    said = {"result": "yes", "settlement_value": "1.0000"} if event == "determined" else {}
    world.frames = [(OPEN - 10 if frame_first else CLOSE + 2100, MARKET, event, {**closes, **said, "written": written})]
    summary, detail = take(last=CLOSE + 1800)
    assert slot(detail)["state"] == ("listed" if clear else "ambiguous") and slot(detail, CLOSE + 1800)["label"]["state"] == "usable"
    assert set(parsed["pages"]) == {after["ticker"], *([MARKET] if clear else [])} and summary["samples"]["planned"] == 28
    if clear:
        assert slot(detail)["label"]["state"] == "usable"
    else:
        assert set(map(tuple, missing(detail).values())) == {("contract:ambiguous_listing",)} and not [r for r in parsed["raws"] if MARKET in r or "1357" in r]


@pytest.mark.parametrize("close, state", [(iso(CLOSE), "listed"), (iso(CLOSE + 1), "ambiguous"), ("x", "ambiguous")])
def test_a_close_stated_inside_an_event_page_counts_too(world, take, parsed, monkeypatch, close, state):
    """事件页可以嵌着市场。"""
    monkeypatch.setattr(tool, "SEALED", (CLOSE, CLOSE + 900))
    world.nested = [row(close_time=close)]
    _, detail = take()
    assert slot(detail)["state"] == state and parsed["tables"] == (state == "listed")


def test_a_close_a_nanosecond_into_the_next_quarter_belongs_there(world, take):
    world.pages = [(at, path, {**r, "close_time": iso(CLOSE)[:-1] + ".000000001Z"}) for at, path, r in world.pages]
    _, detail = take()
    assert slot(detail)["state"] == "unobserved" and slot(detail, CLOSE + 900)["state"] == "listed"


def test_output_has_no_prices_index_values_or_results(take, world):
    summary, detail = take()
    text = json.dumps([summary, detail])
    assert not re.search(r"60000|60123|60234|0\.4000|\"(yes|no)\"", text)


def test_inputs_not_given_are_not_checked_rather_than_missing(take):
    summary, detail = take(without=("--books", "--index-live", "--index-history"))
    assert missing(detail)[840] == ["book:not_checked", "index:not_checked"] and summary["samples"]["comparable"] == 0
    assert slot(detail)["settlement_window"] == {"live": None, "history_missing": None}


def test_an_hour_never_backfilled_is_not_a_gap(world, take):
    world.hours = ()
    assert slot(take()[1])["settlement_window"]["history_missing"] is None


def test_two_contracts_for_one_quarter_are_ambiguous(world, take):
    world.pages.append((OPEN + 2, "/markets", row(ticker=MARKET + "X")))
    summary, detail = take()
    assert summary["slots"]["ambiguous"] == 1 and set(map(tuple, missing(detail).values())) == {("contract:ambiguous_listing",)}


@pytest.mark.parametrize("without", [(), ("--books",), ("--books", "--index-live")])
def test_environments_are_never_mixed(world, take, without):
    world.env, index_history = "demo", world.history

    def other():
        world.env = "synthetic"
        return index_history()

    world.history = other
    code, err = take(without=without)
    assert code == 1 and "环境" in err


def test_the_detail_is_never_written_into_a_data_directory_or_a_repository(world, take, tmp_path):
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    assert take(out=tmp_path / "repo" / "x.json")[0] == 1


def test_inputs_are_identified_and_left_untouched(world, take):
    summary, _ = take()
    assert set(summary["inputs"]) == {"records", "books", "index_live", "index_history"}
    assert all(re.fullmatch("[0-9a-f]{64}", v["sha256"]) for v in (*summary["inputs"]["records"], summary["inputs"]["books"], summary["inputs"]["index_live"]))
    assert Decimal(summary["inputs"]["records"][0]["damaged_segments"]) == 0


def test_the_range_must_fall_on_quarters(take):
    with pytest.raises(SystemExit):
        take(first=OPEN + 1)
