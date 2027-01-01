"""由合成原始记录落盘、重建、查询，一路到结构扫描。全部为合成数据，不代表真实行情。"""

import json
from dataclasses import replace
from datetime import UTC, datetime
from functools import cache

import pytest
from test_book import Books
from test_contracts import ENV, HIGH, S, T0, TERMS, approve, common, series_body
from test_rules import high

from kqr.book.build import main, write_books
from kqr.book.store import BookStore
from kqr.catalog.contracts import ContractTable
from kqr.catalog.fees import FeeSchedule, FeeTable
from kqr.catalog.rules import template
from kqr.core.canonical import digest, sha256
from kqr.core.visibility import Answer
from kqr.ingest.evidence import verify_evidence
from kqr.ingest.segments import SegmentStore
from kqr.structure.query import _answers, hindsight, scan_visible
from kqr.structure.scan import Query, scan

EVENT, SERIES = "SYNHIGH-30JAN01", "SYNHIGH"
A, B, C, D = TICKERS = tuple(f"{EVENT}-{x}" for x in "ABCD")
SHAPES = {A: {"kind": "less", "cap": 42}, B: {"kind": "between", "floor": 42, "cap": 43}, C: {"kind": "between", "floor": 44, "cap": 45}, D: {"kind": "greater", "floor": 45}}
SCHEDULE = FeeSchedule(0, "https://example.invalid/fees", "0.07", "0.0175", frozenset({SERIES}))
START = T0 // S
LEVELS = {"yes": [["0.1500", "10.00"]], "no": [["0.8000", "10.00"]]}  # 买一 0.15，卖一 0.20
AGE = 3600 * S


def iso(at):
    return datetime.fromtimestamp(START + at, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class Day(Books):
    """同一条带上的目录页、费率页、条款与盘口。at 为距 T0 的整秒数。"""

    def page(self, at, path, body, **params):
        import json

        return self.add(START + at, "rest_page", None, path=path, params=params, raw=json.dumps(body), raw_sha256="0" * 64)

    def fees(self, at, *changes):
        self.page(at, f"/series/{SERIES}", series_body(SERIES, "Synthetic Weather", fee_type="quadratic", fee_multiplier=1))
        rows = [{"id": i, "series_ticker": SERIES, "fee_type": "quadratic", "fee_multiplier": m, "scheduled_ts": iso(when)} for i, m, when in changes]
        self.page(at, "/series/fee_changes", {"series_fee_change_arr": rows}, show_historical="true")
        self.page(at, "/events", {"events": [{"event_ticker": EVENT, "series_ticker": SERIES}], "cursor": ""}, series_ticker=SERIES)
        self.page(at, "/events/fee_changes", {"event_fee_changes": [], "cursor": ""}, limit=200)
        return self

    def terms(self, at, text):
        self.add(START + at, "contract_terms", None, url=TERMS, blob_sha256=sha256(text), size_bytes=len(text))
        return self

    def markets(self, at, **kw):
        rows = [common(high(ticker=t, **shape), **kw) for t, shape in SHAPES.items()]
        self.page(at, "/markets", {"markets": rows, "cursor": ""}, series_ticker=SERIES)
        return self

    def delta(self, t, seq, m, price="0.1500", **kw):
        return super().delta(START + t, seq, m, price=price, **kw)

    def books(self, at, seq=1, tickers=TICKERS):
        for i, t in enumerate(tickers):
            self.snap(START + at + i, seq + i, t, levels=LEVELS)
        return self


def morning(*changes):
    day = Day().fees(-60, *changes).terms(-60, "a").markets(0)
    day.open(START + 5, markets=TICKERS)
    return day.books(10)


@pytest.fixture
def replay(tmp_path):
    """落盘并封存，再从核验过的段里读回；三张表只见到留存记录。"""

    def make(day, name="day"):
        data, out = tmp_path / name, tmp_path / f"{name}-books"
        with SegmentStore(data, environment=ENV) as store:
            for text in ("a", "b"):
                store.put_blob(text.encode())
            for r in day.rows:
                store.append({k: v for k, v in r.items() if k not in ("ingest_seq", "raw_ref", "environment")})
        assert main(["--data-dir", str(data), "--out", str(out)]) == 0
        records = list(verify_evidence(data).reader.records())
        fees = FeeTable(records, SCHEDULE)
        contracts = ContractTable(records, approvals(), fees=fees)
        assert not fees.rejected and not contracts.rejected
        return records, (contracts, BookStore(out), fees)

    return make


@cache
def approvals():
    page = series_body(SERIES, "Synthetic Weather")["series"]
    return tuple(approve(template(high(kind=k), page).fingerprint, HIGH, series=SERIES, terms=sha256("a")) for k in ("less", "between", "greater"))


def look(tables, at, **kw):
    now = T0 + at * S
    ages = {"max_contract_age_ns": AGE, "max_book_age_ns": AGE} | kw
    return scan_visible(*tables, environment=ENV, tickers=TICKERS, decision_ns=now, **ages)


def yes_set(report):
    return next(b for b in report["baskets"] if b["shape"] == "yes_set")


def test_scan_from_retained_records_traces_every_input_to_its_record(replay):
    day = morning()
    day.delta(200, 5, A)
    records, tables = replay(day)
    report = look(tables, 100)
    assert report["unusable"] == {} and report["event"]["exclusive"] and report["event"]["complete_on_grid"]
    full = yes_set(report)
    assert (full["count_e2"], full["gross_e6"], full["net_by_state_e6"]["grid"]) == (1000, 8_000_000, 10_000_000 - 8_000_000 - full["fee_e6"])
    assert full["fee_e6"] == 4 * 120_000  # 每腿 0.07×10×0.2×0.8=0.112，按较贵的 0.01 美元精度取整
    assert full["verdict"] == "relative_value" and {"off_grid", "no_data", "split", "refund", "non_atomic"} <= set(full["blocking"])
    assert not {"fee_unverified", "fee_version_changed"} & set(full["blocking"]) and "arbitrage" not in report["counts"]
    received = {r["raw_ref"]: r["received_at_ns"] for r in records}
    for leg in full["legs"]:
        for name in ("definition", "book", "fee"):
            assert received[leg[f"{name}_evidence_id"]] == leg[f"{name}_available_at_ns"] <= report["decision_ns"], name


def anonymous(report):
    """去掉证据标识再比较：段名随整段内容而变，与决策无关。"""
    for b in report["baskets"]:
        for leg in b["legs"]:
            for name in ("definition", "book", "fee"):
                leg.pop(f"{name}_evidence_id")
    return report


FUTURES = {"continuous": (200, 5), "gap": (200, 9), "silence": None}


def test_later_gap_changes_only_the_hindsight_label_never_the_scan(replay):
    """三份记录在决策前完全相同，之后分别连续、跳号、再无记录。"""
    reports, labels = {}, {}
    for name, later in FUTURES.items():
        day = morning()
        if later:
            day.delta(*later, A)
        tables = replay(day, name)[1]
        reports[name] = look(tables, 100)
        labels[name] = hindsight(reports[name], tables[1])
    baskets = len(reports["gap"]["baskets"])
    assert baskets and anonymous(reports["continuous"]) == anonymous(reports["gap"]) == anonymous(reports["silence"])
    assert labels["continuous"]["coverage"] == {"markets": [4, 4], "baskets": [baskets, baskets]}
    for name in ("gap", "silence"):
        assert labels[name]["coverage"] == {"markets": [0, 4], "baskets": [0, baskets]}
        assert not any(b["certified"] for b in labels[name]["baskets"]) and len(labels[name]["baskets"]) == baskets  # 只标注，不删去
    assert {m["cause"] for m in labels["gap"]["markets"].values()} != {None}


def test_hindsight_judges_the_lane_the_scan_used_not_a_healthier_one(replay):
    """先选中的一路事后被推翻，另一路完好。认证查询会改用另一路，标注不能因此算作通过。"""
    day = morning()
    day.open(START + 5, conn="c2", markets=TICKERS, sub="b")
    for i, t in enumerate(TICKERS):
        day.snap(START + 20 + i, 1 + i, t, conn="c2", levels=LEVELS)
    day.delta(200, 9, A)
    day.delta(200, 5, A, conn="c2")
    tables = replay(day)[1]
    report = look(tables, 100)
    assert all(tables[1].certified_as_of(t, T0 + 100 * S).ok for t in TICKERS)
    assert hindsight(report, tables[1])["coverage"]["markets"] == [0, 4]


def test_hindsight_states_its_scope_and_refuses_another_store(replay):
    day, other = morning(), morning()
    day.delta(200, 5, A)
    other.delta(50, 5, A)
    tables = replay(day)[1]
    report = look(tables, 100)
    label = hindsight(report, tables[1])
    assert label["decision_input"] is False and label["books_sha256"] == tables[1].manifest["books_sha256"]
    assert (label["decision_ns"], label["query"], label["report_sha256"]) == (report["decision_ns"], report["query"], digest(report))
    a = label["markets"][A]
    assert a["certified"] and a["start_ns"] <= report["decision_ns"] < a["end_ns"] and label["records_through_ns"] == T0 + 200 * S
    with pytest.raises(ValueError, match="不是同一份"):
        hindsight(report, replay(other, "other")[1][1])


def test_records_end_is_the_last_record_not_the_last_book_change(replay):
    """200 秒后只剩目录页：盘口判定不再变化，而留存一直到 300 秒。"""
    day = morning()
    day.delta(200, 5, A)
    day.markets(300)
    tables = replay(day)[1]
    assert hindsight(look(tables, 100), tables[1])["records_through_ns"] == T0 + 300 * S


def test_records_end_survives_a_source_that_edits_the_input_list(replay, tmp_path):
    """重开盘口库与事后标注都取由记录得出的截止时刻。"""
    day = morning()
    day.delta(200, 5, A)
    records, (contracts, _, fees) = replay(day)
    given = {"segments": ["s"]}

    def source():
        given["records_through_ns"] = T0 + 900 * S
        yield from records

    write_books(source, tmp_path / "edited", inputs=given)
    books = BookStore(tmp_path / "edited")
    assert hindsight(look((contracts, books, fees), 100), books)["records_through_ns"] == books.manifest["records_through_ns"] == T0 + 200 * S


def test_report_records_how_its_inputs_were_queried(replay):
    query = look(replay(morning())[1], 100, max_book_age_ns=90 * S)["query"]
    assert query == {"book_mode": "visible", "environment": ENV, "max_contract_age_ns": AGE, "max_book_age_ns": 90 * S, "max_fee_poll_age_ns": AGE}
    with pytest.raises(ValueError):
        Query("certified", ENV, AGE, AGE, AGE)


def test_hindsight_answers_passed_directly_are_never_certified(replay):
    """事后认证的答案、超龄的答案、改过证据标识的答案，直接传入都只作诊断，也不能再作事后标注。"""
    day = morning()
    day.delta(200, 5, A)
    contracts, books, fees = tables = replay(day)[1]
    now = T0 + 100 * S
    given = _answers(*tables, environment=ENV, tickers=TICKERS, decision_ns=now, max_contract_age_ns=AGE, max_book_age_ns=AGE)
    changes = {
        "certified": {"books": {t: books.certified_as_of(t, now) for t in TICKERS}},
        "old": {"decision_ns": now + 2 * AGE},
        "renamed": {"books": {t: replace(a, evidence_id="else") for t, a in given["books"].items()}},
    }
    for name, change in changes.items():
        report = scan(**given | change)
        assert report["query"] is None and all("query_unspecified" in b.get("blocking", ["query_unspecified"]) for b in report["baskets"]), name
        with pytest.raises(ValueError):
            hindsight(report, books)
    assert scan(**given)["baskets"]


def test_the_certifying_entry_takes_only_the_retained_tables(replay):
    contracts, books, fees = tables = replay(morning())[1]

    class Later(BookStore):
        def as_of(self, entity, at, **kw):
            return self.certified_as_of(entity[2], at)

    for i, fake in enumerate((None, Later(books.root), None)):
        given = [*tables]
        given[i] = fake
        with pytest.raises(ValueError, match="只接受"):
            look(given, 100)


def test_one_nanosecond_past_the_limit_is_stale_at_the_entry(replay):
    tables = replay(morning())[1]  # 盘口最后证明于 13 秒，目录页见于 0 秒
    assert look(tables, 100, max_book_age_ns=87 * S, max_contract_age_ns=100 * S)["unusable"] == {}
    for limit in ({"max_book_age_ns": 87 * S - 1}, {"max_contract_age_ns": 100 * S - 1}):
        assert look(tables, 100, **limit)["unusable"] == {t: "stale" for t in TICKERS}


def test_nothing_received_later_changes_an_earlier_scan(replay):
    quiet, busy = morning(), morning()
    quiet.delta(200, 5, A)
    busy.delta(101, 5, A, d="50.00", price="0.1600")
    busy.fees(102, ("later", 0.5, 101)).terms(103, "b").markets(104, close_time="2030-01-01T20:00:00Z")
    busy.delta(200, 6, A)
    before, after = look(replay(quiet, "quiet")[1], 100), look(replay(busy, "busy")[1], 100)
    assert anonymous(before) == anonymous(after) and before["baskets"]


def test_each_input_is_unusable_until_its_record_arrives(replay):
    day = morning()
    day.delta(200, 5, A)
    tables = replay(day)[1]
    assert set(look(tables, -1)["unusable"].values()) == {"not_yet_available"}
    assert set(look(tables, 9)["unusable"].values()) == {"invalid_book"} and not look(tables, 9)["baskets"]
    assert look(tables, 13)["unusable"] == {}


def test_market_without_a_fresh_snapshot_after_a_gap_is_left_out(replay):
    day = morning()
    day.delta(20, 9, A)  # 缺 5 至 8
    day.books(30, seq=10, tickers=(A, B, D))
    day.delta(200, 13, A)
    report = look(replay(day)[1], 100)
    assert report["unusable"] == {C: "invalid_book"}
    assert [x["ticker"] for b in report["baskets"] for x in b["legs"] if x["ticker"] == C] == []
    assert all(b["unusable"] == [C] for b in report["skipped"]) and report["skipped"]


def test_fee_change_taking_effect_after_the_definition_blocks_certification(replay):
    day = morning(("half", 0.5, 50))
    day.delta(200, 5, A)
    tables = replay(day)[1]
    early, late = yes_set(look(tables, 49)), yes_set(look(tables, 50))
    assert "fee_version_changed" not in early["blocking"] and "fee_version_changed" in late["blocking"]
    assert (early["legs"][0]["taker_rate"], late["legs"][0]["taker_rate"]) == ("0.07", "0.035") and late["fee_e6"] < early["fee_e6"]


def test_new_terms_file_stops_the_scan_until_reviewed(replay):
    day = morning().terms(50, "b")
    day.delta(200, 5, A)
    tables = replay(day)[1]
    assert look(tables, 49)["baskets"]
    assert set(look(tables, 50)["unusable"].values()) == {"needs_mapping"}


def test_only_approved_mappings_reach_the_certifying_scan(replay):
    """全未批准、混合一腿、全部获批、没有登记、停用：未获批的腿一律不可用，报告中不会有含它的组合。探索查询的答案直接交给扫描也不收。"""
    day = morning()
    day.delta(200, 5, A)
    records, (_, books, fees) = replay(day)
    less, between, greater = approvals()
    off = {name: [replace(a, status=name) for a in approvals()] for name in ("proposed", "blocked")}
    cases = [(off["proposed"], TICKERS), ([replace(less, status="proposed"), between, greater], (A,)), (approvals(), ()), ([], TICKERS), ([between, greater], (A,)), (off["blocked"], TICKERS)]
    for given, closed in cases:
        report = look((ContractTable(records, given, fees=fees), books, fees), 100)
        assert report["unusable"] == dict.fromkeys(closed, "needs_mapping") and bool(report["baskets"]) == (closed != TICKERS)
        assert not {x["ticker"] for b in report["baskets"] for x in b["legs"]} & set(closed) and (not closed or "arbitrage" not in report["counts"])
    table = ContractTable(records, off["proposed"], fees=fees)
    given = _answers(table, books, fees, environment=ENV, tickers=TICKERS, decision_ns=T0 + 100 * S, max_contract_age_ns=AGE, max_book_age_ns=AGE)
    given["contracts"] = {t: table.explore_as_of(ENV, t, T0 + 100 * S, max_age_ns=AGE) for t in TICKERS}
    assert all(a.ok for a in given["contracts"].values()) and scan(**given)["unusable"] == dict.fromkeys(TICKERS, "malformed")


def test_book_age_counts_from_the_last_proof_and_is_enforced_by_the_query(replay):
    day = morning()
    day.delta(40, 5, A)  # 同一订阅连续，四个市场都得到证明
    day.delta(200, 6, A)
    tables = replay(day)[1]
    assert look(tables, 45, max_book_age_ns=5 * S)["unusable"] == {}
    assert look(tables, 46, max_book_age_ns=5 * S)["unusable"] == {t: "stale" for t in TICKERS}
    assert look(tables, 100, max_contract_age_ns=99 * S)["unusable"] == {t: "stale" for t in TICKERS}


def test_query_refuses_a_store_of_another_environment_and_bad_limits(replay):
    contracts, books, fees = replay(morning())[1]
    ask = {"environment": ENV, "tickers": TICKERS, "decision_ns": T0, "max_contract_age_ns": AGE, "max_book_age_ns": AGE}
    with pytest.raises(ValueError, match="production"):
        scan_visible(contracts, books, fees, **ask | {"environment": "production"})
    for bad in (-1, None, True, 1.0, float("nan")):
        for name in ("max_contract_age_ns", "max_book_age_ns"):
            with pytest.raises(ValueError):
                scan_visible(contracts, books, fees, **ask | {name: bad})


def test_unknown_market_has_no_fee_question_to_ask(replay):
    got = _answers(*replay(morning())[1], environment=ENV, tickers=("SYN-NONE",), decision_ns=T0 + 100 * S, max_contract_age_ns=AGE, max_book_age_ns=AGE)
    assert got["contracts"]["SYN-NONE"] == Answer(reason="not_yet_available") and "SYN-NONE" not in got["fees"]
