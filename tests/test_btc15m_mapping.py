"""规则映射仍为待核准时：样本、报告与预测带着映射状态走，进不了正式入口。全部为合成数据。"""

import json
from dataclasses import replace

import pyarrow.parquet as pq
import pytest

from kqr.catalog.contracts import ContractTable
from kqr.catalog.mappings import APPROVALS
from kqr.catalog.rules import template
from kqr.core.canonical import loads
from kqr.data.store import Dataset
from kqr.data.types import EXPLORATION_ONLY
from kqr.data.vault import Vault
from kqr.data.view import build
from kqr.research.devset import freeze
from kqr.research.registry import Registry
from kqr.samples.btc15m import develop, synthetic
from kqr.samples.btc15m import slices as x
from kqr.samples.btc15m.__main__ import main, make

ENV = synthetic.ENVIRONMENT
KINDS = ("normal", "strike_late", "closed_early")
FORMAL, PROPOSED = (synthetic.world(3, scenarios=KINDS, mapping=m) for m in ("mapped", "proposed"))


def pieces(w, rows, exploratory):
    return list(build(rows, w.open, "snap", exploratory=exploratory))


def mapping(piece):
    return next(v for v in piece.values if v.name == "mapping_status")


def test_the_formal_path_drops_every_proposed_sample_and_keeps_the_count():
    rows = x.universe(ENV, PROPOSED.plan, PROPOSED.contracts())
    assert len(rows) == 7 * 3 and {r.excluded for r in rows} == {"needs_mapping"}


def test_exploration_gives_the_same_samples_marked_proposed():
    formal = x.universe(ENV, FORMAL.plan, FORMAL.contracts())
    rows = x.universe(ENV, PROPOSED.plan, PROPOSED.contracts(), exploratory=True)
    assert rows == formal
    got, want = pieces(PROPOSED, [r for r in rows if r.selected], True), pieces(FORMAL, [r for r in rows if r.selected], False)
    assert {(mapping(p).value, mapping(p).quality_flags) for p in got} == {("proposed", (EXPLORATION_ONLY,))} and all(p.exploratory for p in got)
    assert [[v for v in p.values if v.name != "mapping_status"] for p in got] == [list(p.values) for p in want]
    assert [(p.terms, p.sequences) for p in got] == [(p.terms, p.sequences) for p in want]
    assert {p.feature_version for p in got}.isdisjoint(p.feature_version for p in want)  # 按正式特征版本登记的模型不收


def test_a_proposed_sample_cannot_be_written_as_a_formal_slice():
    rows = [r for r in x.universe(ENV, PROPOSED.plan, PROPOSED.contracts(), exploratory=True) if r.selected]
    with pytest.raises(ValueError, match="只能用于探索"):
        pieces(PROPOSED, rows, False)
    good = pieces(PROPOSED, rows[:1], True)[0]
    with pytest.raises(ValueError, match="只能用于探索"):
        replace(good, exploratory=False)


@pytest.mark.parametrize("exploratory", [False, True])
def test_an_extractor_and_sources_of_different_kinds_are_refused(exploratory):
    """探索的数据源配正式的提取器，条款来自待核准的映射却没有标记；反过来则写不出状态。两种都报错。"""
    w = PROPOSED if exploratory else FORMAL
    rows = [r for r in x.universe(ENV, w.plan, w.contracts(), exploratory=exploratory) if r.selected][:1]
    inputs = x.sources(w.contracts(), synthetic.Books(w.books, w.trades), None, w.ticks, ENV, exploratory=exploratory)
    with pytest.raises(TypeError, match="Contract"):
        list(build(rows, lambda: (x.Btc15m(exploratory=not exploratory), inputs), "snap"))


def test_the_mark_is_there_even_when_the_target_price_is_missing():
    w = synthetic.world(1, scenarios=("strike_late",), mapping="proposed")
    rows = [r for r in x.universe(ENV, w.plan, w.contracts(), exploratory=True) if r.selected][:1]
    (piece,) = pieces(w, rows, True)
    assert next(v for v in piece.values if v.name == "strike").reason == "strike_pending" and mapping(piece).quality_flags == (EXPLORATION_ONLY,)


@pytest.mark.parametrize("exploratory", [False, True])
def test_each_path_takes_only_its_own_kind_of_contract(exploratory):
    """正式入口若收到探索类型、探索入口若收到没有状态的合约，都报错，不猜。"""

    class Swapped:
        def contract_as_of(self, *a, **k):
            return PROPOSED.contracts().explore_as_of(*a, **k)

        def explore_as_of(self, *a, **k):
            return FORMAL.contracts().contract_as_of(*a, **k)

    with pytest.raises(TypeError, match="Contract"):
        x.universe(ENV, FORMAL.plan, Swapped(), exploratory=exploratory)


def test_approved_mappings_seen_through_exploration_say_mapped():
    rows = [r for r in x.universe(ENV, FORMAL.plan, FORMAL.contracts(), exploratory=True) if r.selected][:2]
    extractor = x.Btc15m(exploratory=True)
    inputs = x.sources(FORMAL.contracts(), synthetic.Books(FORMAL.books, FORMAL.trades), None, FORMAL.ticks, ENV, exploratory=True)
    got = list(build(rows, lambda: (extractor, inputs), "snap", exploratory=True))
    assert {(mapping(p).value, mapping(p).quality_flags) for p in got} == {("mapped", ())}


def test_labels_are_read_the_same_way():
    assert x.label_rows(ENV, PROPOSED.plan, PROPOSED.contracts(), PROPOSED.results, exploratory=True) == x.label_rows(ENV, FORMAL.plan, FORMAL.contracts(), FORMAL.results)
    with pytest.raises(ValueError, match="needs_mapping"):
        x.label_rows(ENV, PROPOSED.plan, PROPOSED.contracts(), PROPOSED.results)


@pytest.fixture(scope="module")
def trial(tmp_path_factory):
    root = tmp_path_factory.mktemp("proposed") / "data"
    make(root, quarters=2, days=14, seed=1, scenarios=("normal",), mapping="proposed")
    return root


def test_reports_and_predictions_carry_the_status_and_no_execution_is_simulated(trial, tmp_path, monkeypatch):
    monkeypatch.setattr(develop, "PARAMS", develop.PARAMS | {"paths": "20"})
    d = Dataset(trial / "dataset")
    assert json.loads((trial / "coverage.json").read_text())["mapping_status"] == {"contracts": {"proposed": 28}, "samples": {"proposed": 196}}
    assert d.manifest["manifest"]["config"]["contracts"] == "explore_as_of"
    assert main(["compare", "--root", str(trial), "--out", str(tmp_path / "out")]) in (0, 3)
    own = tmp_path / "out" / "scorer"
    report = json.loads((own / "report.json").read_text())
    assert report["exploratory"] is True and report["mapping_status"] == {"proposed": 196} and "待核准" in report["note"]
    assert set(pq.read_table(own / "predictions.parquet")["mapping_status"].to_pylist()) == {"proposed"}
    assert not (own / "execution.json").exists()
    manifests = [json.loads(p.read_text()) for p in (tmp_path / "out").rglob("devset-manifest.json")]
    assert manifests and all(m["exploratory"] is True for m in manifests)


def test_a_formal_experiment_refuses_proposed_samples(trial, tmp_path):
    d = Dataset(trial / "dataset")
    m = d.manifest["manifest"]
    plan = develop.split(m["start_ns"] + x.LENGTH_S * x.SECOND, 14)
    formal = develop.synthetic_experiment(plan, 1)
    with Registry(tmp_path / "r.sqlite", sealed=tmp_path / "sealed") as registry:
        registry.register(formal)
        with pytest.raises(ValueError, match="只能用于探索"):
            freeze(registry, formal.experiment_id, develop.samples(d), Vault(trial / "labels", d.universe()))


CLOSE = 1_893_510_000  # 2030-01-01 15:00 UTC，美东 10:00


def real_table(*statuses):
    """真正的规则映射表，内容合成。statuses 为同一文本先后两版条款各自的登记状态，第二版在收盘前 200 秒收到。"""
    ticker, (begun, ended) = "KXBTC15M-SYN1-00", (f"2030-01-01T{t}:00Z" for t in ("14:45", "15:00"))
    row = {
        "ticker": ticker, "event_ticker": "KXBTC15M-SYN1", "open_time": begun, "close_time": ended, "latest_expiration_time": "2030-01-08T15:00:00Z", "updated_time": "2030-01-01T14:45:01Z",
        "strike_type": "greater_or_equal", "floor_strike": 60000.5, "market_type": "binary", "notional_value_dollars": "1.0000", "settlement_bounds_type": "default", "status": "active", "result": "",
        "exchange_index": 0, "can_close_early": True, "settlement_timer_seconds": 1, "price_ranges": [{"start": "0.0000", "end": "1.0000", "step": "0.0100"}],
        "rules_primary": "If the simple average of the sixty seconds of BRTI before 10:00 AM EST on Jan 1, 2030 is at least the simple average of the sixty seconds of BRTI before 9:45 AM EST on Jan 1, 2030, then Yes.", "rules_secondary": "",
    }  # fmt: skip
    url = "https://example.invalid/t.pdf"
    series = {"ticker": "KXBTC15M", "settlement_sources": [{"name": "CF Benchmarks"}], "contract_terms_url": url}
    seen = lambda n, before, **kw: {"environment": ENV, "received_at_ns": (CLOSE - before) * x.SECOND, "ingest_seq": n, "raw_ref": f"t:{n}", **kw}  # noqa: E731
    page = lambda n, path, body: seen(n, 890, kind="rest_page", path=path, params={"series_ticker": "KXBTC15M"}, raw=json.dumps(body))  # noqa: E731
    shas = ["a" * 64, "b" * 64][: len(statuses)]
    rows = [page(0, "/series/KXBTC15M", {"series": series}), page(1, "/events", {"events": [{"event_ticker": row["event_ticker"], "series_ticker": "KXBTC15M"}], "cursor": ""}), page(2, "/markets", {"markets": [row], "cursor": ""})]
    rows += [seen(3 + i, (891, 200)[i], kind="contract_terms", url=url, blob_sha256=sha, size_bytes=1) for i, sha in enumerate(shas)]
    rule = next(a for a in APPROVALS if a.series_ticker == "KXBTC15M")
    print_ = template(loads(json.dumps(row)), series).fingerprint
    return ticker, ContractTable(rows, [replace(rule, environment=ENV, template_fingerprint=print_, terms_sha256=sha, status=s) for sha, s in zip(shas, statuses, strict=True)])


@pytest.mark.parametrize("status", ["proposed", "mapped"])
def test_the_real_contract_table_feeds_both_paths(status):
    ticker, table = real_table(status)
    plan = (x.Planned(CLOSE * x.SECOND, ticker),)
    formal, explored = (x.universe(ENV, plan, table, exploratory=e) for e in (False, True))
    assert {r.excluded for r in formal} == ({None} if status == "mapped" else {"needs_mapping"}) and all(r.selected for r in explored)
    got = list(build(explored, lambda: (x.Btc15m(exploratory=True), x.sources(table, synthetic.Books((), ()), None, (), ENV, exploratory=True)), "snap", exploratory=True))
    assert {mapping(p).value for p in got} == {status} and {p.terms[0].floor_strike_raw for p in got} == {"60000.5"}


def test_one_contract_can_change_status_and_each_sample_keeps_its_own():
    """核准后来条款换版、新版尚待核准：状态按各自的决策时刻写，不用后来的覆盖先前的。"""
    ticker, table = real_table("mapped", "proposed")
    plan = (x.Planned(CLOSE * x.SECOND, ticker),)
    assert [r.excluded for r in x.universe(ENV, plan, table)] == [None] * 3 + ["needs_mapping"] * 4
    rows = x.universe(ENV, plan, table, exploratory=True)
    got = build(rows, lambda: (x.Btc15m(exploratory=True), x.sources(table, synthetic.Books((), ()), None, (), ENV, exploratory=True)), "snap", exploratory=True)
    assert [mapping(p).value for p in got] == ["mapped"] * 3 + ["proposed"] * 4
