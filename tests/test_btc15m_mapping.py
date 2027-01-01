"""规则映射仍为待核准时：样本、报告与预测带着映射状态走，进不了正式入口。全部为合成数据。"""

import json
import shutil
from dataclasses import replace

import pyarrow.parquet as pq
import pytest
from helpers import btc15m_samples_read_once

from kqr.catalog.contracts import ContractTable
from kqr.catalog.mappings import APPROVALS
from kqr.catalog.rules import template
from kqr.core.canonical import loads, sha256
from kqr.data.manifest import License
from kqr.data.store import Dataset, write
from kqr.data.types import EXPLORATION_ONLY
from kqr.data.types import text_sha256
from kqr.data.vault import Vault, write_labels
from kqr.data.view import build
from kqr.research.devset import freeze
from kqr.research.registry import Registry
from kqr.samples.btc15m import develop, synthetic
from kqr.samples.btc15m import labels as labels_module
from kqr.samples.btc15m import slices as x
from kqr.samples.btc15m.__main__ import main, make
from kqr.samples.btc15m.labels import settled, write_rules, write_settled

ENV = synthetic.ENVIRONMENT
KINDS = ("normal", "strike_late", "closed_early")
FORMAL, PROPOSED = (synthetic.world(3, scenarios=KINDS, mapping=m) for m in ("mapped", "proposed"))


@pytest.fixture(scope="module", autouse=True)
def read_once():
    with btc15m_samples_read_once():
        yield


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
    assert {(mapping(p).value, mapping(p).quality_flags) for p in got} == {("mapped", (EXPLORATION_ONLY,))}
    with pytest.raises(ValueError, match="只能用于探索"):  # 漏传探索标志，已核准的也写不成正式切片
        list(build(rows, lambda: (extractor, inputs), "snap"))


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
    assert report["exploratory"] is True and report["mapping_status"] == {"proposed": 196} and "探索查询" in report["note"]
    assert report["mapping_status_scored"] == {"proposed": report["universe"]["common_scored"]}
    assert set(pq.read_table(own / "predictions.parquet")["mapping_status"].to_pylist()) == {"proposed"}
    assert not (own / "execution.json").exists()
    manifests = [json.loads(p.read_text()) for p in (tmp_path / "out").rglob("devset-manifest.json")]
    assert manifests and all(m["exploratory"] is True for m in manifests)


def small(path, **kw):
    make(path, quarters=1, days=14, **{"scenarios": ("closed_early",)} | kw)
    return path


@pytest.fixture(scope="module")
def formal(tmp_path_factory):
    return small(tmp_path_factory.mktemp("formal") / "data")


@pytest.fixture(scope="module")
def plain(formal, tmp_path_factory):
    with pytest.MonkeyPatch.context() as m:
        m.setattr(develop, "PARAMS", develop.PARAMS | {"paths": "20"})
        out = tmp_path_factory.mktemp("plain") / "out"
        return out, develop.run(formal, out)


@pytest.mark.parametrize(("kw", "statuses"), [
    ({"explore": True}, {"mapped"}),
    ({"withdrawn_s": 45, "explore": True}, {"mapped"}),  # 提早收盘之后才退回待核准：只有被排除的行遇上
    ({"withdrawn_s": 400, "explore": True}, {"mapped", "proposed"}),
])  # fmt: skip
def test_exploration_stays_exploration_whatever_the_rows_say(plain, tmp_path, monkeypatch, kw, statuses):
    """BTC-180-01：全部已核准、只有被排除的行待核准、同一合约中途变更，都按探索登记，只做概率实验。概率与正式路径相同。"""
    monkeypatch.setattr(develop, "PARAMS", develop.PARAMS | {"paths": "20"})
    w = synthetic.world(1, days=14, scenarios=("closed_early",), **kw)
    data = small(tmp_path / "data", **kw)
    rows = list(Dataset(data / "dataset").universe())
    assert {r.excluded for r in rows} == {None, "closed_early"}
    if kw.get("withdrawn_s") == 45:
        late = [r for r in rows if not r.selected]
        assert late and {w.contracts().explore_as_of(ENV, r.tickers[0], r.sample.decision_time_ns, max_age_ns=None).value.mapping_status for r in late} == {"proposed"}
    report = develop.run(data, tmp_path / "out", world=w)
    assert report["exploratory"] is True and set(report["mapping_status"]) == statuses and not (tmp_path / "out/scorer/execution.json").exists()
    with Registry(tmp_path / "out/scorer/registry.sqlite", sealed=tmp_path / "out/scorer/sealed") as registry:
        assert registry.multiplicity("SYN-BTC15M") == 1  # 只有概率实验的一种配置
    assert sum(report["mapping_status_scored"].values()) == report["universe"]["common_scored"] > 0 and set(report["mapping_status_scored"]) == statuses
    bare, was = plain
    assert was["exploratory"] is False and was["mapping_status"] == {"mapped": sum(report["mapping_status"].values())}
    answers = lambda p: [(r["sample_id"], r["model"], r["p_yes"], r["abstained"]) for r in pq.read_table(p / "scorer/predictions.parquet").to_pylist()]  # noqa: E731
    assert answers(tmp_path / "out") == answers(bare)


def edited(data, out, change):
    """改写样本清单并重算摘要，内容文件不动。"""
    shutil.copytree(data, out)
    path = out / "dataset/manifest.json"
    m = json.loads(path.read_text())
    change(m["manifest"]["config"])
    path.write_text(json.dumps(m | {"dataset_sha256": text_sha256({k: v for k, v in m.items() if k != "dataset_sha256"})}))
    return out


@pytest.mark.parametrize("how", ["formal_manifest", "explored_manifest", "unknown_query", "formal_features_explored_slices"])
def test_a_manifest_that_contradicts_its_slices_is_refused_before_anything_is_written(trial, formal, tmp_path, how):
    if how == "formal_manifest":
        data = edited(trial, tmp_path / "data", lambda c: c.pop("contracts"))
    elif how == "explored_manifest":
        data = edited(formal, tmp_path / "data", lambda c: c.update(contracts="explore_as_of"))
    elif how == "unknown_query":
        data = edited(formal, tmp_path / "data", lambda c: c.update(contracts="latest"))
    else:
        w, data = synthetic.world(1, days=14, scenarios=("closed_early",)), tmp_path / "data"
        (tmp_path / "data").mkdir()
        write_rules(data / "rules.json", w.rules())
        rows, m = x.universe(ENV, w.plan, w.contracts()), synthetic.manifest(w, seed=1, commit="A")
        write(data / "dataset", m, x.Btc15m().features, rows, build(rows, w.open, m.snapshot_id, exploratory=True))
        shutil.copytree(formal / "labels", data / "labels")
    with pytest.raises(ValueError, match="不一致|不认识"):
        develop.run(data, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_labels_of_another_query_or_sample_are_refused(formal, tmp_path, monkeypatch):
    """BTC-180-02：决策时已核准、结果可知时条款退回待核准。正式路径生成不了标签，换入探索的标签目录也不收；配套的正常结算照常通过。"""
    monkeypatch.setattr(develop, "PARAMS", develop.PARAMS | {"paths": "20"})
    w = synthetic.world(1, days=14, scenarios=("closed_early",), withdrawn_s=0)
    rows = x.universe(ENV, w.plan, w.contracts())
    assert any(r.selected for r in rows)
    with pytest.raises(ValueError, match="needs_mapping"):
        x.label_rows(ENV, w.plan, w.contracts(), w.results)
    given = x.label_rows(ENV, w.plan, w.contracts(), w.results, exploratory=True)
    plain = synthetic.world(1, days=14, scenarios=("closed_early",))
    assert given == x.label_rows(ENV, plan := plain.plan, plain.contracts(), plain.results) and plan == w.plan  # 标签行本身看不出差别
    d = Dataset(formal / "dataset")

    def swapped(name, write):
        shutil.copytree(formal, tmp_path / name, ignore=shutil.ignore_patterns("labels"))
        write(tmp_path / name / "labels")
        return tmp_path / name

    bad = {
        "explored": (lambda p: write_settled(p, d.snapshot_id, given, w.contracts(), exploratory=True), "合约查询方式"),
        "other": (lambda p: write_settled(p, "other", given, plain.contracts()), "所属样本"),
        "bare": (lambda p: write_labels(p, given), "来源说明"),
    }
    for name, (write, why) in bad.items():
        with pytest.raises(ValueError, match=why):
            develop.run(swapped(name, write), tmp_path / f"{name}-out")
        assert not (tmp_path / f"{name}-out").exists()

    def table_only(p):
        shutil.copytree(formal / "labels", p)
        write_labels(p.with_name("new"), given[1:])
        shutil.copy(p.with_name("new") / "labels.parquet", p / "labels.parquet")

    def relaxed(p):  # 来源说明写成正式，但依据并未核准
        write_settled(p, d.snapshot_id, given, w.contracts(), exploratory=True)
        source = json.loads((p / "source.json").read_text())
        (p / "source.json").write_text(json.dumps(source | {"contracts": "contract_as_of"}))

    for name, write, why in (("table", table_only, "内容摘要"), ("relaxed", relaxed, "规则依据")):
        with pytest.raises(ValueError, match=why):
            settled(swapped(name, write), d)
    good = swapped("good", lambda p: write_settled(p, d.snapshot_id, given, plain.contracts()))
    assert develop.run(good, tmp_path / "good-out")["exploratory"] is False


def relabel(source, out, change):
    """复制样本，只改标签目录里的来源说明，不动标签表。"""
    shutil.copytree(source, out)
    path = out / "labels/source.json"
    body = json.loads(path.read_text())
    change(body)
    path.write_text(json.dumps(body))
    return out


def test_labels_of_two_mapping_histories_cannot_be_exchanged(tmp_path):
    """BTC-180-04：同一种子、同样的行情与入选名单，只有映射何时退回待核准不同。快照因此不同，两份实际生成的标签目录互换即拒绝；重建则快照不变。"""
    steady, turned = ({"explore": True} | kw for kw in ({}, {"withdrawn_s": 400}))
    a, b = small(tmp_path / "a", **steady), small(tmp_path / "b", **turned)
    (da, db) = (Dataset(p / "dataset") for p in (a, b))
    assert list(da.universe()) == list(db.universe()) and da.snapshot_id != db.snapshot_id
    for kept, other, d in ((a, b, da), (b, a, db)):
        out = tmp_path / f"{kept.name}-swapped"
        shutil.copytree(kept, out, ignore=shutil.ignore_patterns("labels"))
        shutil.copytree(other / "labels", out / "labels")
        with pytest.raises(ValueError, match="所属样本"):
            develop.run(out, tmp_path / "out")
        shutil.copy(other / "rules.json", out / "rules.json")
        with pytest.raises(ValueError, match="规则历史"):
            settled(out, d)
    assert not (tmp_path / "out").exists()
    again = synthetic.world(1, days=14, scenarios=("closed_early",), **turned)
    assert synthetic.manifest(again, seed=1, commit=db.manifest["manifest"]["commit"]).snapshot_id == db.snapshot_id
    late = synthetic.world(1, days=14, scenarios=("closed_early",), explore=True, withdrawn_s=399)
    assert synthetic.manifest(late, seed=1, commit=db.manifest["manifest"]["commit"]).snapshot_id != db.snapshot_id


def test_incomplete_or_foreign_rule_evidence_is_refused_before_anything_is_written(formal, tmp_path):
    """BTC-180-02 剩余项：标签表与 mapped 都不动，只缺一项依据，或把依据换成同一合约的另一版，都不收。"""
    history = json.loads((formal / "rules.json").read_text())
    ticker = history[0]["ticker"]
    first, last = (pick(v for v in history if v["ticker"] == ticker) for pick in (next, lambda vs: list(vs)[-1]))
    assert first["definition_sha256"] != last["definition_sha256"]
    of = lambda body: next(r for r in body["rules"] if r["ticker"] == ticker)  # noqa: E731
    bad = {
        "no_definition": lambda b: of(b).pop("definition_sha256"), "no_evidence": lambda b: of(b).pop("definition_evidence"), "no_status": lambda b: of(b).pop("mapping_status"),
        "older_version": lambda b: of(b).update({k: first[k] for k in ("definition_sha256", "definition_evidence")}), "other_definition": lambda b: of(b).update(definition_sha256=first["definition_sha256"]),
        "other_evidence": lambda b: of(b).update(definition_evidence=first["definition_evidence"]), "one_short": lambda b: b["rules"].pop(), "twice": lambda b: b["rules"].append(b["rules"][0]),
        "no_rules": lambda b: b.pop("rules"), "extra": lambda b: b.update(note="x"),
    }
    for name, change in bad.items():
        with pytest.raises(ValueError, match="规则依据|缺项"):
            develop.run(relabel(formal, tmp_path / name, change), tmp_path / "out")
    for name in ("edited", "gone"):
        shutil.copytree(formal, tmp_path / name)
        rules = tmp_path / name / "rules.json"
        rules.write_text(json.dumps(history[1:])) if name == "edited" else rules.unlink()
        with pytest.raises(ValueError, match="规则历史"):
            develop.run(tmp_path / name, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_second_observation_of_the_same_revision_is_read_back(formal, tmp_path):
    """BTC-180-05：先知道结果，稍后才补足结算时刻，是同一修订的两次观测，各有一条依据。"""
    w, d = synthetic.world(1, days=14, scenarios=("closed_early",)), Dataset(formal / "dataset")
    full, *rest = x.label_rows(ENV, w.plan, w.contracts(), w.results)
    early = replace(full, settled_at_ns=None, final_value_raw=None)
    late = replace(full, observation=1, available_at_ns=full.available_at_ns + 60 * x.SECOND, evidence_ids=("later",))
    shutil.copytree(formal, tmp_path / "data", ignore=shutil.ignore_patterns("labels"))
    write_settled(tmp_path / "data/labels", d.snapshot_id, [early, late, *rest], w.contracts())
    vault, one = settled(tmp_path / "data", d), next(r.sample.sample_id for r in d.universe() if r.tickers == (full.ticker,))
    assert [vault.labels((one,), t)[one][0].settled_at_ns for t in (late.available_at_ns - 1, late.available_at_ns)] == [None, full.settled_at_ns]


@pytest.mark.parametrize(("change", "why"), [({"event_ticker": "KXBTC15M-OTHER"}, "事件"), ({"environment": "other"}, "环境")])
def test_labels_of_another_event_or_environment_are_refused(formal, tmp_path, change, why):
    """BTC-180-07：另一生产者写出自洽的标签目录，合约相同而事件或环境不同。写入与读回都拒绝，没有 world 时也在建输出之前拒绝。"""
    w, d = synthetic.world(1, days=14, scenarios=("closed_early",)), Dataset(formal / "dataset")
    good, *rest = x.label_rows(ENV, w.plan, w.contracts(), w.results)
    bad = replace(good, **change)
    with pytest.raises(ValueError, match="事件|定义"):
        write_settled(tmp_path / "direct", d.snapshot_id, [bad, *rest], w.contracts())
    assert not (tmp_path / "direct").exists()

    shutil.copytree(formal, tmp_path / "data", ignore=shutil.ignore_patterns("labels"))
    labels = tmp_path / "data/labels"
    write_labels(labels, [bad, *rest], sources=("other",), licenses=lambda: {"other": License(local_use="allowed", store="allowed", basis="合成")})
    source = json.loads((formal / "labels/source.json").read_text())
    for r in source["rules"]:
        if r["ticker"] == bad.ticker:
            r.update({k: v for k, v in change.items() if k in r})
    (labels / "source.json").write_text(json.dumps(source | {"labels_sha256": sha256((labels / "labels.parquet").read_bytes())}))
    with pytest.raises(ValueError, match=why):
        develop.run(tmp_path / "data", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_an_interrupted_label_directory_leaves_nothing_and_can_be_retried(formal, tmp_path, monkeypatch):
    """BTC-180-08：标签表写完、来源说明未写成时中断，不留半成品，原路径可以重试；已成功的目录不被覆盖。"""
    w, d = synthetic.world(1, days=14, scenarios=("closed_early",)), Dataset(formal / "dataset")
    rows, out = x.label_rows(ENV, w.plan, w.contracts(), w.results), tmp_path / "labels"
    real, seen = labels_module._sha, []

    def broken(path):
        seen.append(path.exists())
        raise OSError("磁盘已满")

    monkeypatch.setattr(labels_module, "_sha", broken)
    with pytest.raises(OSError, match="磁盘已满"):
        write_settled(out, d.snapshot_id, rows, w.contracts())
    assert seen == [True] and not list(tmp_path.iterdir())
    monkeypatch.setattr(labels_module, "_sha", real)
    write_settled(out, d.snapshot_id, rows, w.contracts())
    kept = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(FileExistsError):
        write_settled(out, "other", rows, w.contracts())
    assert {p.name: p.read_bytes() for p in out.iterdir()} == kept and [p.name for p in tmp_path.iterdir()] == ["labels"]


def test_a_later_correction_never_changes_what_was_known_before(formal, tmp_path):
    w, d = synthetic.world(1, days=14, scenarios=("closed_early",)), Dataset(formal / "dataset")
    rows = x.label_rows(ENV, w.plan, w.contracts(), w.results)
    other = {"yes": "no", "no": "yes"}[rows[0].result]
    fixed = replace(rows[0], revision=1, result=other, yes_value_e4=x.PAYS_E4[other], evidence_ids=("later",), available_at_ns=rows[0].available_at_ns + 10**12)
    shutil.copytree(formal, tmp_path / "data", ignore=shutil.ignore_patterns("labels"))
    write_settled(tmp_path / "data/labels", d.snapshot_id, [*rows, fixed], w.contracts())
    vault, one = settled(tmp_path / "data", d), next(r.sample.sample_id for r in d.universe() if r.tickers == (rows[0].ticker,))
    assert [vault.labels((one,), t)[one][0].result for t in (fixed.available_at_ns - 1, fixed.available_at_ns)] == [rows[0].result, other]


def test_a_formal_experiment_refuses_proposed_samples(trial, tmp_path):
    d = Dataset(trial / "dataset")
    m = d.manifest["manifest"]
    plan = develop.split(m["start_ns"] + x.LENGTH_S * x.SECOND, 14)
    formal = develop.synthetic_experiment(plan, 1)
    with Registry(tmp_path / "r.sqlite", sealed=tmp_path / "sealed") as registry:
        registry.register(formal)
        with pytest.raises(ValueError, match="只能用于探索"):
            freeze(registry, formal.experiment_id, develop.samples(d)[0], Vault(trial / "labels", d.universe()))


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
