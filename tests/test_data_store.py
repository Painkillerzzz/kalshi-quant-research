"""共享数据入口的读写：批量与逐时点一致、未来内容不影响先前切片、分区与并行无关、标签隔离。只用合成数据。"""

import json
import os
import random
import subprocess
import sys
from dataclasses import replace
from functools import partial
from itertools import islice
from multiprocessing import get_context
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from kqr.core.canonical import sha256
from kqr.core.visibility import Fact
from kqr.data.hindsight import LabelRow
from kqr.data.manifest import License
from kqr.data.store import BATCH, Dataset, DatasetInvalid, read_rows, write, write_predictions, write_rows
from kqr.data.synthetic import DOMAINS, ENV, H, S, manifest, opener, world
from kqr.data.types import PredictionRow, Sequence, Stamp
from kqr.data.vault import Vault, write_labels
from kqr.data.view import Assumed, bind, build, build_slice
from kqr.models.interface import State

WORLDS = {d: world(d) for d in DOMAINS}


def save(root, domain, w=None, **kw):
    w = w or WORLDS[domain]
    m = manifest(w, domain)
    return write(root, m, w.extractor.features, w.universe, build(w.universe, w.open, m.snapshot_id), **kw)


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    root = tmp_path_factory.mktemp("sets")
    for d in DOMAINS:
        save(root / d, d)
    return {d: Dataset(root / d) for d in DOMAINS}


def contents(slices):
    return {s.sample.sample_id: s.content_sha256() for s in slices}


# ---- 往返与查询 ----


@pytest.mark.parametrize("domain", DOMAINS)
def test_batch_point_and_stored_slices_are_identical(stored, domain):
    w, d = WORLDS[domain], stored[domain]
    batch = list(d.slices())
    extractor, sources = w.open()
    picked = {r.sample.sample_id: r for r in w.universe if r.selected}
    assert len(batch) == len(picked)
    for s in batch:
        assert s == build_slice(picked[s.sample.sample_id], extractor, sources, d.snapshot_id)
    assert [d.get(s.sample.sample_id) for s in batch[::7]] == batch[::7]
    assert [(s.sample.decision_time_ns, s.sample.sample_id) for s in batch] == sorted((s.sample.decision_time_ns, s.sample.sample_id) for s in batch)


def test_universe_keeps_excluded_samples_and_they_have_no_slice(stored):
    d = stored["btc15m"]
    gone = [r for r in d.universe() if not r.selected]
    assert set(d.universe()) == set(WORLDS["btc15m"].universe) and len(gone) == 7
    with pytest.raises(KeyError, match="放弃"):
        d.get(gone[0].sample.sample_id)


def test_filters(stored):
    d = stored["weather_high"]
    rows = list(d.slices())
    lo, hi = rows[5].sample.decision_time_ns, rows[-5].sample.decision_time_ns
    assert [s for s in rows if lo <= s.sample.decision_time_ns < hi] == list(d.slices(start_ns=lo, end_ns=hi))
    entity = rows[3].sample.entity
    assert [s for s in rows if s.sample.entity == entity] == list(d.slices(entities=[entity]))
    few = next(d.slices(columns=["lead", "observations"]))
    assert ([v.name for v in few.values], [q.name for q in few.sequences]) == (["lead"], ["observations"])
    for bad in (dict(columns=["nope"]), dict(shard=(2, 2))):
        with pytest.raises(ValueError):
            list(d.slices(**bad))
    with pytest.raises(KeyError):
        list(d.slices(sample_ids=["nope"]))


def test_shards_are_disjoint_and_complete(stored):
    d = stored["btc15m"]
    parts = [[s.sample.sample_id for s in d.slices(shard=(i, 3))] for i in range(3)]
    assert sorted(sum(parts, [])) == sorted(contents(d.slices())) and all(parts)


def test_raw_columns_can_be_read_without_rebuilding_slices(stored):
    """模型侧直接读取值列：序列长度为步数乘各轴长度，次序与切片相同。"""
    d = stored["btc15m"]
    f = sorted((d.root / "sequences/book_levels").rglob("*.parquet"))[0]
    t = pq.read_table(f, columns=["sample_id", "price", "price#"]).to_pylist()[0]
    q = d.get(t["sample_id"]).sequences[0]
    assert t["price"] == [v for s in q.steps for v in s.values[::2]] and len(t["price"]) == 20 * 2 * 3


# ---- 分区、并行与重建 ----


def test_partitioning_and_processes_do_not_change_anything(tmp_path, stored):
    w = WORLDS["btc15m"]
    m = manifest(w, "btc15m")
    shuffled = random.Random(3).sample(w.universe, len(w.universe))
    body = write(tmp_path / "x", m, w.extractor.features, shuffled, build(shuffled, partial(opener, "btc15m"), m.snapshot_id, jobs=2, chunk=3), partition_ns=900 * S)
    d = Dataset(tmp_path / "x")
    assert list(d.slices()) == list(stored["btc15m"].slices()) and len(list((d.root / "features").iterdir())) > 1
    assert body["content_sha256"] == stored["btc15m"].manifest["content_sha256"]


def test_rebuilding_gives_the_same_files(tmp_path, stored):
    assert save(tmp_path / "again", "nba_game")["dataset_sha256"] == stored["nba_game"].manifest["dataset_sha256"]


def test_more_samples_than_one_row_batch(tmp_path):
    w = world("btc15m", size=60)
    save(tmp_path / "big", "btc15m", w)
    d = Dataset(tmp_path / "big")
    assert d.manifest["slices"] == 350 > BATCH and len(list(d.slices())) == 350
    stream = d.slices()
    assert len(list(islice(stream, 3))) == 3  # 可以中途停止


def test_evidence_location_changes_keep_the_content(stored):
    w = WORLDS["nba_game"]
    moved = replace(w, facts=tuple(replace(f, evidence_id=f"other/{f.evidence_id}") for f in w.facts))
    assert contents(build(moved.universe, moved.open, "x")) == contents(stored["nba_game"].slices())


# ---- 反例：未来内容不得影响先前切片 ----


@pytest.mark.parametrize("domain", DOMAINS)
def test_later_facts_never_change_an_earlier_slice(stored, domain):
    """决策之后才可见的事实改写、删去或添上修订，之前的切片逐项不变；该时刻之后的切片确有变化，说明改动有效。"""
    w, before = WORLDS[domain], list(stored[domain].slices())
    cut = before[len(before) // 2].sample.decision_time_ns
    early = {s.sample.sample_id for s in before if s.sample.decision_time_ns <= cut}

    def spoil(v):
        return v + 9_999 if type(v) is int else tuple(map(spoil, v)) if type(v) is tuple and all(type(x) is int for x in v) else v

    spoiled = [f if f.available_at_ns <= cut else replace(f, value=spoil(f.value)) for f in w.facts]
    trades = tuple(t if t.available_at_ns <= cut else replace(t, count_e2=t.count_e2 + 100) for t in w.trades)
    revised = [*w.facts, *(Fact(f.entity, (f.order[0], 99) if len(f.order) > 1 else (99,), spoil(f.value), "late", cut + 1, "V1", f.age_from_ns) for f in w.facts if f.entity[1] not in ("contract", "book"))]
    seen = {(f.entity, f.order[0]) for f in w.facts if f.available_at_ns <= cut}
    revised = [f for f in revised if f.evidence_id != "late" or len(f.order) > 1 and (f.entity, f.order[0]) in seen]
    whole, changed = contents(before), 0
    for other in (replace(w, facts=tuple(spoiled), trades=trades), replace(w, facts=tuple(f for f in w.facts if f.available_at_ns <= cut or f.entity[1] in ("calendar", "contract", "fixture"))), replace(w, facts=tuple(revised))):
        after = contents(build(other.universe, other.open, "x"))
        assert {i: after[i] for i in early} == {i: whole[i] for i in early}
        changed += after != whole
    assert changed >= 2


def test_changed_labels_never_reach_a_slice(tmp_path, stored):
    w = WORLDS["btc15m"]
    flipped = replace(w, labels=tuple(replace(x, result="no", yes_value_e4=0) for x in w.labels))
    assert contents(build(flipped.universe, flipped.open, "x")) == contents(stored["btc15m"].slices())
    assert not [c for d in stored.values() for f in d.manifest["files"] for c in pq.read_schema(d.root / f).names if c in ("result", "yes_value_e4", "final_value_raw")]


def test_a_late_revision_is_used_only_from_when_it_was_seen():
    w = WORLDS["btc15m"]
    late = next(f for f in w.facts if f.entity[1] == "index" and f.order[1] == 1)
    _, sources = w.open()
    old = bind(sources, ENV, late.available_at_ns - 1).each_as_of(late.entity, since=late.order[0], until=late.order[0] + 1)
    new = bind(sources, ENV, late.available_at_ns).each_as_of(late.entity, since=late.order[0], until=late.order[0] + 1)
    assert new[0][1].value - old[0][1].value == 100


def test_the_expected_gaps_are_reported_with_their_reasons(stored):
    reasons = {(v.name, v.reason) for d in stored.values() for s in d.slices() for v in s.values if v.reason}
    assert {("distance", "strike_pending"), ("spread", "no_level"), ("spread", "invalid_book"), ("taker_net", "window_unproven"), ("observed_high", "not_yet_available"), ("home_mid", "stale")} <= reasons


# ---- 视图 ----


def test_the_view_cannot_ask_about_the_future_or_another_environment():
    _, sources = WORLDS["btc15m"].open()
    now = WORLDS["btc15m"].universe[0].sample.decision_time_ns
    view = bind(sources, ENV, now)
    assert view.book_at("SYN15M-0", now, max_age_ns=None).ok
    with pytest.raises(ValueError):
        view.book_at("SYN15M-0", now + 1, max_age_ns=None)
    with pytest.raises(ValueError):
        view.as_of(("prod", "book", "SYN15M-0"), max_age_ns=None)
    with pytest.raises(AttributeError):
        view.now_ns = now + 1
    with pytest.raises(KeyError):
        view.as_of((ENV, "result", "SYN15M-0"), max_age_ns=None)


def test_assumed_times_only_reach_exploratory_slices():
    w = WORLDS["weather_high"]
    extractor, sources = w.open()
    v3 = [replace(f, tier="V3", available_at_ns=None) for f in w.facts if f.entity[1] == "forecast"]
    backfilled = Assumed(v3, lambda f: f.age_from_ns + 5 * H)
    with pytest.raises(ValueError, match="V3"):
        build_slice(w.universe[0], extractor, sources | {"forecast": backfilled}, "x")

    class Loose:
        """同一特征构建，预报改以 V3 查询。"""

        def as_of(self, *a, min_tier="V2", **kw):
            return backfilled.as_of(*a, min_tier="V3", **kw)

        def each_as_of(self, *a, min_tier="V2", **kw):
            return backfilled.each_as_of(*a, min_tier="V3", **kw)

    with pytest.raises(ValueError, match="探索"):
        build_slice(w.universe[0], extractor, sources | {"forecast": Loose()}, "x")
    f = extractor.features
    loose = lambda c: replace(c, min_tier="V3") if "forecast" in c.source else c  # noqa: E731
    extractor = type("E", (), {"features": replace(f, features=tuple(map(loose, f.features)), sequences=tuple(replace(q, channels=tuple(map(loose, q.channels))) for q in f.sequences)), "extract": extractor.extract})()
    s = build_slice(w.universe[0], extractor, sources | {"forecast": Loose()}, "x", exploratory=True)
    assert s.exploratory and s.values[0].stamp.tier == "V3" and s.values[0].stamp.available_at_ns is None


# ---- 写入核验 ----


def test_writes_are_complete_or_absent(tmp_path):
    w = WORLDS["nba_game"]
    m = manifest(w, "nba_game")
    rows = list(build(w.universe, w.open, m.snapshot_id))
    for bad in (rows[:-1], rows[::-1], [replace(s, snapshot_id="other") for s in rows], [*rows, rows[-1]]):
        with pytest.raises(ValueError):
            write(tmp_path / "d", m, w.extractor.features, w.universe, bad)
        assert not list(tmp_path.iterdir())
    write(tmp_path / "d", m, w.extractor.features, w.universe, rows)
    with pytest.raises(FileExistsError):
        write(tmp_path / "d", m, w.extractor.features, w.universe, rows)
    with pytest.raises(ValueError, match="重复"):
        list(build([*w.universe, w.universe[0]], w.open, "x"))


def _save_same(root):
    try:
        return save(root, "nba_game")["dataset_sha256"]
    except FileExistsError:
        return "exists"


def test_concurrent_writers_leave_one_complete_dataset(tmp_path):
    """同时写同一目录：恰有一份写成，其余得到已存在，不留半成品，也不互相删除临时目录。"""
    with get_context("spawn").Pool(3) as pool:
        made = pool.map(_save_same, [tmp_path / "d"] * 3, chunksize=1)
    assert made.count("exists") == 2 and Dataset(tmp_path / "d").manifest["dataset_sha256"] in made
    assert [p.name for p in tmp_path.iterdir()] == ["d"]


def test_a_race_lost_at_the_last_step_is_reported_as_already_there(tmp_path, monkeypatch):
    first = save(tmp_path / "d", "nba_game")
    monkeypatch.setattr(type(tmp_path), "exists", lambda self, **kw: False)  # 开始时还没有，改名时已被别人写成
    with pytest.raises(FileExistsError):
        save(tmp_path / "d", "nba_game")
    assert [p.name for p in tmp_path.iterdir()] == ["d"] and Dataset(tmp_path / "d").manifest == first


@pytest.mark.parametrize("damage", ["file", "manifest", "extra"])
def test_damage_is_detected_on_open(tmp_path, damage):
    save(tmp_path / "d", "nba_game")
    path = tmp_path / "d/universe/part-0.parquet"
    if damage == "file":
        path.write_bytes(path.read_bytes()[:-1] + b"x")
    elif damage == "extra":
        (tmp_path / "d/universe/part-1.parquet").write_bytes(b"")
    else:
        body = json.loads((tmp_path / "d/manifest.json").read_text())
        (tmp_path / "d/manifest.json").write_text(json.dumps(body | {"samples": 1}))
    with pytest.raises(DatasetInvalid):
        Dataset(tmp_path / "d")


# ---- 预测与标签 ----


def predictions(d, n=5):
    return [PredictionRow(s.sample.sample_id, d.snapshot_id, d.features.feature_version, s.group_id, s.sample.decision_time_ns, "E", "settlement", "m", "1", sha256("r"), "offline", 1,
                          states=(State("up", 0.5, ("A", "B")), State("down", 0.5), State("abnormal", 0.0, abnormal=True)), intervals=(("A", 0.4, 0.6), ("B", 0.5, 0.5))) for s in islice(d.slices(), n)]  # fmt: skip


def test_prediction_rows_round_trip_and_conflicts_are_refused(tmp_path, stored):
    rows = predictions(stored["btc15m"])
    assert write_rows(tmp_path / "p.parquet", PredictionRow, [*rows, rows[0]], lambda r: r.key) == 5
    assert set(r.key for r in read_rows(tmp_path / "p.parquet", PredictionRow)) == {r.key for r in rows}
    assert rows[0] in list(read_rows(tmp_path / "p.parquet", PredictionRow))
    with pytest.raises(ValueError, match="主键"):
        write_rows(tmp_path / "q.parquet", PredictionRow, [rows[0], replace(rows[0], generated_at_ns=2)], lambda r: r.key)
    with pytest.raises(FileExistsError):
        write_rows(tmp_path / "p.parquet", PredictionRow, rows, lambda r: r.key)
    assert [p.name for p in tmp_path.iterdir()] == ["p.parquet"]


def answer(d, s, row, names=None, **kw):
    """一份离线预测与它的请求。"""
    q = s.request(row, d.features, names)
    p = PredictionRow(s.sample.sample_id, d.snapshot_id, d.features.feature_version, s.group_id, s.sample.decision_time_ns, q.event_ticker, "settlement", "m", "1", q.digest(), "offline", 1, abstained="demo")
    return replace(p, **kw), q


@pytest.mark.parametrize("domain", DOMAINS)
def test_predictions_are_checked_against_the_stored_slices_when_written(tmp_path, stored, domain):
    d = stored[domain]
    rows = {r.sample.sample_id: r for r in d.universe()}
    name = d.features.features[0].name
    made = []
    for s in islice(d.slices(columns=[name]), 4):  # 模型只读一列，写入时对照完整切片
        made.append(answer(d, s, rows[s.sample.sample_id]))
        assert made[-1][1] == d.get(s.sample.sample_id).request(rows[s.sample.sample_id], d.features, [name])
    assert write_predictions(tmp_path / "p.parquet", d, [*reversed(made), made[0]]) == 4
    assert {r.key: r for r in read_rows(tmp_path / "p.parquet", PredictionRow)} == {p.key: p for p, _ in made}
    (p, q), (_, other) = made[:2]
    for bad in ((replace(p, event_ticker="E2"), q), (replace(p, group_id="x"), q), (replace(p, request_digest=other.digest()), other), (p, replace(q, features=()))):
        with pytest.raises(ValueError, match="不是|不含"):
            write_predictions(tmp_path / "q.parquet", d, [made[1], bad])
    with pytest.raises(ValueError, match="主键"):
        write_predictions(tmp_path / "q.parquet", d, [(p, q), (replace(p, abstained="later"), q)])
    with pytest.raises(KeyError):
        write_predictions(tmp_path / "q.parquet", d, [(replace(p, sample_id="nope"), q)])
    assert not (tmp_path / "q.parquet").exists()


# ---- 许可与证据 ----


def test_permission_is_checked_again_on_every_read(tmp_path):
    w = WORLDS["weather_high"]
    m = manifest(w, "weather_high")
    only = License(local_use="allowed", basis="用户确认")
    m = replace(m, sources=tuple(replace(s, license=only) if s.name == "forecast" else s for s in m.sources))
    write(tmp_path / "d", m, w.extractor.features, w.universe, build(w.universe, w.open, m.snapshot_id))
    local, training = Dataset(tmp_path / "d"), Dataset(tmp_path / "d", use="training")
    names = {x.name for x in (*local.features.features, *local.features.sequences)}
    free = training.allowed()
    assert local.allowed() == names and free < names and all("forecast" not in c.source for c in w.extractor.features.features if c.name in free)
    assert list(local.slices()) and list(training.slices(columns=free))
    for ask in (lambda: next(training.slices()), lambda: training.get(w.universe[0].sample.sample_id), lambda: next(training.slices(columns=names - free))):
        with pytest.raises(PermissionError, match="forecast"):
            ask()
    now = {s.name: s.license for s in m.sources}
    withdrawn = Dataset(tmp_path / "d", licenses=now | {"forecast": License(local_use="denied")})  # 写入之后许可被收回
    unlisted = Dataset(tmp_path / "d", licenses={k: v for k, v in now.items() if k != "forecast"})
    for d in (withdrawn, unlisted):
        assert d.allowed() == free
        with pytest.raises(PermissionError):
            next(d.slices())
    with pytest.raises(ValueError, match="用途"):
        Dataset(tmp_path / "d", use="anything")


@pytest.mark.parametrize("domain", DOMAINS)
def test_every_stamp_leads_back_to_the_records_it_came_from(stored, domain):
    """取自查询与由多项推导的标记，证据都能在原始事实里找到，可见时刻恰为其中最晚者。"""
    w = WORLDS[domain]
    seen = {f.evidence_id: f.available_at_ns for f in w.facts} | {t.evidence_id: t.available_at_ns for t in w.trades}
    stamps = [x for s in stored[domain].slices() for x in (*(v.stamp for v in s.values), *(y.stamp for q in s.sequences for y in (q, *q.steps))) if x]
    assert {x.basis for x in stamps} <= {"query", "derived"} and len(stamps) > 20
    for x in stamps:
        assert x.visible_at_ns == max(seen[e] for e in x.evidence_ids)


INFER = """
import sys
opened = []
sys.addaudithook(lambda event, args: opened.append(str(args[0])) if event in ("open", "os.listdir", "os.scandir") else None)
from kqr.data.store import Dataset
d = Dataset(sys.argv[1])
rows = {r.sample.sample_id: r for r in d.universe()}
n = sum(len(s.request(rows[s.sample.sample_id], d.features).features) > 0 for s in d.slices())
assert n == d.manifest["slices"] > 0
assert any("dataset" in x for x in opened) and not any(x.startswith(sys.argv[2]) for x in opened), opened
assert not {"kqr.data.hindsight", "kqr.data.vault"} & sys.modules.keys()
"""


def test_inference_never_opens_or_needs_the_labels(tmp_path):
    """推理进程从头到尾没有打开标签目录，也没有载入标签模块；标签目录不存在时照常可用。"""
    w = WORLDS["btc15m"]
    save(tmp_path / "dataset", "btc15m")
    write_labels(tmp_path / "labels", w.labels, w.targets)
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(Path(__file__).parents[1] / "src")}
    for gone in (False, True):
        if gone:
            (tmp_path / "labels").rename(tmp_path / "elsewhere")
        done = subprocess.run([sys.executable, "-c", INFER, str(tmp_path / "dataset"), str(tmp_path / "labels")], env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr


@pytest.fixture
def vault(tmp_path):
    w = WORLDS["weather_high"]
    write_labels(tmp_path / "labels", w.labels, w.targets)
    return Vault(tmp_path / "labels", w.universe)


def test_labels_are_given_only_once_known(vault):
    rows = WORLDS["weather_high"].universe
    first = rows[0].sample.sample_id
    at = vault.known_at([first])[first]
    assert at > rows[0].sample.decision_time_ns
    assert vault.labels([first], at - 1)[first] == () and len(vault.labels([first], at)[first]) == 2
    assert vault.scorer(at - 1)([first]) == {} and {x.result for x in vault.scorer(at)([first])[first]} == {"yes", "no"}
    assert vault.targets([first], "daily_high", at - 60 * S - 1) == {} and vault.targets([first], "daily_high", at)[first].unit == "degF"
    with pytest.raises(KeyError):
        vault.labels(["nope"], at)


def test_a_day_without_a_measured_high_still_has_bucket_labels(vault):
    last = WORLDS["weather_high"].universe[-1].sample.sample_id
    assert vault.targets([last], "daily_high", 2**62) == {} and last in vault.scorer(2**62)([last])


def test_a_correction_applies_only_after_it_was_known(tmp_path):
    w = WORLDS["btc15m"]
    a = w.labels[0]
    fixed = replace(a, revision=1, result="no" if a.result == "yes" else "yes", yes_value_e4=10_000 - a.yes_value_e4, available_at_ns=a.available_at_ns + H)
    withdrawn = LabelRow(**{**{k: getattr(w.labels[1], k) for k in w.labels[1].__dataclass_fields__}, "revision": 1, "result": None, "yes_value_e4": None, "reason": "withdrawn", "available_at_ns": w.labels[1].available_at_ns + H})
    write_labels(tmp_path / "l", [a, fixed, w.labels[1], withdrawn])
    v = Vault(tmp_path / "l", w.universe)
    of = lambda ticker: next(r.sample.sample_id for r in w.universe if r.tickers == (ticker,))  # noqa: E731
    i, j, k = of(a.ticker), of(w.labels[1].ticker), of(w.labels[2].ticker)
    assert v.labels([i], fixed.available_at_ns - 1)[i] == (a,) and v.labels([i], fixed.available_at_ns)[i] == (fixed,)
    assert v.known_at([i, j, k]) == {i: a.available_at_ns, j: w.labels[1].available_at_ns, k: None}
    assert j in v.scorer(withdrawn.available_at_ns - 1)([j]) and v.scorer(withdrawn.available_at_ns)([j]) == {}


def test_an_empty_sequence_keeps_its_evidence(tmp_path):
    """已收盘等结论没有步可附证据，写在序列一级，往返后不丢。"""
    d, w = "btc15m", WORLDS["btc15m"]
    m = manifest(w, d)
    seal = Stamp(("lifecycle:1",), "V1", 1, received_at_ns=1)
    slices = [replace(x, sequences=(Sequence("book_levels", (), "closed", stamp=seal), *x.sequences[1:])) for x in build(w.universe, w.open, m.snapshot_id)]
    write(tmp_path / "x", m, w.extractor.features, w.universe, slices)
    assert list(Dataset(tmp_path / "x").slices()) == slices


def test_stored_slices_make_requests_from_the_universe(stored):
    for d in DOMAINS:
        rows = {r.sample.sample_id: r for r in stored[d].universe()}
        s = next(stored[d].slices())
        row = rows[s.sample.sample_id]
        assert {m.ticker for m in s.request(row, stored[d].features).markets} == set(row.tickers)
