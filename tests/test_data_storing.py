"""写盘前的留存许可：数据集、标签与预测三处写入同一规则，任一来源不准许就不留文件。只用合成数据，以改写环境名代表真实环境。"""

import os
import shutil
from dataclasses import replace
from itertools import product

import pyarrow.parquet as pq
import pytest

from kqr.data import store
from kqr.data.__main__ import main
from kqr.data.manifest import Coverage, License, Source, permission, read_registry
from kqr.data.store import Dataset, DatasetInvalid, write, write_predictions
from kqr.data.synthetic import manifest, world
from kqr.data.vault import Vault, write_labels
from kqr.data.view import build

DOMAIN, ENV = "weather_high", "prod"
KEEP = License(store="allowed", local_use="allowed", basis="测试")
W = world(DOMAIN)
LABELS = [replace(r, environment=ENV) for r in W.labels]
TARGETS = [replace(r, environment=ENV) for r in W.targets]
REFUSED = [License(local_use="allowed", basis="测试"), License(store="allowed", basis="测试"), replace(KEEP, store="denied"), License(), None]  # 只准本地使用、只准留存、禁止、未知、没有登记


def real(sources=None):
    """同一份内容，环境改为非合成。"""
    m = replace(manifest(W, DOMAIN), environment=ENV, universe_sources=("calendar", "contract"))
    m = m if sources is None else replace(m, sources=sources)
    rows = tuple(replace(r, sample=replace(r.sample, environment=ENV)) for r in W.universe)
    made = (replace(s, sample=replace(s.sample, environment=ENV)) for s in build(W.universe, W.open, m.snapshot_id))
    return m, W.extractor.features, sorted(rows, key=lambda r: (r.sample.decision_time_ns, r.sample.sample_id)), sorted(made, key=lambda s: (s.sample.decision_time_ns, s.sample.sample_id))


def registry(*names, **kw):
    return dict.fromkeys(names or (*W.extractor.features.sources, "contract"), KEEP) | kw


def changed(now, name, to):
    return {k: v for k, v in (now | {name: to}).items() if v is not None}


def nothing(folder):
    return not list(folder.iterdir())


def untouched():
    raise AssertionError("未获许可就取了切片")
    yield


@pytest.mark.parametrize("to", REFUSED)
@pytest.mark.parametrize("name", sorted({*W.extractor.features.sources, "contract"}))
def test_a_dataset_is_not_written_unless_every_source_may_be_used_and_kept(tmp_path, name, to):
    m, features, rows, _ = real()
    with pytest.raises(PermissionError, match=name):
        write(tmp_path / "d", m, features, rows, untouched(), licenses=lambda: changed(registry(), name, to))
    assert nothing(tmp_path)


def test_permission_to_keep_is_enough_to_write_but_not_to_train(tmp_path):
    m, features, rows, made = real()
    assert write(tmp_path / "d", m, features, rows, made, licenses=registry)["slices"] == len(made)
    assert len(list(Dataset(tmp_path / "d", licenses=registry).slices())) == len(made)
    with pytest.raises(PermissionError, match="training"):
        next(Dataset(tmp_path / "d", use="training", licenses=registry).slices())


def test_outside_synthetic_data_a_current_registry_is_required(tmp_path):
    """清单里写的许可是写入方自己填的，不能替代现行登记。"""
    m, features, rows, made = real()
    with pytest.raises(ValueError, match="licenses"):
        write(tmp_path / "d", m, features, rows, made)
    with pytest.raises(TypeError, match="licenses"):
        write(tmp_path / "d", m, features, rows, made, licenses=registry())
    assert nothing(tmp_path)


def test_synthetic_data_needs_no_registry_but_obeys_one_that_is_given(tmp_path):
    m = manifest(W, DOMAIN)
    args = m, W.extractor.features, W.universe
    with pytest.raises(PermissionError, match="forecast"):
        write(tmp_path / "d", *args, untouched(), licenses=lambda: changed(registry(), "forecast", None))
    assert nothing(tmp_path) and write(tmp_path / "d", *args, build(W.universe, W.open, m.snapshot_id))


@pytest.mark.parametrize("after", [3, None])
def test_permission_withdrawn_while_writing_leaves_nothing(tmp_path, monkeypatch, after):
    """写到一半时，或最后一个切片之后、改名到位之前撤回。"""
    monkeypatch.setattr("kqr.data.store.BATCH", 2)
    m, features, rows, made = real()
    now, taken = registry(), []

    def slices():
        for n, s in enumerate(made, 1):
            if n == after:
                now.pop("forecast")
            taken.append(n)
            yield s
        now.pop("forecast", None)

    with pytest.raises(PermissionError, match="forecast"):
        write(tmp_path / "d", m, features, rows, slices(), licenses=lambda: now)
    assert nothing(tmp_path) and len(taken) == (4 if after else len(made)) and len(made) > 4


@pytest.mark.parametrize("selected", [True, False], ids=["有入选", "零入选"])
@pytest.mark.parametrize("step", ["close", "_sha", "_save"], ids=["尾批刷盘", "文件散列", "清单写完"])
def test_permission_withdrawn_after_the_last_slice_still_stops_the_rename(tmp_path, monkeypatch, step, selected):
    """最后一次核对紧邻改名：切片取完之后，每一步做完时撤回，都不留下正式或临时目录。"""
    m, features, rows, made = real()
    if not selected:
        rows, made = [replace(r, excluded="closed", excluded_known_at_ns=r.sample.decision_time_ns) for r in rows], []
    now, drained = registry(), []
    owner = store._Parts if step == "close" else store
    plain = getattr(owner, step)

    def then(*a):
        out = plain(*a)
        if drained:
            now.pop("forecast", None)
        return out

    def slices():
        yield from made
        drained.append(1)

    monkeypatch.setattr(owner, step, then)
    with pytest.raises(PermissionError, match="forecast"):
        write(tmp_path / "d", m, features, rows, slices(), licenses=lambda: now)
    assert "forecast" not in now and nothing(tmp_path)


def test_a_refused_write_leaves_a_finished_one_alone(tmp_path):
    """另一进程已写成同一目录，这一份随后被拒：不动已有的目录，也不留临时文件。"""
    m, features, rows, made = real()
    now = registry()

    def slices():
        yield from made
        write(tmp_path / "d", m, features, rows, iter(made), licenses=registry)
        now.pop("forecast")

    with pytest.raises(PermissionError, match="forecast"):
        write(tmp_path / "d", m, features, rows, slices(), licenses=lambda: now)
    assert [p.name for p in tmp_path.iterdir()] == ["d"] and len(list(Dataset(tmp_path / "d", licenses=registry).slices())) == len(made)


# ---- 标签 ----


@pytest.mark.parametrize("to", REFUSED)
@pytest.mark.parametrize("rows", [(LABELS, ()), ((), TARGETS), (LABELS, TARGETS)])
def test_labels_follow_the_same_rule(tmp_path, rows, to):
    with pytest.raises(PermissionError, match="settlement"):
        write_labels(tmp_path / "l", *rows, sources=("settlement", "contract"), licenses=lambda: changed(registry("settlement", "contract"), "settlement", to))
    assert nothing(tmp_path)
    write_labels(tmp_path / "l", *rows, sources=("settlement", "contract"), licenses=lambda: registry("settlement", "contract"))


@pytest.mark.parametrize("kw", [{}, {"licenses": registry}, {"sources": ("settlement",)}, {"sources": (), "licenses": registry}])
def test_real_labels_must_name_their_sources_and_a_registry(tmp_path, kw):
    for rows in ((LABELS, ()), ((), TARGETS), ([*W.labels, *LABELS], ())):
        with pytest.raises(ValueError, match="licenses|来源"):
            write_labels(tmp_path / "l", *rows, **kw)
    assert nothing(tmp_path)


def test_permission_withdrawn_while_writing_labels_leaves_nothing(tmp_path):
    answers = iter([registry("settlement"), {}])
    with pytest.raises(PermissionError, match="settlement"):
        write_labels(tmp_path / "l", LABELS, sources=("settlement",), licenses=lambda: next(answers))
    assert nothing(tmp_path)


# ---- 预测 ----


def test_predictions_are_kept_only_while_their_dataset_may_be(tmp_path):
    """预测由数据集派生，留存与否随数据集的全部来源。"""
    m, features, rows, made = real()
    now = registry()
    write(tmp_path / "d", m, features, rows, made, licenses=lambda: now)
    (tmp_path / "out").mkdir()
    d = Dataset(tmp_path / "d", licenses=lambda: now)
    now["forecast"] = License(local_use="allowed", basis="测试")
    with pytest.raises(PermissionError, match="store"):
        write_predictions(tmp_path / "out/p.parquet", d, [])
    now["forecast"] = KEEP
    assert nothing(tmp_path / "out") and write_predictions(tmp_path / "out/p.parquet", d, []) == 0


def test_permission_withdrawn_while_writing_predictions_leaves_nothing(tmp_path):
    m, features, rows, made = real()
    write(tmp_path / "d", m, features, rows, made, licenses=registry)
    (tmp_path / "out").mkdir()
    asked = []

    def now():
        asked.append(1)
        return registry() if len(asked) == 1 else registry(contract=License(local_use="allowed", basis="测试"))

    with pytest.raises(PermissionError, match="contract"):
        write_predictions(tmp_path / "out/p.parquet", Dataset(tmp_path / "d", licenses=now), [])
    assert nothing(tmp_path / "out") and len(asked) > 1


# ---- 登记文件 ----


@pytest.mark.parametrize("text", [
    '{"a": {"store": "denied"}, "a": {"store": "allowed", "basis": "x"}}', '{"a": {"store": "allowed", "basis": "x"}, "a": {"store": "denied"}}',
    '{"a": {"store": "denied", "store": "allowed", "basis": "x"}}', '{"a": {"store": "allowed", "store": "denied", "basis": "x"}}',
])  # fmt: skip
def test_a_registry_that_says_two_things_is_refused(tmp_path, text):
    f = tmp_path / "licenses.json"
    f.write_text(text)
    with pytest.raises(ValueError, match="重复"):
        read_registry(f)


def test_a_registry_file_is_read_as_written(tmp_path):
    f = tmp_path / "licenses.json"
    f.write_text('{"a": {"store": "allowed", "basis": "x"}, "b": {}}')
    assert read_registry(f) == {"a": License(store="allowed", basis="x"), "b": License()}


def test_the_report_command_refuses_a_registry_that_says_two_things(tmp_path):
    write(tmp_path / "d", manifest(W, DOMAIN), W.extractor.features, W.universe, build(W.universe, W.open, manifest(W, DOMAIN).snapshot_id))
    f = tmp_path / "licenses.json"
    f.write_text('{"contract": {"local_use": "denied"}, "contract": {"local_use": "allowed", "basis": "x"}}')
    with pytest.raises(ValueError, match="重复"):
        main(["report", str(tmp_path / "d"), "--licenses", str(f)])


# ---- 拒绝或出错之后的清理 ----


def sizes(folder):
    return {f: f.stat().st_size for f in folder.rglob("*") if f.is_file()}


@pytest.fixture
def halfway(tmp_path, monkeypatch):
    """写到第四个切片时撤回，此时各表都有没写下的行。返回 (写出, 撤回时各文件的大小, 撤回时积着的行数)。"""
    monkeypatch.setattr("kqr.data.store.BATCH", 4)
    m, features, rows, made = real()
    now, seen, held = registry(), {}, []
    parts, plain = [], store._Parts.__init__
    monkeypatch.setattr(store._Parts, "__init__", lambda self, *a: (plain(self, *a), parts.append(self))[0])
    days = sorted({r.sample.decision_time_ns for r in rows})
    span = next(n for n in range(3600 * 10**9, 40 * 86400 * 10**9, 3600 * 10**9) if len({t // n for t in days[:4]}) > 1 and days[2] // n == days[3] // n and len([t for t in days[:4] if t // n == days[3] // n]) < 4)

    def current():
        if len(held) == 0 and parts and sum(len(p._rows) for p in parts) and taken[-1] == 4:
            held.append([len(p._rows) for p in parts])
            seen.update(sizes(tmp_path))
            now.pop("forecast")
        return now

    taken = [0]

    def slices():
        for s in made:
            taken[0] += 1
            yield s

    return (lambda: write(tmp_path / "d", m, features, rows, slices(), licenses=current, partition_ns=span)), seen, held


def test_nothing_is_added_once_a_write_is_refused(tmp_path, monkeypatch, halfway):
    """撤回时还积着没写下的行：直接丢弃，不补写到暂存文件，连表尾也不写；然后删净。"""
    go, seen, held = halfway
    real_rmtree, found = shutil.rmtree, []
    monkeypatch.setattr(shutil, "rmtree", lambda p, *a, **kw: (found.append(sizes(tmp_path)), real_rmtree(p, *a, **kw))[1])
    with pytest.raises(PermissionError, match="forecast"):
        go()
    assert held and all(held[0]) and len(seen) > 2 and found == [seen] and nothing(tmp_path)


@pytest.mark.parametrize("broken", ["close", "write_table"])
def test_a_writer_that_cannot_be_closed_neither_hides_the_refusal_nor_stops_the_cleaning(tmp_path, monkeypatch, halfway, broken):
    def fail(self, *a, **kw):
        raise OSError("磁盘已满")

    go, _, held = halfway
    real_registry = store.keeping

    def keeping(*a):
        check = real_registry(*a)

        def then():
            try:
                check()
            except PermissionError:
                monkeypatch.setattr(pq.ParquetWriter, broken, fail)
                raise

        return then

    monkeypatch.setattr(store, "keeping", keeping)
    with pytest.raises(PermissionError, match="forecast"):
        go()
    assert held and nothing(tmp_path)


@pytest.mark.parametrize("when", ["write_table", "close"])
def test_a_disk_error_while_writing_is_reported_as_itself(tmp_path, monkeypatch, when):
    monkeypatch.setattr("kqr.data.store.BATCH", 2)
    m, features, rows, made = real()
    plain, count = getattr(pq.ParquetWriter, when), []

    def fail(self, *a, **kw):
        count.append(1)
        if len(count) > 1:
            raise OSError(f"第 {len(count)} 次出错")
        return plain(self, *a, **kw)

    monkeypatch.setattr(pq.ParquetWriter, when, fail)
    with pytest.raises(OSError, match="第 2 次出错"):
        write(tmp_path / "d", m, features, rows, made, licenses=registry)
    assert nothing(tmp_path)


def stuck(monkeypatch, name):
    """名为 name 的文件删不掉。"""
    plain = os.unlink

    def unlink(path, *a, **kw):
        if os.path.basename(path) == name:
            raise OSError("删不掉")
        return plain(path, *a, **kw)

    monkeypatch.setattr(os, "unlink", unlink)


def test_what_cannot_be_deleted_is_named_and_the_rest_is_deleted(tmp_path, monkeypatch, caplog):
    """清理本身失败：首因不变，残留的路径写在异常与日志里；别处已写成的同一目录不受影响。"""
    m, features, rows, made = real()
    now = registry()

    def slices():
        yield from made
        write(tmp_path / "d", m, features, rows, iter(made), licenses=registry)
        now.pop("forecast")
        (next(tmp_path.glob(".d.*.tmp")) / "stuck").write_text("x")
        stuck(monkeypatch, "stuck")

    with pytest.raises(PermissionError, match="forecast") as e:
        write(tmp_path / "d", m, features, rows, slices(), licenses=lambda: now)
    monkeypatch.undo()
    (left,) = [p for p in tmp_path.iterdir() if p.name != "d"]
    assert [p.name for p in left.rglob("*")] == ["stuck"]
    assert any(str(left) in n and "删不掉" in n for n in e.value.__notes__) and str(left) in caplog.text
    assert len(list(Dataset(tmp_path / "d", licenses=registry).slices())) == len(made)


@pytest.mark.parametrize("kind", ["labels", "predictions"])
def test_leftovers_of_labels_and_predictions_are_named_too(tmp_path, monkeypatch, caplog, kind):
    m, features, rows, made = real()
    write(tmp_path / "d", m, features, rows, made, licenses=registry)
    (tmp_path / "out").mkdir()

    def now():
        """写下暂存之后才撤回。"""
        found = list((tmp_path / "out").rglob("*.parquet*"))
        for f in found:
            stuck(monkeypatch, f.name)
        return {} if found else registry()

    with pytest.raises(PermissionError) as e:
        if kind == "labels":
            write_labels(tmp_path / "out/l", LABELS, sources=("settlement",), licenses=lambda: registry("settlement") if now() else {})
        else:
            write_predictions(tmp_path / "out/p.parquet", Dataset(tmp_path / "d", licenses=now), [])
    monkeypatch.undo()
    assert list((tmp_path / "out").iterdir()) and any("删不掉" in n for n in e.value.__notes__) and str(tmp_path / "out") in caplog.text


# ---- 撤回之后各用途的边界 ----


@pytest.mark.parametrize("gone, readable", [("store", {"local_use", "training"}), ("local_use", {"training"}), ("training", {"local_use"})])
def test_what_each_withdrawal_stops(tmp_path, gone, readable):
    """只撤一种用途：写出看本地使用与留存，读取切片、全集与标签只看打开时所写的用途。重新打开与已打开的结果相同，已写的文件不会被删。"""
    full = License(store="allowed", local_use="allowed", training="allowed", basis="测试")
    now = dict.fromkeys(registry(), full)
    m, features, rows, made = real()
    write(tmp_path / "d", m, features, rows, made, licenses=lambda: now)
    write_labels(tmp_path / "l", LABELS, sources=("contract",), licenses=lambda: now)
    files, asked = sizes(tmp_path), ([rows[0].sample.sample_id], 10**19)
    vaults = {u: Vault(tmp_path / "l", rows, use=u, licenses=lambda: now) for u in ("local_use", "training")}
    assert all(v.labels(*asked)[asked[0][0]] for v in vaults.values())
    opened = {u: Dataset(tmp_path / "d", use=u, licenses=lambda: now) for u in ("local_use", "training")}
    held = next(opened["local_use"].slices())
    now.update(dict.fromkeys(now, replace(full, **{gone: "denied"})))
    for use, d in opened.items():
        for x in (d, Dataset(tmp_path / "d", use=use, licenses=lambda: now)):
            for read in (x.slices, lambda x=x: x.batches(4), x.universe):
                if use in readable:
                    assert list(read())
                else:
                    with pytest.raises(PermissionError, match=use):
                        next(read())
        for ask in (lambda use=use: vaults[use].labels(*asked), lambda use=use: Vault(tmp_path / "l", rows, use=use, licenses=lambda: now)):
            if use in readable:
                assert ask()
            else:
                with pytest.raises(PermissionError, match=use):
                    ask()
    assert held.values and sizes(tmp_path) == files
    writes = [lambda: write(tmp_path / "e", m, features, rows, made, licenses=lambda: now), lambda: write_labels(tmp_path / "k", LABELS, sources=("contract",), licenses=lambda: now), lambda: write_predictions(tmp_path / "p.parquet", opened["training"], [])]
    for w in writes:
        if gone == "training" and w is not writes[2]:
            assert w()
        else:
            with pytest.raises(PermissionError):
                w()


# ---- 样本全集的来源 ----


def only_universe(expected="schedule", *, used=(), listed=True, **coverage):
    """零入选：没有一列、没有条款用到 schedule，只有全集可能用到它。"""
    m, features, rows, _ = real()
    rows = [replace(r, excluded="closed", excluded_known_at_ns=r.sample.decision_time_ns, expected_sources=(*r.expected_sources, expected)) for r in rows]
    extra = (Source(expected, License(), Coverage(**coverage)),) if listed else ()
    return replace(m, sources=(*m.sources, *extra), universe_sources=(*m.universe_sources, *used)), features, rows, []


def test_a_source_only_the_universe_came_from_needs_permission(tmp_path):
    """赛程之类只用来列样本的来源，写明用过就须有许可，即使清单称它没有采到。"""
    for coverage in ({}, {"collected": True}, {"collected": False}):
        with pytest.raises(PermissionError, match="schedule"):
            write(tmp_path / "d", *only_universe(used=("schedule",), **coverage), licenses=registry)
    assert nothing(tmp_path)
    made = write(tmp_path / "d", *only_universe(used=("schedule",)), licenses=lambda: registry() | {"schedule": KEEP})
    assert made["slices"] == 0 < made["samples"]
    with pytest.raises(PermissionError, match="schedule"):
        write_predictions(tmp_path / "p.parquet", Dataset(tmp_path / "d", licenses=registry), [])


def test_a_source_expected_but_never_received_needs_none(tmp_path):
    """只是预期、清单写明没有采到、也没有用过的，不要求许可；没写明没有采到的按用过处理。"""
    assert write(tmp_path / "d", *only_universe(collected=False), licenses=registry)["samples"]
    assert write_predictions(tmp_path / "p.parquet", Dataset(tmp_path / "d", licenses=registry), []) == 0
    for coverage in ({}, {"collected": True}, {"collected": False, "records": 3}):
        with pytest.raises(PermissionError, match="schedule"):
            write(tmp_path / "e", *only_universe(**coverage), licenses=registry)


def test_a_source_the_manifest_leaves_out_is_refused_whoever_mentions_it(tmp_path):
    """全集的预期来源、全集自报的来源、各列与条款所用的来源，有一个清单没有列出，就说不清用过没有。"""
    allowed = lambda: registry() | {"schedule": KEEP}  # noqa: E731
    for args in (only_universe(listed=False), only_universe(used=("schedule",), listed=False)):
        with pytest.raises(ValueError, match="没有列出.*schedule"):
            write(tmp_path / "d", *args, licenses=allowed)
    for gone in ("forecast", "contract"):
        m, features, rows, made = real(tuple(s for s in manifest(W, DOMAIN).sources if s.name != gone))
        with pytest.raises(ValueError, match=f"没有列出.*{gone}"):
            write(tmp_path / "d", m, features, rows, made, licenses=registry)
    m, features, rows, made = real()
    with pytest.raises(ValueError, match="universe_sources"):
        write(tmp_path / "d", replace(m, universe_sources=()), features, rows, made, licenses=registry)
    assert nothing(tmp_path)


# ---- 全集与标签的读取 ----


def test_nothing_is_readable_once_a_source_of_the_universe_is_withdrawn(tmp_path, monkeypatch):
    """只有全集用到的来源被撤回：列与条款都没有用到它，仍一列也不可读；途中撤回同样停下。"""
    monkeypatch.setattr("kqr.data.store.BATCH", 2)
    m, features, rows, made = real((*manifest(W, DOMAIN).sources, Source("schedule", KEEP, Coverage())))
    now = registry() | {"schedule": KEEP}
    write(tmp_path / "d", replace(m, universe_sources=("schedule",)), features, rows, made, licenses=lambda: now)
    d, one = Dataset(tmp_path / "d", licenses=lambda: now), made[0].sample.sample_id
    assert d.allowed() and d.get(one)
    under_way = [d.universe(), d.slices(), d.batches(2)]
    for x in under_way:
        next(x)
    for to in (License(local_use="denied"), License(), None):
        now = changed(now, "schedule", to)
        assert d.allowed() == frozenset()
        for ask in (lambda: next(d.universe()), lambda: next(d.slices(columns=())), lambda: next(d.batches(2, columns=["observed_high"])), lambda: d.get(one), lambda: d.get("没有这个样本"), lambda: write_predictions(tmp_path / "p.parquet", d, [])):
            with pytest.raises(PermissionError, match="schedule"):
                ask()
    for x in under_way:
        with pytest.raises(PermissionError, match="schedule"):
            list(x)


def labelled(tmp_path, now, **kw):
    if not (tmp_path / "l").exists():
        write_labels(tmp_path / "l", LABELS, TARGETS, sources=("settlement", "listing"), licenses=lambda: dict.fromkeys(("settlement", "listing"), KEEP))
    return Vault(tmp_path / "l", real()[2], licenses=lambda: now, **kw)


@pytest.mark.parametrize("name", ["settlement", "listing"])
def test_every_question_to_the_vault_is_refused_once_a_label_source_is_withdrawn(tmp_path, name):
    full = License(local_use="allowed", training="allowed", basis="测试")
    now = {"settlement": full, "listing": full}
    v, ids = labelled(tmp_path, now, use="training"), [r.sample.sample_id for r in real()[2] if r.selected]
    asks = [lambda: v.known_at(ids), lambda: v.labels(ids, 10**19), lambda: v.targets(ids, TARGETS[0].name, 10**19), lambda scorer=v.scorer(10**19): scorer(ids), lambda: v.settlements(ENV, [r.ticker for r in LABELS], 10**19)]
    assert {n for n in vars(Vault) if not n.startswith("_")} == {"known_at", "labels", "targets", "scorer", "settlements"}, "新增的取法也须核对许可，并加进这里"
    assert all(ask() for ask in asks)
    for to in (replace(full, training="denied"), replace(full, training="unknown"), None):
        now.pop(name, None) if to is None else now.update({name: to})
        for ask in asks:
            with pytest.raises(PermissionError, match=name):
                ask()
        with pytest.raises(PermissionError, match=name):
            labelled(tmp_path, now, use="training")
        if to:
            assert labelled(tmp_path, now).labels(ids, 10**19)  # 只按本次用途判断


def test_real_labels_cannot_be_opened_without_a_current_registry(tmp_path):
    labelled(tmp_path, dict.fromkeys(("settlement", "listing"), KEEP))
    with pytest.raises(ValueError, match="licenses"):
        Vault(tmp_path / "l", real()[2])
    with pytest.raises(TypeError, match="licenses"):
        Vault(tmp_path / "l", real()[2], licenses={})
    with pytest.raises(ValueError, match="用途"):
        labelled(tmp_path, {}, use="anything")


@pytest.mark.parametrize("name", ["labels.parquet", "targets.parquet", "manifest.json"])
def test_label_files_that_were_changed_are_refused(tmp_path, name):
    now = dict.fromkeys(("settlement", "listing"), KEEP)
    labelled(tmp_path, now)
    f = tmp_path / "l" / name
    whole = f.read_bytes()
    for bad in (whole[:60] + bytes([whole[60] ^ 1]) + whole[61:], None):
        f.write_bytes(bad) if bad else f.unlink()
        with pytest.raises(DatasetInvalid):
            labelled(tmp_path, now)
        f.write_bytes(whole)
    assert labelled(tmp_path, now)


def test_the_universe_is_not_read_before_its_sources_are_permitted(tmp_path, monkeypatch):
    """全集的四个来源逐一不准许：各种读法都在解析全集文件之前拒绝。只用于特征的来源不阻断读全集。"""
    m, features, rows, made = real()
    names = ("contract", "fixture", "listing", "extra")
    m = replace(m, sources=(*m.sources, *(Source(s, KEEP, Coverage()) for s in names[1:])), universe_sources=names)
    full = registry() | dict.fromkeys(names, KEEP)
    write(tmp_path / "d", m, features, rows, made, licenses=lambda: full)
    parsed = []
    monkeypatch.setattr("kqr.data.store.pq.read_table", lambda *a, real=pq.read_table, **kw: parsed.append(1) or real(*a, **kw))
    for name, to in product(names, (License(local_use="denied"), License(), None)):
        d = Dataset(tmp_path / "d", licenses=lambda name=name, to=to: changed(full, name, to))
        for ask in (lambda d=d: next(d.universe()), lambda d=d: next(d.slices()), lambda d=d: next(d.batches(2)), lambda d=d: d.get(made[0].sample.sample_id)):
            with pytest.raises(PermissionError, match=name):
                ask()
    assert not parsed
    only_features = sorted(set(features.sources) - set(names))
    assert only_features
    for name in only_features:
        d = Dataset(tmp_path / "d", licenses=lambda name=name: changed(full, name, None))
        assert len(list(d.universe())) == len(rows) and d.allowed() < Dataset(tmp_path / "d", licenses=lambda: full).allowed()


def test_a_refused_reader_cannot_tell_which_samples_exist(tmp_path, monkeypatch):
    """撤回后，条件命中与否、有无样本都一样拒绝；准许恢复后，没有命中的才给出空。"""
    monkeypatch.setattr("kqr.data.store.BATCH", 2)
    m, features, rows, made = real((*manifest(W, DOMAIN).sources, Source("schedule", KEEP, Coverage())))
    full = registry() | {"schedule": KEEP}
    m, now = replace(m, universe_sources=("schedule",)), full
    write(tmp_path / "d", m, features, rows, made, licenses=lambda: full)
    write(tmp_path / "empty", m, features, [], [], licenses=lambda: full)
    there, t = made[0].sample.entity, made[0].sample.decision_time_ns
    hits, misses = [{}, {"entities": [there]}], [{"entities": [("没有", "这个实体")]}, {"start_ns": t, "end_ns": t}, {"sample_ids": []}]
    opened, empty = Dataset(tmp_path / "d", licenses=lambda: now), Dataset(tmp_path / "empty", licenses=lambda: now)
    used = Dataset(tmp_path / "d", licenses=lambda: now)
    assert list(used.universe())  # 全集已在内存里

    def asks(d, kw):
        yield from (lambda f=f: list(f(**kw)) for f in (d.slices, lambda **k: d.batches(2, **k)))
        if "sample_ids" not in kw:
            yield lambda: list(d.universe(**kw))

    for to in (License(local_use="denied"), License(), None):
        now = changed(full, "schedule", to)
        for ask in [a for d in (opened, used) for kw in (*hits, *misses) for a in asks(d, kw)] + list(asks(empty, {})):
            with pytest.raises(PermissionError, match="schedule"):
                ask()
        for i in (made[0].sample.sample_id, "没有这个样本"):
            with pytest.raises(PermissionError, match="schedule"):
                used.get(i)
            with pytest.raises(PermissionError, match="schedule"):
                next(used.slices(sample_ids=[i]))
    now = full
    assert all(ask() for d in (opened, used) for kw in hits for ask in asks(d, kw))
    assert not any(ask() for d in (opened, used) for kw in misses for ask in asks(d, kw)) and not any(ask() for ask in asks(empty, {}))


@pytest.mark.parametrize("more", [False, True])
def test_withdrawal_at_the_end_of_a_segment_does_not_show_whether_more_follows(tmp_path, monkeypatch, more):
    """刚好取完一段时撤回：后面还有没有，都一样拒绝。"""
    m, features, rows, made = real()
    now = registry()
    write(tmp_path / "d", m, features, rows, made, licenses=registry)
    size = 2
    monkeypatch.setattr("kqr.data.store.BATCH", size)
    ids = [s.sample.sample_id for s in made][: size + more]
    times = sorted(r.sample.decision_time_ns for r in rows)
    end = times[size] if not more else None
    d = Dataset(tmp_path / "d", licenses=lambda: now)
    whole = len(list(d.universe(end_ns=end)))
    assert (whole > size) if more else (whole == size)
    for x, n in ((d.universe(end_ns=end), size), (d.slices(sample_ids=ids), size), (d.batches(size, sample_ids=ids), 1)):
        now = registry()
        for _ in range(n):
            next(x)
        now = {}
        with pytest.raises(PermissionError):
            next(x)


@pytest.mark.parametrize("to", [License(training="denied"), License(), None])
@pytest.mark.parametrize("name", ["a", "b"])
def test_uses_given_as_an_iterator_are_checked_every_time(name, to):
    full = dict.fromkeys("ab", License(training="allowed", basis="测试"))
    for uses in (("training",), iter(["training"])):
        now = changed(full, name, to)
        check = permission(iter([ENV]), iter("ab"), uses, lambda: now)
        for _ in range(3):
            with pytest.raises(PermissionError, match=name):
                check()
        now = full
        check()
        now = changed(full, name, to)
        with pytest.raises(PermissionError, match=name):
            check()
    for none in ((), iter(())):
        with pytest.raises(ValueError, match="用途"):
            permission([ENV], "ab", none, lambda: full)


def test_label_sources_given_as_an_iterator_are_all_recorded(tmp_path):
    now = dict.fromkeys(("settlement", "listing"), KEEP)
    write_labels(tmp_path / "l", iter(LABELS), iter(TARGETS), sources=iter(now), licenses=lambda: now)
    with pytest.raises(PermissionError, match="listing"):
        Vault(tmp_path / "l", real()[2], licenses=lambda: changed(now, "listing", None))
