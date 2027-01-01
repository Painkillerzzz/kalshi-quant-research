"""写盘前的留存许可：数据集、标签与预测三处写入同一规则，任一来源不准许就不留文件。只用合成数据，以改写环境名代表真实环境。"""

from dataclasses import replace

import pytest

from kqr.data import store
from kqr.data.__main__ import main
from kqr.data.manifest import Coverage, License, Source, read_registry
from kqr.data.store import Dataset, write, write_predictions
from kqr.data.synthetic import manifest, world
from kqr.data.vault import write_labels
from kqr.data.view import build

DOMAIN, ENV = "weather_high", "prod"
KEEP = License(store="allowed", local_use="allowed", basis="测试")
W = world(DOMAIN)
LABELS = [replace(r, environment=ENV) for r in W.labels]
TARGETS = [replace(r, environment=ENV) for r in W.targets]
REFUSED = [License(local_use="allowed", basis="测试"), License(store="allowed", basis="测试"), replace(KEEP, store="denied"), License(), None]  # 只准本地使用、只准留存、禁止、未知、没有登记


def real(sources=None):
    """同一份内容，环境改为非合成。"""
    m = replace(manifest(W, DOMAIN), environment=ENV)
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


def test_a_source_listed_but_used_by_no_column_counts_and_so_does_one_used_but_not_listed(tmp_path):
    """样本全集也出自各来源，所以清单列出的都要核对；清单漏列的由各列与条款的声明补上。"""
    listed = manifest(W, DOMAIN).sources
    m, features, rows, made = real((*listed, Source("roster", KEEP, Coverage())))
    with pytest.raises(PermissionError, match="roster"):
        write(tmp_path / "d", m, features, rows, made, licenses=registry)
    for gone in ("forecast", "contract"):
        m = real(tuple(s for s in listed if s.name != gone))[0]
        with pytest.raises(PermissionError, match=gone):
            write(tmp_path / "d", m, features, rows, made, licenses=lambda: changed(registry(), gone, None))  # noqa: B023
    assert nothing(tmp_path)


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
