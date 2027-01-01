"""三个数据域 × 表格与深度两条路径，全部为合成数据。另有断网子进程，证明不需要密钥、大模型 SDK 与外网。"""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from learn_samples import HAVE, needs

pytestmark = needs("numpy")
if HAVE["numpy"]:
    import numpy as np

    from kqr.learn.artifact import Artifact
    from kqr.learn.demo import DOMAINS, Memory, build, predict, predictor, request, splits, train

PATHS = ["table", pytest.param("deep", marks=needs("torch"))]
SRC = str(Path(__file__).resolve().parents[1] / "src")


@pytest.fixture(scope="module")
def worlds():
    return {name: build(name, seed=0) for name in DOMAINS}


@pytest.mark.parametrize("name", ["btc15m", "weather_high", "nba_game"])
def test_world_has_groups_gaps_and_all_columns(worlds, name):
    w = worlds[name]
    rows = list(w.access.slices())
    assert len({s.group_id for s in rows}) < len(rows) or name == "nba_game"
    assert {r for s in rows for q in s.sequences for t in q.steps for r in t.reasons} - {None} and any(v.value is None for s in rows for v in s.values)
    assert any(len({len(s.sequences[k].steps) for s in rows}) > 1 for k in range(len(rows[0].sequences)))
    fold = splits(w)[0]
    groups = [{w.group(i) for i in part} for part in (fold.train, fold.validation, fold.test)]
    assert all(groups) and not groups[0] & groups[1] and not groups[0] & groups[2] and not groups[1] & groups[2]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("name", ["btc15m", "weather_high", "nba_game"])
def test_train_save_reload_and_predict_one_at_a_time(worlds, name, path, tmp_path):
    w, fold = worlds[name], splits(worlds[name])[0]
    a = train(w, fold, path, seed=3)
    assert a.version == train(w, fold, path, seed=3).version  # 同样输入重跑得到同一模型
    a.save(tmp_path / "m")
    b = Artifact.load(tmp_path / "m")
    rows = [w.access.get(i) for i in sorted(fold.test)]
    bulk = predict(a, rows)
    assert (predict(b, rows) == bulk).all()
    assert np.allclose(np.concatenate([predict(b, [r]) for r in rows[:5]]), bulk[:5], atol=1e-6)
    given = predictor(w, b)(rows, mode="out_of_fold")
    assert len(given) == len(rows) and {p.card.model_version for _, p in given} == {a.version}
    for s, (r, p) in zip(rows, given, strict=True):
        r.check(s, w.universe[s.sample.sample_id], request(w, s), w.access.features)
        p.check(request(w, s))


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("name", ["btc15m", "weather_high", "nba_game"])
def test_later_labels_and_samples_do_not_reach_the_model(worlds, name, path):
    w, fold = worlds[name], splits(worlds[name])[0]
    later = {i for i in w.labels if i not in fold.train}
    flipped = {i: len(w.states) - 1 - v if i in later else v for i, v in w.labels.items()}

    def wild(s):
        big = tuple(replace(v, value=10**9) if type(v.value) is int else v for v in s.values)
        return replace(s, values=big) if s.sample.sample_id in later else s

    other = replace(w, labels=flipped, access=Memory(w.access.features, tuple(wild(s) for s in w.access.rows)))
    assert train(other, fold, path, seed=3).version == train(w, fold, path, seed=3).version


@pytest.mark.parametrize("path", PATHS)
def test_a_revision_elsewhere_does_not_change_a_retrained_model(worlds, path):
    """另一份快照修订了同一批训练样本，用原快照重训的结果不变，用修订后的则是另一个模型。"""
    w, fold = worlds["btc15m"], splits(worlds["btc15m"])[0]
    before = train(w, fold, path, seed=3).version
    b = replace(w, access=Memory(w.access.features, tuple(replace(s, snapshot_id="revised", values=tuple(replace(v, value=v.value + 1) if type(v.value) is int else v for v in s.values)) for s in w.access.rows), "revised"))
    other = train(b, fold, path, seed=3)
    assert other.snapshot_id == "revised" and {p["snapshot_id"] for p in other.preps.values()} == {"revised"}
    assert train(w, fold, path, seed=3).version == before != other.version


@needs("torch")
def test_deep_training_moves_the_weights(worlds):
    w = worlds["btc15m"]
    fold = splits(w)[0]
    a, b = (train(w, fold, "deep", seed=3, epochs=e) for e in (0, 1))
    assert any((a.arrays[k] != b.arrays[k]).any() for k in a.arrays)


@pytest.mark.parametrize("path", PATHS)
def test_command_runs_without_network_keys_or_llm_sdk(path, tmp_path):
    env = {"PYTHONPATH": SRC, "PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    r = subprocess.run([sys.executable, "-m", "kqr.learn", "--domain", "weather_high", "--path", path, "--out", str(tmp_path / "out")], capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr
    report = json.loads((tmp_path / "out/report.json").read_text())
    assert report["environment"] == "synthetic" and report["network_attempts"] == 0 and report["llm_sdk_loaded"] == []
    assert report["samples"]["predicted"] == len((tmp_path / "out/predictions.jsonl").read_text().splitlines()) > 0
    again = subprocess.run([sys.executable, "-m", "kqr.learn", "--domain", "weather_high", "--path", path, "--out", str(tmp_path / "out")], capture_output=True, text=True, env=env, timeout=300)
    assert again.returncode == 2 and "已存在" in again.stderr


def test_network_guard_blocks_internet_sockets():
    code = "from kqr.learn.offline import forbid_network\nn = forbid_network()\nimport socket\ntry:\n    socket.create_connection(('127.0.0.1', 9), 1)\nexcept PermissionError:\n    print('blocked', n())"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={"PYTHONPATH": SRC})
    assert r.stdout.startswith("blocked") and int(r.stdout.split()[1]) >= 1
