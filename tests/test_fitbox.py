"""拟合进程读不到标签库、登记库与其他轮；隔离没有生效就不运行。"""

import os
import socket
from pathlib import Path

import pytest
from test_devset import frozen, reg, run  # noqa: F401

from kqr.research import fitbox
from kqr.research.devset import archive, handout
from kqr.research.fitbox import NotIsolated, isolated
from kqr.research.registry import Registry

TESTS = Path(__file__).resolve().parent


def box(entry, *forbidden):
    return isolated(f"fitters_synthetic:{entry}", forbidden=forbidden, code=[TESTS], timeout_s=120)


@pytest.fixture
def kept(tmp_path):
    """评分端自留的内容：标签库、全量归档。"""
    p = tmp_path / "scorer"
    p.mkdir()
    (p / "labels.txt").write_text("答案")
    return p


def test_the_report_is_the_same_as_running_in_process(reg, kept, tmp_path):  # noqa: F811
    dev = frozen(reg)
    inside = run(reg, dev, box("good", kept))
    with Registry(tmp_path / "b.sqlite", sealed=tmp_path / "sb") as other:
        again = run(other, frozen(other))
    assert inside["models"] == again["models"] and inside["differences"] == again["differences"]


def test_labels_registry_and_other_folds_cannot_be_read(reg, kept, tmp_path):  # noqa: F811
    dev = frozen(reg)
    archive(dev, kept / "devset", code_commit="c" * 40)
    handout(dev, 1, tmp_path / "fold-1", code_commit="c" * 40)
    wanted = [kept, kept / "labels.txt", kept / "devset/labels-train.jsonl", tmp_path / "r.sqlite", tmp_path / "fold-1/train.jsonl", Path(f"/proc/{os.getpid()}/environ")]
    launch = box("peek", kept, tmp_path / "r.sqlite", tmp_path / "fold-1")
    launch(dev.job(0, "test", params={"paths": "|".join(str(p) for p in wanted if p.exists())}, seed=1))


def test_files_outside_the_work_directory_cannot_be_changed(reg, kept):  # noqa: F811
    target = kept / "labels.txt"
    box("scribble", kept)(frozen(reg).job(0, "test", params={"target": str(target)}, seed=1))
    assert target.read_text() == "答案"


def test_no_connection_can_be_opened(reg, kept):  # noqa: F811
    with socket.create_server(("127.0.0.1", 0)) as s:
        box("dial", kept)(frozen(reg).job(0, "test", params={"port": str(s.getsockname()[1])}, seed=1))


def test_the_environment_is_not_passed_on(reg, kept, monkeypatch):  # noqa: F811
    monkeypatch.setenv("KQR_SECRET", "x")
    box("leak_environment", kept)(frozen(reg).job(0, "test", params={}, seed=1))


def test_a_forbidden_path_inside_a_readable_directory_is_refused_before_running(tmp_path):
    (tmp_path / "labels").mkdir()
    with pytest.raises(NotIsolated, match="可读的目录之内"):
        isolated("x:y", forbidden=[tmp_path / "labels"], code=[tmp_path])
    with pytest.raises(NotIsolated, match="不得读取的目录"):
        isolated("x:y", forbidden=[tmp_path], code=[tmp_path / "labels"])
    with pytest.raises(ValueError):
        isolated("x:y", forbidden=[])


@pytest.mark.parametrize(("find", "put"), [('{"linux": _landlock, "darwin": _seatbelt}[sys.platform]', "(lambda *_: None)"), ('"darwin": _seatbelt}[sys.platform]', '"darwin": _seatbelt}["other"]')], ids=["没有生效", "平台不支持"])
def test_nothing_runs_when_the_isolation_does_not_hold(reg, kept, tmp_path, monkeypatch, find, put):  # noqa: F811
    """收紧权限这一步落空，或平台没有沙箱：试读能发现，接入方的代码不会被导入，运行记为失败。"""
    edited = f"import sys; sys.path[:0] = sys.argv[1:]; import kqr.research.fitbox as f, pathlib; s = pathlib.Path(f.__file__).read_text(encoding='utf-8'); a = {find!r}; assert a in s; exec(compile(s.replace(a, {put!r}), 'f', 'exec'), f.__dict__); f._child()"
    monkeypatch.setattr(fitbox, "START", edited)
    with pytest.raises(NotIsolated):
        run(reg, frozen(reg), box("crash", kept))


@pytest.mark.parametrize(("entry", "match"), [("crash", "退出码 3"), ("forged", "漏答"), ("missing", "missing")])
def test_a_failed_fit_is_a_recorded_failure(reg, kept, entry, match):  # noqa: F811
    dev = frozen(reg)
    with pytest.raises((RuntimeError, ValueError), match=match):
        run(reg, dev, box(entry, kept))
    assert [x["status"] for x in reg.dev_runs(dev.experiment.experiment_id)] == ["failed"]
