import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from kqr.ingest.segments import SegmentStore, StoreFailed

HERE = Path(__file__).parent


def open_store(root, **kw):
    return SegmentStore(root, environment="synthetic", **kw)


def raws(store):
    return [r["raw"] for r in store.records()]


def manifest(store):
    return store.db.execute("SELECT * FROM raw_segments ORDER BY sha256").fetchall()


def note(i):
    return {"kind": "note", "raw": f"r{i}", "received_at_ns": i}


POINTS = ["after_write", "before_fsync", "after_fsync", "after_seal", "after_manifest", "after_checkpoint"]


@pytest.mark.parametrize("point", POINTS)
def test_a2a_a2b_kill_at_each_point(tmp_path, point):
    env = {**os.environ, "PYTHONPATH": str(HERE.parent / "src")}
    p = subprocess.run([sys.executable, str(HERE / "crash_child.py"), str(tmp_path), point, "2"], env=env, capture_output=True, text=True)
    assert p.returncode == -signal.SIGKILL, p.stderr
    durable = max((int(x) for x in p.stdout.split()), default=-1)

    states = []
    for _ in range(3):  # 连续重启三次结果相同
        with open_store(tmp_path) as s:
            got = raws(s)
            assert got[: durable + 1] == [f"r{i}" for i in range(durable + 1)]
            assert got == [f"r{i}" for i in range(len(got))]  # 无重复、无空洞
            done = s.checkpoint("s")
            assert done is None or done < len(got)  # 检查点不早于数据
            states.append((manifest(s), s.db.execute("SELECT * FROM adoptions").fetchall()))
    assert states[0] == states[1] == states[2]
    assert not list((tmp_path / "open").iterdir())


def test_a2a_manifest_rebuilt_from_segments(tmp_path):
    with open_store(tmp_path) as s:
        for i in range(5):
            s.append(note(i))
            s.seal()
        before = manifest(s)
    for f in tmp_path.glob("manifest.sqlite3*"):
        f.unlink()
    with open_store(tmp_path) as s:
        assert manifest(s) == before and len(before) == 5
        assert s.append(note(5))["ingest_seq"] == 5


@pytest.mark.parametrize("tail", [b'{"kind":"note","raw":"r2","raw_', b"\x00" * 50 + b"\n", b'{"kind":"note","raw":"x","raw_sha256":"bad"}\n'])
def test_a2b_power_loss_tail_is_cut_and_original_kept(tmp_path, tail):
    """模拟断电：已 fsync 前缀之后是残缺或错误的字节。"""
    s = open_store(tmp_path)
    s.append(note(0))
    s.append(note(1))
    s.flush()
    path, durable = s._path, s._path.read_bytes()
    s._file.close()
    s.db.close()
    s._lock.close()
    path.write_bytes(durable + tail)
    with open_store(tmp_path) as s:
        assert raws(s) == ["r0", "r1"]
        assert s.db.execute("SELECT kept_bytes, dropped_bytes FROM adoptions").fetchall() == [(len(durable), len(tail))]
    assert (tmp_path / "adopted" / path.name).read_bytes() == durable + tail


def test_flush_syncs_before_returning(tmp_path, monkeypatch):
    s, synced = open_store(tmp_path), []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(os.fstat(fd).st_size), real(fd)))
    s.append(note(0))
    s.flush()
    assert synced[-1] == s._path.stat().st_size > 0
    s.close()


def test_write_failure_stops_capture(tmp_path, monkeypatch):
    s = open_store(tmp_path)
    s.append(note(0))

    def full(fd):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", full)
    with pytest.raises(StoreFailed):
        s.flush()
    monkeypatch.undo()
    with pytest.raises(StoreFailed):
        s.append(note(1))
    s.close()


def test_second_writer_and_mixed_environment_refused(tmp_path):
    with open_store(tmp_path) as s:
        s.append(note(0))
        with pytest.raises(StoreFailed):
            open_store(tmp_path)
    with pytest.raises(StoreFailed):
        SegmentStore(tmp_path, environment="prod")
    with pytest.raises(ValueError):
        SegmentStore(tmp_path / "x", environment="")


def test_tampered_or_missing_segment_detected(tmp_path):
    with open_store(tmp_path) as s:
        s.append(note(0))
        name = s.seal()
        p = tmp_path / "sealed" / f"{name}.jsonl"
        p.chmod(0o644)
        p.write_text(p.read_text().replace("r0", "r9"))
        with pytest.raises(StoreFailed):
            list(s.records())
    p.unlink()
    with pytest.raises(StoreFailed):
        open_store(tmp_path)


def test_header_carries_identity(tmp_path):
    with open_store(tmp_path, config={"a": 1}) as s:
        s.append(note(0))
        s.seal()
        h = json.loads(s.db.execute("SELECT header FROM raw_segments").fetchone()[0])
        assert h["config"] == {"a": 1} and h["recorder_instance_id"] == s.recorder_instance_id
