"""启动时的清理只碰本系统自己留下的临时文件（G1-47-R 的同类问题）。"""

import os
import uuid

import pytest

from kqr.ingest.segments import SegmentStore, StoreFailed, clear_leftovers


def strangers(directory, outside, suffix):
    """认不出的文件：各放一个，返回 {路径: 内容}。"""
    outside.mkdir()
    outside.joinpath("kept").write_bytes(b"outside")
    fresh = lambda: directory / f"{uuid.uuid4()}{suffix}"  # noqa: E731
    made = [directory / f"notes{suffix}", directory / f"{uuid.uuid1()}{suffix}", directory / f"{str(uuid.uuid4()).upper()}{suffix}", directory / f"{uuid.uuid4()}-1{suffix}"]
    for p in (*made, wide := fresh()):
        p.write_bytes(b"mine")
        p.chmod(0o600)
    wide.chmod(0o644)
    (soft := fresh()).symlink_to(outside / "kept")
    os.link(outside / "kept", hard := fresh())
    (folder := fresh()).mkdir()
    return {p: None if p.is_dir() else p.read_bytes() for p in (*made, wide, soft, hard, folder)}


def intact(kept):
    return all(os.path.lexists(p) and (body is None or p.read_bytes() == body) for p, body in kept.items())


@pytest.mark.parametrize("suffix", [".tmp", ".packing"])
def test_only_recognised_leftovers_are_removed(tmp_path, suffix):
    (d := tmp_path / "d").mkdir()
    kept = strangers(d, tmp_path / "outside", suffix)
    for mode in (0o600, 0o400):
        (p := d / f"{uuid.uuid4()}{suffix}").write_bytes(b"half")
        p.chmod(mode)
    for _ in range(2):
        clear_leftovers(d, suffix)
        assert intact(kept) and set(d.iterdir()) == set(kept)
    assert (tmp_path / "outside" / "kept").read_bytes() == b"outside"


def test_store_leaves_unknown_files_and_waits_for_the_lock(tmp_path):
    root = tmp_path / "d"
    with SegmentStore(root, environment="synthetic"):
        notes, dead = root / "sealed" / "notes.tmp", root / "blobs" / f"{uuid.uuid4()}.tmp"
        for p in (notes, dead):
            p.write_bytes(b"x")
            p.chmod(0o600)
        with pytest.raises(StoreFailed, match="另一个写进程"):
            SegmentStore(root, environment="synthetic")
        assert notes.exists() and dead.exists()
    SegmentStore(root, environment="synthetic").close()
    assert notes.read_bytes() == b"x" and not dead.exists()
