"""测试辅助与生产的差别须另有真实检查（issue #145）：本机服务器不做名称反查，刷盘改用 fsync。"""

import contextlib
import http.client
import json
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from helpers import http_server

HERE = Path(__file__).parent


def get(port, path):
    with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=5)) as c:
        c.request("GET", path)
        r = c.getresponse()
        return r.status, r.read()


@pytest.fixture
def no_lookup(monkeypatch):
    """只在本用例内阻止反查：一旦调用就失败，不会真的去等。macOS 执行机上每个进程首次反查约等 35 秒。"""

    def blocked(*a):
        raise AssertionError("启动本机服务器时做了名称反查")

    monkeypatch.setattr(socket, "getfqdn", blocked)
    monkeypatch.setattr(socket, "gethostbyaddr", blocked)


def test_http_server_runs_without_name_lookup(no_lookup):
    with http_server(lambda path, params, n: (200 + n, {}, {"path": path, **params})) as (port, seen):
        assert port > 0
        assert get(port, "/trade-api/v2/a?x=1") == (201, b'{"path": "/a", "x": "1"}')
        assert get(port, "/b") == (202, b'{"path": "/b"}')
        assert [s[:3] for s in seen] == [("GET", "/trade-api/v2/a", {"x": "1"}), ("GET", "/b", {})]
    with pytest.raises(ConnectionRefusedError):
        get(port, "/c")


def test_http_server_still_answers_concurrently(no_lookup):
    both = threading.Barrier(2, timeout=5)  # 两个请求同时在处理才放行

    def respond(path, params, n):
        both.wait()
        return 200, {}, "{}"

    with http_server(respond) as (port, seen):
        got = []
        threads = [threading.Thread(target=lambda: got.append(get(port, "/x"))) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert got == [(200, b"{}")] * 2 and len(seen) == 2


def synced(root, mode):
    return subprocess.run([sys.executable, "-B", str(HERE / "sync_child.py"), str(root), mode], capture_output=True, text=True, timeout=30, env={**os.environ, "PYTHONPATH": str(HERE.parent / "src")})


MAC = sys.platform == "darwin"


@pytest.mark.parametrize(("mode", "flush"), [
    ("ok", [["full", "ok"]] if MAC else [["fsync", "ok"]]),
    ("unsupported", [["full", "ENOTSUP"], ["fsync", "ok"]] if MAC else [["fsync", "ok"]]),
    ("broken", [["full", "EIO"]] if MAC else [["fsync", "EIO"]]),
])  # fmt: skip
def test_production_really_syncs_with_the_native_setting(tmp_path, mode, flush):
    """G0-CI-161-01：全新进程按生产导入，真实落盘。macOS 须真的执行 F_FULLFSYNC，明确不支持才退回，EIO 直接报错、不再试 fsync。"""
    r = synced(tmp_path / "d", mode)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["flush"] == flush and out["flushed"] is (mode != "broken")
    if out["flushed"]:
        assert out["kept"] == ["x"] and len(out["all"]) > len(flush)  # 封段与目录项另有刷盘
        assert {tuple(c) for c in out["all"]} == {tuple(c) for c in flush}


def test_a_wrong_native_setting_is_noticed(tmp_path):
    """平台提供 F_FULLFSYNC 而生产取了 None 时，上面的检查必须失败。"""
    r = synced(tmp_path / "d", "misread")
    assert r.returncode == 1 and "AssertionError: 生产配置为 None" in r.stderr
