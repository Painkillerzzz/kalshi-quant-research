"""本机模拟服务器不得触发名称反查：macOS 执行机上每个进程首次反查约等 35 秒（issue #145）。"""

import contextlib
import fcntl
import http.client
import socket
import threading

import pytest
from helpers import http_server

from kqr.core import durable


def get(port, path):
    with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=5)) as c:
        c.request("GET", path)
        r = c.getresponse()
        return r.status, r.read()


@pytest.fixture
def no_lookup(monkeypatch):
    """只在本用例内阻止反查：一旦调用就失败，不会真的去等。"""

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


def test_a_real_file_can_be_fully_synced(tmp_path, monkeypatch):
    """其余用例只用 fsync（见 conftest.py）；这里按生产设置真实刷盘一次，macOS 上即 F_FULLFSYNC。"""
    monkeypatch.setattr(durable, "_FULL", getattr(fcntl, "F_FULLFSYNC", None))
    with open(tmp_path / "f", "wb") as f:
        f.write(b"x")
        f.flush()
        durable.sync(f.fileno())
    assert (tmp_path / "f").read_bytes() == b"x"
