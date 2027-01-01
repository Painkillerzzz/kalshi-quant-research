"""临时排查用：记下本机 HTTP 服务各步耗时，只输出耗时与次数。测完即删。"""
import collections
import functools
import http.client
import http.server
import json
import os
import socket
import socketserver
import time

LOG = collections.defaultdict(list)


def wrap(owner, name, label):
    f = getattr(owner, name)

    @functools.wraps(f)
    def timed(*a, **k):
        t = time.monotonic()
        try:
            return f(*a, **k)
        finally:
            LOG[label].append(round((time.monotonic() - t) * 1000, 2))

    setattr(owner, name, timed)


wrap(socket, "gethostbyaddr", "反查 gethostbyaddr")
wrap(socket, "getfqdn", "getfqdn")
wrap(socketserver.TCPServer, "server_bind", "TCPServer.server_bind")
wrap(http.server.HTTPServer, "server_bind", "HTTPServer.server_bind")
wrap(socketserver.TCPServer, "__init__", "服务器初始化")
wrap(socketserver.BaseServer, "shutdown", "shutdown")
wrap(socketserver.TCPServer, "server_close", "server_close")
wrap(http.client.HTTPConnection, "connect", "客户端 connect")
wrap(http.client.HTTPConnection, "getresponse", "客户端 getresponse")


def report(title):
    print(f"[probe] {title}（毫秒）")
    for k, v in LOG.items():
        rest = v[1:]
        print(f"[probe]   {k}: 次数 {len(v)}，首次 {v[0]}，后续最大 {max(rest, default=None)}，合计 {round(sum(v), 1)}")
    print("[probe] json " + json.dumps({"title": title, **LOG}, ensure_ascii=False), flush=True)


def pytest_sessionfinish(session):
    report(os.environ.get("PROBE_TITLE", "pytest"))
