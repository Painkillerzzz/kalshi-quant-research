"""临时排查用：全新进程里依次起两个服务器，各发两次请求。参数 native 用原实现，skip 跳过反查。"""
import sys
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[2] / "tests")]
import kqr_probe  # noqa: E402

import helpers  # noqa: E402


class Skip(ThreadingHTTPServer):
    def server_bind(self):
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


if sys.argv[1] == "skip":
    helpers.ThreadingHTTPServer = Skip
import http.client  # noqa: E402

t0 = time.monotonic()
for _ in range(2):
    with helpers.http_server(lambda p, q, n: (200, {}, "{}")) as (port, seen):
        for _ in range(2):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
            c.request("GET", "/x")
            assert c.getresponse().read() == b"{}"
            c.close()
        assert len(seen) == 2
kqr_probe.report(f"全新进程 {sys.argv[1]}，总 {time.monotonic() - t0:.2f} 秒")
