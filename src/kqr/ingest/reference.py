"""参考数据留存：费率公告、系列页、事件页与合约条款原文。只发 GET，不需要密钥。

事件费率接口只列尚未生效的变更，错过即无法回补，因此须长期运行。须使用独立的数据目录：一个目录只允许一个写进程。

    PYTHONPATH=src python -m kqr.ingest.reference --environment prod --data-dir <目录> --series <系列> [--series …]
"""

import argparse
import http.client
import re
import signal
import ssl
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from kqr.core.canonical import loads
from kqr.ingest.rest import Endpoint, PaginationError, ReadClient, RequestFailed, RequestRefused, paginate
from kqr.ingest.segments import SegmentStore, StoreFailed

NS = 10**9
TERMS_HOST = "assets.kalshi.com"
PDF_TAIL = re.compile(rb"startxref\s+(\d{1,10})\s+%%EOF\s*\Z")
PDF_TABLE = re.compile(rb"xref\s+((?:\d+ \d+\s*[\r\n]+(?:\d{10} \d{5} [nf](?: [\r\n]|\r\n))*)+)trailer\s*<<(.*?)>>\s*startxref\b", re.S)
PDF_SECTION = re.compile(rb"(\d+) (\d+)\s*[\r\n]+((?:\d{10} \d{5} [nf](?: [\r\n]|\r\n))*)")
PDF_TOKEN = re.compile(rb"\s+|%[^\r\n]*|<<|>>|<[0-9A-Fa-f\s]*>|[\[\]]|/[^\s<>\[\]()/%{}]*|[^\s<>\[\]()/%{}]+", re.S)
PDF_ATOM = re.compile(rb"/.*|<.*>|[+-]?(?:\d+\.?\d*|\.\d+)|true|false|null|R", re.S)
PDF_LENGTH = re.compile(rb"/Length\s+(\d{1,10})(?:\s+(\d+)\s+R\b)?")
TERMS_URL = re.compile(rf"https://{re.escape(TERMS_HOST)}((?:/[A-Za-z0-9_-][A-Za-z0-9_.-]*)+)")


def _string(data: bytes, at: int) -> int | None:
    """圆括号字符串的结束位置。括号可嵌套，反斜杠转义下一字节。"""
    depth = 0
    for m in re.compile(rb"\\.|[()]", re.S).finditer(data, at):
        depth += {b"(": 1, b")": -1}.get(m[0], 0)
        if not depth:
            return m.end()
    return None


def _object(data: bytes, at: int, used: dict[int, tuple[int, int] | None]) -> bytes | None:
    """从对象头之后读一个完整对象，返回流之前的部分。语法不合、缺主体、流长不符或没有结束符时返回空。"""
    start, open_, whole = at, [], False
    while at < len(data):
        if data[at : at + 1] == b"(":
            word, begin, at = b"()", at, _string(data, at)
            if at is None:
                return None
        elif m := PDF_TOKEN.match(data, at):
            word, begin, at = m[0], at, m.end()
        else:
            return None
        if word.isspace() or word.startswith(b"%"):
            continue
        if whole:  # 主体只能是一个值，其后只能是结束符或流
            head = data[start:begin]
            return head if word == b"endobj" or word == b"stream" and _stream_ends(data, at, head, used) else None
        if word in (b"<<", b"["):
            open_.append(word)
        elif word in (b">>", b"]"):
            if not open_ or open_.pop() != {b">>": b"<<", b"]": b"["}[word]:
                return None
        elif word != b"()" and not PDF_ATOM.fullmatch(word):
            return None
        whole = not open_
    return None


def _stream_ends(data: bytes, at: int, head: bytes, used: dict[int, tuple[int, int] | None]) -> bool:
    length, line = PDF_LENGTH.search(head), re.compile(rb"\r?\n").match(data, at)
    if not length or not line:
        return False
    size = int(length[1])
    if length[2]:
        place = used.get(size)
        far = place and re.compile(rb"%d\s+%d\s+obj\s+(\d{1,10})\s+endobj\b" % (size, int(length[2]))).match(data, place[0])
        if not far:
            return False
        size = int(far[1])
    return bool(re.compile(rb"\s*endstream\s+endobj\b").match(data, line.end() + size))


def pdf_problem(data: bytes) -> str | None:
    """核对首、尾、交叉引用表，以及表中每个对象都在所指位置且完整。只证明结构完整，内容仍须人工核定。

    只认传统的交叉引用表。交叉引用流无法在此验证，一律按有问题处理。
    """
    if not data.startswith(b"%PDF-"):
        return "不是 PDF"
    tail = PDF_TAIL.search(data, max(0, len(data) - 1024))
    if not tail:
        return "缺少完整尾部"
    at, limit, used, root, first = int(tail[1]), tail.start(), {}, None, True
    while at is not None:
        table = PDF_TABLE.match(data, at) if at < limit else None
        if not table:
            return "没有可验证的交叉引用表"
        for start, count, rows in PDF_SECTION.findall(table[1]):
            if len(rows) != 20 * int(count):
                return "交叉引用表条目数不符"
            for k in range(int(count)):
                row = rows[20 * k : 20 * k + 20]
                used.setdefault(int(start) + k, (int(row[:10]), int(row[11:16])) if row[17:18] == b"n" else None)
        if first:
            found = re.search(rb"/Root\s+(\d+)\s+(\d+)\s+R\b", table[2])
            root, first = found and (int(found[1]), int(found[2])), False
        previous = re.search(rb"/Prev\s+(\d{1,10})\b", table[2])
        at, limit = int(previous[1]) if previous else None, at  # 只能指向更早的位置，不会成环
    heads = {}
    for number, place in used.items():
        if not place:
            continue
        found = re.compile(rb"%d\s+%d\s+obj\b" % (number, place[1])).match(data, place[0])
        if not found:
            return "交叉引用表所指位置没有对应对象"
        heads[number, place[1]] = _object(data, found.end(), used)
        if heads[number, place[1]] is None:
            return "有对象不完整，或无法验证"
    if not re.search(rb"/Type\s*/Catalog\b", heads.get(root, b"")):
        return "没有根对象"
    return None


@dataclass(frozen=True)
class TermsClient:
    """只取条款 PDF。主机写在代码里，不跟随重定向。problem 不为空的正文不得当作条款。"""

    loopback_port: int | None = None
    max_bytes: int = 16 * 2**20
    timeout_s: float = 30.0
    clock: Callable[[], int] = field(default=time.time_ns, repr=False)

    def fetch(self, url: str) -> dict:
        m = TERMS_URL.fullmatch(url) if isinstance(url, str) else None
        if not m:
            raise RequestRefused("条款地址不在白名单")
        if self.loopback_port is None:
            conn = http.client.HTTPSConnection(TERMS_HOST, timeout=self.timeout_s, context=ssl.create_default_context())
        else:
            conn = http.client.HTTPConnection("127.0.0.1", self.loopback_port, timeout=self.timeout_s)
        try:
            conn.request("GET", m[1])
            r = conn.getresponse()
            if 300 <= r.status < 400:
                raise RequestRefused(f"条款返回 {r.status}，不跟随重定向")
            if r.status != 200:
                raise RequestFailed(f"条款返回 {r.status}", r.status)
            data = r.read(self.max_bytes + 1)
            if len(data) > self.max_bytes:
                raise RequestFailed("条款超过大小上限")
            problem = "长度与声明不符" if r.getheader("Content-Length") not in (None, str(len(data))) else pdf_problem(data)
            return {"data": data, "problem": problem, "received_at_ns": self.clock(), "object_version": r.getheader("x-amz-version-id"), "etag": r.getheader("ETag"), "last_modified": r.getheader("Last-Modified")}
        except (OSError, http.client.HTTPException) as e:
            raise RequestFailed(f"条款连接失败: {type(e).__name__}") from None
        finally:
            conn.close()


def capture_reference(store: SegmentStore, client: ReadClient, terms: TermsClient, series: list[str]) -> list[str]:
    """留存一轮，返回失败的项目。单项失败留痕后继续；写盘失败向外抛出，停止采集。"""
    if client.endpoint.environment != store.environment or (terms.loopback_port is None) != (store.environment != "synthetic"):
        raise ValueError("客户端与存储的环境不一致")
    failed, urls = [], {}

    def save(r) -> None:
        store.append({"kind": "rest_page", "source": "kalshi_rest", "path": r.path, "params": r.params, "received_at_ns": r.received_at_ns, "raw": r.text})

    def attempt(job: str, action: Callable[[], None]) -> None:
        try:
            action()
        except (RequestFailed, RequestRefused, PaginationError, ValueError) as e:
            failed.append(job)
            store.append({"kind": "schedule_event", "source": "reference", "job": f"reference:{job}", "event": "failed", "reason": str(e), "received_at_ns": client.clock()})

    def walk(path: str, params: dict, items: str, key: str) -> None:
        for page in paginate(client, path, params, items=items, key=key):
            save(page.response)

    def series_page(name: str) -> None:
        r = client.get(f"/series/{name}")
        save(r)
        body = loads(r.text)
        row = body.get("series") if isinstance(body, dict) else None
        if not isinstance(row, dict) or row.get("ticker") != name:
            raise ValueError("系列页与所请求的系列不符")
        url = row.get("contract_terms_url")
        urls.setdefault(url if isinstance(url, str) else repr(url))  # 地址是否合法由条款客户端判定

    def document(url: str) -> None:
        got = terms.fetch(url)
        data, problem = got.pop("data"), got.pop("problem")
        row = {"source": "kalshi_terms", "url": url, "blob_sha256": store.put_blob(data), "size_bytes": len(data), **got}
        if problem:  # 原文照留备查，但换一个种类，使读取条款的一方无从误用
            store.append({"kind": "contract_terms_rejected", "reason": problem, **row})
            raise RequestFailed(f"条款不可用: {problem}")
        store.append({"kind": "contract_terms", "checked": "structure", **row})  # 内容是否为所需规则，由映射审批按摘要核定

    attempt("series_fee_changes", lambda: save(client.get("/series/fee_changes", {"show_historical": "true"})))
    attempt("event_fee_changes", lambda: walk("/events/fee_changes", {"limit": 200}, "event_fee_changes", "id"))
    for name in series:
        attempt(f"series:{name}", lambda name=name: series_page(name))
        # 已生效的事件覆盖只出现在事件页。只取尚未收盘的，避免每轮重走全部历史
        attempt(f"events:{name}", lambda name=name: walk("/events", {"series_ticker": name, "min_close_ts": client.clock() // NS, "limit": 200}, "events", "event_ticker"))
    for url in urls:
        attempt(f"terms:{url}", lambda url=url: document(url))
    store.seal()
    return failed


def main(argv=None, *, sleep: Callable[[float], None] = time.sleep, rounds: int | None = None) -> int:
    p = argparse.ArgumentParser(description="定时留存费率公告、系列页、事件页与合约条款，不需要密钥")
    p.add_argument("--environment", required=True, choices=["prod", "demo", "synthetic"])
    p.add_argument("--data-dir", required=True, type=Path, help="须与其他录制分开：一个目录只允许一个写进程")
    p.add_argument("--series", required=True, action="append")
    p.add_argument("--interval-s", type=int, default=600)
    p.add_argument("--once", action="store_true", help="只取一轮；有任一项失败时返回 2")
    p.add_argument("--loopback-port", type=int, help="仅用于 synthetic")
    a = p.parse_args(argv)
    if a.interval_s < 60:
        p.error("间隔不得少于 60 秒")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # 正常退出以便封段
    rounds, done, failed = 1 if a.once else rounds, 0, []
    try:
        client, terms = ReadClient(Endpoint(a.environment, a.loopback_port)), TermsClient(a.loopback_port)
        with SegmentStore(a.data_dir, environment=a.environment, config={"reference": {"series": a.series, "interval_s": a.interval_s}}) as store:
            while rounds is None or done < rounds:
                if done:
                    sleep(max(0.0, a.interval_s - (time.monotonic() - began)))
                began = time.monotonic()
                failed = capture_reference(store, client, terms, a.series)
                done += 1
                if failed:
                    print(f"本轮 {len(failed)} 项失败：{'、'.join(failed)}", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        return 0
    except (RequestRefused, StoreFailed, ValueError, OSError) as e:
        print(f"采集中止：{type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 2 if a.once and failed else 0


if __name__ == "__main__":
    sys.exit(main())
