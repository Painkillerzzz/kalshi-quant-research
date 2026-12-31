"""天气批次与文本产品留存。只发 GET，主机写在代码里，不跟随重定向，不带任何凭据。

尚未实现按字节范围取 GRIB 分量，大文件受 max_bytes 限制。
"""

import http.client
import ssl
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from urllib.parse import quote

from kqr.core.canonical import loads
from kqr.external.batches import RequiredSet
from kqr.ingest.rest import RequestFailed, RequestRefused
from kqr.ingest.segments import SegmentStore

HOSTS = {"noaa_gfs": "noaa-gfs-bdp-pds.s3.amazonaws.com", "nws": "api.weather.gov"}


@dataclass(frozen=True)
class ObjectClient:
    source: str
    loopback_port: int | None = None
    max_bytes: int = 64 * 2**20
    timeout_s: float = 30.0
    clock: Callable[[], int] = field(default=time.time_ns, repr=False)

    def __post_init__(self):
        if self.source not in HOSTS:
            raise RequestRefused("来源不在白名单")

    @property
    def environment(self) -> str:
        return "prod" if self.loopback_port is None else "synthetic"

    def fetch(self, path: str) -> dict | None:
        """返回正文与对象元数据；404 表示尚未发布，返回 None。截断的正文照样返回，由长度判定残缺。"""
        if not path.startswith("/") or path.startswith("//") or ".." in path:
            raise RequestRefused("路径不合法")
        if self.loopback_port is None:
            conn = http.client.HTTPSConnection(HOSTS[self.source], timeout=self.timeout_s, context=ssl.create_default_context())
        else:
            conn = http.client.HTTPConnection("127.0.0.1", self.loopback_port, timeout=self.timeout_s)
        try:
            conn.request("GET", quote(path), headers={"User-Agent": "kqr-capture"})
            r = conn.getresponse()
            if r.status == 404:
                return None
            if 300 <= r.status < 400:
                raise RequestRefused(f"{self.source} 返回 {r.status}，不跟随重定向")
            if r.status != 200:
                raise RequestFailed(f"{self.source} 返回 {r.status}", r.status)
            declared = int(r.getheader("Content-Length") or -1)
            if declared > self.max_bytes:
                raise RequestFailed(f"{self.source} 对象超过大小上限")
            try:
                data = r.read(self.max_bytes + 1)
            except http.client.IncompleteRead as e:
                data = e.partial
            if len(data) > self.max_bytes:
                raise RequestFailed(f"{self.source} 对象超过大小上限")
            return {
                "data": data,
                "received_at_ns": self.clock(),
                "declared_size_bytes": declared,
                "last_modified_ns": _http_date(r.getheader("Last-Modified")),
                "object_version": r.getheader("x-amz-version-id"),
                "etag": r.getheader("ETag"),
            }
        except (OSError, http.client.HTTPException) as e:
            raise RequestFailed(f"{self.source} 连接失败: {type(e).__name__}") from None
        finally:
            conn.close()


def _http_date(text: str | None) -> int | None:
    try:
        return int(parsedate_to_datetime(text).timestamp()) * 10**9 if text else None
    except (ValueError, TypeError):
        return None


def _format_ok(name: str, data: bytes) -> bool:
    return data[:4] == b"GRIB" and data[-4:] == b"7777" if name.endswith("grib2") else True


def capture_batch(store: SegmentStore, client: ObjectClient, required: RequiredSet, run_id: str, paths: dict[str, str], *, retrieval_mode: str) -> None:
    """取一遍尚未完整收到的必需文件。可反复调用，直到齐套。"""
    if client.environment != store.environment:
        raise ValueError("客户端与存储的环境不一致")
    if set(paths) != set(required.names):
        raise ValueError("路径表必须与预先定义的必需集合完全一致")
    if retrieval_mode not in ("forward", "backfill"):
        raise ValueError("必须声明前向或回补")
    for name in required.names:
        got = client.fetch(paths[name])
        if got is None:
            continue
        data = got.pop("data")
        at = got.pop("received_at_ns")
        forward = retrieval_mode == "forward"
        store.append({
            "kind": "external_object", "source": client.source, "model": required.model, "run_id": run_id,
            "required_set_id": required.required_set_id, "name": name, "retrieval_mode": retrieval_mode,
            "blob_sha256": store.put_blob(data), "size_bytes": len(data), "format_ok": _format_ok(paths[name], data), **got,
            "received_at_ns": at if forward else None, "backfilled_at_ns": None if forward else at, "processed_at_ns": client.clock(),
        })  # fmt: skip
    store.flush()


def capture_text(store: SegmentStore, client: ObjectClient, path: str, issued_field: str) -> dict | None:
    """留存一份 CLI 报告或观测。签发时间说明内容何时签发，不说明何时可取，两者分开保存。"""
    if client.environment != store.environment:
        raise ValueError("客户端与存储的环境不一致")
    got = client.fetch(path)
    if got is None:
        return None
    if got["declared_size_bytes"] not in (-1, len(got["data"])):
        raise RequestFailed(f"{client.source} 正文被截断")
    raw = got["data"].decode("utf-8")
    body = loads(raw)
    issued = body.get(issued_field) or (body.get("properties") or {}).get(issued_field)
    rec = store.append({"kind": "external_text", "source": client.source, "path": path, "retrieval_mode": "forward", "issued_at": issued,
                        "received_at_ns": got["received_at_ns"], "backfilled_at_ns": None, "raw": raw})  # fmt: skip
    store.flush()
    return rec
