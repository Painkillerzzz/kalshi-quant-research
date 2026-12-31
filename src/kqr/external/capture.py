"""天气批次与文本产品留存。只发 GET，主机写在代码里，不跟随重定向，不带任何凭据。
"""

import http.client
import re
import ssl
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from urllib.parse import quote

from kqr.core.canonical import digest, loads
from kqr.external.batches import BatchPlan, intact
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

    def fetch(self, path: str, byte_range: tuple[int, int] | None = None) -> dict | None:
        """返回正文与对象元数据；404 表示尚未发布，返回 None。截断的正文照样返回，由长度判定残缺。"""
        if not path.startswith("/") or path.startswith("//") or ".." in path:
            raise RequestRefused("路径不合法")
        if self.loopback_port is None:
            conn = http.client.HTTPSConnection(HOSTS[self.source], timeout=self.timeout_s, context=ssl.create_default_context())
        else:
            conn = http.client.HTTPConnection("127.0.0.1", self.loopback_port, timeout=self.timeout_s)
        try:
            headers = {"User-Agent": "kqr-capture"} | ({"Range": f"bytes={byte_range[0]}-{byte_range[1]}"} if byte_range else {})
            conn.request("GET", quote(path), headers=headers)
            r = conn.getresponse()
            if r.status == 404:
                return None
            if 300 <= r.status < 400:
                raise RequestRefused(f"{self.source} 返回 {r.status}，不跟随重定向")
            if r.status != (206 if byte_range else 200):
                raise RequestFailed(f"{self.source} 返回 {r.status}", r.status)
            served, total = _content_range(r.getheader("Content-Range")) if byte_range else (None, None)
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
                "served_range": served,
                "object_size_bytes": total if byte_range else (declared if declared >= 0 else None),
                "last_modified_ns": _http_date(r.getheader("Last-Modified")),
                "object_version": r.getheader("x-amz-version-id"),
                "etag": r.getheader("ETag"),
            }
        except (OSError, http.client.HTTPException) as e:
            raise RequestFailed(f"{self.source} 连接失败: {type(e).__name__}") from None
        finally:
            conn.close()


def _content_range(text: str | None) -> tuple[list[int] | None, int | None]:
    """返回实际给出的闭区间与对象总长。无法解析或总长未知时为空，由判定方视为没有证据。"""
    m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", text or "")
    return ([int(m[1]), int(m[2])], int(m[3])) if m else (None, None)


def _http_date(text: str | None) -> int | None:
    try:
        return int(parsedate_to_datetime(text).timestamp()) * 10**9 if text else None
    except (ValueError, TypeError):
        return None


def grib2_ok(data: bytes) -> bool:
    """逐条报文核对：起始标识、第 2 版、声明长度、结束标识，且首尾相接不留余字节。不解码内容。"""
    at = 0
    while at < len(data):
        size = int.from_bytes(data[at + 8 : at + 16], "big")
        if data[at : at + 4] != b"GRIB" or data[at + 7 : at + 8] != b"\x02" or size < 20 or data[at + size - 4 : at + size] != b"7777":
            return False
        at += size
    return at == len(data) > 0


def register_plan(store: SegmentStore, plan: BatchPlan) -> None:
    """取数之前写入清单。同一批次已有不同清单时拒绝，避免事后改口。"""
    if plan.environment != store.environment:
        raise ValueError("清单与存储的环境不一致")
    key = "plan:" + digest(list(plan.batch))
    store.seal()  # 未封的清单也要先进入索引
    known = store.first_indexed(key)
    if known == plan.plan_id:
        return
    if known is not None:
        raise ValueError("该批次已有不同清单")
    store.append({"kind": "batch_plan", "plan_id": plan.plan_id, "plan": plan.as_dict(), "index": [key, plan.plan_id]})
    store.seal()


def capture_batch(store: SegmentStore, client: ObjectClient, plan: BatchPlan, *, retrieval_mode: str, done: set[str] | None = None) -> None:
    """按清单取一遍，可反复调用。done 为已完整取得的输入名，不再重取；本次新取得的随取随加，中途失败也不丢。"""
    if not client.environment == store.environment == plan.environment:
        raise ValueError("客户端、存储与清单的环境不一致")
    if client.source != plan.source:
        raise ValueError("客户端来源与清单不符")
    if retrieval_mode not in ("forward", "backfill"):
        raise ValueError("必须声明前向或回补")
    register_plan(store, plan)
    for item in plan.inputs:
        if done is not None and item.name in done:
            continue
        got = client.fetch(item.path, item.byte_range)
        if got is None:
            continue
        data = got.pop("data")
        at = got.pop("received_at_ns")
        forward = retrieval_mode == "forward"
        rec = store.append({
            "kind": "external_object", "source": client.source, "plan_id": plan.plan_id, **item.as_dict(), "retrieval_mode": retrieval_mode,
            "blob_sha256": store.put_blob(data), "size_bytes": len(data), "format_ok": item.format == "opaque" or grib2_ok(data), **got,
            "received_at_ns": at if forward else None, "backfilled_at_ns": None if forward else at, "processed_at_ns": client.clock(),
        })  # fmt: skip
        if done is not None and intact(rec):
            done.add(item.name)
    store.flush()


def capture_text(store: SegmentStore, client: ObjectClient, path: str, issued_field: str | None = None, *, check: Callable[[str, int], str | None] | None = None,
                 index: str | None = None) -> dict | None:  # fmt: skip
    """留存一份文本的原始响应：日报、观测、产品列表或数据索引。404 返回 None。

    签发时间说明内容何时签发，不说明何时可取，两者分开保存。check(正文, 收到时刻) 给出内容问题，记入 problem；
    有问题的响应照样留证，但不占用 index，因此以后仍会重取。
    """
    if client.environment != store.environment:
        raise ValueError("客户端与存储的环境不一致")
    got = client.fetch(path)
    if got is None:
        return None
    if got["declared_size_bytes"] not in (-1, len(got["data"])):
        raise RequestFailed(f"{client.source} 正文被截断")
    try:
        raw = got["data"].decode("utf-8")
    except UnicodeDecodeError:
        raise RequestFailed(f"{client.source} 正文不是 UTF-8") from None
    issued = None
    if issued_field:
        try:
            body = loads(raw)
            issued = body.get(issued_field) or (body.get("properties") or {}).get(issued_field)
        except (ValueError, AttributeError):
            pass  # 由 check 说明
    problem = check(raw, got["received_at_ns"]) if check else None
    rec = store.append({"kind": "external_text", "source": client.source, "path": path, "retrieval_mode": "forward", "issued_at": issued,
                        "received_at_ns": got["received_at_ns"], "backfilled_at_ns": None, "raw": raw, **({"problem": problem} if problem else {}),
                        **({"index": [index, path]} if index and not problem else {})})  # fmt: skip
    store.flush()
    return rec
