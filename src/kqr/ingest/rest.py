"""只读 REST 客户端与分页。只有 get，不跟随重定向，主机写在代码里。"""

import http.client
import math
import random
import re
import ssl
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from urllib.parse import urlencode

from kqr.core.canonical import loads
from kqr.ingest.scopes import ScopeRefused, require_read_only

PREFIX = "/trade-api/v2"
HOSTS = {"prod": "external-api-read.kalshi.com", "demo": "external-api-read.demo.kalshi.co"}
WS_HOSTS = {"prod": "external-api-ws.kalshi.com", "demo": "external-api-ws.demo.kalshi.co"}
WS_PATH = "/trade-api/ws/v2"

_T = r"[A-Za-z0-9_.-]+"
# read 权限也能读到余额、仓位与订单，所以除主机外还限制路径。响应会落盘，此处只放公开数据。
PUBLIC_PATHS = re.compile(
    rf"/exchange/(status|schedule)|/series(/fee_changes|/{_T})?|/events(/fee_changes|/{_T})?|/markets(/trades|/{_T}|/{_T}/orderbook)?"
    rf"|/series/{_T}/markets/{_T}/candlesticks|/historical/(cutoff|markets|trades)|/historical/markets/{_T}(/candlesticks)?|/milestones"
)
KEYS_PATH = "/api_keys"  # 响应含账户信息，只供启动时判定权限，不返回给调用方，也不落盘


class RequestRefused(RuntimeError):
    """请求违反只读约束，或服务端要求转往他处。"""


class RequestFailed(RuntimeError):
    """retry_after_s 为服务端要求至少等待的秒数，从收到该响应起算；没有要求时为空。不重试了也要交给调用方，否则下次调度会提前。"""

    def __init__(self, message: str, status: int | None = None, retry_after_s: float | None = None):
        super().__init__(message)
        self.status, self.retry_after_s = status, retry_after_s


def retry_after_s(header: str | None, now_s: float) -> float | None:
    """Retry-After 要求等待的秒数，秒数与 HTTP 日期两种写法都认。没有、读不出或不是有限数时为空；已过去的日期为零。"""
    if not header:
        return None
    try:
        asked = float(header)
    except ValueError:
        try:
            asked = parsedate_to_datetime(header).timestamp() - now_s
        except (ValueError, TypeError, OverflowError):
            return None
    return max(asked, 0.0) if math.isfinite(asked) else None


class PaginationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Endpoint:
    environment: str
    loopback_port: int | None = None

    def __post_init__(self):
        if self.environment == "synthetic":
            if self.loopback_port is None:
                raise RequestRefused("合成环境必须给出回环端口")
        elif self.environment not in HOSTS or self.loopback_port is not None:
            raise RequestRefused("环境不在白名单，或试图改写其主机")

    def connect(self, timeout: float) -> http.client.HTTPConnection:
        if self.environment == "synthetic":
            return http.client.HTTPConnection("127.0.0.1", self.loopback_port, timeout=timeout)
        return http.client.HTTPSConnection(HOSTS[self.environment], timeout=timeout, context=ssl.create_default_context())

    def websocket_url(self) -> str:
        if self.environment == "synthetic":
            return f"ws://127.0.0.1:{int(self.loopback_port)}{WS_PATH}"
        return f"wss://{WS_HOSTS[self.environment]}{WS_PATH}"


@dataclass(frozen=True)
class Response:
    path: str
    params: dict
    text: str
    received_at_ns: int
    endpoint: Endpoint
    requested_at_ns: int  # 末次尝试的发出时刻

    def json(self):
        return loads(self.text)


@dataclass(frozen=True)
class Signer:
    """一个签名身份。sign(path) 返回请求头，其中的密钥标识必须就是 key_id。"""

    key_id: str = field(repr=False)
    sign: Callable[[str], dict] = field(repr=False)

    def headers(self, path: str) -> dict:
        h = self.sign(path)
        if h.get("KALSHI-ACCESS-KEY") != self.key_id:
            raise RequestRefused("签名所用密钥与声明的身份不符")
        return h


@dataclass
class ReadClient:
    endpoint: Endpoint
    signer: Signer | None = field(default=None, repr=False)
    max_attempts: int = 5
    base_delay_s: float = 0.5
    max_delay_s: float = 60.0
    timeout_s: float = 10.0
    sleep: Callable[[float], None] = field(default=time.sleep, repr=False)
    clock: Callable[[], int] = field(default=time.time_ns, repr=False)
    pace: Callable[[], None] = field(default=lambda: None, repr=False)  # 每次实际发出之前调用，重试也算一次，供调用方按请求限速
    _proof: tuple | None = field(default=None, init=False, repr=False)  # 权限证明所对应的 (签名身份, 端点)

    def get(self, path: str, params: dict | None = None) -> Response:
        if not PUBLIC_PATHS.fullmatch(path) or "/." in path:
            raise RequestRefused("路径不在公开数据白名单")
        signer, endpoint = self.signer, self.endpoint  # 整次请求固定，重试期间更换配置不影响它
        if signer and self._proof != (signer, endpoint):
            raise RequestRefused("密钥权限尚未证明，不签名发送请求")
        return self._get(path, params, signer, endpoint)

    def require_read_only(self) -> None:
        """认证启动前调用，也是证明之前唯一允许签名的请求。请求失败或证明不完整一律拒绝。"""
        self._proof = None
        if self.signer is None:
            raise ScopeRefused("未配置签名身份")
        subject = (self.signer, self.endpoint)
        try:
            payload = self._get(KEYS_PATH, None, *subject).json()
        except (RequestFailed, ValueError):
            raise ScopeRefused("无法取得权限证明") from None
        require_read_only(payload, subject[0].key_id)
        self._proof = subject  # 之后更换签名身份或端点，证明即失效

    def websocket(self) -> tuple[str, dict]:
        """行情 WebSocket 的地址与签名头。签名有时效，每次建连都要重新调用；权限未经证明时拒绝。"""
        signer, endpoint = self.signer, self.endpoint
        if signer is None or self._proof != (signer, endpoint):
            raise RequestRefused("密钥权限尚未证明，不建立认证连接")
        return endpoint.websocket_url(), signer.headers(WS_PATH)

    def _get(self, path: str, params: dict | None, signer: Signer | None, endpoint: Endpoint) -> Response:
        params = {k: v for k, v in (params or {}).items() if v is not None}
        target = PREFIX + path + ("?" + urlencode(params) if params else "")
        asked_s = None
        for attempt in range(1, self.max_attempts + 1):
            self.pace()
            asked = self.clock()
            status, retry_after, body = self._once(target, path, signer, endpoint)
            if status == 200:
                try:
                    return Response(path, params, body.decode("utf-8"), self.clock(), endpoint, asked)
                except UnicodeDecodeError:
                    raise RequestFailed(f"GET {path} 返回非 UTF-8 内容", status) from None
            if status is not None and 300 <= status < 400:
                raise RequestRefused(f"GET {path} 返回 {status}，不跟随重定向")
            asked_s = retry_after_s(retry_after, self.clock() / 1e9)
            if status is not None and status != 429 and status < 500:
                raise RequestFailed(f"GET {path} 返回 {status}", status, asked_s)
            if attempt == self.max_attempts:
                break
            self.sleep(self._delay(attempt, retry_after, path, status))
        raise RequestFailed(f"GET {path} 重试 {self.max_attempts} 次后仍失败，末次状态 {status or '无响应'}", status, asked_s)

    def _once(self, target: str, path: str, signer: Signer | None, endpoint: Endpoint):
        conn = endpoint.connect(self.timeout_s)
        try:
            headers = {"Accept": "application/json"}
            if signer:
                headers |= signer.headers(PREFIX + path)
            conn.request("GET", target, headers=headers)
            r = conn.getresponse()
            return r.status, r.getheader("Retry-After"), r.read() if r.status == 200 else b""  # 其余响应的正文用不到，不读，免得正文中断时连状态与等待要求一起丢掉
        except ssl.SSLCertVerificationError:
            raise RequestRefused(f"GET {path} 证书校验失败") from None
        except (OSError, http.client.HTTPException):
            return None, None, b""
        finally:
            conn.close()

    def _delay(self, attempt: int, retry_after: str | None, path: str, status: int | None) -> float:
        backoff = min(self.max_delay_s, self.base_delay_s * 2 ** (attempt - 1)) * random.uniform(0.5, 1)
        asked = retry_after_s(retry_after, self.clock() / 1e9)
        if asked is None:
            return backoff
        if asked > self.max_delay_s:  # 不提前重试，交给下一次调度
            raise RequestFailed(f"GET {path} 被要求等待超过上限", status, asked)
        return max(asked, backoff)


@dataclass(frozen=True)
class Page:
    response: Response
    items: list
    checkpoint: dict


def next_cursor(body: dict) -> str | None:
    """下一页游标；空字符串是唯一的结束证据，返回 None。字段缺失或不是字符串时报错，不当成末页。"""
    cursor = body.get("cursor")
    if not isinstance(cursor, str):
        raise PaginationError("响应没有合法的 cursor，无法判断是否为末页")
    return cursor or None


def paginate(client: ReadClient, path: str, params: dict, *, items: str, key: str, resume: dict | None = None) -> Iterator[Page]:
    """逐页产出。

    服务端会把损坏的游标静默当成第一页，所以首条主键重现、游标重复、整页无新内容都视为错误。
    续传时重放最后一页，并要求该页仍含当时的首条，否则游标已失效。
    """
    if resume and resume["cursor"] is None:
        resume = None  # 断在第一页等于尚未开始；首页内容会随时间变化，不能要求与当时一致
    cursor = resume["cursor"] if resume else None
    first = resume["first_key"] if resume else None
    replay = resume["page_key"] if resume else None
    seen_cursors, previous = set(), set()
    while True:
        r = client.get(path, {**params, "cursor": cursor})
        try:
            body = r.json()
        except (ValueError, RecursionError):
            raise PaginationError(f"{path} 响应不是完整的 JSON") from None
        if not isinstance(body, dict) or not isinstance(body.get(items), list):
            raise PaginationError(f"{path} 响应缺少 {items}")
        rows = body[items]
        if not all(isinstance(row, dict) and isinstance(row.get(key), str) and row[key] for row in rows):
            raise PaginationError(f"{path} 有条目缺少 {key}")
        keys = [row[key] for row in rows]
        if replay is not None and replay not in keys:
            raise PaginationError(f"{path} 续传页与检查点不符，游标可能已失效")
        if cursor and first is not None and first in keys:
            raise PaginationError(f"{path} 首条主键重现，游标可能已损坏")
        if keys and set(keys) <= previous:
            raise PaginationError(f"{path} 整页重复")
        if first is None and keys:
            first = keys[0]
        yield Page(r, rows, {"cursor": cursor, "first_key": first, "page_key": keys[0] if keys else None})
        nxt = next_cursor(body)  # 坏页已先交给调用方留证
        if nxt is None:
            return
        if nxt in seen_cursors or nxt == cursor:
            raise PaginationError(f"{path} 游标重复")
        seen_cursors.add(nxt)
        previous, cursor, replay = set(keys), nxt, None
