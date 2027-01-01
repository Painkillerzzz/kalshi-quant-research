"""适配器与传输之间的接缝，以及三家共用的错误归类。

这里没有任何联网代码。Transport 只是协议，仓库内仅有测试用的替身；凭据由传输方按适配器的 AUTH 写入，不经过请求对象。
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from kqr.llm.types import Capabilities, GenerationRequest, GenerationResult, Native, ToolCall, Usage

RETRYABLE = ("overloaded", "server_error", "connect_failed")


@dataclass(frozen=True)
class HttpRequest:
    """一律为 POST。"""

    url: str
    headers: tuple[tuple[str, str], ...]
    body: str


@dataclass(frozen=True)
class HttpResponse:
    status: int
    headers: Mapping[str, str]  # 名称一律小写
    body: str


class NotSent(Exception):
    """请求确定没有发出，可以安全重发。"""


class TimedOut(Exception):
    """已发出，等不到响应；服务端可能已经处理并计费。"""


class Lost(Exception):
    """已发出，连接中断；服务端可能已经处理并计费。"""


class Transport(Protocol):
    """不得自行重试或跟随重定向，否则次数与费用无法核对。只可抛出上面三种异常。须线程安全。"""

    def send(self, request: HttpRequest, timeout_ns: int) -> HttpResponse: ...


class Unsupported(ValueError):
    """请求超出这家供应商的能力，发送之前拒绝。"""


@dataclass(frozen=True)
class Reply:
    """适配器对一次响应的解释。status 为空即正常结束，由收尾按要求的输出核对。"""

    status: str | None = None
    reason: str | None = None
    text: str | None = None
    calls: tuple[ToolCall, ...] = ()
    native: Native | None = None
    model: str | None = None  # 供应商报告的模型
    request_id: str | None = None
    usage: Usage | None = None
    retry_after_ns: int | None = None
    attempts: int = 1  # 没有发送的为零


@dataclass(frozen=True)
class Errors:
    """一家供应商的错误码分类。没有列入的一律不可重试。"""

    rate_limited: frozenset[str]
    refused: frozenset[str] = frozenset()
    malformed: frozenset[str] = frozenset()

    def read(self, code: str | None, http: int | None = None, final: bool = False) -> tuple[str, str]:
        """归为（状态, 原因）。原因只取错误码，不取说明文字，后者可能复述输入。final 表示供应商明示不要重试。"""
        name = code if isinstance(code, str) and code.replace("_", "").isalnum() and len(code) <= 64 else None
        own = name or f"http_{http}"
        if http in (408, 504):
            return "outcome_unknown", own
        if name in self.refused:
            return "refused", own
        if name in self.malformed:
            return "malformed", own
        if not final:
            if name in self.rate_limited or (http == 429 and name is None):
                return "rate_limited", own
            if http in (503, 529) and (name is None or name in OVERLOADED):
                return "provider_error", "overloaded"
            if http in (500, 502) or (http is None and name in SERVER):
                return "provider_error", "server_error"
        return "provider_error", own if own not in RETRYABLE else own + "_final"


OVERLOADED = frozenset({"overloaded_error", "server_is_overloaded", "service_unavailable"})
SERVER = frozenset({"server_error", "api_error"})


def retryable(result: GenerationResult) -> bool:
    """只有确定没有处理成功、且过一会儿可能好转的才可重试。超时与结果未知不在内。"""
    return result.status == "rate_limited" or (result.status == "provider_error" and result.reason in RETRYABLE)


def tokens(row, *keys: str) -> int | None:
    """逐层取用量数字。缺失或类型不对即未知，不当作零。"""
    for k in keys:
        row = row.get(k) if isinstance(row, Mapping) else None
    return row if type(row) is int and row >= 0 else None


def total(*counts: int | None) -> int | None:
    return None if None in counts else sum(counts)


class Adapter(Protocol):
    CAPABILITIES: Capabilities
    AUTH: tuple[str, str]  # 凭据所在的请求头与写法，由传输方使用

    def build(self, request: GenerationRequest) -> HttpRequest: ...
    def parse(self, body: Mapping) -> Reply: ...
    def error(self, response: HttpResponse, body: Mapping) -> tuple[str, str]: ...


def dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
