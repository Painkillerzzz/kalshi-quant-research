"""工具回执。由宿主的工具执行器登记，成员的作答只能引用登记过的标识，不能自报证据或来源。

执行器先登记，登记成功才把响应交给模型。一次调用里登记过的来源全部计入，不论作答有没有提到。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from threading import Lock

from kqr.agents.types import Egress, Reply, Turn, digest
from kqr.core.strict import strict


@dataclass(frozen=True)
@strict
class Receipt:
    """一次工具执行。请求与响应只存摘要；绑定到具体一次调用，因此也绑定了任务、成员与轮次。"""

    turn_digest: str
    tool: str
    request_sha256: str
    response_sha256: str
    source: str
    available_at_ns: int  # 响应内容最早可得的时刻；无法证明时不得登记成更早
    returned_at_ns: int  # 执行器拿到响应的时刻

    def __post_init__(self):
        if not all((self.turn_digest, self.tool, self.request_sha256, self.response_sha256, self.source)):
            raise ValueError("回执不完整")
        if self.available_at_ns > self.returned_at_ns:
            raise ValueError("响应不可能在可得之前返回")

    @cached_property
    def evidence_id(self) -> str:
        """作答引用这个标识。由全部内容求得，改动任何一项即不同。"""
        return "tool:" + digest(self)

    def timely(self, turn: Turn, reply: Reply | None) -> bool:
        """内容在决策时已经可得，且在实际调用期间、本阶段截止之前返回。两条时钟分别核对。

        调用抛出异常，或它自报的起止时刻不成立时，无法证明何时拿到，一律不合格。
        """
        if reply is None or reply.turn_digest != turn.digest() or not turn.opens_at_ns <= reply.started_at_ns <= reply.finished_at_ns:
            return False
        return self.available_at_ns <= turn.task.request.decision_time_ns and reply.started_at_ns <= self.returned_at_ns <= min(reply.finished_at_ns, turn.deadline_ns)


class Receipts:
    def __init__(self, egress: Egress):
        self._egress = egress
        self._rows: dict[str, dict[str, Receipt]] = {}
        self._lock = Lock()

    def record(self, turn: Turn, tool: str, request: object, response: object, source: str, *, available_at_ns: int, returned_at_ns: int) -> Receipt:
        """登记一次执行。工具没有授予，或来源不得发给该成员的供应商时报错，此时响应不得交给模型。"""
        if tool not in turn.member.tools:
            raise PermissionError(f"没有授予 {turn.member.member_id} 工具 {tool}")
        receipt = Receipt(turn.digest(), tool, digest(request), digest(response), source, available_at_ns, returned_at_ns)
        if why := self._egress.denied(frozenset({source}), turn.member):
            raise PermissionError(why)
        self.restore(receipt)
        return receipt

    def restore(self, receipt: Receipt) -> None:
        """从封存记录放回。只供离线回放使用。"""
        with self._lock:
            self._rows.setdefault(receipt.turn_digest, {})[receipt.evidence_id] = receipt

    def of(self, turn: Turn) -> tuple[Receipt, ...]:
        with self._lock:
            return tuple(r for _, r in sorted(self._rows.get(turn.digest(), {}).items()))
