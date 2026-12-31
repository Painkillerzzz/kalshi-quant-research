"""已收线 K 线的可见事实。"""

from kqr.core.visibility import Fact
from kqr.replay.api import Entity, frozen


def completed_bar(entity: Entity, *, close_ns: int, value, evidence_id: str, available_at_ns: int | None, tier: str) -> Fact:
    """可见时刻早于收线说明时钟异常或内容不完整，拒绝，由调用方隔离；不把它改写成收线时刻。"""
    if available_at_ns is not None and available_at_ns < close_ns:
        raise ValueError(f"K 线 {evidence_id} 在收线之前可见")
    return Fact(entity, (close_ns,), frozen(value), evidence_id, available_at_ns, tier, age_from_ns=close_ns)
