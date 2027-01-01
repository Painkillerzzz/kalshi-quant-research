"""把决策时可见的内容写成给模型看的文字。策略模块与多智能体成员共用一份写法。"""

import json
from collections.abc import Iterable
from typing import Protocol

from kqr.models.interface import PredictionRequest


class State(Protocol):
    name: str
    yes_markets: tuple[str, ...]
    abnormal: bool


def meaning(states: Iterable[State]) -> str:
    return "；".join(f"{s.name}：" + ("异常结算" if s.abnormal else f"结算为 YES 的市场 {list(s.yes_markets)}") for s in states)


def render(features: PredictionRequest, event: str, states: str, **more) -> str:
    """缺失照写原因，不补值。"""
    rows = [{"name": f.name, "evidence_ids": f.evidence_ids} | ({"missing": f.reason} if f.value is None else {"value": f.value}) for f in features.features]
    terms = [{"market": m.ticker, "strike_type": m.strike_type, "floor": m.floor_strike_raw, "cap": m.cap_strike_raw, "unit": m.strike_unit, "evidence_id": m.evidence_id} for m in features.markets]
    return json.dumps({"event": event, "states": states, "markets": terms, "features": rows, "decision_time_ns": features.decision_time_ns} | more, ensure_ascii=False)
