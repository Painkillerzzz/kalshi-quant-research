"""只读工具。模型只能从宿主列出的对象里挑选，不能指定时刻、可见档位或其他对象；没有写入、联网、执行代码与读文件的工具。

数据一律来自已绑定决策时刻的视图，标签不在视图内。缺失时返回原因，不用以后的数据补。
"""

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, is_dataclass

from kqr.core.visibility import Answer
from kqr.llm.types import ToolSpec

CALCULATOR = "calculator"


@dataclass(frozen=True)
class Row:
    answer: Answer
    label: object = None  # 观测时刻、批次等


@dataclass(frozen=True)
class Tool:
    spec: ToolSpec
    source: str
    fields: tuple[str, ...]
    query: Callable[[object, Mapping], tuple[Row, ...]] | None  # 为空即纯计算


def _schema(**properties) -> str:
    return json.dumps({"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}, ensure_ascii=False)


def _subject(subjects: Mapping[str, object]) -> dict:
    return {"type": "string", "enum": sorted(subjects)}


def latest(name: str, description: str, source: str, subjects: Mapping[str, tuple], fields: tuple[str, ...], max_age_ns: int | None = None, min_tier: str = "V2") -> Tool:
    """决策时刻可见的最新一版。合约规则、天气批次、赛程、指数摘要等事实都用它。"""
    return Tool(ToolSpec(name, description, _schema(subject=_subject(subjects))), source, fields, lambda view, a: (Row(view.as_of(subjects[a["subject"]], max_age_ns=max_age_ns, min_tier=min_tier)),))


def history(name: str, description: str, source: str, subjects: Mapping[str, tuple], fields: tuple[str, ...], limit: int = 20, min_tier: str = "V2") -> Tool:
    """按观测时刻或批次列出最近若干条，各取当时可见的最新修订。观测、历次预报与赛事往绩用它。"""
    return Tool(ToolSpec(name, description, _schema(subject=_subject(subjects))), source, fields, lambda view, a: tuple(Row(x, slot) for slot, x in view.each_as_of(subjects[a["subject"]], min_tier=min_tier)[-limit:]))


def book(name: str, description: str, source: str, markets: Mapping[str, str], fields: tuple[str, ...], max_age_ns: int) -> Tool:
    """决策时刻的盘口。"""
    return Tool(ToolSpec(name, description, _schema(subject=_subject(markets))), source, fields, lambda view, a: (Row(view.book_at(markets[a["subject"]], view.now_ns, max_age_ns=max_age_ns)),))


def trades(name: str, description: str, source: str, markets: Mapping[str, str], fields: tuple[str, ...], read: Callable[[object], Answer], lookback_ns: int, limit: int = 50) -> Tool:
    """决策时刻之前的成交。read 把一笔成交转成带证据标识与可见时刻的答案。"""
    return Tool(ToolSpec(name, description, _schema(subject=_subject(markets))), source, fields,
                lambda view, a: tuple(Row(read(t)) for t in view.trades(markets[a["subject"]], since_ns=view.now_ns - lookback_ns)[-limit:]))  # fmt: skip


OPERATIONS = {
    "sum": math.fsum, "product": math.prod, "mean": lambda v: math.fsum(v) / len(v), "min": min, "max": max,
    "difference": lambda v: v[0] - v[1], "ratio": lambda v: v[0] / v[1], "normal_cdf": lambda v: 0.5 * math.erfc((v[1] - v[0]) / (v[2] * math.sqrt(2))),
}  # fmt: skip
ARITY = {"difference": 2, "ratio": 2, "normal_cdf": 3}


def calculator() -> Tool:
    text = "确定性计算。difference 与 ratio 取两个数，normal_cdf 依次取 x、均值、标准差，其余取一个以上"
    number = {"type": "array", "items": {"type": "number"}, "minItems": 1, "maxItems": 100}
    return Tool(ToolSpec(CALCULATOR, text, _schema(op={"type": "string", "enum": sorted(OPERATIONS)}, values=number)), CALCULATOR, (), None)


def calculate(args: Mapping) -> float:
    op, values = args["op"], args["values"]
    if len(values) != ARITY.get(op, len(values)) or (op == "normal_cdf" and values[2] <= 0):
        raise ValueError("参数个数或取值不对")
    result = float(OPERATIONS[op](values))
    if not math.isfinite(result):
        raise ValueError("结果不是有限数")
    return result


def pick(value, allowed: tuple[str, ...]) -> dict:
    """只取准许的字段。"""
    row = {f.name: getattr(value, f.name) for f in fields(value)} if is_dataclass(value) else value
    return {k: _json(row[k]) for k in allowed if k in row}


def _json(v):
    if is_dataclass(v):
        return {f.name: _json(getattr(v, f.name)) for f in fields(v)}
    if isinstance(v, Mapping):
        return {str(k): _json(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)):
        return [_json(x) for x in v]
    return v if v is None or isinstance(v, (bool, int, float, str)) else str(v)
