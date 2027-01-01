"""结构化输出的契约：支持的 JSON Schema 子集、发送用的共有子集、本地核对。

三家各自支持的子集不同。发送时去掉数值、长度与个数约束，可选字段写成可空；这些约束全部在本地按原契约核对，
因此换供应商不改变什么算合规。不合规一律报错，不修补、不归一。
"""

import json
from collections.abc import Mapping

from kqr.llm.types import Forecast, GenerationRequest, Question

TEXT_LIMIT = 1000
BOUNDS = {"minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems"}
KEYWORDS = {"type", "properties", "required", "additionalProperties", "items", "enum", "anyOf", "description"} | BOUNDS
NULL = {"type": "null"}


def _is(kind: str, v) -> bool:
    number = isinstance(v, (int, float)) and not isinstance(v, bool)
    return {"object": isinstance(v, dict), "array": isinstance(v, list), "string": isinstance(v, str), "boolean": isinstance(v, bool),
            "null": v is None, "number": number, "integer": number and isinstance(v, int)}[kind]  # fmt: skip


KINDS = ("object", "array", "string", "boolean", "null", "number", "integer")


def parse_json(text: str):
    """模型输出的唯一入口。重复键、非有限数、孤立代理字符与过深嵌套都报 ValueError。"""

    def unique(pairs):
        out = dict(pairs)
        if len(out) != len(pairs):
            raise ValueError("JSON 有重复的键")
        return out

    def refuse(name):
        raise ValueError(f"JSON 含非有限数 {name}")

    def number(raw):
        value = float(raw)
        return value if abs(value) < float("inf") else refuse(raw[:20])

    try:
        value = json.loads(text, object_pairs_hook=unique, parse_constant=refuse, parse_float=number)
        json.dumps(value, ensure_ascii=False).encode()
    except RecursionError:
        raise ValueError("JSON 嵌套过深") from None
    return value


def check_schema(schema: Mapping, path: str = "$") -> None:
    """契约由我方书写，超出支持范围在发送前就报错，不留到供应商返回 400 或被悄悄忽略。"""
    extra = set(schema) - KEYWORDS
    if extra:
        raise ValueError(f"{path} 用了不支持的关键字 {sorted(extra)}")
    if "anyOf" in schema:
        if set(schema) - {"anyOf", "description"}:
            raise ValueError(f"{path} 的 anyOf 不能与其他关键字并列")
        for i, s in enumerate(schema["anyOf"]):
            check_schema(s, f"{path}|{i}")
        return
    kind = schema.get("type")
    if kind not in KINDS and not (kind is None and schema.get("enum")):
        raise ValueError(f"{path} 缺少类型或类型未知")
    if kind == "array":
        if "items" not in schema:
            raise ValueError(f"{path} 缺少 items")
        check_schema(schema["items"], path + "[]")
    if kind == "object":
        fields = schema.get("properties", {})
        if schema.get("additionalProperties") is not False or set(schema.get("required", ())) - set(fields):
            raise ValueError(f"{path} 须禁止未列出的字段，且必填字段须有定义")
        for k, s in fields.items():
            check_schema(s, f"{path}.{k}")


def problem(schema: Mapping, value, path: str = "$") -> str | None:
    """首个不符之处，没有则为空。"""
    if "anyOf" in schema:
        found = [problem(s, value, path) for s in schema["anyOf"]]
        return None if None in found else found[0]
    if "type" in schema and not _is(schema["type"], value):
        return f"{path} 应为 {schema['type']}"
    if "enum" in schema and not any(type(value) is type(e) and value == e for e in schema["enum"]):
        return f"{path} 不在允许的取值内"
    size = len(value) if isinstance(value, (str, list)) else value
    for low, high in (("minimum", "maximum"), ("minLength", "maxLength"), ("minItems", "maxItems")):
        if low in schema and size < schema[low] or high in schema and size > schema[high]:
            return f"{path} 超出范围"
    if isinstance(value, list):
        return next((p for i, v in enumerate(value) if (p := problem(schema["items"], v, f"{path}[{i}]"))), None)
    if isinstance(value, dict):
        fields = schema["properties"]
        if off := [k for k in schema.get("required", ()) if k not in value] + [k for k in value if k not in fields]:
            return f"{path} 缺少或多出字段 {off[:3]}"
        return next((p for k, v in value.items() if (p := problem(fields[k], v, f"{path}.{k}"))), None)
    return None


def portable(schema: Mapping) -> dict:
    """发给供应商的写法。"""
    if "anyOf" in schema:
        return {**schema, "anyOf": [portable(s) for s in schema["anyOf"]]}
    out = {k: v for k, v in schema.items() if k not in BOUNDS}
    if "type" not in out and all(isinstance(e, str) for e in out["enum"]):
        out = {"type": "string", **out}
    if "items" in out:
        out["items"] = portable(out["items"])
    if "properties" in out:
        must = set(schema.get("required", ()))
        out["properties"] = {k: portable(s) if k in must or problem(s, None) is None else {"anyOf": [portable(s), NULL]} for k, s in schema["properties"].items()}
        out["required"] = list(out["properties"])
    return out


def _absent(schema: Mapping, value):
    """可选字段的 null 还原为缺失。"""
    if isinstance(value, list) and "items" in schema:
        return [_absent(schema["items"], v) for v in value]
    if isinstance(value, dict) and "properties" in schema:
        fields, must = schema["properties"], set(schema.get("required", ()))
        return {k: _absent(fields.get(k, {}), v) for k, v in value.items() if not (v is None and k in fields and k not in must and problem(fields[k], None))}
    return value


def read_payload(schema: Mapping, text: str):
    value = _absent(schema, parse_json(text))
    if why := problem(schema, value):
        raise ValueError(why)
    return value


def _object(**fields) -> dict:
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def forecast_schema(question: Question) -> dict:
    """状态以键区分而不靠次序，桶的排列不会错位。"""
    states = {f"s{i}": {"type": "number", "minimum": 0, "maximum": 1, "description": f"状态“{name}”的概率"} for i, name in enumerate(question.states)}
    return _object(
        probabilities={"anyOf": [_object(**states), NULL], "description": "各状态互斥且完备，概率之和须为 1。弃权时为 null"},
        abstain_reason={"anyOf": [{"type": "string", "minLength": 1, "maxLength": TEXT_LIMIT}, NULL], "description": "弃权原因。给出概率时为 null"},
        evidence_ids={"type": "array", "items": {"type": "string"}, "description": "所依据的证据标识，只能取自输入或工具结果"},
        rationale={"type": "string", "maxLength": TEXT_LIMIT, "description": "简短、可核查的结论依据，不要写推理过程"},
    )


def read_forecast(question: Question, text: str) -> Forecast:
    row = read_payload(forecast_schema(question), text)
    p = row["probabilities"]
    return Forecast(
        question.digest(), probabilities=None if p is None else tuple(float(p[f"s{i}"]) for i in range(len(question.states))),
        abstain_reason=row["abstain_reason"], evidence_ids=tuple(dict.fromkeys(row["evidence_ids"])), rationale=row["rationale"],
    )  # fmt: skip


def output_schema(request: GenerationRequest) -> dict | None:
    """这个请求要求的输出契约，只要文本时为空。"""
    if request.question is not None:
        return forecast_schema(request.question)
    return None if request.response_schema is None else parse_json(request.response_schema)
