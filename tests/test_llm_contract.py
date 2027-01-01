"""输出契约：发给三家的是共有子集，被去掉的约束在本地照样核对；不合规的一律拒绝，不修补。"""

import json

import pytest

from kqr.llm.contract import TEXT_LIMIT, check_schema, forecast_schema, parse_json, portable, problem, read_forecast, read_payload
from kqr.llm.types import Question

Q = Question("SYN-HIGH", "当日最高温所在分桶", "rule-1", 10**9, ("lt40", "40to42", "gt42"))
TEXT = {"type": "string", "maxLength": 5}
SCHEMA = {
    "type": "object", "required": ["p"], "additionalProperties": False,
    "properties": {"p": {"type": "number", "minimum": 0, "maximum": 1}, "choice": {"enum": ["a", "b"]}, "note": TEXT, "ids": {"type": "array", "items": {"type": "string"}, "maxItems": 2}},
}


def answer(**kw):
    return {"probabilities": {"s0": 0.2, "s1": 0.5, "s2": 0.3}, "abstain_reason": None, "evidence_ids": ["E1"], "rationale": "依据"} | kw


@pytest.mark.parametrize("text", ['{"a":1,"a":2}', '{"a":NaN}', '{"a":Infinity}', '{"a":1e999}', "{} x", "", '{"a":"\\ud800"}', "[" * 100_000])
def test_ambiguous_or_non_finite_json_is_refused(text):
    with pytest.raises(ValueError):
        parse_json(text)


@pytest.mark.parametrize(
    "value, where",
    [({}, "p"), ({"p": 1.5}, "p"), ({"p": True}, "p"), ({"p": "0.5"}, "p"), ({"p": 1, "x": 1}, "x"), ({"p": 1, "choice": "c"}, "choice"), ({"p": 1, "note": "六个字以上了"}, "note"),
     ({"p": 1, "ids": ["a", "b", "c"]}, "ids"), ({"p": 1, "ids": [1]}, "ids[0]"), ([], "$")],
)
def test_violations_are_located(value, where):
    assert where in problem(SCHEMA, value)


def test_valid_values_pass():
    assert problem(SCHEMA, {"p": 1, "choice": "a", "note": "短", "ids": []}) is None


@pytest.mark.parametrize("schema", [{"type": "object", "properties": {}}, {"oneOf": []}, {"type": "string", "pattern": "x"}, {"type": "date"}, {"type": "array"},
                                    {"type": "object", "properties": {}, "required": ["a"], "additionalProperties": False}])
def test_schemas_outside_the_supported_subset_are_refused_up_front(schema):
    with pytest.raises(ValueError):
        check_schema(schema)


def test_wire_schema_fits_the_subset_shared_by_all_vendors():
    """OpenAI 要求全部字段必填，Anthropic 拒绝数值与长度约束：可选改为可空，约束只留在本地。"""
    wire = portable(SCHEMA)
    assert wire["required"] == list(wire["properties"]) == ["p", "choice", "note", "ids"]
    assert wire["properties"]["p"] == {"type": "number"}
    assert wire["properties"]["choice"] == {"anyOf": [{"type": "string", "enum": ["a", "b"]}, {"type": "null"}]}
    text = json.dumps(wire)
    assert not any(k in text for k in ("minimum", "maximum", "maxLength", "maxItems"))


def test_null_for_an_optional_field_means_absent():
    assert read_payload(SCHEMA, '{"p":1,"choice":null,"note":null,"ids":null}') == {"p": 1}
    with pytest.raises(ValueError, match="p"):
        read_payload(SCHEMA, '{"p":null}')


def test_states_are_keyed_so_bucket_order_cannot_slip():
    swapped = answer(probabilities={"s2": 0.3, "s0": 0.2, "s1": 0.5})
    assert read_forecast(Q, json.dumps(swapped)).probabilities == (0.2, 0.5, 0.3)
    p = forecast_schema(Q)["properties"]["probabilities"]["anyOf"][0]["properties"]
    assert ["40to42" in v["description"] for v in p.values()] == [False, True, False]


@pytest.mark.parametrize("bad", [
    answer(probabilities={"s0": 0.2, "s1": 0.5}), answer(probabilities={"s0": 0.2, "s1": 0.5, "s2": 0.2}), answer(probabilities={"s0": -0.2, "s1": 0.5, "s2": 0.7}),
    answer(probabilities=None), answer(abstain_reason="不确定"), answer(extra=1), answer(probabilities=None, abstain_reason=""), answer(rationale="长" * (TEXT_LIMIT + 1)),
])
def test_bad_forecasts_are_refused_not_repaired(bad):
    with pytest.raises(ValueError):
        read_forecast(Q, json.dumps(bad))


def test_abstention_is_read_as_abstention():
    f = read_forecast(Q, json.dumps(answer(probabilities=None, abstain_reason="证据不足")))
    assert (f.abstain_reason, f.probabilities) == ("证据不足", None)
