"""外来 JSON 的坏内容只让那一条记录作废，不中止录制与重建。"""

import hashlib
import json
from decimal import Decimal
from enum import IntEnum

import pytest
from helpers import Tape, delta, snapshot

from kqr.build import build
from kqr.core.canonical import _text, digest, loads
from kqr.ingest.segments import SegmentStore

M = "SYN-M1"
BAD = {
    "指数溢出": '{"type": "trade", "x": 1e99999999999999999999}',
    "指数过大": '{"type": "trade", "x": 1e999999999}',
    "指数过小": '{"type": "trade", "x": 1e-999999999}',
    "嵌套过深": '{"type": "trade", "x": ' + "[" * 200_000 + "]" * 200_000 + "}",
    "孤立代理": r'{"type": "trade", "sid": 2, "seq": 1, "msg": {"trade_id": "\ud800", "market_ticker": "SYN-M1"}}',
    "大写孤立代理": r'{"type": "trade", "x": "\uDC00"}',
}


@pytest.mark.parametrize("text", BAD.values(), ids=BAD)
def test_unusable_json_is_a_value_error(text):
    for form in (text, text.encode()):
        with pytest.raises(ValueError):
            loads(form)


def test_ordinary_json_is_unchanged():
    text = r'{"a": 1.50, "b": 1e-7, "c": 12345678901234567890, "d": "\ud83d\ude00", "e": "\\ud800", "f": 1E+20}'
    value = loads(text)
    assert value["d"] == "\U0001f600" and value["e"] == r"\ud800" and value["c"] == 12345678901234567890 and digest(value) == digest(json.loads(text, parse_float=Decimal))



@pytest.mark.parametrize("text", ['{"a": [1, 2.50, -0.0, null, true]}', " [1]\n", '"x"', "{}x", "", "NaN", "\ufeff{}", '{"a": 1, "a": 2}'])
def test_the_kept_decoder_reads_exactly_as_json_loads(text):
    """解码器只建一次。接受与拒绝都须同 json.loads 一致，含字节串与字节次序标记。"""

    def outcome(read, form):
        try:
            return repr(read(form))
        except ValueError:
            return "拒绝"

    for form in (text, text.encode(), text.encode("utf-16")):
        assert outcome(loads, form) == outcome(lambda x: json.loads(x, parse_float=Decimal), form)


@pytest.mark.parametrize("text", BAD.values(), ids=BAD)
def test_one_bad_frame_or_page_never_stops_the_build(tmp_path, text):
    tape = Tape()
    tape.open(0)
    tape.rows[0] |= {"subscription": {"market_tickers": [M]}, "subscription_id": "a"}
    tape.frame(1, snapshot(1, M))
    tape.frame(2, text)
    tape.frame(3, delta(2, M))
    page = {"kind": "rest_page", "source": "kalshi_rest", "path": "/markets", "params": {}, "received_at_ns": 4 * 10**9, "raw": text}
    with SegmentStore(tmp_path / "d", environment="synthetic") as s:
        for r in tape.rows:
            s.append({k: v for k, v in r.items() if k not in ("ingest_seq", "raw_ref", "raw_sha256", "environment")})
        s.append(page)
        s.seal()
    out = build(tmp_path / "d", {"start_ns": 0, "end_ns": 5 * 10**9, "markets": {M: [[0, 5 * 10**9]]}})
    assert out["damaged"] == [] and [r["path"] for r in out["rejected_records"] if "path" in r] == ["/markets"]


def reference(value):
    """规范化的逐字定义，供核对提速后的实现。"""
    if isinstance(value, dict):
        return {k: reference(v) for k, v in value.items() if v is not None and v != ""}
    if isinstance(value, list):
        return [reference(v) for v in value]
    if isinstance(value, bool) or isinstance(value, str):
        return value
    if isinstance(value, (int, Decimal)):
        text = format(Decimal(value), "f")
        return text.rstrip("0").rstrip(".") if "." in text else text
    return value


class Number(int):
    def __str__(self):
        return "改写"


@pytest.mark.parametrize("value", [
    0, -7, 10**18, -(10**18), 2**64, 10**30, 10**5000, True, False, None, "", "中\u2028\"\\", 1.5, Number(3), IntEnum("E", "a").a, Decimal("60000.0"), Decimal("1E+3"), Decimal("-0.0"),
    {"b": 1, "a": [None, "", {"x": None, "y": ""}, [], {}], "中": {"2": 2, "10": 3}}, [1, [2, [3, {"k": Decimal("0.10")}]]],
], ids=range(20))  # fmt: skip
def test_digest_text_is_unchanged_by_the_faster_path(value):
    want = json.dumps(reference(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert _text(value) == want and digest(value) == hashlib.sha256(want.encode()).hexdigest()
