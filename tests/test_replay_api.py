"""回放接口类型：输入在构造时校验并冻结。"""

from dataclasses import dataclass
from decimal import Decimal
from types import MappingProxyType

import pytest

from kqr.book.types import Book
from kqr.replay.api import Decision, Event, Kind, LatencyModel, Report, Submission, Tier


def event(**kw):
    base = dict(stream="ws:a", source_seq=1, kind=Kind.BOOK, entity=("synthetic", "KXSYN-A"), exchange_at_ns=5, exchange_precision_ns=1,
                available_at_ns=7, tier=Tier.V1, evidence_id="seg/1:1", payload={"levels": [[1, 2]]})  # fmt: skip
    return Event(**{**base, **kw})


def test_策略改不动投递给它的内容():
    source = {"levels": [[1, 2]]}
    e = event(payload=source)
    source["levels"][0][0] = 9
    assert e.payload["levels"] == ((1, 2),)
    with pytest.raises(TypeError):
        e.payload["levels"] = ()


def test_可变数据类不能作载荷():
    @dataclass
    class Loose:
        x: int

    @dataclass(frozen=True)
    class Tight:
        x: int

    with pytest.raises(TypeError):
        event(payload=Loose(1))
    assert event(payload=Tight(1)).payload.x == 1


@pytest.mark.parametrize("payload", [{"p": 0.5}, {"a": [{"p": 0.5}]}, {"p": {1, 2}}, {1: 2}])
def test_浮点与无序内容不能进入事件(payload):
    with pytest.raises(TypeError):
        event(payload=payload)


@pytest.mark.parametrize(
    "bad",
    [
        {"tier": Tier.V3},  # V3 没有可用时刻
        {"available_at_ns": None},  # V1 必须有
        {"exchange_at_ns": None, "available_at_ns": None, "tier": Tier.V3},  # 两条时间线都放不下
        {"exchange_precision_ns": 0},
        {"exchange_at_ns": 5.0},
        {"earliest_ns": 5.0},
        {"evidence_id": ""},
        {"entity": "KXSYN-A"},  # 首项须为环境
        {"entity": ("KXSYN-A", "x")},
    ],
)
def test_时间语义不成立的事件被拒绝(bad):
    with pytest.raises((ValueError, TypeError)):
        event(**bad)


def test_放弃必须有原因且不能同时带意图():
    assert Decision.abstain("no_signal").intents == ()
    assert Decision.submit({"intent_id": "i1"}).reason is None
    for kw in ({"intents": ()}, {"intents": ({"intent_id": "i1"},), "reason": "x"}):
        with pytest.raises(ValueError):
            Decision(**kw)


def test_延迟不能为负():
    LatencyModel(compute_ns=0, send_ns=0, report_ns=0)
    for name in ("compute_ns", "send_ns", "report_ns", "jitter_ns", "feed_stress_ns"):
        with pytest.raises(ValueError):
            LatencyModel(**{"compute_ns": 1, "send_ns": 1, "report_ns": 1, name: -1})


def test_请求与回报的正文同样冻结():
    s = Submission("r1", ("synthetic", "KXSYN-A"), {"count_e2": 100})
    r = Report("f1", "r1", ("synthetic", "KXSYN-A"), 10, "fill", {"count_e2": 100})
    for x in (s, r):
        with pytest.raises(TypeError):
            x.body["count_e2"] = 1


@dataclass(frozen=True)
class Shell:
    inner: object


@dataclass
class Loose:
    x: int


ENTRIES = {
    "event": lambda x: event(payload=x),
    "decision": lambda x: Decision.submit(x),
    "submission": lambda x: Submission("r1", ("synthetic", "A"), x),
    "report": lambda x: Report("f1", "r1", ("synthetic", "A"), 1, "fill", x),
}


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("inner", [[1], {"a": 1}, MappingProxyType({"a": 1}), {1}, 0.5, Loose(1), (1, [2]), Shell({"a": 1}), (Shell(0.5),)], ids=repr)
def test_冻结外壳包着可变内容或浮点时四个入口都拒绝(entry, inner):
    """G4-RPL-01。只读视图也拒绝：它背后的字典仍可能被别处修改。"""
    with pytest.raises(TypeError):
        ENTRIES[entry](Shell(inner))


@pytest.mark.parametrize("entry", ENTRIES)
def test_冻结外壳的内容全部不可变时原样接受(entry):
    ENTRIES[entry](Shell((1, "a", None, Decimal("0.5"), Shell((2, 3)))))


@pytest.mark.parametrize("entry", ENTRIES)
def test_事后修改原输入不影响已构造的对象(entry):
    source = {"a": [1, {"b": 2}]}
    made = ENTRIES[entry](source)
    source["a"][1]["b"] = source["a"][0] = 9
    held = made.intents[0] if entry == "decision" else made.payload if entry == "event" else made.body
    assert held["a"][0] == 1 and held["a"][1]["b"] == 2


@pytest.mark.parametrize("kind", ["bar", "external"])
def test_只影响策略的内容不能作为事件投递(kind):
    """G4-RPL-02。K 线只能经可见性查询取得，不存在按事件提前送达的途径。"""
    with pytest.raises(ValueError):
        event(kind=kind)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("text", ["NaN", "sNaN", "Infinity", "-Infinity"])
def test_非有限的十进制数被拒绝(entry, text):
    """G4-RPL-03。直接放在映射里与包在冻结外壳里都要拒绝。"""
    for payload in ({"yes_price": Decimal(text)}, Shell((Decimal(text),))):
        with pytest.raises(ValueError):
            ENTRIES[entry](payload)


def test_有效盘口原样往返且与原始字典脱钩():
    """G4-RPL-03。盘口载荷统一为 kqr.book.types.Book：各档为有序元组，不接受映射。"""
    raw = {5400: 200, 5600: 300}
    book = Book(((5000, 1000),), tuple(sorted(raw.items())), 1, 1, None, "snap", "lane")
    e = event(payload=book)
    raw[5400] = 9
    assert e.payload == book and e.payload.asks == ((5400, 200), (5600, 300))
    with pytest.raises(TypeError):
        event(payload=Book({5000: 1000}, raw, 1, 1, None, "snap", "lane"))


def test_延迟倍数放大本方各段延迟而不动行情():
    lat = LatencyModel(compute_ns=1, send_ns=2, report_ns=3, jitter_ns=4, feed_stress_ns=5)
    assert lat.scaled(2) == LatencyModel(compute_ns=2, send_ns=4, report_ns=6, jitter_ns=8, feed_stress_ns=5)
    with pytest.raises(ValueError):
        lat.scaled(0)
