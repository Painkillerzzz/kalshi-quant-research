"""回放接口类型：输入在构造时校验并冻结。"""

from dataclasses import dataclass

import pytest

from kqr.replay.api import Decision, Event, Kind, LatencyModel, Report, Submission, Tier


def event(**kw):
    base = dict(stream="ws:a", source_seq=1, kind=Kind.BOOK_DELTA, entity=("synthetic", "KXSYN-A"), exchange_at_ns=5, exchange_precision_ns=1,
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
        {"kind": Kind.BAR, "exchange_at_ns": None},  # K 线必须给出收线时刻
        {"exchange_at_ns": 5.0},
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

