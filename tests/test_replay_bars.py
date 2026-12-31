"""G4-RPL-02：K 线在收线之前不可见。"""

import pytest

from kqr.core.visibility import FactTable
from kqr.replay.bars import completed_bar

ENTITY = ("synthetic", "bar", "KXSYN-A")


def bar(**kw):
    base = dict(close_ns=100, value={"close_e4": 5000}, evidence_id="b1", available_at_ns=100, tier="V1")
    return completed_bar(ENTITY, **{**base, **kw})


def test_可见时刻早于收线的K线被拒绝():
    with pytest.raises(ValueError):
        bar(available_at_ns=99)


def test_收线时刻起可用():
    t = FactTable([bar()])
    assert t.as_of(ENTITY, 99, max_age_ns=None).reason == "not_yet_available"
    assert t.as_of(ENTITY, 100, max_age_ns=None).value["close_e4"] == 5000


def test_没有可见证据的K线查不到():
    t = FactTable([bar(available_at_ns=None, tier="V3")])
    assert not t.as_of(ENTITY, 10**18, max_age_ns=None).ok


def test_龄期自收线起算且较新的K线取代较旧的():
    t = FactTable([bar(available_at_ns=150), bar(close_ns=160, available_at_ns=170, value={"close_e4": 1}, evidence_id="b2")])
    assert t.as_of(ENTITY, 160, max_age_ns=59).reason == "stale"
    assert t.as_of(ENTITY, 160, max_age_ns=60).ok
    assert t.as_of(ENTITY, 170, max_age_ns=60).evidence_id == "b2"
