"""账户按时核对：停机撤单与亏损停机由账户发出，不经过策略。全部为合成数据。"""

from dataclasses import dataclass, field

import pytest
from replay_stubs import ENV, MARKET, MS, StubAccount, StubVenue, buy, ev
from test_replay_engine import config, fixed, rows
from test_replay_engine import run as full_run

from kqr.ledger.types import CancelRequested
from kqr.replay.api import GateResult, Kind, LatencyModel, Report, Submission
from kqr.replay.baselines import NeverTrade


def run(events, strategy=None, cfg=None, venue=None, account=None):
    return full_run(events, strategy or NeverTrade(), cfg, venue, account)[0]


def cancel(request_id="i1:cancel:1", intent_id="i1", entity=MARKET):
    return Submission(request_id, entity, CancelRequested(ENV, intent_id, "stop"))


@dataclass
class Guarded(StubAccount):
    """acts 为（毫秒, 第几次核对）→ 返回值；calls 记下每次核对时账户已处理到哪里。"""

    acts: dict = field(default_factory=dict)
    calls: list = field(default_factory=list)

    def view(self, now_ns):
        self.calls.append((now_ns // MS, "view"))
        return super().view(now_ns)

    def on_clock(self, now_ns):
        self.calls.append((now_ns // MS, "clock", len(self.log)))
        return self.acts.pop(now_ns // MS, GateResult())


class Cancelling(StubVenue):
    def on_submission(self, s, at_ns):
        if isinstance(s.body, CancelRequested):
            self.calls.append((at_ns, s.request_id))
            return (Report(f"{s.request_id}/1", s.request_id, s.entity, at_ns, "cancel_rejected", {"cost_e6": 0}),)
        return super().on_submission(s, at_ns)

    def preview(self, s, events, at_ns):
        return [(0, 0)] * (len(events) + 1)



def test_每次送达之后与每个决策取账户快照之前各核对一次():
    settled = ev(1, 1400, {"result": "yes"}, kind=Kind.RESULT, stream="res", seen=1500)
    account = Guarded()
    r = run([settled], fixed(1000), config(end_ns=2100 * MS), StubVenue(), account)
    reported = rows(r, "report")[0]["at_ns"] // MS
    clocks = [c for c in account.calls if c[1] == "clock"]
    assert {reported, 1500} < {c[0] for c in clocks}
    assert [c[2] for c in clocks if c[0] in (reported, 1500)] == [2, 3]  # 核对时该条已入账
    for n, c in enumerate(account.calls):
        if c[1] == "view":
            assert account.calls[n - 1][:2] == (c[0], "clock")
    assert rows(r, "guard") == []  # 没有请求就不留记录


@pytest.mark.parametrize("at, cause", [(1000, "decision"), (1500, "account_event")])
def test_核对返回的撤单按发单延迟到达_单独成一类并计入结论(at, cause):
    settled = ev(1, 1400, {"result": "yes"}, kind=Kind.RESULT, stream="res", seen=1500)
    go = lambda acts: run([settled], cfg=config(latency=LatencyModel(100 * MS, 200 * MS, 50 * MS)), venue=Cancelling(), account=Guarded(acts=acts))  # noqa: E731
    note = {"fee_version_id": "f1"}
    r = go({at: GateResult((cancel(),), (), (note,))})
    (guard,), (arrival,) = rows(r, "guard"), rows(r, "arrival")
    assert (guard["at_ns"], guard["cause"]) == (at * MS, cause) and guard["submissions"][0]["request_id"] == "i1:cancel:1"
    assert arrival["at_ns"] == (at + 300) * MS and arrival["request_id"] == "i1:cancel:1"
    after = r.trace[guard["seq"] + 1]
    assert (after["type"], after["cause"], after["rows"]) == ("evidence", "guard", [note])
    if cause == "decision":
        assert r.trace[guard["seq"] + 2]["type"] == "decision"
    assert go({}).outcome_sha256 != r.outcome_sha256 == go({at: GateResult((cancel(),), (), (note,))}).outcome_sha256


def test_回报送达触发的撤单注明来源():
    first = run([], fixed(1000), venue=Cancelling(), account=Guarded())
    at = rows(first, "report")[0]["at_ns"] // MS
    r = run([], fixed(1000), venue=Cancelling(), account=Guarded(acts={at: GateResult((cancel(),))}))
    assert rows(r, "guard")[0]["cause"] == "report" and [a["request_id"] for a in rows(r, "arrival")] == ["i1", "i1:cancel:1"]


@pytest.mark.parametrize(
    "bad",
    [
        GateResult((Submission("i2", MARKET, buy("i2")),)),
        GateResult((cancel(),), (("i1", "loss_limit"),)),
        GateResult((cancel(entity=("prod", MARKET[1])),)),
        None,
    ],
)
def test_核对只能撤单_新单_拒绝或其他环境即终止(bad):
    with pytest.raises((ValueError, TypeError)):
        run([], venue=Cancelling(), account=Guarded(acts={1000: bad}))


def test_没有实现核对的账户照常运行_与返回空时记录相同():
    plain, guarded = (run([], fixed(1000), account=a) for a in (StubAccount(), Guarded()))
    assert plain.trace == guarded.trace and plain.outcome_sha256 == guarded.outcome_sha256
