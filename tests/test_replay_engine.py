"""回放调度：两条时间线、延迟、同刻排序、可复现。时间单位在用例里一律为毫秒。"""

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass, replace
from decimal import Decimal
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import pytest
from replay_stubs import ENV, MARKET, MS, StubAccount, StubVenue, book, buy, ev, visible_books

from kqr.core.canonical import digest, sha256
from kqr.core.visibility import Fact, FactTable
from kqr.replay.api import Decision, Kind, LatencyModel, TiePolicy, Tier
from kqr.replay.baselines import FixedIntents, NeverTrade
from kqr.replay.engine import ReplayConfig, manifest_problem, replay, tie_sensitivity
from kqr.replay.record import Tally, lines, lines_sha256, plain
from kqr.replay.timeline import Feed, TooManyUndecided, book_events

SHA = "0" * 64
LATENCY = LatencyModel(compute_ns=10 * MS, send_ns=40 * MS, report_ns=30 * MS)


class Script:
    """按决策时刻执行给定函数，并记下看到的内容。"""

    strategy_id, version, config = "script", "1", {}

    def __init__(self, act=lambda *a: Decision.abstain("watch")):
        self.act, self.seen = act, []

    def decide(self, clock, state, account, params):
        a = state.as_of((ENV, "book", MARKET[1]), max_age_ns=None)
        self.seen.append((clock.now_ns // MS, a.evidence_id, account))
        return self.act(clock, state, account, params)


def config(**kw):
    base = dict(environment=ENV, start_ns=1000 * MS, end_ns=1001 * MS, step_ns=1000 * MS, latency=LATENCY, tie_policy=TiePolicy.ADVERSE_FIRST,
                seed=7, params={}, inputs={"book": SHA}, code_version="test")  # fmt: skip
    return ReplayConfig(**{**base, **kw})


def run(events, strategy=None, cfg=None, venue=None, account=None, sources=None):
    venue, account = venue or StubVenue(), account or StubAccount()
    strategy = strategy or fixed(1000)
    r = replay(cfg or config(), events, sources or {"book": visible_books(events)}, strategy, venue, account)
    return r, venue, account


def fixed(ms, **kw):
    return FixedIntents({ms * MS: (buy(**kw),)}, config(end_ns=10_000 * MS).decision_times())


def rows(r, kind):
    return [t for t in r.trace if t["type"] == kind]


def filled(r):
    return [t["report"]["body"]["count_e2"] for t in rows(r, "report")]


# 两条时间线与延迟


def test_请求按计算与发单延迟到达并对到达时刻的簿成交():
    """决策时可见 0.50；到达前交易所已变为 0.58，本方尚未收到。成交必须用 0.58。"""
    events = [ev(1, 100, book((5000, 500))), ev(2, 1020, book((5800, 500)))]
    r, venue, account = run(events)
    (arrival,), (report,) = rows(r, "arrival"), rows(r, "report")
    assert arrival["at_ns"] == 1050 * MS
    assert report["report"]["body"]["cost_e6"] == 100 * 5800
    assert report["at_ns"] == 1080 * MS and report["report"]["occurred_at_ns"] == 1050 * MS
    assert arrival["decision_quote"] == {"yes_bid_e4": 4000, "yes_ask_e4": 5000, "evidence_id": "ws:1", "at_ns": 1000 * MS, "reason": None, "related_evidence": []}
    assert arrival["arrival_quote"]["yes_ask_e4"] == 5800 and arrival["arrival_quote"]["evidence_id"] == "ws:2"


def test_策略只看到已送达的行情():
    s = Script()
    events = [ev(1, 900, book((5000, 1)), seen=1000), ev(2, 950, book((5100, 1)), seen=1001)]
    run(events, s)
    assert s.seen == [(1000, "ws:1", 10_000_000)]  # 恰在决策时刻送达的可见，晚一毫秒的不可见


def test_成交在回报送达之前不影响策略所见账户():
    s = Script(lambda c, *a: Decision.submit(buy()) if c.decision_index == 0 else Decision.abstain("done"))
    events = [ev(1, 100, book((5000, 500)))]
    run(events, s, config(end_ns=1090 * MS, step_ns=40 * MS))
    assert s.seen == [(1000, "ws:1", 10_000_000), (1040, "ws:1", 10_000_000), (1080, "ws:1", 9_500_000)]


def test_压力情景推迟行情且龄期一并计入():
    ages = []

    def act(clock, state, *_):
        q = (ENV, "book", MARKET[1])
        ages.extend(state.as_of(q, max_age_ns=ms * MS).reason for ms in (10, 109, 110))
        return Decision.abstain("watch")

    s = Script(act)
    events = [ev(1, 800, book((5000, 1)), seen=890), ev(2, 850, book((5100, 1)), seen=950)]
    run(events, s, config(latency=replace(LATENCY, feed_stress_ns=100 * MS)))
    assert s.seen[0][1] == "ws:1"
    assert ages == ["stale", "stale", None]


def test_策略不能查询其他环境():
    s = Script(lambda c, state, *_: state.as_of(("prod", "book", "X"), max_age_ns=None))
    r, *_ = run([], s)
    assert rows(r, "decision")[0]["reason"] == "strategy_error:ValueError"


# 同刻排序


def test_同毫秒深度减少时默认按减少后成交_反向按减少前():
    events = [ev(1, 100, book((5000, 100))), ev(2, 1050, book((5000, 20)))]
    assert filled(run(events)[0]) == [20]
    assert filled(run(events, cfg=config(tie_policy=TiePolicy.ADVERSE_LAST))[0]) == [100]


def test_同毫秒深度增加时默认不得提前享用():
    events = [ev(1, 100, book((5000, 20))), ev(2, 1050, book((5000, 100)))]
    assert filled(run(events)[0]) == [20]
    assert filled(run(events, cfg=config(tie_policy=TiePolicy.ADVERSE_LAST))[0]) == [100]


def test_最差位置可以在同刻多条事件的中间():
    events = [ev(1, 100, book((5000, 50))), ev(2, 1050, book((5000, 5))), ev(3, 1050, book((5000, 80)))]
    r, venue, _ = run(events)
    assert filled(r) == [5]
    assert [c for _, c in venue.calls] == ["ws:1", "ws:2", "i1", "ws:3"]
    assert rows(r, "arrival")[0]["tie"] == {"candidates": 2, "position": 1, "evidence_ids": ["ws:2", "ws:3"]}


@pytest.mark.parametrize("ms,want", [(1049, [20]), (1051, [100])])
def test_时间确定的事件不参与取舍(ms, want):
    """精度一毫秒：1049 必在 1050 到达之前，1051 必在其后，两种规则结果相同。"""
    events = [ev(1, 100, book((5000, 100))), ev(2, ms, book((5000, 20)))]
    for policy in TiePolicy:
        assert filled(run(events, cfg=config(tie_policy=policy))[0]) == want


def test_请求落在毫秒中间时同毫秒的事件仍算先后未知():
    lat = replace(LATENCY, send_ns=40 * MS + 400_000)
    events = [ev(1, 100, book((5000, 100))), ev(2, 1050, book((5000, 20)))]
    assert filled(run(events, cfg=config(latency=lat))[0]) == [20]
    assert filled(run(events, cfg=config(latency=lat, tie_policy=TiePolicy.ADVERSE_LAST))[0]) == [100]


def test_零延迟时同刻事件也参与取舍():
    lat = LatencyModel(compute_ns=0, send_ns=0, report_ns=0)
    events = [ev(1, 100, book((5000, 100))), ev(2, 1000, book((5000, 20)))]
    assert [filled(run(events, cfg=config(latency=lat, tie_policy=p))[0]) for p in TiePolicy] == [[20], [100]]


def test_其他市场的同刻事件不影响取舍():
    other = (ENV, "KXSYN-B")
    events = [ev(1, 100, book((5000, 100))), ev(2, 1050, book((5000, 1)), entity=other)]
    r, *_ = run(events)
    assert filled(r) == [100] and rows(r, "arrival")[0]["tie"]["candidates"] == 0


def test_同一时刻的两张请求保持提交先后():
    plan = {1000 * MS: (buy("a"), buy("b"))}
    events = [ev(1, 100, book((5000, 50))), ev(2, 1050, book((5000, 5)))]
    _, venue, _ = run(events, FixedIntents(plan, config().decision_times()))
    assert [c for _, c in venue.calls if c in "ab"] == ["a", "b"]


def test_缺来源时间的盘口在上下界之间一律视为先后未知():
    """第二条没有来源时间，只知道不早于上一条、不晚于收到。请求在其间到达，取较差者。"""
    events = [ev(1, 100, book((5000, 100))), ev(2, None, book((5000, 20)), seen=1200)]
    r, *_ = run(events)
    assert filled(r) == [20] and r.stats["untimed_events"] == 1
    assert filled(run(events, cfg=config(tie_policy=TiePolicy.ADVERSE_LAST))[0]) == [100]


def test_同源序号优先于来源时间且倒退被计数():
    """序号 3 的来源时间比序号 2 早，先后仍按序号。"""
    events = [ev(1, 100, book((5000, 1))), ev(2, 500, book((5000, 2))), ev(3, 400, book((5000, 3)))]
    r, venue, _ = run(list(reversed(events)))
    assert [c for _, c in venue.calls] == ["ws:1", "ws:2", "ws:3", "i1"]
    assert r.stats["time_regressions"] == 1


def test_撮合收到的时刻不倒退():
    events = [ev(i, 1040 + i, book((5000, i + 1))) for i in range(20)]
    _, venue, _ = run(events)
    assert [t for t, _ in venue.calls] == sorted(t for t, _ in venue.calls)


def test_断档自最后可证明点起即不成交_即使策略当时不知情():
    events = [ev(1, 100, book((5000, 100))), ev(2, 990, kind=Kind.BOOK_INVALID, seen=3000)]
    r, *_ = run(events)
    assert rows(r, "arrival")[0]["decision_quote"]["yes_ask_e4"] == 5000
    assert filled(r) == [0] and rows(r, "arrival")[0]["arrival_quote"]["yes_ask_e4"] is None


def test_两种规则结论不同时给出区间标记():
    def go(events):
        return tie_sensitivity(lambda p: run(events, cfg=config(tie_policy=p))[0])

    assert go([ev(1, 100, book((5000, 100)))]).identical
    assert not go([ev(1, 100, book((5000, 100))), ev(2, 1050, book((5000, 20)))]).identical


def test_断档期间按任一规则都不成交_恢复快照自收到起才有效():
    events = [ev(1, 100, book((5000, 100))), ev(2, 990, kind=Kind.BOOK_INVALID, seen=1100), ev(3, None, book((5000, 100)), seen=1200)]
    for policy in TiePolicy:
        r, *_ = run(events, cfg=config(tie_policy=policy))
        assert filled(r) == [0] and rows(r, "arrival")[0]["tie"]["candidates"] == 0


@pytest.mark.parametrize("policy", TiePolicy)
@pytest.mark.parametrize("snapshot, source, noticed, expected", [
    (1200, 500, 1020, 0),  # 其后的来源时间早于发现断档，不能作证。请求约 1050 到达，在发现之后、收到快照之前
    (1040, 500, 1020, 100),  # 快照收到之后到达，可成交
    (1200, 1040, 1020, 100),  # 来源时间晚于发现断档，证明快照此前已存在
    (1200, 1060, 1020, 0),
    (1200, 1040, None, 0),  # 不知道何时发现断档，同样只认收到时刻
])  # fmt: skip
def test_断档后只有不矛盾的来源时间才能提前恢复(policy, snapshot, source, noticed, expected):
    invalid = ev(2, 990, kind=Kind.BOOK_INVALID, seen=noticed, tier=Tier.V1 if noticed else Tier.V3)
    events = [ev(1, 100, book((5000, 100))), invalid, ev(3, None, book((5000, 100)), seen=snapshot), ev(4, source, book((5000, 100)), seen=1210)]
    r, *_ = run(events, cfg=config(tie_policy=policy))
    assert filled(r) == [expected]


@pytest.mark.parametrize("policy", TiePolicy)
@pytest.mark.parametrize("source, expected", [(980, 0), (989, 0), (990, 100), (1010, 100)])
def test_失效后有来源时间的恢复早于失效起点时只认收到时刻(policy, source, expected):
    """失效起点为 990。989 的精度区间止于 990，与次序矛盾；相同或更晚的来源时间照常可用。"""
    events = [ev(1, 100, book((5000, 100))), ev(2, 990, kind=Kind.BOOK_INVALID, seen=1020), ev(3, source, book((5000, 100)), seen=1200)]
    r, *_ = run(events, cfg=config(tie_policy=policy))
    assert filled(r) == [expected] and r.stats.get("time_regressions", 0) == (source < 990)


def test_来源给出的最早时刻优先于段内推断():
    """断档在段外：段内只剩快照与来源时间倒退的增量。"""
    rows = [ev(3, None, book((5000, 100)), seen=1200, earliest_ns=1200 * MS, settled_ns=1200 * MS + 1), ev(4, 500, book((5000, 90)), seen=1210, earliest_ns=1200 * MS, settled_ns=1200 * MS + 1)]
    assert filled(run(rows)[0]) == [0]
    assert filled(run([replace(e, earliest_ns=None, settled_ns=None) for e in rows])[0]) == [90]


def test_首份快照的生效不晚于其后第一条增量的来源时间():
    events = [ev(1, None, book((5000, 7)), seen=1500), ev(2, 1040, book((5000, 9)), seen=1510)]
    r, *_ = run(events)
    assert filled(r) == [9] and "time_regressions" not in r.stats


# 账户事件


def test_结算事件按可见时刻只交给账户():
    events = [ev(1, 100, book((5000, 100))),
              ev(1, 2000, {"yes_value_e4": 10000}, kind=Kind.RESULT, stream="life", seen=2300),
              ev(2, 2500, {}, kind=Kind.FUNDS_AVAILABLE, stream="life", seen=2600)]  # fmt: skip
    r, venue, account = run(events)
    assert account.log[-2:] == [(2300 * MS, "result", "life:1"), (2600 * MS, "funds_available", "life:2")]
    assert not any(c.startswith("life") for _, c in venue.calls)


def test_没有可见证据的结算不投递但要计数():
    r, _, account = run([ev(1, 2000, {}, kind=Kind.RESULT, tier=Tier.V3)])
    assert r.stats["undelivered_account_events"] == 1
    assert not any(k == "result" for _, k, _ in account.log)


# 输入校验


@pytest.mark.parametrize(
    "events",
    [
        [ev(1, 1, book()), ev(1, 2, book())],  # 同源序号重复
        [ev(1, 1, book(), entity=("prod", "KXSYN-A"))],  # 混入其他环境
    ],
)
def test_先后或环境不清的输入被拒绝(events):
    with pytest.raises(ValueError):
        run(events, sources={"book": visible_books([])})


def test_每个可见数据源都要有输入摘要():
    with pytest.raises(ValueError):
        run([], cfg=config(inputs={"other": SHA}))


def test_固定意图的时刻不在决策表上时拒绝():
    with pytest.raises(ValueError):
        FixedIntents({1500 * MS: (buy(),)}, config().decision_times())


def test_撮合回报的时刻不符即终止():
    class Bad(StubVenue):
        def on_submission(self, s, at_ns):
            return [replace(x, occurred_at_ns=at_ns - 1) for x in super().on_submission(s, at_ns)]

    with pytest.raises(ValueError):
        run([ev(1, 100, book((5000, 100)))], venue=Bad())


# 策略与基准


def test_永不交易不产生请求与现金变动():
    r, venue, account = run([ev(1, 100, book((5000, 100)))], NeverTrade(), config(end_ns=5000 * MS))
    assert account.cash_e6 == 10_000_000 and account.log == []
    assert [d["reason"] for d in rows(r, "decision")] == ["never_trade"] * 4


@pytest.mark.parametrize("bad", [lambda *a: 1 / 0, lambda *a: None])
def test_策略异常按放弃处理并留痕(bad):
    r, *_ = run([], Script(bad), config(end_ns=3000 * MS))
    assert [d["reason"].split(":")[0] for d in rows(r, "decision")] == ["strategy_error"] * 2


def test_策略不得自称出错_保留前缀与计数一一对应():
    r, *_ = run([], Script(lambda *a: Decision.abstain("strategy_error:made_up")), config(end_ns=3000 * MS))
    assert [d["reason"] for d in rows(r, "decision")] == ["strategy_error:ValueError"] * 2 and r.stats["strategy_errors"] == 2
    near, *_ = run([], Script(lambda *a: Decision.abstain("no_strategy_error:x")), config(end_ns=3000 * MS))
    assert [d["reason"] for d in rows(near, "decision")] == ["no_strategy_error:x"] * 2 and "strategy_errors" not in near.stats


def test_逐行摘要与整段摘要相同():
    data = [{"b": 1, "a": "中文"}, {"c": [None, "x\n"]}]
    for part in ([], data[:1], data):
        assert lines_sha256(iter(part)) == sha256(lines(part))


def test_账户出错时终止而不是当作放弃():
    class Broken(StubAccount):
        def view(self, now_ns):
            raise RuntimeError("恒等式不成立")

    with pytest.raises(RuntimeError):
        run([], account=Broken())


# 可复现


def causal_events(tail):
    return [ev(i, 100 + 200 * i, book((5000 + i, 100))) for i in range(10)] + [ev(10 + i, 2300 + i, b) for i, b in enumerate(tail)]


def test_未来数据改变不影响此前的任何记录():
    s = lambda: fixed(1000)  # noqa: E731
    cfg = config(end_ns=4000 * MS, latency=replace(LATENCY, jitter_ns=9 * MS))
    a = run(causal_events([book((9000, 1))]), s(), cfg)[0]
    b = run(causal_events([None, book((100, 9999)), book()]), s(), cfg)[0]
    cut = lambda r: [t for t in r.trace if t["at_ns"] < 2300 * MS]  # noqa: E731
    assert cut(a) == cut(b) and len(cut(a)) >= 4
    assert a.manifest["events_sha256"] != b.manifest["events_sha256"]


def test_清单随任一冻结项改变():
    events = [ev(1, 100, book((5000, 100)))]
    base = run(events)[0].manifest_sha256
    assert run(events)[0].manifest_sha256 == base
    changed = [{"seed": 8}, {"tie_policy": TiePolicy.ADVERSE_LAST}, {"latency": replace(LATENCY, report_ns=1)}, {"params": {"x": 1}},
               {"code_version": "other"}, {"inputs": {"book": "1" * 64}}]  # fmt: skip
    assert len({run(events, cfg=config(**c))[0].manifest_sha256 for c in changed} | {base}) == len(changed) + 1


def test_撮合账户与策略的参数都进清单():
    events = [ev(1, 100, book((5000, 100)))]
    venue = StubVenue(config={"haircut_bp": 5000})
    runs = [run(events), run(events, venue=venue), run(events, account=StubAccount(cash_e6=1)), run(events, fixed(1000, count=1))]
    assert runs[1][0].manifest["venue"]["config"] == {"haircut_bp": 5000}
    assert len({r[0].manifest_sha256 for r in runs}) == 4


def test_写出的清单与记录可核对且不覆盖旧运行(tmp_path):
    r, *_ = run([ev(1, 100, book((5000, 100)))])
    r.write(tmp_path / "a")
    assert hashlib.sha256((tmp_path / "a/manifest.json").read_bytes()).hexdigest() == r.manifest_sha256
    assert hashlib.sha256((tmp_path / "a/trace.jsonl").read_bytes()).hexdigest() == r.trace_sha256
    with pytest.raises(FileExistsError):
        r.write(tmp_path / "a")


def test_抖动由种子决定且不超过上限():
    lat = replace(LATENCY, jitter_ns=5 * MS)
    at = lambda seed: rows(run([ev(1, 100, book((5000, 100)))], cfg=config(latency=lat, seed=seed))[0], "arrival")[0]["at_ns"]  # noqa: E731
    got = [at(s) for s in range(8)]
    assert got == [at(s) for s in range(8)] and len(set(got)) > 1
    assert all(1050 * MS <= t <= 1055 * MS for t in got)


CHILD = """
import sys; sys.path[:0] = {path!r}
from test_replay_engine import *
r = run([ev(i, 900 + 37 * i, book((5000 + i, 40))) for i in range(9)], fixed(1000), config(end_ns=3000 * MS, latency=replace(LATENCY, jitter_ns=9 * MS)))[0]
print(json.dumps([r.manifest_sha256, r.trace_sha256]))
"""


def test_不同进程与散列种子得到相同结果():
    here = Path(__file__).parent
    code = CHILD.format(path=[str(here), str(here.parent / "src")])
    out = {subprocess.run([sys.executable, "-B", "-c", code], env={**os.environ, "PYTHONHASHSEED": s}, capture_output=True, text=True, check=True).stdout for s in "12"}
    assert len(out) == 1 and len(json.loads(out.pop())) == 2


# 接入盘口模块


def test_盘口变化转为交易所线事件():
    """盘口模块的 BookChange：book 为空即断档，cause 为原因。"""
    row = lambda **kw: SimpleNamespace(**{"exchange_precision_ns": MS, "cause": None, "earliest_ns": None, "settled_ns": None, **kw})  # noqa: E731
    changes = [row(seq=1, book=book((5000, 3)), exchange_at_ns=None, available_at_ns=9 * MS, evidence_id="a"),
               row(seq=2, book=None, cause="connection_closed", exchange_at_ns=20 * MS, available_at_ns=30 * MS, evidence_id="b")]  # fmt: skip
    a, b = book_events(MARKET, changes)
    assert (a.kind, a.payload.asks, a.exchange_at_ns, a.tier) == (Kind.BOOK, ((5000, 3),), None, Tier.V1)
    assert (b.kind, b.payload, b.source_seq) == (Kind.BOOK_INVALID, {"cause": "connection_closed"}, 2)
    assert a.stream == b.stream and a.stream != next(iter(book_events((ENV, "KXSYN-B"), changes))).stream


# 共享可见性查询经回放使用时的反例（G2-VIS-01、02、03）


def fact(order, value, name, ms, entity=(ENV, "signal", "S")):
    return Fact(entity, (order,), value, name, ms * MS, "V1", ms * MS)


def signal_run(facts, act=lambda a: None, end=1500):
    """每 100 毫秒查一次，返回运行结果与每次看到的答案。"""
    seen = {}

    def decide(clock, state, *_):
        a = state.as_of((ENV, "signal", "S"), max_age_ns=None)
        seen[clock.now_ns // MS] = (a.reason, a.evidence_id, a.related_evidence, a.value and a.value["levels"][0]["p"])
        act(a)
        return Decision.abstain(f"{a.reason}:{a.value and a.value['levels'][0]['p']}")

    sources = {"book": visible_books([]), "signal": FactTable(facts)}
    cfg = config(end_ns=end * MS, step_ns=100 * MS, inputs={"book": SHA, "signal": SHA})
    return run([], Script(decide), cfg, sources=sources)[0], seen


def test_修改源对象或返回值都不能改写历史与轨迹():
    source = {"levels": [{"p": 1}]}
    facts = [fact(1, source, "A", 900)]
    base, before = signal_run(facts)

    def tamper(a):
        source["levels"][0]["p"] = 99
        for write in (lambda: a.value.update(levels=()), lambda: a.value["levels"].append(1), lambda: a.value["levels"][0].__setitem__("p", 99)):
            with pytest.raises((AttributeError, TypeError)):
                write()

    again, after = signal_run(facts, tamper)
    assert before == after == dict.fromkeys(range(1000, 1500, 100), (None, "A", (), 1))
    assert base.trace_sha256 == again.trace_sha256


def test_冲突自触发时刻起生效并可追到双方_新版本解除_历史不回写():
    a, b = fact(1, {"levels": [{"p": 1}]}, "A", 1100), fact(1, {"levels": [{"p": 2}]}, "B", 1200)
    newer, repeat = fact(2, {"levels": [{"p": 3}]}, "C", 1300), fact(1, {"levels": [{"p": 2}]}, "B2", 1400)
    r, seen = signal_run([a, b, newer, repeat])
    assert seen == {1000: ("not_yet_available", None, (), None), 1100: (None, "A", (), 1), 1200: ("conflict", "B", ("A",), None),
                    1300: (None, "C", (), 3), 1400: (None, "C", (), 3)}  # fmt: skip
    only_a, _ = signal_run([a])
    until = lambda x: [t for t in x.trace if t["at_ns"] < 1200 * MS]  # noqa: E731
    assert until(r) == until(only_a)


def test_决策报价遇冲突时记录触发证据与对方证据():
    entity = (ENV, "book", MARKET[1])
    facts = [fact(1, book((5000, 1)), "A", 800, entity), fact(1, book((5100, 1)), "B", 900, entity)]
    r, *_ = run([], sources={"book": FactTable(facts)})
    q = rows(r, "arrival")[0]["decision_quote"]
    assert (q["reason"], q["evidence_id"], q["related_evidence"], q["yes_ask_e4"]) == ("conflict", "B", ["A"], None)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 1.0, True])
@pytest.mark.parametrize("name", ["start_ns", "end_ns", "step_ns", "seed"])
def test_配置中的时刻与种子只接受整数(name, bad):
    with pytest.raises(TypeError):
        config(**{name: bad})


@pytest.mark.parametrize("age", [float("nan"), float("inf"), 1.0, True])
def test_策略以非整数龄期查询时拒绝而不是得到答案(age):
    s = Script(lambda c, state, *_: Decision.abstain(str(state.as_of((ENV, "book", MARKET[1]), max_age_ns=age).ok)))
    r, *_ = run([ev(1, 100, book((5000, 1)))], s)
    assert rows(r, "decision")[0]["reason"].startswith("strategy_error:")


def test_可变枚举不能作为事实或载荷进入回放():
    class Loose(Enum):
        X = [1]

    with pytest.raises((TypeError, ValueError)):
        fact(1, {"levels": Loose.X}, "A", 900)
    with pytest.raises(TypeError):
        ev(1, 100, {"levels": Loose.X}, kind=Kind.TRADE)


def test_撮合到时仍不终结挂单则报错_不原地循环():
    class Stuck(StubVenue):
        def next_deadline_ns(self):
            return 1500 * MS

    with pytest.raises(ValueError, match="应已终结"):
        run([ev(1, 100, book((5000, 100)))], venue=Stuck())


def test_事件摘要的快速算法与逐层转换逐字节相同():
    @dataclass(frozen=True)
    class Payload:
        note: str
        price: Decimal
        side: TiePolicy
        nested: object

    odd = {"b": (1, (2, None, True)), "a": {"文": "换\n行\u2028", "d": Decimal("1E+3")}, "负": -(10**30)}
    rows = [ev(1, 100, book((5000, 100), (5100, 7))), ev(2, 200), ev(3, None, book(), seen=300), ev(4, 400, odd, kind=Kind.TRADE),
            ev(5, 500, Payload("引\"号", Decimal("0.10"), TiePolicy.ADVERSE_LAST, (1, ("二", None))), kind=Kind.TRADE), ev(6, 600, tier=Tier.V3)]  # fmt: skip
    assert Tally(rows).row() == {"count": 6, "kinds": {"book": 2, "book_invalid": 2, "trade": 2}, "sha256": sha256(lines(plain(e) for e in rows))}
    assert run(rows[:3])[0].manifest["streams"] == {"ws": Tally(rows[:3]).row()}


def spanned(e, earliest=None, settled=None):
    """补上由来源给出的时刻范围；这里的来源时间不倒退，范围即精度区间。"""
    return replace(e, earliest_ns=e.exchange_at_ns if earliest is None else earliest * MS, settled_ns=e.exchange_at_ns + MS if settled is None else settled * MS)


def ladder(stream, entity, start, n=400):
    """每 7 毫秒一条，与请求到达时刻反复同刻。"""
    return [spanned(ev(i, start + 7 * i, book((5000 + 100 * (i % 3), 50 + i % 5)), stream=stream, entity=entity)) for i in range(n)]


@pytest.mark.parametrize("policy", TiePolicy)
def test_边读边放与一次读入逐字节相同_且只提前读到当前时刻(policy):
    other = (ENV, "KXSYN-B")
    a, b = ladder("a", MARKET, 100), ladder("b", other, 103)
    small = [ev(1, 900, book((5000, 3)), stream="c"), ev(2, 1050, book((5100, 9)), stream="c"), ev(3, 1500, kind=Kind.RESULT, payload={"r": 1}, stream="c")]
    read = []

    def reading(rows):
        for e in rows:
            read.append(e.exchange_at_ns)
            yield e

    class Watching(StubVenue):
        """每次被调用时，来源至多比当前时刻多读一条。"""

        def on_event(self, event, at_ns):
            assert sum(t > at_ns for t in read) <= 2
            return super().on_event(event, at_ns)

    plan = lambda: FixedIntents({t * MS: (buy(intent_id=f"i{t}"),) for t in range(1000, 2000, 100)}, config(end_ns=2000 * MS, step_ns=100 * MS).decision_times())  # noqa: E731
    cfg = config(end_ns=2000 * MS, step_ns=100 * MS, tie_policy=policy)
    books = {"book": visible_books([*a, *b])}
    whole = replay(cfg, [*b, *small, *a], books, plan(), StubVenue(), StubAccount())
    fed = replay(cfg, small, books, plan(), Watching(), StubAccount(), feeds=[Feed("b", other, reading(b)), Feed("a", MARKET, reading(a))])
    assert (fed.trace, fed.stats, fed.outcome_sha256) == (whole.trace, whole.stats, whole.outcome_sha256)
    assert whole.stats["tied_arrivals"] == 3 and fed.manifest["event_count"] == 803
    assert {k: v for k, v in fed.manifest.items() if k != "venue"} == {k: v for k, v in whole.manifest.items() if k != "venue"}


@pytest.mark.parametrize("bad", [
    lambda r: [r[1], r[0]],  # 序号倒退
    lambda r: [r[0], replace(r[1], earliest_ns=None, settled_ns=None)],
    lambda r: [r[0], replace(r[1], stream="z")],
    lambda r: [r[0], replace(r[1], entity=(ENV, "KXSYN-B"))],
    lambda r: [r[0], spanned(r[1], 50, 60)],  # 范围倒退
    lambda r: [r[0], replace(r[1], kind=Kind.RESULT, payload={})],
])  # fmt: skip
def test_流式来源不合约定即终止(bad):
    rows = ladder("a", MARKET, 100, 2)
    with pytest.raises(ValueError):
        replay(config(), [], {"book": visible_books(rows)}, NeverTrade(), StubVenue(), StubAccount(), feeds=[Feed("a", MARKET, bad(rows))])


def test_流式来源不得与其他来源同名或属于别的环境():
    rows = ladder("a", MARKET, 100, 2)
    go = lambda events, *feeds: replay(config(), events, {"book": visible_books(rows)}, NeverTrade(), StubVenue(), StubAccount(), feeds=feeds)  # noqa: E731
    for events, feeds in ((rows, [Feed("a", MARKET, rows)]), ([], [Feed("a", MARKET, rows)] * 2), ([], [Feed("a", ("demo", "KXSYN-A"), rows)])):
        with pytest.raises(ValueError):
            go(events, *feeds)


# G4-STREAM-01：清单写运行前的设定


@pytest.mark.parametrize("fed", [False, True])
def test_组件在运行中改动自己的配置时清单仍写初值(fed):
    """两组阈值跨过同一信号，结束时都清成同样的内容：决策不同，清单也必须不同，且按清单的初值能重跑出原轨迹。"""

    class Threshold:
        strategy_id = "threshold"

        def __init__(self, limit_e4):
            self.version, self.config = "1", {"rule": {"limits": [limit_e4]}}

        def decide(self, clock, state, account, params):
            ask = state.as_of((ENV, "book", MARKET[1]), max_age_ns=None).value.asks[0][0]
            hit = ask <= self.config["rule"]["limits"][0]
            self.config["rule"]["limits"][0], self.version, self.strategy_id = 0, "reset", "reset"
            return Decision.submit(buy()) if hit else Decision.abstain("too_high")

    class Drifting:
        """撮合与账户同样在被调用时改动配置。"""

        def __init__(self, inner, n):
            self.inner, self.config = inner, {"nested": {"n": [n]}}

        def __getattr__(self, name):
            self.config["nested"]["n"][0] = 0
            return getattr(self.inner, name)

    def go(limit, n=1):
        events = [spanned(ev(1, 100, book((5000, 100))))]
        given = {"events": [], "feeds": [Feed("ws", MARKET, iter(events))]} if fed else {"events": events}
        books = {"book": visible_books(events)}
        return replay(config(), sources=books, strategy=Threshold(limit), venue=Drifting(StubVenue(), n), account=Drifting(StubAccount(), n), **given)

    low, high = go(4900), go(5100)
    assert [rows(r, "decision")[0]["reason"] for r in (low, high)] == ["too_high", None]
    assert [r.manifest["strategy"] for r in (low, high)] == [{"id": "threshold", "version": "1", "config": {"rule": {"limits": [n]}}} for n in (4900, 5100)]
    assert low.manifest_sha256 != high.manifest_sha256
    assert all(high.manifest[k]["config"] == {"nested": {"n": [1]}} for k in ("venue", "account"))
    again = go(high.manifest["strategy"]["config"]["rule"]["limits"][0], high.manifest["venue"]["config"]["nested"]["n"][0])
    assert (again.manifest_sha256, again.trace_sha256) == (high.manifest_sha256, high.trace_sha256)


# G4-STREAM-02：同窗长串的缓存有上限


def crowd(n, start=1000, settled=1200):
    """n 条递增序号共用一个盖住请求到达时刻的范围，其后接一条普通行情。"""
    same = [spanned(ev(i, start, book((5000 + 100 * (i % 3), 50 + i % 5)), seen=900), start, settled) for i in range(1, n + 1)]
    return [spanned(ev(0, 100, book((5000, 80)))), *same, *(spanned(ev(n + 1 + k, 1300 + 10 * k, book((5000, 80)))) for k in range(200))]


@pytest.mark.parametrize("policy", TiePolicy)
def test_同窗长串与重复到达_限额内与一次读入相同且每条只生效一次(policy):
    events, taken = crowd(40), []

    class Watching(StubVenue):
        def on_event(self, event, at_ns):
            taken.append(event.source_seq)
            return super().on_event(event, at_ns)

    times = dict(start_ns=1000 * MS, end_ns=1100 * MS, step_ns=20 * MS, tie_policy=policy, max_undecided=41)
    plan = lambda: FixedIntents({t * MS: (buy(intent_id=f"i{t}"),) for t in (1000, 1020, 1040)}, range(1000 * MS, 1100 * MS, 20 * MS))  # noqa: E731
    go = lambda given, feeds: replay(config(**times), given, {"book": visible_books(events)}, plan(), Watching(), StubAccount(), feeds=feeds)  # noqa: E731
    whole, fed = go(events, []), go([], [Feed("ws", MARKET, iter(events))])
    assert taken == [*range(241)] * 2
    assert (whole.manifest_sha256, whole.trace_sha256, whole.stats) == (fed.manifest_sha256, fed.trace_sha256, fed.stats)
    assert fed.stats["tied_arrivals"] == 3 and fed.stats["peak_buffered"] == 41  # 同窗 40 条，加用来判断读到头的一条


@pytest.mark.parametrize("fed", [False, True])
@pytest.mark.parametrize("policy", TiePolicy)
def test_同窗长串超过限额时明确失败_至多读到限额(policy, fed):
    events, read = crowd(40), []

    def reading():
        for e in events:
            read.append(e)
            yield e

    given = ([], [Feed("ws", MARKET, reading())]) if fed else (events, [])
    with pytest.raises(TooManyUndecided, match="ws.*40"):
        replay(config(max_undecided=40, tie_policy=policy), given[0], {"book": visible_books(events)}, fixed(1000), StubVenue(), StubAccount(), feeds=given[1])
    assert not fed or len(read) == 42  # 首条早已生效，缓存 40 条，再读一条时拒绝


def test_没有同窗长串时缓存不随条数增长():
    peaks = {n: run(ladder("ws", MARKET, 100, n), cfg=config(end_ns=2000 * MS))[0].stats["peak_buffered"] for n in (300, 3000)}
    assert peaks[300] == peaks[3000] <= 2


@pytest.mark.parametrize("bad", [0, -1, 1.0, True, None])
def test_缓存限额须为正整数(bad):
    with pytest.raises((TypeError, ValueError)):
        config(max_undecided=bad)


# G4-STREAM-05：外来清单与事件的类型


@pytest.mark.parametrize("name", ["stream", "evidence_id"])
@pytest.mark.parametrize("bad", [1.5, 7, True, b"x", ("a",)])
def test_来源与证据标识只接受文本(name, bad):
    with pytest.raises(TypeError):
        replace(ev(1, 100), **{name: bad})


ROW = {"count": 1, "kinds": {"book": 1}, "sha256": "a" * 64}


@pytest.mark.parametrize("row", [
    {**ROW, "count": True}, {**ROW, "kinds": {"book": True}}, {**ROW, "count": 1.0}, {**ROW, "count": 0, "kinds": {}}, {**ROW, "count": 0, "kinds": {"book": 0}},
    {**ROW, "count": -1, "kinds": {"book": -1}}, {**ROW, "kinds": {"book": 2, "trade": -1}}, {**ROW, "kinds": {"candle": 1}}, {**ROW, "kinds": [["book", 1]]},
    {**ROW, "sha256": "A" * 64}, {**ROW, "sha256": "a" * 63}, {**ROW, "sha256": 7}, {**ROW, "extra": 1},
    {"count": 1, "kinds": {"book": 1}}, {"count": 1, "sha256": "a" * 64}, {"kinds": {"book": 1}, "sha256": "a" * 64}, None, [],
])  # fmt: skip
def test_来源一节的类型不对时指明问题而不是抛出别的错误(row):
    """汇总、总数都按改后的内容重算，只有类型或字段不对。"""
    good = run([ev(1, 100, book((5000, 100)))])[0].manifest
    assert manifest_problem(good) is None and manifest_problem({**good, "streams": {"ws": ROW}, "events_sha256": digest({"ws": ROW})}) is None
    streams = {"ws": row}
    count = row["count"] if isinstance(row, dict) and "count" in row else 1
    try:
        summed = digest(streams)
    except TypeError:  # 浮点等本就不能求摘要
        summed = "0" * 64
    assert "来源" in manifest_problem({**good, "streams": streams, "events_sha256": summed, "event_count": count})


@pytest.mark.parametrize("change", [{"streams": None}, {"streams": []}, {"streams": {7: ROW}}, {"event_count": True}, {"tie_policy": []}, {"stream_order": None}])
def test_清单缺字段或整节类型不对时同样指明问题(change):
    good = run([ev(1, 100, book((5000, 100)))])[0].manifest
    assert manifest_problem({**good, **change})
    for name in change:
        assert manifest_problem({k: v for k, v in good.items() if k != name})
    assert manifest_problem({k: v for k, v in good.items() if k != "events_sha256"}) and manifest_problem([]) and manifest_problem(None)
