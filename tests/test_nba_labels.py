"""NBA 结算标签：由留存到标签库，再按截止时刻读取。全部为合成数据。"""

import json
import os
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import replace

import pytest

from kqr.catalog.settlements import SettlementTable
from kqr.core.canonical import sha256
from kqr.data import store, vault
from kqr.data.hindsight import known_by
from kqr.data.store import Dataset
from kqr.data.vault import Vault, write_labels
from kqr.nba import scenario
from kqr.nba.__main__ import _staged, main
from kqr.nba.labels import labels, pairs, relevant, summary
from kqr.nba.synthetic import APPROVED, ENV, HOUR, T0, Pages, event, iso, pair_markets

A, C, E = map(event, ("AAABBB", "CCCDDD", "EEEFFF"))
NIGHT = T0 + 16 * HOUR


@pytest.fixture(scope="module")
def universe(tmp_path_factory):
    out = {}
    for task in ("game", "slate"):
        root = tmp_path_factory.mktemp("nba") / task
        assert main(["dataset", "--task", task, "--synthetic", "--out", str(root)]) == 0
        out[task] = tuple(Dataset(root).universe())
    return out


def listed():
    return Pages().markets(T0, [m for p in ("AAABBB", "CCCDDD", "EEEFFF") for m in pair_markets(p)])


def results(pages, at, pair, *values, path="/markets", event_ticker=None, settled=None):
    """values 依次为客队、主队市场的支付，空为尚无结果。"""
    kind = {None: "", "1.0000": "yes", "0.0000": "no"}
    rows = [{**m, "event_ticker": event_ticker or m["event_ticker"], "status": "finalized", "result": kind.get(v, "scalar"), "settlement_value_dollars": v, "settlement_ts": v and iso(settled or at), "updated_time": iso(at)} for m, v in zip(pair_markets(pair), values, strict=True)]
    return pages.page(at, path, {"markets": rows, "cursor": ""}, series_ticker="x")


def frame(pages, at, ticker, seq, value):
    raw = json.dumps({"type": "market_lifecycle_v2", "sid": 1, "seq": seq, "sending_ts_ms": at // 10**6, "msg": {"market_ticker": ticker, "event_type": "determined", "result": {"1.0000": "yes", "0.0000": "no"}.get(value, "scalar"), "settlement_value": value, "determination_ts": at // 10**9}})
    return pages.add(at, "ws_frame", raw=raw, raw_sha256=sha256(raw), connection_instance_id="c")


def convert(pages, universe):
    rows, states = labels(relevant(pages.rows), ENV, universe)
    return rows, {k.split("-", 1)[1][7:]: v for k, (v, _) in states.items()}


def test_单场与赛日取得同一批标签并按截止时刻读取(tmp_path, universe):
    p = results(results(results(listed(), NIGHT, "AAABBB", "1.0000", "0.0000"), NIGHT + HOUR, "CCCDDD", "0.0000", "1.0000"), NIGHT + 60 * HOUR, "EEEFFF", "0.4600", "0.5400")
    rows, states = convert(p, universe["game"])
    assert rows == convert(p, universe["slate"])[0] and len(rows) == 6
    assert states == {"AAABBB-AAA": "usable", "AAABBB-BBB": "usable", "CCCDDD-CCC": "usable", "CCCDDD-DDD": "usable", "EEEFFF-EEE": "scalar", "EEEFFF-FFF": "scalar"}
    write_labels(tmp_path / "l", rows)
    first_vault = Vault(tmp_path / "l", universe["game"])
    first = {r.event_tickers[0]: r.sample.sample_id for r in universe["game"] if r.selected}
    assert first_vault.known_at(first.values()) == {first[A]: NIGHT, first[C]: NIGHT + HOUR, first[E]: NIGHT + 60 * HOUR}
    got = first_vault.scorer(NIGHT)([first[A], first[C]])
    assert [x.result for x in got[first[A]]] == ["no", "yes"] and first[C] not in got  # 市场次序随样本，先主队后客队
    slate = Vault(tmp_path / "l", universe["slate"])
    day = next(r for r in universe["slate"] if r.selected)
    last = max(NIGHT if e == A else NIGHT + HOUR if e == C else NIGHT + 60 * HOUR for e in day.event_tickers)
    assert slate.known_at([day.sample.sample_id]) == {day.sample.sample_id: last} and slate.scorer(last - 1)([day.sample.sample_id]) == {}


def test_齐全须恰有两个市场_没有挂牌或只见一侧的不计(universe):
    rows, states = convert(results(results(listed(), NIGHT, "AAABBB", "1.0000", "0.0000"), NIGHT, "CCCDDD", "0.0000", "1.0000"), universe["game"])
    for kept, want in ((2, 2), (1, 1), (0, 1)):  # A 场在全集里留下几个市场
        some = [replace(r, tickers=tuple(sorted(r.tickers)[:kept]), excluded="market_not_open", excluded_known_at_ns=r.sample.decision_time_ns) if r.event_tickers == (A,) else r for r in universe["game"]]
        got = summary(rows, {}, some, lambda ids: {})["games"]
        assert got == {"all": 3, "paired": want, "paired_formal": want}


def test_未入样的比赛同样取标签(universe):
    assert any(r.excluded for r in universe["game"]) and set(pairs(universe["game"])) == {A, C, E} and all(len(t) == 2 for t in pairs(universe["game"]).values())


def flip(pages, steps):
    """steps 为（小时, 队, 支付），依次以帧给出。"""
    for n, (h, team, value) in enumerate(steps, 1):
        frame(pages, NIGHT + h * HOUR, f"{A}-{team}", n, value)
    return pages


KINDS = ("fixture", "listing", "lifecycle")  # 全集来自前两类，标签来自后两类
YES, NO, FAIR = "1.0000", "0.0000", "0.4600"
REVERSED = [(0, "AAA", YES), (0, "BBB", NO), (1, "AAA", NO), (2, "BBB", YES)]  # 一是一否，都为否，再更正为一否一是


@pytest.mark.parametrize("values", [(YES, YES), (NO, NO), (FAIR, YES)])
def test_首次给出就相冲的自始停用_不影响其余各场(universe, values):
    p = results(results(listed(), NIGHT, "AAABBB", *values), NIGHT, "CCCDDD", NO, YES)
    rows, states = convert(p, universe["game"])
    assert [(r.ticker, r.revision, r.result, r.reason) for r in rows if r.event_ticker == A] == [(f"{A}-{t}", 0, None, "pair_conflict") for t in ("AAA", "BBB")]
    assert sum(r.event_ticker == C and r.result is not None for r in rows) == 2 and [states[f"AAABBB-{t}"] for t in ("AAA", "BBB")] == ["pair_conflict"] * 2


def scored(tmp_path, universe, rows, at):
    """(切分用的可知时刻不晚于 at 的样本, 该截止可评分的标签)，即训练与评分两处的分母。"""
    root = tmp_path / f"v{len(list(tmp_path.iterdir()))}"
    write_labels(root, rows)
    v, ids = Vault(root, universe), [r.sample.sample_id for r in universe if r.selected]
    return {i for i, t in v.known_at(ids).items() if t is not None and t <= at}, v.scorer(at)(ids)


@pytest.mark.parametrize("task", ["game", "slate"])
@pytest.mark.parametrize("steps", [REVERSED, [(0, "AAA", YES), (0, "BBB", YES), (2, "BBB", NO)], [(0, "AAA", FAIR), (1, "BBB", YES), (2, "BBB", FAIR)]], ids=["更正途中相冲", "首次就相冲", "比例与胜负相冲"])
def test_冲突期间停用_更正后恢复_截短留存不改变此前的标签与分母(tmp_path, universe, task, steps):
    rest = lambda p: results(results(p, NIGHT, "CCCDDD", NO, YES), NIGHT, "EEEFFF", YES, NO)  # noqa: E731
    full, _ = convert(rest(flip(listed(), steps)), universe[task])
    seen = []
    for h in range(4):
        at = NIGHT + h * HOUR
        cut, _ = convert(type("P", (), {"rows": [r for r in rest(flip(listed(), steps)).rows if r["received_at_ns"] <= at]}), universe[task])
        assert cut == tuple(r for r in full if r.available_at_ns <= at)
        got = scored(tmp_path, universe[task], full, at)
        assert got == scored(tmp_path, universe[task], cut, at)
        seen.append({x.ticker[-3:]: x.result for labels_ in got[1].values() for x in labels_ if x.ticker.startswith(A)})
    last = {"AAA": "no", "BBB": "yes"} if steps is REVERSED else {"AAA": "yes", "BBB": "no"} if steps[0][2] == YES else {"AAA": "scalar", "BBB": "scalar"}
    assert seen == [{"AAA": "yes", "BBB": "no"} if steps is REVERSED else {}, {}, last, last]


def test_冲突链上每行的修订号_原因与证据(universe):
    rows, states = convert(flip(listed(), REVERSED), universe["game"])
    assert [(r.ticker[-3:], (r.available_at_ns - NIGHT) // HOUR, r.revision, r.result, r.reason) for r in rows] == [
        (t, h, h, v, None if v else "pair_conflict") for t, chain in (("AAA", ("yes", None, "no")), ("BBB", ("no", None, "yes"))) for h, v in enumerate(chain)
    ]
    stop, resumed = rows[1], rows[2]
    assert set(stop.evidence_ids) == set(rows[4].evidence_ids) and len(set(resumed.evidence_ids) - set(stop.evidence_ids)) == 1 and states["AAABBB-AAA"] == "not_final"


def cite(rows, team, at):
    """该侧截至 at 的评分证据。"""
    return known_by([r for r in rows if r.ticker == f"{A}-{team}"], at).label().evidence_id


@pytest.mark.parametrize("task", ["game", "slate"])
@pytest.mark.parametrize("steps, own", [
    (REVERSED, {"AAA": 2, "BBB": 3}),
    ([(0, "BBB", NO), (0, "AAA", YES), (1, "BBB", YES), (2, "AAA", NO)], {"AAA": 3, "BBB": 2}),
    ([(0, "AAA", YES), (1, "BBB", YES), (2, "BBB", NO)], {"AAA": 0, "BBB": 2}),
], ids=["甲先更正", "乙先更正", "甲侧始终未变"])  # fmt: skip
def test_恢复后两侧的评分证据各是自己的结果(tmp_path, universe, task, steps, own):
    make = lambda: results(results(flip(listed(), steps), NIGHT, "CCCDDD", NO, YES), NIGHT, "EEEFFF", YES, NO)  # noqa: E731
    p, at = make(), NIGHT + 2 * HOUR
    frames = [r["raw_ref"] for r in p.rows if r["kind"] == "ws_frame"]
    rows, _ = convert(p, universe[task])
    p.rows = [r for r in p.rows if r["received_at_ns"] <= at]
    for some in (rows, convert(p, universe[task])[0]):
        got = {x.ticker[-3:]: x for labels_ in scored(tmp_path, universe[task], some, at)[1].values() for x in labels_ if x.ticker.startswith(A)}
        assert {t: x.evidence_id for t, x in got.items()} == {t: frames[n] for t, n in own.items()} and {x.available_at_ns for x in got.values()} == {at}
        last = [known_by([r for r in some if r.ticker == f"{A}-{t}"], at) for t in ("AAA", "BBB")]
        assert all(set(r.evidence_ids) >= set(frames[-3:]) for r in last)  # 停用与恢复的依据仍在


def test_同一页恢复的两侧以该页为首条证据(universe):
    p = results(flip(listed(), REVERSED[:3]), NIGHT + 2 * HOUR, "AAABBB", NO, YES)
    rows, _ = convert(p, universe["game"])
    frames = [r["raw_ref"] for r in p.rows if r["kind"] == "ws_frame"]
    assert cite(rows, "BBB", NIGHT + 2 * HOUR) == p.rows[-1]["raw_ref"] and cite(rows, "AAA", NIGHT + 2 * HOUR) in (frames[2], p.rows[-1]["raw_ref"])


def test_停用期间撤回一侧不算消除矛盾_恢复后补齐结算时刻仍是同一修订(universe):
    p = flip(listed(), [(0, "AAA", YES), (0, "BBB", YES)])
    results(p, NIGHT + HOUR, "AAABBB", YES, None)
    assert {r.reason for r in convert(p, universe["game"])[0]} == {"pair_conflict"}
    flip_back = frame(p, NIGHT + 2 * HOUR, f"{A}-BBB", 3, NO)
    results(flip_back, NIGHT + 3 * HOUR, "AAABBB", YES, NO)
    rows, states = convert(flip_back, universe["game"])
    assert [(r.revision, r.observation, r.result, r.settled_at_ns is not None) for r in rows if r.ticker.endswith("BBB")] == [(0, 0, None, False), (1, 0, "no", False), (1, 1, "no", True)]
    assert states["AAABBB-AAA"] == states["AAABBB-BBB"] == "usable"


def test_只知一侧时不算矛盾也不推断另一侧(universe):
    rows, states = convert(results(listed(), NIGHT, "AAABBB", "1.0000", None), universe["game"])
    assert [(r.ticker, r.result) for r in rows] == [(f"{A}-AAA", "yes")] and states["AAABBB-BBB"] == "not_settled"


def test_两侧同时更正的照常另立修订(universe):
    rows, _ = convert(results(results(listed(), NIGHT, "AAABBB", YES, NO), NIGHT + HOUR, "AAABBB", NO, YES), universe["game"])
    assert [(r.ticker[-3:], r.revision, r.result) for r in rows] == [("AAA", 0, "yes"), ("AAA", 1, "no"), ("BBB", 0, "no"), ("BBB", 1, "yes")]


def test_帧按解析后的类型取_转义写法的更正同样生效(universe):
    made = []
    for escape in (False, True):
        p = flip(listed(), [(0, "AAA", YES), (0, "BBB", NO), (1, "AAA", NO), (1, "BBB", YES)])
        for r in p.rows[-2:] if escape else ():
            r["raw"] = r["raw"].replace("market_lifecycle_v2", "market\\u005flifecycle\\u005fv2")
            r["raw_sha256"] = sha256(r["raw"])
        made.append(convert(p, universe["game"])[0])
    assert made[0] == made[1] and [r.result for r in made[1]] == ["yes", "no", "no", "yes"]


def other(pages, at, seq, kind, **msg):
    raw = json.dumps({"type": kind, "sid": 1, "seq": seq, "sending_ts_ms": at // 10**6, "msg": msg})
    return pages.add(at, "ws_frame", raw=raw, raw_sha256=sha256(raw), connection_instance_id="c")


def test_不相干的帧不留_提到类型名称也不算_事件帧留给结算表查撞号(universe):
    p = flip(listed(), REVERSED[:2])
    was, n = convert(p, universe["game"]), len(list(relevant(p.rows)))
    other(p, NIGHT + HOUR, 1, "orderbook_delta", note="market_lifecycle_v2 \u00e9")
    p.add(NIGHT + HOUR, "ws_frame", raw='"market_lifecycle_v2"', raw_sha256="x", connection_instance_id="c")
    p.add(NIGHT + HOUR, "ws_frame", raw='{"type": "market_lifecycle_v2"', raw_sha256="y", connection_instance_id="c")
    assert len(list(relevant(p.rows))) == n and convert(p, universe["game"]) == was
    other(p, NIGHT + HOUR, 99, "event_lifecycle", event_ticker="SYN-F", series_ticker="SYN")
    assert len(list(relevant(p.rows))) == n + 1 and convert(p, universe["game"]) == was


@pytest.mark.skipif(not hasattr(SettlementTable, "disputed_at"), reason="结算表尚不核对事件帧的帧键，见 #121")
@pytest.mark.parametrize("event_first", [True, False])
def test_事件帧与结果帧撞号即停用_与到达先后无关(tmp_path, universe, event_first):
    p = listed()
    steps = [lambda at: other(p, at, 1, "event_lifecycle", event_ticker="SYN-F", series_ticker="SYN"), lambda at: frame(p, at, f"{A}-AAA", 1, YES)]
    for h, step in enumerate(steps if event_first else steps[::-1]):
        step(NIGHT + h * HOUR)
    frame(p, NIGHT, f"{A}-BBB", 2, NO)
    rows, states = convert(p, universe["game"])
    assert states["AAABBB-AAA"] in ("not_settled", "conflict") and scored(tmp_path, universe["game"], rows, NIGHT + 9 * HOUR)[1] == {}


def test_盘口录制的帧与轻量留存的页合用_重复给出的结果只算一次(universe):
    p = frame(frame(listed(), NIGHT, f"{A}-AAA", 1, "1.0000"), NIGHT, f"{A}-BBB", 2, "0.0000")
    p.add(NIGHT, "ws_frame", raw=json.dumps({"type": "orderbook_delta", "sid": 2, "seq": 1, "msg": {}}), raw_sha256="x", connection_instance_id="c")
    results(results(p, NIGHT + HOUR, "AAABBB", "1.0000", "0.0000"), NIGHT + 2 * HOUR, "AAABBB", "1.0000", "0.0000", settled=NIGHT + HOUR)
    assert sum(r["kind"] == "ws_frame" for r in relevant(p.rows)) == 2
    rows, _ = convert(p, universe["game"])
    assert {r.revision for r in rows} == {0} and min(r.available_at_ns for r in rows) == NIGHT and max(r.available_at_ns for r in rows) == NIGHT + HOUR


def test_回补的结果没有可见时刻_只在探索时可用(tmp_path, universe):
    rows, states = convert(results(listed(), NIGHT, "AAABBB", "1.0000", "0.0000", path="/historical/markets"), universe["game"])
    assert {r.tier for r in rows} == {"V3"} and states["AAABBB-AAA"] == "usable"
    write_labels(tmp_path / "l", rows)
    v, i = Vault(tmp_path / "l", universe["game"]), next(r.sample.sample_id for r in universe["game"] if r.event_tickers == (A,))
    assert v.known_at([i]) == {i: None} and v.known_at([i], exploratory=True) == {i: NIGHT + HOUR}


def test_回补不改变正式结果_与前向记录相冲的不写(tmp_path, universe):
    base, _ = convert(results(listed(), NIGHT, "AAABBB", YES, NO), universe["game"])
    for values in ((NO, YES), (YES, YES), (YES, NO)):
        rows, _ = convert(results(results(listed(), NIGHT, "AAABBB", YES, NO), NIGHT + HOUR, "AAABBB", *values, path="/historical/markets"), universe["game"])
        assert tuple(r for r in rows if r.tier != "V3") == base and scored(tmp_path, universe["game"], rows, 2**62) == scored(tmp_path, universe["game"], base, 2**62)
    for value, state in ((YES, "backfill_disagrees"), (NO, "usable")):  # 只有一侧有前向记录
        p = results(frame(listed(), NIGHT, f"{A}-AAA", 1, YES), NIGHT + HOUR, "AAABBB", YES, value, path="/historical/markets")
        rows, states = convert(p, universe["game"])
        assert [r.result for r in rows if r.tier != "V3"] == ["yes"] and states["AAABBB-BBB"] == state and scored(tmp_path, universe["game"], rows, 2**62)[1] == {}


def test_停用期间回补不得恢复(universe):
    p = results(flip(listed(), REVERSED[:3]), NIGHT + 2 * HOUR, "AAABBB", NO, YES, path="/historical/markets")
    rows, _ = convert(p, universe["game"])
    assert {r.ticker: r.reason for r in rows} == {f"{A}-AAA": "pair_conflict", f"{A}-BBB": "pair_conflict"} and {r.tier for r in rows} == {"V1"}


def test_事件归属一开始就与样本全集不符的不写(universe):
    p = results(Pages(), NIGHT, "AAABBB", YES, NO, event_ticker=C)
    rows, states = convert(p, universe["game"])
    assert rows == () and states["AAABBB-AAA"] == "event_conflict"


@pytest.mark.parametrize("task", ["game", "slate"])
def test_归属后来矛盾的自那时起停用_此前的标签与分母不变(tmp_path, universe, task):
    p = results(results(results(listed(), NIGHT, "AAABBB", YES, NO), NIGHT, "CCCDDD", NO, YES), NIGHT, "EEEFFF", YES, NO)
    was, _ = convert(p, universe[task])
    rows, states = convert(results(p, NIGHT + HOUR, "AAABBB", YES, NO, event_ticker=C), universe[task])
    assert tuple(r for r in rows if r.available_at_ns <= NIGHT) == was and states["AAABBB-AAA"] == "event_conflict"
    before, after = (scored(tmp_path, universe[task], rows, NIGHT + h * HOUR) for h in (0, 1))
    assert before == scored(tmp_path, universe[task], was, NIGHT) and before[0] == after[0] and len(after[1]) == len(before[1]) - 1


def test_特征一侧不载入标签模块():
    code = "import sys, kqr.nba.dataset, kqr.nba.__main__; assert not {'kqr.data.hindsight', 'kqr.data.vault', 'kqr.nba.labels'} & sys.modules.keys()"
    assert subprocess.run([sys.executable, "-c", code], env={"PYTHONPATH": os.pathsep.join(sys.path)}).returncode == 0


def test_命令写出标签并报告各市场现状(tmp_path, capsys):
    data, out = str(tmp_path / "data"), tmp_path / "labels"
    assert main(["dataset", "--task", "slate", "--synthetic", "--out", data]) == 0
    capsys.readouterr()
    assert main(["labels", "--dataset", data, "--synthetic", "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out) == {"labels": 6, "targets": 0, "markets": {"scalar": 2, "usable": 4}, "tiers": {"V1": 6}, "games": {"all": 3, "paired": 3, "paired_formal": 3}, "samples": {"selected": 1, "scorable": 1}}
    for bad in (["--synthetic", "--out", str(out)], ["--out", str(tmp_path / "new")], ["--synthetic", "--data-dir", "x", "--out", str(tmp_path / "new")]):
        with pytest.raises(SystemExit):
            main(["labels", "--dataset", data, *bad])


@pytest.mark.parametrize("states, kinds, code", [
    ({"local_use": "allowed", "store": "allowed"}, KINDS, 0), ({"local_use": "allowed", "store": "allowed", "training": "denied"}, KINDS, 0), ({"local_use": "allowed"}, KINDS, 1),
    ({"store": "allowed"}, KINDS, 1), ({"local_use": "allowed", "store": "allowed"}, ("fixture", "listing"), 1), ({"local_use": "allowed", "store": "allowed"}, ("fixture", "lifecycle"), 1),
    ({"local_use": "allowed", "store": "allowed"}, ("listing", "lifecycle"), 1),
])  # fmt: skip
def test_由留存写标签须先有全集与标签各来源的许可(tmp_path, monkeypatch, states, kinds, code):
    """两个留存目录合用，帧与页各在一处。"""
    data, f, opened = tmp_path / "data", tmp_path / "licenses.json", []
    assert main(["dataset", "--task", "game", "--synthetic", "--out", str(data)]) == 0
    f.write_text(json.dumps({k: {**states, "basis": "合成数据"} for k in kinds}), encoding="utf-8")
    both = results(frame(frame(listed(), NIGHT, f"{A}-AAA", 1, "1.0000"), NIGHT, f"{A}-BBB", 2, "0.0000"), NIGHT + HOUR, "AAABBB", "1.0000", "0.0000").rows

    class Reader:
        def __init__(self, root):
            opened.append(root.name)
            self.kind = {"light": "rest_page", "book": "ws_frame"}[root.name]

        def records(self):
            return (r for r in both if r["kind"] == self.kind)

    monkeypatch.setattr("kqr.ingest.segments.SegmentReader", Reader)
    out = tmp_path / "labels"
    assert main(["labels", "--dataset", str(data), "--data-dir", "light", "--data-dir", "book", "--licenses", str(f), "--out", str(out)]) == code
    assert out.exists() == (not code) and opened == ([] if code else ["light", "book"])


@pytest.mark.parametrize("make, games, tiers", [
    (lambda: results(listed(), NIGHT, "AAABBB", YES, NO), {"all": 3, "paired": 1, "paired_formal": 1}, {"V1": 2}),
    (lambda: results(listed(), NIGHT, "AAABBB", YES, NO, path="/historical/markets"), {"all": 3, "paired": 1, "paired_formal": 0}, {"V3": 2}),
    (lambda: results(listed(), NIGHT, "AAABBB", YES, None), {"all": 3, "paired": 0, "paired_formal": 0}, {"V1": 1}),
    (lambda: flip(listed(), REVERSED[:3]), {"all": 3, "paired": 0, "paired_formal": 0}, {"V1": 2}),
], ids=["两侧前向", "纯回补", "仅一侧", "冲突未解"])  # fmt: skip
def test_等级_齐全场数与正式可评分数分列_后者为零即返回三(tmp_path, monkeypatch, capsys, make, games, tiers):
    data, f, pages = tmp_path / "data", tmp_path / "licenses.json", make()
    assert main(["dataset", "--task", "game", "--synthetic", "--out", str(data)]) == 0
    f.write_text(json.dumps({k: {"local_use": "allowed", "store": "allowed", "basis": "合成数据"} for k in KINDS}), encoding="utf-8")
    monkeypatch.setattr("kqr.ingest.segments.SegmentReader", lambda root: type("R", (), {"records": lambda self: iter(pages.rows)})())
    capsys.readouterr()
    code = main(["labels", "--dataset", str(data), "--data-dir", "light", "--licenses", str(f), "--out", str(tmp_path / "out")])
    got = json.loads(capsys.readouterr().out)
    assert (got["games"], got["tiers"], got["samples"]["scorable"]) == (games, tiers, games["paired_formal"]) and code == (0 if games["paired_formal"] else 3)


def prod(rows):
    """标作生产的合成记录，用来走一遍非合成的路径。内容仍全部虚构。"""
    return [{**r, "environment": "prod"} for r in rows]


@pytest.mark.parametrize("task", ["game", "slate"])
@pytest.mark.parametrize("gone", ["fixture", "lifecycle"])
def test_标作生产的数据_许可齐全即发布_撤赛程或生命周期即拒绝_原目标不变(tmp_path, monkeypatch, capsys, task, gone):
    data, f, pages = tmp_path / "data", tmp_path / "licenses.json", results(results(results(listed(), NIGHT, "AAABBB", YES, NO), NIGHT, "CCCDDD", NO, YES), NIGHT, "EEEFFF", YES, NO)
    pages.rows = prod(pages.rows)

    def register(extra=(), **state):
        f.write_text(json.dumps({k: {"local_use": "allowed", "store": "allowed", "basis": "合成数据"} | (state if k == gone else {}) for k in (*KINDS, *extra)}), encoding="utf-8")

    register(("past", "quote"))
    with monkeypatch.context() as m:
        m.setattr("kqr.nba.__main__.records", lambda root: prod(scenario.pages().rows))
        m.setattr("kqr.nba.__main__.APPROVALS", tuple(replace(x, environment="prod") for x in APPROVED))
        assert main(["dataset", "--task", task, "--data-dir", "light", "--environment", "prod", "--first", "2030-01-04", "--last", "2030-01-04", "--commit", "x", "--licenses", str(f), "--out", str(data)]) == 0
    made = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    assert made["manifest"]["environment"] == "prod" and set(made["manifest"]["universe_sources"]) == {"fixture", "listing"}
    capsys.readouterr()

    def reader(root, revoke=None):
        def records(self):
            yield from pages.rows
            if revoke:
                register(**revoke)

        return type("R", (), {"records": records})()

    command = ["labels", "--dataset", str(data), "--data-dir", "light", "--licenses", str(f), "--out"]
    monkeypatch.setattr("kqr.ingest.segments.SegmentReader", reader)
    register()
    with monkeypatch.context() as m:
        wrote, real = [], vault.write_labels
        m.setattr(vault, "write_labels", lambda *a, **kw: (wrote.append(kw), real(*a, **kw))[1])
        assert main([*command, str(tmp_path / "before")]) == 0  # past、quote 没有登记也可以
    assert set(wrote[0]["sources"]) == set(KINDS) and set(wrote[0]["licenses"]()) == set(KINDS)  # 共享写入另按现行登记核对
    kept = {p: p.read_bytes() for p in (tmp_path / "before").iterdir()}
    for no in ({"local_use": "denied"}, {"store": "denied"}):
        register(**no)
        opened = []
        monkeypatch.setattr("kqr.data.store.Dataset.__init__", lambda *a, _o=opened, **kw: _o.append(1))
        capsys.readouterr()
        assert main([*command, str(tmp_path / "out")]) == 1 and not opened  # 先于读全集
        monkeypatch.undo()
        register()
        monkeypatch.setattr("kqr.ingest.segments.SegmentReader", lambda root, _n=no: reader(root, _n))
        assert main([*command, str(tmp_path / "out")]) == 1 and capsys.readouterr().out == ""
        monkeypatch.undo()
    assert {p.name for p in tmp_path.iterdir()} == {"data", f.name, "before"} and {p: p.read_bytes() for p in (tmp_path / "before").iterdir()} == kept


def stuck(monkeypatch, name):
    """暂存里名为 name 的文件删不掉。"""
    plain = os.unlink

    def unlink(path, *a, **kw):
        if os.path.basename(path) == name or name == "*" and str(path).endswith(".tmp"):
            raise OSError("删不掉")
        return plain(path, *a, **kw)

    monkeypatch.setattr(os, "unlink", unlink)


@pytest.mark.parametrize("command", ["dataset", "labels"])
def test_内层写完后撤回而有文件删不掉_其余删净_首因与残留都报出_正式目标未动(tmp_path, monkeypatch, capsys, caplog, command):
    """整份写完、只差外层最后一次核对时撤回。"""
    data, f, out = tmp_path / "data", tmp_path / "licenses.json", tmp_path / "out"
    register = lambda state: f.write_text(json.dumps({k: {"local_use": "allowed", "store": state, "basis": "合成数据"} for k in (*KINDS, "past", "quote")}), encoding="utf-8")  # noqa: E731
    pages = results(listed(), NIGHT, "AAABBB", YES, NO)
    monkeypatch.setattr("kqr.ingest.segments.SegmentReader", lambda root: type("R", (), {"records": lambda self: iter(pages.rows)})())
    monkeypatch.setattr("kqr.nba.__main__.records", lambda root: iter(pages.rows))
    register("allowed")
    made = ["dataset", "--task", "game", "--data-dir", "light", "--environment", "synthetic", "--first", "2030-01-04", "--last", "2030-01-04", "--commit", "x", "--licenses", str(f)]
    assert main([*made, "--out", str(data)]) in (0, 3)
    capsys.readouterr()
    module, name, first = (vault, "write_labels", "labels.parquet") if command == "labels" else (store, "write", "manifest.json")
    real = getattr(module, name)

    def then(*a, **kw):
        done = real(*a, **kw)
        register("denied")
        stuck(monkeypatch, first)
        return done

    monkeypatch.setattr(module, name, then)
    assert main([*(["labels", "--dataset", str(data), "--data-dir", "light", "--licenses", str(f)] if command == "labels" else made), "--out", str(out)]) == 1
    (left,) = [p for p in tmp_path.iterdir() if p not in (data, f)]
    assert left.name.startswith(".out.") and [p.name for p in left.rglob("*") if p.is_file()] == [first] and not out.exists()
    assert str(left) in caplog.text and "删不掉" in caplog.text and "PermissionError" in capsys.readouterr().err


@pytest.mark.parametrize("refused", [True, False])
def test_单个文件的暂存删不掉_首因不变_已到位的仍算成功(tmp_path, monkeypatch, caplog, refused):
    def check():
        stuck(monkeypatch, "*")
        if refused:
            raise PermissionError("已撤回")

    out = tmp_path / "r.json"
    with pytest.raises(PermissionError, match="已撤回") if refused else nullcontext() as e, _staged(out, check) as tmp:
        tmp.write_text("{}")
    (left,) = [p for p in tmp_path.iterdir() if p != out]
    assert out.exists() == (not refused) and str(left) in caplog.text and (not refused or any("删不掉" in n for n in e.value.__notes__))


@pytest.mark.parametrize("stage", ["write_rows", "publish"])
def test_标签写完后撤回留存许可_正式与暂存都不留(tmp_path, monkeypatch, stage):
    data, f = tmp_path / "data", tmp_path / "licenses.json"
    assert main(["dataset", "--task", "game", "--synthetic", "--out", str(data)]) == 0

    def register(store):
        f.write_text(json.dumps({k: {"local_use": "allowed", "store": store, "basis": "合成数据"} for k in KINDS}), encoding="utf-8")

    def after(*a, **kw):
        out = real(*a, **kw)
        register("denied")
        return out

    register("allowed")
    pages = results(listed(), NIGHT, "AAABBB", "1.0000", "0.0000")
    monkeypatch.setattr("kqr.ingest.segments.SegmentReader", lambda root: type("R", (), {"records": lambda self: iter(pages.rows)})())
    command = ["labels", "--dataset", str(data), "--data-dir", "light", "--licenses", str(f)]
    assert main([*command, "--out", str(tmp_path / "before")]) == 0
    real = getattr(vault, stage)
    monkeypatch.setattr(vault, stage, after)
    assert main([*command, "--out", str(tmp_path / "out")]) == 1 and {p.name for p in tmp_path.iterdir()} == {"data", f.name, "before"}
