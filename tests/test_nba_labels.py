"""NBA 结算标签：由留存到标签库，再按截止时刻读取。全部为合成数据。"""

import json
import os
import subprocess
import sys

import pytest

from kqr.core.canonical import sha256
from kqr.data import vault
from kqr.data.store import Dataset
from kqr.data.vault import Vault, write_labels
from kqr.nba.__main__ import main
from kqr.nba.labels import labels, pairs, relevant
from kqr.nba.synthetic import ENV, HOUR, T0, Pages, event, iso, pair_markets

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
    raw = json.dumps({"type": "market_lifecycle_v2", "sid": 1, "seq": seq, "sending_ts_ms": at // 10**6, "msg": {"market_ticker": ticker, "event_type": "determined", "result": "yes" if value == "1.0000" else "no", "settlement_value": value, "determination_ts": at // 10**9}})
    return pages.add(at, "ws_frame", raw=raw, raw_sha256=sha256(raw), connection_instance_id="c")


def convert(pages, universe):
    rows, states = labels(relevant(pages.rows), ENV, universe)
    return rows, {k.split("-", 1)[1][7:]: v for k, v in states.items()}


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


def test_未入样的比赛同样取标签(universe):
    assert any(r.excluded for r in universe["game"]) and set(pairs(universe["game"])) == {A, C, E} and all(len(t) == 2 for t in pairs(universe["game"]).values())


@pytest.mark.parametrize("values", [("1.0000", "1.0000"), ("0.0000", "0.0000"), ("0.4600", "1.0000")])
def test_两个市场的结果不合即整场不写(universe, values):
    p = results(results(listed(), NIGHT, "AAABBB", *values), NIGHT, "CCCDDD", "0.0000", "1.0000")
    rows, states = convert(p, universe["game"])
    assert {r.event_ticker for r in rows} == {C} and [states[f"AAABBB-{t}"] for t in ("AAA", "BBB")] == ["pair_conflict"] * 2


def test_只知一侧时不算矛盾也不推断另一侧(universe):
    rows, states = convert(results(listed(), NIGHT, "AAABBB", "1.0000", None), universe["game"])
    assert [(r.ticker, r.result) for r in rows] == [(f"{A}-AAA", "yes")] and states["AAABBB-BBB"] == "not_settled"


def test_更正另立修订_两侧同时更正的照常_先后更正而中途相冲的不写(universe):
    base = results(listed(), NIGHT, "AAABBB", "1.0000", "0.0000")
    rows, _ = convert(results(base, NIGHT + HOUR, "AAABBB", "0.0000", "1.0000"), universe["game"])
    assert [(r.ticker[-3:], r.revision, r.result) for r in rows] == [("AAA", 0, "yes"), ("AAA", 1, "no"), ("BBB", 0, "no"), ("BBB", 1, "yes")]
    p = frame(frame(frame(frame(listed(), NIGHT, f"{A}-AAA", 1, "1.0000"), NIGHT, f"{A}-BBB", 2, "0.0000"), NIGHT + HOUR, f"{A}-AAA", 3, "0.0000"), NIGHT + 2 * HOUR, f"{A}-BBB", 4, "1.0000")
    rows, states = convert(p, universe["game"])
    assert rows == () and states["AAABBB-AAA"] == "pair_conflict"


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


def test_事件归属与样本全集不符的整场不写(universe):
    p = results(Pages(), NIGHT, "AAABBB", "1.0000", "0.0000", event_ticker=C)
    rows, states = convert(p, universe["game"])
    assert rows == () and states["AAABBB-AAA"] == "event_conflict"


def test_特征一侧不载入标签模块():
    code = "import sys, kqr.nba.dataset, kqr.nba.__main__; assert not {'kqr.data.hindsight', 'kqr.data.vault', 'kqr.nba.labels'} & sys.modules.keys()"
    assert subprocess.run([sys.executable, "-c", code], env={"PYTHONPATH": os.pathsep.join(sys.path)}).returncode == 0


def test_命令写出标签并报告各市场现状(tmp_path, capsys):
    data, out = str(tmp_path / "data"), tmp_path / "labels"
    assert main(["dataset", "--task", "slate", "--synthetic", "--out", data]) == 0
    capsys.readouterr()
    assert main(["labels", "--dataset", data, "--synthetic", "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out) == {"labels": 6, "targets": 0, "markets": {"scalar": 2, "usable": 4}}
    for bad in (["--synthetic", "--out", str(out)], ["--out", str(tmp_path / "new")], ["--synthetic", "--data-dir", "x", "--out", str(tmp_path / "new")]):
        with pytest.raises(SystemExit):
            main(["labels", "--dataset", data, *bad])


@pytest.mark.parametrize("states, kinds, code", [
    ({"local_use": "allowed", "store": "allowed"}, ("listing", "lifecycle"), 0), ({"local_use": "allowed", "store": "allowed", "training": "denied"}, ("listing", "lifecycle"), 0), ({"local_use": "allowed"}, ("listing", "lifecycle"), 1),
    ({"store": "allowed"}, ("listing", "lifecycle"), 1), ({"local_use": "allowed", "store": "allowed"}, ("listing",), 1), ({"local_use": "allowed", "store": "allowed"}, ("lifecycle",), 1),
])  # fmt: skip
def test_由留存写标签须先有两类来源的许可(tmp_path, monkeypatch, states, kinds, code):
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


@pytest.mark.parametrize("stage", ["write_rows", "publish"])
def test_标签写完后撤回留存许可_正式与暂存都不留(tmp_path, monkeypatch, stage):
    data, f = tmp_path / "data", tmp_path / "licenses.json"
    assert main(["dataset", "--task", "game", "--synthetic", "--out", str(data)]) == 0

    def register(store):
        f.write_text(json.dumps({k: {"local_use": "allowed", "store": store, "basis": "合成数据"} for k in ("listing", "lifecycle")}), encoding="utf-8")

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
