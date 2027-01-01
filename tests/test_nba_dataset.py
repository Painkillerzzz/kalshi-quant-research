"""NBA 接入共享数据入口：全集、时点、取值与许可。全部为合成数据。"""

import json
from dataclasses import replace
from datetime import date, time

import pytest

from kqr.data import store, view
from kqr.data.manifest import USES, License
from kqr.data.store import Dataset, write
from kqr.data.view import build, build_slice
from kqr.nba.__main__ import main
from kqr.nba.dataset import EXTRACTORS, KINDS, PARTITION_NS, Schedule, manifest, sources, universe
from kqr.nba.fixtures import EntryPolicy
from kqr.nba.synthetic import APPROVED, HOUR, MIN, T0, URL, Pages, event, milestone, pair_markets

D1, D2 = date(2030, 1, 4), date(2030, 1, 5)
NOON, FIVE, LATE = T0 + 5 * HOUR, T0 + 10 * HOUR, T0 + 11 * HOUR + 30 * MIN  # 东部 12:00、17:00、18:30
A, C, E = map(event, ("AAABBB", "CCCDDD", "EEEFFF"))
ALLOWED = {k: License(**dict.fromkeys(USES, "allowed"), basis="合成数据") for k in KINDS}


def past(team, day, own, other, foe="team-ZZZ"):
    return {"structured_id": f"team-{team}", "opponent_structured_id": foe, "date": f"{day}T00:00:00Z", "points": own, "opponent_points": other}


HISTORY = (past("AAA", "2029-12-30", 101, 99), past("AAA", "2030-01-03", 90, 97), past("BBB", "2030-01-02", 120, 100))


def world():
    """12:00 三场都可入样；17:00 第一场一侧没有挂单、第二场交叉；18:30 第三场已知改到次日，第一场赛程过期。"""
    p = Pages()
    for at in (T0, NOON - MIN, FIVE - MIN, LATE - MIN, NOON + 24 * HOUR - MIN):
        p.series(at)
    p.markets(NOON - MIN, pair_markets("AAABBB", bid=("0.4700", "10.00"), ask=("0.4900", "10.00"))[:1] + pair_markets("AAABBB", bid=("0.5000", "10.00"), ask=("0.5400", "10.00"))[1:] + pair_markets("CCCDDD") + pair_markets("EEEFFF"))
    for pair in ("AAABBB", "CCCDDD", "EEEFFF"):
        p.fixture(NOON - MIN, pair, past=HISTORY if pair == "AAABBB" else ())
    p.markets(FIVE - MIN, pair_markets("AAABBB", bid=("0.0000", "0.00"), ask=("0.5000", "10.00"))[:1] + pair_markets("AAABBB", bid=("0.0000", "0.00"), ask=("1.0000", "0.00"))[1:] + pair_markets("CCCDDD", bid=("0.5500", "1.00")) + pair_markets("EEEFFF"))
    for pair in ("AAABBB", "CCCDDD", "EEEFFF"):
        p.fixture(FIVE - MIN, pair)
    p.markets(LATE - MIN, [m for pair in ("AAABBB", "CCCDDD", "EEEFFF") for m in pair_markets(pair)])
    p.fixture(LATE - MIN, "CCCDDD").fixture(LATE - MIN, "EEEFFF", "2030-01-06T01:00:00Z", "2030-01-04T23:00:00Z")
    p.markets(NOON + 24 * HOUR - MIN, pair_markets("EEEFFF")).fixture(NOON + 24 * HOUR - MIN, "EEEFFF", "2030-01-06T01:00:00Z", "2030-01-04T23:00:00Z")
    return p


WORLD = world()
CATALOG = WORLD.catalog()
ROWS = {task: universe(CATALOG, task, D1, D2) for task in EXTRACTORS}


def point(row, task, catalog=CATALOG):
    return build_slice(row, EXTRACTORS[task](), sources(catalog), "s")


def of(task, name, at):
    return next(r for r in ROWS[task] if r.sample.entity[1] == name and r.sample.decision_time_ns == at)


def cells(s):
    return {v.name: v.reason or v.value for v in s.values}


def save(root, task, pages=WORLD, licenses=ALLOWED, **kw):
    c = pages.catalog()
    rows = universe(c, task, D1, D2)
    m = manifest(pages.rows, c, rows, task, commit="synthetic", licenses=licenses)
    x = EXTRACTORS[task]()
    write(root, m, x.features, rows, build(rows, lambda: (x, sources(c)), m.snapshot_id), **({"partition_ns": PARTITION_NS} | kw))
    return m


def test_不能入样的比赛连同原因留在全集里():
    seen = {(r.sample.entity[1], r.sample.decision_time_ns): r.excluded for r in ROWS["game"]}
    assert {k: v for k, v in seen.items() if k[1] <= LATE} == {
        (A, NOON): None, (C, NOON): None, (E, NOON): None, (A, FIVE): None, (C, FIVE): None, (E, FIVE): None, (A, LATE): "fixture_stale", (C, LATE): None,
    }  # fmt: skip
    # 改期后归入新的比赛日，且只从得知改期时起
    assert {k[1]: v for k, v in seen.items() if k[1] > LATE} == {NOON + 24 * HOUR: None, FIVE + 24 * HOUR: "listing_stale", LATE + 24 * HOUR: "listing_stale"}
    assert all(len(r.tickers) == 2 and r.group_id == r.event_tickers[0] for r in ROWS["game"])


def test_赛日样本只含当时可入样的比赛并逐个写明所属():
    r = of("slate", "2030-01-04", LATE)
    assert r.event_tickers == (C,) and r.ticker_events == (C, C) and r.tickers == (f"{C}-DDD", f"{C}-CCC")  # 先主队后客队
    assert of("slate", "2030-01-04", NOON).markets(E) == (f"{E}-FFF", f"{E}-EEE")
    assert of("slate", "2030-01-05", FIVE + 24 * HOUR).excluded == "no_eligible_game"
    empty = universe(CATALOG, "slate", date(2030, 1, 20), date(2030, 1, 20))
    assert [(r.excluded, r.event_tickers) for r in empty] == [("no_game_seen", ())] * 3


def test_取值与手算一致():
    v = cells(point(of("game", A, NOON), "game"))
    day = 24 * HOUR
    # 主队买价取 0.50 与 1 - 0.49 的较高者，卖价取 0.54 与 1 - 0.47 的较低者
    assert v == {"home_mid": 52_000, "home_spread": 200, "home_rest": 3 * day, "away_rest": 2 * day, "starts_in": 7 * HOUR, "moved": 0, "reschedules": 0}
    s = point(of("game", A, NOON), "game")
    assert [[x.values for x in q.steps] for q in s.sequences] == [[(20, 120)], [(2, 101), (-7, 90)]]
    later = cells(point(of("game", E, NOON + 24 * HOUR), "game"))
    assert (later["reschedules"], later["moved"]) == (1, 21 * HOUR + 30 * MIN)


def test_缺一侧挂单与交叉报价各有原因且保留证据():
    for name, reason in ((A, "no_level"), (C, "invalid_book")):
        s = point(of("game", name, FIVE), "game")
        assert {cells(s)[k] for k in ("home_mid", "home_spread")} == {reason} and s.values[0].stamp.evidence_ids
    assert cells(point(of("game", C, NOON), "game"))["home_rest"] == "insufficient_history"


@pytest.mark.parametrize("at", [NOON, FIVE])
def test_赛日各步与单场样本逐项相同(at):
    s = point(of("slate", "2030-01-04", at), "slate")
    assert cells(s) == {"games": 3, "first_start_in": T0 + 12 * HOUR - at}
    assert [x.values[0] for x in s.sequences[0].steps] == [A, C, E]
    for x in s.sequences[0].steps:
        one = point(of("game", x.values[0], at), "game")
        assert x.values[1:] == tuple(v.value for v in one.values) and x.reasons[1:] == tuple(v.reason for v in one.values)


def test_同刻开赛的两场各占一步():
    p = Pages().series(NOON).markets(NOON, pair_markets("AAABBB") + pair_markets("CCCDDD"))
    for pair in ("AAABBB", "CCCDDD"):
        p.fixture(NOON, pair, "2030-01-05T00:00:00Z")
    c = p.catalog()
    s = point(universe(c, "slate", D1, D1)[0], "slate", c)
    assert [x.values[0] for x in s.sequences[0].steps] == [A, C]


@pytest.mark.parametrize("task", EXTRACTORS)
def test_此后收到的内容不改变此前的全集与切片(task):
    for at in (NOON, FIVE, LATE):
        known = Pages()
        known.rows = [r for r in WORLD.rows if r["received_at_ns"] <= at]
        c = known.catalog()
        then = [r for r in universe(c, task, D1, D2) if r.sample.decision_time_ns == at]
        assert then == [r for r in ROWS[task] if r.sample.decision_time_ns == at]
        assert [point(r, task, c) for r in then if r.selected] == [point(r, task) for r in then if r.selected]


@pytest.mark.parametrize("task", EXTRACTORS)
def test_写出再读回与逐时点相同并可按事件取请求(tmp_path, task):
    m = save(tmp_path / "d", task)
    d = Dataset(tmp_path / "d")
    rows = {r.sample.sample_id: r for r in d.universe()}
    assert sorted(map(repr, rows.values())) == sorted(map(repr, ROWS[task]))
    got = list(d.slices())
    assert len(got) == sum(r.selected for r in ROWS[task]) and m.cutoff_ns == NOON + 24 * HOUR - MIN
    for s in got:
        r = rows[s.sample.sample_id]
        assert s.content_sha256() == point(r, task).content_sha256()
        for e in r.event_tickers:
            q = s.request(r, EXTRACTORS[task].features, event_ticker=e)
            assert (q.event_ticker, tuple(t.ticker for t in q.markets)) == (e, r.markets(e))
        with pytest.raises(ValueError):
            s.request(r, EXTRACTORS[task].features, event_ticker="")


def test_任一输入改变即是新快照而次序不影响():
    def snapshot(rows, task="game", catalog=CATALOG, listed=None):
        return manifest(rows, catalog, listed or ROWS[task], task, commit="c", licenses={}).snapshot_id

    base = snapshot(WORLD.rows)
    assert snapshot(WORLD.rows[::-1]) == base
    assert snapshot([WORLD.rows[0] | {"raw_ref": "other"}, *WORLD.rows[1:]]) != base
    assert snapshot(WORLD.rows, catalog=WORLD.catalog(approvals=())) != base
    assert snapshot(WORLD.rows, listed=ROWS["game"][:-1]) != base


@pytest.mark.parametrize("task", EXTRACTORS)
def test_条款失效写进清单与全集(tmp_path, task):
    """17:00 前取到不可用的条款，其余页面照常。"""
    p = world().add(FIVE - 1, "contract_terms_rejected", url=URL, blob_sha256="1" * 64, reason="不是 PDF")
    made, base = save(tmp_path / "d", task, p), save(tmp_path / "base", task)
    assert made.snapshot_id != base.snapshot_id
    got = {(r.sample.decision_time_ns, r.selected) for r in Dataset(tmp_path / "d").universe()}
    assert {(NOON, True), (LATE, True)} <= got and (FIVE, True) not in got  # 18:30 前重新取到有效条款
    assert any(r.selected and r.sample.decision_time_ns == FIVE for r in ROWS[task])


def test_钟点或界限改变即是另一套样本():
    a = Schedule().definition(EntryPolicy())
    assert len({a, Schedule((time(12),)).definition(EntryPolicy()), Schedule().definition(EntryPolicy(margin_ns=1))}) == 3
    with pytest.raises(ValueError):
        Schedule((time(17), time(12)))


def reads(d, names):
    """完整、单列、按批三种读法是否准许，与 allowed() 是否一致。返回可读的列。"""
    got = set()
    for cols in [None, *([n] for n in names)]:
        ok = []
        for read in (lambda c: list(d.slices(columns=c)), lambda c: list(d.batches(2, columns=c))):
            try:
                ok.append(bool(read(cols)))
            except PermissionError:
                ok.append(False)
        assert len(set(ok)) == 1 and ok[0] == (d.allowed() >= set(cols or names))
        got |= set(cols or ()) if ok[0] else set()
    assert got == d.allowed()
    return got


@pytest.mark.parametrize("task", EXTRACTORS)
def test_逐类撤销许可_各种读法一致_且只影响该用途(tmp_path, task):
    save(tmp_path / "d", task)
    fs = EXTRACTORS[task]().features
    names = {x.name for x in (*fs.features, *fs.sequences)}
    lost = {
        "game": {"past": {"home_rest", "away_rest", "home_past", "away_past"}, "quote": {"home_mid", "home_spread"}},
        "slate": {"past": {"slate"}, "quote": {"slate"}},
    }[task]
    yes = dict.fromkeys(USES, "allowed")
    for kind in KINDS:
        now = dict(ALLOWED)
        d, other = (Dataset(tmp_path / "d", use=u, licenses=lambda: now) for u in ("training", "local_use"))
        assert reads(d, names) == names
        for state in ("denied", "unknown"):
            now[kind] = License(**yes | {"training": state}, basis="合成数据")
            assert reads(d, names) == names - lost.get(kind, names) and reads(other, names) == names
        now[kind] = License(**dict.fromkeys(USES, "denied") | {"training": "allowed"}, basis="合成数据")
        assert reads(d, names) == names and reads(other, names) == names - lost.get(kind, names)


def retained(tmp_path, monkeypatch, **states):
    """非内置流程：以合成记录代替留存，其余走真正的命令。返回 (参数, 登记文件, 打开留存的次数)。"""
    opened = []
    monkeypatch.setattr("kqr.nba.__main__.records", lambda root: opened.append(root) or WORLD.rows)
    monkeypatch.setattr("kqr.nba.__main__.APPROVALS", APPROVED)
    f = tmp_path / "licenses.json"
    register(f, **states)
    return ["--data-dir", "x", "--environment", "synthetic", "--licenses", str(f)], f, opened


def register(f, only=KINDS, **states):
    f.write_text(json.dumps({k: {**states, "basis": "合成数据"} for k in only}), encoding="utf-8")


SPAN = ["--first", "2030-01-04", "--last", "2030-01-05", "--commit", "c"]
AT = ["--at", "2030-01-04T17:00:00Z"]


@pytest.mark.parametrize("command", [["dataset", "--task", "game", *SPAN], ["dataset", "--task", "slate", *SPAN], ["build", *AT]], ids=["game", "slate", "build"])
@pytest.mark.parametrize("states", [{"local_use": "allowed"}, {"local_use": "allowed", "store": "denied"}, {"store": "allowed"}, {}], ids=["只准使用", "禁止留存", "只准留存", "缺登记"])
def test_未获留存与使用许可的不打开留存也不留文件(tmp_path, monkeypatch, command, states):
    args, f, opened = retained(tmp_path, monkeypatch, **states)
    assert main([*command, *args, "--out", str(tmp_path / "out")]) == 1 and not opened and {p.name for p in tmp_path.iterdir()} == {f.name}


@pytest.mark.parametrize("kind", KINDS)
def test_缺一类登记同样拒绝(tmp_path, monkeypatch, kind):
    args, f, opened = retained(tmp_path, monkeypatch)
    register(f, [k for k in KINDS if k != kind], local_use="allowed", store="allowed")
    assert main(["dataset", "--task", "game", *SPAN, *args, "--out", str(tmp_path / "out")]) == 1 and not opened and not (tmp_path / "out").exists()


def test_准许留存而禁止训练_可写可用而不能训练(tmp_path, monkeypatch):
    args, _, opened = retained(tmp_path, monkeypatch, local_use="allowed", store="allowed", training="denied")
    assert main(["dataset", "--task", "game", *SPAN, *args, "--out", str(tmp_path / "out")]) == 0 and len(opened) == 1
    assert list(Dataset(tmp_path / "out").slices())
    with pytest.raises(PermissionError):
        list(Dataset(tmp_path / "out", use="training").slices())
    assert main(["build", *AT, *args, "--out", str(tmp_path / "s.json")]) == 3 and (tmp_path / "s.json").exists()  # 生产登记里没有合成指纹，写出而无场可入样


def test_真实环境名下写数据集_登记随写出一并核对(tmp_path, monkeypatch):
    """共享写入对非合成环境必须收到现行登记；内容仍为合成记录，只改环境名。"""
    args, f, _ = retained(tmp_path, monkeypatch, local_use="allowed", store="allowed")
    monkeypatch.setattr("kqr.nba.__main__.records", lambda root: [r | {"environment": "prod"} for r in WORLD.rows])
    args[args.index("synthetic")] = "prod"
    command = ["dataset", "--task", "game", *SPAN, *args, "--out", str(tmp_path / "out")]
    assert main(command) in (0, 3)  # 3 即写出而没有场次可入样
    d = Dataset(tmp_path / "out", licenses=lambda: ALLOWED)
    assert d.manifest["manifest"]["environment"] == "prod" and d.manifest["samples"] > 0
    register(f, local_use="allowed", store="denied")
    assert main([*command[:-1], str(tmp_path / "again")]) == 1 and not (tmp_path / "again").exists()


def _revoke_after(monkeypatch, target, f):
    """target 每次做完即撤回留存许可。"""
    owner, name = target
    real = getattr(owner, name)

    def done(*a, **kw):
        out = real(*a, **kw)
        register(f, local_use="allowed", store="denied")
        return out

    monkeypatch.setattr(owner, name, done)


STAGES = {"切片途中": (view, "build_slice"), "尾批刷盘": (store._Parts, "close"), "文件散列": (store, "_sha"), "清单完成": (store, "_save"), "共享层改名后": (store, "publish")}


@pytest.mark.parametrize("stage, empty", [(x, e) for x in STAGES for e in (False, True) if not (e and x == "切片途中")])
def test_写出的任一步之后撤回留存许可_正式与暂存都不留(tmp_path, monkeypatch, stage, empty):
    args, f, _ = retained(tmp_path, monkeypatch, local_use="allowed", store="allowed")
    if empty:
        monkeypatch.setattr("kqr.nba.__main__.APPROVALS", ())
    command = ["dataset", "--task", "game", *SPAN, *args]
    assert main([*command, "--out", str(tmp_path / "before")]) == (3 if empty else 0)
    _revoke_after(monkeypatch, STAGES[stage], f)
    assert main([*command, "--out", str(tmp_path / "out")]) == 1 and {p.name for p in tmp_path.iterdir()} == {f.name, "before"}


def test_登记重复键在打开留存之前拒绝(tmp_path, monkeypatch):
    args, f, opened = retained(tmp_path, monkeypatch, local_use="allowed", store="allowed")
    good = f.read_text(encoding="utf-8")
    for bad in (good.replace('"store": "allowed"', '"store": "denied", "store": "allowed"', 1), good[:-1] + ', "past": {}}', '{"past": {}, ' + good[1:]):
        f.write_text(bad, encoding="utf-8")
        assert main(["dataset", "--task", "game", *SPAN, *args, "--out", str(tmp_path / "out")]) == 1 and not opened


def known(pages):
    return {s.name: s.coverage for s in manifest(pages.rows, pages.catalog(), ROWS["game"], "game", commit="c", licenses={}).sources}


def test_各来源只按自己的可用事实统计覆盖():
    full = known(WORLD)
    assert {k: (c.earliest_ns, c.latest_ns, c.days) for k, c in full.items()} == {
        "fixture": (NOON - MIN, NOON + 24 * HOUR - MIN, 2), "listing": (NOON - MIN, NOON + 24 * HOUR - MIN, 2), "past": (NOON - MIN, NOON - MIN, 1), "quote": (NOON - MIN, NOON + 24 * HOUR - MIN, 2),
    }  # fmt: skip
    assert all(c.collected and c.predictable and c.expected is None for c in full.values()) and full["past"].records == 3
    assert full["past"].gaps == (("entity_missing", 4),) and full["quote"].gaps == (("invalid_book", 2), ("no_level", 1))

    def body(path, change):
        p = Pages()
        for r in WORLD.rows:
            p.rows.append(r if r.get("path") != path else r | {"raw": json.dumps(change(json.loads(r["raw"])))})
        return p

    def no_past(b):
        for m in b["milestones"]:
            m["details"]["away_last_games"] = []
        return b

    def crossed(b):
        for m in b["markets"]:
            m |= {"yes_bid_dollars": "0.9000", "yes_bid_size_fp": "1.00", "yes_ask_dollars": "0.1000", "yes_ask_size_fp": "1.00"}
        return b

    bare = known(body("/milestones", no_past))
    assert bare["past"] == replace(full["past"], collected=None, predictable=None, earliest_ns=None, latest_ns=None, days=0, records=0, gaps=(("entity_missing", 6),))
    assert {k: c for k, c in bare.items() if k != "past"} == {k: c for k, c in full.items() if k != "past"}

    bad = known(body("/markets", crossed))
    q = bad["quote"]
    assert (q.collected, q.predictable, q.records, q.earliest_ns) == (True, None, 0, None) and dict(q.gaps)["invalid_book"] == full["quote"].records + 3
    assert {k: c for k, c in bad.items() if k != "quote"} == {k: c for k, c in full.items() if k != "quote"}

    early = Pages().series(T0 - 90 * 24 * HOUR)  # 无关的更早一页
    early.rows += [r | {"ingest_seq": n + 9} for n, r in enumerate(WORLD.rows)]
    assert known(early) == full


def test_矛盾与读不出的各计其数且不算可用():
    p = Pages().series(NOON).markets(NOON, pair_markets("AAABBB"))
    p.fixture(NOON, "AAABBB").fixture(NOON + MIN, "AAABBB", "2030-01-05T02:00:00Z")  # 同一版两种开赛时刻
    p.page(NOON + 2 * MIN, "/milestones", {"milestones": [1], "cursor": ""}, related_event_ticker=A)
    c = known(p)["fixture"]
    assert (c.records, c.latest_ns, dict(c.gaps)) == (1, NOON, {"fixture_conflict": 1, "page_incomplete": 1})


def test_命令写出两种数据集且不覆盖(tmp_path, capsys):
    for task, n in (("game", 3), ("slate", 1)):
        assert main(["dataset", "--task", task, "--synthetic", "--out", str(tmp_path / task)]) == 0
        assert f'"slices": {n}' in capsys.readouterr().out
        assert len(list(Dataset(tmp_path / task).slices())) == n
    for bad in (["--synthetic", "--out", str(tmp_path / "game")], ["--data-dir", "x", "--out", str(tmp_path / "new")]):
        with pytest.raises(SystemExit):
            main(["dataset", "--task", "game", *bad])


def test_同页矛盾的近况不列入而赛程仍按新版():
    rows = [milestone("AAABBB", past=(past("AAA", "2030-01-02", 1, 2), past("AAA", "2029-12-30", 5, 4))), milestone("AAABBB", updated="2030-01-04T05:00:00Z", past=(past("AAA", "2030-01-02", 9, 2),))]
    c = Pages().series(NOON).markets(NOON, pair_markets("AAABBB")).fixture(NOON, "AAABBB", rows=rows).catalog()
    s = point(universe(c, "game", D1, D1)[0], "game", c)
    assert [x.values for x in s.sequences[1].steps] == [(1, 5)]
