"""NBA-02 最小验收场景：同日三场、两场重叠、一场延期，接入回放、风控与正式账本。全部为合成数据，不代表收益。"""

import json
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import pytest

from kqr.core.canonical import digest
from kqr.ledger.types import Fill, Intent, MarketRef, OrderClosed
from kqr.nba import scenario as s
from kqr.nba.__main__ import main
from kqr.nba.combine import ALLOCATORS, Candidate, Holding, Leg, plan
from kqr.nba.dataset import KINDS
from kqr.nba.fixtures import EntryPolicy, Game, NbaCatalog
from kqr.nba.forecasts import COLUMNS, ForecastTable, GameForecast, WinProbability, both_sides
from kqr.nba.report import comparison, replayed
from kqr.nba.slate import build, candidates, uses_table
from kqr.nba.strategy import NbaSource, PortfolioAccount, PortfolioStrategy, Snapshot, risk_config, scopes
from kqr.nba.synthetic import APPROVED, ENV, HOUR, MIN, RULE, T0, URL, Pages, event, iso, market, milestone, pair_markets
from kqr.replay.api import Clock, Kind, LatencyModel, Report

A, C, E = map(event, ("AAABBB", "CCCDDD", "EEEFFF"))


@pytest.fixture
def go(tmp_path):
    opened = []

    def run(config=s.CONFIG, data=None, **kw):
        opened.append(s.run(data or s.inputs(), config, tmp_path / f"{len(opened)}.db", **kw))
        return opened[-1]

    yield run
    for r in opened:
        r.account.close()


def reasons(run, n):
    return {r.event_ticker: r.reason for r in run.strategy.plans[n][1].rows}


def gates(run):
    return [x for t in run.replay.trace if t["type"] == "gate" for x in t["rejections"]]


def test_验收场景_一侧过期_一侧部分成交_延期资金按规则结算(go):
    run = go()
    r, first = replayed(run), run.strategy.plans[0][1]
    assert reasons(run, 0) == {A: None, C: None, E: None}
    row = next(x for x in first.rows if x.event_ticker == A)
    assert row.team_id == "team-AAA" and row.unusable_legs == ((s.ticker("AAA"), "no", "stale"), (s.ticker("AAA"), "yes", "stale"))
    assert {o["ticker"] for o in r["orders"] if o["event_ticker"] == A} == {s.ticker("BBB")}  # 过期的一侧不用，改买对手市场的 NO
    c = next(o for o in r["orders"] if o["event_ticker"] == C)
    assert (c["filled_e2"], c["unfilled_depth_e2"], c["cancelled_e2"]) == (3000, c["count_e2"] - 3000, c["count_e2"] - 3000) and c["count_e2"] > 3000
    assert reasons(run, 1)[E] == "void_expected" and reasons(run, 2)[A] == "cannot_prove_pregame"
    held = [next(x.held_e6 for x in p.rows if x.event_ticker == E) for _, p in run.strategy.plans]
    assert held[0] == 0 and len(set(held[1:])) == 1 and held[1] > 0  # 公允价到账之前一直压着
    paid = {g["event_ticker"]: g for g in r["settlement"]["games"]}
    assert paid[E]["received_e6"] == r_count(r, E) * 4_600 and paid[C]["received_e6"] == 0 and paid[A]["net_e6"] > 0
    assert r["summary"]["cash_end_e6"] == s.CASH + sum(g["net_e6"] for g in paid.values()) and r["summary"]["open_positions"] == {}
    assert gates(run) == [] and run.account.ledger.incidents() == []


def r_count(r, e):
    return sum(o["filled_e2"] for o in r["orders"] if o["event_ticker"] == e)


@pytest.mark.parametrize("name", ALLOCATORS)
def test_调换各输入次序后结果一致_重跑逐字节相同(go, name):
    cfg = replace(s.CONFIG, allocator=name)
    a, again, b = go(cfg), go(cfg), go(cfg, s.inputs(order=-1))
    assert a.replay.trace_sha256 == again.replay.trace_sha256
    x, y = replayed(a), replayed(b)
    for k in ("trace_sha256", "inputs_sha256", "conditions", "conditions_sha256"):  # 原始页的行序与记录编号本就不同，结论须相同
        x.pop(k), y.pop(k)
    assert x == y


def test_同一深度不重复成交(go):
    """卖盘撤到 3000 之后一直没有补充，后两次再来也吃不到已吃掉的那份。"""
    r = replayed(go())
    mine = [o for o in r["orders"] if o["ticker"] == s.ticker("CCC")]
    assert [o["filled_e2"] for o in mine] == [3000, 0, 0]


@pytest.mark.parametrize("name", ["equal", "risk_limited"])
def test_每个决策时刻的占用都不超过预算与各级限额(go, name):
    run = go(replace(s.CONFIG, allocator=name))
    c, b = run.config, run.config.budget_e6
    for _, p in run.strategy.plans:
        assert sum(p.exposure["total"].values()) <= b * c.total_cap_ppm // 10**6
        if name == "risk_limited":
            assert max(p.exposure["game"].values()) <= b * c.game_cap_ppm // 10**6 and max(p.exposure["day"].values()) <= b * c.day_cap_ppm // 10**6
    assert run.account.frozen_peak_e6 <= run.account.locked_peak_e6 <= b * c.total_cap_ppm // 10**6


def test_现金不足时按比例缩减_不会分配两次(go):
    run = go(cash_e6=40_000_000)
    r = replayed(run)
    assert gates(run) == [] and r["summary"]["frozen_peak_e6"] <= 40_000_000 and r["summary"]["spent_e6"] <= 40_000_000
    assert run.account.ledger.shard(3).available_e6 == r["summary"]["cash_end_e6"]


def test_委托在途时不再决策(go):
    """回报迟到一个半小时：一小时后的决策不得动用仍冻结的资金。"""
    run = go(latency=LatencyModel(0, 0, HOUR + HOUR // 2))
    d = [t for t in run.replay.trace if t["type"] == "decision"]
    assert d[0]["intents"] and d[1]["reason"] == "orders_in_flight"


def test_改期公告晚到_收到之前的决策与未改期时相同(go):
    late = s.START + 2 * HOUR + HOUR // 2
    a, b = go(data=s.inputs(postpone_at=late)), go(data=s.inputs(postpone_at=None))
    assert a.strategy.plans[:3] == b.strategy.plans[:3] and reasons(a, 2)[E] in (None, "below_one_step")
    assert reasons(a, 3)[E] == "void_expected" and reasons(b, 3)[E] in (None, "below_one_step")


def test_之后的行情与赛果不影响此前的计划(go):
    data = s.inputs()
    cut = s.START + HOUR
    data.events = [e for e in data.events if e.exchange_at_ns < cut and e.kind is Kind.BOOK]
    a, b = go(), go(data=data, hours=2)
    assert a.strategy.plans[:1] == b.strategy.plans[:1]


def lic(tmp_path, kinds=(*KINDS, "forecast"), **states):
    """快照与概率表不是内置场景时须给的许可登记。"""
    f = tmp_path / "licenses.json"
    f.write_text(json.dumps({k: {"local_use": "allowed", "store": "allowed", **states, "basis": "合成数据"} for k in kinds}), encoding="utf-8")
    return ["--licenses", str(f)]


def rows(seen=s.START - HOUR, ref="receipt", flip=1):
    """每场两队各一行，证据不同。"""
    out = []
    for p, (mid, low, high) in s.PROBS.items():
        both = (p[:3], mid, low, high), (p[3:], *(f"{1 - float(x):.2f}" for x in (mid, high, low)))
        out += [(f"game-{p}", f"team-{t}", *v, "0", iso(s.START - 2 * HOUR), iso(s.START - 3 * HOUR), iso(seen), ref and f"{ref}:{t}", "two_sided", "1", f"sheet:{t}") for t, *v in both]
    return "\n".join(",".join(r) for r in (COLUMNS, *out[::flip]))


def with_table(text, **kw):
    return replace(s.inputs(), table=ForecastTable(text, **kw))


def test_概率表换行序后回放记录与摘要逐项相同(go):
    a, b = go(data=with_table(rows())), go(data=with_table(rows(flip=-1)))
    assert a.replay.trace_sha256 == b.replay.trace_sha256 and replayed(a) == replayed(b) and replayed(a)["orders"]
    assert a.strategy.plans == b.strategy.plans and a.strategy.decided == b.strategy.decided


def test_概率在首次可用之前不参与决策_之后加入也不改变此前计划(go):
    seen = s.START + 30 * MIN  # 生成早于首次决策，首次决策之后才可读
    run, none = go(data=with_table(rows(seen))), go(data=with_table(rows(s.START + 20 * HOUR)))
    assert set(reasons(run, 0).values()) == {"forecast_not_yet_available"}
    assert run.strategy.plans[0] == none.strategy.plans[0]
    assert reasons(run, 1)[A] is None


def test_首次可用只是假定的概率不进入回放(go):
    run = go(data=with_table(rows(ref=""), exploratory=True))
    assert set(reasons(run, 0).values()) == {"forecast_exploratory"} and replayed(run)["orders"] == []


def test_命令_探索概率只做归一化研究(tmp_path):
    f, c = tmp_path / "p.csv", tmp_path / "c.json"
    f.write_text(rows(ref=""))
    for n, flag in enumerate(([], ["--exploratory-forecasts"])):
        assert main(["build", "--synthetic", *lic(tmp_path), "--forecasts", str(f), *flag, "--out", str(tmp_path / f"s{n}.json")]) == 0
    c.write_text(json.dumps(CONFIG))
    run = lambda n, out: main(["evaluate", *lic(tmp_path), "--slate", str(tmp_path / f"s{n}.json"), "--config", str(c), "--out", str(tmp_path / out)])  # noqa: E731
    assert run(0, "r0.json") == 3 and run(1, "r1.json") == 0
    assert json.loads((tmp_path / "r1.json").read_text())["exploratory"] is True
    c.write_text(json.dumps(CONFIG | {"cash_e6": {"3": 10**9}, "combine": vars(s.CONFIG)}))
    assert run(1, "r2.json") == 1 and not (tmp_path / "r2.json").exists()
    slate = json.loads((tmp_path / "s1.json").read_text())
    slate_at, (found, excluded) = slate["at_ns"], candidates(slate, "external")  # 绕过命令行，直接规划同一快照
    for name in ALLOCATORS:
        with pytest.raises(ValueError, match="首次可用"):
            plan(found, excluded, (), replace(s.CONFIG, allocator=name), at_ns=slate_at, cash_e6={3: 10**9}, step_e2=100, precision_e6=100)


def _swap(g):
    a, b = g["game"]["away_team_id"], g["game"]["home_team_id"]
    g["legs"][a], g["legs"][b] = g["legs"][b], g["legs"][a]


def _repeat(g):
    g["legs"][g["game"]["away_team_id"]] *= 2


def _foreign(g):
    for f in g["forecasts"].values():
        f["fixture_id"] = "game-other"


def _negative(g):
    for f in g["forecasts"].values():
        f["p_void"], f["teams"] = "-1/5", {t: ["29/50", "3/5", "31/50"] for t in f["teams"]}


@pytest.mark.parametrize("damage", [None, _swap, _repeat, _foreign, _negative])
def test_命令_快照摘要一致但买法或概率对不上也拒绝_不写报告(tmp_path, damage):
    built, c = tmp_path / "s.json", tmp_path / "c.json"
    assert main(["build", "--synthetic", "--out", str(built)]) == 0
    slate = json.loads(built.read_text())
    good = [g for g in slate["games"] if not g["reason"] and "market_mid" in g["forecasts"]]
    if damage:
        damage(good[-1])
    slate["sha256"] = digest({k: v for k, v in slate.items() if k != "sha256"})
    built.write_text(json.dumps(slate))
    for n, budget in enumerate((s.CONFIG.budget_e6, None)):
        c.write_text(json.dumps(CONFIG | {"cash_e6": {"3": 10**9}, "combine": vars(replace(s.CONFIG, budget_e6=budget))}))
        out = tmp_path / f"r{n}.json"
        assert main(["evaluate", *lic(tmp_path), "--slate", str(built), "--config", str(c), "--source", "market_mid", "--out", str(out)]) == (1 if damage else 0)
        assert out.exists() == (not damage)


def _late(key, by):
    def damage(f, at):
        f[key] = at + by
        if key == "generated_at_ns" and f["available_at_ns"] is not None:
            f["available_at_ns"] = max(f["available_at_ns"], at + by)

    return damage


TIMES = {
    "可用恰在此刻": ("external", _late("available_at_ns", 0), 0),
    "可用晚一纳秒": ("external", _late("available_at_ns", 1), 1),
    "生成晚一纳秒": ("external", _late("generated_at_ns", 1), 1),
    "生成晚于可用": ("external", lambda f, at: f.update(available_at_ns=f["generated_at_ns"] - 1), 1),
    "缺可用时刻": ("external", lambda f, at: f.update(available_at_ns=None), 1),
    "冒充当场算出": ("external", lambda f, at: f.update(available_at_ns=None, available_refs=[], exploratory=False, model_id="market_mid", model_version="1"), 1),
    "中价生成恰在此刻": ("market_mid", _late("generated_at_ns", 0), 0),
    "中价生成晚一纳秒": ("market_mid", _late("generated_at_ns", 1), 1),
}


@pytest.mark.parametrize("source, damage, code", TIMES.values(), ids=TIMES.keys())
@pytest.mark.parametrize("which", [0, -1])
def test_命令_快照摘要一致但概率晚于决策时刻也拒绝_不写报告(tmp_path, source, damage, code, which):
    """只改一场，其余照旧。"""
    table, built, c = tmp_path / "p.csv", tmp_path / "s.json", tmp_path / "c.json"
    table.write_text(rows())
    assert main(["build", "--synthetic", *lic(tmp_path), "--forecasts", str(table), "--out", str(built)]) == 0
    slate = json.loads(built.read_text())
    damage([g for g in slate["games"] if source in g.get("forecasts", {})][which]["forecasts"][source], slate["at_ns"])
    slate["sha256"] = digest({k: v for k, v in slate.items() if k != "sha256"})
    built.write_text(json.dumps(slate))
    for n, budget in enumerate((s.CONFIG.budget_e6, 0, None)):
        c.write_text(json.dumps(CONFIG | {"cash_e6": {"3": 10**9}, "combine": vars(replace(s.CONFIG, budget_e6=budget))}))
        out = tmp_path / f"r{n}.json"
        assert main(["evaluate", *lic(tmp_path), "--slate", str(built), "--config", str(c), "--source", source, "--out", str(out)]) == code and out.exists() == (not code)


UNPROVEN = {  # 改法 → 不带预算时的返回码；带预算（含零）一律为 1
    "删去探索字段并清空引用": (lambda f: (f.pop("exploratory"), f.update(evidence_ids=[], available_refs=[])), 1),
    "删去探索字段": (lambda f: f.pop("exploratory"), 1),
    "删去证明字段": (lambda f: f.pop("available_refs"), 1),
    "证明为空却自称已证实": (lambda f: f.update(available_refs=[]), 1),
    "有证明却标为探索": (lambda f: f.update(exploratory=True), 1),
    "证明为空白": (lambda f: f.update(available_refs=[" "]), 1),
    "证明不是列表": (lambda f: f.update(available_refs="receipt"), 1),
    "以原始引用充当证明": (lambda f: f.update(available_refs=list(f["evidence_ids"])), 1),
    "没有原始引用": (lambda f: f.update(evidence_ids=[]), 1),
    "探索标记不是布尔值": (lambda f: f.update(exploratory=0), 1),
    "多出字段": (lambda f: f.update(proven=True), 1),
    "如实标为探索": (lambda f: f.update(available_refs=[], exploratory=True), 0),
}


@pytest.mark.parametrize("damage, free", UNPROVEN.values(), ids=UNPROVEN.keys())
@pytest.mark.parametrize("which", [0, -1])
def test_命令_快照里首次可用没有证明或标记不符_不得带预算(tmp_path, damage, free, which):
    """只改一场，第一场或最后一场；命令行同时评估三种分配。"""
    table, built, c = tmp_path / "p.csv", tmp_path / "s.json", tmp_path / "c.json"
    table.write_text(rows())
    assert main(["build", "--synthetic", *lic(tmp_path), "--forecasts", str(table), "--out", str(built)]) == 0
    slate = json.loads(built.read_text())
    games = [g for g in slate["games"] if "external" in g.get("forecasts", {})]
    assert len(games) > 1 and all(g["forecasts"]["external"]["available_refs"] and g["forecasts"]["external"]["exploratory"] is False for g in games)
    damage(games[which]["forecasts"]["external"])
    slate["sha256"] = digest({k: v for k, v in slate.items() if k != "sha256"})
    built.write_text(json.dumps(slate))
    for n, (budget, code) in enumerate(((s.CONFIG.budget_e6, 1), (0, 1), (None, free))):
        c.write_text(json.dumps(CONFIG | {"cash_e6": {"3": 10**9}, "combine": vars(replace(s.CONFIG, budget_e6=budget))}))
        out = tmp_path / f"r{n}.json"
        assert main(["evaluate", *lic(tmp_path), "--slate", str(built), "--config", str(c), "--out", str(out)]) == code and out.exists() == (not code)
        assert code or json.loads(out.read_text())["exploratory"] is True


def test_命令_报告分列原始行_无证排除_选用与冲突(tmp_path):
    table, c = tmp_path / "p.csv", tmp_path / "c.json"
    lines = rows().splitlines()
    for n, line in enumerate(lines):
        if "team-BBB" in line:
            lines[n] = line.replace("receipt:BBB", "")  # A 场乙队没有证明
        if "team-DDD" in line:
            lines[n] = line.replace(line.split(",")[2], "0.5", 1).replace(line.split(",")[3], "0.5", 1).replace(line.split(",")[4], "0.5", 1)  # C 场两队相冲
    table.write_text("\n".join(lines))
    c.write_text(json.dumps(CONFIG))
    got = {}
    for name, flag in (("plain", []), ("explore", ["--exploratory-forecasts"])):
        built, out = tmp_path / f"{name}.json", tmp_path / f"{name}-r.json"
        assert main(["build", "--synthetic", *lic(tmp_path), "--forecasts", str(table), *flag, "--out", str(built)]) == 0
        assert main(["evaluate", *lic(tmp_path), "--slate", str(built), "--config", str(c), "--out", str(out)]) == 0
        got[name] = json.loads(out.read_text())["external_rows"]
        assert candidates(json.loads(built.read_text()), "external")[1] == {C: "forecast_conflict"}
    base = {"games": 3, "rows": 6, "rows_without_proof": 1, "games_in_conflict": 1}
    assert got["plain"] == base | {"rows_left_out": 1, "games_both_teams_used": 1, "games_one_team_used": 1}
    assert got["explore"] == base | {"rows_left_out": 0, "games_both_teams_used": 2, "games_one_team_used": 0}


def test_旧版快照分不清证明与引用_不再接受(tmp_path):
    built = tmp_path / "s.json"
    assert main(["build", "--synthetic", "--out", str(built)]) == 0
    slate = json.loads(built.read_text()) | {"schema": "nba-slate/1"}
    slate["sha256"] = digest({k: v for k, v in slate.items() if k != "sha256"})
    with pytest.raises(ValueError, match="格式"):
        candidates(slate, "market_mid")


def test_并列比较列出各自的约束与机会(go):
    made = comparison([replayed(go(replace(s.CONFIG, allocator=n, game_cap_ppm=10_000))) for n in ALLOCATORS])  # 收紧单场限额，使其起作用
    assert {n: r["chances"]["constraints"] for n, r in made.items()} == {"flat": [], "equal": ["total", "shard_cash"], "risk_limited": ["game", "team", "day", "original_day", "total", "shard_cash"]}
    assert len({(r["chances"]["decisions"], r["chances"]["games_seen"]) for r in made.values()}) == 1  # 同样的决策与场次
    risk = made["risk_limited"]["chances"]
    assert risk["bound_by"] and risk["desired_e6"] > risk["target_e6"] and risk["games_seen"] >= risk["with_edge"] >= risk["funded"] >= risk["ordered"] > 0


def test_缺概率的一场不入选_不补一半(go):
    run = go(data=s.inputs(probs={k: v for k, v in s.PROBS.items() if k != "CCCDDD"}))
    assert reasons(run, 0) == {A: None, C: "forecast_not_yet_available", E: None}


@pytest.mark.parametrize("kw, reason", [({"probs": dict.fromkeys(s.PROBS, ("0.5", "0.49", "0.51"))}, "no_edge"), ({"stale": tuple(s.FINAL)}, "no_usable_book")])
def test_全部拒绝时零交易且现金不变(go, kw, reason):
    run = go(data=s.inputs(**kw))
    r = replayed(run)
    assert set(reasons(run, 0).values()) == {reason} and r["orders"] == [] and r["summary"]["cash_end_e6"] == s.CASH
    assert r["stress"]["all_lose_e6"] == 0 and r["summary"]["fill_rate_ppm"] is None


def test_逐次决策也不会两边都买(go):
    for name in ALLOCATORS:
        run = go(replace(s.CONFIG, allocator=name))
        sides = {}
        for _, p in run.strategy.plans:
            for o in p.orders:
                sides.setdefault(o.event_ticker, set()).add(o.team_id)
        assert all(len(x) == 1 for x in sides.values())


def test_账户一侧的限额独立于策略(go, monkeypatch):
    """策略算错额度时，风控仍拒绝。"""
    monkeypatch.setattr(s, "risk_config", lambda c, *a: risk_config(replace(c, game_cap_ppm=10_000), *a))
    run = go()
    assert replayed(run)["summary"]["spent_e6"] <= 30_000_000 and any("limit:event_e6" in why for _, why in gates(run))


# ---- 延期后的赛日限额：计划与账户须同进同退 ----

HELD, SAME, NEXT = ("AAABBB", "31JAN01"), ("CCCDDD", "31JAN01"), ("EEEFFF", "31JAN02")  # 持仓原定元旦，改到次日；另两场分别在这两天
MOVED_AT = s.START + HOUR
DAYS = replace(s.CONFIG, kelly_ppm=10**6, game_cap_ppm=100_000, team_cap_ppm=100_000, day_cap_ppm=100_000, total_cap_ppm=500_000)


def days_fixture(p, at, g, *args):
    p.page(at, "/milestones", {"milestones": [milestone(g[0], *args, main_game_event_ticker=event(*g))], "cursor": ""}, related_event_ticker=event(*g))


def days_catalog():
    """三场都在 2031 年初；AAABBB 在 MOVED_AT 被得知改到次日。"""
    p = Pages().series(T0)
    rows = [m | {"ticker": f"{event(*g)}-{m['ticker'][-3:]}", "event_ticker": event(*g)} for g in (HELD, SAME, NEXT) for m in pair_markets(g[0])]
    p.markets(T0, rows)
    for (pair, code), start in ((HELD, "2031-01-02T00:00:00Z"), (SAME, "2031-01-02T01:00:00Z"), (NEXT, "2031-01-03T01:00:00Z")):
        days_fixture(p, T0, (pair, code), start)
    days_fixture(p, MOVED_AT, HELD, "2031-01-03T00:00:00Z", iso(MOVED_AT - MIN))
    return p.catalog()


def days_candidate(catalog, g, now):
    a, h = g[0][:3], g[0][3:]
    made = Game(event(*g), f"game-{g[0]}", f"team-{a}", f"team-{h}", f"{event(*g)}-{a}", f"{event(*g)}-{h}", 3, now + 12 * HOUR, now + 12 * HOUR, str(catalog.known_day(event(*g), now)), "REG", 0, RULE, ("p",))
    teams = both_sides(f"team-{a}", f"team-{h}", WinProbability(*map(Fraction, ("0.58", "0.60", "0.62"))), Fraction(0))
    legs = {f"team-{x}": (Leg(f"{event(*g)}-{x}", "yes", ((5000, 10**7),)),) for x in (a, h)}
    return Candidate(made, GameForecast(made.fixture_id, teams, Fraction(0), T0, T0, "syn", "1", ("e",), T0, ("r",)), legs, Fraction("0.07"))


@pytest.mark.parametrize("now, other, bound, limit", [
    (MOVED_AT - 1, SAME, "day", {"limit:station_day_e6", "limit:underlying_e6"}),  # 得知改期之前，两组相同
    (MOVED_AT - 1, NEXT, None, None),
    (MOVED_AT, SAME, "original_day", {"limit:underlying_e6"}),  # 只在原定赛日一组超限
    (MOVED_AT, NEXT, "day", {"limit:station_day_e6"}),  # 只在改期后的一组超限
])  # fmt: skip
def test_延期前后_已有持仓加新单_计划与账户在同一处放行和拒绝(tmp_path, now, other, bound, limit):
    catalog, policy = days_catalog(), EntryPolicy()
    account = PortfolioAccount(tmp_path / "a.db", catalog=catalog, environment=ENV, account="SYN", cash_e6={3: s.CASH}, fees=s.inputs().fees, fee_environment=ENV, precision_e6=100, precision_verified=False,
                               sources={"fees": "synthetic", "scopes": "nba-day/2"}, risk=risk_config(DAYS, "SYN", ENV), start_ns=s.START)  # fmt: skip

    def send(name, g, side_ticker, count, at):
        ref = MarketRef(side_ticker, event(*g), "KXNBAGAME", 3, 100, "binary_1usd")
        return account.on_intents([Intent(ENV, name, "nba_cross_game", ref, "yes", 5000, count, "ioc", at, at + MIN, ("e",), None)], at)

    held = days_candidate(catalog, HELD, s.START)
    assert send("held", HELD, held.game.away_ticker, 12_000, s.START).rejections == ()
    fill = Fill(ENV, "f1", "held", held.game.away_ticker, "yes", 5000, 12_000, "taker", s.START, 1, "book")
    account.on_report(Report("f1", "held", (ENV, fill.ticker), s.START, "fill", fill), s.START)
    account.on_report(Report("c1", "held", (ENV, fill.ticker), s.START, "canceled", OrderClosed(ENV, "held", 12_000, "filled", "c1")), s.START)
    strategy, source = PortfolioStrategy(ENV, DAYS, s.EXECUTION, policy), NbaSource(catalog, policy)
    strategy._of[fill.ticker] = held.game, "team-AAA"
    seen, view = SimpleNamespace(as_of=lambda entity, max_age_ns: source.as_of(entity, now, max_age_ns=max_age_ns)), account.view(now)
    assert view.live_orders == () and view.cost_e6[fill.ticker] == 62_100_000 > account.ledger.max_loss()[fill.ticker]  # 已付费用两边都计入
    c = days_candidate(catalog, other, now)
    p = plan([c], {}, strategy._holdings(seen, view), DAYS, at_ns=now, cash_e6=view.available_e6, step_e2=100, precision_e6=100)
    (o,), cap = p.orders, 100_000_000
    assert all(v <= cap for k in ("day", "original_day") for v in p.exposure[k].values())
    if bound:  # 计划在这一组上用满：再多一步，账户即以同一组拒绝
        assert p.rows[0].bound_by[-1] == bound and p.exposure[bound][{"day": str(c.game.game_day), "original_day": "2031-01-01"}[bound]] > cap - 1_000_000
        ((_, why),) = send("over", other, o.ticker, o.count_e2 + 100, now).rejections
        assert set(why.split(",")) == limit
    else:
        assert o.hold_e6 > 90_000_000 and p.rows[0].bound_by == ("game",)
    assert send("planned", other, o.ticker, o.count_e2, now).rejections == ()
    account.ledger.audit()
    account.close()


def test_延期后两天各有新单_两组各自用满且互不挤占(tmp_path):
    catalog = days_catalog()
    held = days_candidate(catalog, HELD, MOVED_AT)
    h = Holding(event(*HELD), "team-AAA", held.game.teams, held.game.game_day, 3, 62_000_000)
    p = plan([days_candidate(catalog, g, MOVED_AT) for g in (SAME, NEXT)], {}, [h], DAYS, at_ns=MOVED_AT, cash_e6={3: s.CASH}, step_e2=100, precision_e6=100)
    assert {r.event_ticker: r.bound_by[-1] for r in p.rows} == {event(*SAME): "original_day", event(*NEXT): "day"}
    assert all(37_000_000 < r.planned_e6 <= 38_000_000 for r in p.rows)
    assert set(p.exposure["day"]) == set(p.exposure["original_day"]) == {"2031-01-01", "2031-01-02"}


def test_最新一版赛程有矛盾时_按最近一版无矛盾的日期归组():
    p = days_catalog()
    assert str(p.known_day(event(*HELD), T0 - 1)) == "2031-01-01" and str(p.known_day(event(*HELD), MOVED_AT)) == "2031-01-02"
    q = Pages().fixture(T0, "AAABBB").fixture(T0 + 1, "AAABBB", "2030-01-06T00:00:00Z", iso(T0)).fixture(T0 + 2, "AAABBB", "2030-01-07T00:00:00Z", iso(T0)).catalog()
    assert [str(q.known_day(A, T0 + n)) for n in range(3)] == ["2030-01-04", "2030-01-05", "2030-01-04"]


# ---- 市场归属按收到时刻查询 ----

T2 = s.START + HOUR + 30 * MIN  # 前两次决策之后


def with_clash(team, at, flip=1):
    """at 时收到一页异常目录，把该队的市场写在另一场之下，且只列这一条。其余输入不变。"""
    p = s.pages()
    p.markets(at, [market("GGGHHH", "GGG") | {"ticker": s.ticker(team)}])
    return replace(s.inputs(), catalog=NbaCatalog(p.rows[::flip], ENV, APPROVED))


@pytest.mark.parametrize("flip", [1, -1], ids=["追加", "倒序加载"])
@pytest.mark.parametrize("team", ["AAA", "BBB"], ids=["未持有的市场", "已持有的市场"])
def test_未来目录改写市场归属_此前的计划分组风控成交与冻结完全相同(go, team, flip):
    clash, plain, t = with_clash(team, T2, flip), s.inputs(), s.ticker(team)
    a, b = go(data=plain, hours=2), go(data=clash, hours=2)
    assert a.replay.trace_sha256 == b.replay.trace_sha256 and a.strategy.plans == b.strategy.plans and len(a.strategy.plans) == 2  # 回放记录含风控原因、成交与预留
    x, y = replayed(a), replayed(b)
    for made in (x, y):  # 输入内容确实不同，摘要须看得出
        made.pop("conditions"), made.pop("conditions_sha256")
    assert x.pop("inputs_sha256") != y.pop("inputs_sha256") and gates(a) == gates(b) == [] and x == y and x["orders"]
    assert a.account.view(T2 - 1) == b.account.view(T2 - 1) and a.account.frozen_peak_e6 == b.account.frozen_peak_e6
    for now in (s.START, T2 - 1):
        assert scopes(clash.catalog, t, now) == scopes(plain.catalog, t, now) and scopes(clash.catalog, t, now).event == A
    assert scopes(clash.catalog, t, T2) is None is clash.catalog.owner_at(t, T2).value and clash.catalog.owner_at(t, T2).reason == "conflict"
    assert clash.catalog.entry(A, s.START + HOUR, EntryPolicy()).game and clash.catalog.entry(A, T2, EntryPolicy(max_listing_age_ns=HOUR, max_fixture_age_ns=HOUR)).reason == "market_identity_conflict"


@pytest.mark.parametrize("team, later", [("AAA", "no_target"), ("BBB", "holding_unmapped")])
def test_归属矛盾可见之后_计划不再下单_账户也拒绝(go, team, later):
    run = go(data=with_clash(team, T2, -1))
    made = [t for t in run.replay.trace if t["type"] == "decision" and t["at_ns"] >= T2]
    assert not any(i["market"]["event_ticker"] == A for t in made for i in t["intents"])
    if team == "BBB":
        assert {t["reason"] for t in made if t["at_ns"] < s.START + 5 * HOUR} == {later}  # 已持有：整体不加仓
    else:
        assert reasons(run, 2)[A] == "market_identity_conflict" and run.account.ledger.incidents() == []  # 未持有：只有这一场不可入样
    now = s.START + 14 * HOUR
    ref = MarketRef(s.ticker(team), A, "KXNBAGAME", 3, 100, "binary_1usd")
    got = run.account.on_intents([Intent(ENV, "late", "nba_cross_game", ref, "yes", 5000, 100, "ioc", now, now + MIN, ("e",), None)], now)
    assert got.submissions == () and [why for _, why in got.rejections] == ["scope_unknown"]


@pytest.mark.parametrize("flip", [1, -1])
def test_同场两队共用一个市场代码_没有候选也不把一个本簿当作两边(go, flip):
    p = s.pages()
    a, b = pair_markets("AAABBB")
    p.markets(T2, [a, {**b, "ticker": a["ticker"]}][::flip])
    run, plain = go(data=replace(s.inputs(), catalog=p.catalog())), go()
    assert run.strategy.plans[:2] == plain.strategy.plans[:2] and reasons(run, 2)[A] == "market_identity_conflict"
    assert not any(o.event_ticker == A for _, x in run.strategy.plans[2:] for o in x.orders)
    assert scopes(p.catalog(), a["ticker"], T2) is None


@pytest.mark.parametrize("flip", [1, -1])
def test_同刻收到两种归属_从该时刻起拒绝(go, flip):
    """与首次决策前的正常目录同一时刻到达。正常目录此前已收到过，所以更早的查询仍有答案。"""
    at = s.START - MIN
    data = with_clash("BBB", at, flip)
    assert data.catalog.owner_at(s.ticker("BBB"), at - 1).value == (A, "team-BBB") and data.catalog.owner_at(s.ticker("BBB"), at).reason == "conflict"
    run = go(data=data)
    assert reasons(run, 0) == {A: "market_identity_conflict", C: None, E: None, event("GGGHHH"): "market_identity_conflict"} and gates(run) == []
    first = Pages().series(T0)
    first.markets(T0, pair_markets("AAABBB")).markets(T0, [market("GGGHHH", "GGG") | {"ticker": s.ticker("BBB")}])
    assert NbaCatalog(first.rows[::flip], ENV, APPROVED).owner_at(s.ticker("BBB"), T0).reason == "conflict"  # 首次收到即矛盾，不取其一


def test_来历不明的持仓_整体不加仓():
    strategy = PortfolioStrategy(ENV, s.CONFIG, s.EXECUTION, EntryPolicy())
    d = strategy.decide(Clock(s.START, 0, 0), None, Snapshot({3: 1}, {"X": 100}, (), {"X": 1}), {})
    assert d.reason == "holding_unmapped" and strategy.plans == []


# ---- 并列比较的条件 ----


@pytest.mark.parametrize("kw, where", [
    ({"data": s.inputs(postpone_at=None)}, "inputs.nba"),
    ({"data": s.inputs(depth=(s.DEPTH[0], ((5000, 19_900), (5100, 20_000))))}, "inputs.book"),  # 只改一档数量，证据标识与预算都不变
    ({"hours": 2}, "end_ns"),
    ({"cash_e6": 900_000_000}, "account.config.cash_e6.3"),
    ({"latency": LatencyModel(10 * s.MS, 41 * s.MS, 30 * s.MS)}, "latency.send_ns"),
    ({"execution": replace(s.EXECUTION, max_book_age_ns=30 * 10**9)}, "strategy.config.execution.max_book_age_ns"),
    ({"config": replace(s.CONFIG, kelly_ppm=200_000)}, "strategy.config.combine.kelly_ppm"),
])  # fmt: skip
def test_条件有任何不同即拒绝并列_并指出哪里不同(go, kw, where):
    other = kw.pop("config", s.CONFIG)
    a, b = replayed(go()), replayed(go(replace(other, allocator="equal"), **kw))
    assert a["summary"]["budget_e6"] == b["summary"]["budget_e6"]
    with pytest.raises(ValueError, match="不能并列") as e:
        comparison([a, b])
    assert where in str(e.value)


def test_深度不同而证据标识相同_事件流摘要看得出(go):
    data = s.inputs(depth=(s.DEPTH[0], ((5000, 19_900), (5100, 20_000))))
    assert [e.evidence_id for e in data.events] == [e.evidence_id for e in s.inputs().events]
    assert go(data=data).replay.manifest["events_sha256"] != go().replay.manifest["events_sha256"]


def test_同一条件重跑可比_分配方式重复或账户限额另行改过则拒绝(go, monkeypatch):
    a, again, b = (replayed(go(replace(s.CONFIG, allocator=n))) for n in ("risk_limited", "risk_limited", "equal"))
    assert a["conditions_sha256"] == again["conditions_sha256"] == b["conditions_sha256"] and comparison([a, b]) == comparison([again, b])
    with pytest.raises(ValueError, match="重复"):
        comparison([a, again])
    monkeypatch.setattr(s, "risk_config", lambda c, *x: risk_config(replace(c, game_cap_ppm=10_000), *x))
    with pytest.raises(ValueError, match="account.config.risk.limits"):
        comparison([replayed(go()), b])


# ---- 成交归因 ----


def versions(first, later, at=s.START + 30 * MIN):
    """CCCDDD 一场的预测先后两版，(看好的球队, 胜率, 下限, 上限)；其余两场不给概率。"""
    row = lambda v, made, n: ("game-CCCDDD", f"team-{v[0]}", *v[1:], "0", iso(made), iso(made - HOUR), iso(made), f"receipt:{n}", "two_sided", "1", f"sheet:{n}")  # noqa: E731
    return "\n".join(",".join(r) for r in (COLUMNS, row(first, s.START - 2 * HOUR, 1), *([row(later, at, 2)] if later else [])))


CCC, MORE, LESS, DDD = ("CCC", "0.60", "0.58", "0.62"), ("CCC", "0.75", "0.73", "0.77"), ("CCC", "0.59", "0.57", "0.61"), ("DDD", "0.60", "0.58", "0.62")


def only_ccc(first, later):
    """DDD 的盘口过期，看好 CCC 只剩一种买法，首次之后没有补充。"""
    return replace(with_table(versions(first, later)), events=s.market_events(stale=("DDD",)) + s.life())


def test_成交之后预测变化_未成交的委托不改写原持仓的归因与压力(go):
    a, b = (replayed(go(data=only_ccc(CCC, later))) for later in (None, LESS))
    assert [o["filled_e2"] for o in b["orders"]] == [3000, 0, 0] and b["orders"][1]["count_e2"] != a["orders"][1]["count_e2"]  # 后两次确实依据新预测，只是没有成交
    assert a["attribution"] == b["attribution"] and a["stress"] == b["stress"] and b["stress"]["valued"] == "at_decision"
    assert [(x["intent_id"], x["p_win"], x["count_e2"]) for x in b["attribution"]] == [(b["orders"][0]["intent_id"], "3/5", 3000)]


def test_首次全撤后反向成交_不算双向买入(go):
    data = replace(with_table(versions(CCC, DDD)), events=s.market_events(stale=("DDD",)) + s.life())
    data.events = [replace(e, payload=replace(e.payload, asks=())) if e.entity[1] == s.ticker("CCC") and e.kind is Kind.BOOK and e.exchange_at_ns > s.START else e for e in data.events]
    run = go(data=data)
    r = replayed(run)
    assert [(o["outcome_side"], o["filled_e2"] > 0) for o in r["orders"][:2]] == [("yes", False), ("no", True)]
    assert {x["team_id"] for x in r["attribution"]} == {"team-DDD"} and r["attribution"][0]["forecast_evidence_ids"] != []
    assert r["stress"]["all_lose_e6"] == -r["summary"]["spent_e6"] < 0


def test_部分成交后风控拒绝_只归因已入账的成交(go, monkeypatch):
    monkeypatch.setattr(s, "risk_config", lambda c, *x: replace_limits(risk_config(c, *x), event_e6=35_000_000))
    run = go(data=only_ccc(CCC, MORE))  # 新预测要加仓，账户的单场上限不允许
    r = replayed(run)
    assert len(run.strategy.decided) > len(r["orders"]) == 1 and any("limit:event_e6" in why for _, why in gates(run))
    assert [(x["count_e2"], x["p_win"]) for x in r["attribution"]] == [(3000, "3/5")] and r["orders"][0]["count_e2"] > 3000


def replace_limits(cfg, **kw):
    return type(cfg)(cfg.accounts, cfg.environments, cfg.allow_resting, cfg.timezone, dict(cfg.limits) | kw)


# ---- 结算只取账本事实 ----


def life_without(*drop, value=None):
    """drop 为要删去的 (事件种类, 球队)；value 改写赛果，键为球队。"""
    data, out = s.inputs(), []
    for e in data.events:
        if any(e.kind is k and e.entity[1] == s.ticker(team) for k, team in drop):
            continue
        out.append(replace(e, payload=replace(e.payload, yes_value_e4=value[e.entity[1][-3:]])) if value and e.kind is Kind.RESULT and e.entity[1][-3:] in value else e)
    data.events = out
    return data


def test_结算分列待定_待付款与已到账_未到账不算实收(go):
    full = replayed(go())
    gone = [(k, t) for k in (Kind.RESULT, Kind.FUNDS_AVAILABLE) for t in s.FINAL]
    cases = {
        "全部未了结": (gone, {A: "pending", C: "pending", E: "pending"}),
        "只删结果": ([(Kind.RESULT, "BBB")], {A: "pending", C: "paid", E: "paid"}),
        "只删付款": ([(Kind.FUNDS_AVAILABLE, "BBB")], {A: "determined", C: "paid", E: "paid"}),
    }
    for name, (drop, expected) in cases.items():
        run = go(data=life_without(*drop))
        r = replayed(run)
        made, was = ({g["event_ticker"]: g for g in x["settlement"]["games"]} for x in (r, full))
        assert {e: g["status"] for e, g in made.items()} == expected, name
        for e, g in made.items():
            if g["status"] == "paid":
                assert g == was[e]
            else:
                assert g["received_e6"] == 0 and g["net_e6"] is None and g["due_e6"] == (was[e]["received_e6"] if g["status"] == "determined" else 0)
        x = r["summary"]
        assert x["cash_end_e6"] == x["cash_start_e6"] - x["spent_e6"] + x["received_e6"] and x["received_e6"] == sum(g["received_e6"] for g in made.values())
        assert set(x["open_positions"]) == {m["ticker"] for g in made.values() for m in g["markets"] if m["status"] != "paid"}
        assert r["settlement"]["by_game_day_e6"] == ({"2030-01-04": sum(g["net_e6"] for g in made.values() if g["net_e6"] is not None)} if name != "全部未了结" else {})


def test_改变赛果_只改变该场实收(go):
    a, b = replayed(go()), replayed(go(data=life_without(value={"BBB": 10_000})))  # 买的是 BBB 的 NO
    x, y = ({g["event_ticker"]: g for g in r["settlement"]["games"]} for r in (a, b))
    assert x[A]["received_e6"] > 0 == y[A]["received_e6"] and y[A]["status"] == "paid" and y[A]["net_e6"] == -y[A]["cost_e6"] and x[C] == y[C] and x[E] == y[E]
    assert a["summary"]["cash_end_e6"] - b["summary"]["cash_end_e6"] == x[A]["received_e6"]


def test_到账按账户精度取整_不留下虚假的应收(go):
    r = replayed(go(data=life_without(value={"EEE": 4_601, "FFF": 5_399}), execution=replace(s.EXECUTION, precision_e6=10_000)))
    game = next(g for g in r["settlement"]["games"] if g["event_ticker"] == E)
    assert game["status"] == "paid" and game["due_e6"] == 0 and game["received_e6"] % 10_000 == 0


# ---- 快照与命令 ----


def slate():
    return build(s.pages().rows, ENV, s.START, execution=s.EXECUTION, table=s.forecasts(), approvals=APPROVED, schedule=s.SCHEDULE)


def test_快照写出再读回_候选不变且改动即拒绝():
    x = json.loads(json.dumps(slate()))
    found, excluded = candidates(x, "external")
    assert [c.game.event_ticker for c in found] == [A, C, E] and excluded == {} and found[0].taker_rate == Fraction("0.07")
    assert candidates(x, "rating")[1] == dict.fromkeys((A, C, E), "forecast_missing")
    x["games"][0]["taker_rate"] = "0"
    with pytest.raises(ValueError, match="已改动"):
        candidates(x, "external")


@pytest.mark.parametrize("flip", [1, -1], ids=["正序", "倒序"])
def test_条款失效贯通快照与评估(tmp_path, flip):
    """t1 取到不可用的条款，t2 其余页面仍新鲜，t3 重新取到有效条款。"""
    t1, t2, t3 = s.START + HOUR - MIN // 2, s.START + HOUR, s.START + HOUR + MIN
    rows = s.pages().add(t1, "contract_terms_rejected", url=URL, blob_sha256="1" * 64, reason="不是 PDF").series(t3).rows
    c = tmp_path / "c.json"
    c.write_text(json.dumps(CONFIG | {"cash_e6": {"3": 10**9}, "combine": vars(s.CONFIG)}))
    for n, (at, ok) in enumerate(((t1 - 1, True), (t1, False), (t2, False), (t3 - 1, False), (t3, True))):
        made = build(rows[::flip], ENV, at, execution=s.EXECUTION, table=s.forecasts(), approvals=APPROVED, schedule=s.SCHEDULE, policy=EntryPolicy(max_fixture_age_ns=2 * HOUR, max_listing_age_ns=2 * HOUR))
        found, excluded = candidates(json.loads(json.dumps(made)), "external")
        a, out = tmp_path / f"s{n}.json", tmp_path / f"r{n}.json"
        a.write_text(json.dumps(made))
        assert main(["evaluate", *lic(tmp_path), "--slate", str(a), "--config", str(c), "--out", str(out)]) == (0 if ok else 3)
        orders = [o for x in json.loads(out.read_text())["allocators"].values() for o in x["orders"]]
        if ok:
            assert found and orders
        else:
            assert found == [] and set(excluded.values()) == {"needs_mapping"} and orders == []


def test_未批准的规则全部不可用():
    x = build(s.pages().rows, ENV, s.START, execution=s.EXECUTION, approvals=())
    assert {g["reason"] for g in x["games"]} == {"needs_mapping"}
    for made in (x, slate()):  # 入样与否都带着赛程版本，供核对漏页与迟到
        assert [[(v["selected"], v["conflict"], v["pages"]) for v in g["fixture_versions"]] for g in made["games"]] == [[(True, False, 2)]] * 3


CONFIG = {"combine": {**vars(s.CONFIG), "budget_e6": None}, "step_e2": 100, "precision_e6": 100, "cash_e6": {}}


def test_命令_先生成快照再评估_没有净收益结论(tmp_path):
    a, c, out = tmp_path / "s.json", tmp_path / "c.json", tmp_path / "r.json"
    c.write_text(json.dumps(CONFIG))
    assert main(["build", "--synthetic", "--out", str(a)]) == 0
    evaluate = ["evaluate", "--slate", str(a), "--config", str(c), "--out"]
    assert main([*evaluate, str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["net_return"] is None and set(r["allocators"]) == set(ALLOCATORS) and r["allocators"]["risk_limited"]["orders"] == []
    assert main([*evaluate, str(tmp_path / "r2.json"), "--source", "rating"]) == 3
    c.write_text(json.dumps(CONFIG | {"cash_e6": {"3": 10**9}, "combine": vars(s.CONFIG)}))
    assert main([*evaluate, str(tmp_path / "r3.json")]) == 0
    assert json.loads((tmp_path / "r3.json").read_text())["allocators"]["risk_limited"]["orders"]
    c.write_text("{}")
    assert main([*evaluate, str(tmp_path / "r4.json")]) == 1
    for bad in ([*evaluate, str(out)], ["evaluate", "--synthetic", "--slate", str(a), "--out", str(tmp_path / "x")], ["build", "--out", str(tmp_path / "x")]):
        with pytest.raises(SystemExit) as e:
            main(bad)
        assert e.value.code == 2


@pytest.mark.parametrize("budget", [s.CONFIG.budget_e6, None], ids=["有预算", "无预算"])
@pytest.mark.parametrize("text", [
    '"precision_e6": -1000000', '"precision_e6": 0', '"precision_e6": 1000', '"precision_e6": true', '"step_e2": 0', '"step_e2": -100', '"step_e2": 1.0', '"step_e2": true',
    '"cash_e6": {"3": -1}', '"cash_e6": {"3": true}', '"cash_e6": {"3": 1.5}', '"cash_e6": {"3": 1, "03": 1}', '"cash_e6": {"+3": 1}', '"cash_e6": {" 3": 1}', '"cash_e6": {"３": 1}', '"cash_e6": {"-3": 1}', '"cash_e6": {"": 1}',
    '"cash_e6": {"3": 1, "3": 2}', '"cash_e6": [3]', '"step_e2": 100, "step_e2": 1',
])  # fmt: skip
def test_命令_配置里的精度步长现金不合法_退出一且不写报告(tmp_path, capsys, text, budget):
    good = {"combine": vars(s.CONFIG) | {"budget_e6": budget}, "step_e2": 100, "precision_e6": 100, "cash_e6": {"3": 10**9}}
    a, c, out = tmp_path / "s.json", tmp_path / "c.json", tmp_path / "r.json"
    a.write_text(json.dumps(slate()))
    evaluate = ["evaluate", *lic(tmp_path), "--slate", str(a), "--config", str(c), "--out", str(out)]
    key = text.split('"')[1]
    c.write_text("{" + ", ".join([f'"{k}": {json.dumps(v)}' for k, v in good.items() if k != key] + [text]) + "}")
    assert main(evaluate) == 1 and not out.exists() and "输入不合法：ValueError" in capsys.readouterr().err
    c.write_text(json.dumps(good))
    assert main(evaluate) == 0 and out.exists()


def test_命令_合成场景三种分配并列(tmp_path):
    assert main(["evaluate", "--synthetic", "--out", str(tmp_path / "r.json")]) == 0
    r = json.loads((tmp_path / "r.json").read_text())
    assert r["comparison"]["flat"]["spent_e6"] == 0 < r["comparison"]["risk_limited"]["spent_e6"] < r["comparison"]["equal"]["spent_e6"]
    assert len({x["inputs_sha256"] for x in r["allocators"].values()}) == 1


DENIED = {"只准使用": {"store": "unknown"}, "禁止留存": {"store": "denied"}, "只准留存": {"local_use": "denied"}, "未知": {"local_use": "unknown", "store": "unknown"}}


@pytest.mark.parametrize("flag", [[], ["--exploratory-forecasts"]], ids=["平时", "探索"])
def test_命令_外部概率表没有许可时不打开_内置页也一样(tmp_path, monkeypatch, flag):
    opened, table, out = [], tmp_path / "p.csv", tmp_path / "s.json"
    table.write_text(rows())
    monkeypatch.setattr("kqr.nba.__main__.ForecastTable", lambda *a, **k: opened.append(a) or ForecastTable(*a, **k))
    build_ = ["build", "--synthetic", "--forecasts", str(table), *flag, "--out", str(out)]
    for args in ([], lic(tmp_path, KINDS)):
        assert main([*build_, *args]) == 1 and not opened and not out.exists()
    for states in DENIED.values():
        assert main([*build_, *lic(tmp_path, **states)]) == 1 and not opened and not out.exists()
    assert main([*build_, *lic(tmp_path, ("forecast",))]) == 0 and len(opened) == 1 and uses_table(json.loads(out.read_text()))


def test_命令_评估按快照所含来源核对许可_撤回后不沿用(tmp_path):
    table, c = tmp_path / "p.csv", tmp_path / "c.json"
    table.write_text(rows())
    c.write_text(json.dumps(CONFIG))
    a, plain = tmp_path / "s.json", tmp_path / "plain.json"
    assert main(["build", "--synthetic", *lic(tmp_path), "--forecasts", str(table), "--out", str(a)]) == 0
    made = json.loads(a.read_text())
    for g in made["games"]:
        g.get("forecasts", {}).pop("external", None), g.pop("external_rows", None)
    made["sha256"] = digest({k: v for k, v in made.items() if k != "sha256"})
    plain.write_text(json.dumps(made))  # 自称合成、不含概率表，但不是内置场景的原样快照
    run = lambda x, n, *args: main(["evaluate", "--slate", str(x), "--config", str(c), "--source", "market_mid", *args, "--out", str(tmp_path / n)])  # noqa: E731
    assert run(a, "r0") == run(plain, "r0") == 1
    for states in DENIED.values():
        assert run(a, "r0", *lic(tmp_path, **states)) == 1
    assert run(a, "r0", *lic(tmp_path, KINDS)) == 1 and not (tmp_path / "r0").exists()  # 只用市场中价，快照里仍含概率表
    assert run(plain, "r1", *lic(tmp_path, KINDS)) == 0 and run(a, "r2", *lic(tmp_path)) == 0


@pytest.mark.parametrize("command", ["build", "evaluate"])
@pytest.mark.parametrize("fault", ["撤回", "写失败", "别处先写成"])
def test_命令_发布前撤回或写失败不留文件_也不覆盖别处写成的(tmp_path, monkeypatch, command, fault):
    table, c, a, out = (tmp_path / n for n in ("p.csv", "c.json", "s.json", "out.json"))
    table.write_text(rows())
    c.write_text(json.dumps(CONFIG))
    assert main(["build", "--synthetic", *lic(tmp_path), "--forecasts", str(table), "--out", str(a)]) == 0
    args = {"build": ["build", "--synthetic", "--forecasts", str(table)], "evaluate": ["evaluate", "--slate", str(a), "--config", str(c)]}[command]
    before = {p.name for p in tmp_path.iterdir()}

    def hit(fd):
        if fault == "撤回":
            lic(tmp_path, store="denied")
        elif fault == "写失败":
            raise OSError("磁盘")
        else:
            out.write_text("别处")

    monkeypatch.setattr("kqr.nba.__main__.sync", hit)
    assert main([*args, *lic(tmp_path), "--out", str(out)]) == 1
    assert {p.name for p in tmp_path.iterdir()} == before | ({"out.json"} if fault == "别处先写成" else set()) and (fault != "别处先写成" or out.read_text() == "别处")


def test_命令_登记里有重复键即拒绝_不打开概率表(tmp_path, monkeypatch):
    opened, table, out = [], tmp_path / "p.csv", tmp_path / "s.json"
    table.write_text(rows())
    monkeypatch.setattr("kqr.nba.__main__.ForecastTable", lambda *a, **k: opened.append(a) or ForecastTable(*a, **k))
    args = lic(tmp_path, ("forecast",))
    yes, no = '{"local_use": "allowed", "store": "allowed", "basis": "合成数据"}', '{"local_use": "denied", "store": "denied"}'
    for text in (f'{{"forecast": {no}, "forecast": {yes}}}', f'{{"forecast": {yes}, "forecast": {no}}}', f'{{"forecast": {yes[:-1]}, "store": "denied"}}}}', f'{{"forecast": {{"store": "denied", {yes[1:]}}}'):
        (tmp_path / "licenses.json").write_text(text, encoding="utf-8")
        assert main(["build", "--synthetic", *args, "--forecasts", str(table), "--out", str(out)]) == 1 and not opened and not out.exists()
    (tmp_path / "licenses.json").write_text(f'{{"forecast": {yes}}}', encoding="utf-8")
    assert main(["build", "--synthetic", *args, "--forecasts", str(table), "--out", str(out)]) == 0
