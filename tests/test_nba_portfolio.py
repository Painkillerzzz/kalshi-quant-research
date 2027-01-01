"""NBA-02 最小验收场景：同日三场、两场重叠、一场延期，接入回放、风控与正式账本。全部为合成数据，不代表收益。"""

import json
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import pytest

from kqr.ledger.types import Fill, Intent, MarketRef, OrderClosed
from kqr.nba import scenario as s
from kqr.nba.__main__ import main
from kqr.nba.combine import ALLOCATORS, Candidate, Holding, Leg, plan
from kqr.nba.fixtures import EntryPolicy, Game, NbaCatalog
from kqr.nba.forecasts import COLUMNS, ForecastTable, GameForecast, WinProbability, both_sides
from kqr.nba.report import comparison, replayed
from kqr.nba.slate import build, candidates
from kqr.nba.strategy import NbaSource, PortfolioAccount, PortfolioStrategy, Snapshot, risk_config, scopes
from kqr.nba.synthetic import APPROVED, ENV, HOUR, MIN, RULE, T0, Pages, event, iso, market, milestone, pair_markets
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
    assert paid[E]["payout_e6"] == r_count(r, E) * 4_600 and paid[C]["payout_e6"] == 0 and paid[A]["net_e6"] > 0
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
    for k in ("trace_sha256", "inputs_sha256"):  # 原始页的行序与记录编号本就不同，结论须相同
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


def rows(seen=s.START - HOUR, ref="receipt", flip=1):
    """每场两队各一行，证据不同。"""
    out = []
    for p, (mid, low, high) in s.PROBS.items():
        both = (p[:3], mid, low, high), (p[3:], *(f"{1 - float(x):.2f}" for x in (mid, high, low)))
        out += [(f"game-{p}", f"team-{t}", *v, "0", iso(s.START - 2 * HOUR), iso(s.START - 3 * HOUR), iso(seen), ref and f"{ref}:{t}", "two_sided", "1", f"sheet:{t}") for t, *v in both]
    return "\n".join(",".join(r) for r in (COLUMNS, *out[::flip]))


def with_table(text, **kw):
    table = ForecastTable(text, **kw)
    data = s.inputs()
    return replace(data, table=table, digests=data.digests | {"forecast": table.sha256})


def test_概率表换行序后回放记录与摘要逐项相同(go):
    a, b = go(data=with_table(rows())), go(data=with_table(rows(flip=-1)))
    assert a.replay.trace_sha256 == b.replay.trace_sha256 and replayed(a) == replayed(b) and replayed(a)["orders"]
    assert a.strategy.plans == b.strategy.plans and a.strategy.candidates == b.strategy.candidates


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
        assert main(["build", "--synthetic", "--forecasts", str(f), *flag, "--out", str(tmp_path / f"s{n}.json")]) == 0
    c.write_text(json.dumps(CONFIG))
    run = lambda n, out: main(["evaluate", "--slate", str(tmp_path / f"s{n}.json"), "--config", str(c), "--out", str(tmp_path / out)])  # noqa: E731
    assert run(0, "r0.json") == 3 and run(1, "r1.json") == 0
    assert json.loads((tmp_path / "r1.json").read_text())["exploratory"] is True
    c.write_text(json.dumps(CONFIG | {"cash_e6": {"3": 10**9}, "combine": vars(s.CONFIG)}))
    assert run(1, "r2.json") == 1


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
    made = Game(event(*g), f"game-{g[0]}", f"team-{a}", f"team-{h}", f"{event(*g)}-{a}", f"{event(*g)}-{h}", 3, T0, T0, str(catalog.known_day(event(*g), now)), "REG", 0, RULE, ("p",))
    teams = both_sides(f"team-{a}", f"team-{h}", WinProbability(*map(Fraction, ("0.58", "0.60", "0.62"))), Fraction(0))
    legs = {f"team-{x}": (Leg(f"{event(*g)}-{x}", "yes", ((5000, 10**7),)),) for x in (a, h)}
    return Candidate(made, GameForecast(made.fixture_id, teams, Fraction(0), T0, T0, "syn", "1", ("e",)), legs, Fraction("0.07"))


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
    p = plan([c], {}, strategy._holdings(seen, view), DAYS, cash_e6=view.available_e6, step_e2=100, precision_e6=100)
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
    p = plan([days_candidate(catalog, g, MOVED_AT) for g in (SAME, NEXT)], {}, [h], DAYS, cash_e6={3: s.CASH}, step_e2=100, precision_e6=100)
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
    assert gates(a) == gates(b) == [] and replayed(a) == replayed(b) and replayed(a)["orders"]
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
    assert reasons(run, 0) == {A: "market_identity_conflict", C: None, E: None, event("GGGHHH"): "fixture_not_yet_available"} and gates(run) == []
    first = Pages().series(T0)
    first.markets(T0, pair_markets("AAABBB")).markets(T0, [market("GGGHHH", "GGG") | {"ticker": s.ticker("BBB")}])
    assert NbaCatalog(first.rows[::flip], ENV, APPROVED).owner_at(s.ticker("BBB"), T0).reason == "conflict"  # 首次收到即矛盾，不取其一


def test_来历不明的持仓_整体不加仓():
    strategy = PortfolioStrategy(ENV, s.CONFIG, s.EXECUTION, EntryPolicy())
    d = strategy.decide(Clock(s.START, 0, 0), None, Snapshot({3: 1}, {"X": 100}, (), {"X": 1}), {})
    assert d.reason == "holding_unmapped" and strategy.plans == []


def test_输入不同不得并列比较(go):
    a, b = go(), go(replace(s.CONFIG, allocator="equal"), s.inputs(postpone_at=None))
    with pytest.raises(ValueError, match="不能并列"):
        comparison([replayed(a), replayed(b)])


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


def test_命令_合成场景三种分配并列(tmp_path):
    assert main(["evaluate", "--synthetic", "--out", str(tmp_path / "r.json")]) == 0
    r = json.loads((tmp_path / "r.json").read_text())
    assert r["comparison"]["flat"]["spent_e6"] == 0 < r["comparison"]["risk_limited"]["spent_e6"] < r["comparison"]["equal"]["spent_e6"]
    assert len({x["inputs_sha256"] for x in r["allocators"].values()}) == 1
