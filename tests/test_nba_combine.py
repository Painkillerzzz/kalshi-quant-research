"""NBA 概率表与跨场分配（NBA-02）。数据全部虚构。"""

from dataclasses import replace
from fractions import Fraction
from itertools import permutations

import pytest

from kqr.core.canonical import utc_ns
from kqr.core.visibility import Answer
from kqr.ledger.book import PRECISIONS_E6, Book
from kqr.ledger.types import FeeTerms, Intent, MarketRef
from kqr.nba.combine import ALLOCATORS, Candidate, Config, Holding, Leg, Stake, hold_e6, plan, stress
from kqr.nba.fixtures import EntryPolicy, Game, Quote
from kqr.nba.forecasts import COLUMNS, ForecastTable, GameForecast, WinProbability, both_sides, market_mid, rating
from kqr.nba.strategy import Execution
from kqr.nba.synthetic import HOUR, MIN, RULE, T0, event, standard

F = Fraction
RATE = F("0.07")
CFG = Config("risk_limited", 1_000_000_000, 100, 250_000, 50_000, 60_000, 100_000, 200_000)
KW = {"at_ns": T0, "cash_e6": {3: 10**12}, "step_e2": 100, "precision_e6": 100}


def game(pair, day="2030-01-04", shard=3, away=None, code="30JAN04"):
    a, h = pair[:3], pair[3:]
    return Game(event(pair, code), f"game-{pair}", f"team-{away or a}", f"team-{h}", f"{pair}-{a}", f"{pair}-{h}", shard, T0 + 12 * HOUR, T0 + 12 * HOUR, day, "REG", 0, RULE, ("p",))


def cand(pair, p="0.60", *, band="0.02", ask=5000, size=10**7, away_legs=None, home_legs=None, **kw):
    """看好客队。客队 YES 与主队 NO 支付相同。"""
    g, mid, w = game(pair, **kw), F(p), F(band)
    teams = both_sides(g.away_team_id, g.home_team_id, WinProbability(mid - w, mid, mid + w), F(0))
    legs = {
        g.away_team_id: away_legs if away_legs is not None else (Leg(g.away_ticker, "yes", ((ask, size),)),),
        g.home_team_id: home_legs if home_legs is not None else (Leg(g.home_ticker, "yes", ((ask, size),)),),
    }
    return Candidate(g, GameForecast(g.fixture_id, teams, F(0), T0, T0, "syn", "1", ("e",), T0, ("r",)), legs, RATE)


SLATE = [cand("AAABBB", "0.62"), cand("CCCDDD", "0.60"), cand("EEEFFF", "0.58"), cand("GGGHHH", "0.50")]


def csv(*rows):
    """没有另写首次可用时刻的，与生成同时。"""
    rows = [{"available_at": r.get("generated_at", "2030-01-04T11:00:00Z"), **r} for r in rows]
    base = {"available_ref": "receipt:1", "fixture_id": "game-AAABBB", "team_id": "team-AAA", "p_win": "0.6", "p_low": "0.55", "p_high": "0.65", "p_void": "0", "generated_at": "2030-01-04T11:00:00Z",
            "data_cutoff": "2030-01-04T10:00:00Z", "model_id": "ext", "model_version": "1", "evidence_id": "sheet:1"}  # fmt: skip
    return "\n".join([",".join(COLUMNS), *(",".join((base | r)[c] for c in COLUMNS) for r in rows)])


# ---- 分配 ----


def test_调换候选与持仓的次序_结果完全相同():
    held = [Holding(event("IIIJJJ"), "team-III", ("team-III", "team-JJJ"), "2030-01-04", 3, 7_000_001), Holding(event("AAABBB"), "team-AAA", ("team-AAA", "team-BBB"), "2030-01-04", 3, 5_000_003)]
    for cfg in (CFG, replace(CFG, allocator="equal"), replace(CFG, allocator="flat")):
        first = plan(SLATE, {"x": "no"}, held, cfg, **KW)
        for order in permutations(SLATE):
            assert plan(order, {"x": "no"}, held[::-1], cfg, **KW) == first


def test_每场恰有一行_不入选的也写明原因():
    p = plan(SLATE, {event("KKKLLL"): "fixture_postponed"}, [], CFG, **KW)
    got = {r.event_ticker[-6:]: r.reason for r in p.rows}
    assert got == {"AAABBB": None, "CCCDDD": None, "EEEFFF": None, "GGGHHH": "no_edge", "KKKLLL": "fixture_postponed"}


def test_各级限额都按全部输光计_且不超过():
    cfg = replace(CFG, day_cap_ppm=80_000)
    p, b = plan(SLATE, {}, [], cfg, **KW), CFG.budget_e6
    assert max(p.exposure["game"].values()) <= b * CFG.game_cap_ppm // 10**6
    assert max(p.exposure["team"].values()) <= b * CFG.team_cap_ppm // 10**6
    assert p.exposure["day"]["2030-01-04"] <= b * cfg.day_cap_ppm // 10**6
    assert p.exposure["day"]["2030-01-04"] == p.exposure["total"]["all"] == sum(o.hold_e6 for o in p.orders) > b * 7 // 100
    assert all("day" in r.bound_by for r in p.rows if not r.reason)


def test_同一球队连打两场_合并受球队限额():
    a, b = cand("AAABBB", "0.7"), cand("CCCDDD", "0.7", day="2030-01-05", away="AAA")
    p = plan([a, b], {}, [], CFG, **KW)
    assert p.exposure["team"]["team-AAA"] <= 60_000_000 < p.exposure["game"][event("AAABBB")] + 50_000_000
    assert all("team" in r.bound_by for r in p.rows)


def test_同场两种买法合并为一个敞口_先买便宜的():
    """客队 YES 卖 0.50，主队市场买价 0.51 即客队方向只要 0.49。深度各自有限，两张委托共享同一场限额。"""
    legs = (Leg("AAABBB-AAA", "yes", ((5000, 3000),)), Leg("AAABBB-BBB", "no", ((5100, 2000),)))
    p = plan([cand("AAABBB", away_legs=legs)], {}, [], CFG, **KW)
    assert [(o.ticker, o.outcome_side, o.count_e2) for o in p.orders] == [("AAABBB-BBB", "no", 2000), ("AAABBB-AAA", "yes", 3000)]
    assert p.exposure["game"] == {event("AAABBB"): sum(o.hold_e6 for o in p.orders)}
    tight = plan([cand("AAABBB", away_legs=legs)], {}, [], replace(CFG, game_cap_ppm=12_000), **KW)
    assert sum(o.hold_e6 for o in tight.orders) <= 12_000_000


def test_两队都有优势时只取一边():
    """两边卖价都低于各自胜率，不同时买入两队当作分散。"""
    p = plan([cand("AAABBB", "0.50", band="0.01", ask=4000)], {}, [], CFG, **KW)
    assert len(p.orders) == 1 and p.rows[0].team_id == "team-AAA"


def test_已持有另一边时不反向加仓():
    held = [Holding(event("AAABBB"), "team-BBB", ("team-AAA", "team-BBB"), "2030-01-04", 3, 10_000)]
    p = plan(SLATE[:1], {}, held, CFG, **KW)
    assert p.orders == () and p.rows[0].reason == "opposite_held" and p.rows[0].held_e6 == 10_000


def test_已冻结在别场的资金占用预算与同日限额():
    """延期的那场不能再入样，但钱还压着。"""
    held = [Holding(event("IIIJJJ"), "team-III", ("team-III", "team-JJJ"), "2030-01-04", 3, 60_000_000)]
    p = plan(SLATE, {event("IIIJJJ"): "void_expected"}, held, CFG, **KW)
    assert sum(o.hold_e6 for o in p.orders) <= 40_000_000 and p.exposure["day"]["2030-01-04"] <= 100_000_000
    assert next(r for r in p.rows if r.reason == "void_expected").held_e6 == 60_000_000
    full = plan(SLATE, {}, [replace(held[0], cost_e6=150_000_000)], CFG, **KW)
    assert full.orders == () and {r.reason for r in full.rows} == {"at_limit", "no_edge"}


def test_现金按分片限制():
    p = plan([*SLATE[:2], cand("KKKLLL", "0.6", shard=5)], {}, [], CFG, at_ns=T0, cash_e6={3: 30_000_000, 5: 0}, step_e2=100, precision_e6=100)
    assert sum(o.hold_e6 for o in p.orders) <= 30_000_000 and not any(o.event_ticker == event("KKKLLL") for o in p.orders)
    assert all("shard" in r.bound_by for r in p.rows)


def test_过期的一侧不用_也不拿对面深度代替():
    stale = Leg("AAABBB-AAA", "yes", (), "stale")
    only = plan([cand("AAABBB", away_legs=(stale,), home_legs=(Leg("AAABBB-BBB", "yes", (), "stale"),))], {}, [], CFG, **KW)
    assert only.orders == () and only.rows[0].reason == "no_usable_book" and only.rows[0].unusable_legs == (("AAABBB-AAA", "yes", "stale"), ("AAABBB-BBB", "yes", "stale"))
    other = plan([cand("AAABBB", away_legs=(stale, Leg("AAABBB-BBB", "no", ((5000, 500),))))], {}, [], CFG, **KW)
    assert [(o.ticker, o.count_e2) for o in other.orders] == [("AAABBB-BBB", 500)]


def test_深处的档没有优势就不吃():
    p = plan([cand("AAABBB", away_legs=(Leg("AAABBB-AAA", "yes", ((5000, 300), (5500, 300), (5900, 10**7))),))], {}, [], CFG, **KW)
    assert [(o.limit_yes_e4, o.count_e2) for o in p.orders] == [(5500, 600)]  # 0.58 − 0.59 已为负


def test_全部无优势时持有现金():
    for name in ("equal", "risk_limited"):
        p = plan([cand("AAABBB", "0.5"), cand("CCCDDD", "0.5")], {}, [], replace(CFG, allocator=name), **KW)
        assert p.orders == () and {r.reason for r in p.rows} == {"no_edge"} and p.exposure["total"] == {}


def test_等额对照只看场数与总额_各场相等():
    p = plan(SLATE, {}, [], replace(CFG, allocator="equal"), **KW)
    assert {r.desired_e6 for r in p.rows if not r.reason} == {66_666_666}
    assert p.exposure["total"]["all"] <= 200_000_000 and max(p.exposure["game"].values()) > 50_000_000  # 没有单场限额


def test_没有预算时只做归一化研究():
    p = plan(SLATE, {}, [], replace(CFG, budget_e6=None), **KW | {"cash_e6": {}})
    assert p.orders == () and sum(r.target_e6 for r in p.rows) in range(90 * 10**9, 10**11 + 1)  # 只有占单位的比例有意义；逐级缩减不回填，所以可能用不满


@pytest.mark.parametrize("bad", [{"allocator": "votes"}, {"game_cap_ppm": 1_000_001}, {"kelly_ppm": -1}, {"min_edge_e4": 1.0}, {"budget_e6": True}])
def test_配置不合法即拒绝(bad):
    with pytest.raises(ValueError):
        replace(CFG, **bad)
    with pytest.raises(ValueError, match="恰好"):
        Config.load({k: v for k, v in vars(CFG).items() if k != "kelly_ppm"})


def test_同一场不得出现两次():
    with pytest.raises(ValueError, match="多次"):
        plan([SLATE[0], SLATE[0]], {}, [], CFG, **KW)


@pytest.mark.parametrize("precision", PRECISIONS_E6)
@pytest.mark.parametrize("side, limit, count, step", [("yes", 5300, 700, 100), ("no", 3100, 12_300, 100), ("yes", 100, 1, 1), ("no", 9900, 77, 1)])
def test_占用与账本的预留一致(side, limit, count, step, precision):
    ref = MarketRef("M", "E", "S", 3, step, "binary_1usd")
    fee = FeeTerms("v", "0.07", None, 0, None, "scenario")
    i = Intent("synthetic", "i", "s", ref, side, limit, count, "ioc", 1, 2, ("e",), None)
    assert Book("synthetic", precision, False).quote(i, (fee,)) == hold_e6(RATE, side, limit, count, step, precision)


@pytest.mark.parametrize("precision", PRECISIONS_E6)
@pytest.mark.parametrize("step", [1, 100, 1000])
@pytest.mark.parametrize("allocator", ["equal", "risk_limited"])
def test_合法的精度与步长_各侧占用不超过现金目标与限额(precision, step, allocator):
    """第一场只有 YES 可买，第二场买对手的 NO；现金从紧到宽。"""
    no_side = (Leg("CCCDDD-DDD", "no", ((5000, 10**7),)),)
    slate, seen = [cand("AAABBB"), cand("CCCDDD", away_legs=no_side)], set()
    for cash in (0, 700_000, 30_000_001, 10**12):
        p = plan(slate, {}, [], replace(CFG, allocator=allocator), at_ns=T0, cash_e6={3: cash}, step_e2=step, precision_e6=precision)
        assert all(o.hold_e6 == hold_e6(RATE, o.outcome_side, o.limit_yes_e4, o.count_e2, step, precision) > 0 and o.count_e2 % step == 0 for o in p.orders)
        assert sum(o.hold_e6 for o in p.orders) <= cash and all(0 <= r.planned_e6 <= r.target_e6 for r in p.rows)
        caps = {"total": CFG.total_cap_ppm} | ({"game": CFG.game_cap_ppm, "team": CFG.team_cap_ppm, "day": CFG.day_cap_ppm} if allocator == "risk_limited" else {})
        assert all(v <= CFG.budget_e6 * cap // 10**6 for kind, cap in caps.items() for v in p.exposure[kind].values())
        seen |= {o.outcome_side for o in p.orders}
    assert seen == {"yes", "no"}


BAD_UNITS = [{"precision_e6": x} for x in (-1_000_000, -100, 0, 1, 1000, 100.0, True, "100", None)] + [{"step_e2": x} for x in (0, -100, 1.0, True, "1", None)]
BAD_CASH = [{"cash_e6": x} for x in ({3: -1}, {3: True}, {3: 1.5}, {3: "1"}, {3: None}, {"3": 1}, {True: 1}, {-1: 1}, [3])]


@pytest.mark.parametrize("bad", BAD_UNITS + BAD_CASH, ids=str)
@pytest.mark.parametrize("budget", [CFG.budget_e6, None])
def test_精度步长现金不合法_规划入口拒绝(bad, budget):
    with pytest.raises(ValueError, match="步长|精度|现金"):
        plan(SLATE, {}, [], replace(CFG, budget_e6=budget), **KW | bad)
    if "cash_e6" not in bad:
        with pytest.raises(ValueError):
            Execution(**{"step_e2": 100, "precision_e6": 100} | bad)
        with pytest.raises(ValueError):
            hold_e6(RATE, "yes", 5000, 100, **{"step_e2": 100, "precision_e6": 100} | bad)


ASK = ((5000, 10**7),)
GOOD, OTHER = cand("AAABBB"), cand("CCCDDD", "0.50")
AWAY, HOME = GOOD.game.teams
YES_A, YES_B, NO_A, NO_B = Leg("AAABBB-AAA", "yes", ASK), Leg("AAABBB-BBB", "yes", ASK), Leg("AAABBB-AAA", "no", ASK), Leg("AAABBB-BBB", "no", ASK)


def sided(away, home):
    return replace(GOOD, legs={AWAY: away, HOME: home})


MISMATCHED = {
    "两队的买法互换": sided((YES_B,), (YES_A,)),
    "本队市场的_NO": sided((NO_A,), (YES_B,)),
    "对手市场的_YES": sided((YES_A, YES_B), ()),
    "不看好的一侧错": sided((YES_A,), (YES_A,)),
    "不可用的腿也不能错": sided((YES_A,), (Leg("AAABBB-AAA", "yes", (), "stale"),)),
    "别场的市场": sided((Leg("CCCDDD-CCC", "yes", ASK),), ()),
    "同一买法重复": sided((YES_A, YES_A), ()),
    "同一买法重复_深度不同": sided((NO_B, Leg("AAABBB-BBB", "no", ((4900, 100),))), ()),
    "少列一队": replace(GOOD, legs={AWAY: (YES_A,)}),
    "多列一队": replace(GOOD, legs={AWAY: (YES_A,), HOME: (), "team-CCC": ()}),
    "球队相同_场次不同的概率": replace(GOOD, forecast=replace(GOOD.forecast, fixture_id="game-AAABBB-2")),
    "别队的概率": replace(GOOD, forecast=replace(GOOD.forecast, teams=OTHER.forecast.teams)),
    "两个市场相同": replace(GOOD, game=replace(GOOD.game, home_ticker="AAABBB-AAA"), legs={AWAY: (YES_A,), HOME: ()}),
}


@pytest.mark.parametrize("allocator", ALLOCATORS)
@pytest.mark.parametrize("bad", MISMATCHED.values(), ids=MISMATCHED.keys())
def test_概率球队市场方向对不上即拒绝_与分配方式和次序无关(allocator, bad):
    for budget in (CFG.budget_e6, 0, None):
        for slate in ([bad], [bad, OTHER], [OTHER, bad]):
            with pytest.raises(ValueError, match="AAABBB"):
                plan(slate, {}, [], replace(CFG, allocator=allocator, budget_e6=budget), **KW)


@pytest.mark.parametrize("away, home, bought", [
    ((YES_A,), (), {("AAABBB-AAA", "yes")}),
    ((NO_B,), (), {("AAABBB-BBB", "no")}),
    ((YES_A, NO_B), (YES_B, NO_A), {("AAABBB-AAA", "yes"), ("AAABBB-BBB", "no")}),
    ((NO_B, YES_A), (NO_A,), {("AAABBB-AAA", "yes"), ("AAABBB-BBB", "no")}),
    ((Leg("AAABBB-AAA", "yes", (), "stale"), NO_B), (Leg("AAABBB-BBB", "yes"),), {("AAABBB-BBB", "no")}),
    ((Leg("AAABBB-AAA", "yes"),), (), set()),
])  # fmt: skip
def test_合法的买法子集照常(away, home, bought):
    away = tuple(Leg(x.ticker, x.outcome_side, tuple((p, 300) for p, _ in x.levels), x.reason) for x in away)  # 深度小，两种买法都要用到
    got = plan([sided(away, home)], {}, [], CFG, **KW)
    assert {(o.ticker, o.outcome_side) for o in got.orders} == bought and all(o.team_id == AWAY and o.count_e2 == 300 for o in got.orders)
    assert (got.rows[0].reason is None) == bool(bought)


def test_不同场次不得共用赛程或市场():
    twin = replace(GOOD, game=replace(GOOD.game, event_ticker=event("AAABBB", "30JAN05")))  # 另一事件代码，同一批市场：同一份深度会用两次
    with pytest.raises(ValueError, match="同一赛程或同一市场"):
        plan([GOOD, twin], {}, [], CFG, **KW)


def test_持仓的球队须与场次相符():
    for team, teams in (("team-CCC", (AWAY, HOME)), ("team-CCC", ("team-CCC", "team-DDD")), (AWAY, (AWAY, AWAY))):
        with pytest.raises(ValueError, match="持仓球队"):
            plan([GOOD], {}, [Holding(GOOD.game.event_ticker, team, teams, "2030-01-04", 3, 1)], CFG, **KW)


def timed(c, cutoff=T0, made=T0, seen=T0):
    return replace(c, forecast=replace(c.forecast, data_cutoff_ns=cutoff, generated_at_ns=made, available_at_ns=seen))


@pytest.mark.parametrize("allocator", ALLOCATORS)
def test_决策时刻还不可用的概率与已开赛的场次即拒绝_恰好相等可用(allocator):
    mid = replace(GOOD.forecast, model_id="market_mid", available_at_ns=None, available_refs=())
    rated = replace(mid, model_id="last_games_rating")
    late = [timed(GOOD, seen=T0 + 1), timed(GOOD, made=T0 + 1, seen=T0 + 1), timed(GOOD, T0 + 1, T0 + 1, T0 + 1), replace(GOOD, forecast=replace(mid, generated_at_ns=T0 + 1)), replace(GOOD, forecast=replace(rated, generated_at_ns=T0 + 1)), replace(GOOD, game=replace(GOOD.game, start_ns=T0))]
    for budget in (CFG.budget_e6, 0, None):
        cfg = replace(CFG, allocator=allocator, budget_e6=budget)
        for bad in late:
            for slate in ([bad], [bad, OTHER], [OTHER, bad]):
                with pytest.raises(ValueError, match="AAABBB.*(还不可用|已经开赛)"):
                    plan(slate, {}, [], cfg, **KW)
        on_time = plan([GOOD, OTHER], {}, [], cfg, **KW)
        for good in (timed(GOOD), timed(GOOD, T0 - 2, T0 - 1, T0), replace(GOOD, forecast=mid), replace(GOOD, forecast=rated), replace(GOOD, game=replace(GOOD.game, start_ns=T0 + 1))):
            assert plan([good, OTHER], {}, [], cfg, **KW) == on_time
        assert plan([timed(GOOD, seen=T0 + 1), OTHER], {}, [], cfg, **KW | {"at_ns": T0 + 1}) == on_time  # 到了可用时刻即恢复
    for at in (None, True, 0, float(T0), str(T0)):
        with pytest.raises(ValueError, match="决策时刻"):
            plan([GOOD], {}, [], CFG, **KW | {"at_ns": at})


def test_概率自身的时刻须依次不减_外部概率须写明首次可用():
    for times in ((T0 + 1, T0, T0 + 1), (T0, T0 + 1, T0), (T0, T0, float(T0)), (T0, T0, True), (T0, T0, None)):
        with pytest.raises(ValueError, match="时刻"):
            timed(GOOD, *times)


def test_首次可用的证明与原始引用分开_不合法即拒绝():
    f = GOOD.forecast
    for kw in ({"evidence_ids": ()}, {"evidence_ids": ("",)}, {"evidence_ids": (" ",)}, {"evidence_ids": ["e"]}, {"evidence_ids": ("e", "e")}, {"available_refs": ("",)}, {"available_refs": (" r",)}, {"available_refs": (None,)}, {"available_refs": "r"},
               {"available_refs": ("e",)}, {"available_refs": ("r", "e")}, {"available_at_ns": None, "model_id": "market_mid"}):  # fmt: skip
        with pytest.raises(ValueError, match="引用|证明"):
            replace(f, **kw)
    with pytest.raises(TypeError):
        replace(f, exploratory=False)  # 探索与否由证据推出，不能自称
    only_quoted = replace(f, evidence_ids=("e", "e2", "e3"), available_refs=())
    assert only_quoted.exploratory and not f.exploratory  # 原始引用再多也不算证明
    with pytest.raises(ValueError, match="自身的引用"):
        ForecastTable(csv({"available_ref": " sheet:1 "}))


def test_两队各有一行_有一行没有证明即整份只供探索():
    other = {"team_id": "team-BBB", "p_win": "0.4", "p_low": "0.35", "p_high": "0.45", "evidence_id": "sheet:2"}
    for ref, exploratory in (("receipt:2", False), ("", True)):
        a = ForecastTable(csv({}, other | {"available_ref": ref}), exploratory=True).forecast(GOOD.game, T0, max_age_ns=None)
        assert a.value.exploratory == exploratory and a.value.evidence_ids == ("sheet:1", "sheet:2") and a.value.available_refs == (() if exploratory else ("receipt:1", "receipt:2"))


@pytest.mark.parametrize("pairs, ok", [
    ([(AWAY, HOME), (AWAY, HOME)], True),
    ([(AWAY, HOME), (HOME, AWAY)], True),  # 两队次序不论
    ([(AWAY, HOME), (AWAY, "team-CCC")], False),
])  # fmt: skip
@pytest.mark.parametrize("event_, excluded", [(event("IIIJJJ"), {}), (event("IIIJJJ"), {event("IIIJJJ"): "fixture_postponed"}), (GOOD.game.event_ticker, {})])
def test_同一场的多笔旧仓须归属一致_反序相同_合法的全部计入(pairs, ok, event_, excluded):
    held = [Holding(event_, AWAY, teams, "2030-01-04", 3, cost) for cost, teams in zip((1_000_000, 2_000_000), pairs, strict=True)]
    for cfg in (CFG, replace(CFG, allocator="flat"), replace(CFG, budget_e6=None)):
        for order in (held, held[::-1]):
            if ok:
                p = plan([OTHER], excluded, order, cfg, **KW)
                assert p.exposure["game"][event_] == p.exposure["team"][AWAY] == p.exposure["team"][HOME] == 3_000_000
            else:
                with pytest.raises(ValueError, match="彼此矛盾"):
                    plan([OTHER], excluded, order, cfg, **KW)


@pytest.mark.parametrize("change", [{"game_day": "2030-01-05"}, {"exchange_index": 5}])
def test_旧仓的赛日与分片也须一致(change):
    one = Holding(GOOD.game.event_ticker, AWAY, (AWAY, HOME), "2030-01-04", 3, 1)
    for found, held in (([GOOD], [replace(one, **change)]), ([], [one, replace(one, **change)]), ([], [replace(one, **change), one])):
        with pytest.raises(ValueError, match="彼此矛盾"):
            plan(found, {}, held, CFG, **KW)


def test_档位须由优到劣且不重复():
    for side, levels in (("yes", ((5000, 1), (5000, 1))), ("yes", ((5100, 1), (5000, 1))), ("no", ((5000, 1), (5000, 1))), ("no", ((4900, 1), (5000, 1)))):
        with pytest.raises(ValueError, match="由优到劣"):
            Leg("AAABBB-AAA", side, levels)


def test_异常概率为负或上限超过可分配概率即拒绝():
    made = lambda a, b, void: replace(GOOD.forecast, teams={AWAY: WinProbability(*map(F, a)), HOME: WinProbability(*map(F, b))}, p_void=void)  # noqa: E731
    half = ("0.4", "0.5", "0.6")
    assert made(half, half, F(0)) and made(("0.4", "0.45", "0.9"), ("0.1", "0.45", "0.5"), F("0.1"))  # 零与恰好到界都合法
    for a, b, void in ((("0.58", "0.6", "0.62"),) * 2 + (F("-0.2"),), (("0.4", "0.45", "0.91"), ("0.09", "0.45", "0.5"), F("0.1")), (half, half, 0), (half, half, 0.0)):
        with pytest.raises(ValueError, match="异常结算"):
            made(a, b, void)


def explored(c):
    return replace(c, forecast=replace(c.forecast, available_refs=()))


@pytest.mark.parametrize("allocator", ALLOCATORS)
@pytest.mark.parametrize("slate", [[explored(cand("AAABBB"))], [cand("AAABBB"), explored(cand("CCCDDD"))], [explored(cand("AAABBB")), cand("CCCDDD")], [cand("AAABBB"), explored(cand("CCCDDD", "0.50"))]], ids=["单场", "可信在前", "可信在后", "未证实的一场没有优势"])
@pytest.mark.parametrize("flip", [1, -1])
def test_探索概率带预算即拒绝_不带预算只有归一化分析(allocator, slate, flip):
    slate, cfg = slate[::flip], replace(CFG, allocator=allocator)
    for budget in (CFG.budget_e6, 1, 0):
        with pytest.raises(ValueError, match="首次可用"):
            plan(iter(slate), {}, [], replace(cfg, budget_e6=budget), **KW)
    free, plain = (plan(x, {}, [], replace(cfg, budget_e6=None), **KW) for x in (slate, [replace(c, forecast=replace(c.forecast, available_refs=("r",))) for c in slate]))
    assert free.exploratory and not plain.exploratory and free == replace(plain, exploratory=True) and free.orders == ()
    assert any(r.target_e6 for r in free.rows) == (allocator != "flat")
    paid = plan([replace(c, forecast=replace(c.forecast, available_refs=("r",))) for c in slate], {}, [], cfg, **KW)  # 有证据的同一批照常
    assert bool(paid.orders) == (allocator != "flat") and not paid.exploratory


def test_补上首次可用证据后_之前不可用_之后恢复带预算的规划():
    c, seen = cand("AAABBB"), T0 + MIN
    row = {"available_at": "2030-01-04T12:01:00Z"}
    assumed = ForecastTable(csv(row | {"available_ref": ""}), exploratory=True).forecast(c.game, seen, max_age_ns=None).value
    with pytest.raises(ValueError, match="首次可用"):
        plan([replace(c, forecast=assumed)], {}, [], CFG, **KW | {"at_ns": seen})
    for exploratory in (False, True):  # 允许探索的表里，有证据的行仍算有证据
        proven = ForecastTable(csv(row), exploratory=exploratory)
        assert not proven.forecast(c.game, seen - 1, max_age_ns=None).ok
        assert plan([replace(c, forecast=proven.forecast(c.game, seen, max_age_ns=None).value)], {}, [], replace(CFG, min_edge_e4=10), **KW | {"at_ns": seen}).orders


def test_档位费率与持仓成本不合法即拒绝():
    for levels in (((5000, -1),), ((0, 1),), ((10_000, 1),), ((5000.0, 1),), ((5000, True),)):
        with pytest.raises(ValueError, match="档位"):
            Leg("M", "yes", levels)
    with pytest.raises(ValueError, match="方向"):
        Leg("M", "both")
    with pytest.raises(ValueError, match="费率"):
        replace(SLATE[0], taker_rate=F(-1))
    with pytest.raises(ValueError, match="成本"):
        Holding(event("AAABBB"), "team-AAA", ("team-AAA", "team-BBB"), "2030-01-04", 3, -1)


# ---- 概率 ----


def entry():
    return standard().catalog().entry(event("AAABBB"), T0, EntryPolicy()).game


@pytest.mark.parametrize("flip", [1, -1])
def test_两队同刻一行没有证明且概率相冲_两种模式结果确定且可追踪(flip):
    """甲队一行有证明，乙队一行没有且与之相冲；稍后乙队补来一行有证明的修订。"""
    away, home, late = {}, {"team_id": "team-BBB", "p_win": "0.5", "p_low": "0.45", "p_high": "0.55", "evidence_id": "sheet:2", "available_ref": ""}, {"available_at": "2030-01-04T12:01:00Z", "available_ref": "receipt:3", "evidence_id": "sheet:3"}
    g, made = entry(), utc_ns("2030-01-04T11:00:00Z")
    agree = home | late | {"p_win": "0.4", "p_low": "0.35", "p_high": "0.45"}
    for third, revised in ((agree, None), (home | late, "conflict")):
        text = csv(*[away, home, third][::flip])
        plain, explore = (ForecastTable(text, exploratory=x) for x in (False, True))
        a, t = plain.forecast(g, T0, max_age_ns=None), plain.trace(g, T0, max_age_ns=None)
        assert a.value.teams["team-AAA"].mid == F("0.6") and not a.value.exploratory  # 没有证明的一行没有参与，乙队由甲队推得
        assert t == {"rows": 2, "rows_without_proof": 1, "left_out": [["team-BBB", "sheet:2"]], "used": [["team-AAA", "sheet:1", "receipt:1"]], "generated_at_ns": made, "available_at_ns": made, "reason": None, "detail": None}
        x = explore.trace(g, T0, max_age_ns=None)
        assert explore.forecast(g, T0, max_age_ns=None).reason == x["reason"] == "conflict" and x["detail"] == "teams_disagree"
        assert x["left_out"] == [] and [u[0] for u in x["used"]] == ["team-AAA", "team-BBB"]
        for table in (plain, explore):  # 迟到的修订只改此后
            assert table.forecast(g, T0 + MIN, max_age_ns=None).reason == table.trace(g, T0 + MIN, max_age_ns=None)["reason"] == revised
        after = plain.trace(g, T0 + MIN, max_age_ns=None)
        assert (after["rows"], after["rows_without_proof"], after["available_at_ns"]) == (3, 1, T0 + MIN) and after["used"] == [["team-AAA", "sheet:1", "receipt:1"], ["team-BBB", "sheet:3", "receipt:3"]]
    none = ForecastTable(csv({"available_ref": ""})).trace(g, T0, max_age_ns=None)
    assert (none["rows"], none["used"], none["available_at_ns"], none["reason"]) == (1, [], None, "not_yet_available")


def test_一行概率推出两队_两行一致则不重复计票():
    one, g = ForecastTable(csv({"p_void": "0.02"})), entry()
    f = one.forecast(g, T0, max_age_ns=None).value
    assert f.teams["team-BBB"] == WinProbability(F("0.33"), F("0.38"), F("0.43")) and f.data_cutoff_ns == utc_ns("2030-01-04T10:00:00Z")
    both = ForecastTable(csv({}, {"team_id": "team-BBB", "p_win": "0.4", "p_low": "0.35", "p_high": "0.45"}))
    assert both.forecast(g, T0, max_age_ns=None).value.teams == ForecastTable(csv({})).forecast(g, T0, max_age_ns=None).value.teams
    clash = ForecastTable(csv({}, {"team_id": "team-BBB", "p_win": "0.5", "p_low": "0.35", "p_high": "0.55"}))
    assert clash.forecast(g, T0, max_age_ns=None).detail == "teams_disagree"


def test_生成时刻之前查不到_缺场与过旧都不补():
    t, g, made = ForecastTable(csv({})), entry(), utc_ns("2030-01-04T11:00:00Z")
    assert t.forecast(g, made - 1, max_age_ns=None).reason == "not_yet_available"
    assert t.forecast(g, made, max_age_ns=None).ok
    assert t.forecast(g, made + HOUR + 1, max_age_ns=HOUR).reason == "stale"
    assert t.forecast(replace(g, fixture_id="game-other"), T0, max_age_ns=None).reason == "not_yet_available"
    assert t.forecast(replace(g, away_team_id="team-ZZZ"), T0, max_age_ns=None).detail == "team_not_in_game"


def test_后生成的版本不改写此前的答案_行序不影响摘要():
    a, b = {}, {"generated_at": "2030-01-04T11:30:00Z", "p_win": "0.5", "p_low": "0.5", "p_high": "0.5"}
    x, y, g = ForecastTable(csv(a, b)), ForecastTable(csv(b, a)), entry()
    assert x.sha256 == y.sha256
    at = utc_ns("2030-01-04T11:30:00Z")
    assert [x.forecast(g, t, max_age_ns=None).value.teams["team-AAA"].mid for t in (at - 1, at)] == [F("0.6"), F("0.5")]


def test_生成之后首次可用之前查不到_龄期仍从生成时算():
    made, seen = utc_ns("2030-01-04T11:00:00Z"), utc_ns("2030-01-04T11:10:00Z")
    t, g = ForecastTable(csv({"available_at": "2030-01-04T11:10:00Z"})), entry()
    assert {t.forecast(g, x, max_age_ns=None).reason for x in (made, made + 5 * MIN, seen - 1)} == {"not_yet_available"}
    a = t.forecast(g, seen, max_age_ns=None)
    assert (a.value.generated_at_ns, a.value.available_at_ns, a.available_at_ns, a.value.exploratory, a.tier) == (made, seen, seen, False, "V2")
    assert t.forecast(g, seen, max_age_ns=10 * MIN).ok and t.forecast(g, seen, max_age_ns=10 * MIN - 1).reason == "stale"


def test_同一生成时刻的迟到修订只影响此后_单改一队即为矛盾():
    g, late = entry(), {"available_at": "2030-01-04T11:10:00Z", "available_ref": "receipt:2", "evidence_id": "sheet:2"}
    seen = utc_ns("2030-01-04T11:10:00Z")
    old = ForecastTable(csv({}))
    revised = ForecastTable(csv({}, late | {"p_win": "0.58"}))
    assert revised.forecast(g, seen - 1, max_age_ns=None) == old.forecast(g, seen - 1, max_age_ns=None)
    a = revised.forecast(g, seen, max_age_ns=None)
    assert a.value.teams["team-AAA"].mid == F("0.58") and (a.value.evidence_ids, a.value.available_refs) == (("sheet:2",), ("receipt:2",))
    other = {"team_id": "team-BBB", "p_win": "0.4", "p_low": "0.35", "p_high": "0.45"}
    half = ForecastTable(csv({}, other, late | {"p_win": "0.58"}))
    assert half.forecast(g, seen - 1, max_age_ns=None).ok and half.forecast(g, seen, max_age_ns=None).detail == "teams_disagree"
    stale = ForecastTable(csv({}, late | {"generated_at": "2030-01-04T10:30:00Z", "p_win": "0.58"}))  # 迟到的旧生成不覆盖新生成
    assert stale.forecast(g, seen, max_age_ns=None) == old.forecast(g, seen, max_age_ns=None)


def test_没有首次可用证据的行平时不用_探索时标明():
    text, g = csv({"available_ref": ""}), entry()
    t = ForecastTable(text)
    assert t.unproven == 1 and t.forecast(g, T0, max_age_ns=None) == Answer(reason="not_yet_available")
    a = ForecastTable(text, exploratory=True).forecast(g, T0, max_age_ns=None)
    assert a.tier == "V3" and a.value.exploratory and (a.value.evidence_ids, a.value.available_refs) == (("sheet:1",), ())
    both = csv({}, {"available_ref": "", "generated_at": "2030-01-04T11:30:00Z", "p_win": "0.58"})
    assert ForecastTable(both).forecast(g, T0, max_age_ns=None) == ForecastTable(csv({})).forecast(g, T0, max_age_ns=None)  # 混入无证据的行不改变有证据的答案


@pytest.mark.parametrize("second", ["0.4", "0.5"])
def test_行序不改变完整答案_原始引用都保留(second):
    """后一种两队互相矛盾，走冲突分支。"""
    a = {"evidence_id": "sheet:b"}
    b = {"evidence_id": "sheet:a", "team_id": "team-BBB", "p_win": second, "p_low": "0.35", "p_high": "0.55" if second == "0.5" else "0.45"}
    x, y = (ForecastTable(csv(*rows)).forecast(entry(), T0, max_age_ns=None) for rows in ((a, b), (b, a)))
    assert (x, x.age_from_ns) == (y, y.age_from_ns) and x.evidence_id.startswith("forecast:")
    assert (tuple(sorted(x.value.evidence_ids + x.value.available_refs)) if x.ok else x.related_evidence) == ("receipt:1", "sheet:a", "sheet:b")


@pytest.mark.parametrize("bad", [{"p_win": "60%"}, {"p_win": "nan"}, {"p_low": "0.7"}, {"p_high": "1.0", "p_void": "0.1"}, {"data_cutoff": "2030-01-04T11:00:01Z"}, {"evidence_id": ""}, {"available_at": ""}, {"available_at": "2030-01-04T10:59:59Z"}])
def test_一行不合法整表拒绝(bad):
    with pytest.raises(ValueError):
        ForecastTable(csv({}, {"fixture_id": "game-CCCDDD", **bad}))


def test_两个模型不混在一张表():
    with pytest.raises(ValueError, match="一个模型"):
        ForecastTable(csv({}, {"model_version": "2"}))


def test_市场基准取两个市场的最优价_单边或交叉则没有():
    g = entry()
    f = market_mid(g, Quote((4000, 100), (4400, 100)), Quote((5700, 100), (5900, 100)), T0, ("q",))
    assert f.teams[g.home_team_id] == WinProbability(F("0.57"), F("0.58"), F("0.59"))
    assert market_mid(g, Quote(None, None), Quote((5700, 1), None), T0, ("q",)) is None
    assert market_mid(g, Quote((4500, 1), None), Quote((5700, 1), None), T0, ("q",)) is None


def past(team, margins):
    return [{"structured_id": team, "opponent_structured_id": "team-Z", "date": f"2030-01-0{i + 1}T00:00:00Z", "points": 100 + m, "opponent_points": 100} for i, m in enumerate(margins)]


def test_评级只用当时已知的赛果_场数不足即没有():
    p = standard()
    g = p.catalog().entry(event("AAABBB"), T0, EntryPolicy()).game
    assert rating(p.catalog(), g, T0) is None
    p.fixture(T0 + MIN, "AAABBB", past=past("team-AAA", (10, 12, 8)) + past("team-BBB", (-10, -12, -8)))
    c = p.catalog()
    assert rating(c, g, T0 + MIN - 1) is None
    f = rating(c, g, T0 + MIN)
    assert f.teams["team-AAA"].mid > F("0.6") and f.data_cutoff_ns == T0 + MIN and f.teams["team-AAA"].low < f.teams["team-AAA"].mid


# ---- 情景 ----


def test_共同不利冲击与全部输光():
    s = [Stake("a", "t", "d1", 1000, 5_000_000, F("0.6"), F(0)), Stake("b", "u", "d2", 1000, 4_000_000, F("0.5"), F(0))]
    r = stress(s)
    assert (r["all_lose_e6"], r["worst_day_e6"], r["all_win_e6"], r["expected_e6"]) == (-9_000_000, -5_000_000, 11_000_000, 2_000_000)
    assert r["expected_after_shock_e6"] == {"50000": 1_000_000, "100000": 0, "200000": -2_000_000}
    assert r["all_void_at_half_e6"] == 1_000_000 and stress(s[::-1]) == r
    with pytest.raises(ValueError):
        stress([s[0], replace(s[0], team_id="v")])  # 两个方向
    assert stress([s[0], s[0]])["all_lose_e6"] == -10_000_000  # 同一方向分次买入
