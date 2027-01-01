"""赛程映射与赛前入样：全部为合成数据。"""

from dataclasses import replace

import pytest
from kqr.nba.synthetic import APPROVED, DAY, ENV, HOUR, MIN, T0, Pages, event, iso, market, milestone, pair_markets, prints, standard

from kqr.nba.fixtures import EntryPolicy, NbaCatalog, Quote, event_day
from kqr.nba.rules import APPROVALS, RuleInvalid, fingerprint

POLICY, E = EntryPolicy(), event("AAABBB")
START = T0 + 12 * HOUR


def reason(pages, at=T0, pair="AAABBB", policy=POLICY, **kw):
    return pages.catalog(**kw).entry(event(pair), at, policy).reason


def test_三场都可入样且主客队与市场按标识相连():
    c = standard().catalog()
    games = [c.entry(e, T0, POLICY).game for e in c.events(T0)]
    assert [(g.away_team_id, g.away_ticker[-3:], g.home_team_id, g.home_ticker[-3:]) for g in games] == [(f"team-{a}", a, f"team-{h}", h) for a, h in (("AAA", "BBB"), ("CCC", "DDD"), ("EEE", "FFF"))]
    assert {g.game_day for g in games} == {"2030-01-04"}  # 世界时已是次日，比赛日按东部日期
    assert games[0].start_ns == games[0].original_start_ns == START and games[0].revisions == 0
    assert set(games[0].evidence_ids) == {"p:2", "p:3"}
    assert c.rejected == []


def test_对应关系只看标识不看代码里的缩写():
    """缩写与球队标识对调，仍按标识相连。"""
    p = Pages().series(T0).markets(T0, [market("AAABBB", "AAA", custom_strike={"basketball_team": "team-BBB"}), market("AAABBB", "BBB", custom_strike={"basketball_team": "team-AAA"})]).fixture(T0, "AAABBB")
    assert p.catalog().entry(E, T0, POLICY).game.ticker_of("team-BBB").endswith("-AAA")


@pytest.mark.parametrize("status,expected", [("inprogress", "fixture_inprogress"), ("postponed", "fixture_postponed"), ("closed", "fixture_closed"), (None, "fixture_status_unknown"), ("delayed", "fixture_delayed")])
def test_只有明确为未开始的状态可入样(status, expected):
    assert reason(Pages().series(T0).markets(T0, pair_markets("AAABBB")).fixture(T0, "AAABBB", status=status)) == expected


def test_距开赛不足余量即不能证明未开赛():
    at = START - POLICY.margin_ns
    assert reason(standard(at), at) is None
    assert reason(standard(at + 1), at + 1) == "cannot_prove_pregame"


def test_赛程过旧或尚未收到时拒绝():
    p = Pages().series(T0).markets(T0, pair_markets("AAABBB"))
    assert reason(p) == "fixture_not_yet_available"
    p.fixture(T0 + MIN, "AAABBB")
    assert reason(p) == "fixture_not_yet_available"
    later = T0 + MIN + POLICY.max_fixture_age_ns
    p.markets(later + 1, pair_markets("AAABBB"))
    assert reason(p, later + 1) == "fixture_stale"
    p.fixture(later + 1, "AAABBB")  # 内容与版本都没变，再次收到即恢复新鲜
    assert reason(p, later + 1) is None


def test_改期晚到时此前的判断逐项不变():
    p = standard()
    before = p.catalog().entry(E, T0 + HOUR // 6, POLICY)
    seen = T0 + HOUR
    p.markets(seen, pair_markets("AAABBB")).fixture(seen, "AAABBB", iso(START + 20 * HOUR), iso(T0 + MIN))
    c = p.catalog()
    assert c.entry(E, T0 + HOUR // 6, POLICY) == before
    assert before.game.start_ns == START
    g = c.entry(E, seen, POLICY).game
    assert (g.start_ns, g.original_start_ns, g.revisions, g.game_day) == (START + 20 * HOUR, START, 1, "2030-01-05")
    assert c.start_history(E, seen) == ((T0, START, "p:3"), (seen, START + 20 * HOUR, p.rows[-1]["raw_ref"]))


def test_改到四十八小时之外即按公允价处理不再入样():
    p = standard()
    for hours, expected in ((48, "void_expected"), (47, None)):
        q = Pages()
        q.rows = list(p.rows)
        q.markets(T0 + MIN, pair_markets("AAABBB")).fixture(T0 + MIN, "AAABBB", iso(START + hours * HOUR), iso(T0 + 1))
        q.markets(T0 + MIN, pair_markets("AAABBB"))
        assert reason(q, T0 + MIN) == expected


def test_第一次看到时已改过期则原定时刻未知():
    assert reason(Pages().series(T0).markets(T0, pair_markets("AAABBB")).fixture(T0, "AAABBB", iso(START + DAY))) == "original_start_unknown"


def test_晚到的旧版赛程不覆盖新版():
    p = standard()
    p.fixture(T0 + 1, "AAABBB", iso(START + HOUR), "2030-01-04T05:00:00Z")
    assert p.catalog().entry(E, T0 + 1, POLICY).game.start_ns == START


def test_同一版内容矛盾或一事件多场时拒绝直到出现新版():
    p = standard().fixture(T0 + 1, "AAABBB", iso(START + HOUR))
    assert reason(p, T0 + 1) == "fixture_conflict"
    assert reason(p.fixture(T0 + 2, "AAABBB", iso(START + HOUR), "2030-01-04T07:00:00Z"), T0 + 2) is None
    two = [milestone("AAABBB"), milestone("AAABBB", mid="other")]
    assert reason(standard(pairs=()).markets(T0, pair_markets("AAABBB")).fixture(T0, "AAABBB", rows=two)) == "fixture_ambiguous"


def test_只列为相关赛事的里程碑不算本场():
    other = milestone("CCCDDD")
    assert reason(Pages().series(T0).markets(T0, pair_markets("AAABBB")).fixture(T0, "AAABBB", rows=[other])) == "fixture_not_yet_available"


@pytest.mark.parametrize("rows,expected", [
    ([market("AAABBB", "AAA")], "not_two_markets"),
    ([market("AAABBB", "AAA"), market("AAABBB", "BBB", custom_strike={"basketball_team": "team-AAA"})], "teams_unknown"),
    ([market("AAABBB", "AAA"), market("AAABBB", "BBB", custom_strike=None)], "teams_unknown"),
    ([market("AAABBB", "AAA"), market("AAABBB", "BBB", custom_strike={"basketball_team": "team-ZZZ"})], "teams_mismatch"),
    ([market("AAABBB", "AAA"), market("AAABBB", "BBB", status="inactive")], "market_not_open"),
    ([market("AAABBB", "AAA"), market("AAABBB", "BBB", exchange_index=4)], "split_shards"),
    ([market("AAABBB", "AAA"), market("AAABBB", "BBB", rules_secondary="Changed.")], "needs_mapping"),
    ([market("AAABBB", "AAA"), market("AAABBB", "BBB", rules_primary=market("AAABBB", "AAA")["rules_primary"])], "rule_text_mismatch"),
])  # fmt: skip
def test_身份或规则不明确即拒绝(rows, expected):
    assert reason(Pages().series(T0).markets(T0, rows).fixture(T0, "AAABBB")) == expected


def test_规则须已批准且条款文件一致():
    assert reason(standard(), approvals=()) == "needs_mapping"
    assert reason(standard(), approvals=tuple(replace(a, status="proposed") for a in APPROVED)) == "needs_mapping"
    assert reason(standard(), approvals=APPROVED * 2) == "needs_mapping"  # 重复登记不取其一
    p = standard().series(T0 + 1, sha="0" * 64)
    assert reason(p, T0) is None and reason(p, T0 + 1) == "needs_mapping"  # 条款文件换了也要重审
    assert {a.status for a in APPROVALS} == {"proposed"}


def test_指纹不随球队与日期变化而随规则变化():
    assert prints("AAABBB") == prints("EEEFFF")
    m = market("AAABBB", "AAA")
    names, day = ("Club AAA", "Club BBB"), event_day(E)
    base = fingerprint(m, names, day, ("S",))
    assert base != fingerprint({**m, "settlement_bounds_type": "floor"}, names, day, ("S",)) != fingerprint(m, names, day, ("S", "T"))
    for changed in ({"rules_primary": None}, {"rules_primary": m["rules_primary"].replace("Jan 4", "Jan 5")}):
        with pytest.raises(RuleInvalid):
            fingerprint({**m, **changed}, names, day, ("S",))


def test_没有挂单与真实价位分开():
    p = Pages().series(T0).markets(T0, pair_markets("AAABBB", bid=("0.0000", "0.00"), ask=("0.0100", "5.00")))
    q = p.catalog().quote(f"{E}-AAA", T0, max_age_ns=1)
    assert q.value == Quote(None, (100, 500))
    assert p.catalog().quote(f"{E}-AAA", T0 + 2, max_age_ns=1).reason == "stale"
    assert p.catalog().quote(f"{E}-AAA", T0 - 1, max_age_ns=None).reason == "not_yet_available"


def test_各队近况从收到起可知且不含未结束的比赛():
    def game(date, points, other):
        return {"date": date, "structured_id": "team-AAA", "opponent_structured_id": "team-CCC", "points": points, "opponent_points": other}

    p = Pages().fixture(T0, "AAABBB", past=[game("2030-01-02T00:00:00Z", 100, 90)])
    p.fixture(T0 + DAY, "AAABBB", past=[game("2030-01-02T00:00:00Z", 100, 90), game("2030-01-04T00:00:00Z", 80, 99), game("2030-01-05T00:00:00Z", 0, 0)])
    facts, key = p.catalog().facts, (ENV, "past", "team-AAA")
    assert [(a.value.points, a.value.opponent_points) for _, a in facts.each_as_of(key, T0)] == [(100, 90)]
    assert [a.value.points for _, a in facts.each_as_of(key, T0 + DAY)] == [100, 80]


def test_坏页整页不用并留下原因():
    p = standard()
    p.markets(T0 + 1, [*pair_markets("AAABBB"), {"ticker": "x"}]).page(T0 + 1, "/milestones", {"milestones": [{}]}, related_event_ticker=E).add(T0 + 1, path="/markets", params={"series_ticker": "KXNBAGAME"}, raw="{")
    c = p.catalog()
    assert [ref for ref, _ in c.rejected] == [r["raw_ref"] for r in p.rows[-3:]]
    assert c.entry(E, T0 + 1, POLICY).game


def test_收到先后与记录排列无关且环境不得混用():
    p = standard()
    c = NbaCatalog(reversed(p.rows), ENV, APPROVED)
    assert [c.entry(e, T0, POLICY) for e in c.events(T0)] == [p.catalog().entry(e, T0, POLICY) for e in c.events(T0)]
    with pytest.raises(ValueError, match="环境"):
        NbaCatalog(p.rows, "prod", APPROVED)
    with pytest.raises(ValueError):
        EntryPolicy(margin_ns=0)
