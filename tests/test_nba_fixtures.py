"""赛程映射与赛前入样：全部为合成数据。"""

import importlib.util
import json
from dataclasses import replace
from itertools import permutations
from pathlib import Path

import pytest

from kqr.core.canonical import digest, utc_ns
from kqr.nba.fixtures import EntryPolicy, NbaCatalog, Quote, event_day
from kqr.nba.rules import APPROVALS, RuleInvalid, fingerprint
from kqr.nba.synthetic import APPROVED, DAY, ENV, HOUR, MIN, SOURCES, T0, URL, Pages, event, iso, market, milestone, pair_markets, prints, standard

spec = importlib.util.spec_from_file_location("nba_rules", Path(__file__).parents[1] / "tools/nba_rules.py")
nba_rules = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nba_rules)

POLICY, E = EntryPolicy(), event("AAABBB")
START = T0 + 12 * HOUR


def reason(pages, at=T0, pair="AAABBB", policy=POLICY, **kw):
    return pages.catalog(**kw).entry(event(pair), at, policy).reason


def test_三场都可入样且主客队与市场按标识相连():
    c = standard().catalog()
    games = [c.entry(e, T0, POLICY).game for e in c.events(T0)]
    assert [(g.away_team_id, g.away_ticker[-3:], g.home_team_id, g.home_ticker[-3:]) for g in games] == [(f"team-{a}", a, f"team-{h}", h) for a, h in (("AAA", "BBB"), ("CCC", "DDD"), ("EEE", "FFF"))]
    assert {g.game_day for g in games} == {"2030-01-04"}  # 世界时已是次日，比赛日按东部日期
    assert games[0].start_ns == games[0].first_start_ns == START and games[0].revisions == 0
    assert set(games[0].evidence_ids) == {"p:0", "p:2", "p:3"}  # 系列、目录、赛程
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
    assert (g.start_ns, g.first_start_ns, g.revisions, g.game_day) == (START + 20 * HOUR, START, 1, "2030-01-05")
    assert c.start_history(E, seen) == ((T0, START, "p:3"), (seen, START + 20 * HOUR, p.rows[-1]["raw_ref"]))


def test_改到四十八小时之外即按公允价处理不再入样():
    """原定时分只知在当日之内（开赛为东部 19:00），所以当日零点起满 48 小时就不再能保证。"""
    p = standard()
    for hours, expected in ((48, "void_expected"), (47, "void_uncertain"), (29, "void_uncertain"), (28, None)):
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


OTHER = {"status": "inprogress"}, {"start": iso(START + HOUR)}


@pytest.mark.parametrize("other", OTHER)
@pytest.mark.parametrize("order", ["ABA", "BAB", "ABB", "ABABA"])
def test_同一版一旦矛盾便不可用且重送不能了结(order, other):
    """A、B 为来源同一更新时刻的两种内容。"""
    p = Pages().series(T0)
    for n, which in enumerate(order):
        p.markets(T0 + n, pair_markets("AAABBB")).fixture(T0 + n, "AAABBB", **(other if which == "B" else {}))
    first = reason(p)
    for n in range(1, len(order)):
        assert reason(p, T0 + n) == "fixture_conflict"
        assert p.catalog().start_history(E, T0 + n) == ()
    assert reason(p) == first == ("fixture_inprogress" if order[0] == "B" and "status" in other else None)  # 矛盾出现之前的查询不变
    end = T0 + len(order)
    assert reason(p.fixture(end, "AAABBB", updated="2030-01-04T05:00:00Z"), end) == "fixture_conflict"  # 迟到的旧版不能替代
    assert reason(p.fixture(end + 1, "AAABBB", updated="2030-01-04T07:00:00Z"), end + 1) is None
    assert reason(p.fixture(end + 2, "AAABBB", **other), end + 2) is None  # 已有更新的版本，旧版重送不再影响
    assert reason(p, end) == "fixture_conflict"


def test_旧版迟到后才出现的矛盾不影响更新的版本():
    p = standard()
    for n, kw in enumerate(({}, OTHER[1]), 1):
        p.fixture(T0 + n, "AAABBB", updated="2030-01-04T05:00:00Z", **kw)
    g = p.catalog().entry(E, T0 + 2, POLICY).game
    assert (g.start_ns, g.revisions) == (START, 0)


def test_同页同一比赛的多版按各自版本归类且与次序无关():
    old = milestone("AAABBB", iso(START - HOUR), "2030-01-04T05:00:00Z")
    new = milestone("AAABBB", status="inprogress")
    clash = milestone("AAABBB", iso(START + HOUR), status="inprogress")
    for rows, expected in (([old, new], "fixture_inprogress"), ([old, milestone("AAABBB")], None), ([old, new, clash], "fixture_conflict"), ([new, new], "fixture_inprogress")):
        for page in (rows, rows[::-1]):
            p = Pages().series(T0).markets(T0, pair_markets("AAABBB")).fixture(T0, "AAABBB", rows=page)
            assert reason(p) == expected
            if expected is None:
                assert p.catalog().entry(E, T0, POLICY).game.revisions == 1


def test_入样结论带着决策时已知的全部赛程版本():
    p = standard().fixture(T0 + 1, "AAABBB", iso(START + HOUR), "2030-01-04T07:00:00Z")  # 新版
    p.fixture(T0 + 2, "AAABBB", iso(START - HOUR), "2030-01-04T05:00:00Z")  # 迟到的旧版
    p.fixture(T0 + 3, "AAABBB", status="inprogress")  # 与最早收到的一版矛盾
    c = p.catalog()
    e = c.entry(E, T0 + 3, POLICY)
    assert e.reason is None and [(v.updated_ns - T0, v.selected, v.conflict, v.late, v.pages) for v in e.fixture_versions] == [
        (-7 * HOUR, False, False, True, 1), (-6 * HOUR, False, True, False, 2), (-5 * HOUR, True, False, False, 1),
    ]  # fmt: skip
    assert (e.fixture_versions[1].first_seen_ns, e.fixture_versions[1].last_seen_ns, len(e.fixture_versions[1].contents)) == (T0, T0 + 3, 2)
    assert c.entry(E, T0, POLICY) == standard().catalog().entry(E, T0, POLICY)  # 之后的版本不进入此前的结论
    assert [x.ref for x in c.fixture_pages(E, T0 + 3)] == sorted(r["raw_ref"] for r in p.rows if r.get("params", {}).get("related_event_ticker") == E)
    refused = p.fixture(T0 + 4, "AAABBB", iso(START), "2030-01-04T07:00:00Z").catalog().entry(E, T0 + 4, POLICY)
    assert refused.reason == "fixture_conflict" and refused.fixture_versions[-1].conflict  # 被拒绝的同样带着


def test_页面到达次序不改变证据集合_漏一页看得出():
    pages = [([milestone("AAABBB", iso(START - HOUR), "2030-01-04T05:00:00Z")], ""), ([milestone("AAABBB")], ""), ([milestone("AAABBB", status="inprogress"), milestone("CCCDDD")], ""), ([milestone("AAABBB", updated="2030-01-04T07:00:00Z")], "next")]

    def seen(order):
        p = Pages()
        for n, i in enumerate(order):
            p.page(T0 + n, "/milestones", {"milestones": pages[i][0], "cursor": pages[i][1]}, related_event_ticker=E)
            p.rows[-1]["raw_ref"] = f"page:{i}"
        c = p.catalog()
        return c.fixture_pages(E, T0 + 9), [(v.updated_ns, v.selected, v.conflict, v.incomplete, v.contents, v.pages, v.pages_sha256) for v in c.fixture_versions(E, T0 + 9)]

    whole = seen(range(4))
    assert all(seen(order) == whole for order in permutations(range(4)))
    assert [(x.rows, x.cursor) for x in whole[0]] == [(1, "end"), (1, "end"), (2, "end"), (1, "more")] and [v[3] for v in whole[1]] == [False, False, True]
    for missing in range(4):
        assert seen([i for i in range(4) if i != missing]) != whole


OLD, NEW = "2030-01-04T05:00:00Z", "2030-01-04T06:00:00Z"
DOUBTFUL = {  # 名称 → (各行, 游标, 逐版的（内容数、矛盾、存疑、分页、比赛标识）)
    "同页两版加游标": ([milestone("AAABBB", iso(START - HOUR), OLD), milestone("AAABBB")], "next", [(1, False, False, True, ("game-AAABBB",)), (1, False, True, True, ("game-AAABBB",))]),
    "同版双标识": ([milestone("AAABBB"), milestone("AAABBB", mid="other")], "", [(2, True, True, False, ("game-AAABBB", "other"))]),
    "两版各一标识": ([milestone("AAABBB", updated=OLD), milestone("AAABBB", mid="other")], "", [(1, False, False, False, ("game-AAABBB",)), (1, False, True, False, ("other",))]),
    "同版不同开赛时间加游标": ([milestone("AAABBB"), milestone("AAABBB", iso(START + HOUR))], "next", [(2, True, True, True, ("game-AAABBB",))]),
    "同版一行读不出球队": ([milestone("AAABBB"), milestone("AAABBB", away_team_id=None)], "next", [(2, True, True, True, ("game-AAABBB",))]),
}


@pytest.mark.parametrize("rows, cursor, expected", DOUBTFUL.values(), ids=DOUBTFUL)
def test_存疑页拒绝入样_审计仍逐行保留原始内容(rows, cursor, expected):
    made = []
    for given in (rows, rows[::-1]):
        p = Pages().series(T0).markets(T0, pair_markets("AAABBB")).page(T0, "/milestones", {"milestones": given, "cursor": cursor}, related_event_ticker=E)
        c = p.catalog()
        e, (page,) = c.entry(E, T0, POLICY), c.fixture_pages(E, T0)
        assert e.game is None and e.reason == "fixture_ambiguous"
        assert [(len(v.contents), v.conflict, v.ambiguous, v.incomplete, v.fixture_ids) for v in e.fixture_versions] == expected
        assert all(v.content_refs == (page.ref,) * len(v.contents) for v in e.fixture_versions) and {x for v in e.fixture_versions for x in v.contents} == {r.content_sha256 for r in page.observed}
        assert {r.row_sha256 for r in page.observed} == {digest(m) for m in rows} and all(r.fixture.problem in (None, "teams_unknown") for r in page.observed)  # 双方原样都在，没有占位值
        assert sorted(r.fixture.start_ns for r in page.observed if not r.fixture.problem) == sorted(utc_ns(m["start_date"]) for m in rows if m["details"]["away_team_id"])
        made.append((page.observed, page.versions, page.doubtful, [replace(v, pages_sha256="") for v in e.fixture_versions]))  # 原文摘要随行序变化
        before = e
        p.markets(T0 + 1, pair_markets("AAABBB")).fixture(T0 + 1, "AAABBB")  # 晚到的完整页：同一版重送不能了结，也不改变此前的结论
        later = p.catalog()
        assert later.entry(E, T0, POLICY) == before and later.fixture_pages(E, T0) == (page,)
        assert later.entry(E, T0 + 1, POLICY).reason == "fixture_ambiguous" and later.fixture_versions(E, T0 + 1)[-1].pages == 2
        assert reason(p.fixture(T0 + 2, "AAABBB", updated="2030-01-04T07:00:00Z"), T0 + 2) is None  # 更新的完整版本才恢复
    assert made[0] == made[1]


def test_存疑页里较旧的一版与完整页矛盾时两种内容都在():
    """旧版的矛盾不影响更新的版本，但那一版不再用于开赛历史。"""
    p = standard().fixture(T0 + 1, "AAABBB", updated="2030-01-04T08:00:00Z")
    rows = [milestone("AAABBB", iso(START + HOUR)), milestone("AAABBB", updated="2030-01-04T07:00:00Z")]
    c = p.page(T0 + 2, "/milestones", {"milestones": rows, "cursor": "next"}, related_event_ticker=E).catalog()
    first, middle, last = c.fixture_versions(E, T0 + 2)
    assert (len(first.contents), first.conflict, first.ambiguous, len(set(first.content_refs))) == (2, True, False, 2)
    assert (middle.ambiguous, middle.late, last.selected, last.conflict) == (True, True, True, False)
    assert [at for at, *_ in c.start_history(E, T0 + 2)] == [T0 + 1] and [at for at, *_ in c.start_history(E, T0 + 1)] == [T0]
    assert c.entry(E, T0 + 2, POLICY).reason == "fixture_page_incomplete"  # 不全的一页可能漏了更新的状态
    assert p.fixture(T0 + 3, "AAABBB", updated="2030-01-04T08:00:00Z").catalog().entry(E, T0 + 3, POLICY).game.start_ns == START
    assert not c.fixture_versions(E, T0 + 1)[0].conflict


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
    assert c.entry(E, T0, POLICY).game and c.entry(E, T0 + 1, POLICY).reason == "listing_page_unreadable"
    assert reason(p.markets(T0 + 2, pair_markets("AAABBB")), T0 + 2) == "fixture_page_incomplete"  # 坏的那页可能带着新状态
    assert reason(p.fixture(T0 + 3, "AAABBB"), T0 + 3) is None


CURSORS = {"空串": ({"cursor": ""}, "end"), "缺省": ({}, "missing"), "空值": ({"cursor": None}, "missing"), "非空": ({"cursor": "x"}, "more"), "整数零": ({"cursor": 0}, "invalid"), "布尔": ({"cursor": False}, "invalid")}
STATES = {
    "新版已推迟": ([milestone("AAABBB", status="postponed", updated="2030-01-04T07:00:00Z")], "fixture_postponed"),
    "只重送旧版": ([milestone("AAABBB")], None),
    "没有本场": ([milestone("CCCDDD")], None),
    "新版有一行读不出": ([milestone("AAABBB"), milestone("AAABBB", updated="昨天")], "fixture_ambiguous"),
}


@pytest.mark.parametrize("given, kind", CURSORS.values(), ids=CURSORS)
@pytest.mark.parametrize("rows, whole", STATES.values(), ids=STATES)
def test_游标的每种取值_收到的新状态不消失也不沿用旧版(given, kind, rows, whole):
    """旧版仍在龄期内。只有空串能证明完整。"""
    p = standard().page(T0 + 1, "/milestones", {"milestones": rows, **given}, related_event_ticker=E)
    c = p.catalog()
    assert c.entry(E, T0, POLICY) == standard().catalog().entry(E, T0, POLICY) and c.entry(E, T0, POLICY).game  # 到达之前不变
    got = reason(p, T0 + 1)
    assert got == whole if kind == "end" else got in ("fixture_ambiguous", "fixture_page_incomplete")
    page = c.fixture_pages(E, T0 + 1)[-1]
    assert page.cursor == kind and page.rows == len(rows) and len(page.observed) + page.unreadable == sum(m["details"]["main_game_event_ticker"] == E for m in rows)
    if "postponed" in str(rows):
        assert [x.fixture.status for x in page.observed] == ["postponed"] and c.entry(E, T0 + 1, POLICY).fixture_versions[-1].incomplete == (kind != "end")
    assert reason(p.fixture(T0 + 2, "AAABBB", updated="2030-01-04T08:00:00Z"), T0 + 2) is None  # 再来一页完整的新版才恢复


def swapped(**kw):
    """主队那一行写成客队的市场代码，其余不变。"""
    a, b = pair_markets("AAABBB")
    return [a, {**b, "ticker": a["ticker"], **kw}]


@pytest.mark.parametrize("kw", [{}, {"yes_bid_dollars": "0.3000", "yes_ask_dollars": "0.3200"}], ids=["同码同价", "同码异价"])
@pytest.mark.parametrize("flip", [1, -1])
def test_两队共用一个市场代码即拒绝_此前的判断不变(kw, flip):
    alone = Pages().series(T0).markets(T0, swapped(**kw)[::flip]).fixture(T0, "AAABBB").catalog()
    e = alone.entry(E, T0, POLICY)
    assert e.game is None and e.reason == "market_identity_conflict" and e.evidence_ids
    p = standard().markets(T0 + 1, swapped(**kw)[::flip])
    c = p.catalog()
    assert c.entry(E, T0, POLICY) == standard().catalog().entry(E, T0, POLICY) and c.owner_at(f"{E}-AAA", T0).value == (E, "team-AAA")
    assert reason(p, T0 + 1) == "market_identity_conflict" and c.owner_at(f"{E}-AAA", T0 + 1).reason == "conflict"
    assert reason(p.markets(T0 + 2, pair_markets("AAABBB")), T0 + 2) == "market_identity_conflict"  # 恢复正常的目录不能说明哪次是对的


def test_市场先后归给不同球队或不同比赛即拒绝_缩写与标识对调的仍按标识匹配():
    a, b = pair_markets("AAABBB")
    cross = [{**a, "ticker": b["ticker"]}, {**b, "ticker": a["ticker"]}]  # 代码后缀与球队相反，但两队各有一个市场
    g = Pages().series(T0).markets(T0, cross).fixture(T0, "AAABBB").catalog().entry(E, T0, POLICY).game
    assert (g.away_team_id, g.away_ticker, g.home_team_id, g.home_ticker) == ("team-AAA", f"{E}-BBB", "team-BBB", f"{E}-AAA")
    assert reason(standard().markets(T0 + 1, cross), T0 + 1) == "market_identity_conflict"
    other = [{**m, "ticker": a["ticker"]} if m["ticker"].endswith("CCC") else m for m in pair_markets("CCCDDD")]
    for pair in ("AAABBB", "CCCDDD"):
        p = standard().markets(T0 + 1, pair_markets("AAABBB")).markets(T0 + 1, other)
        assert reason(p, T0, pair) is None and reason(p, T0 + 1, pair) == "market_identity_conflict"


def no_size(rows, at):
    """第 at 行少一个买量，归属照样读得出。"""
    return [{k: v for k, v in m.items() if i != at or k != "yes_bid_size_fp"} for i, m in enumerate(rows)]


MOVED = [{**m, "ticker": f"{E}-AAA"} if m["ticker"].endswith("CCC") else m for m in pair_markets("CCCDDD")]  # A 场的一个市场改写在另一场之下


@pytest.mark.parametrize("flip", [1, -1], ids=["正序", "倒序"])
@pytest.mark.parametrize("rows, bad", [
    (swapped(), 0), (swapped(), 1), (swapped() + pair_markets("EEEFFF"), 3), (MOVED, 0), (MOVED, 1), (MOVED + pair_markets("EEEFFF"), 2),
], ids=["两队同码_坏在首行", "两队同码_坏在次行", "两队同码_坏在同页另一场", "跨场改属_坏在冲突行", "跨场改属_坏在另一行", "跨场改属_坏在同页另一场"])  # fmt: skip
def test_同页坏报价不掩盖归属冲突(rows, bad, flip):
    p, before = standard(), standard().catalog()
    p.markets(T0 + MIN, no_size(rows, bad)[::flip])
    for at, good in ((T0 + MIN, ()), (T0 + 2 * MIN, [m for pair in ("AAABBB", "CCCDDD", "EEEFFF") for m in pair_markets(pair)])):  # 冲突页，随后重送正常页
        if good:
            p.markets(at, good)
        c = p.catalog()
        assert c.entry(E, T0 + MIN - 1, POLICY) == before.entry(E, T0 + MIN - 1, POLICY) and c.owner_at(f"{E}-AAA", T0 + MIN - 1).value == (E, "team-AAA")
        e = c.entry(E, at, POLICY)
        assert (e.game, e.reason, c.owner_at(f"{E}-AAA", at).reason) == (None, "market_identity_conflict", "conflict")
        assert {"p:2", "p:6"} <= set(e.evidence_ids) and {ref for *_, ref in c.owners(f"{E}-AAA", at)} == {"p:2", "p:6"}  # 两份原页
    assert reason(p, T0 + 2 * MIN, "EEEFFF") is None  # 与冲突无关的一场随正常页恢复


@pytest.mark.parametrize("rows", [no_size(pair_markets("AAABBB"), 0), [{**m, "custom_strike": None, "yes_bid_dollars": "x"} for m in pair_markets("AAABBB")], [*pair_markets("AAABBB"), {"ticker": "x"}]])
def test_单纯读不出报价不算归属冲突_坏页也不放行(rows):
    p = standard().markets(T0 + MIN, rows)
    c = p.catalog()
    assert c.owner_at(f"{E}-AAA", T0 + MIN).value == (E, "team-AAA") and reason(p, T0 + MIN) == "listing_page_unreadable"
    assert reason(p.markets(T0 + 2 * MIN, pair_markets("AAABBB")), T0 + 2 * MIN) is None


@pytest.mark.parametrize("raw", ["{", "[]", '{"markets": {}}', '{"markets": [1]}', '{"markets": [{"ticker": "x"}]}'])
def test_认不出涉及哪些比赛的目录页_已见过的各场都暂停(raw):
    p = standard().add(T0 + MIN, path="/markets", params={"series_ticker": "KXNBAGAME"}, raw=raw)
    assert reason(p, T0 + MIN - 1) is None and {reason(p, T0 + MIN, x) for x in ("AAABBB", "CCCDDD", "EEEFFF")} == {"listing_page_unreadable"}
    assert reason(p.markets(T0 + 2 * MIN, pair_markets("AAABBB")), T0 + 2 * MIN) is None and reason(p, T0 + 2 * MIN, "CCCDDD") == "listing_page_unreadable"


def test_结算来源一变_旧目录的指纹立即不可用():
    """只换来源名称，条款地址与文件不变。"""
    old, at = pair_markets("AAABBB"), T0 + MIN
    p = standard().series(at, sources=("Other League",))
    c = p.catalog()
    assert c.entry(E, at - 1, POLICY) == standard().catalog().entry(E, at - 1, POLICY) and c.entry(E, at - 1, POLICY).game
    e = c.entry(E, at, POLICY)
    assert e.reason == "settlement_source_changed" and "p:6" in e.evidence_ids  # 目录延迟
    p.add(at + 1, "schedule_event", source="nba", job="nba:markets", event="failed", reason="超时")
    assert reason(p, at + 1) == "settlement_source_changed"  # 目录失败
    assert reason(p.markets(at + 2, old), at + 2) == "needs_mapping"  # 目录到了，新来源没有登记
    p.series(at + 3)
    assert reason(p, at + 3) == "settlement_source_changed"  # 来源恢复，目录仍是按另一来源算的
    assert reason(p.markets(at + 4, old), at + 4) is None
    assert reason(standard().series(at), at) is None  # 原来源、原文件重取


@pytest.mark.parametrize("raw", ["{", "[]", "{}", '{"series": {"ticker": "KXNBAGAME", "settlement_sources": [], "contract_terms_url": "u"}}', '{"series": {"ticker": "KXNBAGAME", "settlement_sources": [{}], "contract_terms_url": "u"}}'])
def test_系列页读不出或过旧即无法核实来源(raw):
    at = T0 + MIN
    p = standard().add(at, path="/series/KXNBAGAME", params={}, raw=raw)
    assert reason(p, at - 1) is None and reason(p, at) == "series_unreadable"
    assert p.catalog().entry(E, at, POLICY).evidence_ids[-1] == "p:6" and p.catalog().rejected[-1][0] == "p:6"
    assert reason(p.series(at + 1), at + 1) is None
    q, late = standard(), T0 + POLICY.max_series_age_ns
    for t in (late, late + 1):
        q.markets(t, pair_markets("AAABBB")).fixture(t, "AAABBB")
    assert reason(q, late) is None and reason(q, late + 1) == "series_stale"


def test_条款文件换成不可用的之后不再沿用旧的():
    p = standard().add(T0 + 1, "contract_terms_rejected", url=URL, blob_sha256="1" * 64, reason="不是 PDF")
    assert reason(p, T0) is None and reason(p, T0 + 1) == "needs_mapping"
    assert reason(p.series(T0 + 2), T0 + 2) is None


def test_收到先后与记录排列无关且环境不得混用():
    p = standard()
    c = NbaCatalog(reversed(p.rows), ENV, APPROVED)
    assert [c.entry(e, T0, POLICY) for e in c.events(T0)] == [p.catalog().entry(e, T0, POLICY) for e in c.events(T0)]
    with pytest.raises(ValueError, match="环境"):
        NbaCatalog(p.rows, "prod", APPROVED)
    with pytest.raises(ValueError):
        EntryPolicy(margin_ns=0)


def test_复核工具单列前后不一的市场_结果由未出变为已出不算():
    a, b = pair_markets("AAABBB")
    settled = [a | {"result": "yes"}, b | {"result": "no"}]
    for pages in ([[a, b], settled], [settled, [a, b]]):
        events, conflicts = nba_rules.merge([{"markets": m} for m in pages])
        assert conflicts == {} and [m["result"] for m in events[E]] == ["yes", "no"]
    for change in ({"rules_secondary": "Changed."}, {"result": "no"}):
        for pages in ([settled, [settled[0] | change, b]], [[settled[0] | change, b], settled]):
            events, conflicts = nba_rules.merge([{"markets": m + pair_markets("CCCDDD")} for m in pages])
            assert conflicts == {f"{E}-AAA": list(change)} and list(events) == [event("CCCDDD")]


def test_复核工具按指纹归类并只列出去掉球队名与日期后的差异(tmp_path, capsys, monkeypatch):
    changed = [m | {"rules_secondary": "Synthetic void terms for the game.", "result": r} for m, r in zip(pair_markets("CCCDDD"), ("yes", "no"))]
    found, texts = nba_rules.classify(nba_rules.merge([{"markets": pair_markets("AAABBB") + changed}, {"markets": pair_markets("AAABBB")}])[0], SOURCES)
    assert sorted((g["games"], g["results"].popitem()[0]) for g in found.values()) == [(1, "no/yes"), (1, "未结算/未结算")]
    old, new = prints("AAABBB").pop(), (texts.keys() - prints("AAABBB")).pop()
    monkeypatch.setattr(nba_rules, "APPROVALS", tuple(replace(APPROVED[0], fingerprint=f) for f in (old, new)))
    (tmp_path / "p.json").write_text(json.dumps({"markets": pair_markets("AAABBB") + changed}))
    nba_rules.main([str(tmp_path / "p.json"), *(x for s in SOURCES for x in ("--source", s))])
    assert [x[2:] for x in json.loads(capsys.readouterr().out)["registered_differences"][0]] == ["terms.", "terms", "for", "the", "game."]
