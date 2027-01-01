"""由留存的公开页得出当时可见的赛程、球队与市场对应、最优报价，并判定能否赛前入样。

各类事实都从收到时起可知，实体首两项为（环境, 类别）：
- fixture  赛程，取自赛事里程碑页。比赛、主客队与开赛时刻只取自这里的稳定标识，不从市场代码的球队缩写推断。
- listing  合约，取自市场目录页。每队一个市场，以球队标识与赛程相连。
- quote    同一目录页的最优一档。只有一档，不能当作完整深度。
- past     各队已结束的比赛，赛程页附带，按比赛时刻分组。

身份不明、来源矛盾，或不能证明尚未开赛的，一律拒绝赛前入样并给出原因。
"""

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, date, datetime, time
from zoneinfo import ZoneInfo

from kqr.core.canonical import digest, fixed, loads, sha256, utc_ns
from kqr.core.visibility import Answer, Fact, FactTable
from kqr.nba.rules import Approval, GameRule, RuleInvalid, approved, fingerprint

SERIES = "KXNBAGAME"
LEAGUE = "NBA"
NS = 10**9
RECORD_KINDS = ("rest_page", "contract_terms", "contract_terms_rejected")  # NbaCatalog 所读的全部记录种类。筛选输入须用它，漏掉条款失效会让旧条款继续生效
EASTERN = ZoneInfo("America/New_York")  # 比赛日按联盟所用的东部日期
MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
EVENT = re.compile(rf"[A-Z]+-(\d\d)({'|'.join(MONTHS)})(\d\d)[A-Z0-9]+")


@dataclass(frozen=True)
class Fixture:
    """赛程的一版。problem 不为空时其余字段不可用。"""

    fixture_id: str = ""
    away_team_id: str = ""
    home_team_id: str = ""
    league: str = ""
    season_type: str | None = None
    start_ns: int = 0
    status: str = ""
    problem: str | None = None


@dataclass(frozen=True)
class Side:
    ticker: str
    team_id: str
    status: str
    open_ns: int
    close_ns: int
    exchange_index: int
    fingerprint: str


@dataclass(frozen=True)
class Listing:
    """tickers 为该页写在本场之下的全部市场，坏页也照记；sources 为算规则指纹时所用的结算来源。"""

    sides: tuple[Side, ...] = ()
    problem: str | None = None
    tickers: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class Series:
    """系列页的一版。problem 不为空时不知道现行的结算来源。"""

    sources: tuple[str, ...] = ()
    problem: str | None = None


@dataclass(frozen=True)
class Quote:
    """最优一档，YES 轴，价格 e4、数量 e2。没有挂单的一侧为空，不是零价。"""

    bid: tuple[int, int] | None
    ask: tuple[int, int] | None


@dataclass(frozen=True)
class PastGame:
    """一队已结束的一场，出自赛程页附带的近况，从收到该页起可知。"""

    opponent_id: str
    points: int
    opponent_points: int


@dataclass(frozen=True)
class EntryPolicy:
    """赛前入样的界限。赛程状态由来源的后台任务维护、会滞后，所以另要求距开赛还有余量。"""

    margin_ns: int = 10 * 60 * NS
    max_fixture_age_ns: int = 30 * 60 * NS
    max_listing_age_ns: int = 10 * 60 * NS
    max_series_age_ns: int = 60 * 60 * NS  # 结算来源写在系列页，留存默认每 10 分钟取一次

    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for v in vars(self).values()):
            raise ValueError("界限须为正整数纳秒")


@dataclass(frozen=True)
class Game:
    """某一决策时刻确认可赛前入样的一场。"""

    event_ticker: str
    fixture_id: str
    away_team_id: str
    home_team_id: str
    away_ticker: str
    home_ticker: str
    exchange_index: int
    start_ns: int
    first_start_ns: int  # 当时已知的最早一版。与原定同日，但不能证明就是原定时分
    game_day: str  # 东部日期，随改期而变
    season_type: str | None
    revisions: int  # 当时已见过几次开赛时刻变更
    rule: GameRule
    evidence_ids: tuple[str, ...]

    @property
    def teams(self) -> tuple[str, str]:
        return self.away_team_id, self.home_team_id

    def ticker_of(self, team_id: str) -> str:
        return {self.away_team_id: self.away_ticker, self.home_team_id: self.home_ticker}[team_id]


@dataclass(frozen=True)
class FixtureRow:
    """赛程页里的一行，照原样记下，不含任何判断。"""

    updated_ns: int
    fixture: Fixture
    content_sha256: str  # 入样所依据各字段的摘要，同一版出现两种即矛盾
    row_sha256: str  # 整行的摘要，含近况等不参与判断的字段


@dataclass(frozen=True)
class FixturePage:
    """按本场查询得到的一张赛程页，不含本场的也记。摘要取自原文，与收到的先后无关。"""

    ref: str
    sha256: str
    rows: int  # 整页的里程碑条数
    cursor: str  # end 空串，即已到末页；more 非空，还有下一页；missing 缺省或为空值；invalid 不是字符串。只有 end 能证明本页完整
    unreadable: int  # 读不出的行数，不知属于哪场
    observed: tuple[FixtureRow, ...]  # 本场的每一行，重复的也各记一次，与页内次序无关

    @property
    def versions(self) -> tuple[int, ...]:
        """本页给出的各版来源更新时刻。"""
        return tuple(sorted({r.updated_ns for r in self.observed}))

    @property
    def fixture_ids(self) -> tuple[str, ...]:
        return tuple(sorted({r.fixture.fixture_id for r in self.observed}))

    @property
    def doubtful(self) -> bool:
        """不能证明本页完整，有行读不出，或一个事件对应多场：不据此认定是哪一场。"""
        return not self.whole or len(self.fixture_ids) > 1

    @property
    def whole(self) -> bool:
        return self.cursor == "end" and not self.unreadable


@dataclass(frozen=True)
class FixtureVersion:
    """决策时已知的一版赛程，供事后核对有没有漏页、迟到或矛盾。"""

    updated_ns: int
    selected: bool  # 来源最新的一版，入样判断依据它
    conflict: bool  # 同一版出现过不同内容，只看逐行观察
    ambiguous: bool  # 是某张存疑页的最新一版，因此判为 fixture_ambiguous
    late: bool  # 首次收到时已经见过更新的版本
    incomplete: bool  # 有所属页不能证明完整，或有行读不出
    fixture_ids: tuple[str, ...]
    contents: tuple[str, ...]  # 各种内容的摘要，已排序
    content_refs: tuple[str, ...]  # 与 contents 逐项对应：首次给出该内容的页。全部所属页见 NbaCatalog.fixture_pages
    first_seen_ns: int
    last_seen_ns: int
    pages: int
    pages_sha256: str  # 全部页面的标识与摘要，与次序无关。逐页清单见 NbaCatalog.fixture_pages


@dataclass(frozen=True)
class Entry:
    """game 与 reason 恰有其一。"""

    event_ticker: str
    game: Game | None
    reason: str | None
    evidence_ids: tuple[str, ...] = ()
    fixture_versions: tuple[FixtureVersion, ...] = ()  # 决策时已知的全部版本，先旧后新，不论入样与否


def event_day(event: str) -> date | None:
    m = EVENT.fullmatch(event)
    try:
        return m and date(2000 + int(m[1]), MONTHS.index(m[2]) + 1, int(m[3]))
    except ValueError:
        return None


def eastern_day(at_ns: int) -> date:
    return datetime.fromtimestamp(at_ns // NS, UTC).astimezone(EASTERN).date()


class NbaCatalog:
    """records 顺序不限；每条须带 received_at_ns、ingest_seq 与 raw_ref。只读 RECORD_KINDS，其余忽略。sha256 由所读内容与规则登记算出，与给出次序无关。"""

    def __init__(self, records: Iterable[dict], environment: str, approvals: tuple[Approval, ...]):
        self.environment, self.approvals, self.rejected = environment, tuple(approvals), []
        facts, self._starts, self._events, self._pages = [], {}, {}, {}
        self._owners: dict[str, list[tuple[int, str, str, str]]] = {}  # 市场 → (收到时刻, 比赛, 球队, 首次给出的页)，每种归属一项，读不出的为空串
        self._unread: dict[str, list[tuple[int, bool, str]]] = {}  # 比赛 → 各赛程页 (收到时刻, 是否不能证明完整, 证据)
        said: dict[tuple, set[str]] = {}
        doubted: set[tuple] = set()
        latest: dict[str, tuple[str, ...]] = {}  # 比赛 → 最近一份可读目录里的市场，供坏页判断是否已有归属冲突
        chains: dict[str, tuple[str | None, set[str]]] = {}  # 同一次翻页的查询 → (首条市场, 上一页的全部市场)
        sources, self._terms, terms_url, documents = None, [], None, {}
        records = sorted(records, key=lambda r: (r["received_at_ns"], r["ingest_seq"]))
        read = [r for r in records if r["kind"] in RECORD_KINDS]
        self.sha256 = digest([environment, [asdict(a) for a in self.approvals], [
            [r["kind"], r["received_at_ns"], r["ingest_seq"], r["raw_ref"], r.get("path"), r.get("params"), sha256(r["raw"]) if "raw" in r else None, r.get("url"), r.get("blob_sha256")] for r in read
        ]])  # fmt: skip
        for rec in records:
            if rec.get("environment") != environment:
                raise ValueError("记录与查询的环境不一致")
            at, order, ref = rec["received_at_ns"], (rec["received_at_ns"], rec["ingest_seq"]), rec["raw_ref"]
            if rec["kind"] == "contract_terms":
                documents[rec["url"]] = rec["blob_sha256"]
                self._terms.append((at, documents.get(terms_url)))
            if rec["kind"] == "contract_terms_rejected":  # 取到的已不是可用的条款，此前那份不能再当作现行
                documents.pop(rec["url"], None)
                self._terms.append((at, documents.get(terms_url)))
            if rec["kind"] != "rest_page":
                continue
            path, params = rec["path"], rec["params"]
            event = params.get("related_event_ticker") if path == "/milestones" else None
            try:
                try:
                    body = loads(rec["raw"])
                except ValueError:
                    if path not in (f"/series/{SERIES}", "/markets"):
                        raise
                    body = None  # 目录页与系列页读不出也是一次观察，由各自的分支记下
                if path == f"/series/{SERIES}":
                    sources, terms_url, problem = None, None, "series_unreadable"  # 读不出即不知道现行来源，不沿用上一版
                    try:
                        (sources, terms_url), problem = series_page(body), None
                    finally:
                        facts.append(Fact((environment, "series", SERIES), order, Series(sources or (), problem), ref, at, "V1", at))
                        self._terms.append((at, documents.get(terms_url)))
                elif event is not None:
                    page, problems = _fixture_page(rec["raw"], event, ref)
                    self.rejected += [(ref, x) for x in problems]
                    self._unread.setdefault(event, []).append((at, not page.whole, ref))
                    self._pages.setdefault(event, []).append((at, page))
                    for updated in page.versions:
                        key, rows = (event, updated), [r for r in page.observed if r.updated_ns == updated]
                        # 来源同一版给出两种内容，谁对谁错无从判断。此后重送其中任何一种都不能了结，只有更新的版本才恢复。存疑页同此
                        known = said.setdefault(key, set())
                        known |= {r.content_sha256 for r in rows}
                        if page.doubtful and updated == page.versions[-1]:
                            doubted.add(key)
                        fixture = Fixture(problem="fixture_ambiguous") if key in doubted else Fixture(problem="fixture_conflict") if len(known) > 1 else rows[0].fixture
                        if page.doubtful and not fixture.problem:
                            continue  # 存疑页里较旧的一版只用来发现矛盾，不当作可用的赛程
                        # 来源更新时刻为主，晚到的旧版不覆盖新版；同一版再次收到只刷新龄期
                        facts.append(Fact((environment, "fixture", event), (updated, *order), fixture, ref, at, "V1", at))
                        self._starts.setdefault(event, []).append((at, updated, fixture.start_ns if not fixture.problem else None, ref))
                    past = []
                    try:
                        past += _past(body, event) if not page.unreadable else ()
                    except (ValueError, KeyError, TypeError, AttributeError) as e:  # 近况读不出不影响赛程
                        self.rejected.append((ref, f"近况 {type(e).__name__}: {e}"))
                    facts += [Fact((environment, "past", team), (began, *order), game, ref, at, "V1", at) for team, began, game in past]
                elif path == "/markets" and params.get("series_ticker") == SERIES:
                    owners, whole = _owners(body)  # 归属先于报价记下，与本页能否使用无关
                    for t, e, team in owners:
                        if all(x[1:3] != (e, team) for x in self._owners.setdefault(t, [])):
                            self._owners[t].append((at, e, team, ref))
                    named: dict[str, set[str]] = {}
                    for t, e, _ in owners:
                        if e:
                            named.setdefault(e, set()).add(t)
                    chain, problem = digest({k: v for k, v in params.items() if k != "cursor"}), "listing_page_unreadable"
                    first, previous = chains.get(chain, (None, set())) if params.get("cursor") else (None, set())
                    tickers = {t for t, _, _ in owners}
                    chains[chain] = first or (owners[0][0] if owners else None), tickers
                    try:
                        if first in tickers or tickers and tickers <= previous:  # 游标失效，翻页又回到已给过的内容：不是新的快照
                            problem = "listing_page_repeated"
                            raise ValueError("翻页重复")
                        listings = _listings(body, sources)
                    except (ValueError, KeyError, TypeError, AttributeError) as e:
                        self.rejected.append((ref, f"{type(e).__name__}: {e}"))
                        # 整页不用，也不沿用更早的目录：这页可能带着新状态。认不全是哪些比赛时，已见过的全部在内
                        listings = [(x, Listing(problem=problem, tickers=tuple(sorted({*named.get(x, ()), *latest.get(x, ())}))), []) for x in sorted(named.keys() | (set() if whole else self._events.keys()))]
                    for event, listing, quotes in listings:
                        facts.append(Fact((environment, "listing", event), order, listing, ref, at, "V1", at))
                        self._events.setdefault(event, at)
                        latest[event] = listing.tickers
                        facts += [Fact((environment, "quote", t), order, q, ref, at, "V1", at) for t, q in quotes]
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                self.rejected.append((ref, f"{type(e).__name__}: {e}"))
                if event is not None and path == "/milestones":
                    self._unread.setdefault(event, []).append((at, True, ref))
        self.evidence = tuple(facts)  # 逐条事实，含不可用的。只供统计覆盖，含事后信息，不得用来取值
        self.facts = FactTable(facts)  # 供共享数据入口直接按时点查询

    @property
    def incomplete_pages(self) -> int:
        """不能证明完整或读不出的赛程页数。"""
        return sum(bad for rows in self._unread.values() for _, bad, _ in rows)

    def events(self, decision_time_ns: int) -> tuple[str, ...]:
        """当时已经见过的全部比赛，含此后不可入样的。覆盖率以此为分母。"""
        return tuple(sorted(e for e, at in self._events.items() if at <= decision_time_ns))

    def owner_at(self, ticker: str, decision_time_ns: int) -> Answer:
        """当时所知该市场属于哪场、YES 为哪队：(比赛, 球队)。出现过两场或两队即矛盾，从第二种可见起不可用，不影响此前的查询。"""
        known = self.owners(ticker, decision_time_ns)
        events, teams = {e for _, e, _, _ in known if e}, {team for _, _, team, _ in known if team}
        if len(events) > 1 or len(teams) > 1:
            return Answer(reason="conflict")
        return Answer((*events, *(teams or {""}))) if events else Answer(reason="not_yet_available")

    def owners(self, ticker: str, decision_time_ns: int) -> tuple[tuple[int, str, str, str], ...]:
        """当时已见过的每种归属：(首次可见时刻, 比赛, 球队, 首次给出它的页)，读不出的为空串。因报价等原因整页不用的目录页也在内。"""
        return tuple(sorted(x for x in self._owners.get(ticker, ()) if x[0] <= decision_time_ns))

    def quote(self, ticker: str, decision_time_ns: int, *, max_age_ns: int | None) -> Answer:
        return self.facts.as_of((self.environment, "quote", ticker), decision_time_ns, max_age_ns=max_age_ns)

    def fixture(self, event: str, decision_time_ns: int, *, max_age_ns: int | None = None) -> Answer:
        return self.facts.as_of((self.environment, "fixture", event), decision_time_ns, max_age_ns=max_age_ns)

    def start_history(self, event: str, decision_time_ns: int) -> tuple[tuple[int, int, str], ...]:
        """当时已知的各版开赛时刻：(首次可见时刻, 开赛时刻, 证据)。按来源版本排列，相同的连续值只留首次，当时已有矛盾的版本不列。"""
        known = [r for r in self._starts.get(event, ()) if r[0] <= decision_time_ns]
        disputed, out = {updated for _, updated, start, _ in known if start is None}, []
        for at, _, start, ref in sorted((r for r in known if r[1] not in disputed), key=lambda r: (r[1], r[0])):
            if not out or out[-1][1] != start:
                out.append((at, start, ref))
        return tuple(out)

    def known_day(self, event: str, decision_time_ns: int) -> date | None:
        """当时最近一版无矛盾赛程的东部日期，一版也没有则为原定比赛日。不看龄期：已有持仓不因赛程过旧而丢掉归组。"""
        known = self.start_history(event, decision_time_ns)
        return eastern_day(known[-1][1]) if known else event_day(event)

    def fixture_pages(self, event: str, decision_time_ns: int) -> tuple[FixturePage, ...]:
        """当时已收到的全部赛程页，按标识排列。"""
        return tuple(sorted((p for at, p in self._pages.get(event, ()) if at <= decision_time_ns), key=lambda p: (p.ref, p.sha256)))

    def fixture_versions(self, event: str, decision_time_ns: int) -> tuple[FixtureVersion, ...]:
        """逐版汇总当时已收到的逐行观察。矛盾与分页取自原始各行，不取自判定结果。"""
        groups: dict[int, list[tuple[int, FixturePage]]] = {}
        for at, page in self._pages.get(event, ()):
            for u in page.versions if at <= decision_time_ns else ():
                groups.setdefault(u, []).append((at, page))
        first, out = {u: rows[0][0] for u, rows in groups.items()}, []  # 各页已按收到先后排列
        for u, rows in sorted(groups.items()):
            refs, ids = {}, set()
            for _, page in rows:
                for x in page.observed:
                    if x.updated_ns == u:
                        refs.setdefault(x.content_sha256, page.ref)
                        ids.add(x.fixture.fixture_id)
            out.append(FixtureVersion(
                u, u == max(groups), len(refs) > 1, any(p.doubtful and u == p.versions[-1] for _, p in rows), any(v > u and at < first[u] for v, at in first.items()), any(not p.whole for _, p in rows),
                tuple(sorted(ids)), tuple(sorted(refs)), tuple(refs[c] for c in sorted(refs)), first[u], rows[-1][0], len(rows), digest(sorted([p.ref, p.sha256] for _, p in rows)),
            ))  # fmt: skip
        return tuple(out)

    def entry(self, event: str, decision_time_ns: int, policy: EntryPolicy) -> Entry:
        t, evidence, versions = decision_time_ns, [], self.fixture_versions(event, decision_time_ns)

        def no(reason: str) -> Entry:
            return Entry(event, None, reason, tuple(dict.fromkeys(evidence)), versions)

        listed = self.facts.as_of((self.environment, "listing", event), t, max_age_ns=policy.max_listing_age_ns)
        evidence += [listed.evidence_id] if listed.evidence_id else []
        if not listed.ok:
            return no(f"listing_{listed.reason}")
        listing = listed.value
        if disputed := [x for x in listing.tickers if self.owner_at(x, t).reason == "conflict"]:
            evidence += [ref for x in disputed for *_, ref in self.owners(x, t)]
            return no("market_identity_conflict")
        planned = self.fixture(event, t, max_age_ns=policy.max_fixture_age_ns)
        evidence += [planned.evidence_id] if planned.evidence_id else []
        if not planned.ok:
            return no(f"fixture_{planned.reason}")
        fixture = planned.value
        if problem := listing.problem or fixture.problem:
            return no(problem)
        *_, (_, incomplete, ref) = (x for x in self._unread[event] if x[0] <= t)
        if incomplete:
            evidence.append(ref)
            return no("fixture_page_incomplete")  # 最近收到的一页可能漏了新状态，不沿用更早的一版，直到再收到完整的一页
        sides = {s.team_id: s for s in listing.sides}
        if len({s.ticker for s in listing.sides}) != 2 or any(self.owner_at(s.ticker, t).value != (event, s.team_id) for s in listing.sides):
            return no("market_identity_conflict")
        if fixture.league != LEAGUE:
            return no("other_league")
        if set(sides) != {fixture.away_team_id, fixture.home_team_id}:
            return no("teams_mismatch")
        if fixture.status != "scheduled":
            return no(f"fixture_{fixture.status or 'status_unknown'}")
        if t + policy.margin_ns > fixture.start_ns:
            return no("cannot_prove_pregame")
        if any(s.status != "active" or not s.open_ns <= t < s.close_ns for s in listing.sides):
            return no("market_not_open")
        series = self.facts.as_of((self.environment, "series", SERIES), t, max_age_ns=policy.max_series_age_ns)
        evidence += [series.evidence_id] if series.evidence_id else []
        if not series.ok:
            return no(f"series_{series.reason}")
        if series.value.problem:
            return no(series.value.problem)
        if series.value.sources != listing.sources:
            return no("settlement_source_changed")  # 指纹按旧来源算出，等目录按现行来源重算
        terms = next((sha for at, sha in reversed(self._terms) if at <= t), None)
        rules = {approved(self.approvals, self.environment, s.fingerprint, terms) for s in listing.sides}
        rule = rules.pop() if len(rules) == 1 else None
        if rule is None:
            return no("needs_mapping")
        starts = self.start_history(event, t)
        original = starts[0][1]
        evidence += [ref for _, _, ref in starts]
        if eastern_day(original) != event_day(event):
            return no("original_start_unknown")  # 第一次看到时已经改过期，48 小时无从起算
        # 事件代码只证明原定日期，首次看到的那版可能已在同日内改过，所以从当日零点起算，保证仍在时限之内
        earliest = int(datetime.combine(eastern_day(original), time(), EASTERN).timestamp()) * NS
        if fixture.start_ns >= earliest + rule.void_after_ns:
            return no("void_expected" if fixture.start_ns >= original + rule.void_after_ns else "void_uncertain")
        away, home = sides[fixture.away_team_id], sides[fixture.home_team_id]
        if away.exchange_index != home.exchange_index:
            return no("split_shards")
        return Entry(event, Game(
            event, fixture.fixture_id, away.team_id, home.team_id, away.ticker, home.ticker, away.exchange_index, fixture.start_ns, original,
            eastern_day(fixture.start_ns).isoformat(), fixture.season_type, len(starts) - 1, rule, tuple(dict.fromkeys(evidence)),
        ), None, tuple(dict.fromkeys(evidence)), versions)  # fmt: skip


def _text(row: dict, name: str) -> str:
    if not isinstance(row[name], str) or not row[name]:
        raise ValueError(f"缺少 {name}")
    return row[name]


def series_page(body: dict) -> tuple[tuple[str, ...], str]:
    """系列页的 (结算来源名称, 条款地址)，读不出即报 ValueError。"""
    try:
        row = body["series"]
        if row["ticker"] != SERIES or not isinstance(row["settlement_sources"], list) or not row["settlement_sources"]:
            raise ValueError("系列页不符")
        return tuple(_text(s, "name") for s in row["settlement_sources"]), _text(row, "contract_terms_url")
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"系列页读不出：{type(e).__name__}: {e}") from None


def _fixture_page(text: str, event: str, ref: str) -> tuple[FixturePage, list[str]]:
    """以该事件为主赛事的每一行，逐行按自己的版本归类，与页内次序无关。一行读不出不影响其余各行，另记原因。"""
    body, out, problems = loads(text), [], []
    if not isinstance(body["milestones"], list):
        raise ValueError("milestones 不是列表")
    for m in body["milestones"]:
        try:
            if m["details"].get("main_game_event_ticker") == event:
                f, d = _fixture(m), m["details"]
                raw = [m.get("type"), m.get("start_date"), d.get("away_team_id"), d.get("home_team_id")]  # 读不出球队的行，原样内容也要分得开
                out.append(FixtureRow(utc_ns(m["last_updated_ts"]), f, digest([asdict(f), raw if f.problem else None]), digest(m)))
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            problems.append(f"{type(e).__name__}: {e}")
    c = body.get("cursor")  # 官方响应结构只把 milestones 列为必需
    cursor = "missing" if c is None else "invalid" if not isinstance(c, str) else "more" if c else "end"
    return FixturePage(ref, sha256(text), len(body["milestones"]), cursor, len(problems), tuple(sorted(out, key=lambda r: (r.updated_ns, r.content_sha256, r.row_sha256)))), problems


def check_fixture_page(text: str, event: str) -> None:
    """供留存判断这次算不算取到：不能证明完整或有行读不出即报错，原文照样保留。"""
    page, problems = _fixture_page(text, event, "")
    if not page.whole:
        raise ValueError(f"赛程页不能证明完整：游标 {page.cursor}，{page.unreadable} 行读不出 {'；'.join(problems)}".rstrip())


def _fixture(m: dict) -> Fixture:
    d = m["details"]
    away, home, season = d.get("away_team_id"), d.get("home_team_id"), d.get("season_type")
    league, season, status = str(d.get("league")), season if isinstance(season, str) else None, str(d.get("status") or "")
    if m["type"] != "basketball_game" or not (isinstance(away, str) and isinstance(home, str) and away and home and away != home):
        return Fixture(_text(m, "id"), league=league, season_type=season, status=status, problem="teams_unknown")
    return Fixture(_text(m, "id"), away, home, league, season, utc_ns(m["start_date"]), status)


def _past(body: dict, event: str):
    """各队近况：(球队, 比赛时刻, 赛果)。比分缺失或相等的不算已结束。"""
    for m in body["milestones"]:
        d = m["details"]
        if d.get("main_game_event_ticker") != event or d.get("league") != LEAGUE:
            continue
        for g in (*(d.get("away_last_games") or ()), *(d.get("home_last_games") or ())):
            scores = g.get("points"), g.get("opponent_points")
            if all(type(x) is int and x >= 0 for x in scores) and scores[0] != scores[1]:
                yield _text(g, "structured_id"), utc_ns(g["date"]), PastGame(_text(g, "opponent_structured_id"), *scores)


def _owners(body) -> tuple[list[tuple[str, str, str]], bool]:
    """逐行读出 (市场, 比赛, 球队)，读不出的比赛或球队为空串，不看报价等其他字段。另给出是否认得全本页涉及哪些比赛。"""
    rows = body.get("markets") if isinstance(body, dict) else None
    out, whole = [], isinstance(rows, list)
    for m in rows if whole else ():
        m = m if isinstance(m, dict) else {}
        strike = m.get("custom_strike")
        ticker, event, team = (x if isinstance(x, str) else "" for x in (m.get("ticker"), m.get("event_ticker"), strike.get("basketball_team") if isinstance(strike, dict) else None))
        whole &= bool(ticker and event)
        if ticker:
            out.append((ticker, event, team))
    return out, whole


def _listings(body: dict, sources: tuple[str, ...] | None) -> list[tuple[str, Listing, list[tuple[str, Quote]]]]:
    """整页先读完再产出：有一行读不出就整页不用，不从中挑出看似完好的行。"""
    if not isinstance(body["markets"], list):
        raise ValueError("markets 不是列表")
    groups: dict[str, list[dict]] = {}
    for row in body["markets"]:
        groups.setdefault(_text(row, "event_ticker"), []).append(row)
    out = []
    for event, rows in sorted(groups.items()):
        quotes = [(_text(r, "ticker"), Quote(_level(r, "bid"), _level(r, "ask"))) for r in rows]
        listing = _listing(event, sorted(rows, key=lambda r: r["ticker"]), sources)
        out.append((event, replace(listing, tickers=tuple(sorted({r["ticker"] for r in rows})), sources=sources or ()), quotes))
    return out


def _listing(event: str, rows: list[dict], sources: tuple[str, ...] | None) -> Listing:
    day = event_day(event)
    if len(rows) != 2:
        return Listing(problem="not_two_markets")
    if day is None:
        return Listing(problem="event_day_unknown")
    if sources is None:
        return Listing(problem="series_unseen")
    teams = [(r.get("custom_strike") or {}).get("basketball_team") for r in rows]
    names = [r.get("yes_sub_title") for r in rows]
    if not all(isinstance(x, str) and x for x in (*teams, *names)) or len(set(teams)) != 2:
        return Listing(problem="teams_unknown")
    if rows[0]["ticker"] == rows[1]["ticker"]:
        return Listing(problem="market_identity_conflict")  # 两队须各有一个市场，否则同一本簿会被当作两边
    try:
        prints = [fingerprint(rows[i], (names[i], names[1 - i]), day, sources) for i in (0, 1)]
    except RuleInvalid:
        return Listing(problem="rule_text_mismatch")
    return Listing(tuple(
        Side(r["ticker"], team, _text(r, "status"), utc_ns(r["open_time"]), utc_ns(r["close_time"]), r["exchange_index"], p) for r, team, p in zip(rows, teams, prints)
    ))


def _level(row: dict, side: str) -> tuple[int, int] | None:
    """数量为零即该侧没有挂单，此时价格只是 0 或 1 的占位。"""
    size, price = fixed(row[f"yes_{side}_size_fp"], 2), fixed(row[f"yes_{side}_dollars"], 4)
    if size < 0 or not 0 <= price <= 10_000:
        raise ValueError("报价不合法")
    return (price, size) if size and 0 < price < 10_000 else None
