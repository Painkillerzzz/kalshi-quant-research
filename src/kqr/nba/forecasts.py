"""逐场赛前概率：外部概率表的导入，以及两种只用当时已知内容的基准。

一场只有一份概率：主胜、客胜与异常结算之和为一。另一队由同一行推得，所以两队不会各算一份、重复计票。
概率用十进制文本换成分数，不经过浮点，因此与读入次序无关。
"""

import csv
import io
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

from kqr.core.canonical import FIXED, digest, utc_ns
from kqr.core.visibility import Answer, Fact, FactTable
from kqr.nba.fixtures import Game, NbaCatalog, Quote

COLUMNS = ("fixture_id", "team_id", "p_win", "p_low", "p_high", "p_void", "generated_at", "data_cutoff", "available_at", "available_ref", "model_id", "model_version", "evidence_id")
ONE_E4 = 10_000


def probability(text: str) -> Fraction:
    if not isinstance(text, str) or not FIXED.fullmatch(text) or len(text) > 24 or not 0 <= (p := Fraction(text)) <= 1:
        raise ValueError(f"概率须为 0 到 1 的十进制文本: {text!r}")
    return p


@dataclass(frozen=True)
class WinProbability:
    """p_low 与 p_high 是概率范围，用于保守入选，不声称覆盖率。异常结算已从胜率中扣除。"""

    low: Fraction
    mid: Fraction
    high: Fraction

    def __post_init__(self):
        if not all(isinstance(x, Fraction) for x in (self.low, self.mid, self.high)) or not 0 <= self.low <= self.mid <= self.high <= 1:
            raise ValueError("概率范围不合法")


BASELINES = {"market_mid": ("market_mid", "1"), "rating": ("last_games_rating", "1")}  # 来源名 → 模型。只有这两种由决策时已知内容当场算出，不另记首次可用时刻


@dataclass(frozen=True)
class GameForecast:
    fixture_id: str
    teams: Mapping[str, WinProbability]  # 恰为两队
    p_void: Fraction
    generated_at_ns: int
    data_cutoff_ns: int
    model_id: str
    model_version: str
    evidence_ids: tuple[str, ...]  # 概率本身的原始引用，不证明何时可用
    available_at_ns: int | None = None  # 首次可用的时刻。由决策时已知内容当场算出的基准为空
    available_refs: tuple[str, ...] = ()  # 首次可用的证明，与上面分开保存。外部概率为空即只供探索

    @property
    def exploratory(self) -> bool:
        """首次可用的时刻只是假定，没有证明。由上面两项推出，不另存，免得标记与证据不符。"""
        return self.available_at_ns is not None and not self.available_refs

    def __post_init__(self):
        for refs in (self.evidence_ids, self.available_refs):
            if type(refs) is not tuple or any(type(x) is not str or not x or x != x.strip() for x in refs) or len(set(refs)) != len(refs):
                raise ValueError("引用须为互不相同的非空字符串，前后不带空白")
        if not self.evidence_ids:
            raise ValueError("概率须写明原始引用")
        if set(self.evidence_ids) & set(self.available_refs):
            raise ValueError("概率自身的引用不能当作首次可用的证明")
        if self.available_at_ns is None and self.available_refs:
            raise ValueError("写了首次可用的证明，却没有时刻")
        if not isinstance(self.p_void, Fraction) or self.p_void < 0:
            raise ValueError("异常结算概率须为不小于零的分数")
        if any(t.high + self.p_void > 1 for t in self.teams.values()):
            raise ValueError("胜率上限与异常结算之和超过一")
        if len(self.teams) != 2 or sum(t.mid for t in self.teams.values()) + self.p_void != 1:
            raise ValueError("须恰有两队，且两队胜率与异常结算之和为一")
        if any(type(x) is not int for x in (self.data_cutoff_ns, self.generated_at_ns)) or self.available_at_ns is not None and type(self.available_at_ns) is not int:
            raise ValueError("各时刻须为整数纳秒")
        if self.data_cutoff_ns > self.generated_at_ns:
            raise ValueError("数据截止晚于生成时刻")
        if self.available_at_ns is None and (self.model_id, self.model_version) not in BASELINES.values():
            raise ValueError("外部概率须写明首次可用的时刻")
        if self.available_at_ns is not None and self.available_at_ns < self.generated_at_ns:
            raise ValueError("首次可用早于生成时刻")


def both_sides(team: str, other: str, p: WinProbability, void: Fraction) -> dict[str, WinProbability]:
    rest = 1 - void
    if p.high > rest:
        raise ValueError("胜率上限与异常结算之和超过一")
    return {team: p, other: WinProbability(rest - p.high, rest - p.mid, rest - p.low)}


class ForecastTable:
    """外部概率表。每行从 available_at 起可用，即本系统首次能读到它的时刻；同一场取当时已可用的、生成最晚的一份。

    生成时刻与数据截止都不能证明当时已可见。available_ref 是首次可用的证据，例如收到记录的标识；为空的行没有证据，平时一概不用，
    只有 exploratory=True 才按所写时刻假定可用，答案标为 V3、概率标为探索。表内所写的证据是否属实由提供方负责，这里只核对有无。
    不同模型不混在一张表里。一行读不通即整表拒绝：悄悄少一场会改变机会集合。
    """

    def __init__(self, text: str, *, exploratory: bool = False):
        reader = csv.DictReader(io.StringIO(text))
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"列须依次为 {', '.join(COLUMNS)}")
        rows = list(reader)
        if len({(r["model_id"], r["model_version"]) for r in rows}) != 1:
            raise ValueError("一张表须恰为一个模型的一个版本")
        self.exploratory = exploratory
        self.model, self.sha256, self.unproven = (rows[0]["model_id"], rows[0]["model_version"]), digest(sorted(digest(r) for r in rows)), 0
        self._rows: list[tuple[str, int, str, str, str]] = []  # 表内全部原始行：(场次, 首次可用, 球队, 原始引用, 证明)，含因没有证明而不用的
        groups: dict[tuple[str, int], list[tuple]] = {}
        for n, r in enumerate(rows, 1):
            if None in r or not all(isinstance(r[c], str) and (r[c].strip() or c == "available_ref") for c in COLUMNS):
                raise ValueError(f"第 {n} 行缺项或多列")
            made, cutoff, seen = (utc_ns(r[c]) for c in ("generated_at", "data_cutoff", "available_at"))
            if not cutoff <= made <= seen:
                raise ValueError(f"第 {n} 行须数据截止不晚于生成，生成不晚于首次可用")
            p = WinProbability(*(probability(r[c]) for c in ("p_low", "p_win", "p_high")))
            void = probability(r["p_void"])
            if p.high + void > 1:
                raise ValueError(f"第 {n} 行的胜率上限与异常结算之和超过一")
            proof, ref = r["available_ref"].strip(), r["evidence_id"].strip()
            if proof == ref:
                raise ValueError(f"第 {n} 行以概率自身的引用作首次可用的证明")
            self.unproven += not proof
            self._rows.append((r["fixture_id"], seen, r["team_id"], ref, proof))
            if proof or exploratory:
                # 分数不是可冻结的事实类型，表内存原文
                row = r["team_id"], tuple(r[c] for c in COLUMNS[2:6]), cutoff, ref, proof
                groups.setdefault((r["fixture_id"], made), []).append((seen, row))
        self._facts = FactTable(_versions(groups))

    def forecast(self, game: Game, decision_time_ns: int, *, max_age_ns: int | None) -> Answer:
        found = self._facts.as_of((game.fixture_id,), decision_time_ns, max_age_ns=max_age_ns)
        if not found.ok:
            return found
        made, rows = found.value
        sources, proofs = ({r[i] for r in rows} for i in (3, 4))
        refs = tuple(sorted(sources | proofs - {""}))
        tier = "V3" if "" in proofs else found.tier  # 有一行没有证明，整份即没有证明
        views = []
        for team, (p, low, high, void), *_ in rows:
            if team not in game.teams:
                return Answer(None, "conflict", found.evidence_id, found.available_at_ns, tier, "team_not_in_game", refs)
            other = next(t for t in game.teams if t != team)
            views.append((both_sides(team, other, WinProbability(*map(Fraction, (low, p, high))), Fraction(void)), Fraction(void)))
        if any(v != views[0] for v in views[1:]):
            return Answer(None, "conflict", found.evidence_id, found.available_at_ns, tier, "teams_disagree", refs)
        value = GameForecast(game.fixture_id, *views[0], made, max(r[2] for r in rows), *self.model, tuple(sorted(sources)), found.available_at_ns, () if "" in proofs else tuple(sorted(proofs)))
        return Answer(value, None, found.evidence_id, found.available_at_ns, tier, age_from_ns=found.age_from_ns)

    def trace(self, game: Game, decision_time_ns: int, *, max_age_ns: int | None) -> dict:
        """这一场到决策时刻为止的原始行、因没有证明而不用的行，以及实际选用的版本。只有一队的行被选用时，另一队由它推得，不算另有验证。"""
        rows = [r for r in self._rows if r[0] == game.fixture_id and r[1] <= decision_time_ns]
        found, answer = self._facts.as_of((game.fixture_id,), decision_time_ns, max_age_ns=max_age_ns), self.forecast(game, decision_time_ns, max_age_ns=max_age_ns)
        made, used = found.value if found.ok else (None, ())
        return {
            "rows": len(rows), "rows_without_proof": sum(not r[4] for r in rows), "left_out": [] if self.exploratory else sorted([r[2], r[3]] for r in rows if not r[4]),
            "used": sorted([r[0], r[3], r[4]] for r in used), "generated_at_ns": made, "available_at_ns": found.available_at_ns if found.ok else None, "reason": answer.reason, "detail": answer.detail if answer.reason else None,
        }  # fmt: skip


def _versions(groups: dict[tuple[str, int], list[tuple]]) -> Iterable[Fact]:
    """同一场同一生成时刻的各行按首次可用的先后累积：每次有新行可用便是一版，各队只留当时最近可用的。迟到的修订因此不改写此前的答案。"""
    for (fixture, made), rows in groups.items():
        latest: dict[str, tuple[int, set]] = {}
        for seen in sorted({s for s, _ in rows}):
            for row in (r for s, r in rows if s == seen):
                if row[0] not in latest or latest[row[0]][0] != seen:
                    latest[row[0]] = seen, set()
                latest[row[0]][1].add(row)
            state = tuple(sorted(r for _, kept in latest.values() for r in kept))
            refs = sorted({e for r in state for e in r[3:] if e})
            yield Fact((fixture,), (made, seen), (made, state), refs[0] if len(refs) == 1 else f"forecast:{digest(refs)}", seen, "V2", made)


def home_top(away: Quote, home: Quote) -> tuple[int | None, int | None]:
    """主队获胜的最优买价与卖价，e4。同一支付有两个市场报价，取两处较优者；没有挂单的一侧为空。"""
    bids = [q for q in (home.bid and home.bid[0], away.ask and ONE_E4 - away.ask[0]) if q]
    asks = [q for q in (home.ask and home.ask[0], away.bid and ONE_E4 - away.bid[0]) if q]
    return max(bids, default=None), min(asks, default=None)


def market_mid(game: Game, away: Quote, home: Quote, decision_time_ns: int, evidence_ids: tuple[str, ...]) -> GameForecast | None:
    """市场基准，取最优买卖价的中点；缺一侧或交叉即不给出。上下界就是买卖价。"""
    top = home_top(away, home)
    if None in top or top[0] > top[1]:
        return None
    bid, ask = (Fraction(x, ONE_E4) for x in top)
    teams = both_sides(game.home_team_id, game.away_team_id, WinProbability(bid, (bid + ask) / 2, ask), Fraction(0))
    return GameForecast(game.fixture_id, teams, Fraction(0), decision_time_ns, decision_time_ns, *BASELINES["market_mid"], tuple(dict.fromkeys(evidence_ids)))  # 两个报价常出自同一页


@dataclass(frozen=True)
class RatingParams:
    """未经拟合的占位取值，只供对照链路。正式使用前须只用训练段拟合并冻结。"""

    home_points: float = 2.0
    scale_points: float = 7.0  # 逻辑曲线的尺度
    shrink_games: int = 5  # 向零收缩的等效场数
    min_games: int = 3
    band_z: float = 1.0


def rating(catalog: NbaCatalog, game: Game, decision_time_ns: int, params: RatingParams = RatingParams()) -> GameForecast | None:
    """按两队当时已知的历史净胜分评级。场数不足即不给出，不以一半代替。"""
    means, spread, evidence, cutoff = {}, 0.0, [], 0
    for team in game.teams:
        rows = [(at, a) for at, a in catalog.facts.each_as_of((catalog.environment, "past", team), decision_time_ns, until=decision_time_ns) if a.ok]
        if len(rows) < params.min_games:
            return None
        margins = [a.value.points - a.value.opponent_points for _, a in rows]
        n, mean = len(margins), math.fsum(margins) / len(margins)
        means[team] = mean * n / (n + params.shrink_games)
        spread += math.fsum((m - mean) ** 2 for m in margins) / (n - 1) / n
        evidence += [a.evidence_id for _, a in rows]
        cutoff = max(cutoff, *(a.available_at_ns for _, a in rows))
    edge, band = means[game.home_team_id] - means[game.away_team_id] + params.home_points, params.band_z * math.sqrt(spread)
    low, mid, high = (probability(f"{1 / (1 + math.exp(-x / params.scale_points)):.6f}") for x in (edge - band, edge, edge + band))
    teams = both_sides(game.home_team_id, game.away_team_id, WinProbability(low, mid, high), Fraction(0))
    return GameForecast(game.fixture_id, teams, Fraction(0), decision_time_ns, cutoff, *BASELINES["rating"], tuple(sorted(set(evidence))))
