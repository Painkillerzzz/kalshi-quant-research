"""同一时刻的全场快照：由免密钥留存生成，写成一个 JSON 文件，供组合构建反复使用。

目录页只有最优一档，所以快照只支持组合构建与风险情景，不支持成交与净收益推断。
"""

import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, fields
from fractions import Fraction
from pathlib import Path

from kqr.catalog.fees import CURRENT, FeeSchedule, FeeTable
from kqr.core.canonical import digest
from kqr.core.visibility import Answer
from kqr.ingest.segments import SegmentReader
from kqr.nba.combine import Candidate, Leg
from kqr.nba.fixtures import RECORD_KINDS, EntryPolicy, Game, NbaCatalog
from kqr.nba.forecasts import BASELINES, ForecastTable, GameForecast, WinProbability, market_mid, rating
from kqr.nba.rules import APPROVALS, Approval, GameRule
from kqr.nba.strategy import Execution, FeeSource, legs

SCHEMA = "nba-slate/2"  # 第 1 版把首次可用的证明混在原始引用里，分不清，不再接受
FORECAST_KEYS = {x.name for x in fields(GameForecast)} | {"exploratory"}


def records(root: Path) -> list[dict]:
    """某一留存目录已封存的全部记录。"""
    return list(SegmentReader(root).records())


def build(rows: Iterable[dict], environment: str, at_ns: int, *, execution: Execution, table: ForecastTable | None = None, approvals: tuple[Approval, ...] = APPROVALS,
          schedule: FeeSchedule = CURRENT, policy: EntryPolicy = EntryPolicy()) -> dict:
    rows = [r for r in rows if r["kind"] in RECORD_KINDS]  # 费表自行再挑公开费率页
    catalog, fees, games = NbaCatalog(rows, environment, approvals), FeeTable(rows, schedule), []
    for event in catalog.events(at_ns):
        entry = catalog.entry(event, at_ns, policy)
        if entry.reason:
            games.append({"event_ticker": event, "reason": entry.reason, "evidence_ids": list(entry.evidence_ids), "fixture_versions": [asdict(v) for v in entry.fixture_versions]})
            continue
        g = entry.game
        quotes = {t: catalog.quote(g.ticker_of(t), at_ns, max_age_ns=policy.max_listing_age_ns) for t in g.teams}
        fee = FeeSource(fees, environment, execution).as_of((environment, "fee", event), at_ns, max_age_ns=None)
        away, home = quotes[g.away_team_id], quotes[g.home_team_id]
        made = {"rating": rating(catalog, g, at_ns), "market_mid": market_mid(g, away.value, home.value, at_ns, (away.evidence_id, home.evidence_id)) if away.ok and home.ok else None}
        if table is not None:
            made["external"] = table.forecast(g, at_ns, max_age_ns=execution.max_forecast_age_ns).value
        tops = {t: Answer(_Top(a.value), evidence_id=a.evidence_id) if a.ok else a for t, a in quotes.items()}
        games.append({
            "event_ticker": event, "reason": None, "game": asdict(g), "taker_rate": str(fee.value) if fee.ok else None,
            "forecasts": {k: _forecast(f) for k, f in sorted(made.items()) if f is not None},
            "legs": {t: [asdict(x) for x in row] for t, row in legs(g, tops).items()},
            "fixture_versions": [asdict(v) for v in entry.fixture_versions],
        } | ({} if table is None else {"external_rows": table.trace(g, at_ns, max_age_ns=execution.max_forecast_age_ns)}))  # fmt: skip
    body = {"schema": SCHEMA, "environment": environment, "at_ns": at_ns, "depth": "top_of_book", "games": games, "rejected_pages": len(catalog.rejected) + len(fees.rejected)}
    body = json.loads(json.dumps(body))  # 摘要按写出后的样子算，元组与列表写出后相同
    return body | {"sha256": digest(body)}


class _Top:
    """把最优一档当作只有一层的盘口。"""

    def __init__(self, q):
        self.bids, self.asks = (q.bid,) if q.bid else (), (q.ask,) if q.ask else ()


def _forecast(f: GameForecast) -> dict:
    return {**vars(f), "teams": {t: [str(p.low), str(p.mid), str(p.high)] for t, p in f.teams.items()}, "p_void": str(f.p_void), "evidence_ids": list(f.evidence_ids), "available_refs": list(f.available_refs), "exploratory": f.exploratory}


def _missing(row: Mapping, source: str) -> str:
    reason = row.get("external_rows", {}).get("reason") if source == "external" else None
    return f"forecast_{reason or 'missing'}"


def external_rows(slate: Mapping) -> dict | None:
    """可入样各场的外部概率：原始行、没有证明而排除的行、实际选用的行与冲突场数。没有用概率表时为空。"""
    found = [r["external_rows"] for r in slate["games"] if "external_rows" in r]
    if not found:
        return None
    good = [x for x in found if x["reason"] is None]
    return {
        "games": len(found), "rows": sum(x["rows"] for x in found), "rows_without_proof": sum(x["rows_without_proof"] for x in found), "rows_left_out": sum(len(x["left_out"]) for x in found),
        "games_both_teams_used": sum(len({u[0] for u in x["used"]}) == 2 for x in good), "games_one_team_used": sum(len({u[0] for u in x["used"]}) == 1 for x in good), "games_in_conflict": sum(x["reason"] == "conflict" for x in found),
    }  # fmt: skip


def uses_table(slate: Mapping) -> bool:
    """快照里有没有出自外部概率表的内容，只留下引用或拒绝原因的也算。"""
    return any("external_rows" in r or "external" in r.get("forecasts", {}) for r in slate["games"])


def candidates(slate: Mapping, source: str) -> tuple[list[Candidate], dict[str, str]]:
    """还原某一概率来源的候选。内容与摘要不符即拒绝。没有该来源概率的场次列入不可用，不以别的来源代替。"""
    if slate.get("schema") != SCHEMA or digest({k: v for k, v in slate.items() if k != "sha256"}) != slate.get("sha256"):
        raise ValueError("快照格式不符或内容已改动")
    found, excluded = [], {}
    for row in slate["games"]:
        event = row["event_ticker"]
        f = row.get("forecasts", {}).get(source)
        if reason := row["reason"] or (None if row["taker_rate"] else "fee_unknown") or (None if f else _missing(row, source)):
            excluded[event] = reason
            continue
        g = row["game"]
        game = Game(**g | {"rule": GameRule(**g["rule"]), "evidence_ids": tuple(g["evidence_ids"])})
        if set(f) != FORECAST_KEYS or type(f["exploratory"]) is not bool or any(type(f[k]) is not list for k in ("evidence_ids", "available_refs")):
            raise ValueError(f"{event} 的概率字段不齐或多余")  # 缺字段不当作已证实
        teams = {t: WinProbability(*map(Fraction, p)) for t, p in f["teams"].items()}
        made = GameForecast(**{k: v for k, v in f.items() if k != "exploratory"} | {"teams": teams, "p_void": Fraction(f["p_void"]), "evidence_ids": tuple(f["evidence_ids"]), "available_refs": tuple(f["available_refs"])})
        if made.exploratory != f["exploratory"]:
            raise ValueError(f"{event} 的探索标记与首次可用的证明不符")
        if (made.available_at_ns is None) != (source in BASELINES) or source in BASELINES and (made.model_id, made.model_version) != BASELINES[source]:
            raise ValueError(f"{event} 的概率与来源 {source} 不符")
        sides = {t: tuple(Leg(x["ticker"], x["outcome_side"], tuple(map(tuple, x["levels"])), x["reason"]) for x in legs_) for t, legs_ in row["legs"].items()}
        found.append(Candidate(game, made, sides, Fraction(row["taker_rate"])))
    return found, excluded
