"""单场胜负合约的规则模板与审批登记。

去掉球队名与日期后剩下的文字就是规则含义；任何未知改动都产生新指纹，新指纹默认不得使用。
仓库不收录规则原文，只登记摘要。批准权在 PM。
"""

from dataclasses import dataclass
from datetime import date
from typing import Literal

from kqr.core.canonical import digest

HOUR_NS = 3600 * 10**9


class RuleInvalid(ValueError):
    """规则文本缺失，或与球队、日期对不上。"""


@dataclass(frozen=True)
class GameRule:
    mapping_id: str
    overtime: Literal["included"]  # 条款写明未另行指定时含加时
    void_after_ns: int  # 在原定开赛后此时长之内开赛即等赛果，否则按公允价结算。恰好等于时条款仍等赛果，入样则一律拒绝
    void_payout: Literal["exchange_fair_price"]  # 由交易所裁量，事先未知，两队之和也没有承诺为一
    settlement_source: str


@dataclass(frozen=True)
class Approval:
    environment: str
    fingerprint: str
    terms_sha256: str  # 复核时所读条款文件的摘要
    rule: GameRule
    status: Literal["proposed", "mapped", "blocked"]
    basis: str


FULL_GAME_48H = GameRule("nba-game-winner-48h/1", "included", 48 * HOUR_NS, "exchange_fair_price", "the Governing League")
TERMS = "08892a067fd12f4424817c3bd4d47cb9492e40cb69a9d8b5e08662ea49adc446"  # 2027-01-01 所取
BASIS = "证据与各版差异见 docs/nba.md 第 2 节。2026 年秋季起的现行文本；条款写明含加时、48 小时与公允价。早先两版制度（无补充条款；两年内补赛、取消各半）不在其内，查询时为 needs_mapping。"
APPROVALS: tuple[Approval, ...] = (
    Approval("prod", "257cafcdc2e3c41729dc3a10948bc8f0bff3ebf4ea1121fc977131f278b7f795", TERMS, FULL_GAME_48H, "proposed", BASIS),
    Approval("prod", "749d7b84bcc298fdad1af2a9de296a248b2e0aff571bf1b13257d18e51f370fd", TERMS, FULL_GAME_48H, "proposed", BASIS),
)


def template(market: dict, clubs: tuple[str, str], day: date) -> list[str]:
    """去掉球队名与日期后的规则主文、补充文与提前关闭文。clubs 为规则文本所用的两队名称，第一个是本市场的球队；day 为事件代码里的比赛日。"""
    texts = [market.get(k) for k in ("rules_primary", "rules_secondary", "early_close_condition")]
    if not texts[0] or not all(t is None or isinstance(t, str) for t in texts):
        raise RuleInvalid("缺少规则文本")
    own, other = clubs
    when = f"{day:%b} {day.day}, {day.year}"
    # 只有主语是本队、对阵恰为两队、日期与事件代码一致，YES 才等于“本队赢下这一场”
    if not texts[0].startswith(f"If {own} wins the ") or own == other or not any(f" the {a} vs {b} " in texts[0] for a, b in ((own, other), (other, own))) or when not in texts[0]:
        raise RuleInvalid("规则文本与球队或日期不符")
    out = []
    for text in texts:
        text = (text or "").replace(when, "{day}")
        for club in sorted(clubs, key=len, reverse=True):
            text = text.replace(club, "{club}")
        out.append(text)
    return out


def fingerprint(market: dict, clubs: tuple[str, str], day: date, sources: tuple[str, ...]) -> str:
    shape = {k: market.get(k) for k in ("market_type", "strike_type", "notional_value_dollars", "settlement_bounds_type")}
    return digest({"text": template(market, clubs, day), "sources": list(sources), **shape})


def approved(approvals: tuple[Approval, ...], environment: str, found: str, terms_sha256: str | None) -> GameRule | None:
    hits = [a for a in approvals if (a.environment, a.fingerprint, a.terms_sha256) == (environment, found, terms_sha256)]
    return hits[0].rule if len(hits) == 1 and hits[0].status == "mapped" else None
