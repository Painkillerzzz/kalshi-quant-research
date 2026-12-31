"""规则模板的人工审批登记。只有 mapped 的模板才供策略使用；新指纹默认 needs_mapping。

审批以 (环境, 系列, 指纹) 为单位，各系列单独审批。指纹由本机对公开规则文本计算得出，仓库不收录原文。
"""

from dataclasses import dataclass
from typing import Literal

from kqr.catalog.types import AverageRule, DailyHighRule

BRTI_15M = AverageRule("btc15m-brti-60s/1", "B1", "BRTI", 60, 2, "unverified", "unverified", "no", "CF Benchmarks")
HIGH_NYC = DailyHighRule("high-nyc-twc/1", "W3", "CLINYC", "KNYC", -5 * 3600, "degF", "assumed_local_standard", "inferred", "The Weather Company")
HIGH_MDW = DailyHighRule("high-mdw-twc/1", "W3", "CLIMDW", "KMDW", -6 * 3600, "degF", "assumed_local_standard", "inferred", "The Weather Company")


@dataclass(frozen=True)
class Approval:
    environment: str
    series_ticker: str
    template_fingerprint: str
    rule: AverageRule | DailyHighRule
    status: Literal["proposed", "mapped", "blocked"]
    basis: str  # 审批依据；proposed 时为待核对内容


def _proposed(series: str, rule, basis: str, *fingerprints: str) -> list[Approval]:
    return [Approval("prod", series, f, rule, "proposed", basis) for f in fingerprints]


APPROVALS: tuple[Approval, ...] = (
    # fmt: off
    *_proposed("KXBTC15M", BRTI_15M, "收盘前 60 秒均值不低于开盘前 60 秒均值；现行文本",
               "bac3b0edaf2934585678fbae0a5c461a3654a48f33d92d72015997d5b9c5adce"),
    *_proposed("KXHIGHNY", HIGH_NYC, "2026-09-03 市场日起的现行文本，依次为 between、greater、less",
               "80a6c81946b88fc43d2b7579cad907174aa93aafc6d9d3ede61021bb3917270e",
               "6cd97d2b8c68cb3e41a25e1504bb0a342b3c3a81c2481eba8c2b0919817ec433",
               "26f27a9d4d734c47748d1068fe1477066b8e7a58d476eb3a4642cab9151d7756"),
    *_proposed("KXHIGHCHI", HIGH_MDW, "2026-09-03 市场日起的现行文本，依次为 between、greater、less",
               "c7692ef5c9a68d3b23091ae545db63c0c3ad1d501b265c615f8b4fffcc624de4",
               "010f0ccd188f3104c663c67caff56bf65605a1fa16bd22295cfa8fcc1299d56d",
               "5c5e96982a567d8652808d68d21764f458f31f94752e9cbad1692b0107082695"),
    # fmt: on
)
