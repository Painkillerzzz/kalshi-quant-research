"""规则模板的人工审批登记。只有 mapped 的模板才供策略使用；新指纹默认 needs_mapping。

审批以 (环境, 系列, 指纹, 条款摘要) 为单位，各系列单独审批；规则文本不变而条款文件变了，也须重新复核。指纹由本机对公开规则文本计算得出，仓库不收录原文。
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
    terms_sha256: str  # 复核时所读条款文件的摘要
    rule: AverageRule | DailyHighRule
    status: Literal["proposed", "mapped", "blocked"]
    basis: str  # 审批依据；proposed 时为待核对内容


CRYPTO_TERMS = "fde90b9c0825df277b0b2b2be6239af221eafd01a624c1b2d3a9eaff2d6fe75c"  # 2026-12-31 所取
TEMPERATURE_TERMS = "7d0bc031326bf6adcf0e5b50757a9f56c4e30bf21d84e331906869d39411c5a7"


def _proposed(series: str, terms: str, rule, basis: str, *fingerprints: str) -> list[Approval]:
    return [Approval("prod", series, f, terms, rule, "proposed", basis) for f in fingerprints]


APPROVALS: tuple[Approval, ...] = (
    # fmt: off
    *_proposed("KXBTC15M", CRYPTO_TERMS, BRTI_15M, "依次为：目标价写作开盘前 60 秒均值；目标价直接写作数字，约千分之一的合约。证据见 research/rule-mapping-evidence.md",
               "bac3b0edaf2934585678fbae0a5c461a3654a48f33d92d72015997d5b9c5adce",
               "9b958a23d1afb9765c67c0bc418924065887406f7d690e013647c75887e86817"),
    *_proposed("KXHIGHNY", TEMPERATURE_TERMS, HIGH_NYC, "2026-09-03 市场日起的现行文本，依次为 between、greater、less",
               "80a6c81946b88fc43d2b7579cad907174aa93aafc6d9d3ede61021bb3917270e",
               "6cd97d2b8c68cb3e41a25e1504bb0a342b3c3a81c2481eba8c2b0919817ec433",
               "26f27a9d4d734c47748d1068fe1477066b8e7a58d476eb3a4642cab9151d7756"),
    *_proposed("KXHIGHCHI", TEMPERATURE_TERMS, HIGH_MDW, "2026-09-03 市场日起的现行文本，依次为 between、greater、less",
               "c7692ef5c9a68d3b23091ae545db63c0c3ad1d501b265c615f8b4fffcc624de4",
               "010f0ccd188f3104c663c67caff56bf65605a1fa16bd22295cfa8fcc1299d56d",
               "5c5e96982a567d8652808d68d21764f458f31f94752e9cbad1692b0107082695"),
    # fmt: on
)
