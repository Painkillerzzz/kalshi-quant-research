"""类型须能原样进入可见性查询：深层冻结之后仍等于原对象。"""

from kqr.catalog.types import ROUNDING_RULE, AverageRule, Contract, ContractDefinition, DailyHighRule, FeeVersion, PriceRange
from kqr.core.visibility import Fact, FactTable
from kqr.external.types import ForecastRun, ForecastValue, StationObservation


def test_every_value_type_survives_the_query_unchanged():
    d = ContractDefinition("0" * 64, "synthetic", "S-1", "S-E", "S", 2, "binary", None, "pending", None, None, "USD", 0, 9, True, 99, 1,
                           (PriceRange(0, 10000, 100),), 1, "f", "1" * 64, "https://example.invalid/t.pdf", "2" * 64)  # fmt: skip
    values = [
        Contract(d, "greater_or_equal", "binary_1usd", AverageRule("m", "B1", "IDX", 60, 2, "unverified", "unverified", "no", "Agency"), None),
        Contract(d, "less", "binary_1usd", DailyHighRule("h", "W3", "CLITST", "KTST", -18000, "degF", "assumed_local_standard", "inferred", "Agency"), "2030-01-01"),
        FeeVersion("id", "series", "S", "quadratic", "1", "0.07", "0.0175", "0", 0, None, ROUNDING_RULE, None, "https://example.invalid/fees", "scenario", "synthetic"),
        ForecastRun("KTST", "synthetic_nwp", "m", "2030010106", 0, "3" * 64, ("40.75", "286"), (ForecastValue(1, "280.1", "K"),)),
        StationObservation("KTST", 5, None, "4" * 64),
    ]
    for v in values:
        table = FactTable([Fact(("synthetic", "x"), (0,), v, "r", 1, "V1", 0)])
        assert table.as_of(("synthetic", "x"), 1, max_age_ns=None).value == v
