"""风控限额：缺任何一项授权或限额时额度为零；全部数值为合成。"""

import dataclasses

import pytest

from kqr.ledger.types import Intent, MarketRef
from kqr.oms.ports import Scopes
from kqr.oms.risk import LIMITS, Exposure, RiskConfig, evaluate

HOUR = 3600 * 10**9
FULL = {
    "accounts": ["SYN-ACCOUNT"],
    "environments": ["synthetic"],
    "allow_resting": True,
    "risk_day_timezone": "America/New_York",
    "limits": {**{k: 100_000_000 for k in LIMITS}, "inflight_orders": 10},
}
MARKET = MarketRef("SYN-A", "SYN-E", "SYN", 0, 100, "binary_1usd")
INTENT = Intent(
    environment="synthetic", intent_id="i1", strategy_id="s", market=MARKET, outcome_side="yes", limit_yes_e4=5000,
    count_e2=1000, tif="ioc", decided_at_ns=0, valid_until_ns=HOUR, signal_evidence=("e",), expected_edge_e6=None,
)
SCOPES = Scopes(event="SYN-E", station_day="SYN-S:2030-01-01", underlying=None)
FLAT = Exposure(0, 0, 0, 0, 0, 0, 0, 0, 0)


def cost(count_e2):
    return count_e2 * 5000


def config(**patch):
    return RiskConfig.load({**FULL, **patch})


def limits(**patch):
    return config(limits={**FULL["limits"], **patch})


def run(cfg, intent=INTENT, exposure=FLAT, scopes=SCOPES, quote=cost, now=0, allow_reduce=False, account="SYN-ACCOUNT"):
    return evaluate(cfg, account, intent, allow_reduce, exposure, scopes, quote, now)


def test_full_config_approves_whole_order():
    d = run(config())
    assert (d.outcome, d.count_e2, d.amount_e6, d.reasons) == ("approve", 1000, 5_000_000, ())


@pytest.mark.parametrize("name", LIMITS)
def test_missing_any_limit_means_zero_capacity(name):
    cfg = config(limits={k: v for k, v in FULL["limits"].items() if k != name})
    d = run(cfg)
    assert d.outcome == "reject" and d.reasons == (f"limit_missing:{name}",)


@pytest.mark.parametrize("name", LIMITS)
def test_zero_limit_blocks(name):
    d = run(limits(**{name: 0}), scopes=dataclasses.replace(SCOPES, underlying="SYN-U"))
    assert d.outcome == "reject" and f"limit:{name}" in d.reasons


@pytest.mark.parametrize("bad", [None, True, -1, "5", 1.5])
def test_malformed_limit_is_an_error_not_a_default(bad):
    with pytest.raises(ValueError):
        limits(order_e6=bad)


def test_unknown_limit_name_is_an_error():
    with pytest.raises(ValueError):
        limits(ordr_e6=5)


def test_empty_config_rejects_everything():
    d = run(RiskConfig.load({}))
    assert d.outcome == "reject" and {"account_not_allowed", "environment_not_authorized"} <= set(d.reasons)


@pytest.mark.parametrize("env", ["prod", "demo"])
def test_live_environments_cannot_be_authorized(env):
    with pytest.raises(ValueError):
        config(environments=[env])


@pytest.mark.parametrize("patch,reason", [
    ({"environment": "paper"}, "environment_not_authorized"),
    ({"subaccount": 1}, "subaccount_unsupported"),
    ({"valid_until_ns": 0}, "intent_expired"),
])
def test_invalid_intent_is_rejected(patch, reason):
    assert run(config(), dataclasses.replace(INTENT, **patch)).reasons == (reason,)


def test_account_must_be_listed():
    assert run(config(), account="OTHER").reasons == ("account_not_allowed",)


def test_resting_orders_need_explicit_permission():
    gtc = dataclasses.replace(INTENT, tif="gtc")
    assert run(config(allow_resting=False), gtc).reasons == ("resting_not_allowed",)
    assert run(config(), gtc).outcome == "approve"


def test_market_without_scope_or_group_is_rejected():
    assert run(config(), scopes=None).reasons == ("scope_unknown",)
    assert run(config(), scopes=dataclasses.replace(SCOPES, station_day=None)).reasons == ("scope_ungrouped",)
    assert run(config(), scopes=dataclasses.replace(SCOPES, event="OTHER")).reasons == ("scope_mismatch",)


@pytest.mark.parametrize("name", ["market_e6", "event_e6", "station_day_e6", "account_e6", "inflight_e6"])
def test_existing_exposure_counts_against_limit(name):
    used = dataclasses.replace(FLAT, **{name: 96_000_000})
    d = run(config(), exposure=used)
    assert d.outcome == "reject" and d.reasons == (f"limit:{name}",)
    assert run(config(), exposure=dataclasses.replace(FLAT, **{name: 95_000_000})).outcome == "approve"


def test_underlying_limit_applies_when_grouped():
    scopes = dataclasses.replace(SCOPES, station_day=None, underlying="SYN-U")
    d = run(config(), exposure=dataclasses.replace(FLAT, underlying_e6=96_000_000), scopes=scopes)
    assert d.reasons == ("limit:underlying_e6",)


def test_order_count_limit():
    assert run(config(), exposure=dataclasses.replace(FLAT, inflight_orders=9)).outcome == "approve"
    assert run(config(), exposure=dataclasses.replace(FLAT, inflight_orders=10)).reasons == ("limit:inflight_orders",)


def test_reduce_to_largest_step_that_fits():
    d = run(limits(order_e6=3_700_000), allow_reduce=True)
    assert (d.outcome, d.count_e2, d.amount_e6, d.reasons) == ("reduce", 700, 3_500_000, ("limit:order_e6",))


def test_reduce_to_nothing_is_reject():
    d = run(limits(order_e6=499_999), allow_reduce=True)
    assert (d.outcome, d.count_e2, d.amount_e6) == ("reject", 0, 0)


def test_fill_or_kill_is_never_reduced():
    d = run(limits(order_e6=3_700_000), dataclasses.replace(INTENT, tif="fok"), allow_reduce=True)
    assert d.outcome == "reject"


@pytest.mark.parametrize("name,field", [("daily_loss_e6", "day_loss_e6"), ("drawdown_e6", "drawdown_e6")])
def test_loss_limits(name, field):
    assert run(config(), exposure=dataclasses.replace(FLAT, **{field: 100_000_000})).reasons == (f"limit:{name}",)
    assert run(config(), exposure=dataclasses.replace(FLAT, **{field: 99_999_999})).outcome == "approve"
    assert run(config(), exposure=dataclasses.replace(FLAT, **{field: None})).reasons == ("loss_unknown",)


def test_quote_failure_rejects():
    assert run(config(), quote=lambda c: None).reasons == ("fee_unknown",)


# ---- 配置快照（G6-OMS-01）----


def test_loaded_limits_cannot_be_changed():
    raw = {**FULL, "accounts": list(FULL["accounts"]), "limits": dict(FULL["limits"])}
    cfg = RiskConfig.load(raw)
    before, seal = run(cfg, quote=lambda n: 200_000_000), cfg.digest
    assert before.outcome == "reject"
    for change in (
        lambda: cfg.limits.update(order_e6=10**12), lambda: cfg.limits.__setitem__("order_e6", 10**12), lambda: cfg.limits.pop("order_e6"),
        lambda: setattr(cfg, "limits", {}), lambda: setattr(cfg, "digest", "x"), lambda: cfg.accounts.add("OTHER"),
    ):
        with pytest.raises((TypeError, AttributeError)):
            change()
    raw["limits"].update({k: 10**12 for k in LIMITS})  # 改传入的原始对象不影响快照
    raw["accounts"].append("OTHER")
    assert (run(cfg, quote=lambda n: 200_000_000), cfg.digest) == (before, seal)
    assert run(cfg, account="OTHER").reasons == ("account_not_allowed",)


@pytest.mark.parametrize("patch", [
    {"accounts": ["OTHER"]}, {"environments": ["paper"]}, {"allow_resting": False}, {"risk_day_timezone": "UTC"},
    *({"limits": {**FULL["limits"], name: 1}} for name in LIMITS), {"limits": {}},
])
def test_any_changed_setting_changes_the_digest(patch):
    assert config(**patch).digest != config().digest


def test_digest_always_describes_the_values_in_use():
    cfg = config()
    loose = dataclasses.replace(cfg, limits={**cfg.limits, "order_e6": 1})
    assert loose.digest == limits(order_e6=1).digest != cfg.digest
    with pytest.raises(TypeError):
        loose.limits["order_e6"] = 10**12
    with pytest.raises(ValueError):
        dataclasses.replace(cfg, limits={"order_e6": -1})
    with pytest.raises(ValueError):
        dataclasses.replace(cfg, environments=frozenset({"production"}))
    same = config(accounts=("SYN-ACCOUNT",), limits=dict(reversed(FULL["limits"].items())))  # 只是写法不同
    assert same.digest == cfg.digest
