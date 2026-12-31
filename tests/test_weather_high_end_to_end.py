"""原始记录经真实的天气查询与结算标签表，直到概率。数据全部合成。

检验的是接线与时点：任一决策的输入只取决于当时已收到的记录，决策之后再追加什么都不改变它。
"""

import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest
from test_grib import NO_MAP, build, s1, s4, simple
from test_weather_facts import Tape
from test_weather_high_facts import contract

from kqr.catalog.settlements import SettlementTable
from kqr.core.canonical import sha256
from kqr.core.visibility import Answer
from kqr.external import gfs
from kqr.external.facts import WeatherFacts
from kqr.models import interface as api
from kqr.models.weather_high import adapter, facts
from kqr.models.weather_high import model as mdl
from kqr.models.weather_high.day import STATIONS, climate_day

NY, H, S, LAST = STATIONS["KNYC"], 3600 * 10**9, 10**9, date(2030, 1, 15)
FIELDS, HOURS = [("TMP", "2 m above ground")], list(range(31))
SPOT = {"KNYC": (Decimal("44.9"), Decimal("-89"))}  # 合成网格每 45° 一点，只需落在某一格点附近
GFS = facts.Product("noaa_gfs", "gfs_0p25", "syn", 0, None, ("45", "270"), H, 30 * H)
SLOTS = (-1, 9)
DAYS = [LAST - timedelta(days=i) for i in range(8, -1, -1)]
FIT = {"kind": "rolling", "window_days": "30", "shrink": "5", "prior_sd_f": "6", "min_samples": "5", "regimes": "W3", "confidence": "0.9"}


def iso(t):
    return datetime.fromtimestamp(t // S, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def final(day):
    return 41 + day.day % 3


def terms(day):
    out = []
    for name, kind, floor, cap in (("LOW", "less", None, "42"), ("HIGH", "greater", "41", None)):
        c = contract(f"{name}-{day.day}", kind, floor, cap)
        out.append(replace(c, market_day=day.isoformat(), definition=replace(c.definition, event_ticker=f"E-{day}")))
    return facts.event([Answer(c, None, f"def-{c.definition.ticker}", climate_day(NY, day)[0] - 24 * H, "V1") for c in out])


class World(Tape):
    def forecast(self, init, received, x, hours=HOURS):
        """全场同为 (2500.125 + x) / 10 开。"""
        when = datetime.fromtimestamp(init // S, UTC)
        run = when.strftime("%Y%m%d%H")
        bodies = {h: build(simple([x] * 40), product=s4(h), head=s1((when.year, when.month, when.day, when.hour, 0, 0)), bits=NO_MAP) for h in hours}
        size = len(bodies[0])
        index = {h: "".join(f"{i + 1}:{i * size}:d={run}:{v}:{'anl' if h == 0 else f'{h} hour fcst'}:\n" for i, v in enumerate(("TMP:2 m above ground", "END:x"))) for h in hours}
        p = gfs.plan("synthetic", run, hours, FIELDS, index)
        self.plan(p)
        for h, body in bodies.items():
            self.object(p, f"f{h:03}", body, received)

    def settle(self, day, received, value):
        rows = [
            {"ticker": m.ticker, "event_ticker": f"E-{day}", "status": "finalized", "updated_time": iso(received), "strike_type": m.strike_type, "result": r,
             "settlement_value_dollars": {"yes": "1.0000", "no": "0.0000"}[r], "expiration_value": str(value), "settlement_ts": iso(received - 60 * S)}
            for m in terms(day).markets
            for r in ["yes" if (value < 42) == (m.strike_type == "less") else "no"]
        ]  # fmt: skip
        raw = json.dumps({"markets": rows, "cursor": ""})
        self.add(kind="rest_page", path="/markets", params={}, received_at_ns=received, raw=raw, raw_sha256=sha256(raw))

    def day(self, day):
        start, end = climate_day(NY, day)
        self.forecast(start - 5 * H, start - 2 * H, 290 + day.day)
        for t in range(start + H // 2, end, H):
            self.observe(t + H // 10, iso(t), 4.4, "KNYC")
        self.settle(day, end + 10 * H, final(day))


@pytest.fixture(scope="module")
def world():
    w = World()
    for d in DAYS:
        w.day(d)
    return w


def queries(rows, blobs):
    return WeatherFacts(rows, blobs.__getitem__, SPOT, horizon=gfs.horizon(HOURS, FIELDS)), SettlementTable(rows)


def until(rows, t):
    return [r for r in rows if r.get("received_at_ns", 0) <= t]


def ask(weather, day, slot):
    e, d = terms(day), climate_day(NY, day)[0] + slot * H
    f = facts.features(weather, "synthetic", NY, day, e.regime, d, GFS)
    return f, adapter.request("synthetic", e.series_ticker, e.event_ticker, e.markets, NY, day, e.regime, GFS.key, f, d)


def fitted(rows, blobs, slot, fit):
    """只用 fit 时刻所知的标签与观测训练。"""
    weather, settled = queries(rows, blobs)
    examples = []
    for day in DAYS[:-1]:
        start, end = climate_day(NY, day)
        e, (f, req) = terms(day), ask(weather, day, slot)
        out = facts.label(e, [settled.known_at("synthetic", m.ticker, fit) for m in e.markets])
        if isinstance(out, mdl.Absent):
            continue
        seen = [facts.Obs(t, a.value.temperature_c, a.available_at_ns, a.tier, a.evidence_id) for t, a in weather.observations_as_of("synthetic", "KNYC", start, end, fit)]
        examples.append(api.TrainingExample(req, out.markets, adapter.group_id(NY, day), adapter.targets(NY, f, seen, out.day)))
    return adapter.Trainer(NY, "W3", GFS.key).fit(examples, fit_time_ns=fit, params=FIT, seed=0)


@pytest.mark.parametrize("slot", SLOTS)
def test_records_become_a_checked_prediction(world, slot):
    f, req = ask(queries(world.rows, world.blobs)[0], LAST, slot)
    kelvin = (Decimal("2500.125") + 290 + LAST.day) / 10
    assert f.rest_f == pytest.approx(float((kelvin - Decimal("273.15")) * 9 / 5 + 32)) and f.floor == (None if slot < 0 else 40)
    m = fitted(world.rows, world.blobs, slot, req.decision_time_ns)
    out = m.predict(req)
    out.check(req)
    assert isinstance(out, api.Prediction) and not m.card.exploratory
    # 前一日的标签在次日 15 时才公布，此时尚不可知
    assert m.card.training_samples == 2 * (len(DAYS) - 2)
    assert sum(out.p_yes(t) for t in req.tickers) + next(s.probability for s in out.states if s.name == "between_buckets") + out.p_abnormal == pytest.approx(1)


@pytest.mark.parametrize("slot", SLOTS)
def test_nothing_received_later_changes_an_earlier_answer(world, slot):
    d = climate_day(NY, LAST)[0] + slot * H
    w = World()
    w.rows, w.blobs = list(world.rows), dict(world.blobs)
    # 决策之后: 新批次、观测修订、更正的结算
    w.forecast(climate_day(NY, LAST)[0] - 4 * H, d + 1, 400)
    start = climate_day(NY, LAST)[0]
    w.observe(d + 1, iso(start + H // 2), 20.0, "KNYC")
    w.settle(DAYS[0], d + S, final(DAYS[0]) + 5)
    then, now = (until(world.rows, d), world.blobs), (w.rows, w.blobs)
    a, b = (ask(queries(*x)[0], LAST, slot) for x in (then, now))
    assert a == b and isinstance(a[0], mdl.Features)
    m, n = (fitted(*x, slot, d) for x in (then, now))
    assert m.card == n.card and m.predict(a[1]) == n.predict(b[1])
    # 对照: 这些记录确实会改变之后的答案
    later = facts.features(queries(*now)[0], "synthetic", NY, LAST, "W3", d + H // 4, GFS)
    assert later.rest_f != a[0].rest_f and (slot < 0 or later.floor != a[0].floor)
    assert fitted(*now, slot, d + H).card.training_digest != fitted(*then, slot, d + H).card.training_digest


def test_a_batch_captured_with_other_hours_is_not_mixed_in(world):
    """改换采集时效后，旧配置的批次由查询排除；查询若绑定了旧配置，模型按声明的产品拒绝。"""
    w, start = World(), climate_day(NY, LAST)[0]
    coarse = list(range(0, 31, 3))
    w.forecast(start - 5 * H, start - 2 * H, 300, coarse)
    d = start - H
    new = queries(w.rows, w.blobs)[0]
    old = WeatherFacts(w.rows, w.blobs.__getitem__, SPOT, horizon=gfs.horizon(coarse, FIELDS))
    got = [facts.features(q, "synthetic", NY, LAST, "W3", d, GFS) for q in (new, old)]
    assert got == [mdl.Absent("no_visible_run"), mdl.Absent("product_mismatch")]


def test_g5_wx_08_another_product_beside_ours_neither_blocks_nor_fills_in():
    """两种采集时效并存。查询只列声明的产品，其他产品只进审计；我方最新批次缺失时用我方上一批，不用对方的。"""
    start, d = climate_day(NY, LAST)[0], climate_day(NY, LAST)[0] - H
    coarse = list(range(0, 31, 3))
    alone, both = World(), World()
    for w in (alone, both):
        w.forecast(start - 11 * H, start - 8 * H, 290, list(range(37)))
    both.forecast(start - 11 * H, start - 8 * H, 400, coarse)
    both.forecast(start - 5 * H, start - 2 * H, 400, coarse)  # 我方没有这一时次

    def ours(w):
        q = WeatherFacts(w.rows, w.blobs.__getitem__, SPOT, horizon=gfs.horizon(list(range(37)), FIELDS))
        return facts.features(q, "synthetic", NY, LAST, "W3", d, replace(GFS, last_lead_ns=36 * H)), q.audit

    (a, _), (b, audit) = ours(alone), ours(both)
    assert isinstance(a, mdl.Features) and (a.rest_f, a.run_id, a.lead_h, a.product) == (b.rest_f, b.run_id, b.lead_h, b.product)
    assert [x["reason"] for x in audit] == ["other_product"] * 2


def test_g5_wx_08_a_revision_of_our_batch_after_completion_is_ignored():
    start, d = climate_day(NY, LAST)[0], climate_day(NY, LAST)[0] - H
    w = World()
    w.forecast(start - 5 * H, start - 3 * H, 290)
    before = facts.features(queries(w.rows, w.blobs)[0], "synthetic", NY, LAST, "W3", d, GFS)
    w.forecast(start - 5 * H, start - 2 * H, 400)
    after = facts.features(queries(w.rows, w.blobs)[0], "synthetic", NY, LAST, "W3", d, GFS)
    assert isinstance(before, mdl.Features) and before == after
