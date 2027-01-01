"""登记、切分、拟合、评估、判定、盲测连成一条线。真相由合成过程给定，因此正确结论事先已知。"""

import copy
import json
import random
from pathlib import Path

import pytest

from kqr.core.canonical import sha256
from kqr.models.interface import Label, MarketTerms, ModelCard, Prediction, PredictionRequest, State, TrainingExample
from kqr.research.experiment import BASE, JOINT_STRESS, SINGLE_STRESS, Experiment, Trial, evidence_names
from kqr.research.forecast import compare, score
from kqr.research.registry import Registry, Scored
from kqr.research.splits import assign, folds
from kqr.research.trading import EquityPoint, PositionOutcome, TradingRun, evaluate, metrics, text
from kqr.research.verdict import judge

ROWS = json.loads((Path(__file__).resolve().parents[1] / "research/examples/experiments.synthetic.json").read_text(encoding="utf-8"))
PROOF = {n: sha256(n) for n in evidence_names(Experiment.from_dict(ROWS["experiments"][0]), BASE)}
H = 3_600 * 10**9
D = 24 * H


class Fixed:
    def __init__(self, card, p):
        self.card, self._p = card, p

    def predict(self, request):
        t = request.markets[0].ticker
        p = self._p(request)
        return Prediction.answer(request, card=self.card, states=(State("yes", p, (t,)), State("no", 1 - p), State("x", 0.0, abnormal=True)), intervals={t: (p, p)}, interval_level=None, evidence_ids=())


def climatology(examples, fit_time_ns):
    assert all(e.known_at_ns() <= fit_time_ns for e in examples)
    rate = sum(e.labels[0].result == "yes" for e in examples) / len(examples)
    return Fixed(ModelCard("climatology", "1", "raw", "f", fit_time_ns), lambda _: rate)


def world(start, days):
    """每天 6 个事件，真实概率编码在行权价里，取 0.2 或 0.8。"""
    rng, out = random.Random(9), []
    for d in range(days):
        for i in range(6):
            q, t = rng.choice(["0.2", "0.8"]), start + d * D + H
            m = MarketTerms(f"E{d}-{i}-A", "sha", "greater", q, None, "x", t + 8 * H, "def", "V1", -(10**18))
            result = "yes" if rng.random() < float(q) else "no"
            req = PredictionRequest("synthetic", "SYN-HIGH", f"E{d}-{i}", (m,), t, "f", ())
            out.append(TrainingExample(req, (Label(m.ticker, result, "e", "V1", t + 12 * H),), f"day{d}"))
    return out


@pytest.mark.parametrize("skill, outcome", [(True, "not_rejected"), (False, "rejected")])
def test_forecast_line_separates_skill_from_noise(skill, outcome):
    """知道真实概率的模型应通过否决标准；说反的模型应被否决。"""
    e = Experiment.from_dict(ROWS["experiments"][1])
    model_rows, base_rows = [], []
    for a in assign(e.split, world(e.split.start_ns, 120)):
        base = climatology(a.train, a.fold.fit_time_ns)
        model = Fixed(ModelCard("m", "1", "raw", "f", a.fold.fit_time_ns), lambda r: float(r.markets[0].floor_strike_raw) if skill else 1 - float(r.markets[0].floor_strike_raw))
        model_rows += [(x, model.predict(x.request)) for x in a.test]
        base_rows += [(x, base.predict(x.request)) for x in a.test]
    c = compare(score(model_rows), score(base_rows), e.resampling, alpha=0.05)
    assert c.only_model == c.only_baseline == 0 and c.n == len(folds(e.split)) * 14 * 6
    assert judge(e, {BASE: {"brier_minus_climatology": text(c.brier_diff.mean)}}, attempts=1).outcome == outcome


def ledger(e, mean, seed, days=400):
    """合成账本导出：每天一笔持仓，金额为给定均值加噪声。"""
    rng, start = random.Random(seed), e.split.start_ns
    eq, points, positions = 0, [EquityPoint(start, 0, 0, 0)], []
    for d in range(days):
        x, t = int(rng.gauss(mean, 4) * 10**6), start + d * D
        eq += x
        points.append(EquityPoint(t + 9 * H, eq, eq, 0))
        positions.append(PositionOutcome(f"M{d}", f"G{d}", t + H, t + 9 * H, 10**7, x))
    return TradingRun(f"synthetic-{seed}", f"inputs-{seed}", start, start + days * D, tuple(points), tuple(positions), (), (), ())


@pytest.mark.parametrize("edge, outcome", [(2.0, "meets_criteria"), (0.0, "not_met")])
def test_trading_line_reaches_the_known_verdict_through_the_blind_seal(tmp_path, edge, outcome):
    row = copy.deepcopy(ROWS["experiments"][0])
    row["criteria"] = [c for c in row["criteria"] if c["metric"] not in ("brier_minus_market_mid", "coverage")] + [{"metric": "net_total_e6", "op": "lt", "threshold": "-1000000000", "effect": "reject", "scenario": "base"}]
    e = Experiment.from_dict(row)
    with Registry(tmp_path / "r.sqlite", sealed=tmp_path / "sealed") as reg:
        reg.register(e)

        def results(seed, attempts):
            effect = {BASE: 1.0, **dict.fromkeys(SINGLE_STRESS, 0.8), JOINT_STRESS: 0.6}
            return {s: metrics(evaluate(ledger(e, edge * k, seed), e.resampling, alpha=float(e.power.alpha), attempts=attempts, max_participation=e.costs.max_participation)) for s, k in effect.items()}

        common = {k: ROWS["trials"][0][k] for k in ("params", "seed", "code_commit", "run_manifest_digest", "protocol_digest")} | {"experiment_id": e.experiment_id}
        found = results(1, reg.multiplicity(e.family_id))
        for f, s in [(f, s) for f in folds(e.split) for s in found]:
            n = reg.begin(Trial(**common, scenario=s, phase="test", fold=f.index, status="started"))
            reg.finish(n, Trial(**common, scenario=s, phase="test", fold=f.index, status="completed", ledger_digest=PROOF["ledger_digest"], evidence=PROOF, metrics=found[s]))
        verdict = reg.blind(Trial(**common, scenario=BASE, phase="blind", fold=None, status="started"), lambda terms: {s: Scored(m, PROOF) for s, m in results(2, terms.attempts).items()})
        assert verdict.outcome == outcome
        reg.verify()
