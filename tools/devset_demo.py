"""用合成数据跑一遍开发集导出与描述性报告，供接入方照着写。用法: python tools/devset_demo.py --out 新目录

样本：每天一个事件、两次决策，结果次日可知。真实概率为 0.3 或 0.7，由决策前可见的特征给出；“训练集频率”基准看不到特征。
"""

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kqr.models.interface import Feature, Label, MarketTerms, ModelCard, Prediction, PredictionRequest, State  # noqa: E402
from kqr.research.devset import Sample, archive, describe, freeze, handout  # noqa: E402
from kqr.research.experiment import Experiment  # noqa: E402
from kqr.research.registry import Registry  # noqa: E402

H = 3_600 * 10**9
D = 24 * H


def world(days: int = 130) -> tuple[list[Sample], dict[str, tuple[Label, ...]]]:
    rng, samples, labels = random.Random(1), [], {}
    for d in range(days):
        event, signal = f"SYN-E{d}", rng.choice((0.3, 0.7))
        market = MarketTerms(f"{event}-A", "synthetic", "greater", "1", None, "x", (d + 1) * D, "definition", "V1", 0)
        outcome = Label(market.ticker, "yes" if rng.random() < signal else "no", f"result-{d}", "V1", (d + 1) * D + 6 * H)
        for h in (1, 8):
            t, key = d * D + h * H, f"{event}@{h}"
            feature = Feature("signal", signal, None, (f"evidence-{d}",), d * D, "V1")
            missing = rng.random() < 0.05  # 没有行情的样本照样列出
            request = None if missing else PredictionRequest("synthetic", "SYN", event, (market,), t, "demo/1", (feature,))
            samples.append(Sample(key, "SYN", event, event, t, (market.ticker,), request, "no_book" if missing else None))
            labels[key] = (outcome,)
    return samples, labels


class Labels:
    """标签来源的最小写法。实际接入直接用 kqr.data.vault.Vault。"""

    def __init__(self, labels):
        self._labels = labels

    def known_at(self, ids, *, exploratory=False):
        return {i: max(x.available_at_ns for x in self._labels[i]) for i in ids}

    def scorer(self, known_by_ns, *, exploratory=False):
        return lambda ids: {i: self._labels[i] for i in ids if max(x.available_at_ns for x in self._labels[i]) <= known_by_ns}


def launch(job):
    """拟合只用 job.training。外部训练好的预测也在这里按样本键返回。"""
    base = sum(x.labels[0].result == "yes" for x in job.training.values()) / len(job.training)

    def answer(request, p, name):
        ticker = request.markets[0].ticker
        card = ModelCard(name, "1", "raw", "demo/1", job.fold.fit_time_ns)
        states = State("yes", p, (ticker,)), State("no", 1 - p), State("abnormal", 0.0, abnormal=True)
        return Prediction.answer(request, card=card, states=states, intervals={ticker: (0.0, 1.0)}, interval_level=None, evidence_ids=())
    return {
        "model": {i: answer(r, r.feature("signal").value, "signal") for i, r in job.questions.items()},
        "train_rate": {i: answer(r, base, "train_rate") for i, r in job.questions.items()},
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    out = p.parse_args().out
    scorer, fit = out / "scorer", out / "fit"  # 评分端自留；拟合方每轮只拿到 fit 下自己的那个目录
    scorer.mkdir(parents=True)
    fit.mkdir()
    row = json.loads((ROOT / "research/examples/experiments.synthetic.json").read_text(encoding="utf-8"))["experiments"][1]
    row["scope"]["series"], row["baselines"] = ["SYN"], ["no_trade", "train_rate"]
    row["split"] = {"start_ns": 0, "end_ns": 100 * D, "train_ns": 30 * D, "validation_ns": 10 * D, "test_ns": 10 * D, "step_ns": 10 * D, "embargo_ns": D,
                    "expanding": True, "group_rule": "event", "blind_start_ns": 102 * D, "blind_end_ns": 130 * D}  # fmt: skip
    e = Experiment.from_dict(row)
    samples, labels = world()
    with Registry(scorer / "registry.sqlite", sealed=scorer / "sealed") as registry:
        registry.register(e)
        dev = freeze(registry, e.experiment_id, samples, Labels(labels))
        archive(dev, scorer / "devset", code_commit="demo")
        for a in dev.allocations:
            handout(dev, a.fold.index, fit / f"fold-{a.fold.index}", code_commit="demo")
        report = describe(registry, dev, launch, params={}, seed=1, code_commit="demo")
    (scorer / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    u, gap = report["universe"], report["differences"]["model_minus_train_rate"]["brier_diff"]
    print(f"{u['market_decisions']} 个市场决策，共同打分 {u['common_scored']}，{u['groups']} 组，{u['days']} 天；盲测等未读取 {report['withheld']}")
    print(f"Brier 差（模型减基准）{gap['mean']:.4f}，校正后区间 [{gap['lower']:.4f}, {gap['upper']:.4f}]。合成数据，不代表研究结论")
    return 0


if __name__ == "__main__":
    sys.exit(main())
