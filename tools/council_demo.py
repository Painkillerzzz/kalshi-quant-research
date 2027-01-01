"""多智能体对照实验的合成示例：二元合约与温度分桶各若干天，成员为离线替身，不联网，不是任何真实模型的结果。

用法: python tools/council_demo.py --out 目录 [--design 配置.json] [--replay tape.jsonl]
产物: records.jsonl 逐样本结果，report.json 汇总，tape.jsonl 封存记录。--replay 只用封存记录重建，缺记录即失败。
退出码: 0 完成，2 配置、输出目录或封存记录有误。
"""

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kqr.agents.fixture import FixtureAgent  # noqa: E402
from kqr.agents.receipts import Receipts  # noqa: E402
from kqr.agents.tape import Recorder, Sealed, Tape  # noqa: E402
from kqr.agents.types import AllowList, MissingRecord, StateDef, Task, flat  # noqa: E402
from kqr.models.interface import Feature, Label, MarketTerms, ModelCard, Prediction, PredictionRequest, State  # noqa: E402
from kqr.research.council import Sample, evaluate, load_design, run  # noqa: E402
from kqr.research.experiment import Resampling  # noqa: E402

S = 10**9
DAY = 86_400 * S
DAYS = 20
SPLIT = {"binary": ("yes", "no"), "bucket": ("low", "mid", "high", "gap")}


class Uniform:
    """各普通状态等概率的基准。"""

    def predict(self, request):
        tickers = [m.ticker for m in request.markets]
        groups = [(t, (t,)) for t in tickers] + [("none", ())]
        p = 1 / len(groups)
        states = (*(State(n, p, y) for n, y in groups), State("abnormal", 0.0, abnormal=True))
        return Prediction.answer(request, card=ModelCard("uniform", "1", "raw", "demo", 0), states=states, intervals=dict.fromkeys(tickers, (p, p)), interval_level=None, evidence_ids=())


def build():
    """样本与标签分开返回。真实状态只用来生成标签和特征里的带噪信号。"""
    rng, samples, labels = random.Random(20270101), [], {}
    for kind, names in SPLIT.items():
        for day in range(DAYS):
            sid, event, t0 = f"{kind}-{day:02d}", f"SYN{kind.upper()}-{day:02d}", (1000 + day) * DAY + 12 * 3600 * S
            paid = names[:1] if kind == "binary" else names[:3]
            states = (*(StateDef(n, (f"{event}-{n}",) if n in paid else ()) for n in names), StateDef("abnormal", abnormal=True))
            truth = rng.choice(names)
            features = tuple(Feature(f"signal_{n}", rng.gauss(1.0 if n == truth else 0.0, 1.0), evidence_ids=(f"ev-{sid}",), available_at_ns=t0 - S, tier="V1") for n in names)
            markets = tuple(MarketTerms(f"{event}-{n}", "synthetic", "synthetic", None, None, "none", t0 + 600 * S, f"def-{sid}", "V1", t0 - DAY) for n in paid)
            request = PredictionRequest("synthetic", "SYN", event, markets, t0, "demo", features)
            task = Task(f"task-{sid}", sid, request, states, "synthetic-1", t0 + 120 * S, f"snap-{sid}", dict.fromkeys(request.evidence_ids, "synthetic"))
            samples.append(Sample(sid, event, {"base": task}))
            labels[sid] = tuple(Label(m.ticker, "yes" if m.ticker == f"{event}-{truth}" else "no", f"label-{sid}", "V1", t0 + 3600 * S) for m in markets)
    return samples, labels


def estimator(name: str, sharp: float):
    """由信号得出概率，再按成员、样本与重复序号加扰动，使各成员有分歧而结果可复现。"""

    def estimate(turn):
        rng = random.Random(f"{name}/{turn.task.sample_id}/{turn.replica}")
        weight = {s.name: 2.718281828 ** (sharp * turn.task.request.feature(f"signal_{s.name}").value + rng.gauss(0, 0.5)) for s in turn.task.states if not s.abnormal}
        total = sum(weight.values())
        return {k: v / total for k, v in weight.items()} | {"abnormal": 0.0}

    return estimate


def shared(c) -> list[str]:
    """共同部分的说明：两份参加名单分别列全，没有共同市场的方法也写出名字。"""
    out = ["以上各行来自各自的子集，不能横向排名。", f"共同分类：{len(c.decided_arms)} 种方法都有结论的样本 {c.decided}/{c.samples}"]
    out += [f"  {name:34} 判对 {c.correct[name]}" for name in c.decided_arms]
    out.append(f"共同概率：{len(c.scored_arms)} 种方法都有评分的市场 {c.scored}/{c.markets}")
    out += [f"  {name:34} Brier {f'{c.brier[name]:.4f}' if name in c.brier else '-'}" for name in c.scored_arms]
    return out + list(c.notes)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--design", type=Path, default=ROOT / "research/examples/council_design.synthetic.json")
    ap.add_argument("--replay", type=Path)
    args = ap.parse_args()
    try:
        design = load_design(json.loads(args.design.read_text(encoding="utf-8")))
        tape = Tape.loads(args.replay.read_text(encoding="utf-8")) if args.replay else Tape()
        members = {"a": (1.0, 4, 0.2), "b": (0.6, 6, 0.5), "c": (0.3, 9, 0.8)}
        egress = AllowList({"fixture": frozenset({"synthetic"})})
        receipts = Receipts(egress)
        agents = {m: Sealed(tape, receipts) if args.replay else Recorder(FixtureAgent(estimator(m, k), latency_ns=s * S, pull=p), tape, receipts) for m, (k, s, p) in members.items()}
        samples, labels = build()
        done = run(design, samples, {"uniform": Uniform()}, agents, egress, receipts=receipts)
        report = evaluate(done, samples, labels, Resampling(0, 1, 1000, 7), alpha=0.05)
        args.out.mkdir(parents=True, exist_ok=True)
    except (ValueError, KeyError, OSError, MissingRecord) as e:
        print(f"失败: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    dump = lambda x: json.dumps(flat(x), ensure_ascii=False, sort_keys=True)  # noqa: E731
    (args.out / "records.jsonl").write_text("".join(dump(r) + "\n" for r in done.records), encoding="utf-8")
    (args.out / "report.json").write_text(json.dumps(flat(report), ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    (args.out / "tape.jsonl").write_text(tape.dumps(), encoding="utf-8")
    print("合成数据，只验证流程，不代表任何模型的能力")
    for name, a in report.arms.items():
        brier = f"{a.forecast.brier.mean:.4f}" if a.forecast else "-"
        print(f"{name:34} 样本 {a.samples} 判对 {a.correct}/{a.decided} Brier {brier}（自身 {a.scored_markets or 0} 个市场） 调用 {a.calls} 延迟中位 {a.latency_ns.get('p50', 0) / S:g}s")
    print("\n".join(shared(report.common)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
