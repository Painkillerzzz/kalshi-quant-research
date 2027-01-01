"""策略模块的离线示例：按配置组合表格模型、序列模型与大模型替身，写出可重放的记录。数据全部为合成，数字没有研究含义。

    python tools/modules_demo.py --graphs research/examples/modules/vote.json --out /tmp/vote
    python tools/modules_demo.py --verify /tmp/vote

加 --no-external 关闭外部调用：替身不再作答，本地模型照常，由最低有效数决定降级或放弃。退出码 0 为完成，2 为配置、目录或记录有误。
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kqr.models.interface import Feature, Label, MarketTerms, PredictionRequest, TrainingExample  # noqa: E402
from kqr.models.toy import LogisticTrainer, Recurrent  # noqa: E402
from kqr.modules import record, trading, voting  # noqa: E402
from kqr.modules.adapters import ModelModule  # noqa: E402
from kqr.modules.graph import Permissions, Registry, RunSpec, compile_graph, graph_from  # noqa: E402
from kqr.modules.run import Session  # noqa: E402
from kqr.modules.sealed import SealedModel, tape_key  # noqa: E402
from kqr.modules.types import Amount, Envelope, Frozen, StateDef, Subject  # noqa: E402

S, MS = 10**9, 10**6
START, SAMPLES, LAGS = 1_000 * S, 6, 4
NAMES = ("gap", *(f"lag{i}" for i in reversed(range(LAGS))))


def request(i: int, start: int = START) -> PredictionRequest:
    """第 i 个样本：gap 为表格特征，lag3 到 lag0 为由远到近的四步序列。"""
    t, name = start + i * 60 * S, f"SYN-{i}"
    terms = MarketTerms(f"{name}-A", f"def-{i}", "greater", "1", None, "unit", t + 30 * S, f"terms-{i}", "V1", t - S)
    values = ((i % 5 - 2) / 2, *(((i * 3 + k) % 7 - 3) / 3 for k in range(LAGS)))
    return PredictionRequest("synthetic", "SYN", name, (terms,), t, "demo/1", tuple(Feature(n, v, None, (f"{n}-{i}",), t - MS, "V1") for n, v in zip(NAMES, values, strict=True)))


def training(start: int = START) -> list[TrainingExample]:
    """决策时刻早于全部演示样本。标签只进训练入口，不进图。"""
    out = []
    for i in range(-20, 0):
        r = request(i, start)
        result = "yes" if r.feature("gap").value + r.feature("lag0").value / 2 > 0 else "no"
        out.append(TrainingExample(r, (Label(r.markets[0].ticker, result, f"label-{i}", "V1", r.decision_time_ns + 40 * S),), f"day{i // 5}"))
    return out


def tape() -> dict:
    """第 2 个样本弃权，第 4 个样本超时。"""
    out = {}
    for i in range(SAMPLES):
        p = (i * 2 % 7 + 1) / 9
        row = {"abstain": "insufficient_evidence"} if i == 2 else {"probabilities": {"yes": p, "no": 1 - p, "abnormal": 0.0}}
        out[tape_key("v1", request(i).digest())] = row | {"tokens": 300, "elapsed_ns": (90 if i == 4 else 20) * MS}
    return out


def leaves(start: int = START) -> Registry:
    """start 之前训练并冻结全部模型。"""
    table = LogisticTrainer().fit(training(start), fit_time_ns=start - 10 * S, params={"features": "gap,lag0", "steps": "200", "rate": "0.5"}, seed=0)
    sequence = Recurrent.frozen(NAMES[1:], 0.5, 1.0, 1.5, feature_version="demo/1", fit_time_ns=start - 10 * S)
    r, answers, frozen = Registry(), tape(), Frozen(max(0, start - 5 * S), "demo:fit")
    for model in (table, sequence):
        r.add(model.card.model_id, model.card.model_version, lambda params, model=model: ModelModule(model, params, frozen=frozen))
    r.add("sealed_model", "1", lambda params: SealedModel(params, answers, frozen))
    voting.register(r)
    trading.register(r)
    return r


def run_spec(i: int, external: bool) -> RunSpec:
    r = request(i)
    ticker = r.markets[0].ticker
    subject = Subject.of(r, f"demo-{i}", (StateDef("yes", (ticker,)), StateDef("no"), StateDef("abnormal", abnormal=True)))
    given = Envelope.given(r, subject, evidence_ids=tuple(sorted(r.evidence_ids)), sources=("synthetic",), available_at_ns=r.decision_time_ns)
    permissions = Permissions(("external",), {"fixture": ("synthetic",)}) if external else Permissions()
    return RunSpec("demo", {"event": subject}, {"request": given}, r.decision_time_ns + 100 * MS, "synthetic/1", 1, i, permissions=permissions, limits=Amount(1, 500))


def load(path: Path, registry: Registry):
    *inner, top = [graph_from(g) for g in json.loads(path.read_text(encoding="utf-8"))]
    for g in inner:
        registry.add_graph(g)
    return compile_graph(top, registry)


def show(outcomes) -> None:
    for o in outcomes:
        e, bad = o.output, {k: f"{v.status}:{v.reason}" for k, v in o.envelopes.items() if not v.ok}
        value = {k: dict(v) if hasattr(v, "keys") else v for k, v in vars(e.payload).items() if k in ("state", "votes", "planned", "probabilities")} if e.ok else e.reason
        print(json.dumps({"event": next(iter(o.run.subjects.values())).event_ticker, "status": e.status, "output": value, "used": vars(o.used), "failed": bad}, ensure_ascii=False))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graphs", type=Path, help="JSON 列表，末项为顶层图，其余为它用到的复合模块")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--no-external", action="store_true")
    parser.add_argument("--verify", type=Path, help="重新执行已有记录并逐次核对")
    args = parser.parse_args(argv)
    try:
        if args.verify:
            show(done := record.verify(args.verify, leaves()))
            print(f"重放一致: {len(done)} 次")
            return 0
        if not (args.graphs and args.out):
            raise ValueError("须同时给出 --graphs 与 --out，或给出 --verify")
        plan = load(args.graphs, leaves())
        session = Session(plan, "demo")
        outcomes = [session.execute(run_spec(i, not args.no_external)) for i in range(SAMPLES)]
        record.write(args.out, plan, outcomes)
        show(outcomes)
        return 0
    except (ValueError, OSError) as e:
        print(f"失败: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
