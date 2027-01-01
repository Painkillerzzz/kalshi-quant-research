"""合成验收：训练、保存、重新装载、样本外预测、写回、评分。全程禁用外网。

python -m kqr.learn --domain btc15m|weather_high|nba_game --path table|deep --out 新目录
退出码 0 为完成，2 为参数或输出目录不合法。
"""

import argparse
import json
import resource
import sys
import time
from dataclasses import asdict
from pathlib import Path

from kqr.learn.offline import forbid_network, loaded_llm_sdks


def main() -> int:
    began = time.perf_counter()
    attempts = forbid_network()
    from kqr.learn.artifact import Artifact
    from kqr.learn.demo import DOMAINS, build, example, predictor, request, splits, train
    from kqr.learn.predictions import check
    from kqr.research.forecast import score

    parser = argparse.ArgumentParser(prog="python -m kqr.learn")
    parser.add_argument("--domain", choices=sorted(DOMAINS), required=True)
    parser.add_argument("--path", choices=("table", "deep"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    a = parser.parse_args()
    if a.out.exists():
        print(f"{a.out} 已存在，不覆盖", file=sys.stderr)
        return 2
    world = build(a.domain, seed=a.seed)
    folds, lines, pairs, models = splits(world), [], [], []
    seconds = {"cold_start": time.perf_counter() - began, "train": 0.0, "predict": 0.0}
    for fold in folds:
        start = time.perf_counter()
        train(world, fold, a.path, seed=a.seed).save(a.out / f"fold-{fold.scope.fold}")
        seconds["train"] += time.perf_counter() - start
        model = Artifact.load(a.out / f"fold-{fold.scope.fold}")
        samples = [world.access.get(i) for i in sorted(fold.test)]
        start = time.perf_counter()
        found = predictor(world, model)(samples, mode="out_of_fold")
        seconds["predict"] += time.perf_counter() - start
        made = check(
            [r for r, _ in found], samples, output="settlement", outcomes=world.outcomes, now_ns=time.time_ns(),
            universe=[world.universe[i] for i in sorted(fold.test)], requests=[request(world, s) for s in samples], features=world.access.features, model=model,
        )  # fmt: skip
        lines += [json.dumps(asdict(r), ensure_ascii=False) for r in made]
        pairs += [(example(world, s), p) for s, (_, p) in zip(samples, found, strict=True)]
        models.append({"fold": fold.scope.fold, "version": model.version, "train": len(fold.train), "validation": len(fold.validation), "test": len(fold.test), "excluded": dict(fold.excluded)})
    (a.out / "predictions.jsonl").write_text("\n".join(lines) + "\n")
    scores = score(pairs)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    report = {
        "environment": scores.environment, "domain": a.domain, "path": a.path, "seed": a.seed, "note": "合成数据，只验证接入，评分没有研究含义",
        "samples": {"all": len(world.labels), "predicted": len(lines), "scored_markets": len(scores.rows)}, "folds": models,
        "mean_log_loss": sum(r.log_loss for r in scores.rows) / len(scores.rows), "mean_brier": sum(r.brier for r in scores.rows) / len(scores.rows),
        "seconds": {k: round(v, 3) for k, v in seconds.items()}, "predict_samples_per_second": round(len(lines) / seconds["predict"]), "peak_memory_mb": round(peak / 2**20),
        "network_attempts": attempts(), "llm_sdk_loaded": loaded_llm_sdks(),
    }  # fmt: skip
    text = json.dumps(report, ensure_ascii=False, indent=1)
    (a.out / "report.json").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
