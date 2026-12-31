"""用已知真值的合成随机游走核对基准与候选模型。结果只说明数学实现正确，与真实市场无关。

用法：python tools/validate_btc15m.py --contracts 2000 [--paths 400]
"""

import argparse
import math
import random
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kqr.models.btc15m.baselines import RandomWalk  # noqa: E402
from kqr.models.btc15m.inputs import SECOND, IndexTick, Strike, Window15m  # noqa: E402
from kqr.models.btc15m.paths import PathSimulation  # noqa: E402
from kqr.models.btc15m.settlement import DEFAULT, settle  # noqa: E402

OPEN, LENGTH, WARMUP = 1_800_000_000, 900, 660
DECISIONS = (840, 300, 90, 30, 10)
SIGMAS = (1e-5, 3e-5, 9e-5)  # 合成波动档，不是对真实市场的估计


def path(rng: random.Random, sigma: float) -> list[IndexTick]:
    value, out = 60_000.0, []
    for s in range(OPEN - WARMUP, OPEN + LENGTH + 1):
        out.append(IndexTick("BRTI", s, Decimal(f"{value:.2f}"), s * SECOND + SECOND // 5, f"t{s}"))
        value *= 1 + rng.gauss(0, sigma)
    return out


def log_loss(p: float, y: int) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return -math.log(p if y else 1 - p)


def run(contracts: int, seed: int, paths: int = 0) -> list[dict]:
    rng = random.Random(seed)
    walk = RandomWalk(vol_window_s=600)
    candidate = PathSimulation(vol_window_s=600, history_s=600, block_s=10, paths=paths) if paths else None
    close = OPEN + LENGTH
    scores = {d: [] for d in DECISIONS}
    for i in range(contracts):
        ticks = path(rng, SIGMAS[i % len(SIGMAS)])
        before_open = settle(ticks, OPEN, 0, DEFAULT).value_e2
        market = Window15m(f"SYN-{i}", OPEN * SECOND, close * SECOND, Strike(before_open, OPEN * SECOND + SECOND, "self_computed", f"k{i}"))
        y = int(settle(ticks, close, before_open, DEFAULT).outcome == "yes")
        for d in DECISIONS:
            t = (close - d) * SECOND + SECOND // 2
            p = walk.predict(market, ticks, t)
            now = float(next(x.value for x in reversed(ticks) if x.available_at_ns <= t))
            gap = (now - before_open / 100) / (now * p.sigma_per_sqrt_s * math.sqrt(d))
            row = {"y": y, "p": p.probability, "point": 0.5 * math.erfc(-gap / math.sqrt(2))}
            if candidate:
                row["paths"] = candidate.predict(market, ticks, t).probability
            scores[d].append(row)
    out = []
    for d, rows in scores.items():
        n = len(rows)

        def mean(f):
            return sum(map(f, rows)) / n

        out.append({
            "remaining_s": d, "n": n, "frequency": mean(lambda r: r["y"]), "mean_p": mean(lambda r: r["p"]),
            # 标准化总残差与 Brier 残差：校准时均近似标准正态
            "z": sum(r["y"] - r["p"] for r in rows) / math.sqrt(sum(r["p"] * (1 - r["p"]) for r in rows)),
            "z_brier": sum((r["y"] - r["p"]) * (1 - 2 * r["p"]) for r in rows)
            / math.sqrt(sum(r["p"] * (1 - r["p"]) * (1 - 2 * r["p"]) ** 2 for r in rows)),
            "log_loss": mean(lambda r: log_loss(r["p"], r["y"])),
            "point_log_loss": mean(lambda r: log_loss(r["point"], r["y"])),
            **({"paths_log_loss": mean(lambda r: log_loss(r["paths"], r["y"]))} if candidate else {}),
        })
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--contracts", type=int, default=2000)
    a.add_argument("--seed", type=int, default=20261231)
    a.add_argument("--paths", type=int, default=0)
    args = a.parse_args()
    if args.contracts < 100:
        a.error("合约数至少 100，否则统计量无意义")
    for row in run(args.contracts, args.seed, args.paths):
        print("  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
